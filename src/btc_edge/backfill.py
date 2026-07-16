import csv
import datetime as _dt
import io
import json as _json
import logging
import time as _time
import zipfile
import httpx
from . import store
from .kalshi import _dollars_to_cents, parse_print as kalshi_parse_print
from .store import Candle

log = logging.getLogger("btc_edge")

_URL = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-{m}.zip"
_DAILY_URL = ("https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1m/"
              "BTCUSDT-1m-{d}.zip")

def month_range(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out

def parse_binance_zip(blob: bytes, month: str) -> list[Candle]:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = z.namelist()[0]
        text = z.read(name).decode()
    out = []
    for row in csv.reader(io.StringIO(text)):
        if not row or not row[0].strip().isdigit():
            continue  # newer files may carry a header row
        ts_ms = int(row[0])
        # Some archives use microseconds; normalize to seconds.
        ts = ts_ms // 1_000_000 if ts_ms > 10**14 else ts_ms // 1000
        out.append(Candle("binance", ts, float(row[1]), float(row[2]),
                          float(row[3]), float(row[4]), float(row[5])))
    return out

def backfill_binance(client: httpx.Client, conn, start_month: str, end_month: str) -> int:
    total = 0
    for m in month_range(start_month, end_month):
        r = client.get(_URL.format(m=m), follow_redirects=True)
        if r.status_code == 404:
            continue
        r.raise_for_status()
        total += store.insert_candles(conn, parse_binance_zip(r.content, m))
    return total

def day_range(start: str, end: str) -> list[str]:
    d0, d1 = _dt.date.fromisoformat(start), _dt.date.fromisoformat(end)
    return [(d0 + _dt.timedelta(days=i)).isoformat()
            for i in range((d1 - d0).days + 1)]

def backfill_binance_daily(client: httpx.Client, conn, start_day: str,
                           end_day: str) -> int:
    """Binance DAILY 1m kline archives (published T+1) -- covers the gap
    between the last full monthly archive and ~yesterday, which the monthly
    backfill can't reach until the month closes and Coinbase's public
    endpoint (recent days only) has already aged out of."""
    total = 0
    for d in day_range(start_day, end_day):
        r = client.get(_DAILY_URL.format(d=d), follow_redirects=True)
        if r.status_code == 404:
            log.info("binance daily archive not yet published: %s", d)
            continue
        r.raise_for_status()
        total += store.insert_candles(conn, parse_binance_zip(r.content, d))
    return total

def to_epoch(v) -> int:
    if isinstance(v, (int, float)):
        return int(v)
    return int(_dt.datetime.fromisoformat(str(v).replace("Z", "+00:00")).timestamp())

def parse_market_row(m: dict) -> dict:
    return {"ticker": m["ticker"],
            "series": m.get("series_ticker", ""),
            "open_ts": to_epoch(m["open_time"]),
            "close_ts": to_epoch(m["close_time"]),
            "strike": m.get("floor_strike"),
            "result": m.get("result") or None}

def _cs_row(ticker: str, item: dict) -> tuple:
    # Live shape (confirmed 2026-07-12 against a real settled KXBTC15M market's candlesticks,
    # same "_dollars"/"_fp" migration Task 5 found on the orderbook endpoint): nested
    # yes_bid/yes_ask/price dicts carry a dollar-denominated STRING "close_dollars" field, not
    # the brief-assumed integer-cent "close". Top-level volume is a fixed-point string field
    # "volume_fp" (Kalshi supports fractional-contract volume), not an integer "volume". We
    # convert dollars->cents with kalshi._dollars_to_cents (Decimal, ROUND_HALF_UP) -- reused
    # unclamped, unlike get_quote's orderbook-quote-specific 99c clamp, since candlestick
    # closes legitimately settle at $1.00 (100 cents). volume_fp is rounded to the nearest int
    # to fit the INTEGER column. V2 Task 3: the "price" dict also carries "low_dollars"/
    # "high_dollars" for the candle's intra-period range (per config.toml's Task 6 discovery
    # notes) -- converted the same way, None-safe if "price" or either key is absent.
    def _cents(side: dict | None, key: str = "close_dollars"):
        d = (side or {}).get(key)
        return _dollars_to_cents(d) if d is not None else None
    volume_fp = item.get("volume_fp")
    volume = int(round(float(volume_fp))) if volume_fp is not None else 0
    price = item.get("price")
    return (ticker, int(item["end_period_ts"]),
            _cents(item.get("yes_bid")), _cents(item.get("yes_ask")),
            _cents(price), volume,
            _cents(price, "low_dollars"), _cents(price, "high_dollars"))

def _with_retry(fn, *args, **kwargs):
    # Adaptation to reality: the live Kalshi API rate-limits (HTTP 429) under sustained
    # pagination/candlestick-fetch load during a full historical backfill. Not covered by the
    # brief's pseudocode. Simple sleep-and-retry, max 3 tries, exponential backoff (1s, 2s).
    max_tries = 3
    for attempt in range(max_tries):
        try:
            return fn(*args, **kwargs)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429 and attempt < max_tries - 1:
                _time.sleep(2 ** attempt)
                continue
            raise

def backfill_kalshi(kc, conn, series: str, max_pages: int = 10000) -> tuple[int, int]:
    n_markets = n_candles = 0
    cursor = None
    for _ in range(max_pages):
        page = _with_retry(kc.get_markets, series_ticker=series, status="settled", cursor=cursor)
        for m in page["markets"]:
            row = parse_market_row(m)
            # Live discovery: GET /markets returns "series_ticker": null on every market even
            # when filtered by series_ticker=<series> (a second reality gap beyond the
            # candlestick shape). Fall back to the known query param rather than storing None.
            row["series"] = row["series"] or series
            have = conn.execute("SELECT 1 FROM kalshi_candles WHERE ticker=? LIMIT 1",
                                (row["ticker"],)).fetchone()
            store.upsert_kalshi_market(conn, **row, raw_json=_json.dumps(m))
            n_markets += 1
            if have:
                continue
            items = _with_retry(kc.get_candlesticks, series, row["ticker"],
                                row["open_ts"], row["close_ts"])
            n_candles += store.insert_kalshi_candles(
                conn, [_cs_row(row["ticker"], it) for it in items])
        cursor = page.get("cursor") or None
        if not cursor:
            break
    # Task 3 incident: a full historical backfill's write volume grew the
    # WAL to 395MB, causing ~20 "database is locked" errors and a skipped
    # daemon mark (see README's ops note). SQLite's default auto-checkpoint
    # threshold (1000 pages) isn't reliably hit/kept-up-with by bulk-write
    # commands like this, so checkpoint explicitly at the end.
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return n_markets, n_candles

def refresh_kalshi_candles(kc, conn, series: str) -> int:
    # V2 Task 3: the original (pre-Task-3) backfill_kalshi wrote candle rows without
    # yes_low/yes_high (that shape didn't exist yet), so every market backfilled before this
    # task landed has NULL lows/highs. This re-pulls candlesticks (now including low/high via
    # the updated _cs_row) for every market that has at least one such row, replacing them.
    # Naturally resumable/idempotent for chunked reruns: once a market's rows are refreshed,
    # yes_low is no longer NULL, so it drops out of the query below and is skipped on rerun.
    rows = conn.execute(
        """SELECT DISTINCT m.ticker, m.open_ts, m.close_ts FROM kalshi_markets m
           JOIN kalshi_candles c ON c.ticker = m.ticker
           WHERE c.yes_low IS NULL""").fetchall()
    n = 0
    for r in rows:
        conn.execute("DELETE FROM kalshi_candles WHERE ticker=?", (r["ticker"],))
        try:
            items = _with_retry(kc.get_candlesticks, series, r["ticker"],
                                r["open_ts"], r["close_ts"])
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                # Live discovery (2026-07-13, real refresh run): candlestick data for very old
                # markets can age out of Kalshi's retention window between backfill runs --
                # observed one day after the original historical backfill had successfully
                # pulled this same market/range. _with_retry only retries 429s (retrying a 404
                # can't help), so this must be handled here: roll back the DELETE just issued
                # for this ticker (its pre-existing, still-NULL-low rows survive untouched)
                # and move on, rather than letting one expired market abort the whole batch.
                conn.rollback()
                continue
            raise
        if not items:
            # Review finding (Critical): a 200 OK with zero items is not a 404, and
            # insert_kalshi_candles(conn, []) commits unconditionally -- without this guard
            # the pending DELETE would commit with no replacement rows, permanently erasing
            # the market's candles. Treat like the 404 case: keep the legacy rows, move on.
            conn.rollback()
            continue
        # insert_kalshi_candles commits, so the DELETE above lands atomically with the
        # re-insert in the same transaction (no window where a market's old rows are gone but
        # its new ones aren't committed yet -- a crash mid-loop just leaves that market's rows
        # untouched, uncommitted, and still NULL-low, so the next run re-picks it up). Both
        # the 404 and empty-response guards above roll the DELETE back before anything can
        # commit it, so old rows are never lost without replacement rows landing.
        n += store.insert_kalshi_candles(
            conn, [_cs_row(r["ticker"], it) for it in items])
    # Same Task 3 WAL-growth incident as backfill_kalshi -- see that
    # function's comment and README's ops note.
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return n

def backfill_prints_history(kc, conn, series: str,
                            max_pages_per_market: int = 200) -> tuple[int, int, int]:
    """Backfill real trade prints for every settled market (idempotent).

    Markets that already have >=1 print row are skipped without an API call;
    markets the API returns zero prints for (retention gap) are counted and
    re-attempted on the next run -- same accepted pattern as the candle
    refresh's zero-volume tickers.
    """
    markets_done = prints_inserted = markets_empty = 0
    rows = conn.execute(
        "SELECT ticker FROM kalshi_markets WHERE series=? AND result IN ('yes','no') "
        "ORDER BY close_ts", (series,)).fetchall()
    for r in rows:
        ticker = r["ticker"]
        if conn.execute("SELECT 1 FROM trade_prints WHERE ticker=? LIMIT 1",
                        (ticker,)).fetchone():
            continue
        inserted_here = 0
        cursor = None
        try:
            for _ in range(max_pages_per_market):
                page = _with_retry(kc.get_trades, ticker, cursor=cursor, limit=1000)
                parsed = [kalshi_parse_print(t) for t in page.get("trades", [])]
                if parsed:
                    inserted_here += store.insert_trade_prints(conn, parsed)
                cursor = page.get("cursor") or None
                if not cursor:
                    break
        except httpx.HTTPError as e:
            # Per-market failure containment: earlier pages for this market are
            # already committed (insert_trade_prints commits per page). Leaving
            # them in place would make the next run's >=1-row idempotency check
            # permanently treat this market as done with pages missing, so
            # delete the partial rows and count the market as not-covered --
            # it re-enters the query next run, same retry-next-run semantics
            # as the retention-gap (zero-print) markets. HTTPError (not just
            # HTTPStatusError) so TransportError subclasses -- ReadTimeout,
            # ConnectError, RemoteProtocolError -- are contained too; those
            # carry no .response, hence the None-safe status extraction.
            resp = getattr(e, "response", None)
            reason = f"HTTP {resp.status_code}" if resp is not None else type(e).__name__
            conn.execute("DELETE FROM trade_prints WHERE ticker=?", (ticker,))
            conn.commit()
            log.warning("prints backfill: %s on %s mid-pagination; "
                        "partial prints rolled back, market retried next run",
                        reason, ticker)
            markets_empty += 1
            continue
        if inserted_here:
            markets_done += 1
            prints_inserted += inserted_here
        else:
            markets_empty += 1
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return markets_done, prints_inserted, markets_empty
