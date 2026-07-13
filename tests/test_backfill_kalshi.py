import os
import httpx
from btc_edge import backfill, store

class FakeKC:
    def __init__(self):
        self.market = {"ticker": "KXBTC15M-26JUL12-1500", "series_ticker": "KXBTC15M",
                       "open_time": "2026-07-12T14:45:00Z", "close_time": "2026-07-12T15:00:00Z",
                       "floor_strike": 118250.5, "result": "yes"}
    def get_markets(self, series_ticker=None, status=None, cursor=None, limit=200):
        return {"markets": [] if cursor else [self.market], "cursor": ""}
    def get_candlesticks(self, series, ticker, start_ts, end_ts, period_interval=1):
        # Live shape (confirmed 2026-07-12 against a real settled KXBTC15M market): nested
        # yes_bid/yes_ask/price dicts carry dollar-denominated STRING fields named
        # "close_dollars" (not the brief-assumed integer-cent "close"), and volume is a
        # fixed-point string field "volume_fp" at the item's top level (not "volume"). The
        # price dict also carries "low_dollars"/"high_dollars" (V2 Task 3) for the candle's
        # intra-period range.
        return [{"end_period_ts": 1783867560,
                 "yes_bid": {"close_dollars": "0.4700"}, "yes_ask": {"close_dollars": "0.5200"},
                 "price": {"close_dollars": "0.5000", "low_dollars": "0.4400",
                          "high_dollars": "0.5600"},
                 "volume_fp": "120.00"}]

def test_parse_market_row():
    kc = FakeKC()
    row = backfill.parse_market_row(kc.market)
    assert row["ticker"] == "KXBTC15M-26JUL12-1500"
    assert row["close_ts"] == 1783868400  # 2026-07-12T15:00:00Z
    assert row["strike"] == 118250.5 and row["result"] == "yes"

def test_backfill_kalshi(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    n_markets, n_candles = backfill.backfill_kalshi(FakeKC(), conn, "KXBTC15M")
    assert (n_markets, n_candles) == (1, 1)
    row = conn.execute("SELECT yes_low, yes_high FROM kalshi_candles").fetchone()
    assert (row["yes_low"], row["yes_high"]) == (44, 56)
    # idempotent second run adds nothing
    n_markets, n_candles = backfill.backfill_kalshi(FakeKC(), conn, "KXBTC15M")
    assert n_candles == 0

def test_cs_row_converts_dollar_strings_to_cents():
    # Real candlestick items nest dollar-string prices under "close_dollars" and volume under
    # "volume_fp" (fixed-point string) -- not the brief's assumed integer-cent "close"/"volume".
    # price also carries low_dollars/high_dollars (V2 Task 3).
    item = {"end_period_ts": 1783867560,
            "yes_bid": {"close_dollars": "0.4700"}, "yes_ask": {"close_dollars": "0.5200"},
            "price": {"close_dollars": "0.5000", "low_dollars": "0.4400", "high_dollars": "0.5600"},
            "volume_fp": "120.00"}
    row = backfill._cs_row("TICK", item)
    assert row == ("TICK", 1783867560, 47, 52, 50, 120, 44, 56)

def test_cs_row_none_safe_when_price_missing():
    # Guard the None-safety the brief calls out explicitly: an item with no "price" dict at
    # all (or a price dict missing low/high) must not raise -- yes_close/yes_low/yes_high
    # should all come back None rather than a KeyError/AttributeError.
    item = {"end_period_ts": 1783867560, "yes_bid": {"close_dollars": "0.4700"},
            "yes_ask": {"close_dollars": "0.5200"}, "volume_fp": "120.00"}
    row = backfill._cs_row("TICK", item)
    assert row == ("TICK", 1783867560, 47, 52, None, 120, None, None)

def test_refresh_repulls_null_lows(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    kc = FakeKC()
    ticker = kc.market["ticker"]
    store.upsert_kalshi_market(
        conn, ticker=ticker, series="KXBTC15M",
        open_ts=backfill.to_epoch(kc.market["open_time"]),
        close_ts=backfill.to_epoch(kc.market["close_time"]),
        strike=kc.market["floor_strike"], result=kc.market["result"], raw_json="{}")
    # Legacy 6-field candle row (pre-V2-Task-3 shape) -- yes_low/yes_high NULL by omission.
    conn.execute(
        "INSERT INTO kalshi_candles(ticker, ts, yes_bid, yes_ask, yes_close, volume) "
        "VALUES(?,?,?,?,?,?)", (ticker, 1783867560, 47, 52, 50, 120))
    conn.commit()
    n = backfill.refresh_kalshi_candles(kc, conn, "KXBTC15M")
    assert n == 1
    row = conn.execute("SELECT yes_low, yes_high FROM kalshi_candles WHERE ticker=?",
                       (ticker,)).fetchone()
    assert (row["yes_low"], row["yes_high"]) == (44, 56)
    # Idempotent: already-refreshed markets (yes_low no longer NULL) are skipped.
    assert backfill.refresh_kalshi_candles(kc, conn, "KXBTC15M") == 0

def test_refresh_skips_404_market_without_losing_its_rows(tmp_path):
    # Live discovery (2026-07-13, real refresh run against api.elections.kalshi.com):
    # the candlesticks endpoint 404s for a market whose data aged out of Kalshi's retention
    # window one day after the original historical backfill had successfully pulled it
    # (KXBTC15M-26MAY071945-45, near the ~2.2-month-old start of available history --
    # see config.toml's Task 6 discovery notes). _with_retry only retries 429s (retrying a
    # 404 can't help), so an uncaught 404 previously aborted the entire refresh batch after
    # only partial progress. refresh_kalshi_candles must instead skip that one market --
    # rolling back its just-issued DELETE so its pre-existing (still-NULL-low) rows survive
    # untouched -- and keep refreshing the rest of the batch.
    conn = store.connect(str(tmp_path / "t.db"))
    kc = FakeKC()
    ok_ticker = kc.market["ticker"]
    expired_ticker = "KXBTC15M-26MAY071945-45"
    for ticker in (ok_ticker, expired_ticker):
        store.upsert_kalshi_market(
            conn, ticker=ticker, series="KXBTC15M",
            open_ts=backfill.to_epoch(kc.market["open_time"]),
            close_ts=backfill.to_epoch(kc.market["close_time"]),
            strike=kc.market["floor_strike"], result=kc.market["result"], raw_json="{}")
        conn.execute(
            "INSERT INTO kalshi_candles(ticker, ts, yes_bid, yes_ask, yes_close, volume) "
            "VALUES(?,?,?,?,?,?)", (ticker, 1783867560, 47, 52, 50, 120))
    conn.commit()

    real_get = kc.get_candlesticks
    def flaky_get(series, ticker, start_ts, end_ts, period_interval=1):
        if ticker == expired_ticker:
            req = httpx.Request("GET", "https://api.elections.kalshi.com/x")
            resp = httpx.Response(404, request=req)
            raise httpx.HTTPStatusError("404", request=req, response=resp)
        return real_get(series, ticker, start_ts, end_ts, period_interval)
    kc.get_candlesticks = flaky_get

    n = backfill.refresh_kalshi_candles(kc, conn, "KXBTC15M")
    assert n == 1  # only ok_ticker's row was refreshed
    ok_row = conn.execute("SELECT yes_low, yes_high FROM kalshi_candles WHERE ticker=?",
                          (ok_ticker,)).fetchone()
    assert (ok_row["yes_low"], ok_row["yes_high"]) == (44, 56)
    # The 404'd market's original row must survive untouched, not silently lost.
    expired_row = conn.execute(
        "SELECT yes_bid, yes_ask, yes_close, volume, yes_low, yes_high "
        "FROM kalshi_candles WHERE ticker=?", (expired_ticker,)).fetchone()
    assert (expired_row["yes_bid"], expired_row["yes_ask"], expired_row["yes_close"],
            expired_row["volume"], expired_row["yes_low"], expired_row["yes_high"]) == \
           (47, 52, 50, 120, None, None)

def test_backfill_kalshi_checkpoints_wal(tmp_path):
    # FIX 5: bulk backfill/refresh runs against the live DB (WAL mode) grew
    # the WAL to 395MB in a real incident, causing ~20 "database is locked"
    # errors and a skipped daemon mark. A wal_checkpoint(TRUNCATE) at the end
    # of each bulk operation keeps the WAL small instead of relying on
    # SQLite's default auto-checkpoint threshold (1000 pages), which a small
    # per-call write volume like this may never even reach.
    db_path = str(tmp_path / "t.db")
    conn = store.connect(db_path)
    backfill.backfill_kalshi(FakeKC(), conn, "KXBTC15M")
    wal_path = db_path + "-wal"
    assert os.path.exists(wal_path)
    assert os.path.getsize(wal_path) == 0

def test_refresh_kalshi_candles_checkpoints_wal(tmp_path):
    db_path = str(tmp_path / "t.db")
    conn = store.connect(db_path)
    kc = FakeKC()
    ticker = kc.market["ticker"]
    store.upsert_kalshi_market(
        conn, ticker=ticker, series="KXBTC15M",
        open_ts=backfill.to_epoch(kc.market["open_time"]),
        close_ts=backfill.to_epoch(kc.market["close_time"]),
        strike=kc.market["floor_strike"], result=kc.market["result"], raw_json="{}")
    conn.execute(
        "INSERT INTO kalshi_candles(ticker, ts, yes_bid, yes_ask, yes_close, volume) "
        "VALUES(?,?,?,?,?,?)", (ticker, 1783867560, 47, 52, 50, 120))
    conn.commit()
    backfill.refresh_kalshi_candles(kc, conn, "KXBTC15M")
    wal_path = db_path + "-wal"
    assert os.path.exists(wal_path)
    assert os.path.getsize(wal_path) == 0

def test_refresh_empty_response_preserves_old_rows(tmp_path):
    # Review finding (Critical): a 200 OK with ZERO candlestick items is not a 404, so the
    # 404 guard doesn't fire -- and insert_kalshi_candles(conn, []) commits unconditionally,
    # which would commit the pending DELETE with no replacement rows, permanently erasing
    # that market's candles. The refresh must treat an empty response like the 404 case:
    # roll back the DELETE, keep the legacy (still-NULL-low) rows, and move on.
    conn = store.connect(str(tmp_path / "t.db"))
    kc = FakeKC()
    ok_ticker = kc.market["ticker"]
    empty_ticker = "KXBTC15M-26MAY080000-00"
    for ticker in (ok_ticker, empty_ticker):
        store.upsert_kalshi_market(
            conn, ticker=ticker, series="KXBTC15M",
            open_ts=backfill.to_epoch(kc.market["open_time"]),
            close_ts=backfill.to_epoch(kc.market["close_time"]),
            strike=kc.market["floor_strike"], result=kc.market["result"], raw_json="{}")
        conn.execute(
            "INSERT INTO kalshi_candles(ticker, ts, yes_bid, yes_ask, yes_close, volume) "
            "VALUES(?,?,?,?,?,?)", (ticker, 1783867560, 47, 52, 50, 120))
    conn.commit()

    real_get = kc.get_candlesticks
    def empty_get(series, ticker, start_ts, end_ts, period_interval=1):
        if ticker == empty_ticker:
            return []  # 200 OK, zero items -- NOT an HTTP error
        return real_get(series, ticker, start_ts, end_ts, period_interval)
    kc.get_candlesticks = empty_get

    n = backfill.refresh_kalshi_candles(kc, conn, "KXBTC15M")
    assert n == 1  # only ok_ticker's row was refreshed; empty_ticker contributed 0
    # The empty-response market's original row must STILL EXIST, unchanged, lows still NULL.
    old_row = conn.execute(
        "SELECT yes_bid, yes_ask, yes_close, volume, yes_low, yes_high "
        "FROM kalshi_candles WHERE ticker=?", (empty_ticker,)).fetchone()
    assert old_row is not None
    assert (old_row["yes_bid"], old_row["yes_ask"], old_row["yes_close"],
            old_row["volume"], old_row["yes_low"], old_row["yes_high"]) == \
           (47, 52, 50, 120, None, None)
