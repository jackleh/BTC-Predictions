"""Capture full-precision KXBTC15M trade prints for the final 120s of every
settled market Kalshi still serves (~66-day retention) into a SEPARATE db.

Why not `btc-edge backfill-prints`: it skips any ticker that already has one
print, and the daemon wrote ~2,400 partial prints for every market since July.
It also rounds price to whole cents and time to whole seconds.

Resumable: a market is committed atomically with its `captured` row. Paced
below Kalshi's rate limit because the live daemon shares this IP.

Usage: python -m analysis.snipe.capture_prints
"""
import logging, sqlite3, time
from datetime import datetime
from decimal import Decimal

import httpx

SRC = "/Users/jackleh/BTC-Edge/data/btc_edge.db"
DST = "/Users/jackleh/BTC-Edge/data/snipe_study.db"
URL = "https://api.elections.kalshi.com/trade-api/v2/markets/trades"
WINDOW_S = 120
MIN_GAP, MAX_GAP = 0.30, 3.0
log = logging.getLogger("capture")


def parse(t: dict) -> tuple:
    """-> (trade_id, ticker, ts_us, yes_price_e4, count_e2, taker_side, is_block)"""
    dt = datetime.fromisoformat(t["created_time"].replace("Z", "+00:00"))
    ts_us = int(dt.timestamp()) * 1_000_000 + dt.microsecond
    return (t["trade_id"], t["ticker"], ts_us,
            int(Decimal(t["yes_price_dollars"]) * 10_000),
            int(Decimal(t["count_fp"]) * 100),
            t["taker_side"], int(bool(t.get("is_block_trade"))))


class Pacer:
    """Fixed gap between requests: widens on 429, narrows slowly on success."""
    def __init__(self): self.gap, self.last, self.n429 = 0.40, 0.0, 0
    def wait(self):
        d = self.last + self.gap - time.monotonic()
        if d > 0: time.sleep(d)
        self.last = time.monotonic()
    def ok(self): self.gap = max(MIN_GAP, self.gap * 0.999)
    def limited(self): self.n429 += 1; self.gap = min(MAX_GAP, self.gap * 1.25)


def get(cl, pacer, params):
    for attempt in range(10):
        pacer.wait()
        try:
            r = cl.get(URL, params=params)
            if r.status_code == 429 or r.status_code >= 500:
                if r.status_code == 429: pacer.limited()
                time.sleep(min(60, 2 ** attempt)); continue
            r.raise_for_status(); pacer.ok()
            return r.json()
        except httpx.TransportError:
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"gave up on {params['ticker']}")


def capture(cl, pacer, ticker, close_ts):
    rows, cursor = [], None
    while True:
        p = dict(ticker=ticker, limit=1000, min_ts=close_ts - WINDOW_S, max_ts=close_ts)
        if cursor: p["cursor"] = cursor
        j = get(cl, pacer, p)
        rows += [parse(t) for t in j.get("trades", [])]
        cursor = j.get("cursor")
        if not cursor or not j.get("trades"): return rows


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    src = sqlite3.connect(f"file:{SRC}?mode=ro", uri=True)
    dst = sqlite3.connect(DST); dst.execute("PRAGMA journal_mode=WAL")
    dst.executescript("""
      CREATE TABLE IF NOT EXISTS prints(trade_id TEXT PRIMARY KEY, ticker TEXT NOT NULL,
        ts_us INTEGER NOT NULL, yes_price_e4 INTEGER NOT NULL, count_e2 INTEGER NOT NULL,
        taker_side TEXT, is_block INTEGER NOT NULL);
      CREATE INDEX IF NOT EXISTS ix_prints ON prints(ticker, ts_us);
      CREATE TABLE IF NOT EXISTS captured(ticker TEXT PRIMARY KEY, close_ts INTEGER NOT NULL,
        n INTEGER NOT NULL, captured_ts INTEGER NOT NULL);""")
    now = int(time.time())
    todo = src.execute("""SELECT ticker, close_ts FROM kalshi_markets WHERE result IN ('yes','no')
        AND strike IS NOT NULL AND close_ts > ? AND close_ts < ? ORDER BY close_ts""",
        (now - 67 * 86400, now - 600)).fetchall()
    done = {r[0] for r in dst.execute("SELECT ticker FROM captured WHERE n > 0")}
    todo = [m for m in todo if m[0] not in done]
    log.info("to capture: %d (already done: %d)", len(todo), len(done))
    pacer, t0, total, empty, failed = Pacer(), time.time(), 0, 0, 0
    with httpx.Client(timeout=30) as cl:
        for i, (ticker, close_ts) in enumerate(todo, 1):
            try:
                rows = capture(cl, pacer, ticker, close_ts)
            except (RuntimeError, httpx.HTTPStatusError) as e:
                failed += 1; log.warning("FAILED %s: %s", ticker, e); continue
            with dst:
                dst.executemany("INSERT OR IGNORE INTO prints VALUES(?,?,?,?,?,?,?)", rows)
                dst.execute("INSERT OR REPLACE INTO captured VALUES(?,?,?,?)",
                            (ticker, close_ts, len(rows), int(time.time())))
            total += len(rows); empty += not rows
            if i % 50 == 0:
                el = time.time() - t0
                log.info("%d/%d markets, %d prints, %d empty, %d failed, gap %.2fs, 429s %d, eta %.1fh",
                         i, len(todo), total, empty, failed, pacer.gap, pacer.n429,
                         el / i * (len(todo) - i) / 3600)
    log.info("DONE markets=%d prints=%d empty=%d failed=%d", len(todo), total, empty, failed)


if __name__ == "__main__":
    main()
