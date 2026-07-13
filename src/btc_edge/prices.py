import datetime as dt
import httpx
from .store import Candle

_CB = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
_KR = "https://api.kraken.com/0/public/OHLC"

def _iso(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts, dt.UTC).isoformat()

def fetch_coinbase_1m(client: httpx.Client, start_ts: int, end_ts: int) -> list[Candle]:
    r = client.get(_CB, params={"granularity": "60", "start": _iso(start_ts), "end": _iso(end_ts)})
    r.raise_for_status()
    rows = sorted(r.json(), key=lambda x: x[0])
    return [Candle("coinbase", int(t), float(o), float(h), float(lo), float(c), float(v))
            for t, lo, h, o, c, v in rows]

def fetch_kraken_last_close(client: httpx.Client) -> tuple[int, float]:
    r = client.get(_KR, params={"pair": "XBTUSD", "interval": "1"})
    r.raise_for_status()
    data = r.json()
    if data.get("error"):
        raise RuntimeError(f"kraken error: {data['error']}")
    result = data["result"]
    rows = next(v for k, v in result.items() if k != "last")
    row = rows[-2] if len(rows) >= 2 else rows[-1]
    return int(row[0]), float(row[4])

def divergence_bps(a: float, b: float) -> float:
    return abs(a - b) / ((a + b) / 2) * 1e4

def completed_only(candles: list[Candle], now_ts: int) -> list[Candle]:
    """Drop any candle for the in-progress minute bucket (ts >= the current
    minute boundary). Coinbase's public candles endpoint can return a partial,
    still-forming bucket for the current minute; because insert_candles uses
    INSERT OR IGNORE on the (source, ts) primary key, storing that partial
    value would permanently freeze it in place — a later fetch of the same
    now-completed bucket would silently be ignored instead of overwriting it."""
    boundary = (now_ts // 60) * 60
    return [c for c in candles if c.ts < boundary]

def backfill_coinbase(client: httpx.Client, conn, start_ts: int, end_ts: int) -> int:
    """Paginate 300-candle windows into the candles table. Returns rows inserted."""
    from . import store
    total, cur = 0, start_ts
    while cur <= end_ts:
        chunk_end = min(cur + 300 * 60 - 60, end_ts)
        total += store.insert_candles(conn, fetch_coinbase_1m(client, cur, chunk_end))
        cur = chunk_end + 60
    return total
