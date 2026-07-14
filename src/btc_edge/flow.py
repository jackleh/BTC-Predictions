"""Order-flow features from trade_prints.

One module owns all flow math so training (dataset_v2), replay (via
sample_features), and the live scheduler compute IDENTICAL values from the
same table. Windows are (lo, hi] -- strictly after lo, up to and including
hi -- and nothing at ts > t is ever read (leak rule; see spec 2026-07-14
flow-features design §3). taker_side is the outcome the aggressor BOUGHT.
"""
import math

FLOW_FEATURE_NAMES = [
    "flow_imb_open", "flow_imb_3m", "flow_vol_rate", "flow_print_count",
    "flow_vwap_dev", "flow_last_dev", "flow_last_age_s",
    "flow_prev_imb_close", "flow_prev_volume",
]

def _prints(conn, ticker: str, lo: int, hi: int):
    return conn.execute(
        "SELECT ts, yes_price, count, taker_side FROM trade_prints"
        " WHERE ticker=? AND ts>? AND ts<=? ORDER BY ts",
        (ticker, lo, hi)).fetchall()

def _imbalance(rows) -> float:
    yes_v = sum(r["count"] for r in rows if r["taker_side"] == "yes")
    no_v = sum(r["count"] for r in rows if r["taker_side"] == "no")
    return float(yes_v - no_v) / max(yes_v + no_v, 1)

def flow_features(conn, series: str, ticker: str, open_ts: int, t: int,
                  market_mid: float) -> dict:
    rows = _prints(conn, ticker, open_ts, t)
    total = sum(r["count"] for r in rows)
    mins = max((t - open_ts) / 60.0, 1e-9)
    f = {
        "flow_imb_open": _imbalance(rows),
        "flow_imb_3m": _imbalance([r for r in rows if r["ts"] > t - 180]),
        "flow_vol_rate": total / mins,
        "flow_print_count": float(len(rows)),
        "flow_vwap_dev": 0.0,
        "flow_last_dev": 0.0,
        "flow_last_age_s": 900.0,
        "flow_prev_imb_close": 0.0,
        "flow_prev_volume": 0.0,
    }
    if rows:
        vwap_c = sum(r["yes_price"] * r["count"] for r in rows) / max(total, 1)
        f["flow_vwap_dev"] = vwap_c / 100.0 - market_mid
        f["flow_last_dev"] = rows[-1]["yes_price"] / 100.0 - market_mid
        f["flow_last_age_s"] = float(min(t - rows[-1]["ts"], 900))
    prev = conn.execute(
        "SELECT ticker, close_ts FROM kalshi_markets WHERE series=? AND close_ts=?",
        (series, open_ts)).fetchone()
    if prev is not None:
        close_rows = _prints(conn, prev["ticker"], prev["close_ts"] - 300,
                             prev["close_ts"])
        if close_rows:
            f["flow_prev_imb_close"] = _imbalance(close_rows)
        pv = conn.execute(
            "SELECT COALESCE(SUM(count),0) v FROM trade_prints WHERE ticker=?"
            " AND ts<=?", (prev["ticker"], prev["close_ts"])).fetchone()["v"]
        f["flow_prev_volume"] = math.log1p(float(pv))
    return {k: float(v) for k, v in f.items()}
