import datetime as dt
import math
import numpy as np
from . import features, movestats, store
from . import flow

V2_FEATURE_NAMES = features.FEATURE_NAMES + ["delta_bps", "minutes_left",
                                             "market_mid", "baseline_p"]
V2_FLOW_FEATURE_NAMES = V2_FEATURE_NAMES + flow.FLOW_FEATURE_NAMES

def sample_features(conn, stats: dict, mkt_row, minute_ts: int,
                    price_source="binance", flow=False,
                    series="KXBTC15M") -> dict | None:
    """Assemble v2 (market-anchored) features for one (market, minute) sample.

    Shared by build_v2 (training, walks every settled market/minute) and
    replay_v2.run_maker_replay (walks minutes live-style, minute by minute)
    so both apply identical feature-assembly and leakage rules. Returns None
    if the Kalshi quote or the trailing 61-minute price window at minute_ts
    is unavailable -- caller should skip that minute.

    Args:
        mkt_row: a kalshi_markets row (or mapping) with ticker, close_ts, strike.
        flow: when True, adds the 9 flow.FLOW_FEATURE_NAMES keys computed
            from trade_prints for `series`/mkt_row["ticker"] (see flow.py).
    """
    c = conn.execute(
        "SELECT * FROM kalshi_candles WHERE ticker=? AND ts=?",
        (mkt_row["ticker"], minute_ts)).fetchone()
    if c is None or c["yes_bid"] is None or c["yes_ask"] is None:
        return None
    closes = store.recent_closes(conn, price_source, minute_ts, 61)
    f = features.build_features(closes) if len(closes) == 61 else None
    if f is None or closes[-1][0] != minute_ts:
        return None
    px = closes[-1][1]
    strike = mkt_row["strike"]
    if px <= 0 or strike <= 0:
        return None
    delta = 1e4 * math.log(px / strike)
    mins_left = (mkt_row["close_ts"] - minute_ts) / 60
    hour = dt.datetime.fromtimestamp(minute_ts, dt.UTC).hour
    f2 = dict(f)
    f2["delta_bps"] = delta
    f2["minutes_left"] = mins_left
    f2["market_mid"] = (c["yes_bid"] + c["yes_ask"]) / 200
    f2["baseline_p"] = movestats.baseline_prob(stats, hour, -delta, mins_left)
    if flow:
        from . import flow as flow_mod
        open_ts = mkt_row["close_ts"] - 900
        f2.update(flow_mod.flow_features(conn, series, mkt_row["ticker"],
                                         open_ts, minute_ts, f2["market_mid"]))
    return f2

def build_v2(conn, stats: dict, price_source="binance", minute_lo=1, minute_hi=13,
            flow=False, max_close_ts=None, series="KXBTC15M"):
    X, y, split_ts, meta = [], [], [], []
    names = V2_FLOW_FEATURE_NAMES if flow else V2_FEATURE_NAMES
    query = """SELECT ticker, close_ts, strike, result FROM kalshi_markets
               WHERE result IN ('yes','no') AND strike IS NOT NULL"""
    params: list = []
    if max_close_ts is not None:
        query += " AND close_ts <= ?"
        params.append(max_close_ts)
    query += " ORDER BY close_ts"
    markets = conn.execute(query, params).fetchall()
    for mkt in markets:
        open_ts = mkt["close_ts"] - 900
        for m in range(minute_lo, minute_hi + 1):
            ts = open_ts + m * 60
            f2 = sample_features(conn, stats, mkt, ts, price_source,
                                 flow=flow, series=series)
            if f2 is None:
                continue
            X.append([f2[k] for k in names])
            y.append(1 if mkt["result"] == "yes" else 0)
            split_ts.append(mkt["close_ts"])
            meta.append((mkt["ticker"], ts))
    return np.array(X), np.array(y), np.array(split_ts), meta
