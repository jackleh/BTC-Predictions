import datetime as dt
import math
import numpy as np
from . import features, movestats, store

V2_FEATURE_NAMES = features.FEATURE_NAMES + ["delta_bps", "minutes_left",
                                             "market_mid", "baseline_p"]

def build_v2(conn, stats: dict, price_source="binance", minute_lo=1, minute_hi=13):
    X, y, split_ts, meta = [], [], [], []
    markets = conn.execute(
        """SELECT ticker, close_ts, strike, result FROM kalshi_markets
           WHERE result IN ('yes','no') AND strike IS NOT NULL
           ORDER BY close_ts""").fetchall()
    for mkt in markets:
        open_ts = mkt["close_ts"] - 900
        cndls = {r["ts"]: r for r in conn.execute(
            "SELECT * FROM kalshi_candles WHERE ticker=?", (mkt["ticker"],))}
        for m in range(minute_lo, minute_hi + 1):
            ts = open_ts + m * 60
            c = cndls.get(ts)
            if c is None or c["yes_bid"] is None or c["yes_ask"] is None:
                continue
            closes = store.recent_closes(conn, price_source, ts, 61)
            f = features.build_features(closes) if len(closes) == 61 else None
            if f is None or closes[-1][0] != ts:
                continue
            px = closes[-1][1]
            if px <= 0 or mkt["strike"] <= 0:
                continue
            delta = 1e4 * math.log(px / mkt["strike"])
            mins_left = (mkt["close_ts"] - ts) / 60
            hour = dt.datetime.fromtimestamp(ts, dt.UTC).hour
            f2 = dict(f)
            f2["delta_bps"] = delta
            f2["minutes_left"] = mins_left
            f2["market_mid"] = (c["yes_bid"] + c["yes_ask"]) / 200
            f2["baseline_p"] = movestats.baseline_prob(stats, hour, -delta, mins_left)
            X.append([f2[k] for k in V2_FEATURE_NAMES])
            y.append(1 if mkt["result"] == "yes" else 0)
            split_ts.append(mkt["close_ts"])
            meta.append((mkt["ticker"], ts))
    return np.array(X), np.array(y), np.array(split_ts), meta
