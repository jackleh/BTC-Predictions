import numpy as np
from . import features

def build(conn, source="binance", horizon_min=15, start_ts=None, end_ts=None):
    rows = conn.execute(
        "SELECT ts, close FROM candles WHERE source=? ORDER BY ts", (source,)).fetchall()
    closes = [(r["ts"], r["close"]) for r in rows]
    by_ts = dict(closes)
    h = horizon_min * 60
    X, y, ts_out = [], [], []
    for i, (t, px) in enumerate(closes):
        if t % h != 0 or i < 60:
            continue
        if start_ts and t < start_ts or end_ts and t > end_ts:
            continue
        fut = by_ts.get(t + h)
        if fut is None:
            continue
        f = features.build_features(closes[i - 60:i + 1])
        if f is None:
            continue
        X.append(features.vector(f))
        y.append(1 if fut >= px else 0)  # ties resolve YES per Kalshi rules
        ts_out.append(t)
    return np.array(X), np.array(y), np.array(ts_out)

def walk_forward_splits(ts, train_days=540, val_days=30):
    day = 86400
    t0, t1 = int(ts.min()), int(ts.max())
    splits = []
    val_start = t0 + train_days * day
    while val_start + val_days * day <= t1 + 1:
        tr = np.where((ts >= val_start - train_days * day) & (ts < val_start))[0]
        va = np.where((ts >= val_start) & (ts < val_start + val_days * day))[0]
        if len(tr) > 100 and len(va) > 20:
            splits.append((tr, va))
        val_start += val_days * day
    return splits
