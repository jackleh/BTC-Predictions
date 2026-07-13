import datetime as dt
import json
import math
import statistics
from statistics import NormalDist

def compute_move_stats(conn, source="binance", horizon_min=15) -> dict:
    step = horizon_min * 60
    rows = conn.execute(
        "SELECT ts, close FROM candles WHERE source=? AND ts % ? = 0 ORDER BY ts",
        (source, 60)).fetchall()
    by_ts = {r["ts"]: r["close"] for r in rows}
    moves: dict[str, list[float]] = {}
    for ts, px in by_ts.items():
        if ts % step != 0:
            continue
        end = by_ts.get(ts + step)
        if end is None or px <= 0:
            continue
        bps = 1e4 * math.log(end / px)
        hour = str(dt.datetime.fromtimestamp(ts, dt.UTC).hour)
        moves.setdefault(hour, []).append(bps)
        moves.setdefault("_all", []).append(bps)
    buckets = {}
    for k, v in moves.items():
        if len(v) < 2:
            continue
        buckets[k] = {"n": len(v),
                      "mean_bps": statistics.fmean(v),
                      "std_bps": statistics.pstdev(v),
                      "mean_abs_bps": statistics.fmean(abs(x) for x in v),
                      "p_up": sum(1 for x in v if x > 0) / len(v)}
    if "_all" not in buckets:
        raise ValueError("insufficient candle data for move stats "
                         f"(need >=2 aligned 15-min intervals for source '{source}')")
    return {"horizon_min": horizon_min, "buckets": buckets}

def save_stats(stats: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(stats, f)

def load_stats(path: str) -> dict:
    with open(path) as f:
        return json.load(f)

def _bucket(stats: dict, hour: int) -> dict:
    b = stats["buckets"].get(str(hour))
    if b and b["n"] >= 100:
        return b
    return stats["buckets"]["_all"]

def baseline_prob(stats: dict, hour: int, delta_bps: float = 0.0,
                  minutes_left: float | None = None) -> float:
    b = _bucket(stats, hour)
    horizon = stats["horizon_min"]
    frac = 1.0 if minutes_left is None else max(minutes_left, 0.1) / horizon
    mu = b["mean_bps"] * frac
    sd = max(b["std_bps"], 1e-9) * math.sqrt(frac)
    return 1.0 - NormalDist(mu, sd).cdf(delta_bps)

def typical_move_bps(stats: dict, hour: int) -> float:
    return _bucket(stats, hour)["mean_abs_bps"]
