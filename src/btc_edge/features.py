import datetime as dt
import math
import statistics

FEATURE_NAMES = ["ret_1m", "ret_5m", "ret_15m", "ret_30m", "ret_60m",
                 "vol_15m", "vol_60m", "vol_ratio", "mom_15m", "mom_60m",
                 "range_pos_60m", "hour_sin", "hour_cos", "dow"]

def build_features(closes: list[tuple[int, float]]) -> dict | None:
    if len(closes) < 61:
        return None
    closes = closes[-61:]
    ts = [t for t, _ in closes]
    px = [p for _, p in closes]
    if any(b - a != 60 for a, b in zip(ts, ts[1:])):
        return None
    def lret_bps(k: int) -> float:
        return 1e4 * math.log(px[-1] / px[-1 - k])
    rets1 = [1e4 * math.log(b / a) for a, b in zip(px, px[1:])]  # 60 one-minute rets
    def vol(k: int) -> float:
        window = rets1[-k:]
        return statistics.pstdev(window)
    def mom(k: int) -> float:
        sma = sum(px[-k:]) / k
        return 1e4 * (px[-1] / sma - 1)
    hi, lo = max(px), min(px)
    range_pos = 0.5 if hi == lo else (px[-1] - lo) / (hi - lo)
    t = dt.datetime.fromtimestamp(ts[-1], dt.UTC)
    hour = t.hour + t.minute / 60
    v15, v60 = vol(15), vol(60)
    return {"ret_1m": lret_bps(1), "ret_5m": lret_bps(5), "ret_15m": lret_bps(15),
            "ret_30m": lret_bps(30), "ret_60m": lret_bps(60),
            "vol_15m": v15, "vol_60m": v60,
            "vol_ratio": (v15 / v60) if v60 > 1e-11 else 1.0,
            "mom_15m": mom(15), "mom_60m": mom(60),
            "range_pos_60m": range_pos,
            "hour_sin": math.sin(2 * math.pi * hour / 24),
            "hour_cos": math.cos(2 * math.pi * hour / 24),
            "dow": float(t.weekday())}

def vector(feats: dict) -> list[float]:
    return [feats[k] for k in FEATURE_NAMES]
