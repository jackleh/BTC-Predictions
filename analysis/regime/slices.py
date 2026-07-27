"""Pre-registered regime buckets (frozen by the 2026-07-27 plan -- do not
add slices after looking at results)."""
import datetime as dt

import numpy as np


def utc_hour(ts: int) -> int:
    return dt.datetime.fromtimestamp(ts, dt.UTC).hour


def session_of(hour: int) -> str:
    for lo, hi, name in ((0, 6, "00-06"), (6, 12, "06-12"),
                         (12, 18, "12-18"), (18, 24, "18-24")):
        if lo <= hour < hi:
            return name
    raise ValueError(f"bad hour {hour}")


def quintile_edges(xs) -> list:
    return [float(q) for q in np.quantile(np.asarray(xs, float),
                                          [0.2, 0.4, 0.6, 0.8])]


def quintile_bucket(x, edges) -> str:
    for i, e in enumerate(edges):
        if x <= e:
            return f"q{i + 1}"
    return "q5"


def mid_band(mid: float) -> str:
    if mid <= 0.20:
        return "<=0.20"
    if mid <= 0.35:
        return "0.20-0.35"
    if mid <= 0.65:
        return "0.35-0.65"
    if mid <= 0.80:
        return "0.65-0.80"
    return ">0.80"


def spread_band(spread_cents) -> str:
    if spread_cents is None:
        return "unknown"
    if spread_cents <= 2:
        return "1-2"
    if spread_cents <= 5:
        return "3-5"
    if spread_cents <= 10:
        return "6-10"
    return ">10"
