import math
from statistics import NormalDist
import pytest
from btc_edge import movestats, store

def test_compute_and_baseline(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    # Build 4 hours of synthetic minutes: first 2h rise 1bp/min, next 2h fall 1bp/min,
    # via a cumulative walk so every 15-min interval moves exactly ±15 bps.
    base = 1783857600  # 15-min-aligned UTC timestamp (2026-07-12 12:00:00Z)
    rows, cum = [], 0.0
    for i in range(240):
        px = 100.0 * math.exp(cum / 1e4)
        rows.append(store.Candle("binance", base + i * 60, px, px, px, px, 1.0))
        cum += 1.0 if i < 120 else -1.0
    store.insert_candles(conn, rows)
    stats = movestats.compute_move_stats(conn)
    assert stats["horizon_min"] == 15
    allb = stats["buckets"]["_all"]
    assert allb["n"] >= 14
    assert allb["mean_abs_bps"] == pytest.approx(15.0, rel=0.05)

def test_baseline_prob_math():
    stats = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
             "std_bps": 10.0, "mean_abs_bps": 8.0, "p_up": 0.5}}}
    # P(move > 0) with zero mean = 0.5
    assert movestats.baseline_prob(stats, hour=3) == pytest.approx(0.5)
    # P(move > -10bps) with std 10 = CDF(1) ≈ 0.8413
    p = movestats.baseline_prob(stats, hour=3, delta_bps=-10.0)
    assert p == pytest.approx(NormalDist().cdf(1.0), abs=1e-3)
    # half the time left → std shrinks by sqrt(0.5)
    p2 = movestats.baseline_prob(stats, hour=3, delta_bps=-10.0, minutes_left=7.5)
    assert p2 > p

def test_insufficient_data_raises(tmp_path):
    conn = store.connect(str(tmp_path / "empty.db"))
    with pytest.raises(ValueError, match="insufficient candle data"):
        movestats.compute_move_stats(conn)

def test_typical_move_fallback():
    stats = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0, "std_bps": 10,
             "mean_abs_bps": 8.0, "p_up": 0.5},
             "5": {"n": 3, "mean_bps": 0, "std_bps": 1, "mean_abs_bps": 1.0, "p_up": 0.5}}}
    assert movestats.typical_move_bps(stats, 5) == 8.0  # n<100 → fallback
