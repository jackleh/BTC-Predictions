import math
import pytest
from btc_edge import features

def _steady(n=61, r_bps=1.0, start_ts=1783868400 - 60 * 60):
    # constant 1-bp-per-minute rise; ts ends at 1783868400 (2026-07-12 15:00 UTC, a Sunday)
    return [(start_ts + i * 60, 100.0 * math.exp(i * r_bps / 1e4)) for i in range(n)]

def test_steady_rise_golden():
    f = features.build_features(_steady())
    assert f is not None
    assert f["ret_1m"] == pytest.approx(1.0, abs=1e-6)
    assert f["ret_5m"] == pytest.approx(5.0, abs=1e-6)
    assert f["ret_60m"] == pytest.approx(60.0, abs=1e-6)
    assert f["vol_15m"] == pytest.approx(0.0, abs=1e-6)   # constant returns → zero vol
    assert f["vol_ratio"] == 1.0                          # 0/0 guard
    assert f["range_pos_60m"] == pytest.approx(1.0)       # close is the 60m max
    assert f["mom_15m"] > 0 and f["mom_60m"] > f["mom_15m"]
    assert f["dow"] == 6.0                                # Sunday
    assert f["hour_sin"] == pytest.approx(math.sin(2 * math.pi * 15 / 24))

def test_insufficient_or_gapped():
    assert features.build_features(_steady(n=30)) is None
    rows = _steady()
    rows[40] = (rows[40][0] + 120, rows[40][1])  # 2-min gap
    assert features.build_features(rows) is None

def test_vector_order():
    f = features.build_features(_steady())
    v = features.vector(f)
    assert len(v) == len(features.FEATURE_NAMES)
    assert v[0] == f["ret_1m"]
