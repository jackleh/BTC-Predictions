import json
import numpy as np
import pytest
from btc_edge import shrink

def test_identity_when_deviations_informative():
    """If resid == d exactly (deviations perfectly informative), the map is
    ~identity and shrunk predictions equal raw ones."""
    rng = np.random.default_rng(7)
    d = rng.uniform(-0.3, 0.3, 4000)
    art = shrink.fit_deviation_map(d, d.copy(), n_oof=4000, pin_ts=123)
    for dev in (-0.2, -0.05, 0.0, 0.05, 0.2):
        assert shrink.apply_map(art, 0.5 + dev, 0.5) == pytest.approx(0.5 + dev, abs=0.02)

def test_full_shrink_when_pure_noise():
    """If resid is centered noise independent of d, the map ~flattens to 0
    and shrunk predictions collapse to mid."""
    rng = np.random.default_rng(11)
    d = rng.uniform(-0.3, 0.3, 4000)
    resid = rng.normal(0, 0.05, 4000)
    art = shrink.fit_deviation_map(d, resid, n_oof=4000, pin_ts=123)
    for dev in (-0.2, 0.1, 0.25):
        assert shrink.apply_map(art, 0.5 + dev, 0.5) == pytest.approx(0.5, abs=0.03)

def test_zero_deviation_anchored_exactly():
    rng = np.random.default_rng(3)
    d = rng.uniform(-0.3, 0.3, 1000)
    resid = 0.5 * d + rng.normal(0.02, 0.05, 1000)   # biased noise
    art = shrink.fit_deviation_map(d, resid, n_oof=1000, pin_ts=1)
    assert shrink.apply_map(art, 0.42, 0.42) == 0.42  # d=0 -> mid, bit-exact

def test_flat_extrapolation_and_clip():
    art = {"x": [-0.1, 0.0, 0.1], "y": [-0.05, 0.0, 0.05],
           "n_oof": 3, "pin_ts": 1, "fitted_at": "t"}
    # beyond fitted range: clamps to end value (0.05), not extended slope
    assert shrink.apply_map(art, 0.95, 0.50) == pytest.approx(0.55)
    # clip bounds
    assert shrink.apply_map(art, 1.0, 0.98) == pytest.approx(0.99)
    # real clip engagement: raw values land OUTSIDE [0.01, 0.99], so np.clip
    # must actively clamp (deleting the clip makes these fail red).
    # high side: dev = interp(0.53) = 0.05 (flat), raw = 0.97 + 0.05 = 1.02
    assert shrink.apply_map(art, 1.5, 0.97) == 0.99
    # low side: dev = interp(-0.015) = -0.0075, raw = 0.015 - 0.0075 = 0.0075
    assert shrink.apply_map(art, 0.0, 0.015) == 0.01

def test_scale_default_identity():
    """An artifact without a scale key behaves exactly like scale=1.0."""
    art = {"x": [-0.1, 0.0, 0.1], "y": [-0.05, 0.0, 0.05],
           "n_oof": 3, "pin_ts": 1, "fitted_at": "t"}
    scaled = dict(art, scale=1.0)
    for p_hat, mid in ((0.55, 0.50), (0.30, 0.42), (0.95, 0.50)):
        assert shrink.apply_map(art, p_hat, mid) == shrink.apply_map(scaled, p_hat, mid)

def test_scale_zero_collapses_to_mid():
    art = {"x": [-0.1, 0.0, 0.1], "y": [-0.05, 0.0, 0.05],
           "n_oof": 3, "pin_ts": 1, "fitted_at": "t", "scale": 0.0}
    for p_hat, mid in ((0.55, 0.50), (0.30, 0.42), (0.95, 0.60)):
        assert shrink.apply_map(art, p_hat, mid) == pytest.approx(mid)

def test_scale_half_halves_deviation():
    art = {"x": [-0.1, 0.0, 0.1], "y": [-0.05, 0.0, 0.05],
           "n_oof": 3, "pin_ts": 1, "fitted_at": "t", "scale": 0.5}
    # dev = interp(0.05) = 0.025, scaled = 0.0125
    assert shrink.apply_map(art, 0.55, 0.50) == pytest.approx(0.5125)

def test_scale_respects_clip():
    art = {"x": [-0.1, 0.0, 0.1], "y": [-0.05, 0.0, 0.05],
           "n_oof": 3, "pin_ts": 1, "fitted_at": "t", "scale": 0.5}
    # raw = 0.97 + 0.5*0.05 = 0.995 -> clipped to 0.99
    assert shrink.apply_map(art, 1.5, 0.97) == 0.99

def test_save_load_roundtrip(tmp_path):
    art = shrink.fit_deviation_map(np.array([-0.1, 0.0, 0.1]),
                                   np.array([-0.02, 0.0, 0.02]), 3, 99)
    shrink.save_map(art, str(tmp_path))
    art2 = shrink.load_map(str(tmp_path))
    assert art2 == json.loads(json.dumps(art))
    assert shrink.load_map(str(tmp_path / "nope")) is None
