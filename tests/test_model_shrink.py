import numpy as np
import pytest
from btc_edge import model as model_mod, shrink

def _tiny_dataset(n=400, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = (X[:, 0] + rng.normal(0, 0.5, n) > 0).astype(int)
    ts = np.arange(n) * 86400 // 4 + 1_700_000_000   # ~100 days span
    return X, y, ts

def test_train_oof_capture_disjoint(tmp_path):
    X, y, ts = _tiny_dataset()
    oof = {}
    model_mod.train(X, y, ts, str(tmp_path), feature_names=["a", "b", "c"],
                    train_days=30, val_days=7, oof_out=oof)
    assert len(oof["idx"]) > 0 and len(oof["idx"]) == len(oof["p_cal"])
    # OOF purity: no shrink-fit row is among the final iso's fit rows
    assert not set(oof["idx"]) & set(oof["final_va_idx"])
    # calibrated to serve range
    assert oof["p_cal"].min() >= 0.01 and oof["p_cal"].max() <= 0.99

def test_train_without_oof_kwarg_unchanged(tmp_path):
    X, y, ts = _tiny_dataset()
    v = model_mod.train(X, y, ts, str(tmp_path), feature_names=["a", "b", "c"],
                        train_days=30, val_days=7)
    assert v.startswith("v")   # plain call still works, no oof side effects

def test_model_applies_shrink_when_present(tmp_path):
    X, y, ts = _tiny_dataset()
    model_mod.train(X, y, ts, str(tmp_path),
                    feature_names=["a", "b", "market_mid"],
                    train_days=30, val_days=7)
    m_plain = model_mod.load(str(tmp_path))
    feats = {"a": 0.5, "b": -0.2, "market_mid": 0.5}
    p_plain = m_plain.predict_p_up(feats)
    # full-shrink map: every deviation collapses to mid
    shrink.save_map({"x": [-1.0, 1.0], "y": [0.0, 0.0],
                     "n_oof": 1, "pin_ts": 1, "fitted_at": "t"}, str(tmp_path))
    m_shrunk = model_mod.load(str(tmp_path))
    assert m_shrunk.predict_p_up(feats) == pytest.approx(0.5)
    # identity map: byte-equal to plain prediction
    shrink.save_map({"x": [-1.0, 1.0], "y": [-1.0, 1.0],
                     "n_oof": 1, "pin_ts": 1, "fitted_at": "t"}, str(tmp_path))
    m_ident = model_mod.load(str(tmp_path))
    # abs=2e-8, not 1e-12: self._iso.predict(...) returns numpy float32 (xgboost's
    # predict_proba is float32, and sklearn's IsotonicRegression preserves that dtype
    # into y_thresholds_). When p_plain saturates the fitted y_max=0.99 boundary,
    # predict_p_up's np.clip(float32_scalar, 0.01, 0.99) casts the bounds to float32
    # (0.9900000095367432), while shrink.apply_map's np.clip(mid+dev, 0.01, 0.99) uses
    # genuine float64 bounds (0.9899999999999999911) -- a ~9.5e-9 dtype-boundary
    # artifact, not a logic error. See task-2-sh-report.md for the diagnostic.
    assert m_ident.predict_p_up(feats) == pytest.approx(p_plain, abs=2e-8)

def test_model_without_shrink_json_byte_identical(tmp_path):
    X, y, ts = _tiny_dataset()
    model_mod.train(X, y, ts, str(tmp_path),
                    feature_names=["a", "b", "market_mid"],
                    train_days=30, val_days=7)
    m = model_mod.load(str(tmp_path))
    assert m._shrink is None
    feats = {"a": 1.1, "b": 0.0, "market_mid": 0.62}
    x = np.array([[feats[k] for k in m._names]])
    raw = float(m._clf.predict_proba(x)[0, 1])
    expect = float(np.clip(m._iso.predict([raw])[0], 0.01, 0.99))
    assert m.predict_p_up(feats) == expect
