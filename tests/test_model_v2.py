import numpy as np
from btc_edge import model
from btc_edge.dataset_v2 import V2_FEATURE_NAMES

def test_train_with_custom_feature_names_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    n = len(V2_FEATURE_NAMES)
    X = rng.normal(size=(600, n))
    y = (X[:, n - 2] + rng.normal(0, .5, 600) > 0).astype(int)  # market_mid-ish signal
    ts = np.repeat(np.arange(50), 12) * 900 + 1_700_000_000     # grouped fake markets
    model.train(X, y, ts, str(tmp_path / "m"), feature_names=V2_FEATURE_NAMES,
                train_days=0, val_days=0)   # falls back to 80/20
    m = model.load(str(tmp_path / "m"))
    p = m.predict_p_up(dict(zip(V2_FEATURE_NAMES, X[-1])))
    assert 0.01 <= p <= 0.99
