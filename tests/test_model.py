import math
import numpy as np
from btc_edge import dataset, model, store, features

def _seed_conn(tmp_path, minutes=3000):
    conn = store.connect(str(tmp_path / "t.db"))
    base = 1704067200  # 2024-01-01, 15-min aligned
    rng = np.random.default_rng(7)
    px, rows = 100.0, []
    for i in range(minutes):
        px *= math.exp(rng.normal(0, 5) / 1e4)
        rows.append(store.Candle("binance", base + i * 60, px, px, px, px, 1.0))
    store.insert_candles(conn, rows)
    return conn

def test_dataset_shapes_and_no_lookahead(tmp_path):
    conn = _seed_conn(tmp_path)
    X, y, ts = dataset.build(conn)
    assert X.shape[1] == len(features.FEATURE_NAMES)
    assert len(X) == len(y) == len(ts) > 100
    assert all(t % 900 == 0 for t in ts)
    assert set(np.unique(y)) <= {0, 1}

def test_walk_forward_no_overlap():
    ts = np.arange(0, 86400 * 100, 900)
    splits = dataset.walk_forward_splits(ts, train_days=30, val_days=10)
    assert len(splits) >= 3
    for tr, va in splits:
        assert ts[tr].max() < ts[va].min()

def test_train_and_predict_roundtrip(tmp_path):
    conn = _seed_conn(tmp_path)
    X, y, ts = dataset.build(conn)
    version = model.train(X, y, ts, str(tmp_path / "m"))
    m = model.load(str(tmp_path / "m"))
    assert m.version == version and m.train_end_ts > 0
    feats = dict(zip(features.FEATURE_NAMES, X[-1]))
    p = m.predict_p_up(feats)
    assert 0.01 <= p <= 0.99

def test_brier_and_calibration():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])
    assert model.brier(y, p) == np.mean((p - y) ** 2)
    table = model.calibration_table(y, p, bins=2)
    assert sum(row["n"] for row in table) == 4
