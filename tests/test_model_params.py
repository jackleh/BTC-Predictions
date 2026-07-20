import numpy as np
from btc_edge import model

def _tiny():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 3))
    y = (X[:, 0] + rng.normal(scale=0.5, size=1000) > 0).astype(int)
    ts = np.arange(1000) * 900  # 15-min spacing: ~10.4 days, ~96 points/day
    return X, y, ts

def test_params_override_reaches_every_classifier(monkeypatch, tmp_path):
    captured = []
    real = model.xgb.XGBClassifier
    class Spy(real):
        def __init__(self, **kw):
            captured.append(dict(kw))
            super().__init__(**kw)
    monkeypatch.setattr(model.xgb, "XGBClassifier", Spy)
    X, y, ts = _tiny()
    model.train(X, y, ts, str(tmp_path / "m"), feature_names=["a", "b", "c"],
                train_days=2, val_days=1,
                params={"max_depth": 2, "n_estimators": 5})
    assert captured, "no classifier constructed"
    assert len(captured) >= 2, "fold-loop site never exercised"
    assert all(kw["max_depth"] == 2 and kw["n_estimators"] == 5 for kw in captured)
    # untouched keys keep their _PARAMS values
    assert all(kw["learning_rate"] == model._PARAMS["learning_rate"] for kw in captured)

def test_default_path_uses_base_params(monkeypatch, tmp_path):
    captured = []
    real = model.xgb.XGBClassifier
    class Spy(real):
        def __init__(self, **kw):
            captured.append(dict(kw))
            super().__init__(**kw)
    monkeypatch.setattr(model.xgb, "XGBClassifier", Spy)
    X, y, ts = _tiny()
    model.train(X, y, ts, str(tmp_path / "m"), feature_names=["a", "b", "c"],
                train_days=2, val_days=1)
    assert captured, "no classifier constructed"
    assert len(captured) >= 2, "fold-loop site never exercised"
    assert all(kw == model._PARAMS for kw in captured)
