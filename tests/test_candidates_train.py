import json
import numpy as np
import pytest
from btc_edge import candidates as CD
from btc_edge.dataset_v2 import V2_FEATURE_NAMES

NOW = 1_790_000_000
SETTINGS = {"eval_days": 21}

def _fake_dataset(n=50):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, len(V2_FEATURE_NAMES)))
    y = rng.integers(0, 2, size=n)
    ts = np.arange(n) * 3600
    def fn(conn, stats, cutoff):
        fn.cutoffs.append(cutoff)
        return X, y, ts, []
    fn.cutoffs = []
    return fn, X, y

def _spy_train(record):
    def fn(X, y, ts, out_dir, feature_names=None, train_days=540,
           val_days=30, oof_out=None, params=None):
        import os
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "model.json"), "w") as f:
            f.write("{}")
        record.append({"out_dir": out_dir, "feature_names": list(feature_names),
                       "train_days": train_days, "val_days": val_days,
                       "params": dict(params or {}), "n_cols": X.shape[1]})
        if oof_out is not None:
            oof_out["idx"] = np.array([], dtype=int)
            oof_out["p_cal"] = np.array([])
        return "vtest"
    return fn

def _cand(name, **kw):
    d = dict(params={}, train_days=180, features="v2", shrink=False)
    d.update(kw)
    return CD.Candidate(name=name, **d)

def test_trains_each_candidate_with_its_axes(tmp_path):
    ds, X, y = _fake_dataset()
    rec = []
    out = CD.train_stage(None, SETTINGS,
        [_cand("a", params={"max_depth": 3}), _cand("b", features="prices")],
        now_ts=NOW, candidates_root=str(tmp_path / "cands"),
        dataset_fn=ds, train_fn=_spy_train(rec))
    assert out["trained"] == ["a", "b"] and out["skipped"] == []
    assert ds.cutoffs == [NOW - 21 * 86400]        # shared cutoff, built once
    assert rec[0]["params"] == {"max_depth": 3}
    assert rec[0]["n_cols"] == len(V2_FEATURE_NAMES)
    # prices preset: only its columns, and matching feature_names
    assert rec[1]["n_cols"] == len(CD.FEATURE_PRESETS["prices"])
    assert rec[1]["feature_names"] == CD.FEATURE_PRESETS["prices"]
    batch = json.load(open(tmp_path / "cands" / "batch.json"))
    assert batch["cutoff"] == NOW - 21 * 86400
    assert batch["candidates"] == ["a", "b"]

def test_idempotent_skip_and_retrain(tmp_path):
    ds, _, _ = _fake_dataset()
    rec = []
    root = str(tmp_path / "cands")
    CD.train_stage(None, SETTINGS, [_cand("a")], now_ts=NOW,
                   candidates_root=root, dataset_fn=ds, train_fn=_spy_train(rec))
    out2 = CD.train_stage(None, SETTINGS, [_cand("a")], now_ts=NOW,
                          candidates_root=root, dataset_fn=ds, train_fn=_spy_train(rec))
    assert out2["skipped"] == ["a"] and len(rec) == 1
    out3 = CD.train_stage(None, SETTINGS, [_cand("a")], now_ts=NOW,
                          candidates_root=root, dataset_fn=ds,
                          train_fn=_spy_train(rec), retrain=True)
    assert out3["trained"] == ["a"] and len(rec) == 2

def test_shrink_skipped_loudly_when_oof_thin(tmp_path):
    ds, _, _ = _fake_dataset()
    rec = []
    out = CD.train_stage(None, SETTINGS, [_cand("a", shrink=True)], now_ts=NOW,
                         candidates_root=str(tmp_path / "c"),
                         dataset_fn=ds, train_fn=_spy_train(rec))
    assert out["shrink_skipped"] == ["a"]
    import os
    assert not os.path.exists(tmp_path / "c" / "a" / "shrink.json")

def test_shrink_fits_when_oof_sufficient(tmp_path):
    n = 1500
    rng = np.random.default_rng(2)
    X = rng.uniform(0.2, 0.8, size=(n, len(V2_FEATURE_NAMES)))
    y = rng.integers(0, 2, size=n)
    ts = np.arange(n) * 3600
    def ds(conn, stats, cutoff):
        return X, y, ts, []
    def train_fn(Xc, yc, tsc, out_dir, feature_names=None, train_days=540,
                 val_days=30, oof_out=None, params=None):
        import os
        os.makedirs(out_dir, exist_ok=True)
        open(os.path.join(out_dir, "model.json"), "w").write("{}")
        oof_out["idx"] = np.arange(n)
        oof_out["p_cal"] = np.clip(rng.uniform(0.2, 0.8, size=n), 0.01, 0.99)
        return "vtest"
    out = CD.train_stage(None, SETTINGS, [_cand("a", shrink=True)], now_ts=NOW,
                         candidates_root=str(tmp_path / "c"),
                         dataset_fn=ds, train_fn=train_fn)
    assert out["shrink_skipped"] == []
    import os
    assert os.path.exists(tmp_path / "c" / "a" / "shrink.json")

def test_retrain_clears_stale_shrink_json_even_when_new_fit_is_thin(tmp_path):
    # A shrink=true candidate that was previously trained (with a shrink.json
    # fit against that OLD model) gets retrained into a thin-OOF situation --
    # the fresh fit is skipped, but the leftover shrink.json (fit against the
    # model that retrain just replaced) must not survive as a stale artifact.
    import os
    root = str(tmp_path / "c")
    out_dir = os.path.join(root, "a")
    os.makedirs(out_dir)
    with open(os.path.join(out_dir, "model.json"), "w") as f:
        f.write("{}")
    with open(os.path.join(out_dir, "shrink.json"), "w") as f:
        f.write('{"stale": true}')
    ds, _, _ = _fake_dataset()
    rec = []
    out = CD.train_stage(None, SETTINGS, [_cand("a", shrink=True)], now_ts=NOW,
                         candidates_root=root, dataset_fn=ds,
                         train_fn=_spy_train(rec), retrain=True)
    assert out["trained"] == ["a"]
    assert out["shrink_skipped"] == ["a"]
    assert not os.path.exists(os.path.join(out_dir, "shrink.json"))

def test_refuses_holdout_root(tmp_path):
    with pytest.raises(ValueError, match="holdout"):
        CD.train_stage(None, SETTINGS, [], now_ts=NOW,
                       candidates_root="models/holdout/cands",
                       dataset_fn=lambda *a: None, train_fn=lambda *a, **k: None)

def test_real_train_integration(tmp_path):
    # One candidate through the REAL model.train on tiny synthetic data.
    ds, _, _ = _fake_dataset(n=200)
    out = CD.train_stage(None, SETTINGS, [_cand("real", params={"n_estimators": 5})],
                         now_ts=NOW, candidates_root=str(tmp_path / "c"),
                         dataset_fn=ds)
    assert out["trained"] == ["real"]
    from btc_edge import model as model_mod
    m = model_mod.load(str(tmp_path / "c" / "real"))
    assert m.feature_names == V2_FEATURE_NAMES
    p = m.predict_p_up({k: 0.0 for k in V2_FEATURE_NAMES})
    assert 0.0 < p < 1.0

def test_val_days_reaches_train(tmp_path):
    ds, _, _ = _fake_dataset()
    rec = []
    CD.train_stage(None, SETTINGS, [_cand("a", val_days=7)], now_ts=NOW,
                   candidates_root=str(tmp_path / "c"),
                   dataset_fn=ds, train_fn=_spy_train(rec))
    assert rec[0]["val_days"] == 7

def test_shrink_scale_written_into_artifact(tmp_path):
    # Same sufficient-OOF setup as test_shrink_fits_when_oof_sufficient, but
    # with a 0.75 scale -- the saved shrink.json must carry it so apply_map
    # (and thus replay + the live harness) applies the scaled deviation.
    import json as json_mod
    import os
    n = 1500
    rng = np.random.default_rng(3)
    X = rng.uniform(0.2, 0.8, size=(n, len(V2_FEATURE_NAMES)))
    y = rng.integers(0, 2, size=n)
    ts = np.arange(n) * 3600
    def ds(conn, stats, cutoff):
        return X, y, ts, []
    def train_fn(Xc, yc, tsc, out_dir, feature_names=None, train_days=540,
                 val_days=30, oof_out=None, params=None):
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "model.json"), "w") as f:
            f.write("{}")
        oof_out["idx"] = np.arange(n)
        oof_out["p_cal"] = np.clip(rng.uniform(0.2, 0.8, size=n), 0.01, 0.99)
        return "vtest"
    out = CD.train_stage(None, SETTINGS,
                         [_cand("a", shrink=True, shrink_scale=0.75)], now_ts=NOW,
                         candidates_root=str(tmp_path / "c"),
                         dataset_fn=ds, train_fn=train_fn)
    assert out["shrink_skipped"] == []
    art = json_mod.load(open(tmp_path / "c" / "a" / "shrink.json"))
    assert art["scale"] == 0.75
