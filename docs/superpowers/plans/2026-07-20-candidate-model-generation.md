# Candidate Model Generation (Spec 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A three-stage operator pipeline — `btc-edge candidates <train|eval|register>` — that trains a grid of harness-compatible model variants to a shared cutoff, replays them head-to-head against the incumbent on an identical out-of-sample window, and appends survivors to `challengers.toml`.

**Architecture:** All logic in a new `src/btc_edge/candidates.py` (loader/validation, three stage functions with injectable seams for tests, `passes_bar`). One additive default-None `params` override on `model.train`. One new CLI parser. Survivors flow through the existing Spec 1 `challengers.toml` loader; no daemon/harness/scheduler changes.

**Tech Stack:** Python 3.12 via `uv`, SQLite, XGBoost + isotonic (existing `model.py`), `replay_v2.run_maker_replay` (existing), pytest.

## Global Constraints

- **Non-destructiveness:** the ONLY edit to existing modules is `model.train` gaining `params: dict | None = None` (merged `_PARAMS | (params or {})`; default None = byte-identical — every existing model test must pass unmodified) and the additive CLI parser. No scheduler/harness/leaderboard/promote changes.
- **Pinned holdout:** nothing may write into `models/holdout` (mirror `cli._refuse_holdout_dir`'s os.sep-safe check; in library code raise `ValueError` instead of `sys.exit`).
- **Exact signatures (verified against source, reuse — do not reinvent):**
  - `model.train(X, y, ts, out_dir, feature_names=None, train_days=540, val_days=30, oof_out=None)` → version str; `_PARAMS` keys: `n_estimators, max_depth, learning_rate, subsample, colsample_bytree, n_jobs, objective, eval_metric`.
  - `dataset_v2.build_v2(conn, stats, price_source="binance", minute_lo=1, minute_hi=13, flow=False, max_close_ts=None, series="KXBTC15M")` → `(np.ndarray X, np.ndarray y, np.ndarray ts, list meta)`; column order = `dataset_v2.V2_FEATURE_NAMES` (= `features.FEATURE_NAMES` (14) + `["delta_bps","minutes_left","market_mid","baseline_p"]`).
  - `shrink.fit_deviation_map(d, resid, n_oof: int, pin_ts: int) -> dict`; `shrink.save_map(art, models_dir)`.
  - `replay_v2.run_maker_replay(conn, model, stats, cfg, price_source="binance", collect=None, fill_mode="prints", min_close_ts=None, max_close_ts=None, taker_fallback=False, p_lookup=None) -> ReplayResult` with fields `pnl_cents, trades, wins, n_traded, orders_placed, orders_filled, brier_traded_model, brier_traded_price, monthly_pnl, ...`; internal start boundary = `max(train_end+horizon, min_close_ts)`.
  - `challengers.load_challengers(path, base_cfg) -> list[Challenger]` (Spec 1; used to validate register output).
  - `model_mod.load(models_dir, apply_shrink=True) -> Model`.
- **Run tests with** `uv run pytest <path> -v`; tests use tmp dirs/DBs and fakes; never touch the real `models/` or live DB.
- **Commit trailer (every commit):**
  ```
  Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01L1q8Vi67NvuYsVFNwgiwAv
  ```

---

### Task 1: `model.train` params override

**Files:**
- Modify: `src/btc_edge/model.py` (the `train` function, lines ~32-65; `_PARAMS` at line 12)
- Test: `tests/test_model_params.py` (create)

**Interfaces:**
- Produces: `model.train(..., params: dict | None = None)` — merged over `_PARAMS` for BOTH classifier constructions (fold loop and final fit). Default None byte-identical.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_model_params.py
import numpy as np
from btc_edge import model

def _tiny():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = (X[:, 0] + rng.normal(scale=0.5, size=200) > 0).astype(int)
    ts = np.arange(200) * 3600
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
                params={"max_depth": 2, "n_estimators": 5})
    assert captured, "no classifier constructed"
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
    model.train(X, y, ts, str(tmp_path / "m"), feature_names=["a", "b", "c"])
    assert all(kw == model._PARAMS for kw in captured)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_model_params.py -v`
Expected: FAIL — `train() got an unexpected keyword argument 'params'`.

- [ ] **Step 3: Implement**

In `src/btc_edge/model.py`, change the `train` signature and both classifier constructions:

```python
def train(X, y, ts, out_dir: str, feature_names=None, train_days=540, val_days=30,
          oof_out: dict | None = None, params: dict | None = None) -> str:
```

At the top of the body (after `os.makedirs`):

```python
    xgb_params = _PARAMS | (params or {})
```

Replace both `xgb.XGBClassifier(**_PARAMS)` occurrences (fold loop ~line 41, final fit ~line 49) with `xgb.XGBClassifier(**xgb_params)`.

- [ ] **Step 4: Run tests to verify they pass, plus the existing model suite unmodified**

Run: `uv run pytest tests/test_model_params.py tests/test_model.py tests/test_model_v2.py tests/test_model_shrink.py -v`
Expected: all PASS (existing tests unmodified — byte-identical default path).

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/model.py tests/test_model_params.py
git commit -m "feat: params override on model.train (default byte-identical)"
```

---

### Task 2: `candidates.toml` loader + validation

**Files:**
- Create: `src/btc_edge/candidates.py`
- Test: `tests/test_candidates_load.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Candidate: name: str; params: dict; train_days: int; features: str; shrink: bool`
  - `FEATURE_PRESETS: dict[str, list[str]]` — `"v2"` = full `V2_FEATURE_NAMES`, `"prices"` = `features.FEATURE_NAMES`
  - `HYPERPARAM_KEYS = {"n_estimators", "max_depth", "learning_rate", "subsample", "colsample_bytree"}`
  - `load_candidates(path: str) -> tuple[dict, list[Candidate]]` — `(settings, candidates)`; settings has `eval_days` (default 21). Missing file → `({"eval_days": 21}, [])`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_candidates_load.py
import pytest
from btc_edge import candidates as CD

def _write(tmp_path, text):
    p = tmp_path / "candidates.toml"
    p.write_text(text)
    return str(p)

def test_missing_file_is_empty(tmp_path):
    settings, cands = CD.load_candidates(str(tmp_path / "nope.toml"))
    assert settings["eval_days"] == 21 and cands == []

def test_grid_expands_with_deterministic_names(tmp_path):
    path = _write(tmp_path, '''
[candidates]
eval_days = 14

[[grid]]
name_prefix = "cand"
axes = { max_depth = [3, 7], learning_rate = [0.03, 0.1], train_days = [180, 540] }
''')
    settings, cands = CD.load_candidates(path)
    assert settings["eval_days"] == 14
    assert len(cands) == 8
    names = {c.name for c in cands}
    assert "cand-md3-lr0.03-td180" in names and "cand-md7-lr0.1-td540" in names
    c = next(c for c in cands if c.name == "cand-md7-lr0.1-td540")
    assert c.params == {"max_depth": 7, "learning_rate": 0.1}
    assert c.train_days == 540 and c.features == "v2" and c.shrink is False

def test_oneoff_with_preset_and_defaults(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "cand-prices"
features = "prices"
''')
    _, cands = CD.load_candidates(path)
    assert len(cands) == 1
    c = cands[0]
    assert c.features == "prices" and c.params == {} and c.train_days == 540

def test_unknown_hyperparam_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "bad"
gamma = 1.0
''')
    with pytest.raises(ValueError, match="gamma"):
        CD.load_candidates(path)

def test_unknown_preset_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "bad"
features = "quantum"
''')
    with pytest.raises(ValueError, match="quantum"):
        CD.load_candidates(path)

def test_prices_plus_shrink_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "bad"
features = "prices"
shrink = true
''')
    with pytest.raises(ValueError, match="shrink"):
        CD.load_candidates(path)

def test_duplicate_name_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "dup"
[[candidate]]
name = "dup"
''')
    with pytest.raises(ValueError, match="duplicate"):
        CD.load_candidates(path)

def test_empty_axis_raises(tmp_path):
    path = _write(tmp_path, '''
[[grid]]
name_prefix = "cand"
axes = { max_depth = [] }
''')
    with pytest.raises(ValueError, match="empty"):
        CD.load_candidates(path)

def test_presets_are_v2_subsets():
    from btc_edge.dataset_v2 import V2_FEATURE_NAMES
    for name, cols in CD.FEATURE_PRESETS.items():
        assert set(cols) <= set(V2_FEATURE_NAMES), name
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_candidates_load.py -v`
Expected: FAIL (`No module named 'btc_edge.candidates'`).

- [ ] **Step 3: Implement the loader**

```python
# src/btc_edge/candidates.py
"""Spec 2: candidate model generation -- train harness-compatible model
variants to a shared cutoff, replay them head-to-head vs the incumbent on an
identical OOS window, and append survivors to challengers.toml.

Candidates are always subsets of the V2 feature vector, so every survivor
plugs into the Spec 1 harness with zero scheduler/daemon changes."""
import dataclasses
import itertools
import json
import os
import re
import tomllib

from . import dataset_v2
from . import features as features_mod

_SLUG = re.compile(r"^[a-zA-Z0-9.-]+$")
HYPERPARAM_KEYS = {"n_estimators", "max_depth", "learning_rate",
                   "subsample", "colsample_bytree"}
_NON_PARAM_KEYS = {"name", "name_prefix", "axes", "train_days", "features", "shrink"}
_ABBREV = {"max_depth": "md", "learning_rate": "lr", "n_estimators": "ne",
           "subsample": "ss", "colsample_bytree": "cb", "train_days": "td",
           "features": "f", "shrink": "sh"}
FEATURE_PRESETS = {
    "v2": list(dataset_v2.V2_FEATURE_NAMES),
    "prices": list(features_mod.FEATURE_NAMES),
}


@dataclasses.dataclass(frozen=True)
class Candidate:
    name: str
    params: dict
    train_days: int
    features: str
    shrink: bool


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _split_keys(flat: dict) -> tuple[dict, int, str, bool]:
    """Split a flat candidate key set into (hyperparams, train_days, features,
    shrink), validating every key and value."""
    params = {}
    for k, v in flat.items():
        if k in _NON_PARAM_KEYS:
            continue
        if k not in HYPERPARAM_KEYS:
            raise ValueError(f"candidates.toml: unknown key {k!r} "
                             f"(hyperparams allowed: {sorted(HYPERPARAM_KEYS)})")
        params[k] = v
    features = flat.get("features", "v2")
    if features not in FEATURE_PRESETS:
        raise ValueError(f"candidates.toml: unknown features preset {features!r} "
                         f"(allowed: {sorted(FEATURE_PRESETS)})")
    shrink = bool(flat.get("shrink", False))
    if shrink and "market_mid" not in FEATURE_PRESETS[features]:
        raise ValueError(f"candidates.toml: shrink=true requires a preset with "
                         f"market_mid (preset {features!r} lacks it)")
    return params, int(flat.get("train_days", 540)), features, shrink


def _expand_grid(block: dict) -> list[Candidate]:
    prefix = block.get("name_prefix", "cand")
    axes = block.get("axes", {})
    if not axes:
        raise ValueError(f"candidates.toml: grid {prefix!r} has no axes")
    keys = list(axes)
    for k in keys:
        if not axes[k]:
            raise ValueError(f"candidates.toml: grid axis {k} is empty")
    out = []
    for combo in itertools.product(*(axes[k] for k in keys)):
        flat = dict(zip(keys, combo))
        suffix = "-".join(f"{_ABBREV.get(k, k)}{_fmt(v)}" for k, v in flat.items())
        params, train_days, features, shrink = _split_keys(flat)
        out.append(Candidate(name=f"{prefix}-{suffix}", params=params,
                             train_days=train_days, features=features, shrink=shrink))
    return out


def load_candidates(path: str) -> tuple[dict, list[Candidate]]:
    if not os.path.exists(path):
        return {"eval_days": 21}, []
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    settings = {"eval_days": int(raw.get("candidates", {}).get("eval_days", 21))}
    if settings["eval_days"] <= 0:
        raise ValueError("candidates.toml: eval_days must be positive")
    out: list[Candidate] = []
    for block in raw.get("grid", []):
        out.extend(_expand_grid(block))
    for block in raw.get("candidate", []):
        params, train_days, features, shrink = _split_keys(block)
        out.append(Candidate(name=block["name"], params=params,
                             train_days=train_days, features=features, shrink=shrink))
    seen = set()
    for c in out:
        if not _SLUG.match(c.name):
            raise ValueError(f"candidates.toml: {c.name!r} is not a safe slug "
                             f"{_SLUG.pattern!r}")
        if c.name in seen:
            raise ValueError(f"candidates.toml: duplicate candidate name {c.name!r}")
        seen.add(c.name)
    return settings, out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_candidates_load.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/candidates.py tests/test_candidates_load.py
git commit -m "feat: candidates.toml loader with grid expansion"
```

---

### Task 3: train stage (shared cutoff, idempotency, feature subsets, shrink)

**Files:**
- Modify: `src/btc_edge/candidates.py`
- Test: `tests/test_candidates_train.py`

**Interfaces:**
- Consumes: `Candidate`, `FEATURE_PRESETS` (Task 2); `model.train(..., params=...)` (Task 1); `dataset_v2.build_v2`; `shrink.fit_deviation_map`/`save_map`.
- Produces:
  - `train_stage(conn, settings, cands, *, now_ts, stats=None, candidates_root="models/candidates", dataset_fn=None, train_fn=None, retrain=False) -> dict` with keys `cutoff, trained, skipped, shrink_skipped`. Writes `<root>/batch.json` first.
  - `_refuse_holdout(path)` — raises `ValueError` if path is/inside `models/holdout`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_candidates_train.py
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
                       "train_days": train_days, "params": dict(params or {}),
                       "n_cols": X.shape[1]})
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_candidates_train.py -v`
Expected: FAIL (`train_stage` not defined).

- [ ] **Step 3: Implement the train stage**

Append to `src/btc_edge/candidates.py`:

```python
from . import model as model_mod
from . import shrink as shrink_mod

BATCH_FILE = "batch.json"
RESULTS_FILE = "results.json"


def _refuse_holdout(path: str) -> None:
    holdout = os.path.abspath("models/holdout")
    p = os.path.abspath(path)
    if p == holdout or p.startswith(holdout + os.sep):
        raise ValueError(
            "refusing to write into models/holdout (pinned evaluation artifacts)")


def _default_dataset(conn, stats, cutoff):
    return dataset_v2.build_v2(conn, stats, max_close_ts=int(cutoff))


def _fit_candidate_shrink(X_full, y, oof: dict, cutoff: int, out_dir: str) -> bool:
    """Fit deviation shrinkage from the candidate's own OOF predictions
    (train-shrunk recipe). Returns False (fit skipped) when OOF is too thin --
    the model itself remains valid, just unshrunk."""
    idx = oof.get("idx")
    if idx is None or len(idx) < 1000:
        return False
    mid_col = dataset_v2.V2_FEATURE_NAMES.index("market_mid")
    mid = X_full[idx, mid_col]
    d = oof["p_cal"] - mid
    resid = y[idx] - mid
    art = shrink_mod.fit_deviation_map(d, resid, n_oof=len(d), pin_ts=int(cutoff))
    shrink_mod.save_map(art, out_dir)
    return True


def train_stage(conn, settings: dict, cands: list, *, now_ts: int, stats=None,
                candidates_root: str = "models/candidates",
                dataset_fn=None, train_fn=None, retrain: bool = False) -> dict:
    """Train every candidate to the SHARED cutoff = now - eval_days. The full
    V2 dataset is built once and column-subset per candidate; batch.json
    records the cutoff so eval replays the exact same window later."""
    _refuse_holdout(candidates_root)
    cutoff = int(now_ts - settings["eval_days"] * 86400)
    os.makedirs(candidates_root, exist_ok=True)
    with open(os.path.join(candidates_root, BATCH_FILE), "w") as f:
        json.dump({"cutoff": cutoff, "eval_days": settings["eval_days"],
                   "candidates": [c.name for c in cands],
                   "created_ts": int(now_ts)}, f)
    X, y, ts, _meta = (dataset_fn or _default_dataset)(conn, stats, cutoff)
    train = train_fn or model_mod.train
    out = {"cutoff": cutoff, "trained": [], "skipped": [], "shrink_skipped": []}
    for c in cands:
        out_dir = os.path.join(candidates_root, c.name)
        _refuse_holdout(out_dir)
        if os.path.exists(os.path.join(out_dir, "model.json")) and not retrain:
            out["skipped"].append(c.name)
            continue
        names = FEATURE_PRESETS[c.features]
        idx = [dataset_v2.V2_FEATURE_NAMES.index(n) for n in names]
        oof: dict | None = {} if c.shrink else None
        train(X[:, idx], y, ts, out_dir, feature_names=names,
              train_days=c.train_days, oof_out=oof, params=c.params)
        if c.shrink and not _fit_candidate_shrink(X, y, oof, cutoff, out_dir):
            out["shrink_skipped"].append(c.name)
        out["trained"].append(c.name)
    return out
```

Note the retrain path intentionally does NOT `rmtree` the dir — `model.train` overwrites `model.json`/`calib.joblib`/`meta.json` in place, and a stale `shrink.json` from a previous shrink=true run of the same name would be wrong for a now-shrink=false candidate. Guard that: when `retrain` and not `c.shrink`, remove a leftover `shrink.json` if present:

```python
        if retrain and not c.shrink:
            leftover = os.path.join(out_dir, "shrink.json")
            if os.path.exists(leftover):
                os.unlink(leftover)
```

(Place this right after the skip check, before training.)

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_candidates_train.py -v`
Expected: PASS (the real-train integration test takes a few seconds).

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/candidates.py tests/test_candidates_train.py
git commit -m "feat: candidates train stage -- shared cutoff, subsets, shrink"
```

---

### Task 4: eval stage (head-to-head replay + bar)

**Files:**
- Modify: `src/btc_edge/candidates.py`
- Test: `tests/test_candidates_eval.py`

**Interfaces:**
- Consumes: `batch.json` (Task 3), `replay_v2.run_maker_replay`, `model_mod.load`.
- Produces:
  - `passes_bar(cand: dict, incumbent: dict) -> bool` (pure).
  - `eval_stage(conn, cfg, *, stats=None, candidates_root="models/candidates", replay_fn=None, load_fn=None) -> dict` — writes `<root>/results.json`, returns the results dict.
  - `render_eval(results: dict) -> str` — ranked table with bar verdicts.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_candidates_eval.py
import json
import pytest
from btc_edge import candidates as CD
from btc_edge.config import Config

def _metrics(pnl, btm=0.20, btp=0.21, n_traded=10):
    return {"pnl_cents": pnl, "trades": n_traded, "wins": n_traded // 2,
            "n_traded": n_traded, "orders_placed": 20, "orders_filled": n_traded,
            "brier_traded_model": btm, "brier_traded_price": btp}

def test_passes_bar_boundaries():
    inc = _metrics(500)
    assert CD.passes_bar(_metrics(600), inc) is True
    assert CD.passes_bar(_metrics(500), inc) is False          # tie with incumbent
    assert CD.passes_bar(_metrics(400), inc) is False          # below incumbent
    assert CD.passes_bar(_metrics(600, btm=0.21, btp=0.21), inc) is False  # brier tie
    assert CD.passes_bar(_metrics(600, n_traded=0), inc) is False
    neg_inc = _metrics(-100)
    assert CD.passes_bar(_metrics(-50), neg_inc) is False      # beats inc but pnl<=0

class _R:  # minimal ReplayResult stand-in
    def __init__(self, pnl, btm=0.20, btp=0.21, n_traded=10):
        self.pnl_cents = pnl; self.trades = n_traded; self.wins = n_traded // 2
        self.n_traded = n_traded; self.orders_placed = 20; self.orders_filled = n_traded
        self.brier_traded_model = btm; self.brier_traded_price = btp

def _setup(tmp_path, cand_names):
    root = tmp_path / "cands"
    root.mkdir()
    (root / "batch.json").write_text(json.dumps(
        {"cutoff": 1000, "eval_days": 21, "candidates": cand_names}))
    for n in cand_names:
        d = root / n; d.mkdir(); (d / "model.json").write_text("{}")
    return str(root)

class _FakeConn:
    def execute(self, *a):
        class Row:
            def fetchone(self):
                return {"m": 999_999}
        return Row()

def test_eval_ranks_and_bars(tmp_path):
    root = _setup(tmp_path, ["good", "bad"])
    replays = {"models/v2": _R(500), f"{root}/good": _R(900), f"{root}/bad": _R(100)}
    def load_fn(d): return d                     # "model" is just its dir
    def replay_fn(m): return replays[m]
    results = CD.eval_stage(_FakeConn(), Config(), candidates_root=root,
                            replay_fn=replay_fn, load_fn=load_fn)
    assert results["incumbent"]["pnl_cents"] == 500
    assert results["candidates"]["good"]["passes_bar"] is True
    assert results["candidates"]["bad"]["passes_bar"] is False
    on_disk = json.load(open(f"{root}/results.json"))
    assert on_disk == results
    table = CD.render_eval(results)
    assert "good" in table and "incumbent" in table

def test_candidate_failure_recorded_not_fatal(tmp_path):
    root = _setup(tmp_path, ["boom", "ok"])
    def load_fn(d): return d
    def replay_fn(m):
        if "boom" in m:
            raise RuntimeError("kaput")
        return _R(900) if "ok" in m else _R(500)
    results = CD.eval_stage(_FakeConn(), Config(), candidates_root=root,
                            replay_fn=replay_fn, load_fn=load_fn)
    assert results["candidates"]["boom"]["passes_bar"] is False
    assert "kaput" in results["candidates"]["boom"]["error"]
    assert results["candidates"]["ok"]["passes_bar"] is True

def test_incumbent_failure_aborts(tmp_path):
    root = _setup(tmp_path, ["a"])
    def load_fn(d): return d
    def replay_fn(m):
        if m == "models/v2":
            raise RuntimeError("no baseline")
        return _R(900)
    with pytest.raises(RuntimeError, match="no baseline"):
        CD.eval_stage(_FakeConn(), Config(), candidates_root=root,
                      replay_fn=replay_fn, load_fn=load_fn)

def test_eval_without_batch_refuses(tmp_path):
    with pytest.raises(ValueError, match="candidates train"):
        CD.eval_stage(_FakeConn(), Config(), candidates_root=str(tmp_path / "empty"))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_candidates_eval.py -v`
Expected: FAIL (`passes_bar` not defined).

- [ ] **Step 3: Implement the eval stage**

Append to `src/btc_edge/candidates.py`:

```python
def passes_bar(cand: dict, incumbent: dict) -> bool:
    """Head-to-head bar (user decision 2026-07-20): beat the incumbent's replay
    P&L on the identical window, be positive, and beat the market's Brier on
    the traded subset. n_traded == 0 or missing Briers fail."""
    return bool(cand.get("n_traded", 0) > 0
                and cand.get("brier_traded_model") is not None
                and cand.get("brier_traded_price") is not None
                and cand["pnl_cents"] > incumbent["pnl_cents"]
                and cand["pnl_cents"] > 0
                and cand["brier_traded_model"] < cand["brier_traded_price"])


def _replay_metrics(r) -> dict:
    return {"pnl_cents": r.pnl_cents, "trades": r.trades, "wins": r.wins,
            "n_traded": r.n_traded, "orders_placed": r.orders_placed,
            "orders_filled": r.orders_filled,
            "brier_traded_model": r.brier_traded_model,
            "brier_traded_price": r.brier_traded_price}


def eval_stage(conn, cfg, *, stats=None, candidates_root: str = "models/candidates",
               replay_fn=None, load_fn=None) -> dict:
    """Replay incumbent + every trained candidate on the identical window
    [cutoff+horizon, latest settled close], prints fills, incumbent knobs.
    The incumbent failing aborts (no baseline -> no bar); a candidate failing
    is recorded loudly and skipped."""
    batch_path = os.path.join(candidates_root, BATCH_FILE)
    if not os.path.exists(batch_path):
        raise ValueError("no batch.json -- run `btc-edge candidates train` first")
    with open(batch_path) as f:
        batch = json.load(f)
    min_close = int(batch["cutoff"]) + cfg.horizon_minutes * 60
    max_close = conn.execute(
        "SELECT MAX(close_ts) m FROM kalshi_markets WHERE result IN ('yes','no')"
    ).fetchone()["m"]
    if replay_fn is None:
        from . import replay_v2
        def replay_fn(m):
            return replay_v2.run_maker_replay(conn, m, stats, cfg,
                                              min_close_ts=min_close,
                                              max_close_ts=max_close)
    load = load_fn or model_mod.load
    incumbent = _replay_metrics(replay_fn(load(cfg.models_v2_dir)))
    results = {"window": {"min_close_ts": min_close, "max_close_ts": max_close,
                          "cutoff": int(batch["cutoff"])},
               "incumbent": incumbent, "candidates": {}}
    for name in batch["candidates"]:
        cdir = os.path.join(candidates_root, name)
        try:
            met = _replay_metrics(replay_fn(load(cdir)))
            met["passes_bar"] = passes_bar(met, incumbent)
        except Exception as e:
            met = {"error": f"{type(e).__name__}: {e}", "passes_bar": False}
        results["candidates"][name] = met
    with open(os.path.join(candidates_root, RESULTS_FILE), "w") as f:
        json.dump(results, f, indent=2)
    return results


def render_eval(results: dict) -> str:
    def row(name, m):
        if "error" in m:
            return f"  {name:<28} ERROR: {m['error']}"
        def b(x):
            return "-" if x is None else f"{x:.4f}"
        bar = "PASS" if m.get("passes_bar") else ("base" if name == "incumbent" else "no")
        return (f"  {name:<28} {m['pnl_cents'] / 100:>+9.2f} {m['n_traded']:>5} "
                f"{b(m['brier_traded_model']):>8} {b(m['brier_traded_price']):>8} {bar:>5}")
    lines = ["  model                          net P&L  traded  brier_m  brier_p   bar",
             row("incumbent", results["incumbent"])]
    ranked = sorted(results["candidates"].items(),
                    key=lambda kv: kv[1].get("pnl_cents", float("-inf")), reverse=True)
    lines += [row(n, m) for n, m in ranked]
    return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_candidates_eval.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/candidates.py tests/test_candidates_eval.py
git commit -m "feat: candidates eval stage -- head-to-head replay + bar"
```

---

### Task 5: register stage (atomic validated append)

**Files:**
- Modify: `src/btc_edge/candidates.py`
- Test: `tests/test_candidates_register.py`

**Interfaces:**
- Consumes: `results.json` (Task 4), `challengers.load_challengers` (Spec 1).
- Produces: `register_stage(results: dict, base_cfg, *, challengers_path="challengers.toml", candidates_root="models/candidates") -> list[str]` — names appended; `read_results(candidates_root) -> dict`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_candidates_register.py
import pytest
from btc_edge import candidates as CD
from btc_edge.config import Config

def _results(**cands):
    return {"incumbent": {"pnl_cents": 500},
            "candidates": {n: {"pnl_cents": 900, "passes_bar": passes}
                           for n, passes in cands.items()}}

def test_appends_survivors_only(tmp_path):
    path = tmp_path / "challengers.toml"
    path.write_text('[[challenger]]\nname = "existing"\nmodels_dir = "models/v2"\n')
    added = CD.register_stage(_results(**{"cand-a": True, "cand-b": False}),
                              Config(), challengers_path=str(path),
                              candidates_root="models/candidates")
    assert added == ["cand-a"]
    text = path.read_text()
    assert 'name = "cand-a"' in text
    assert 'models_dir = "models/candidates/cand-a"' in text
    assert 'model_group = "cand-a"' in text
    assert "cand-b" not in text
    assert 'name = "existing"' in text            # original preserved

def test_idempotent(tmp_path):
    path = tmp_path / "challengers.toml"
    path.write_text("")
    r = _results(**{"cand-a": True})
    assert CD.register_stage(r, Config(), challengers_path=str(path)) == ["cand-a"]
    assert CD.register_stage(r, Config(), challengers_path=str(path)) == []
    assert path.read_text().count('name = "cand-a"') == 1

def test_no_survivors_no_touch(tmp_path):
    path = tmp_path / "challengers.toml"
    path.write_text("# untouched\n")
    assert CD.register_stage(_results(**{"cand-a": False}), Config(),
                             challengers_path=str(path)) == []
    assert path.read_text() == "# untouched\n"

def test_invalid_survivor_name_leaves_file_intact(tmp_path):
    path = tmp_path / "challengers.toml"
    original = '[[challenger]]\nname = "existing"\nmodels_dir = "models/v2"\n'
    path.write_text(original)
    bad = {"incumbent": {"pnl_cents": 0},
           "candidates": {"bad name!": {"pnl_cents": 1, "passes_bar": True}}}
    with pytest.raises(ValueError):
        CD.register_stage(bad, Config(), challengers_path=str(path))
    assert path.read_text() == original           # atomic: original untouched

def test_missing_challengers_file_created(tmp_path):
    path = tmp_path / "challengers.toml"
    added = CD.register_stage(_results(**{"cand-a": True}), Config(),
                              challengers_path=str(path))
    assert added == ["cand-a"] and path.exists()

def test_read_results(tmp_path):
    root = tmp_path / "c"; root.mkdir()
    (root / "results.json").write_text('{"incumbent": {}, "candidates": {}}')
    assert CD.read_results(str(root)) == {"incumbent": {}, "candidates": {}}
    with pytest.raises(ValueError, match="candidates eval"):
        CD.read_results(str(tmp_path / "nope"))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_candidates_register.py -v`
Expected: FAIL (`register_stage` not defined).

- [ ] **Step 3: Implement the register stage**

Append to `src/btc_edge/candidates.py`:

```python
import tempfile


def read_results(candidates_root: str = "models/candidates") -> dict:
    path = os.path.join(candidates_root, RESULTS_FILE)
    if not os.path.exists(path):
        raise ValueError("no results.json -- run `btc-edge candidates eval` first")
    with open(path) as f:
        return json.load(f)


def register_stage(results: dict, base_cfg, *,
                   challengers_path: str = "challengers.toml",
                   candidates_root: str = "models/candidates") -> list[str]:
    """Append one knob-less [[challenger]] block per bar-passing candidate
    (incumbent policy -- user decision 2026-07-20). Idempotent by name.
    Atomic: the appended file is validated by load_challengers on a temp copy
    BEFORE replacing the original, so register can never leave a
    challengers.toml the daemon would refuse to load."""
    from . import challengers as challengers_mod
    survivors = sorted(n for n, m in results["candidates"].items()
                       if m.get("passes_bar"))
    existing = {c.name for c in
                challengers_mod.load_challengers(challengers_path, base_cfg)}
    to_add = [n for n in survivors if n not in existing]
    if not to_add:
        return []
    text = ""
    if os.path.exists(challengers_path):
        with open(challengers_path) as f:
            text = f.read()
    for n in to_add:
        text += (f'\n[[challenger]]\nname = "{n}"\nmodel_group = "{n}"\n'
                 f'models_dir = "{candidates_root}/{n}"\n')
    fd, tmp = tempfile.mkstemp(suffix=".toml",
                               dir=os.path.dirname(challengers_path) or ".")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        challengers_mod.load_challengers(tmp, base_cfg)  # raises on invalid
    except Exception:
        os.unlink(tmp)
        raise
    os.replace(tmp, challengers_path)
    return to_add
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_candidates_register.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/candidates.py tests/test_candidates_register.py
git commit -m "feat: candidates register stage -- atomic validated append"
```

---

### Task 6: CLI wiring + starter `candidates.toml` + full suite

**Files:**
- Modify: `src/btc_edge/cli.py` (parser near the `promote` parser; dispatch branch in the `elif` chain)
- Create: `candidates.toml`
- Test: `tests/test_candidates_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces: `btc-edge candidates <train|eval|register> [--retrain]`; starter file loading to 9 candidates.

- [ ] **Step 1: Write the failing CLI test**

```python
# tests/test_candidates_cli.py
import dataclasses
import json
from btc_edge import cli
from btc_edge.config import Config

def test_cli_register_appends_and_prints(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "models" / "candidates"
    root.mkdir(parents=True)
    (root / "results.json").write_text(json.dumps(
        {"incumbent": {"pnl_cents": 0},
         "candidates": {"cand-a": {"pnl_cents": 100, "passes_bar": True}}}))
    (tmp_path / "challengers.toml").write_text("")
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: Config())
    cli.main(["candidates", "register"])
    out = capsys.readouterr().out
    assert "cand-a" in out and "restart" in out.lower()
    assert 'name = "cand-a"' in (tmp_path / "challengers.toml").read_text()

def test_starter_candidates_toml_loads_to_nine():
    from btc_edge.candidates import load_candidates
    settings, cands = load_candidates("candidates.toml")
    assert len(cands) == 9
    assert settings["eval_days"] == 21
    names = {c.name for c in cands}
    assert "cand-prices" in names
    assert sum(1 for c in cands if c.features == "prices") == 1
```

(The second test runs from the repo root — pytest's default CWD — against the real starter file created in Step 3.)

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_candidates_cli.py -v`
Expected: FAIL (no `candidates` subcommand; no starter file).

- [ ] **Step 3: Add the parser, dispatch, and starter file**

In `src/btc_edge/cli.py`, next to the `promote` parser add:

```python
    cd = sub.add_parser("candidates")
    cd.add_argument("stage", choices=["train", "eval", "register"])
    cd.add_argument("--retrain", action="store_true",
                    help="train stage: retrain candidates that already have artifacts")
```

In the dispatch chain add:

```python
    elif args.cmd == "candidates":
        import time as time_mod
        from . import candidates as cand_mod, movestats, store
        cfg = load_config()
        settings, cands = cand_mod.load_candidates("candidates.toml")
        if args.stage == "train":
            if not cands:
                sys.exit("candidates.toml has no candidates")
            conn = store.connect(cfg.db_path)
            stats = movestats.load_stats("models/move_stats.json")
            out = cand_mod.train_stage(conn, settings, cands,
                                       now_ts=int(time_mod.time()), stats=stats,
                                       retrain=args.retrain)
            print(f"cutoff: {out['cutoff']}")
            print(f"trained: {len(out['trained'])}  skipped: {len(out['skipped'])}")
            for n in out["shrink_skipped"]:
                print(f"  SHRINK SKIPPED (OOF too thin): {n}")
        elif args.stage == "eval":
            conn = store.connect(cfg.db_path)
            stats = movestats.load_stats("models/move_stats.json")
            results = cand_mod.eval_stage(conn, cfg, stats=stats)
            print(cand_mod.render_eval(results))
            n_pass = sum(1 for m in results["candidates"].values()
                         if m.get("passes_bar"))
            print(f"\n{n_pass} candidate(s) clear the bar. "
                  f"Register with:  btc-edge candidates register")
        else:  # register
            results = cand_mod.read_results()
            added = cand_mod.register_stage(results, cfg)
            if not added:
                print("no new survivors to register")
            else:
                for n in added:
                    print(f"registered: {n}")
                print("-> restart the daemon to start their books")
```

Create `candidates.toml` at the repo root:

```toml
# candidates.toml -- Spec 2 starter batch: 8 hyperparam/window variants of the
# V2 feature set plus one prices-only feature-subset variant. Train them with
# `btc-edge candidates train`, bar them with `candidates eval` (head-to-head
# vs the incumbent on the identical OOS window), enter survivors into the live
# competition with `candidates register`.
[candidates]
eval_days = 21

[[grid]]
name_prefix = "cand"
axes = { max_depth = [3, 7], learning_rate = [0.03, 0.1], train_days = [180, 540] }

[[candidate]]
name = "cand-prices"
features = "prices"
```

- [ ] **Step 4: Run the new tests, then the FULL suite**

Run: `uv run pytest tests/test_candidates_cli.py -v`
Expected: PASS.

Run: `uv run pytest -q`
Expected: ALL PASS (existing suite + all new candidates tests). Any pre-existing failure = the non-destructiveness contract was violated — fix the change, not the test.

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/cli.py candidates.toml tests/test_candidates_cli.py
git commit -m "feat: candidates CLI + starter candidates.toml"
```

---

## Self-Review Notes (for the implementer)

- **The dataset is built ONCE per train batch** (`dataset_fn` called exactly once) and column-subset per candidate — do not rebuild per candidate.
- **Shrink uses the FULL X for `market_mid`** (`X_full[idx, mid_col]`), while the model trains on the subset matrix. `prices+shrink` is rejected at load, so `market_mid` is always present when shrink runs.
- **Seams (`dataset_fn`, `train_fn`, `replay_fn`, `load_fn`) default to the real implementations** — production CLI paths pass none of them.
- **Register atomicity** mirrors `config.update_config_file`'s temp-file + validate + `os.replace` pattern.
- The eval-stage default `replay_fn` closure and `min_close_ts = cutoff + horizon*60` must be passed to EVERY replay including the incumbent — that is the whole fairness argument.
