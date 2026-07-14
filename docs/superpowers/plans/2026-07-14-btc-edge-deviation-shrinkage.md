# Deviation Shrinkage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fit an isotonic shrinkage map on out-of-fold deviations (p̂ − mid), serve it via an optional `shrink.json` inside `Model`, and evaluate one shrinkage-wrapped pinned model against the round-1 baseline under pre-registered criteria with a trade-count floor.

**Architecture:** `shrink.py` owns fit/apply/save/load of the map. `model.train` gains an optional `oof_out` dict that captures fold-loop predictions it already computes; `Model.load`/`predict_p_up` gain an optional shrink step (absent file = byte-identical behavior). `train-shrunk` CLI assembles the pinned artifact; `holdout-eval` gains a shrunk-model path with PASS/FAIL/INCONCLUSIVE.

**Tech Stack:** existing — numpy, sklearn IsotonicRegression, xgboost via model.train, pytest.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-07-14-btc-edge-deviation-shrinkage-design.md`. Branch: `build/shrinkage` from main.
- PIN_TS = 1782431100. Underlying model must match round-1 baseline: 18 features (`V2_FEATURE_NAMES`), train_days=30, val_days=7, pinned rows `close_ts <= PIN_TS`; resulting train_end_ts must equal 1781826300 (assert at run time).
- OOF purity: shrink-fit triples come ONLY from fold-loop validation rows (`splits[:-1]`), calibrated with the FINAL fold's isotonic; the final fold's va rows (the iso's own fit rows) are EXCLUDED from shrink fitting. In-sample rows forbidden.
- Serving: `p_final = clip(mid + interp(d), 0.01, 0.99)`; map anchored so map(0)=0 exactly (subtract fitted value at 0 — exact under linear interpolation); flat extrapolation outside fitted range; shrink applied only when `shrink.json` exists in the model dir; absent → `Model` byte-identical to today.
- Pre-registered criteria (spec §4, frozen): PASS = (a) shrunk `brier_traded_model < brier_traded_price` AND (b) `< baseline brier_traded_model` from the SAME holdout-eval run AND (c) `n_traded >= 200`. (a)&(b) true but (c) false → INCONCLUSIVE. Else FAIL. Exit codes: PASS 0, FAIL 1, INCONCLUSIVE 2. Single-run discipline.
- Canonical `uv run pytest` from repo root; pasted same-run tails; baseline 310 tests; tmp-DB only; `from helpers import ...`.
- Commits end with: `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`

---

### Task 1: `shrink.py` — fit/apply/save/load

**Files:**
- Create: `src/btc_edge/shrink.py`
- Test: `tests/test_shrink.py`

**Interfaces:**
- Produces:
  - `fit_deviation_map(d, resid, n_oof: int, pin_ts: int) -> dict` — isotonic of resid on d, anchored map(0)=0; returns `{"x": [...], "y": [...], "n_oof": int, "pin_ts": int, "fitted_at": "<utc iso>"}`.
  - `apply_map(art: dict, p_hat: float, mid: float) -> float` — `clip(mid + interp(p_hat - mid, x, y), 0.01, 0.99)` (np.interp clamps flat outside range).
  - `save_map(art, models_dir)` / `load_map(models_dir) -> dict | None` — `<dir>/shrink.json`; load returns None when absent.

- [ ] **Step 1: Failing tests**

```python
# tests/test_shrink.py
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
    assert shrink.apply_map(art, 0.42, 0.42) == pytest.approx(0.42)  # d=0 -> mid, exact

def test_flat_extrapolation_and_clip():
    art = {"x": [-0.1, 0.0, 0.1], "y": [-0.05, 0.0, 0.05],
           "n_oof": 3, "pin_ts": 1, "fitted_at": "t"}
    # beyond fitted range: clamps to end value (0.05), not extended slope
    assert shrink.apply_map(art, 0.95, 0.50) == pytest.approx(0.55)
    # clip bounds
    assert shrink.apply_map(art, 0.999, 0.98) == pytest.approx(0.99)

def test_save_load_roundtrip(tmp_path):
    art = shrink.fit_deviation_map(np.array([-0.1, 0.0, 0.1]),
                                   np.array([-0.02, 0.0, 0.02]), 3, 99)
    shrink.save_map(art, str(tmp_path))
    art2 = shrink.load_map(str(tmp_path))
    assert art2 == json.loads(json.dumps(art))
    assert shrink.load_map(str(tmp_path / "nope")) is None
```

- [ ] **Step 2:** `uv run pytest tests/test_shrink.py -v` — FAIL (no module).
- [ ] **Step 3: Implement**

```python
# src/btc_edge/shrink.py
"""Deviation shrinkage: right-size the model's disagreement with the market.

Fit on OUT-OF-FOLD (p_hat, mid, y) triples only -- in-sample deviations look
artificially accurate and understate the shrinkage needed at serve time
(spec 2026-07-14 deviation-shrinkage design §1). The map is isotonic
(monotone), anchored so map(0) = 0 exactly, and extrapolates flat.
"""
import datetime as dt
import json
import os
import numpy as np
from sklearn.isotonic import IsotonicRegression

def fit_deviation_map(d, resid, n_oof: int, pin_ts: int) -> dict:
    d = np.asarray(d, float)
    resid = np.asarray(resid, float)
    iso = IsotonicRegression(out_of_bounds="clip").fit(d, resid)
    x = [float(v) for v in iso.X_thresholds_]
    y = [float(v) for v in iso.y_thresholds_]
    # anchor: subtract the fitted value at d=0 so a zero deviation never
    # moves a prediction away from mid. Exact under linear interpolation
    # (uniform offset of y values shifts interp() by the same constant).
    offset = float(np.interp(0.0, x, y))
    y = [v - offset for v in y]
    return {"x": x, "y": y, "n_oof": int(n_oof), "pin_ts": int(pin_ts),
            "fitted_at": dt.datetime.now(dt.UTC).isoformat()}

def apply_map(art: dict, p_hat: float, mid: float) -> float:
    dev = np.interp(p_hat - mid, art["x"], art["y"])  # flat outside range
    return float(np.clip(mid + dev, 0.01, 0.99))

def save_map(art: dict, models_dir: str) -> None:
    with open(os.path.join(models_dir, "shrink.json"), "w") as f:
        json.dump(art, f)

def load_map(models_dir: str) -> dict | None:
    path = os.path.join(models_dir, "shrink.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)
```

- [ ] **Step 4:** `uv run pytest tests/test_shrink.py -v` — 5 PASS. Full suite: 315.
- [ ] **Step 5: Commit** `feat(shrink): isotonic deviation map fit/apply/save/load`

---

### Task 2: model.py — OOF capture + shrink serving

**Files:**
- Modify: `src/btc_edge/model.py`
- Test: `tests/test_model_shrink.py`

**Interfaces:**
- Consumes: `shrink.load_map`, `shrink.apply_map` (Task 1).
- Produces:
  - `train(X, y, ts, out_dir, feature_names=None, train_days=540, val_days=30, oof_out: dict | None = None) -> str`. When `oof_out` is a dict, train fills it after fitting the final iso: `oof_out["idx"]` = np.array of concatenated fold-loop va indices (`splits[:-1]` only — empty array if there are no such folds), `oof_out["p_cal"]` = final iso applied to the fold models' raw va predictions, clipped [0.01,0.99], `oof_out["final_va_idx"]` = the last split's va indices (so callers/tests can verify exclusion). Existing callers (no kwarg) byte-identical.
  - `Model` gains `self._shrink = shrink_art` (None or dict); `load()` passes `shrink.load_map(models_dir)`; `predict_p_up` applies `shrink.apply_map(self._shrink, p, feats["market_mid"])` after the existing clip, only when `self._shrink is not None`.

Implementation of the `train` fold loop change (replace lines 37-41):

```python
    oof_idx, oof_raw = [], []
    for tr, va in splits[:-1]:
        clf = xgb.XGBClassifier(**_PARAMS).fit(X[tr], y[tr])
        p = clf.predict_proba(X[va])[:, 1]
        if oof_out is not None:
            oof_idx.append(va)
            oof_raw.append(p)
        print(f"fold val_end={dt.datetime.fromtimestamp(int(ts[va].max()), dt.UTC):%Y-%m}"
              f" brier={brier(y[va], p):.5f} base={brier(y[va], np.full(len(va), y[tr].mean())):.5f}")
```

and after `iso = IsotonicRegression(...)`:

```python
    if oof_out is not None:
        idx = np.concatenate(oof_idx) if oof_idx else np.array([], dtype=int)
        raw = np.concatenate(oof_raw) if oof_raw else np.array([])
        oof_out["idx"] = idx
        oof_out["p_cal"] = (np.clip(iso.predict(raw), 0.01, 0.99)
                            if len(raw) else raw)
        oof_out["final_va_idx"] = np.asarray(va)
```

`Model.predict_p_up` becomes:

```python
    def predict_p_up(self, feats: dict) -> float:
        x = np.array([[feats[k] for k in self._names]])
        raw = float(self._clf.predict_proba(x)[0, 1])
        p = float(np.clip(self._iso.predict([raw])[0], 0.01, 0.99))
        if self._shrink is not None:
            p = shrink_mod.apply_map(self._shrink, p, feats["market_mid"])
        return p
```

(`from . import shrink as shrink_mod` at module top; `Model.__init__(self, clf, iso, meta, shrink_art=None)` — default None keeps every existing constructor call working; `load()` passes `shrink_mod.load_map(models_dir)`.)

Tests (complete, write first):

```python
# tests/test_model_shrink.py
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
    assert m_ident.predict_p_up(feats) == pytest.approx(p_plain, abs=1e-12)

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
```

- [ ] Steps: failing tests → FAIL → implement → full suite green (319) → commit `feat(model): OOF capture in train; optional shrink.json serving`.

---

### Task 3: CLI — `train-shrunk` + `holdout-eval` shrunk path

**Files:**
- Modify: `src/btc_edge/cli.py`
- Test: extend `tests/test_cli.py`

**Interfaces:**
- Consumes: Tasks 1-2 interfaces; `dataset_v2.build_v2(conn, stats, flow=False, max_close_ts=...)`; `V2_FEATURE_NAMES`; existing holdout-eval structure.
- Produces:
  - `train-shrunk [--pin-end 1782431100] [--out models/holdout/shrunk]`:

```python
    elif args.cmd == "train-shrunk":
        import numpy as np
        from . import dataset_v2, model, movestats, shrink, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        stats = movestats.load_stats("models/move_stats.json")
        X, y, ts, meta = dataset_v2.build_v2(conn, stats, max_close_ts=args.pin_end)
        print(f"pinned dataset: n={len(X)} pin_end={args.pin_end}")
        oof = {}
        version = model.train(X, y, ts, args.out,
                              feature_names=dataset_v2.V2_FEATURE_NAMES,
                              train_days=30, val_days=7, oof_out=oof)
        if len(oof["idx"]) < 1000:
            sys.exit(f"insufficient OOF rows for shrinkage fit ({len(oof['idx'])})")
        mid_col = dataset_v2.V2_FEATURE_NAMES.index("market_mid")
        mid = X[oof["idx"], mid_col]
        d = oof["p_cal"] - mid
        resid = y[oof["idx"]] - mid
        art = shrink.fit_deviation_map(d, resid, n_oof=len(d), pin_ts=args.pin_end)
        shrink.save_map(art, args.out)
        m = model.load(args.out)
        base_meta_path = "models/holdout/baseline/meta.json"
        if os.path.exists(base_meta_path):
            with open(base_meta_path) as f:
                base_meta = json.load(f)
            if (base_meta["train_end_ts"] != m.train_end_ts
                    or base_meta["feature_names"] != m.feature_names):
                sys.exit(f"controlled-pair mismatch: baseline train_end_ts="
                         f"{base_meta['train_end_ts']} features="
                         f"{len(base_meta['feature_names'])} vs shrunk "
                         f"{m.train_end_ts}/{len(m.feature_names)}")
            print(f"controlled pair OK: train_end_ts={m.train_end_ts} == baseline")
        print(f"shrunk model {version} -> {args.out} (n_oof={len(d)})")
```

  Parser: `tsk = sub.add_parser("train-shrunk"); tsk.add_argument("--pin-end", type=int, default=1782431100); tsk.add_argument("--out", default="models/holdout/shrunk")`. NOTE: `train-shrunk` writes into models/holdout BY DESIGN (like train-holdout) — do NOT add `_refuse_holdout_dir` to it.
  - `holdout-eval` extension: after the existing baseline/flow evaluation block, when `os.path.exists("models/holdout/shrunk")`: load + replay the shrunk model the same way (prints mode, cfg participation, same min_close_ts); print its line; then the ROUND-2 verdict block replaces the round-1 one **only when shrunk exists** (round-1 behavior preserved exactly when absent — existing tests must pass unedited):

```python
            crit_a = (sh.brier_traded_model is not None
                      and sh.brier_traded_model < sh.brier_traded_price)
            crit_b = (sh.brier_traded_model is not None
                      and bl.brier_traded_model is not None
                      and sh.brier_traded_model < bl.brier_traded_model)
            crit_c = sh.n_traded >= 200
            print("PRE-REGISTERED CRITERIA (spec 2026-07-14 deviation-shrinkage §4):")
            print(f"  (a) shrunk traded-brier beats entry prices: {crit_a}")
            print(f"  (b) shrunk traded-brier beats same-run baseline: {crit_b}")
            print(f"  (c) n_traded >= 200: {crit_c} (n={sh.n_traded})")
            if crit_a and crit_b and crit_c:
                print("VERDICT: PASS"); sys.exit(0)
            if crit_a and crit_b:
                print("VERDICT: INCONCLUSIVE (trade-count floor)"); sys.exit(2)
            print("VERDICT: FAIL"); sys.exit(1)
```

Tests (extend tests/test_cli.py, capture-fake style like the round-1 holdout-eval tests): (1) train-shrunk happy path with monkeypatched build_v2/model.train (fake fills oof_out with synthetic idx/p_cal/final_va_idx)/model.load (fake with matching train_end_ts+features vs a written tmp baseline meta.json) — assert shrink.save_map called with an anchored art (map(0)=0) and the controlled-pair check passes; (2) train-shrunk exits on controlled-pair mismatch; (3) train-shrunk exits on <1000 OOF rows; (4) holdout-eval with shrunk dir present: PASS→exit 0, (a&b true, n=150)→INCONCLUSIVE exit 2, (a false)→FAIL exit 1, each with constructed ReplayResults; (5) holdout-eval WITHOUT shrunk dir: existing round-1 tests pass unedited (regression).

- [ ] Steps: failing tests → FAIL → implement → full suite green (~324-326) → commit `feat(cli): train-shrunk pinned artifact; holdout-eval shrinkage verdict`.

---

### Task 4: Real runs + docs (the honest numbers)

**Files:**
- Modify: `README.md`; ledger.

- [ ] **Step 1:** Full suite green at tip (pasted tail).
- [ ] **Step 2:** `uv run btc-edge train-shrunk` — ONE run (dataset rebuild ~8 min based on round 1; foreground, timeout 600000ms). Record: n rows, n_oof, version, train_end_ts (MUST equal 1781826300 and print "controlled pair OK" — else STOP, report BLOCKED). Report the shrink map's shape (x/y ranges, a few sample points: what does a ±5¢/±10¢ deviation shrink to?) and the per-regime OOF diagnostics (informational): mean |d| and mean resid/d slope by minutes_left tercile.
- [ ] **Step 3:** `uv run btc-edge holdout-eval` — ONCE. Record full table (baseline + shrunk; flow skipped or reported per implementation) + criteria + VERDICT (+ exit code). Crash → fix, disclose, rerun. Criteria outcome → final.
- [ ] **Step 4:** README "Deviation shrinkage (2026-07-14)" section: the mechanism (one paragraph), OOF-purity rule, frozen criteria incl. floor + INCONCLUSIVE, results table (shrunk vs same-run baseline vs round-1 published numbers as context), the shrink-map sample points, verdict, next step per rollout policy.
- [ ] **Step 5:** Full suite (pasted tail) → commit `feat(shrink): pinned run and verdict docs`.
- Deployment on PASS is controller/user-owned post-merge (copy artifacts incl. shrink.json to models/v2, quiet-zone restart).

---

## Post-plan self-review (at write time)

- Spec coverage: §1 map/fit/anchor/extrapolation → T1; OOF capture + purity → T2 (train contract + disjointness test) + T3 (CLI floor guard); §2 serving/absence-identity → T2; §3 train-shrunk/pinning/controlled-pair → T3; §4 criteria/exit codes → T3 verbatim + T4 single-run; §5 deploy → out of tasks; §7 verification items each mapped to a named test.
- Placeholders: none; all code complete.
- Type consistency: `fit_deviation_map(d, resid, n_oof, pin_ts)` T1 == T3 call; `oof_out` keys idx/p_cal/final_va_idx consistent T2 contract ↔ T2 test ↔ T3 usage; art dict keys x/y/n_oof/pin_ts/fitted_at everywhere; exit codes 0/1/2 in T3 == Global Constraints.
