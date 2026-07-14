# Order-Flow Features + Pinned Holdout Evaluation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add 9 order-flow features computed from `trade_prints`, train a pinned baseline/flow model pair on a frozen split, and evaluate once on the untouched holdout under pre-registered criteria.

**Architecture:** One new module (`flow.py`) owns all flow-feature math; `dataset_v2.sample_features` gains an opt-in flow branch (training + replay share it); the scheduler computes flow features only when the deployed model's `feature_names` demand them (inert for the incumbent). Training pins into `models/holdout/{baseline,flow}` via a dedicated `train-holdout` command; routine `train`/`train-v2` refuse that dir. A `holdout-eval` command runs the single prints@0.5 replay per model with an explicit boundary and prints the pre-registered verdict.

**Tech Stack:** existing: Python 3.12/uv, sqlite3, xgboost via `model.train`, pytest.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-07-14-btc-edge-flow-features-design.md`. Branch: `build/flow-features` from main.
- **PIN_TS = 1782431100** (2026-06-26 00:25 UTC, the incumbent's train_end_ts). Holdout boundary for ALL evaluated models: `close_ts > PIN_TS + cfg.horizon_minutes*60`.
- Flow feature names, EXACTLY: `flow_imb_open, flow_imb_3m, flow_vol_rate, flow_print_count, flow_vwap_dev, flow_last_dev, flow_last_age_s, flow_prev_imb_close, flow_prev_volume`. Empty-window semantics per spec §3 (never NaN): imb/vwap_dev/last_dev/prev_* → 0.0; last_age_s → 900.0 (cap 900); vol_rate/print_count → 0.0.
- `taker_side` is the outcome the aggressor BOUGHT ("yes"/"no"). Windows are `(lo, hi]` — strictly greater than lo, ≤ hi. No feature may read prints with ts > t (leak).
- Live daemon path must be provably inert until a flow model is deployed: flow computation is gated on `any(n in model.feature_names for n in FLOW_FEATURE_NAMES)`; `scheduler.py`'s diff must not change behavior for models without flow names.
- Pre-registered criteria (spec §4) are printed by `holdout-eval` verbatim: PASS requires flow `brier_traded_model < brier_traded_price` AND flow `brier_traded_model < baseline brier_traded_model`, prints mode, participation 0.5.
- Canonical suite `uv run pytest` from repo root; every test claim carries the same-run output tail. Baseline 289 tests. Tests tmp-DB only (never `data/btc_edge.db`). `from helpers import ...`, never `from tests.*`.
- Commits end with:
  `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`

---

### Task 1: `flow.py` feature builder

**Files:**
- Create: `src/btc_edge/flow.py`
- Test: `tests/test_flow.py`

**Interfaces:**
- Produces: `FLOW_FEATURE_NAMES: list[str]` (the 9 names, order above) and
  `flow_features(conn, series: str, ticker: str, open_ts: int, t: int, market_mid: float) -> dict`
  returning exactly those 9 keys, floats. Prev market = `kalshi_markets` row with same `series` and `close_ts == open_ts` (features 8-9 are 0.0 if absent or printless).
- Consumes: `trade_prints` (columns trade_id, ticker, ts, yes_price [cents], count, taker_side), `kalshi_markets(series, ticker, close_ts)`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_flow.py
import sqlite3
import pytest
from btc_edge import flow, store

SERIES = "KXBTC15M"
OPEN = 10_000
T = OPEN + 240          # decision at minute 4
PREV_CLOSE = OPEN       # prev market closes when ours opens
MID = 0.50

def _conn(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    conn.execute("INSERT INTO kalshi_markets(ticker, series, close_ts, strike, result)"
                 " VALUES ('PREV', ?, ?, 100.0, 'yes')", (SERIES, PREV_CLOSE))
    conn.execute("INSERT INTO kalshi_markets(ticker, series, close_ts, strike, result)"
                 " VALUES ('CUR', ?, ?, 100.0, NULL)", (SERIES, OPEN + 900))
    return conn

def _print(conn, ticker, ts, yes_price, count, taker_side, tid):
    store.insert_trade_prints(conn, [(tid, ticker, ts, yes_price, count, taker_side)])

def test_flow_features_hand_computed(tmp_path):
    conn = _conn(tmp_path)
    # current market: 3 prints inside (OPEN, T]
    _print(conn, "CUR", OPEN + 30, 48, 10, "yes", "a1")   # yes-bought 10 @48
    _print(conn, "CUR", OPEN + 90, 52, 30, "no", "a2")    # no-bought 30 @52
    _print(conn, "CUR", T, 51, 20, "yes", "a3")           # boundary ts==T INCLUDED
    # outside-window prints that must be ignored:
    _print(conn, "CUR", OPEN, 40, 99, "yes", "a0")        # ts==OPEN excluded (strict >)
    _print(conn, "CUR", T + 1, 60, 99, "no", "a4")        # future print excluded (leak)
    # prev market: one print in final 5 min, one before it
    _print(conn, "PREV", PREV_CLOSE - 100, 45, 40, "no", "p1")   # in final-5min window
    _print(conn, "PREV", PREV_CLOSE - 400, 55, 60, "yes", "p2")  # outside final-5min
    f = flow.flow_features(conn, SERIES, "CUR", OPEN, T, MID)
    assert set(f) == set(flow.FLOW_FEATURE_NAMES)
    # imb_open: (10+20 yes - 30 no) / 60 = 0.0
    assert f["flow_imb_open"] == pytest.approx(0.0)
    # imb_3m: window (T-180, T] holds a2(ts=OPEN+90? OPEN+90 = T-150 -> inside) and a3
    # yes 20 - no 30 over 50 -> -0.2
    assert f["flow_imb_3m"] == pytest.approx(-0.2)
    # vol_rate: 60 contracts over 4 minutes
    assert f["flow_vol_rate"] == pytest.approx(15.0)
    assert f["flow_print_count"] == 3.0
    # vwap: (48*10 + 52*30 + 51*20)/60 = 51.0 cents -> 0.51 - 0.50
    assert f["flow_vwap_dev"] == pytest.approx(0.01)
    # last print @51 -> 0.51 - 0.50
    assert f["flow_last_dev"] == pytest.approx(0.01)
    assert f["flow_last_age_s"] == pytest.approx(0.0)     # last print at exactly T
    # prev final-5min: only p1 -> (0 yes - 40 no)/40 = -1.0
    assert f["flow_prev_imb_close"] == pytest.approx(-1.0)
    # prev volume: log1p(40 + 60)
    import math
    assert f["flow_prev_volume"] == pytest.approx(math.log1p(100))

def test_flow_features_empty_and_missing_prev(tmp_path):
    conn = _conn(tmp_path)
    conn.execute("DELETE FROM kalshi_markets WHERE ticker='PREV'")
    f = flow.flow_features(conn, SERIES, "CUR", OPEN, T, MID)
    assert f["flow_imb_open"] == 0.0 and f["flow_imb_3m"] == 0.0
    assert f["flow_vol_rate"] == 0.0 and f["flow_print_count"] == 0.0
    assert f["flow_vwap_dev"] == 0.0 and f["flow_last_dev"] == 0.0
    assert f["flow_last_age_s"] == 900.0
    assert f["flow_prev_imb_close"] == 0.0 and f["flow_prev_volume"] == 0.0
    assert all(isinstance(v, float) for v in f.values())

def test_flow_features_leak_guard(tmp_path):
    """Adding prints at/after t must not change any feature value."""
    conn = _conn(tmp_path)
    _print(conn, "CUR", OPEN + 30, 48, 10, "yes", "b1")
    before = flow.flow_features(conn, SERIES, "CUR", OPEN, T, MID)
    _print(conn, "CUR", T + 1, 99, 500, "yes", "b2")
    _print(conn, "CUR", T + 300, 1, 500, "no", "b3")
    after = flow.flow_features(conn, SERIES, "CUR", OPEN, T, MID)
    assert before == after

def test_flow_last_age_capped(tmp_path):
    conn = _conn(tmp_path)
    _print(conn, "CUR", OPEN + 1, 48, 10, "yes", "c1")
    f = flow.flow_features(conn, SERIES, "CUR", OPEN, OPEN + 940, MID)
    assert f["flow_last_age_s"] == 900.0
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_flow.py -v` — Expected: FAIL (`ModuleNotFoundError`/`AttributeError` on `flow`).

- [ ] **Step 3: Implement `src/btc_edge/flow.py`**

```python
"""Order-flow features from trade_prints.

One module owns all flow math so training (dataset_v2), replay (via
sample_features), and the live scheduler compute IDENTICAL values from the
same table. Windows are (lo, hi] -- strictly after lo, up to and including
hi -- and nothing at ts > t is ever read (leak rule; see spec 2026-07-14
flow-features design §3). taker_side is the outcome the aggressor BOUGHT.
"""
import math

FLOW_FEATURE_NAMES = [
    "flow_imb_open", "flow_imb_3m", "flow_vol_rate", "flow_print_count",
    "flow_vwap_dev", "flow_last_dev", "flow_last_age_s",
    "flow_prev_imb_close", "flow_prev_volume",
]

def _prints(conn, ticker: str, lo: int, hi: int):
    return conn.execute(
        "SELECT ts, yes_price, count, taker_side FROM trade_prints"
        " WHERE ticker=? AND ts>? AND ts<=? ORDER BY ts",
        (ticker, lo, hi)).fetchall()

def _imbalance(rows) -> float:
    yes_v = sum(r["count"] for r in rows if r["taker_side"] == "yes")
    no_v = sum(r["count"] for r in rows if r["taker_side"] == "no")
    return float(yes_v - no_v) / max(yes_v + no_v, 1)

def flow_features(conn, series: str, ticker: str, open_ts: int, t: int,
                  market_mid: float) -> dict:
    rows = _prints(conn, ticker, open_ts, t)
    total = sum(r["count"] for r in rows)
    mins = max((t - open_ts) / 60.0, 1e-9)
    f = {
        "flow_imb_open": _imbalance(rows),
        "flow_imb_3m": _imbalance([r for r in rows if r["ts"] > t - 180]),
        "flow_vol_rate": total / mins,
        "flow_print_count": float(len(rows)),
        "flow_vwap_dev": 0.0,
        "flow_last_dev": 0.0,
        "flow_last_age_s": 900.0,
        "flow_prev_imb_close": 0.0,
        "flow_prev_volume": 0.0,
    }
    if rows:
        vwap_c = sum(r["yes_price"] * r["count"] for r in rows) / max(total, 1)
        f["flow_vwap_dev"] = vwap_c / 100.0 - market_mid
        f["flow_last_dev"] = rows[-1]["yes_price"] / 100.0 - market_mid
        f["flow_last_age_s"] = float(min(t - rows[-1]["ts"], 900))
    prev = conn.execute(
        "SELECT ticker, close_ts FROM kalshi_markets WHERE series=? AND close_ts=?",
        (series, open_ts)).fetchone()
    if prev is not None:
        close_rows = _prints(conn, prev["ticker"], prev["close_ts"] - 300,
                             prev["close_ts"])
        if close_rows:
            f["flow_prev_imb_close"] = _imbalance(close_rows)
        pv = conn.execute(
            "SELECT COALESCE(SUM(count),0) v FROM trade_prints WHERE ticker=?"
            " AND ts<=?", (prev["ticker"], prev["close_ts"])).fetchone()["v"]
        f["flow_prev_volume"] = math.log1p(float(pv))
    return {k: float(v) for k, v in f.items()}
```

- [ ] **Step 4:** `uv run pytest tests/test_flow.py -v` — Expected: 4 PASS. Then full suite `uv run pytest` — Expected: 293 passed.
- [ ] **Step 5: Commit** — `feat(flow): order-flow feature builder from trade_prints`

---

### Task 2: dataset + replay integration (shared path, parity by construction)

**Files:**
- Modify: `src/btc_edge/dataset_v2.py` (V2_FLOW_FEATURE_NAMES; `sample_features(..., flow=False)`; `build_v2(..., flow=False, max_close_ts=None)`)
- Modify: `src/btc_edge/replay_v2.py` (compute flow iff model needs it; `min_close_ts` boundary override)
- Test: `tests/test_dataset_flow.py`, extend `tests/test_replay_v2.py`

**Interfaces:**
- Consumes (Task 1): `flow.FLOW_FEATURE_NAMES`, `flow.flow_features(conn, series, ticker, open_ts, t, market_mid)`.
- Produces: `dataset_v2.V2_FLOW_FEATURE_NAMES = V2_FEATURE_NAMES + flow.FLOW_FEATURE_NAMES`;
  `sample_features(conn, stats, mkt_row, minute_ts, price_source="binance", flow=False, series="KXBTC15M")` — when `flow=True`, adds the 9 keys using `open_ts = mkt_row["close_ts"] - 900` and `market_mid` as already computed in the function;
  `build_v2(conn, stats, price_source="binance", minute_lo=1, minute_hi=13, flow=False, max_close_ts=None, series="KXBTC15M")` — `max_close_ts` filters the market query (`AND close_ts <= ?`), feature order is `V2_FLOW_FEATURE_NAMES` when flow else `V2_FEATURE_NAMES`;
  `run_maker_replay(..., min_close_ts: int | None = None)` — effective boundary `max(model.train_end_ts + cfg.horizon_minutes*60, min_close_ts or 0)`; flow features computed per decision minute iff `any(n in model.feature_names for n in flow.FLOW_FEATURE_NAMES)` (expose `feature_names` property on `Model` returning `list(self._names)` if not already public).

`sample_features` flow branch (exact code to add before `return f2`):

```python
    if flow:
        from . import flow as flow_mod
        open_ts = mkt_row["close_ts"] - 900
        f2.update(flow_mod.flow_features(conn, series, mkt_row["ticker"],
                                         open_ts, minute_ts, f2["market_mid"]))
```

`replay_v2` changes (inside `run_maker_replay`): after loading, compute
`needs_flow = any(n in model.feature_names for n in flow_mod.FLOW_FEATURE_NAMES)`
and pass `flow=needs_flow, series=cfg.series_ticker` into every `sample_features` call; boundary line becomes:

```python
    train_boundary_close_ts = max(model.train_end_ts + cfg.horizon_minutes * 60,
                                  (min_close_ts or 0))
```

Tests (write first, complete):

```python
# tests/test_dataset_flow.py
import math
from btc_edge import dataset_v2, flow, store

def test_v2_flow_feature_names_order():
    assert dataset_v2.V2_FLOW_FEATURE_NAMES == (
        dataset_v2.V2_FEATURE_NAMES + flow.FLOW_FEATURE_NAMES)

def test_sample_features_flow_parity(tmp_db_with_market_minute):
    """flow=True output equals base features + a direct flow_features call
    with the same market_mid (parity by construction)."""
    conn, stats, mkt, ts = tmp_db_with_market_minute
    base = dataset_v2.sample_features(conn, stats, mkt, ts)
    flowed = dataset_v2.sample_features(conn, stats, mkt, ts, flow=True)
    direct = flow.flow_features(conn, "KXBTC15M", mkt["ticker"],
                                mkt["close_ts"] - 900, ts, base["market_mid"])
    assert {k: flowed[k] for k in base} == base
    assert {k: flowed[k] for k in flow.FLOW_FEATURE_NAMES} == direct

def test_build_v2_max_close_ts_filters(tmp_db_two_markets):
    conn, stats, early_close, late_close = tmp_db_two_markets
    X, y, ts, meta = dataset_v2.build_v2(conn, stats, flow=True,
                                         max_close_ts=early_close)
    assert set(t for t in ts) == {early_close}
    assert X.shape[1] == len(dataset_v2.V2_FLOW_FEATURE_NAMES)
```

(The two fixtures build a tmp DB with kalshi_markets + kalshi_candles + price
closes exactly as existing `tests/test_replay_v2.py` fixtures do — copy that
fixture pattern into `tests/test_dataset_flow.py` or a `helpers` addition, not
an import from tests.*.)

Replay test to add: a prints-mode replay against a flow-featured fake model
(`feature_names` includes one flow name) runs and produces the same trades as
the equivalent non-flow model when flow features are constant-zero (no prints
beyond the fill ones — proves wiring, not signal); plus `min_close_ts` raises
the boundary (market below it excluded).

- [ ] Steps: failing tests → run (FAIL) → implement → `uv run pytest` full suite green (~296-298) → commit `feat(flow): dataset/replay integration with model-driven flow gating`.

---

### Task 3: pinning + `train-holdout`

**Files:**
- Modify: `src/btc_edge/cli.py` (new `train-holdout` subcommand; guard in `train` and `train-v2`)
- Test: extend `tests/test_cli.py`

**Interfaces:**
- Consumes (Task 2): `build_v2(..., flow=..., max_close_ts=...)`, `V2_FLOW_FEATURE_NAMES`.
- Produces: CLI `train-holdout [--pin-end 1782431100] [--out-root models/holdout]` → trains BOTH `models/holdout/baseline` (V2_FEATURE_NAMES) and `models/holdout/flow` (V2_FLOW_FEATURE_NAMES) from one `build_v2(flow=True, max_close_ts=pin_end)` dataset (baseline uses the first 18 columns — slice `X[:, :len(V2_FEATURE_NAMES)]`), `train_days=30, val_days=7` (the v2 convention). Prints both versions + row count.
- Guard: `train`/`train-v2` exit with error `refusing to write into models/holdout (pinned evaluation artifacts)` when the resolved out dir is inside `models/holdout` (use `os.path.abspath` prefix check).

CLI branch (exact):

```python
    elif args.cmd == "train-holdout":
        import numpy as np
        from . import dataset_v2, model, movestats, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        stats = movestats.load_stats("models/move_stats.json")
        X, y, ts, meta = dataset_v2.build_v2(conn, stats, flow=True,
                                             max_close_ts=args.pin_end)
        print(f"pinned dataset: n={len(X)} features={X.shape[1]} "
              f"pin_end={args.pin_end}")
        n_base = len(dataset_v2.V2_FEATURE_NAMES)
        v_base = model.train(X[:, :n_base], y, ts, f"{args.out_root}/baseline",
                             feature_names=dataset_v2.V2_FEATURE_NAMES,
                             train_days=30, val_days=7)
        v_flow = model.train(X, y, ts, f"{args.out_root}/flow",
                             feature_names=dataset_v2.V2_FLOW_FEATURE_NAMES,
                             train_days=30, val_days=7)
        print(f"baseline={v_base} flow={v_flow} -> {args.out_root}")
```

Parser: `th = sub.add_parser("train-holdout"); th.add_argument("--pin-end", type=int, default=1782431100); th.add_argument("--out-root", default="models/holdout")`.

Guard code in both existing branches, right after out_dir resolution:

```python
        if os.path.abspath(out_dir).startswith(os.path.abspath("models/holdout")):
            sys.exit("refusing to write into models/holdout (pinned evaluation artifacts)")
```

Tests: (1) `train`/`train-v2` with `--out models/holdout/x` exit nonzero with that message BEFORE touching config/DB where feasible (monkeypatch `load_config` to fail loudly if called after guard — mirror `test_gate_v2_cli_...` fixture style); (2) `train-holdout` with tiny synthetic dataset (monkeypatch `dataset_v2.build_v2` and `model.train` capture-fakes) calls train twice with the exact feature-name lists and out dirs, and slices baseline columns to `len(V2_FEATURE_NAMES)`.

- [ ] Steps: failing tests → FAIL run → implement → full suite green → commit `feat(cli): pinned train-holdout pair; guard routine training out of models/holdout`.

---

### Task 4: `holdout-eval` + pre-registered verdict

**Files:**
- Modify: `src/btc_edge/cli.py` (new `holdout-eval` subcommand)
- Test: extend `tests/test_cli.py`

**Interfaces:**
- Consumes: `run_maker_replay(..., fill_mode="prints", min_close_ts=...)` (Task 2), `ReplayResult.brier_traded_model/brier_traded_price/n_traded/pnl_cents`, `model.load`.
- Produces: CLI `holdout-eval [--pin-end 1782431100] [--participation from cfg]` — for each of `models/holdout/baseline`, `models/holdout/flow`: prints-mode replay at `cfg.replay_print_participation` with `min_close_ts = pin_end + cfg.horizon_minutes*60`; prints per-model `n_traded, pnl, fill-rate, brier_traded_model, brier_traded_price`; then the verdict block, verbatim criteria:

```python
        crit_a = fl.brier_traded_model is not None and \
                 fl.brier_traded_model < fl.brier_traded_price
        crit_b = fl.brier_traded_model is not None and \
                 bl.brier_traded_model is not None and \
                 fl.brier_traded_model < bl.brier_traded_model
        print("PRE-REGISTERED CRITERIA (spec 2026-07-14 flow-features §4):")
        print(f"  (a) flow traded-brier beats entry prices: {crit_a}")
        print(f"  (b) flow traded-brier beats matched baseline: {crit_b}")
        print(f"VERDICT: {'PASS' if (crit_a and crit_b) else 'FAIL'}")
        sys.exit(0 if (crit_a and crit_b) else 1)
```

Test: capture-fake `run_maker_replay` returning constructed `ReplayResult`s (one per models dir, keyed by the `models_dir` the CLI loads — monkeypatch `model.load` to a fake carrying `feature_names`/`train_end_ts`); assert both replays called with `fill_mode="prints"`, `min_close_ts == pin_end + 900`, cfg participation; assert PASS exit 0 when both criteria true and FAIL exit 1 when either false; assert None-safe (0-trade result → FAIL, no crash).

- [ ] Steps: failing test → FAIL → implement → full suite green → commit `feat(cli): holdout-eval with pre-registered verdict`.

---

### Task 5: scheduler live path (inert until a flow model deploys)

**Files:**
- Modify: `src/btc_edge/scheduler.py` (`_v2_features` gains flow gating)
- Test: extend `tests/test_scheduler_v2.py`

**Interfaces:**
- Consumes: `flow.flow_features`, `flow.FLOW_FEATURE_NAMES`, `Model.feature_names`.
- Produces: inside `_v2_features`, after `f2["baseline_p"] = ...` and before `return`:

```python
    m = getattr(deps, "model_v2", None)
    if m is not None and any(n in m.feature_names for n in flow_mod.FLOW_FEATURE_NAMES):
        open_ts = to_epoch(market["close_time"]) - 900
        f2.update(flow_mod.flow_features(deps.conn, deps.cfg.series_ticker,
                                         market["ticker"], open_ts, t0,
                                         f2["market_mid"]))
```

(`import flow as flow_mod` at module top; adjust attribute names to the actual
`Deps` fields — check `deps.cfg` vs `deps.config` and the market dict keys
against the existing `_v2_features` body, which already reads
`market["close_time"]` and `market["ticker"]`.)

- Inertness requirement: with the incumbent model (no flow names), `_v2_features` output and DB access pattern are unchanged — the gate check must short-circuit before any flow SQL runs.

Tests: (1) fake model_v2 with flow names in `feature_names` → `_v2_features` result contains all 9 flow keys and matches a direct `flow.flow_features` call (parity, live path); (2) fake model_v2 WITHOUT flow names → result has NO flow keys, and a monkeypatched `flow.flow_features` that raises AssertionError proves it was never called (inertness); (3) `Model.feature_names` property exists (if added in Task 2, cover it there instead).

- [ ] Steps: failing tests → FAIL → implement → full suite green → commit `feat(scheduler): model-driven flow features on the live quote path`.

---

### Task 6: real runs + docs (the honest numbers)

**Files:**
- Modify: `README.md` (flow-features section: feature list, split, criteria, RESULTS whatever they say), `config.toml` (no changes expected — verify), ledger.

- [ ] **Step 1:** Full suite green at branch tip (pasted tail).
- [ ] **Step 2:** `uv run btc-edge train-holdout` — real run (dataset build walks ~4,500 markets × 13 minutes with flow SQL per minute; the (ticker,ts) index makes this tractable but expect 30-90 min; FOREGROUND passes, rerun-tolerant: `model.train` is deterministic-input so a rerun simply retrains). Record: dataset rows, both model versions, both train_end_ts (must be ≤ PIN_TS).
- [ ] **Step 3:** `uv run btc-edge holdout-eval` — ONCE. Record the full table + verdict. NO reruns with tweaked parameters; if it fails on a bug (crash), fix the bug, note it, rerun; if it fails on the CRITERIA, that IS the result.
- [ ] **Step 4:** README section "Order-flow features (2026-07-14)": the 9 features, PIN split, pre-registered criteria, results table (baseline vs flow vs incumbent-reference: Brier traded 0.23575/0.22933, +$3,148.57 @0.5), verdict, and what happens next per rollout policy (PASS → deploy steps; FAIL → incumbent stays, edge-lab record).
- [ ] **Step 5:** Full suite again (pasted tail) → commit `feat(flow): pinned holdout runs and verdict docs`.
- **Deployment on PASS is NOT this task:** config flip + daemon restart is a controller/user-owned op after merge.

---

## Post-plan self-review (at write time)

- Spec coverage: §1 split/pinning → T3 (+T4 boundary); §2 pair → T3; §3 features → T1; §4 criteria → T4 verbatim + T6 single-run discipline; §5 shared builder/parity → T1+T2+T5 (parity tests on all three paths); §6 deploy-on-pass → explicitly out of tasks (controller op); §8 verification items each named in a task test list.
- Placeholders: none — every code step is complete; fixture-pattern reference in T2 names the exact source pattern to copy rather than "similar to".
- Type consistency: `flow_features(conn, series, ticker, open_ts, t, market_mid)` identical in T1 producer and T2/T5 consumers; `V2_FLOW_FEATURE_NAMES` ordering pinned by a test; `min_close_ts`/`pin_end + horizon*60` consistent T2/T4; `Model.feature_names` introduced T2, consumed T2 (replay), T5 (scheduler).
