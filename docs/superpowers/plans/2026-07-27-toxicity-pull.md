# Toxicity-Pull Quoting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Cancel/suppress maker resting orders on a side when pre-fill toxicity signals (60s mid drift, spot momentum) turn against it — shipped as default-off Config knobs, exercised by 15 new challenger books out-of-sample.

**Architecture:** One new pure-ish module `src/btc_edge/toxicity.py` (signal read + side classification + action filter), two default-off Config fields, a shared once-per-tick signal computed in the scheduler and passed into both the challenger book tick and the incumbent maker section, and two new `challengers.toml` grid blocks (group `v2tox`).

**Tech Stack:** Python 3.12 (`.venv/bin/python`), sqlite3, existing `btc_edge` package, pytest.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-07-27-toxicity-pull-design.md` — thresholds FROZEN at 0.02 / 2.0; no threshold sweeps.
- Knob defaults 0.0 = disabled → incumbent and existing kF books byte-identical; `tests/` invariance tests must pass unmodified.
- Signal windows must match `analysis/fills/diagnose.py` exactly: prior quote nearest ts in `[now−120, now−45]` anchored at `now−60`.
- Fail-open: missing/degenerate prior quote → no pull.
- Repo standard: pasted same-run pytest tail for any test claim. Commit per task with `feat:`/`config:` prefixes.
- All commands from repo root `/Users/jackleh/BTC-Edge`.

---

### Task 1: `toxicity.py` — signals, classification, action filter

**Files:**
- Create: `src/btc_edge/toxicity.py`
- Test: `tests/test_toxicity.py`

**Interfaces:**
- Produces: `raw_signals(conn, ticker, now_ts, mid_now, ret_1m) -> tuple[float, float] | None` (drift_toward_yes in prob units, mom_bps_toward_yes);
  `toxic_sides(raw, cfg) -> set[str]`;
  `filter_acts(acts, open_orders, toxic) -> tuple[list, bool, bool]` returning (new_acts, suppressed_place, cancelled_open) — consumed by Tasks 3-4.
- Consumes: `quoter.QuoteAction`, `quoter.RestingOrder`, `Config` fields from Task 2 (tests use `dataclasses.replace` on a default Config, so Task 2 must land first — implement Task 2's config change inside this task to keep the TDD cycle green, commit together).

- [ ] **Step 1: Add the Config fields (needed by every test below)**

In `src/btc_edge/config.py`, directly under `kelly_fraction: float = 0.25` (line 14):

```python
    toxicity_pull_drift: float = 0.0    # prob units; 0 disables the pull
    toxicity_pull_mom_bps: float = 0.0  # bps; 0 disables the pull
```

And in `UI_EDITABLE` (after `"min_ev_cents": float,`):

```python
    "toxicity_pull_drift": float,
    "toxicity_pull_mom_bps": float,
```

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_toxicity.py
import dataclasses
import sqlite3

from btc_edge import toxicity
from btc_edge.config import Config
from btc_edge.quoter import QuoteAction, RestingOrder


def cfg_with(**kw):
    return dataclasses.replace(Config(), **kw)


def test_toxic_sides_disabled_and_none_raw():
    assert toxicity.toxic_sides(None, cfg_with(toxicity_pull_drift=0.02)) == set()
    assert toxicity.toxic_sides((-0.5, -50.0), cfg_with()) == set()


def test_toxic_sides_drift_only_sign_semantics():
    cfg = cfg_with(toxicity_pull_drift=0.02)
    # drift toward yes = -0.03: toxic for a YES rest, favorable for NO
    assert toxicity.toxic_sides((-0.03, 0.0), cfg) == {"yes"}
    assert toxicity.toxic_sides((0.03, 0.0), cfg) == {"no"}
    # boundary: exactly -threshold is NOT toxic (strictly less than)
    assert toxicity.toxic_sides((-0.02, 0.0), cfg) == set()


def test_toxic_sides_mom_only_and_both():
    cfg = cfg_with(toxicity_pull_mom_bps=2.0)
    assert toxicity.toxic_sides((0.0, -2.5), cfg) == {"yes"}
    assert toxicity.toxic_sides((0.0, 2.5), cfg) == {"no"}
    both = cfg_with(toxicity_pull_drift=0.02, toxicity_pull_mom_bps=2.0)
    # drift says yes-toxic, momentum says no-toxic -> both pulled (OR rule)
    assert toxicity.toxic_sides((-0.03, 2.5), both) == {"yes", "no"}


def _mem_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE quotes(ticker TEXT, ts INTEGER,
        yes_bid INTEGER, yes_ask INTEGER, no_bid INTEGER, no_ask INTEGER,
        yes_bid_qty INTEGER, no_bid_qty INTEGER)""")
    return conn


def test_raw_signals_reads_prior_quote_window():
    conn = _mem_conn()
    # prior quote at now-60 with mid 0.50; current mid 0.46 -> drift -0.04
    conn.execute("INSERT INTO quotes VALUES('T', 940, 45, 55, 45, 55, 10, 10)")
    raw = toxicity.raw_signals(conn, "T", 1000, mid_now=0.46, ret_1m=-0.0003)
    assert raw is not None
    drift, mom = raw
    assert abs(drift - (-0.04)) < 1e-9
    assert abs(mom - (-3.0)) < 1e-9  # ret_1m * 1e4


def test_raw_signals_fail_open():
    conn = _mem_conn()
    assert toxicity.raw_signals(conn, "T", 1000, 0.5, 0.0) is None  # no quote
    # quote outside the [now-120, now-45] window -> None
    conn.execute("INSERT INTO quotes VALUES('T', 990, 45, 55, 45, 55, 10, 10)")
    assert toxicity.raw_signals(conn, "T", 1000, 0.5, 0.0) is None
    # degenerate prior book -> None
    conn.execute("INSERT INTO quotes VALUES('T', 940, 0, 0, 0, 0, 0, 0)")
    assert toxicity.raw_signals(conn, "T", 1000, 0.5, 0.0) is None


def test_filter_acts():
    open_orders = [RestingOrder(7, "T", "yes", 45, 1),
                   RestingOrder(8, "T", "no", 45, 1)]
    acts = [QuoteAction(op="place", side="yes", price_cents=46, contracts=1),
            QuoteAction(op="cancel", order_id=8)]
    new, suppressed, cancelled = toxicity.filter_acts(acts, open_orders, {"yes"})
    # yes place dropped; cancel for open yes order 7 added; cancel 8 kept
    assert suppressed is True and cancelled is True
    assert all(a.op == "cancel" for a in new)
    assert {a.order_id for a in new} == {7, 8}
    # empty toxic set = passthrough
    same, s2, c2 = toxicity.filter_acts(acts, open_orders, set())
    assert same == acts and s2 is False and c2 is False
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_toxicity.py -v`
Expected: ERROR `ModuleNotFoundError: No module named 'btc_edge.toxicity'`

- [ ] **Step 4: Write the implementation**

```python
# src/btc_edge/toxicity.py
"""Toxicity-pull quoting: cancel/suppress a resting side when pre-fill
signals turn against it (spec docs/superpowers/specs/2026-07-27-toxicity-
pull-design.md; evidence analysis/fills/diagnose.py, commit 5ca3e6f).

Signals are signed so positive = toward the side = favorable. Windows match
the diagnostic exactly: prior quote nearest ts in [now-120, now-45],
anchored at now-60. Missing/degenerate prior quote -> None -> NO pull."""
from .quoter import QuoteAction


def raw_signals(conn, ticker, now_ts, mid_now, ret_1m):
    q = conn.execute(
        """SELECT yes_bid, yes_ask FROM quotes WHERE ticker=?
           AND ts BETWEEN ? AND ? ORDER BY ABS(ts-?) LIMIT 1""",
        (ticker, now_ts - 120, now_ts - 45, now_ts - 60)).fetchone()
    if q is None:
        return None
    bid, ask = q["yes_bid"], q["yes_ask"]
    if bid is None or ask is None or not (0 < ask < 100) or bid <= 0:
        return None
    mid_prev = (bid + ask) / 200
    return (mid_now - mid_prev, ret_1m * 1e4)


def toxic_sides(raw, cfg) -> set:
    if raw is None:
        return set()
    d_th, m_th = cfg.toxicity_pull_drift, cfg.toxicity_pull_mom_bps
    if d_th <= 0 and m_th <= 0:
        return set()
    drift_yes, mom_yes = raw
    out = set()
    for side, sign in (("yes", 1.0), ("no", -1.0)):
        if d_th > 0 and sign * drift_yes < -d_th:
            out.add(side)
        elif m_th > 0 and sign * mom_yes < -m_th:
            out.add(side)
    return out


def filter_acts(acts, open_orders, toxic):
    """Drop place-actions on toxic sides; add cancels for open orders on
    toxic sides not already being cancelled. Returns (acts, suppressed_place,
    cancelled_open)."""
    if not toxic:
        return list(acts), False, False
    already = {a.order_id for a in acts if a.op == "cancel"}
    out, suppressed = [], False
    for a in acts:
        if a.op == "place" and a.side in toxic:
            suppressed = True
            continue
        out.append(a)
    cancelled = False
    for o in open_orders:
        if o.side in toxic and o.id not in already:
            out.append(QuoteAction(op="cancel", order_id=o.id))
            cancelled = True
    return out, suppressed, cancelled
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_toxicity.py -v`
Expected: 6 passed

- [ ] **Step 6: Run config/challenger knob-surface tests (new fields must not break validation)**

Run: `.venv/bin/python -m pytest tests/test_config.py tests/test_challengers.py -q 2>/dev/null || .venv/bin/python -m pytest tests/ -q -k "config or challenger"`
Expected: all pass (dataclass fields flow into `_FIELD_TYPES` automatically)

- [ ] **Step 7: Commit**

```bash
git add src/btc_edge/toxicity.py src/btc_edge/config.py tests/test_toxicity.py
git commit -m "feat: toxicity module + default-off pull knobs"
```

---

### Task 2: Challenger integration

**Files:**
- Modify: `src/btc_edge/challengers.py` (`run_maker_book`, step 7 block at ~line 308)
- Modify: `src/btc_edge/scheduler.py` (challenger step, `run_maker_book` call site at ~line 322)
- Test: `tests/test_toxicity_integration.py`

**Interfaces:**
- Consumes: `toxicity.toxic_sides`, `toxicity.filter_acts`, `toxicity.raw_signals` (Task 1 signatures).
- Produces: `run_maker_book(..., tox_raw=None)` — new keyword-only-style optional param, default None (existing callers unaffected).

- [ ] **Step 1: Write the failing integration test**

Use the same fixture style as the existing challenger tests (find with
`grep -n "run_maker_book" tests/*.py` and copy that file's setup for an
in-memory store + book). The test body:

```python
# tests/test_toxicity_integration.py  (fixture setup copied from the
# existing run_maker_book test file -- reuse its make-book/market helpers)
import dataclasses


def test_toxic_side_cancels_and_suppresses(book_env):
    """With tox_raw showing heavy adverse drift for YES and a yes resting
    order open, run_maker_book cancels it, places nothing on yes, and
    records reason='toxicity_pull'."""
    env = book_env  # fixture: book, cfg, market, quote, feats etc.
    cfg = dataclasses.replace(env.cfg, toxicity_pull_drift=0.02)
    # seed an open yes resting order via a prior tick, then tick again with
    # tox_raw = (-0.05, 0.0): drift 5 points against yes
    run_first_tick_placing_yes(env, cfg)
    C.run_maker_book(env.book, tox_raw=(-0.05, 0.0), cfg=cfg, **env.tick_kwargs)
    assert env.book.open_orders(env.ticker) == []          # cancelled
    reasons = [r["reason"] for r in env.prediction_rows()]
    assert "toxicity_pull" in reasons


def test_tox_raw_none_is_passthrough(book_env):
    """tox_raw=None (default) with knobs set must behave exactly as before:
    identical orders placed, no toxicity_pull rows."""
```

(Write these against the real fixture names found in Step 1's grep — the
assertions above are the contract; the setup mirrors the existing file.)

- [ ] **Step 2: Run to verify failure** — `TypeError: unexpected keyword 'tox_raw'`

- [ ] **Step 3: Implement in `challengers.py`**

Add `tox_raw=None` to `run_maker_book`'s signature and import `toxicity`.
Replace the step-7 block's action application:

```python
    # 7. maker: diff desired resting orders against this book's open orders
    open_orders = [quoter.RestingOrder(o["id"], o["ticker"], o["side"],
                                       o["price_cents"], o["contracts"])
                   for o in book.open_orders(ticker)]
    acts = quoter.desired_orders(p_up, quote, open_orders, False, cfg)
    acts, tox_suppressed, tox_cancelled = toxicity.filter_acts(
        acts, open_orders, toxicity.toxic_sides(tox_raw, cfg))
    placed = False
    for act in acts:
        if act.op == "cancel":
            book.cancel_order(act.order_id, now_ts)
        elif act.op == "place":
            placed = True
            pid = record_view("", decided=f"rest_{act.side}")
            book.insert_order(prediction_id=pid, ticker=ticker, side=act.side,
                price_cents=act.price_cents, contracts=act.contracts,
                placed_ts=now_ts, on_book=on_book)
    if not placed:
        if tox_cancelled or (tox_suppressed and first_eval):
            record_view("toxicity_pull")   # decision event, not a heartbeat
        elif first_eval:
            record_view("eval")
```

- [ ] **Step 4: Implement in `scheduler.py` challenger step**

Before the `for c in active:` book loop (after `prints = ...`), compute the
shared signal once, only when some active book needs it:

```python
        tox_raw = None
        if any(c.cfg.toxicity_pull_drift > 0 or c.cfg.toxicity_pull_mom_bps > 0
               for c in active):
            tox_raw = toxicity.raw_signals(conn, market["ticker"], now_ts,
                                           f2["market_mid"], f2["ret_1m"])
```

and pass `tox_raw=tox_raw` in the `C.run_maker_book(...)` call. Import
`toxicity` at the top of scheduler.py.

- [ ] **Step 5: Run the new tests + the challenger invariance suite**

Run: `.venv/bin/python -m pytest tests/test_toxicity_integration.py -v && .venv/bin/python -m pytest tests/ -q -k "challenger or invariance"`
Expected: new tests pass; `test_incumbent_invariance` and all challenger tests pass unmodified.

- [ ] **Step 6: Commit**

```bash
git add src/btc_edge/challengers.py src/btc_edge/scheduler.py tests/test_toxicity_integration.py
git commit -m "feat: toxicity pull in challenger maker tick (shared once-per-tick signal)"
```

---

### Task 3: Incumbent integration

**Files:**
- Modify: `src/btc_edge/scheduler.py` (`quote_iteration` maker section, ~lines 536-598)
- Test: extend `tests/test_toxicity_integration.py`

**Interfaces:**
- Consumes: Task 1 helpers. No new interfaces produced.

- [ ] **Step 1: Write the failing test** — mirror of Task 2's but through the
incumbent path: a `quote_iteration`-level test (copy the existing
quote_iteration paper-mode test fixture) asserting that with
`toxicity_pull_drift=0.02` and a seeded adverse prior quote in the quotes
table, an open yes paper order is cancelled and `reason="toxicity_pull"` is
recorded; and that with knobs at default the behavior is byte-identical
(reuse an existing invariance-style assertion).

- [ ] **Step 2: Verify failure.**

- [ ] **Step 3: Implement.** In `quote_iteration` after
`acts = quoter.desired_orders(...)` (~line 561):

```python
        tox_raw = None
        if cfg.toxicity_pull_drift > 0 or cfg.toxicity_pull_mom_bps > 0:
            tox_raw = toxicity.raw_signals(conn, ticker, now_ts,
                                           f2["market_mid"], f2["ret_1m"])
        acts, tox_suppressed, tox_cancelled = toxicity.filter_acts(
            acts, open_orders, toxicity.toxic_sides(tox_raw, cfg))
```

In the paper branch's `if not placed:` heartbeat (~line 594), record
`"toxicity_pull"` when `tox_cancelled or tox_suppressed`, else the existing
resting/no_edge choice. Same one-line change in the engine branch's
`else:` heartbeat (~line 579).

- [ ] **Step 4: Run the full suite** — `.venv/bin/python -m pytest tests/ -q`
Expected: everything passes (500+ tests).

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/scheduler.py tests/test_toxicity_integration.py
git commit -m "feat: toxicity pull in incumbent maker path (default-off)"
```

---

### Task 4: challengers.toml books + deploy

**Files:**
- Modify: `challengers.toml`

- [ ] **Step 1: Append the two v2tox grid blocks** (existing kF block untouched):

```toml
# v2tox (2026-07-27): toxicity-pull out-of-sample test. Thresholds FROZEN
# from analysis/fills/diagnose.py (drift 0.02 prob-units, momentum 2 bps) --
# the grid validates, it does not tune. Existing kF books above are the
# margin-matched controls. Success bar: beat the matched kF control on net
# P&L with consistent sign across margins after >=300 settled each.
[[grid]]
model_group = "v2tox"
models_dir = "models/v2"
enabled = true
axes = { maker_margin_cents = [1.0, 2.0, 3.0, 4.0, 5.0], kelly_sizing = [false], toxicity_pull_drift = [0.02], toxicity_pull_mom_bps = [0.0, 2.0] }

[[grid]]
model_group = "v2tox"
models_dir = "models/v2"
enabled = true
axes = { maker_margin_cents = [1.0, 2.0, 3.0, 4.0, 5.0], kelly_sizing = [false], toxicity_pull_drift = [0.0], toxicity_pull_mom_bps = [2.0] }
```

- [ ] **Step 2: Validate loading** —

```bash
.venv/bin/python -c "
from btc_edge.challengers import load_challengers
from btc_edge.config import load_config
cs = load_challengers('challengers.toml', load_config('config.toml'))
print(len(cs), 'books');
assert len(cs) == 20, [c.name for c in cs]
print('\n'.join(c.name for c in cs if c.model_group == 'v2tox'))"
```

Expected: `20 books` and 15 distinct v2tox names.

- [ ] **Step 3: Full suite one more time** — `.venv/bin/python -m pytest tests/ -q` → all pass.

- [ ] **Step 4: Commit, push, restart the daemon**

```bash
git add challengers.toml
git commit -m "config: 15 v2tox toxicity-pull challenger books (frozen thresholds)"
git push origin main
launchctl kickstart -k gui/$(id -u)/com.jackleh.btc-edge
sleep 5 && tail -5 logs/daemon.err   # expect "challengers loaded: 20 across 1 model bundle(s)"
```

- [ ] **Step 5: Verify health** — `.venv/bin/btc-edge health` (daemon writing, no errors), then update memory with the deployment record.
