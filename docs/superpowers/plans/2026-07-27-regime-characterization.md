# Regime Characterization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Determine whether the v2 model's Brier-vs-market edge concentrates in identifiable market regimes (volatility, time-of-day, spread, strike distance), so a selectivity filter can be built — or rule that out with confidence intervals.

**Architecture:** A small standalone analysis package under `analysis/regime/` in the BTC-Edge repo (committed, reproducible, never imported by the daemon). Three data populations: (A) calibration — first prediction per market for the deployed model `v202607142217`, scored model-Brier vs market-mid-Brier; (B) economics — settled on-book challenger kF trades (flat sizing = deployed config) plus incumbent trades split maker/taker; (C) temporal — weekly-window replays over the full print span. Pure functions for bucketing and bootstrap stats (pytest-tested); thin runner scripts emit JSON + markdown results.

**Tech Stack:** Python 3.12 via `.venv/bin/python` (uv project), sqlite3 stdlib (read-only URI connections), numpy (already a dependency), existing `btc_edge` package for replay in Task 4, pytest for tests.

## Global Constraints

- **DB access is read-only, always:** `sqlite3.connect("file:data/btc_edge.db?mode=ro", uri=True)`. The live daemon holds WAL writes; never open RW from analysis code.
- All commands run from repo root `/Users/jackleh/BTC-Edge`; python is `.venv/bin/python`, pytest is `.venv/bin/python -m pytest`.
- Repo standard: any "tests pass" claim requires the pasted same-run pytest tail.
- Analysis code lives in `analysis/regime/`, tests in `tests/` (existing convention: flat `tests/test_*.py`).
- Every extraction function takes an explicit `as_of_ts` bound so results are reproducible while the daemon keeps writing.
- Pre-registered slices and interpretation rules (Task 3/Task 5 below) are frozen by this plan — do not add slices after looking at results.
- Bootstrap seed is fixed at 42, n_boot=10,000, 95% percentile CIs.
- Key constants: deployed model version `v202607142217` (train_end_ts 1781826300); Track B epochs: old 1784246400, new 1785189134; `horizon_minutes=15`.
- Commit after each task with a `analysis:` prefix.

---

### Task 1: Data extraction with reconciliation tests

**Files:**
- Create: `analysis/__init__.py` (empty)
- Create: `analysis/regime/__init__.py` (empty)
- Create: `analysis/regime/extract.py`
- Test: `tests/test_regime_extract.py`

**Interfaces:**
- Produces: `connect_ro(db_path: str) -> sqlite3.Connection` (row_factory=Row);
  `load_calibration(conn, model_version: str, as_of_ts: int) -> list[dict]` — one dict per market: keys `ticker, mark_ts, p_up, market_mid, outcome (0.0/1.0), sq_model, sq_market, typical_move_bps` plus all 18 feature keys flattened from the features JSON;
  `load_trades(conn, as_of_ts: int) -> list[dict]` — settled on-book paper trades, incumbent AND challengers, keys `book ("incumbent" or model_id), path ("maker"/"taker"), ticker, ts, side, pnl_cents, p_up, decided`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_regime_extract.py
import sqlite3

import pytest

from analysis.regime import extract

AS_OF = 1785189134  # new Track B epoch instant -- freezes every window below
MODEL = "v202607142217"
DB = "data/btc_edge.db"


@pytest.fixture(scope="module")
def conn():
    return extract.connect_ro(DB)


def test_connect_is_readonly(conn):
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("CREATE TABLE _scratch(x)")


def test_calibration_rows_score_correctly(conn):
    rows = extract.load_calibration(conn, MODEL, AS_OF)
    assert len(rows) > 800  # ~1,042 markets existed at recon time
    r = rows[0]
    # squared errors must be consistent with p/outcome on every row
    for r in rows:
        assert r["outcome"] in (0.0, 1.0)
        assert abs(r["sq_model"] - (r["p_up"] - r["outcome"]) ** 2) < 1e-12
        assert abs(r["sq_market"] - (r["market_mid"] - r["outcome"]) ** 2) < 1e-12
        assert 0.0 < r["market_mid"] < 1.0
        assert "vol_15m" in r and "delta_bps" in r and "dow" in r
    # one row per ticker (first-eval only)
    tickers = [r["ticker"] for r in rows]
    assert len(tickers) == len(set(tickers))


def test_calibration_matches_independent_sql(conn):
    rows = extract.load_calibration(conn, MODEL, AS_OF)
    n = conn.execute(
        """SELECT COUNT(*) c FROM (
             SELECT p.ticker FROM predictions p
             JOIN kalshi_markets m ON m.ticker=p.ticker
             WHERE p.model_version=? AND m.result IN ('yes','no')
               AND p.mark_ts < ? AND p.features IS NOT NULL
             GROUP BY p.ticker)""", (MODEL, AS_OF)).fetchone()["c"]
    assert len(rows) == n


def test_trades_reconcile_with_direct_sums(conn):
    trades = extract.load_trades(conn, AS_OF)
    inc = [t for t in trades if t["book"] == "incumbent"]
    # independent SQL total for the incumbent, same bound
    row = conn.execute(
        """SELECT COUNT(*) c, SUM(t.pnl_cents) s FROM trades t
           JOIN predictions p ON p.id=t.prediction_id
           WHERE t.status='settled' AND t.mode='paper' AND t.on_book=1
             AND t.ts < ?""", (AS_OF,)).fetchone()
    assert len(inc) == row["c"]
    assert sum(t["pnl_cents"] for t in inc) == row["s"]
    # every trade classifies as exactly one path, and paths partition the total
    assert all(t["path"] in ("maker", "taker") for t in trades)
    maker = sum(t["pnl_cents"] for t in inc if t["path"] == "maker")
    taker = sum(t["pnl_cents"] for t in inc if t["path"] == "taker")
    assert maker + taker == row["s"]


def test_trades_include_challenger_books(conn):
    trades = extract.load_trades(conn, AS_OF)
    books = {t["book"] for t in trades}
    assert "incumbent" in books
    assert any(b.startswith("v2-mm") for b in books)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_regime_extract.py -v`
Expected: FAIL / ERROR with `ModuleNotFoundError: No module named 'analysis'`

- [ ] **Step 3: Write the implementation**

```python
# analysis/regime/extract.py
"""Read-only extraction of the three regime-analysis populations.

Every function takes as_of_ts so results are frozen/reproducible while the
live daemon keeps appending rows. DB is opened mode=ro -- analysis must
never contend for the daemon's WAL write lock.
"""
import json
import sqlite3


def connect_ro(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def load_calibration(conn, model_version: str, as_of_ts: int) -> list[dict]:
    """One row per settled market: the FIRST prediction row (min id) the
    deployed model recorded for that ticker, scored against the outcome.
    market_mid comes from the stored features JSON (the mid the model was
    anchored to at that mark), so sq_market is the market's own Brier term."""
    rows = conn.execute(
        """SELECT p.*, m.result FROM predictions p
           JOIN kalshi_markets m ON m.ticker=p.ticker
           WHERE p.id IN (
             SELECT MIN(p2.id) FROM predictions p2
             WHERE p2.model_version=? AND p2.mark_ts < ?
               AND p2.features IS NOT NULL
             GROUP BY p2.ticker)
           AND m.result IN ('yes','no')""", (model_version, as_of_ts)).fetchall()
    out = []
    for r in rows:
        feats = json.loads(r["features"])
        mid = feats.get("market_mid")
        if mid is None or not (0.0 < mid < 1.0):
            continue
        outcome = 1.0 if r["result"] == "yes" else 0.0
        out.append({
            "ticker": r["ticker"], "mark_ts": r["mark_ts"], "p_up": r["p_up"],
            "market_mid": mid, "outcome": outcome,
            "sq_model": (r["p_up"] - outcome) ** 2,
            "sq_market": (mid - outcome) ** 2,
            "typical_move_bps": r["typical_move_bps"], **feats})
    return out


def _path(decided: str) -> str:
    return "maker" if (decided or "").startswith("rest_") else "taker"


def load_trades(conn, as_of_ts: int) -> list[dict]:
    """Settled on-book paper trades for the incumbent and every challenger,
    labeled with book and execution path."""
    out = []
    for r in conn.execute(
            """SELECT t.ticker, t.ts, t.side, t.pnl_cents, p.p_up, p.decided
               FROM trades t JOIN predictions p ON p.id=t.prediction_id
               WHERE t.status='settled' AND t.mode='paper' AND t.on_book=1
                 AND t.ts < ?""", (as_of_ts,)):
        out.append({"book": "incumbent", "path": _path(r["decided"]),
                    "ticker": r["ticker"], "ts": r["ts"], "side": r["side"],
                    "pnl_cents": r["pnl_cents"], "p_up": r["p_up"],
                    "decided": r["decided"]})
    for r in conn.execute(
            """SELECT t.model_id, t.ticker, t.ts, t.side, t.pnl_cents,
                      p.p_up, p.decided
               FROM challenger_trades t
               JOIN challenger_predictions p
                 ON p.id=t.prediction_id AND p.model_id=t.model_id
               WHERE t.status='settled' AND t.mode='paper' AND t.on_book=1
                 AND t.ts < ?""", (as_of_ts,)):
        out.append({"book": r["model_id"], "path": _path(r["decided"]),
                    "ticker": r["ticker"], "ts": r["ts"], "side": r["side"],
                    "pnl_cents": r["pnl_cents"], "p_up": r["p_up"],
                    "decided": r["decided"]})
    return out
```

Also create the two empty `__init__.py` files:

```bash
touch analysis/__init__.py analysis/regime/__init__.py
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_regime_extract.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add analysis/ tests/test_regime_extract.py
git commit -m "analysis: regime study task 1 -- read-only extraction of calibration + trade populations"
```

---

### Task 2: Paired bootstrap statistics

**Files:**
- Create: `analysis/regime/stats.py`
- Test: `tests/test_regime_stats.py`

**Interfaces:**
- Consumes: nothing from Task 1 (pure numpy).
- Produces: `paired_edge_ci(sq_market: list[float], sq_model: list[float], n_boot=10000, seed=42) -> dict` with keys `n, edge, lo, hi` where edge = mean(sq_market - sq_model), positive = model better than market;
  `mean_ci(values: list[float], n_boot=10000, seed=42) -> dict` with keys `n, mean, lo, hi`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_regime_stats.py
import numpy as np

from analysis.regime import stats


def test_paired_edge_constant_diff_collapses():
    sq_mkt = [0.30] * 50
    sq_mod = [0.20] * 50
    r = stats.paired_edge_ci(sq_mkt, sq_mod)
    assert r["n"] == 50
    assert abs(r["edge"] - 0.10) < 1e-12
    assert abs(r["lo"] - 0.10) < 1e-12 and abs(r["hi"] - 0.10) < 1e-12


def test_paired_edge_ci_covers_true_mean():
    rng = np.random.default_rng(7)
    diffs = rng.normal(0.02, 0.05, size=500)
    sq_mod = rng.uniform(0.1, 0.3, size=500)
    sq_mkt = sq_mod + diffs
    r = stats.paired_edge_ci(list(sq_mkt), list(sq_mod))
    assert r["lo"] < 0.02 < r["hi"]
    assert r["lo"] < r["edge"] < r["hi"]


def test_deterministic_given_seed():
    rng = np.random.default_rng(1)
    a = list(rng.uniform(0, 1, 100))
    b = list(rng.uniform(0, 1, 100))
    assert stats.paired_edge_ci(a, b) == stats.paired_edge_ci(a, b)


def test_mean_ci_basic():
    r = stats.mean_ci([-10.0, 10.0, -10.0, 10.0, 0.0])
    assert r["n"] == 5
    assert abs(r["mean"]) < 1e-12
    assert r["lo"] < 0 < r["hi"]


def test_empty_inputs():
    assert stats.paired_edge_ci([], [])["n"] == 0
    assert stats.mean_ci([])["n"] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_regime_stats.py -v`
Expected: FAIL / ERROR with `ModuleNotFoundError` (no `analysis.regime.stats`)

- [ ] **Step 3: Write the implementation**

```python
# analysis/regime/stats.py
"""Bootstrap CIs for the regime study. Percentile method, fixed seed --
these numbers go in a findings doc, so runs must be reproducible."""
import numpy as np


def paired_edge_ci(sq_market, sq_model, n_boot=10000, seed=42) -> dict:
    """Edge = mean(sq_market - sq_model); positive = model beats market.
    Paired bootstrap over per-market differences."""
    d = np.asarray(sq_market, float) - np.asarray(sq_model, float)
    n = len(d)
    if n == 0:
        return {"n": 0, "edge": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return {"n": n, "edge": float(d.mean()),
            "lo": float(np.quantile(means, 0.025)),
            "hi": float(np.quantile(means, 0.975))}


def mean_ci(values, n_boot=10000, seed=42) -> dict:
    v = np.asarray(values, float)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = v[idx].mean(axis=1)
    return {"n": n, "mean": float(v.mean()),
            "lo": float(np.quantile(means, 0.025)),
            "hi": float(np.quantile(means, 0.975))}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_regime_stats.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add analysis/regime/stats.py tests/test_regime_stats.py
git commit -m "analysis: regime study task 2 -- paired bootstrap CIs"
```

---

### Task 3: Pre-registered slices and the slice runner

**Files:**
- Create: `analysis/regime/slices.py`
- Create: `analysis/regime/run_slices.py`
- Test: `tests/test_regime_slices.py`

**Interfaces:**
- Consumes: `extract.connect_ro/load_calibration/load_trades`, `stats.paired_edge_ci/mean_ci` (exact signatures from Tasks 1-2).
- Produces: `analysis/regime/results/slices.json` and `slices.md`. JSON shape: `{"as_of_ts": int, "calibration": {slice_name: [{bucket, n, brier_model, brier_market, edge, lo, hi, excludes_zero}]}, "economics_kF_maker": {slice_name: [{bucket, n, pnl_mean_cents, lo, hi, excludes_zero}]}}`.

**The pre-registered slice set (FROZEN — no additions after results are seen):**

| slice | bucketing |
|---|---|
| `session` | UTC hour → `00-06`, `06-12`, `12-18`, `18-24` |
| `dow` | features `dow` 0-6 (Monday=0, matches `dt.weekday()` used in dataset build) |
| `vol_15m` | quintiles computed on the calibration population |
| `vol_ratio` | quintiles |
| `abs_delta_bps` | quintiles of `abs(delta_bps)` (distance from strike) |
| `mid_band` | `market_mid` → `<=0.20`, `0.20-0.35`, `0.35-0.65`, `0.65-0.80`, `>0.80` |
| `typical_move` | quintiles of `typical_move_bps` |
| `spread` | nearest quote within ±90s of mark_ts → `yes_ask-yes_bid` in `1-2`, `3-5`, `6-10`, `>10` cents; no quote → `unknown` (reported, no CI) |

- [ ] **Step 1: Write the failing test for the pure bucket functions**

```python
# tests/test_regime_slices.py
from analysis.regime import slices


def test_session_buckets():
    assert slices.session_of(0) == "00-06"
    assert slices.session_of(5) == "00-06"
    assert slices.session_of(6) == "06-12"
    assert slices.session_of(13) == "12-18"
    assert slices.session_of(23) == "18-24"


def test_quintile_edges_and_bucket():
    xs = list(range(100))  # 0..99
    edges = slices.quintile_edges(xs)
    assert len(edges) == 4
    assert slices.quintile_bucket(0, edges) == "q1"
    assert slices.quintile_bucket(99, edges) == "q5"
    # every value lands in exactly one bucket, all five occupied
    got = {slices.quintile_bucket(x, edges) for x in xs}
    assert got == {"q1", "q2", "q3", "q4", "q5"}


def test_mid_band():
    assert slices.mid_band(0.10) == "<=0.20"
    assert slices.mid_band(0.20) == "<=0.20"
    assert slices.mid_band(0.30) == "0.20-0.35"
    assert slices.mid_band(0.50) == "0.35-0.65"
    assert slices.mid_band(0.75) == "0.65-0.80"
    assert slices.mid_band(0.95) == ">0.80"


def test_spread_band():
    assert slices.spread_band(1) == "1-2"
    assert slices.spread_band(2) == "1-2"
    assert slices.spread_band(4) == "3-5"
    assert slices.spread_band(10) == "6-10"
    assert slices.spread_band(15) == ">10"
    assert slices.spread_band(None) == "unknown"


def test_hour_from_mark_ts():
    # 1785189134 = 2026-07-27 21:52:14 UTC
    assert slices.utc_hour(1785189134) == 21
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_regime_slices.py -v`
Expected: FAIL / ERROR with `ModuleNotFoundError` (no `analysis.regime.slices`)

- [ ] **Step 3: Write the bucket functions**

```python
# analysis/regime/slices.py
"""Pre-registered regime buckets (frozen by the 2026-07-27 plan -- do not
add slices after looking at results)."""
import datetime as dt

import numpy as np


def utc_hour(ts: int) -> int:
    return dt.datetime.fromtimestamp(ts, dt.UTC).hour


def session_of(hour: int) -> str:
    for lo, hi, name in ((0, 6, "00-06"), (6, 12, "06-12"),
                         (12, 18, "12-18"), (18, 24, "18-24")):
        if lo <= hour < hi:
            return name
    raise ValueError(f"bad hour {hour}")


def quintile_edges(xs) -> list:
    return [float(q) for q in np.quantile(np.asarray(xs, float),
                                          [0.2, 0.4, 0.6, 0.8])]


def quintile_bucket(x, edges) -> str:
    for i, e in enumerate(edges):
        if x <= e:
            return f"q{i + 1}"
    return "q5"


def mid_band(mid: float) -> str:
    if mid <= 0.20:
        return "<=0.20"
    if mid <= 0.35:
        return "0.20-0.35"
    if mid <= 0.65:
        return "0.35-0.65"
    if mid <= 0.80:
        return "0.65-0.80"
    return ">0.80"


def spread_band(spread_cents) -> str:
    if spread_cents is None:
        return "unknown"
    if spread_cents <= 2:
        return "1-2"
    if spread_cents <= 5:
        return "3-5"
    if spread_cents <= 10:
        return "6-10"
    return ">10"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_regime_slices.py -v`
Expected: 5 passed

- [ ] **Step 5: Write the runner**

```python
# analysis/regime/run_slices.py
"""Slice the calibration and economics populations by every pre-registered
regime bucket; emit results/slices.json + slices.md.

Usage: .venv/bin/python -m analysis.regime.run_slices [as_of_ts]
Default as_of_ts = 1785189134 (the 2026-07-27 Track B epoch move).
"""
import json
import os
import sys

from . import extract, slices, stats

MODEL = "v202607142217"
DB = "data/btc_edge.db"
OUT_DIR = os.path.join(os.path.dirname(__file__), "results")


def _nearest_spread(conn, ticker, ts):
    q = conn.execute(
        """SELECT yes_bid, yes_ask FROM quotes WHERE ticker=?
           AND ts BETWEEN ? AND ? ORDER BY ABS(ts-?) LIMIT 1""",
        (ticker, ts - 90, ts + 90, ts)).fetchone()
    if q is None or q["yes_ask"] is None or q["yes_bid"] is None:
        return None
    return q["yes_ask"] - q["yes_bid"]


def bucket_of(row, slice_name, edges):
    if slice_name == "session":
        return slices.session_of(slices.utc_hour(row["mark_ts"]))
    if slice_name == "dow":
        return str(int(row["dow"]))
    if slice_name == "mid_band":
        return slices.mid_band(row["market_mid"])
    if slice_name == "spread":
        return slices.spread_band(row["spread_cents"])
    value = {"vol_15m": row["vol_15m"], "vol_ratio": row["vol_ratio"],
             "abs_delta_bps": abs(row["delta_bps"]),
             "typical_move": row["typical_move_bps"]}[slice_name]
    return slices.quintile_bucket(value, edges[slice_name])


SLICE_NAMES = ["session", "dow", "vol_15m", "vol_ratio", "abs_delta_bps",
               "mid_band", "typical_move", "spread"]
QUINTILE_SLICES = ["vol_15m", "vol_ratio", "abs_delta_bps", "typical_move"]


def main(as_of_ts=1785189134):
    conn = extract.connect_ro(DB)
    cal = extract.load_calibration(conn, MODEL, as_of_ts)
    for r in cal:
        r["spread_cents"] = _nearest_spread(conn, r["ticker"], r["mark_ts"])
    edges = {s: slices.quintile_edges(
        [abs(r["delta_bps"]) if s == "abs_delta_bps"
         else (r["typical_move_bps"] if s == "typical_move" else r[s])
         for r in cal]) for s in QUINTILE_SLICES}

    calibration = {}
    for s in SLICE_NAMES:
        groups = {}
        for r in cal:
            groups.setdefault(bucket_of(r, s, edges), []).append(r)
        rows = []
        for bucket in sorted(groups):
            g = groups[bucket]
            if bucket == "unknown":
                rows.append({"bucket": bucket, "n": len(g)})
                continue
            ci = stats.paired_edge_ci([x["sq_market"] for x in g],
                                      [x["sq_model"] for x in g])
            rows.append({"bucket": bucket, "n": ci["n"],
                         "brier_model": sum(x["sq_model"] for x in g) / len(g),
                         "brier_market": sum(x["sq_market"] for x in g) / len(g),
                         "edge": ci["edge"], "lo": ci["lo"], "hi": ci["hi"],
                         "excludes_zero": bool(ci["lo"] > 0 or ci["hi"] < 0)})
        calibration[s] = rows

    # economics: kF challenger maker trades only (flat sizing == deployed
    # config; taker is un-deployable and excluded from this population)
    trades = [t for t in extract.load_trades(conn, as_of_ts)
              if t["book"].endswith("-kF") and t["path"] == "maker"]
    cal_by_ticker = {r["ticker"]: r for r in cal}
    economics = {}
    for s in SLICE_NAMES:
        groups = {}
        for t in trades:
            r = cal_by_ticker.get(t["ticker"])
            if r is None:
                continue  # trade on a market outside the calibration window
            groups.setdefault(bucket_of(r, s, edges), []).append(t)
        rows = []
        for bucket in sorted(groups):
            g = groups[bucket]
            if bucket == "unknown":
                rows.append({"bucket": bucket, "n": len(g)})
                continue
            ci = stats.mean_ci([t["pnl_cents"] for t in g])
            rows.append({"bucket": bucket, "n": ci["n"],
                         "pnl_mean_cents": ci["mean"], "lo": ci["lo"],
                         "hi": ci["hi"],
                         "excludes_zero": bool(ci["lo"] > 0 or ci["hi"] < 0)})
        economics[s] = rows

    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"as_of_ts": as_of_ts, "model_version": MODEL,
           "quintile_edges": edges, "calibration": calibration,
           "economics_kF_maker": economics}
    with open(os.path.join(OUT_DIR, "slices.json"), "w") as f:
        json.dump(out, f, indent=2)
    _write_md(out)
    print(f"wrote {OUT_DIR}/slices.json and slices.md "
          f"({len(cal)} markets, {len(trades)} kF maker trades)")


def _write_md(out):
    lines = [f"# Regime slices (as_of_ts={out['as_of_ts']}, "
             f"model={out['model_version']})", ""]
    for section in ("calibration", "economics_kF_maker"):
        lines += [f"## {section}", ""]
        for s, rows in out[section].items():
            lines += [f"### {s}", "",
                      "| bucket | n | " +
                      ("brier_m | brier_k | edge | 95% CI | sig |"
                       if section == "calibration"
                       else "pnl/trade (c) | 95% CI | sig |")]
            lines.append("|---|---|---|---|---|---|" if section == "calibration"
                         else "|---|---|---|---|---|")
            for r in rows:
                if "edge" in r:
                    lines.append(
                        f"| {r['bucket']} | {r['n']} | {r['brier_model']:.4f} "
                        f"| {r['brier_market']:.4f} | {r['edge']:+.4f} "
                        f"| [{r['lo']:+.4f}, {r['hi']:+.4f}] "
                        f"| {'YES' if r['excludes_zero'] else ''} |")
                elif "pnl_mean_cents" in r:
                    lines.append(
                        f"| {r['bucket']} | {r['n']} | {r['pnl_mean_cents']:+.2f} "
                        f"| [{r['lo']:+.2f}, {r['hi']:+.2f}] "
                        f"| {'YES' if r['excludes_zero'] else ''} |")
                else:
                    lines.append(f"| {r['bucket']} | {r['n']} | — | — | |")
            lines.append("")
    with open(os.path.join(OUT_DIR, "slices.md"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1785189134)
```

- [ ] **Step 6: Run the runner and sanity-check output**

Run: `.venv/bin/python -m analysis.regime.run_slices`
Expected: prints `wrote .../slices.json and slices.md (~1042 markets, ~1900+ kF maker trades)`; `slices.md` has a table per slice; total n across any calibration slice's buckets (excluding `unknown`) equals the market count.

- [ ] **Step 7: Commit**

```bash
git add analysis/regime/slices.py analysis/regime/run_slices.py tests/test_regime_slices.py analysis/regime/results/
git commit -m "analysis: regime study task 3 -- pre-registered slices + runner, first results"
```

---

### Task 4: Temporal windows — weekly replay curve

**Files:**
- Create: `analysis/regime/run_windows.py`
- Test: none new (this is a thin orchestration of the already-tested `run_maker_replay`; its output is validated by the reconciliation step below)

**Interfaces:**
- Consumes: `btc_edge.replay_v2.run_maker_replay(conn, model, stats, cfg, fill_mode="prints", min_close_ts=..., max_close_ts=...)`, `btc_edge.model.load`, `btc_edge.movestats.load_stats`, `btc_edge.config.load_config`.
- Produces: `analysis/regime/results/windows.json` + `windows.md`: per 7-day window `{start, end, n_traded, pnl_cents, brier_traded_model, brier_traded_price, realized_vol_bps}`.

- [ ] **Step 1: Write the runner**

```python
# analysis/regime/run_windows.py
"""Weekly-window replay of the deployed incumbent over the full print span:
the temporal regime curve. Answers 'does the edge come and go by window,
and does window realized vol explain it?'

NOTE: cfg is read from config.toml, which now has kelly_sizing=false --
window P&L is flat-sized, matching the deployed config going forward (NOT
comparable to pre-2026-07-27 kelly-era replay numbers).

Usage: .venv/bin/python -m analysis.regime.run_windows [as_of_ts]
"""
import datetime as dt
import json
import os
import sys

import numpy as np

from btc_edge import model as model_mod, movestats, replay_v2
from btc_edge.config import load_config
from btc_edge.store import connect_ro as _daemon_ro  # ro connect w/ Row factory

from .extract import connect_ro

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
WEEK = 7 * 86400


def realized_vol_bps(conn, start, end, source="binance") -> float | None:
    closes = [r[0] for r in conn.execute(
        "SELECT close FROM candles WHERE source=? AND ts>=? AND ts<? ORDER BY ts",
        (source, start, end))]
    if len(closes) < 100:
        return None
    lr = np.diff(np.log(np.asarray(closes, float)))
    return float(np.std(lr) * 1e4)  # per-minute log-return std, in bps


def main(as_of_ts):
    cfg = load_config("config.toml")
    conn = connect_ro(cfg.db_path)
    m = model_mod.load(cfg.models_v2_dir)
    stats = movestats.load_stats("models/move_stats.json")
    boundary = m.train_end_ts + cfg.horizon_minutes * 60
    windows = []
    start = boundary
    while start < as_of_ts:
        end = min(start + WEEK, as_of_ts)
        r = replay_v2.run_maker_replay(conn, m, stats, cfg, fill_mode="prints",
                                       min_close_ts=start, max_close_ts=end)
        windows.append({
            "start": start, "end": end,
            "start_date": dt.datetime.fromtimestamp(start, dt.UTC).strftime("%m-%d"),
            "n_traded": r.n_traded, "pnl_cents": r.pnl_cents,
            "brier_traded_model": r.brier_traded_model,
            "brier_traded_price": r.brier_traded_price,
            "realized_vol_bps": realized_vol_bps(conn, start, end)})
        print(f"window {windows[-1]['start_date']}: n={r.n_traded} "
              f"pnl={r.pnl_cents / 100:+.2f} "
              f"bm={r.brier_traded_model} bp={r.brier_traded_price}")
        start = end
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"as_of_ts": as_of_ts, "model_train_end_ts": m.train_end_ts,
           "kelly_sizing": cfg.kelly_sizing, "windows": windows}
    with open(os.path.join(OUT_DIR, "windows.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["# Weekly replay windows", "",
             "| window | n_traded | P&L | brier_model | brier_price | vol (bps/min) |",
             "|---|---|---|---|---|---|"]
    for w in windows:
        bm = f"{w['brier_traded_model']:.4f}" if w["brier_traded_model"] else "—"
        bp = f"{w['brier_traded_price']:.4f}" if w["brier_traded_price"] else "—"
        rv = f"{w['realized_vol_bps']:.1f}" if w["realized_vol_bps"] else "—"
        lines.append(f"| {w['start_date']} | {w['n_traded']} "
                     f"| {w['pnl_cents'] / 100:+.2f} | {bm} | {bp} | {rv} |")
    with open(os.path.join(OUT_DIR, "windows.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT_DIR}/windows.json and windows.md ({len(windows)} windows)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1785189134)
```

Note: if `btc_edge.store` has no `connect_ro`, drop that import (it is unused after the edit above — `extract.connect_ro` opens the DB). Check with `grep -n "def connect_ro" src/btc_edge/store.py` and keep only the working import.

- [ ] **Step 2: Run it**

Run: `.venv/bin/python -m analysis.regime.run_windows`
Expected: ~5-6 window lines printed (boundary ≈ 2026-06-19 → epoch instant), then `wrote .../windows.json`. Each window should have n_traded > 0 (prints coverage spans the whole range).

- [ ] **Step 3: Reconcile against the known full-span number**

The sum of window P&L will NOT exactly equal one full-span replay (positions can straddle window boundaries and flat sizing differs from the kelly-era evals), but the *count* should reconcile approximately: `sum(n_traded)` across windows should be within ~2% of a single full-span replay's `n_traded` run at the same config. Run the check:

```bash
.venv/bin/python -c "
import json
from btc_edge import model as model_mod, movestats, replay_v2
from btc_edge.config import load_config
from analysis.regime.extract import connect_ro
cfg = load_config('config.toml'); conn = connect_ro(cfg.db_path)
m = model_mod.load(cfg.models_v2_dir)
stats = movestats.load_stats('models/move_stats.json')
r = replay_v2.run_maker_replay(conn, m, stats, cfg, fill_mode='prints',
                               max_close_ts=1785189134)
w = json.load(open('analysis/regime/results/windows.json'))
total = sum(x['n_traded'] for x in w['windows'])
print('full-span n_traded:', r.n_traded, ' windows sum:', total)
assert abs(total - r.n_traded) / r.n_traded < 0.02, 'window split diverges'
print('reconciled OK')
"
```

Expected: `reconciled OK`

- [ ] **Step 4: Commit**

```bash
git add analysis/regime/run_windows.py analysis/regime/results/
git commit -m "analysis: regime study task 4 -- weekly replay windows + realized vol"
```

---

### Task 5: Findings document, dashboard artifact, memory

**Files:**
- Create: `analysis/regime/FINDINGS.md`
- Update: memory file `btc-edge-status-2026-07-27.md` (or a new memory if findings are substantial)

**Interfaces:**
- Consumes: `analysis/regime/results/slices.{json,md}` and `windows.{json,md}` from Tasks 3-4.

**Interpretation rules (FROZEN before looking at results):**
1. ~40 CI tests will be run across the slice buckets; at 95% CIs, **~2 spurious "excludes_zero" flags are expected by chance**. State this in the doc.
2. A bucket is a **candidate regime** only if ALL of: (a) calibration edge CI excludes zero in the model's favor, (b) the same bucket's kF-maker P&L points the same direction (its CI need not exclude zero, but its sign must agree), (c) n ≥ 100 in the calibration population.
3. A candidate regime is a **filter recommendation** only if it also survives the temporal check: recompute its calibration edge separately on the first and second halves of the window and both halves agree in sign.
4. If nothing qualifies, the honest conclusion is "no identifiable regime concentration at current sample sizes" — write that, plus what sample size would be needed (from the observed CI widths), rather than shopping for a weaker bar.

- [ ] **Step 1: Write FINDINGS.md**

Structure (fill each section from the actual results — no number invented, every number traceable to `slices.json`/`windows.json`):

```markdown
# Regime characterization findings (2026-07-27)

## Question
Does the deployed v2 model's Brier-vs-market edge concentrate in
identifiable regimes (vol / time / spread / strike distance / price band)?

## Data
- Calibration: N first-eval markets, model v202607142217, 2026-07-14 →
  2026-07-27 (as_of_ts 1785189134)
- Economics: N settled on-book kF-challenger maker trades (flat sizing)
- Temporal: 6 weekly replay windows, 2026-06-19 → 2026-07-27

## Headline result
[1-3 sentences: either the qualifying regime(s), or "none qualified".]

## Slice results
[The slices.md tables, annotated: which excludes_zero flags survive rules
2-3, which are presumed chance (rule 1).]

## Temporal curve
[windows.md table + reading: does edge sign flip window to window? Does
realized vol correlate?]

## Verdict per the pre-registered rules
[Explicit: candidate regimes found → filter recommendation & exact next
step; or none → what evidence would change this.]
```

- [ ] **Step 2: Build the dashboard artifact**

Follow the dataviz skill (already loaded this session; re-check `references/palette.md` values). One HTML page in the scratchpad, published via the Artifact tool (new artifact, favicon 🔬): small-multiple bar-with-CI-whisker panels per slice (calibration edge, one panel per slice, buckets on y, edge with CI on x, zero line prominent), plus the weekly edge/P&L curve. Include a table view. Light+dark theme per the palette reference.

- [ ] **Step 3: Update memory**

Update `btc-edge-status-2026-07-27.md` (or add `btc-edge-regime-study-2026-07-27.md` if findings warrant their own entry): the verdict, the qualifying regimes if any, and the pointer to `analysis/regime/FINDINGS.md`.

- [ ] **Step 4: Commit and push**

```bash
git add analysis/regime/FINDINGS.md
git commit -m "analysis: regime study task 5 -- findings"
git push origin main
```

---

## Self-Review

**Spec coverage:** The session goal was "characterize when the edge shows up — vol regime, time-of-day, spread, strike distance — with statistical honesty, aimed at a deployable selectivity filter." Task 3 covers all four named dimensions plus dow/mid-band/typical-move; Task 2 provides the CI machinery (goal #2 from the session's priority list folded in); Task 4 covers the window-to-window mystery that motivated the study; Task 5's frozen rules prevent post-hoc slice shopping and define exactly when a filter is warranted. Covered.

**Placeholder scan:** No TBDs. Task 5's FINDINGS.md is a template by nature (numbers don't exist until Tasks 3-4 run) but every section names its exact data source. Task 4 has one deliberate conditional (the `store.connect_ro` import — verified inline with a grep instruction and a fallback that removes the dependency).

**Type consistency:** `paired_edge_ci`/`mean_ci` return dicts with the keys the runner reads (`n/edge/lo/hi`, `n/mean/lo/hi`) — checked. `load_calibration` flattens feature keys (`vol_15m`, `delta_bps`, `dow`, `market_mid`) which `bucket_of` reads directly — checked. `load_trades` returns `book`/`path`/`pnl_cents`/`ticker` which the economics section reads — checked. `run_maker_replay` result attributes (`n_traded`, `pnl_cents`, `brier_traded_model`, `brier_traded_price`, `first_close_ts`) match `_replay_metrics` usage in `candidates.py` — checked against source this session.
