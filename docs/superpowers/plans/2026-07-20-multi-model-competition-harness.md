# Multi-Model Competition Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run a few dozen challenger models (each a `models_dir` + strategy-knob bundle) trading the same KXBTC15M markets live-paper alongside the deployed incumbent, in isolated `challenger_*` tables, with a grouped leaderboard and a human-run `promote` command — without touching the incumbent's code or data.

**Architecture:** One daemon, one SQLite DB. The incumbent keeps its existing tables and code path byte-identical. All challenger state lives in new `challenger_*` tables written only through a `ChallengerBook`. The quote loop gains one additive, hardened step after the incumbent tick: compute shared features + one prediction per distinct model bundle, then run each challenger's maker book off the same quote and prints. Aggregation and promotion are separate read-only modules.

**Tech Stack:** Python 3.12 (managed via `uv`), SQLite (WAL), XGBoost + isotonic model artifacts, `pytest`. All commands run via `uv run`.

## Global Constraints

- **Non-destructiveness contract (every task upholds all five):**
  1. Only `CREATE TABLE IF NOT EXISTS challenger_*` — never `ALTER` an incumbent table (`predictions`/`trades`/`paper_orders`).
  2. Challenger writes go only through `ChallengerBook` / challenger module functions, only to `challenger_*` tables.
  3. No edits to incumbent read/write SQL in `quote_iteration`, `run_cycle`, `report`, `broker.reconcile`, `risk_state_from_db`. New behavior = new functions.
  4. The challenger quote-loop step and settlement step are additive and wrapped per-challenger in try/except that logs and continues.
  5. With an absent/empty `challengers.toml`, the daemon is behaviorally identical to today.
- **Challengers are always paper.** No `live_orders`, no `LiveOrderEngine`, no Kalshi order placement, ever.
- **Challenger SQL lives in `challengers.py` / `leaderboard.py` / `promote.py`**, not `store.py` (store.py gains only the schema). Rationale: co-locate challenger logic and support per-tick batched commits (`ChallengerBook` methods do NOT commit; the caller commits once per tick).
- **Feature contract:** challenger models consume the same V2 feature vector the incumbent maker model does (`_v2_features`). Different feature sets are out of scope (Spec 2).
- **Run tests with:** `uv run pytest <path> -v`. Source `~/.kalshi/btc-edge.env` is NOT needed for tests (they use temp DBs and fakes).
- **Never run a bulk backfill against the live DB while the daemon runs** (WAL-lock footgun). Not relevant to these tasks (temp DBs), but do not add live-DB writes to tests.
- **Commit message trailer** (every commit):
  ```
  Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01L1q8Vi67NvuYsVFNwgiwAv
  ```

---

### Task 1: Challenger tables in the schema

**Files:**
- Modify: `src/btc_edge/store.py` (append to the `_SCHEMA` string, ends just before line ~109 `PRIMARY KEY(hour_ts, env, endpoint));` / the closing `"""`)
- Test: `tests/test_store_challengers.py` (create)

**Interfaces:**
- Produces: tables `challenger_models`, `challenger_predictions`, `challenger_orders`, `challenger_trades` created by `store.connect(db_path)`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_store_challengers.py
from btc_edge import store

def _cols(conn, table):
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}

def test_challenger_tables_created(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    tables = {r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"challenger_models", "challenger_predictions",
            "challenger_orders", "challenger_trades"} <= tables

def test_challenger_columns(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    assert _cols(conn, "challenger_models") >= {
        "model_id", "model_group", "models_dir", "knobs_json", "enabled", "created_ts"}
    assert _cols(conn, "challenger_predictions") >= {
        "id", "model_id", "mark_ts", "ticker", "p_up", "model_version", "decided", "reason"}
    assert _cols(conn, "challenger_orders") >= {
        "id", "model_id", "prediction_id", "ticker", "side", "price_cents",
        "contracts", "filled_contracts", "status", "placed_ts", "on_book"}
    assert _cols(conn, "challenger_trades") >= {
        "id", "model_id", "prediction_id", "ticker", "side", "contracts",
        "price_cents", "fee_cents", "ts", "status", "result", "pnl_cents", "on_book"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_store_challengers.py -v`
Expected: FAIL (tables do not exist).

- [ ] **Step 3: Append the schema**

In `src/btc_edge/store.py`, inside the `_SCHEMA = """ ... """` string, add these statements just before the closing `"""`:

```sql
CREATE TABLE IF NOT EXISTS challenger_models(
  model_id TEXT PRIMARY KEY,
  model_group TEXT NOT NULL,
  models_dir TEXT NOT NULL,
  knobs_json JSON NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1,
  created_ts INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS challenger_predictions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model_id TEXT NOT NULL,
  mark_ts INTEGER NOT NULL, ticker TEXT, p_up REAL, baseline_p REAL,
  strike REAL, typical_move_bps REAL, features JSON, model_version TEXT,
  decided TEXT, reason TEXT, created_ts INTEGER);
CREATE TABLE IF NOT EXISTS challenger_orders(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model_id TEXT NOT NULL,
  prediction_id INTEGER, ticker TEXT NOT NULL, side TEXT NOT NULL,
  price_cents INTEGER NOT NULL, contracts INTEGER NOT NULL,
  filled_contracts INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'open',
  placed_ts INTEGER NOT NULL, closed_ts INTEGER,
  on_book INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS challenger_trades(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model_id TEXT NOT NULL,
  prediction_id INTEGER, ticker TEXT, mode TEXT, side TEXT,
  contracts INTEGER, price_cents INTEGER, fee_cents INTEGER, ts INTEGER,
  status TEXT NOT NULL DEFAULT 'open', result TEXT, pnl_cents INTEGER,
  on_book INTEGER NOT NULL DEFAULT 1);
CREATE INDEX IF NOT EXISTS idx_chal_orders_model_ticker
  ON challenger_orders(model_id, ticker, status);
CREATE INDEX IF NOT EXISTS idx_chal_trades_model_ticker
  ON challenger_trades(model_id, ticker, status);
CREATE INDEX IF NOT EXISTS idx_chal_preds_model_mark
  ON challenger_predictions(model_id, mark_ts);
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_store_challengers.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/store.py tests/test_store_challengers.py
git commit -m "feat: challenger_* tables in schema"
```

---

### Task 2: `challengers.toml` loader + grid expansion

**Files:**
- Create: `src/btc_edge/challengers.py`
- Test: `tests/test_challengers_load.py`

**Interfaces:**
- Consumes: `config.Config` (base cfg), `dataclasses.replace`.
- Produces:
  - `@dataclass(frozen=True) class Challenger: name: str; model_group: str; models_dir: str; cfg: Config; enabled: bool`
  - `load_challengers(path: str, base_cfg: Config) -> list[Challenger]`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_challengers_load.py
import pytest
from btc_edge.config import Config
from btc_edge import challengers as C

def _write(tmp_path, text):
    p = tmp_path / "challengers.toml"
    p.write_text(text)
    return str(p)

def test_missing_file_is_empty(tmp_path):
    assert C.load_challengers(str(tmp_path / "nope.toml"), Config()) == []

def test_explicit_challenger(tmp_path):
    path = _write(tmp_path, '''
[[challenger]]
name = "wide-band"
models_dir = "models/v2"
knobs = { maker_margin_cents = 4.0, kelly_sizing = false }
''')
    cs = C.load_challengers(path, Config())
    assert len(cs) == 1
    c = cs[0]
    assert c.name == "wide-band" and c.model_group == "wide-band"
    assert c.models_dir == "models/v2" and c.enabled is True
    assert c.cfg.maker_margin_cents == 4.0 and c.cfg.kelly_sizing is False
    # untouched knob inherits the base config
    assert c.cfg.min_ev_cents == Config().min_ev_cents

def test_grid_expands_to_product(tmp_path):
    path = _write(tmp_path, '''
[[grid]]
model_group = "v2"
models_dir = "models/v2"
axes = { maker_margin_cents = [1.0, 2.0, 3.0], kelly_sizing = [true, false] }
''')
    cs = C.load_challengers(path, Config())
    assert len(cs) == 6
    assert all(c.model_group == "v2" for c in cs)
    # deterministic, stable, unique names
    names = [c.name for c in cs]
    assert len(set(names)) == 6
    assert "v2-mm1.0-kT" in names and "v2-mm3.0-kF" in names
    # effective configs are correct
    got = {(c.cfg.maker_margin_cents, c.cfg.kelly_sizing) for c in cs}
    assert got == {(1.0, True), (1.0, False), (2.0, True), (2.0, False),
                   (3.0, True), (3.0, False)}

def test_duplicate_name_raises(tmp_path):
    path = _write(tmp_path, '''
[[challenger]]
name = "dup"
models_dir = "models/v2"
[[challenger]]
name = "dup"
models_dir = "models/v2"
''')
    with pytest.raises(ValueError, match="duplicate"):
        C.load_challengers(path, Config())

def test_unknown_knob_raises(tmp_path):
    path = _write(tmp_path, '''
[[challenger]]
name = "bad"
models_dir = "models/v2"
knobs = { not_a_real_knob = 1 }
''')
    with pytest.raises(ValueError, match="not_a_real_knob"):
        C.load_challengers(path, Config())

def test_bad_slug_raises(tmp_path):
    path = _write(tmp_path, '''
[[challenger]]
name = "Has Spaces"
models_dir = "models/v2"
''')
    with pytest.raises(ValueError, match="slug"):
        C.load_challengers(path, Config())

def test_empty_axis_raises(tmp_path):
    path = _write(tmp_path, '''
[[grid]]
model_group = "v2"
models_dir = "models/v2"
axes = { maker_margin_cents = [] }
''')
    with pytest.raises(ValueError, match="empty"):
        C.load_challengers(path, Config())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_challengers_load.py -v`
Expected: FAIL (`No module named 'btc_edge.challengers'`).

- [ ] **Step 3: Write the loader**

```python
# src/btc_edge/challengers.py
import dataclasses
import itertools
import os
import re
import tomllib

from .config import Config

_SLUG = re.compile(r"^[a-z0-9.-]+$")
_FIELD_TYPES = {f.name: f.type for f in dataclasses.fields(Config)}


@dataclasses.dataclass(frozen=True)
class Challenger:
    name: str
    model_group: str
    models_dir: str
    cfg: Config
    enabled: bool
    knobs: dict = dataclasses.field(default_factory=dict)  # raw overrides only


def _check_knob(key, value):
    if key not in _FIELD_TYPES:
        raise ValueError(f"challengers.toml: unknown knob {key!r} (not a Config field)")
    # bool must be matched first: bool is a subclass of int
    field = _FIELD_TYPES[key]
    if field in ("bool", bool):
        if not isinstance(value, bool):
            raise ValueError(f"challengers.toml: knob {key} must be a bool")
    elif field in ("int", int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"challengers.toml: knob {key} must be an int")
    elif field in ("float", float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"challengers.toml: knob {key} must be a number")
    else:  # str
        if not isinstance(value, str):
            raise ValueError(f"challengers.toml: knob {key} must be a string")


def _effective_cfg(base_cfg: Config, knobs: dict) -> Config:
    for k, v in knobs.items():
        _check_knob(k, v)
    return dataclasses.replace(base_cfg, **knobs)


def _abbrev(key: str, value) -> str:
    initials = "".join(part[0] for part in key.split("_"))
    if isinstance(value, bool):
        return f"{initials}{'T' if value else 'F'}"
    return f"{initials}{value}"


def _expand_grid(block: dict, base_cfg: Config) -> list[Challenger]:
    group = block["model_group"]
    models_dir = block["models_dir"]
    enabled = bool(block.get("enabled", True))
    axes = block.get("axes", {})
    if not axes:
        raise ValueError(f"challengers.toml: grid {group!r} has no axes")
    keys = list(axes)
    for k in keys:
        if not axes[k]:
            raise ValueError(f"challengers.toml: grid {group!r} axis {k} is empty")
    out = []
    for combo in itertools.product(*(axes[k] for k in keys)):
        knobs = dict(zip(keys, combo))
        suffix = "-".join(_abbrev(k, v) for k, v in knobs.items())
        name = f"{group}-{suffix}"
        out.append(Challenger(name=name, model_group=group, models_dir=models_dir,
                              cfg=_effective_cfg(base_cfg, knobs), enabled=enabled,
                              knobs=knobs))
    return out


def load_challengers(path: str, base_cfg: Config) -> list[Challenger]:
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    out: list[Challenger] = []
    for block in raw.get("grid", []):
        out.extend(_expand_grid(block, base_cfg))
    for block in raw.get("challenger", []):
        name = block["name"]
        knobs = block.get("knobs", {})
        out.append(Challenger(
            name=name,
            model_group=block.get("model_group", name),
            models_dir=block["models_dir"],
            cfg=_effective_cfg(base_cfg, knobs),
            enabled=bool(block.get("enabled", True)),
            knobs=knobs))
    seen = set()
    for c in out:
        for slug in (c.name, c.model_group):
            if not _SLUG.match(slug):
                raise ValueError(f"challengers.toml: {slug!r} is not a safe slug [a-z0-9.-]+")
        if c.name in seen:
            raise ValueError(f"challengers.toml: duplicate challenger name {c.name!r}")
        seen.add(c.name)
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_challengers_load.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/challengers.py tests/test_challengers_load.py
git commit -m "feat: challengers.toml loader with grid expansion"
```

---

### Task 3: `ChallengerBook` + `register_challengers`

**Files:**
- Modify: `src/btc_edge/challengers.py`
- Test: `tests/test_challenger_book.py`

**Interfaces:**
- Consumes: a `sqlite3.Connection` from `store.connect`, `Challenger` (Task 2).
- Produces:
  - `class ChallengerBook:` `__init__(self, conn, model_id: str)`; methods `open_orders(ticker)`, `has_position(ticker) -> bool`, `has_prediction_for_mark(mark_ts) -> bool`, `insert_prediction(...) -> int`, `insert_order(...) -> int`, `cancel_order(order_id, ts)`, `record_fill(order_row, add_contracts, ts, on_book) -> int`, `insert_trade(...) -> int`, `mark_off_book(ticker)`. **None commit.**
  - `register_challengers(conn, challengers: list[Challenger]) -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_challenger_book.py
from btc_edge import store, challengers as C
from btc_edge.config import Config

def _row(conn, sql, *args):
    return conn.execute(sql, args).fetchone()

def test_book_writes_only_challenger_tables(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    book = C.ChallengerBook(conn, "m1")
    pid = book.insert_prediction(mark_ts=100, ticker="T", p_up=0.6, baseline_p=0.5,
        strike=1.0, typical_move_bps=10.0, features_json="{}",
        model_version="v", decided="rest_yes", reason="")
    oid = book.insert_order(prediction_id=pid, ticker="T", side="yes",
        price_cents=48, contracts=10, placed_ts=100, on_book=1)
    conn.commit()
    # incumbent tables untouched
    assert _row(conn, "SELECT COUNT(*) c FROM predictions")["c"] == 0
    assert _row(conn, "SELECT COUNT(*) c FROM paper_orders")["c"] == 0
    assert _row(conn, "SELECT COUNT(*) c FROM trades")["c"] == 0
    # challenger rows carry the model_id
    assert _row(conn, "SELECT model_id FROM challenger_predictions WHERE id=?", pid)["model_id"] == "m1"
    assert _row(conn, "SELECT model_id FROM challenger_orders WHERE id=?", oid)["model_id"] == "m1"

def test_methods_do_not_commit(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    book = C.ChallengerBook(conn, "m1")
    book.insert_prediction(mark_ts=1, ticker="T", p_up=0.6, baseline_p=0.5,
        strike=1.0, typical_move_bps=1.0, features_json="{}",
        model_version="v", decided="skip", reason="eval")
    conn.rollback()  # nothing committed yet -> rolled back
    assert conn.execute("SELECT COUNT(*) c FROM challenger_predictions").fetchone()["c"] == 0

def test_position_and_orders_scoped_by_model_id(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b1, b2 = C.ChallengerBook(conn, "m1"), C.ChallengerBook(conn, "m2")
    p1 = b1.insert_prediction(mark_ts=1, ticker="T", p_up=0.6, baseline_p=0.5,
        strike=1.0, typical_move_bps=1.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    o1 = b1.insert_order(prediction_id=p1, ticker="T", side="yes", price_cents=48,
        contracts=10, placed_ts=1, on_book=1)
    conn.commit()
    assert len(b1.open_orders("T")) == 1
    assert len(b2.open_orders("T")) == 0        # scoped out
    assert b1.has_position("T") is False        # no trade yet
    b1.insert_trade(prediction_id=p1, ticker="T", side="yes", contracts=10,
        price_cents=48, fee_cents=0, ts=1, on_book=1)
    conn.commit()
    assert b1.has_position("T") is True
    assert b2.has_position("T") is False

def test_record_fill_updates_order_and_creates_trade(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b = C.ChallengerBook(conn, "m1")
    p = b.insert_prediction(mark_ts=1, ticker="T", p_up=0.6, baseline_p=0.5,
        strike=1.0, typical_move_bps=1.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    o = b.insert_order(prediction_id=p, ticker="T", side="yes", price_cents=48,
        contracts=10, placed_ts=1, on_book=1)
    conn.commit()
    order_row = conn.execute("SELECT * FROM challenger_orders WHERE id=?", (o,)).fetchone()
    b.record_fill(order_row, 10, ts=2, on_book=1)
    conn.commit()
    updated = conn.execute("SELECT * FROM challenger_orders WHERE id=?", (o,)).fetchone()
    assert updated["status"] == "filled" and updated["filled_contracts"] == 10
    tr = conn.execute("SELECT * FROM challenger_trades WHERE model_id='m1'").fetchone()
    assert tr["contracts"] == 10 and tr["side"] == "yes" and tr["price_cents"] == 48

def test_register_challengers_upserts_registry(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    cs = [C.Challenger("v2-mm1.0", "v2", "models/v2", Config(), True)]
    C.register_challengers(conn, cs)
    row = conn.execute("SELECT * FROM challenger_models WHERE model_id='v2-mm1.0'").fetchone()
    assert row["model_group"] == "v2" and row["models_dir"] == "models/v2" and row["enabled"] == 1
    C.register_challengers(conn, cs)  # idempotent
    assert conn.execute("SELECT COUNT(*) c FROM challenger_models").fetchone()["c"] == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_challenger_book.py -v`
Expected: FAIL (`ChallengerBook` not defined).

- [ ] **Step 3: Implement `ChallengerBook` + `register_challengers`**

Append to `src/btc_edge/challengers.py`:

```python
import json
import time


class ChallengerBook:
    """Table-bound paper book for one challenger (model_id). Every method writes
    ONLY the challenger_* tables and NEVER commits -- the per-tick caller wraps a
    whole book in one transaction (savepoint) and commits once."""

    def __init__(self, conn, model_id: str):
        self.conn = conn
        self.model_id = model_id

    def open_orders(self, ticker: str):
        return self.conn.execute(
            "SELECT * FROM challenger_orders WHERE status='open' AND model_id=? AND ticker=?",
            (self.model_id, ticker)).fetchall()

    def has_position(self, ticker: str) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM challenger_trades WHERE model_id=? AND ticker=? LIMIT 1",
            (self.model_id, ticker)).fetchone() is not None

    def has_prediction_for_mark(self, mark_ts: int) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM challenger_predictions WHERE model_id=? AND mark_ts=? LIMIT 1",
            (self.model_id, mark_ts)).fetchone() is not None

    def insert_prediction(self, *, mark_ts, ticker, p_up, baseline_p, strike,
                          typical_move_bps, features_json, model_version,
                          decided, reason) -> int:
        cur = self.conn.execute(
            """INSERT INTO challenger_predictions(model_id,mark_ts,ticker,p_up,baseline_p,
               strike,typical_move_bps,features,model_version,decided,reason,created_ts)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (self.model_id, mark_ts, ticker, p_up, baseline_p, strike,
             typical_move_bps, features_json, model_version, decided, reason,
             int(time.time())))
        return cur.lastrowid

    def insert_order(self, *, prediction_id, ticker, side, price_cents,
                     contracts, placed_ts, on_book) -> int:
        cur = self.conn.execute(
            """INSERT INTO challenger_orders(model_id,prediction_id,ticker,side,
               price_cents,contracts,placed_ts,on_book)
               VALUES(?,?,?,?,?,?,?,?)""",
            (self.model_id, prediction_id, ticker, side, price_cents, contracts,
             placed_ts, on_book))
        return cur.lastrowid

    def cancel_order(self, order_id: int, ts: int) -> None:
        self.conn.execute(
            "UPDATE challenger_orders SET status='cancelled', closed_ts=? "
            "WHERE id=? AND status='open'", (ts, order_id))

    def insert_trade(self, *, prediction_id, ticker, side, contracts,
                     price_cents, fee_cents, ts, on_book) -> int:
        cur = self.conn.execute(
            """INSERT INTO challenger_trades(model_id,prediction_id,ticker,mode,side,
               contracts,price_cents,fee_cents,ts,on_book)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (self.model_id, prediction_id, ticker, "paper", side, contracts,
             price_cents, fee_cents, ts, on_book))
        return cur.lastrowid

    def record_fill(self, order_row, add_contracts: int, ts: int, on_book: int) -> int:
        self.conn.execute(
            "UPDATE challenger_orders SET filled_contracts = MIN(filled_contracts + ?, contracts) "
            "WHERE id=? AND status='open'", (add_contracts, order_row["id"]))
        self.conn.execute(
            "UPDATE challenger_orders SET status='filled', closed_ts=? "
            "WHERE id=? AND status='open' AND filled_contracts >= contracts",
            (ts, order_row["id"]))
        return self.insert_trade(
            prediction_id=order_row["prediction_id"], ticker=order_row["ticker"],
            side=order_row["side"], contracts=add_contracts,
            price_cents=order_row["price_cents"], fee_cents=0, ts=ts, on_book=on_book)

    def mark_off_book(self, ticker: str) -> None:
        self.conn.execute(
            "UPDATE challenger_orders SET on_book=0 WHERE model_id=? AND ticker=? AND status='open'",
            (self.model_id, ticker))


def register_challengers(conn, challengers: list) -> None:
    now = int(time.time())
    for c in challengers:
        conn.execute(
            """INSERT INTO challenger_models(model_id,model_group,models_dir,knobs_json,
               enabled,created_ts) VALUES(?,?,?,?,?,?)
               ON CONFLICT(model_id) DO UPDATE SET
                 model_group=excluded.model_group, models_dir=excluded.models_dir,
                 knobs_json=excluded.knobs_json, enabled=excluded.enabled""",
            (c.name, c.model_group, c.models_dir, json.dumps(c.knobs),
             1 if c.enabled else 0, now))
    conn.commit()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_challenger_book.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/challengers.py tests/test_challenger_book.py
git commit -m "feat: ChallengerBook + register_challengers"
```

---

### Task 4: `run_maker_book` + risk state + window-end cleanup

**Files:**
- Modify: `src/btc_edge/challengers.py`
- Test: `tests/test_run_maker_book.py`

**Interfaces:**
- Consumes: `ChallengerBook` (Task 3); `quoter.desired_orders`, `quoter.RestingOrder`, `fills.print_fill`, `decision.decide`, `decision.RiskState`, `movestats`, `fees.taker_fee_cents`, `store.prints_since`.
- Produces:
  - `challenger_risk_state(conn, model_id, day_start_ts, killswitch_path) -> RiskState`
  - `run_maker_book(book, *, p_up, feats, strike, baseline, typical, model_version, cfg, market, mark_ts, t0, quote, prints, now_ts, killswitch_path) -> None`
  - `cleanup_book_window_end(book, *, market, prints, now_ts) -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_run_maker_book.py
import dataclasses
from btc_edge import store, challengers as C
from btc_edge.config import Config

MARK = 1783868400
TICKER = "M1"

def _mk(conn):
    return C.ChallengerBook(conn, "m1")

def _market():
    return {"ticker": TICKER, "close_time": MARK + 900, "floor_strike": 100.0}

def _feats():
    # a minimal V2 feature dict; run_maker_book only reads market_mid for shrink,
    # which is unused here (no shrink), plus whatever quoter needs from the quote.
    return {"market_mid": 0.5}

def _run(conn, cfg, p_up, prints, now_ts):
    q = store.Quote(TICKER, MARK + 90, 47, 48, 52, 53, 200, 150)
    C.run_maker_book(_mk(conn), p_up=p_up, feats=_feats(), strike=100.0,
        baseline=0.5, typical=15.0, model_version="v", cfg=cfg, market=_market(),
        mark_ts=MARK, t0=MARK + 60, quote=q, prints=prints, now_ts=now_ts,
        killswitch_path="/nonexistent/KILLSWITCH")
    conn.commit()

def test_places_resting_order_in_challenger_table(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _run(conn, Config(), 0.51, [], MARK + 90)
    orders = conn.execute("SELECT * FROM challenger_orders WHERE status='open'").fetchall()
    assert len(orders) == 1 and orders[0]["side"] == "yes" and orders[0]["price_cents"] == 48
    # incumbent tables untouched
    assert conn.execute("SELECT COUNT(*) c FROM paper_orders").fetchone()["c"] == 0

def test_first_eval_records_one_calibration_prediction(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    # p_up 0.50 -> no edge, no order; but the first eval of the mark logs one row
    _run(conn, Config(), 0.50, [], MARK + 90)
    preds = conn.execute("SELECT * FROM challenger_predictions").fetchall()
    assert len(preds) == 1 and preds[0]["reason"] == "eval"
    # a second tick of the same mark with still no edge does NOT add a heartbeat
    _run(conn, Config(), 0.50, [], MARK + 120)
    assert conn.execute("SELECT COUNT(*) c FROM challenger_predictions").fetchone()["c"] == 1

def test_position_gate_tears_down_and_records_view(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b = _mk(conn)
    p = b.insert_prediction(mark_ts=MARK, ticker=TICKER, p_up=0.6, baseline_p=0.5,
        strike=100.0, typical_move_bps=15.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    b.insert_trade(prediction_id=p, ticker=TICKER, side="yes", contracts=10,
        price_cents=48, fee_cents=0, ts=MARK + 80, on_book=1)
    conn.commit()
    _run(conn, Config(), 0.99, [], MARK + 90)   # already positioned
    assert conn.execute("SELECT COUNT(*) c FROM challenger_orders WHERE status='open'").fetchone()["c"] == 0
    assert conn.execute(
        "SELECT reason FROM challenger_predictions ORDER BY id DESC LIMIT 1"
    ).fetchone()["reason"] == "position_held"

def test_killswitch_cancels_and_returns(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    ks = tmp_path / "KILLSWITCH"; ks.write_text("halt")
    b = _mk(conn)
    p = b.insert_prediction(mark_ts=MARK, ticker=TICKER, p_up=0.6, baseline_p=0.5,
        strike=100.0, typical_move_bps=15.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    b.insert_order(prediction_id=p, ticker=TICKER, side="yes", price_cents=48,
        contracts=10, placed_ts=MARK + 60, on_book=1)
    conn.commit()
    q = store.Quote(TICKER, MARK + 90, 47, 48, 52, 53, 200, 150)
    C.run_maker_book(b, p_up=0.6, feats=_feats(), strike=100.0, baseline=0.5,
        typical=15.0, model_version="v", cfg=Config(), market=_market(),
        mark_ts=MARK, t0=MARK + 60, quote=q, prints=[], now_ts=MARK + 90,
        killswitch_path=str(ks))
    conn.commit()
    assert conn.execute("SELECT COUNT(*) c FROM challenger_orders WHERE status='open'").fetchone()["c"] == 0

def test_window_end_cleanup_cancels_open_orders(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b = _mk(conn)
    p = b.insert_prediction(mark_ts=MARK, ticker=TICKER, p_up=0.6, baseline_p=0.5,
        strike=100.0, typical_move_bps=15.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    b.insert_order(prediction_id=p, ticker=TICKER, side="yes", price_cents=48,
        contracts=10, placed_ts=MARK + 60, on_book=1)
    conn.commit()
    C.cleanup_book_window_end(b, market=_market(), prints=[], now_ts=MARK + 800)
    conn.commit()
    assert conn.execute("SELECT COUNT(*) c FROM challenger_orders WHERE status='open'").fetchone()["c"] == 0

def test_risk_state_scoped_to_model(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b = _mk(conn)
    # one settled loss on-book for m1
    tid = b.insert_trade(prediction_id=None, ticker=TICKER, side="yes", contracts=10,
        price_cents=60, fee_cents=0, ts=MARK, on_book=1)
    conn.execute("UPDATE challenger_trades SET status='settled', result='no', pnl_cents=-600 WHERE id=?", (tid,))
    conn.commit()
    rs = C.challenger_risk_state(conn, "m1", 0, "/nonexistent/KILLSWITCH")
    assert rs.daily_loss_cents == -600 and rs.consecutive_losses == 1
    rs2 = C.challenger_risk_state(conn, "m2", 0, "/nonexistent/KILLSWITCH")
    assert rs2.daily_loss_cents == 0 and rs2.consecutive_losses == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_run_maker_book.py -v`
Expected: FAIL (`run_maker_book` not defined).

- [ ] **Step 3: Implement risk state, `run_maker_book`, and window-end cleanup**

Append to `src/btc_edge/challengers.py`:

```python
import datetime as dt

from . import fills, movestats, quoter, store
from .decision import RiskState, decide
from .fees import taker_fee_cents


def challenger_risk_state(conn, model_id: str, day_start_ts: int,
                          killswitch_path: str) -> RiskState:
    """Money-book risk state for one challenger, scoped to challenger_trades by
    model_id. Mirrors broker.risk_state_from_db (on-book, settled, >= day start)."""
    row = conn.execute(
        "SELECT COALESCE(SUM(pnl_cents),0) s FROM challenger_trades "
        "WHERE model_id=? AND status='settled' AND on_book=1 AND ts>=?",
        (model_id, day_start_ts)).fetchone()
    daily = min(0, row["s"])
    consec = 0
    for t in conn.execute(
            "SELECT pnl_cents FROM challenger_trades WHERE model_id=? AND status='settled' "
            "AND on_book=1 AND ts>=? ORDER BY id DESC LIMIT 20", (model_id, day_start_ts)):
        if t["pnl_cents"] < 0:
            consec += 1
        else:
            break
    return RiskState(daily_loss_cents=daily, consecutive_losses=consec,
                     killswitch=os.path.exists(killswitch_path))


def _utc_midnight(ts: int) -> int:
    d = dt.datetime.fromtimestamp(ts, dt.UTC)
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.UTC).timestamp())


def _apply_book_fills(book: ChallengerBook, ticker: str, prints: list, now_ts: int) -> None:
    open_orders = book.open_orders(ticker)
    skip = set()
    for order in open_orders:
        if order["id"] in skip:
            continue
        resting = quoter.RestingOrder(order["id"], order["ticker"], order["side"],
                                      order["price_cents"], order["contracts"])
        newly = fills.print_fill(resting, [p for p in prints if p["ts"] > order["placed_ts"]],
                                 order["filled_contracts"])
        if newly > 0:
            book.record_fill(order, newly, now_ts, on_book=order["on_book"])
            for sib in open_orders:
                if sib["side"] != order["side"] and sib["id"] not in skip:
                    book.cancel_order(sib["id"], now_ts)
                    skip.add(sib["id"])


def run_maker_book(book: ChallengerBook, *, p_up, feats, strike, baseline, typical,
                   model_version, cfg, market, mark_ts, t0, quote, prints, now_ts,
                   killswitch_path) -> None:
    """One challenger maker tick. Mirrors quote_iteration's PAPER branch against
    this book's challenger_* tables. Records a prediction row only on a decision
    event or the first evaluation of the mark (no per-tick heartbeat)."""
    ticker = market["ticker"]
    features_json = json.dumps(feats)

    def record_view(reason: str, decided: str = "skip") -> int:
        return book.insert_prediction(mark_ts=t0, ticker=ticker, p_up=p_up,
            baseline_p=baseline, strike=strike, typical_move_bps=typical,
            features_json=features_json, model_version=model_version,
            decided=decided, reason=reason)

    # 1. fills from shared prints
    _apply_book_fills(book, ticker, prints, now_ts)

    # 2. risk / halts
    risk = challenger_risk_state(book.conn, book.model_id, _utc_midnight(now_ts),
                                 killswitch_path)
    money_halted = (risk.daily_loss_cents <= -cfg.max_daily_loss_cents
                    or risk.consecutive_losses >= cfg.max_consecutive_losses)
    if risk.killswitch:
        for o in book.open_orders(ticker):
            book.cancel_order(o["id"], now_ts)
        return
    if money_halted:
        book.mark_off_book(ticker)
    on_book = 0 if money_halted else 1

    # 3. one calibration sample per interval per book (before any early return)
    first_eval = not book.has_prediction_for_mark(t0)

    # 4. position gate
    if book.has_position(ticker):
        for o in book.open_orders(ticker):
            book.cancel_order(o["id"], now_ts)
        record_view("position_held")
        return

    # 5. quote-start gate
    if (t0 - mark_ts) // 60 < cfg.quote_start_minute:
        if first_eval:
            record_view("pre_quote_start")
        return

    # 6. taker fallback (paper parity): a taker-worthy edge takes at the quote
    d = decide(p_up, quote, cfg, RiskState() if money_halted else risk)
    if d.action != "skip":
        pid = record_view("taker_fallback", decided=d.action)
        side = "yes" if d.action == "buy_yes" else "no"
        fee = taker_fee_cents(d.contracts, d.price_cents)
        book.insert_trade(prediction_id=pid, ticker=ticker, side=side,
            contracts=d.contracts, price_cents=d.price_cents, fee_cents=fee,
            ts=now_ts, on_book=on_book)
        for o in book.open_orders(ticker):
            book.cancel_order(o["id"], now_ts)
        return

    # 7. maker: diff desired resting orders against this book's open orders
    open_orders = [quoter.RestingOrder(o["id"], o["ticker"], o["side"],
                                       o["price_cents"], o["contracts"])
                   for o in book.open_orders(ticker)]
    acts = quoter.desired_orders(p_up, quote, open_orders, False, cfg)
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
    if not placed and first_eval:
        record_view("eval")


def cleanup_book_window_end(book: ChallengerBook, *, market, prints, now_ts) -> None:
    """End-of-window: one last fill-sim, then cancel every still-open order."""
    ticker = market["ticker"]
    if not book.open_orders(ticker):
        return
    _apply_book_fills(book, ticker, prints, now_ts)
    for o in book.open_orders(ticker):
        book.cancel_order(o["id"], now_ts)
```

Note: `fills.print_fill` reads `p["yes_price"]`/`p["count"]`/`p["taker_side"]`/`p["ts"]` from each print row; `store.prints_since` returns rows with those columns, so passing `store.prints_since(...)` output (or the shared `prints` list) works directly.

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_run_maker_book.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/challengers.py tests/test_run_maker_book.py
git commit -m "feat: run_maker_book, challenger risk state, window-end cleanup"
```

---

### Task 5: `settle_challenger_trades`

**Files:**
- Modify: `src/btc_edge/challengers.py`
- Test: `tests/test_settle_challengers.py`

**Interfaces:**
- Consumes: `ChallengerBook`/challenger_trades rows.
- Produces: `settle_challenger_trades(conn, get_result) -> list[tuple[str, int, int]]` (model_id, trade_id, pnl_cents). Commits.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_settle_challengers.py
from btc_edge import store, challengers as C

def _open_trade(conn, model_id, side, price, contracts, ticker="T"):
    b = C.ChallengerBook(conn, model_id)
    tid = b.insert_trade(prediction_id=None, ticker=ticker, side=side,
        contracts=contracts, price_cents=price, fee_cents=0, ts=1, on_book=1)
    conn.commit()
    return tid

def test_settles_by_result_and_computes_pnl(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    win = _open_trade(conn, "m1", "yes", 40, 10)   # cost 400, wins 1000 -> +600
    lose = _open_trade(conn, "m2", "no", 55, 10)   # cost 550, result yes -> -550
    settled = C.settle_challenger_trades(conn, lambda t: "yes")
    by_id = {tid: pnl for (_m, tid, pnl) in settled}
    assert by_id[win] == 600 and by_id[lose] == -550
    assert conn.execute("SELECT status FROM challenger_trades WHERE id=?", (win,)).fetchone()["status"] == "settled"

def test_idempotent(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _open_trade(conn, "m1", "yes", 40, 10)
    assert len(C.settle_challenger_trades(conn, lambda t: "yes")) == 1
    assert C.settle_challenger_trades(conn, lambda t: "yes") == []   # nothing left open

def test_unresolved_result_left_open(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _open_trade(conn, "m1", "yes", 40, 10)
    assert C.settle_challenger_trades(conn, lambda t: None) == []
    assert conn.execute("SELECT status FROM challenger_trades").fetchone()["status"] == "open"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_settle_challengers.py -v`
Expected: FAIL (`settle_challenger_trades` not defined).

- [ ] **Step 3: Implement**

Append to `src/btc_edge/challengers.py`:

```python
def settle_challenger_trades(conn, get_result) -> list:
    """Settle open challenger_trades using the shared per-ticker result lookup
    (same win/PnL arithmetic as broker.reconcile). Returns (model_id, trade_id,
    pnl_cents) for each newly settled trade."""
    settled = []
    rows = conn.execute("SELECT * FROM challenger_trades WHERE status='open'").fetchall()
    for t in rows:
        result = get_result(t["ticker"])
        if result not in ("yes", "no"):
            continue
        cost = t["contracts"] * t["price_cents"] + t["fee_cents"]
        won = (t["side"] == result)
        pnl = t["contracts"] * 100 - cost if won else -cost
        conn.execute(
            "UPDATE challenger_trades SET status='settled', result=?, pnl_cents=? WHERE id=?",
            (result, pnl, t["id"]))
        settled.append((t["model_id"], t["id"], pnl))
    conn.commit()
    return settled
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_settle_challengers.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/challengers.py tests/test_settle_challengers.py
git commit -m "feat: settle_challenger_trades"
```

---

### Task 6: Scheduler wiring (startup, quote loop, settlement) + incumbent invariance

**Files:**
- Modify: `src/btc_edge/scheduler.py` (`Deps` dataclass ~line 37-42; `_quote_tick` ~line 622-652; the reconcile settlement loop ~line 583; daemon `run` startup ~line 730-769)
- Test: `tests/test_scheduler_challengers.py`

**Interfaces:**
- Consumes: `challengers.load_challengers`, `challengers.register_challengers`, `challengers.run_maker_book`, `challengers.cleanup_book_window_end`, `challengers.settle_challenger_trades`, `challengers.ChallengerBook`, `model.load`.
- Produces: `Deps.challengers: list`, `Deps.challenger_models: dict` (models_dir -> loaded Model); challenger books driven each maker tick; challenger trades settled each reconcile pass.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scheduler_challengers.py
import math
from btc_edge import scheduler, store, challengers as C
from btc_edge.config import Config
from btc_edge.broker import PaperBroker

MARK = 1783868400

class KC:
    def __init__(self):
        self.quote = store.Quote("M1", MARK + 90, 47, 48, 52, 53, 200, 150)
    def get_quote(self, t): return self.quote
    def get_markets(self, **kw):
        return {"markets": [{"ticker": "M1", "close_time": MARK + 900, "floor_strike": 100.0}]}

class M2:
    version = "v2test"; train_end_ts = 0; feature_names: list = []
    def __init__(self, p): self.p = p
    def predict_p_up(self, f): return self.p

def _deps(tmp_path, p_hat, challengers, challenger_models):
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("coinbase", MARK - 3600 + i * 60, 100, 100, 100,
                         100 * math.exp(i / 2e4), 1) for i in range(70)]
    store.insert_candles(conn, rows)
    stats = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
             "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
    kc = KC()
    deps = scheduler.Deps(conn=conn, cfg=Config(), kc=kc, model=M2(p_hat),
        stats=stats, broker=PaperBroker(conn), kraken_close=lambda: (0, 0.0),
        now=lambda: MARK + 90, model_v2=M2(p_hat),
        challengers=challengers, challenger_models=challenger_models)
    return deps, conn

def _snapshot(conn):
    return {t: conn.execute(f"SELECT * FROM {t} ORDER BY id").fetchall()
            for t in ("predictions", "paper_orders", "trades")}

def test_incumbent_invariance(tmp_path):
    # Same tick, challengers OFF vs ON -> identical incumbent rows.
    d0, c0 = _deps(tmp_path / "a", 0.51, [], {})
    scheduler._quote_tick(d0, scheduler._QuoteLoopState(), MARK + 90)
    base = _snapshot(c0)

    challenger = C.Challenger("v2-mmX", "v2", "models/v2", Config(), True)
    d1, c1 = _deps(tmp_path / "b", 0.51, [challenger], {"models/v2": M2(0.51)})
    scheduler._quote_tick(d1, scheduler._QuoteLoopState(), MARK + 90)
    got = _snapshot(c1)

    assert [dict(r) for r in got["predictions"]] == [dict(r) for r in base["predictions"]]
    assert [dict(r) for r in got["paper_orders"]] == [dict(r) for r in base["paper_orders"]]
    assert [dict(r) for r in got["trades"]] == [dict(r) for r in base["trades"]]
    # and the challenger DID act
    assert c1.execute("SELECT COUNT(*) c FROM challenger_orders").fetchone()["c"] >= 1

# `_QuoteLoopState` and `_quote_tick` are the real scheduler internals; the fake
# KC returns a constant quote so the incumbent tick and the challenger tick read
# identical inputs.

def test_predict_once_per_bundle(tmp_path):
    class Counting(M2):
        def __init__(self, p): super().__init__(p); self.calls = 0
        def predict_p_up(self, f): self.calls += 1; return self.p
    shared = Counting(0.51)
    cs = [C.Challenger("a", "v2", "models/v2", Config(), True),
          C.Challenger("b", "v2", "models/v2", Config(), True)]
    deps, conn = _deps(tmp_path, 0.51, cs, {"models/v2": shared})
    scheduler._quote_tick(deps, scheduler._QuoteLoopState(), MARK + 90)
    assert shared.calls == 1     # one prediction shared by both challengers
    assert conn.execute("SELECT COUNT(DISTINCT model_id) c FROM challenger_orders").fetchone()["c"] == 2

def test_disabled_challenger_does_not_trade(tmp_path):
    cs = [C.Challenger("off", "v2", "models/v2", Config(), False)]
    deps, conn = _deps(tmp_path, 0.51, cs, {"models/v2": M2(0.51)})
    scheduler._quote_tick(deps, scheduler._QuoteLoopState(), MARK + 90)
    assert conn.execute("SELECT COUNT(*) c FROM challenger_orders").fetchone()["c"] == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_scheduler_challengers.py -v`
Expected: FAIL (`Deps.__init__` has no `challengers`/`challenger_models`).

- [ ] **Step 3a: Extend `Deps`**

In `src/btc_edge/scheduler.py`, update the `Deps` dataclass (currently ends with `engine: object = None`):

```python
@dataclasses.dataclass
class Deps:
    conn: object; cfg: object; kc: object; model: object; stats: dict
    broker: object; kraken_close: Callable; now: Callable[[], int]
    model_v2: object = None
    engine: object = None
    challengers: list = dataclasses.field(default_factory=list)
    challenger_models: dict = dataclasses.field(default_factory=dict)
```

- [ ] **Step 3b: Add a challenger step helper and call it from `_quote_tick`**

Add this module-level function to `scheduler.py` (near `_cleanup_window_end`):

```python
def _run_challengers(deps, market, now_ts, *, window_end: bool) -> None:
    """Additive, hardened challenger step. Computes shared features + one
    prediction per distinct enabled model bundle, then drives each book. Never
    raises; a per-book failure is isolated by a SAVEPOINT so siblings and the
    incumbent are unaffected. All writes for the tick commit once at the end."""
    from . import challengers as C
    active = [c for c in deps.challengers if c.enabled]
    if not active:
        return
    conn = deps.conn
    cfg = deps.cfg
    try:
        if window_end:
            prints = store.prints_since(conn, market["ticker"],
                                        to_epoch(market["close_time"]) - cfg.horizon_minutes * 60)
            for c in active:
                book = C.ChallengerBook(conn, c.name)
                conn.execute("SAVEPOINT chal")
                try:
                    C.cleanup_book_window_end(book, market=market, prints=list(prints), now_ts=now_ts)
                    conn.execute("RELEASE chal")
                except Exception:
                    conn.execute("ROLLBACK TO chal"); conn.execute("RELEASE chal")
                    log.exception("challenger cleanup failed: %s", c.name)
            conn.commit()
            return
        # in-window: shared inputs computed ONCE
        t0 = now_ts // 60 * 60
        closes = store.recent_closes(conn, "coinbase", t0, 61)
        if len(closes) < 61 or closes[-1][0] != t0:
            t0 -= 60
            closes = store.recent_closes(conn, "coinbase", t0, 61)
            if len(closes) < 61 or closes[-1][0] != t0:
                return
        # Use the SAME quote the incumbent just fetched + inserted this tick --
        # read it from the quotes table rather than calling kc.get_quote again
        # (a second API call would re-fire the client's book_sink / health_hook,
        # double-writing orderbook_snaps + api_health -- shared incumbent tables).
        qrow = conn.execute(
            "SELECT * FROM quotes WHERE ticker=? ORDER BY ts DESC LIMIT 1",
            (market["ticker"],)).fetchone()
        if qrow is None:
            return
        quote = store.Quote(qrow["ticker"], qrow["ts"], qrow["yes_bid"], qrow["yes_ask"],
                            qrow["no_bid"], qrow["no_ask"], qrow["yes_bid_qty"], qrow["no_bid_qty"])
        built = _v2_features(deps, market, t0, closes, quote)
        if built is None:
            return
        f2, strike, hour = built
        baseline = movestats.baseline_prob(deps.stats, hour)
        typical = movestats.typical_move_bps(deps.stats, hour)
        mark_ts = to_epoch(market["close_time"]) - cfg.horizon_minutes * 60
        prints = list(store.prints_since(conn, market["ticker"], mark_ts))
        # predict once per distinct bundle
        p_by_dir, ver_by_dir = {}, {}
        for c in active:
            if c.models_dir not in p_by_dir:
                m = deps.challenger_models[c.models_dir]
                p_by_dir[c.models_dir] = m.predict_p_up(f2)
                ver_by_dir[c.models_dir] = m.version
        for c in active:
            book = C.ChallengerBook(conn, c.name)
            conn.execute("SAVEPOINT chal")
            try:
                C.run_maker_book(book, p_up=p_by_dir[c.models_dir], feats=f2,
                    strike=strike, baseline=baseline, typical=typical,
                    model_version=ver_by_dir[c.models_dir], cfg=c.cfg, market=market,
                    mark_ts=mark_ts, t0=t0, quote=quote, prints=prints, now_ts=now_ts,
                    killswitch_path=cfg.killswitch_path)
                conn.execute("RELEASE chal")
            except Exception:
                conn.execute("ROLLBACK TO chal"); conn.execute("RELEASE chal")
                log.exception("challenger tick failed: %s", c.name)
        conn.commit()
    except Exception:
        log.exception("challenger step failed for %s", market.get("ticker"))
```

Then in `_quote_tick`, add the calls after the incumbent branches:

```python
    if mark + cfg.quote_window_start_s <= now_ts <= mark + cfg.quote_window_end_s:
        if have_current_market:
            quote_iteration(deps, state.cached_market, now_ts)
            _run_challengers(deps, state.cached_market, now_ts, window_end=False)
    elif now_ts > mark + cfg.quote_window_end_s and state.cached_market is not None:
        _cleanup_window_end(deps, state.cached_market, now_ts)
        _run_challengers(deps, state.cached_market, now_ts, window_end=True)
```

- [ ] **Step 3c: Settle challenger trades in the reconcile pass**

Find the incumbent settlement loop (`for tid, pnl in deps.broker.reconcile(result_of):` ~line 583). Immediately after that `for` loop completes, add:

```python
        try:
            from . import challengers as C
            for model_id, tid, pnl in C.settle_challenger_trades(deps.conn, result_of):
                log.info("settled challenger %s trade=%s pnl=%s¢", model_id, tid, pnl)
        except Exception:
            log.exception("challenger settlement failed")
```

- [ ] **Step 3d: Load + register challengers at daemon startup**

In the daemon `run` function, after `model_v2 = ...` (~line 732) and before building `deps`, add:

```python
    from . import challengers as C
    challenger_list = C.load_challengers("challengers.toml", cfg)
    challenger_models: dict = {}
    for c in challenger_list:
        if c.models_dir not in challenger_models:
            challenger_models[c.models_dir] = model_mod.load(c.models_dir)
    if challenger_list:
        C.register_challengers(conn, challenger_list)
        log.info("challengers loaded: %d across %d model bundle(s)",
                 len(challenger_list), len(challenger_models))
```

Then pass them into `Deps(...)`: add `challengers=challenger_list, challenger_models=challenger_models` to the `deps = Deps(...)` constructor call.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_scheduler_challengers.py tests/test_scheduler_v2.py tests/test_scheduler.py -v`
Expected: PASS (new tests pass; existing scheduler tests still pass — invariance preserved).

- [ ] **Step 5: Commit**

```bash
git add src/btc_edge/scheduler.py tests/test_scheduler_challengers.py
git commit -m "feat: wire challengers into the quote loop, settlement, and startup"
```

---

### Task 7: `leaderboard` module + CLI subcommand

**Files:**
- Create: `src/btc_edge/leaderboard.py`
- Modify: `src/btc_edge/cli.py` (add `add_parser("leaderboard")` near line 128 and a handler branch near the other `elif args.cmd == ...`)
- Test: `tests/test_leaderboard.py`

**Interfaces:**
- Consumes: `report._p_mkt_for_trade` (reuse the market-prob logic), `challenger_*` tables, `predictions`/`trades`/`paper_orders` (incumbent).
- Produces:
  - `summarize(conn, *, pred_table, trade_table, order_table, model_id=None) -> dict` with keys `days, settled, wins, pnl_cents, brier_model, brier_market, placed, filled`.
  - `gate_flag(summary) -> bool`
  - `build(conn) -> dict` -> `{"incumbent": summary, "groups": {group: {"members": [(model_id, summary)], "best": model_id}}}`
  - `render(data, *, show_all=False, group=None) -> str`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_leaderboard.py
from btc_edge import store, leaderboard as L, challengers as C
from btc_edge.config import Config

def _settled_incumbent(conn, side, price, contracts, result, p_up, ticker="T"):
    pid = store.insert_prediction(conn, mark_ts=1, ticker=ticker, p_up=p_up,
        baseline_p=0.5, strike=1.0, typical_move_bps=1.0, features_json="{}",
        model_version="v", decided=f"rest_{side}", reason="")
    tid = store.insert_trade(conn, prediction_id=pid, ticker=ticker, mode="paper",
        side=side, contracts=contracts, price_cents=price, fee_cents=0, ts=1, on_book=1)
    store.settle_trade(conn, tid, result, contracts * 100 - contracts * price if side == result else -contracts * price)

def _settled_challenger(conn, model_id, side, price, contracts, result, p_up):
    b = C.ChallengerBook(conn, model_id)
    pid = b.insert_prediction(mark_ts=1, ticker="T", p_up=p_up, baseline_p=0.5,
        strike=1.0, typical_move_bps=1.0, features_json="{}", model_version="v",
        decided=f"rest_{side}", reason="")
    tid = b.insert_trade(prediction_id=pid, ticker="T", side=side, contracts=contracts,
        price_cents=price, fee_cents=0, ts=1, on_book=1)
    conn.commit()
    pnl = contracts * 100 - contracts * price if side == result else -contracts * price
    conn.execute("UPDATE challenger_trades SET status='settled', result=?, pnl_cents=? WHERE id=?",
                 (result, pnl, tid))
    conn.commit()

def test_summarize_incumbent(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _settled_incumbent(conn, "yes", 40, 10, "yes", 0.6)   # +600
    s = L.summarize(conn, pred_table="predictions", trade_table="trades",
                    order_table="paper_orders")
    assert s["settled"] == 1 and s["wins"] == 1 and s["pnl_cents"] == 600

def test_summarize_challenger_scoped(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _settled_challenger(conn, "m1", "yes", 40, 10, "yes", 0.6)
    _settled_challenger(conn, "m2", "no", 55, 10, "yes", 0.4)   # m2 loses
    s1 = L.summarize(conn, pred_table="challenger_predictions",
        trade_table="challenger_trades", order_table="challenger_orders", model_id="m1")
    s2 = L.summarize(conn, pred_table="challenger_predictions",
        trade_table="challenger_trades", order_table="challenger_orders", model_id="m2")
    assert s1["pnl_cents"] == 600 and s2["pnl_cents"] == -550

def test_gate_flag_requires_bar(tmp_path):
    assert L.gate_flag({"days": 20, "settled": 400, "pnl_cents": 100,
                        "brier_model": 0.19, "brier_market": 0.21}) is True
    assert L.gate_flag({"days": 20, "settled": 400, "pnl_cents": 100,
                        "brier_model": 0.22, "brier_market": 0.21}) is False  # brier
    assert L.gate_flag({"days": 3, "settled": 50, "pnl_cents": 100,
                        "brier_model": 0.19, "brier_market": 0.21}) is False  # too short

def test_build_groups_and_best(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    C.register_challengers(conn, [
        C.Challenger("v2-a", "v2", "models/v2", Config(), True),
        C.Challenger("v2-b", "v2", "models/v2", Config(), True)])
    _settled_challenger(conn, "v2-a", "yes", 40, 10, "yes", 0.6)   # +600
    _settled_challenger(conn, "v2-b", "yes", 40, 10, "no", 0.6)    # -400
    data = L.build(conn)
    assert "v2" in data["groups"]
    assert data["groups"]["v2"]["best"] == "v2-a"   # higher P&L
    assert isinstance(L.render(data), str)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_leaderboard.py -v`
Expected: FAIL (`No module named 'btc_edge.leaderboard'`).

- [ ] **Step 3: Implement `leaderboard.py`**

```python
# src/btc_edge/leaderboard.py
from . import report

# Track B bar (matches report.evaluate_gate's non-strong thresholds).
_REQ_DAYS, _REQ_TRADES = 14, 300


def summarize(conn, *, pred_table, trade_table, order_table, model_id=None) -> dict:
    # mode='paper' scopes the incumbent row to its paper book (challenger trades
    # are always paper) so the competition compares like with like.
    where = "t.status='settled' AND t.mode='paper'"
    params: list = []
    if model_id is not None:
        where += " AND t.model_id=?"
        params.append(model_id)
    rows = conn.execute(
        f"""SELECT t.*, p.p_up, p.decided FROM {trade_table} t
            JOIN {pred_table} p ON p.id=t.prediction_id
            WHERE {where} ORDER BY t.ts""", params).fetchall()
    placed = filled = 0
    if order_table:
        oq = "1=1" + (" AND model_id=?" if model_id is not None else "")
        op = [model_id] if model_id is not None else []
        placed = conn.execute(f"SELECT COUNT(*) c FROM {order_table} WHERE {oq}", op).fetchone()["c"]
        filled = conn.execute(
            f"SELECT COUNT(*) c FROM {order_table} WHERE status='filled' AND {oq}", op).fetchone()["c"]
    if not rows:
        return {"days": 0.0, "settled": 0, "wins": 0, "pnl_cents": 0,
                "brier_model": None, "brier_market": None, "placed": placed, "filled": filled}
    sq_m = sq_k = 0.0
    for t in rows:
        won = 1.0 if t["result"] == t["side"] else 0.0
        p_model = t["p_up"] if t["side"] == "yes" else 1 - t["p_up"]
        p_mkt, _ = report._p_mkt_for_trade(conn, t)
        sq_m += (p_model - won) ** 2
        sq_k += (p_mkt - won) ** 2
    return {"days": (rows[-1]["ts"] - rows[0]["ts"]) / 86400, "settled": len(rows),
            "wins": sum(1 for t in rows if t["result"] == t["side"]),
            "pnl_cents": sum(t["pnl_cents"] for t in rows),
            "brier_model": sq_m / len(rows), "brier_market": sq_k / len(rows),
            "placed": placed, "filled": filled}


def gate_flag(s: dict) -> bool:
    return bool(s["settled"] >= _REQ_TRADES and s["days"] >= _REQ_DAYS
                and s["pnl_cents"] > 0 and s["brier_model"] is not None
                and s["brier_market"] is not None and s["brier_model"] < s["brier_market"])


def build(conn) -> dict:
    incumbent = summarize(conn, pred_table="predictions", trade_table="trades",
                          order_table="paper_orders")
    groups: dict = {}
    for r in conn.execute("SELECT model_id, model_group FROM challenger_models WHERE enabled=1 ORDER BY model_id"):
        s = summarize(conn, pred_table="challenger_predictions",
                      trade_table="challenger_trades", order_table="challenger_orders",
                      model_id=r["model_id"])
        groups.setdefault(r["model_group"], {"members": []})["members"].append((r["model_id"], s))
    for g in groups.values():
        g["best"] = max(g["members"], key=lambda ms: ms[1]["pnl_cents"])[0]
    return {"incumbent": incumbent, "groups": groups}


def _fmt(model_id: str, s: dict) -> str:
    def b(x): return "-" if x is None else f"{x:.3f}"
    fill = "-" if not s["placed"] else f"{s['filled'] / s['placed']:.3f}"
    gate = "YES" if gate_flag(s) else "no"
    return (f"  {model_id:<20} {s['settled']:>5} {s['wins']:>5} "
            f"{s['pnl_cents'] / 100:>+9.2f} {b(s['brier_model']):>8} "
            f"{b(s['brier_market']):>8} {fill:>6} {gate:>4}")


def render(data: dict, *, show_all=False, group=None) -> str:
    lines = ["  model_id              settled  wins   net P&L  brier_m  brier_k  fill%  gate",
             _fmt("incumbent", data["incumbent"])]
    for gname, g in sorted(data["groups"].items()):
        if group is not None and gname != group:
            continue
        lines.append(f"  {gname}  (best: {g['best']})")
        members = g["members"] if (show_all or group == gname) else \
            [m for m in g["members"] if m[0] == g["best"]]
        for model_id, s in sorted(members, key=lambda ms: ms[1]["pnl_cents"], reverse=True):
            lines.append("  " + _fmt(model_id, s))
    return "\n".join(lines)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_leaderboard.py -v`
Expected: PASS.

- [ ] **Step 5: Add the CLI subcommand**

In `src/btc_edge/cli.py`, near `sub.add_parser("health")` (~line 128) add:

```python
    lb = sub.add_parser("leaderboard")
    lb.add_argument("--all", action="store_true", help="list every challenger flat")
    lb.add_argument("--group", help="drill into one model_group")
    lb.add_argument("--json", action="store_true", help="emit machine-readable JSON")
```

In the command dispatch (alongside the other `elif args.cmd == ...`) add:

```python
    elif args.cmd == "leaderboard":
        from . import leaderboard, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        data = leaderboard.build(conn)
        if args.json:
            print(json.dumps(data, default=str))
        else:
            print(leaderboard.render(data, show_all=args.all, group=args.group))
```

- [ ] **Step 6: Test the CLI wiring**

Add to `tests/test_leaderboard.py`:

```python
def test_cli_leaderboard_runs(tmp_path, monkeypatch, capsys):
    import dataclasses
    from btc_edge import cli, store
    from btc_edge.config import Config
    dbp = str(tmp_path / "t.db")
    store.connect(dbp)
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: dataclasses.replace(Config(), db_path=dbp))
    cli.main(["leaderboard"])
    out = capsys.readouterr().out
    assert "incumbent" in out
```

Run: `uv run pytest tests/test_leaderboard.py -v`
Expected: PASS.

- [ ] **Step 7: Commit**

```bash
git add src/btc_edge/leaderboard.py src/btc_edge/cli.py tests/test_leaderboard.py
git commit -m "feat: leaderboard module + CLI subcommand"
```

---

### Task 8: `promote` module + CLI subcommand

**Files:**
- Create: `src/btc_edge/promote.py`
- Modify: `src/btc_edge/cli.py` (add `promote` parser + handler)
- Test: `tests/test_promote.py`

**Interfaces:**
- Consumes: `leaderboard.summarize`/`gate_flag`, `config.UI_EDITABLE`, `config.update_config_file`, `challenger_models` registry.
- Produces: `promote(conn, name, *, force=False, config_path="config.toml", models_root="models", backups_root="backups", now_ts=None) -> str` (returns a human-readable report; raises `ValueError` if below-bar and not forced, or unknown name).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_promote.py
import dataclasses
import os
import pytest
from btc_edge import store, promote
from btc_edge import challengers as C
from btc_edge.config import Config

def _register(conn, name, knobs):
    cfg = dataclasses.replace(Config(), **knobs)
    C.register_challengers(conn, [C.Challenger(name, "v2", "models/v2", cfg, True, knobs)])

def _win(conn, name):  # make `name` clear the gate bar: many winning settled trades
    b = C.ChallengerBook(conn, name)
    for i in range(300):
        pid = b.insert_prediction(mark_ts=i, ticker="T", p_up=0.6, baseline_p=0.5,
            strike=1.0, typical_move_bps=1.0, features_json="{}", model_version="v",
            decided="rest_yes", reason="")
        tid = b.insert_trade(prediction_id=pid, ticker="T", side="yes", contracts=1,
            price_cents=40, fee_cents=0, ts=i * 6000, on_book=1)  # spans > 14 days
        conn.execute("UPDATE challenger_trades SET status='settled', result='yes', pnl_cents=60 WHERE id=?", (tid,))
    conn.commit()

def _setup_fs(tmp_path):
    models = tmp_path / "models" / "v2"; models.mkdir(parents=True)
    (models / "model.json").write_text("{}")
    cfg = tmp_path / "config.toml"
    cfg.write_text('mode = "paper"\nmaker_margin_cents = 2.0\n')
    return str(tmp_path / "models"), str(cfg)

def test_refuses_below_bar(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _register(conn, "v2-weak", {"maker_margin_cents": 4.0})
    models_root, cfgp = _setup_fs(tmp_path)
    with pytest.raises(ValueError, match="bar"):
        promote.promote(conn, "v2-weak", config_path=cfgp, models_root=models_root)

def test_promote_backs_up_copies_and_applies_whitelisted(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _register(conn, "v2-strong", {"maker_margin_cents": 4.0})
    _win(conn, "v2-strong")
    models_root, cfgp = _setup_fs(tmp_path)
    report = promote.promote(conn, "v2-strong", config_path=cfgp, models_root=models_root,
                             backups_root=str(tmp_path / "backups"), now_ts=123)
    # backup exists
    assert os.path.isdir(str(tmp_path / "backups" / "promote-123"))
    # whitelisted knob applied to config
    assert "maker_margin_cents = 4" in open(cfgp).read()
    assert "v2-strong" in report

def test_unknown_name_raises(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    models_root, cfgp = _setup_fs(tmp_path)
    with pytest.raises(ValueError, match="unknown"):
        promote.promote(conn, "nope", config_path=cfgp, models_root=models_root)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_promote.py -v`
Expected: FAIL (`No module named 'btc_edge.promote'`).

- [ ] **Step 3: Implement `promote.py`**

```python
# src/btc_edge/promote.py
import json
import os
import shutil
import time

from . import leaderboard
from .config import UI_EDITABLE, update_config_file


def promote(conn, name: str, *, force: bool = False, config_path: str = "config.toml",
            models_root: str = "models", backups_root: str = "backups",
            now_ts: int | None = None) -> str:
    now_ts = int(time.time()) if now_ts is None else now_ts
    row = conn.execute(
        "SELECT * FROM challenger_models WHERE model_id=?", (name,)).fetchone()
    if row is None:
        raise ValueError(f"unknown challenger {name!r}")

    s = leaderboard.summarize(conn, pred_table="challenger_predictions",
        trade_table="challenger_trades", order_table="challenger_orders", model_id=name)
    if not force and not leaderboard.gate_flag(s):
        raise ValueError(
            f"{name} has not cleared the gate bar "
            f"(settled={s['settled']}, days={s['days']:.1f}, pnl={s['pnl_cents']/100:+.2f}); "
            f"use force=True to override")

    # 1. back up (reversible)
    backup = os.path.join(backups_root, f"promote-{now_ts}")
    os.makedirs(backup, exist_ok=True)
    v2_slot = os.path.join(models_root, "v2")
    if os.path.isdir(v2_slot):
        shutil.copytree(v2_slot, os.path.join(backup, "v2"))
    if os.path.exists(config_path):
        shutil.copy2(config_path, os.path.join(backup, os.path.basename(config_path)))

    # 2. swap the model bundle into the maker slot
    lines = [f"backed up models/v2 + {os.path.basename(config_path)} -> {backup}"]
    src = row["models_dir"]
    if os.path.abspath(src) != os.path.abspath(v2_slot):
        shutil.rmtree(v2_slot, ignore_errors=True)
        shutil.copytree(src, v2_slot)
        lines.append(f"copied {src} -> {v2_slot}")
    else:
        lines.append(f"model bundle unchanged ({src} is the incumbent slot)")

    # 3. apply knobs: whitelisted auto, others printed for manual entry
    knobs = json.loads(row["knobs_json"])
    base = json.loads(_base_config_snapshot(config_path))
    changed = {k: v for k, v in knobs.items() if base.get(k) != v}
    auto = {k: v for k, v in changed.items() if k in UI_EDITABLE}
    if auto:
        update_config_file(config_path, auto)
        for k, v in auto.items():
            lines.append(f"config.toml: set {k} = {v}  [applied]")
    for k, v in changed.items():
        if k not in UI_EDITABLE:
            lines.append(f"MANUAL: set {k} = {v} in {config_path} yourself")
    lines.append("-> then restart the daemon")
    return "\n".join(lines)


def _base_config_snapshot(config_path: str) -> str:
    """The current effective config as JSON, for diffing which knobs actually
    change. Uses load_config so type coercion matches what the daemon runs."""
    from .config import load_config
    import dataclasses
    return json.dumps(dataclasses.asdict(load_config(config_path)))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_promote.py -v`
Expected: PASS.

- [ ] **Step 5: Add the CLI subcommand**

In `src/btc_edge/cli.py`, near the leaderboard parser add:

```python
    pr = sub.add_parser("promote")
    pr.add_argument("name")
    pr.add_argument("--force", action="store_true",
                    help="promote even if the challenger has not cleared the gate bar")
```

And in the dispatch:

```python
    elif args.cmd == "promote":
        from . import promote as promote_mod, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        print(promote_mod.promote(conn, args.name, force=args.force))
```

- [ ] **Step 6: Commit**

```bash
git add src/btc_edge/promote.py src/btc_edge/cli.py tests/test_promote.py
git commit -m "feat: promote module + CLI subcommand"
```

---

### Task 9: Starter `challengers.toml` + full-suite verification

**Files:**
- Create: `challengers.toml`
- Test: whole suite

**Interfaces:**
- Consumes: everything above.
- Produces: a runnable 10-book grid; a green test suite.

- [ ] **Step 1: Write the starter grid**

```toml
# challengers.toml -- Spec 1 starter proof: one model version (models/v2) swept
# over edge threshold x sizing. Add a second [[grid]] with a new models_dir once
# distinct model versions exist (Spec 2). Empty/absent file = harness inactive.
[[grid]]
model_group = "v2"
models_dir = "models/v2"
enabled = true
axes = { maker_margin_cents = [1.0, 2.0, 3.0, 4.0, 5.0], kelly_sizing = [true, false] }
```

- [ ] **Step 2: Verify it loads to 10 challengers**

Run:
```bash
uv run python -c "from btc_edge.challengers import load_challengers; from btc_edge.config import load_config; print(len(load_challengers('challengers.toml', load_config())))"
```
Expected: `10`

- [ ] **Step 3: Run the full test suite**

Run: `uv run pytest -q`
Expected: PASS (all existing tests + the new challenger/leaderboard/promote tests). If any pre-existing test now fails, the non-destructiveness contract was violated — fix the wiring, not the test.

- [ ] **Step 4: Commit**

```bash
git add challengers.toml
git commit -m "feat: starter challengers.toml (10-book v2 grid)"
```

---

## Self-Review Notes (for the implementer)

- **Incumbent invariance is the load-bearing check** (Task 6). If `test_incumbent_invariance` fails, the challenger step is leaking into incumbent tables or the incumbent code was edited — revert and re-isolate.
- **Batched commits:** `ChallengerBook` methods never commit; `_run_challengers` commits once per tick, with a `SAVEPOINT` per book so one bad book can't corrupt siblings or the incumbent's already-committed writes.
- **Predict-once:** `_run_challengers` builds `p_by_dir` keyed by `models_dir`; `test_predict_once_per_bundle` asserts a shared model is called exactly once.
- **Feature contract:** challenger models must accept the incumbent's V2 feature dict (`_v2_features`). Do not add per-model feature building here — that is Spec 2.
