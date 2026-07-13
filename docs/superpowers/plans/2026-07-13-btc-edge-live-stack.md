# BTC-Edge Live Trading Stack (Demo-First) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The complete real-money order stack — live maker order lifecycle, fills reconciliation, crash safety, mode-filtered rails, observability — built and proven end-to-end against Kalshi's demo environment, leaving real money locked behind the unchanged gate.

**Architecture:** `env` config knob selects prod/demo API + credentials. New `live_orders` table + `LiveOrderEngine` that executes the SAME `quoter.desired_orders` output as paper, but as real API orders with real fill reconciliation. Money-book semantics extend to live: cap trips cancel real orders while paper off-book model testing continues. Demo smoke is the acceptance bar.

**Tech Stack:** unchanged (Python 3.12/uv, httpx, SQLite, Flask, pytest). No new dependencies.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-07-13-btc-edge-live-stack-design.md`. Branch `build/live-stack` (Task 1 creates from main). Baseline 206 tests stay green every task.
- Real-money enforcement UNCHANGED for prod: `mode="live"` + `env="prod"` requires `gate_passed`. Demo live-mode requires no gate. The web app NEVER places orders. Placing a REAL-MONEY (prod) order is out of scope for every task — demo orders (fake money) are in scope and required.
- Invariants: at most ONE working live order per side per market; deterministic `client_order_id = f"be-{prediction_id}"`; orders are beliefs — startup and shutdown cancel-all; API state wins every reconciliation dispute; trades rows for live fills use REAL fill prices/fees from the API, never our assumptions.
- Prices integer cents; timestamps epoch seconds UTC; Kalshi API uses dollar-string `_fp` shapes (parse like v1/V2 discovery; verify on demo).
- Demo credentials: `~/.kalshi/btc-edge-demo.env` exporting `KALSHI_DEMO_API_KEY_ID` + `KALSHI_DEMO_PRIVATE_KEY_PATH`. Secret hygiene absolute (never print). If missing when a live step needs them, report BLOCKED-on-user.
- The prod paper daemon keeps running untouched until Task 8's controlled window. Never open data/btc_edge.db from tests (tmp DBs only).
- Commits end with the trailer `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`. Disclose all deviations.

---

### Task 1: Env plumbing (prod/demo config, credentials, env-aware gate)

**Files:**
- Modify: `src/btc_edge/config.py`, `config.toml` (comments only), `tests/test_config.py`

**Interfaces:**
- Produces: `Config.env: str = "prod"` (validated `prod|demo`). `load_config` resolution when `env=="demo"`: `kalshi_base` becomes `Config.kalshi_demo_base` (new field, default `"https://demo-api.kalshi.co/trade-api/v2"`; Task 2 verifies/corrects the real host) unless config.toml explicitly set `kalshi_base`; credentials come from `KALSHI_DEMO_API_KEY_ID`/`KALSHI_DEMO_PRIVATE_KEY_PATH` instead of the prod vars. Gate rule becomes: raise only when `mode=="live" and env=="prod" and not gate_passed`.

- [ ] **Step 1: Failing tests** — append to `tests/test_config.py`:

```python
def test_env_validation_and_demo_resolution(tmp_path, monkeypatch):
    p = tmp_path / "config.toml"
    p.write_text('env = "demo"\nmode = "live"\n')   # no gate: demo needs none
    monkeypatch.setenv("KALSHI_DEMO_API_KEY_ID", "demo-key")
    monkeypatch.setenv("KALSHI_DEMO_PRIVATE_KEY_PATH", "/tmp/demo.pem")
    monkeypatch.setenv("KALSHI_API_KEY_ID", "prod-key")
    cfg = load_config(str(p))
    assert cfg.env == "demo"
    assert "demo" in cfg.kalshi_base
    assert cfg.kalshi_key_id == "demo-key"
    assert cfg.kalshi_private_key_path == "/tmp/demo.pem"

def test_prod_live_still_requires_gate(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('env = "prod"\nmode = "live"\n')
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "gate" in str(e)

def test_bad_env_rejected(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('env = "staging"\n')
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "env" in str(e)
```

- [ ] **Step 2: verify failure** (`uv run pytest tests/test_config.py -v`) → **Step 3: implement** — add fields `env: str = "prod"`, `kalshi_demo_base: str = "https://demo-api.kalshi.co/trade-api/v2"`; in `load_config` after the unknown-key check:

```python
    if cfg.env not in ("prod", "demo"):
        raise ValueError(f"unknown env {cfg.env!r}")
    if cfg.env == "demo":
        cfg = dataclasses.replace(
            cfg,
            kalshi_base=(raw.get("kalshi_base") or cfg.kalshi_demo_base),
            kalshi_key_id=os.environ.get("KALSHI_DEMO_API_KEY_ID", ""),
            kalshi_private_key_path=os.environ.get("KALSHI_DEMO_PRIVATE_KEY_PATH", ""))
    if cfg.mode == "live" and cfg.env == "prod" and not cfg.gate_passed:
        raise ValueError("mode=live requires [gate] passed=true (both validation tracks)")
    if cfg.mode not in ("paper", "live"):
        raise ValueError(f"unknown mode {cfg.mode!r}")
```

(Replace the existing unconditional gate check; keep mode/execution checks. Note `raw` at that point already had env-var keys injected — read the explicit-toml value via a captured `toml_had_base = "kalshi_base" in <pre-injection raw>` flag captured right after tomllib.load.)
Also: config.toml gains a commented `# env = "demo"` block + the $100 live recommendations (`bankroll_cents = 10000`, `max_daily_loss_cents = 1000`) as comments.

- [ ] **Step 4: full suite green** → **Step 5: commit** `feat(live): env knob, demo credential resolution, env-aware gate`.

---

### Task 2: Kalshi client order/fill/position surface + DEMO DISCOVERY (create_order finally verified)

**Files:**
- Modify: `src/btc_edge/kalshi.py`, `tests/test_kalshi.py`, `config.toml` (discovery notes)

**Interfaces:**
- Produces on `KalshiClient`:
  - `cancel_order(order_id: str) -> dict` — DELETE `/portfolio/orders/{order_id}`.
  - `get_orders(ticker=None, status=None) -> dict` — GET `/portfolio/orders` (raw JSON `{"orders": [...]}`).
  - `get_fills(ticker=None, min_ts=None, limit=100) -> dict` — GET `/portfolio/fills`.
  - `get_positions() -> dict` — GET `/portfolio/positions`.
  - module `parse_fill(f: dict) -> dict` → `{"kalshi_order_id", "trade_id", "ticker", "side", "count", "price_cents", "ts", "is_taker"}` — side is OUR side ("yes"/"no"); `price_cents` is the price WE paid for OUR side in integer cents (convert from the fill's dollar-string fields; if the fill reports yes-price and our side is "no", price = 100 − yes_price_cents); `is_taker` from the fill's taker flag.
  - `_signed_delete` support in the client (`_headers("DELETE", path)`).
- Unit tests use MockTransport with fixture shapes; **Step 5's demo discovery corrects fixtures + parsers to reality and records shapes in config.toml — including the definitive `create_order` body verification** (if the real API wants dollar-string prices or different field names, ADAPT `create_order` + its tests NOW; this closes the oldest open item in the project).

- [ ] **Step 1: Failing tests** — append to `tests/test_kalshi.py`:

```python
def test_cancel_and_get_orders_paths():
    key = _key()
    seen = []
    def handler(request):
        seen.append((request.method, request.url.path))
        if request.method == "DELETE":
            return httpx.Response(200, json={"order": {"order_id": "o1", "status": "canceled"}})
        return httpx.Response(200, json={"orders": []})
    kc = _client_with(handler, key)
    kc.cancel_order("o1")
    kc.get_orders(ticker="M1", status="resting")
    assert ("DELETE", "/trade-api/v2/portfolio/orders/o1") in seen
    assert any(p == "/trade-api/v2/portfolio/orders" and m == "GET" for m, p in seen)

def test_parse_fill_no_side_price_complement():
    f = {"order_id": "o1", "trade_id": "t9", "ticker": "M1", "side": "no",
         "count": "7", "yes_price_dollars": "0.42", "created_time": "2026-07-13T10:31:05Z",
         "is_taker": False}
    from btc_edge.kalshi import parse_fill
    out = parse_fill(f)
    assert out["kalshi_order_id"] == "o1" and out["side"] == "no"
    assert out["price_cents"] == 58        # 100 - 42: our NO cost
    assert out["count"] == 7 and out["is_taker"] is False
```

- [ ] **Step 2: verify failure** → **Step 3: implement** (methods use `self._get`/`self._post` patterns; add `_delete(path)` mirroring `_post` with `self._http.delete`; `parse_fill` reuses `_dollars_to_cents`/`_fp_to_int`/`to_epoch`, tolerant of `yes_price` int-cents fallback like `parse_print`). **Step 4: suite green.**

- [ ] **Step 5: DEMO DISCOVERY (needs demo creds; BLOCKED-on-user if absent).** `source ~/.kalshi/btc-edge-demo.env`; scratch script (never committed, in /private/tmp scratchpad) using `load_config` with a temp toml (`env="demo"`, `mode="live"`): confirm demo base host (correct `kalshi_demo_base` default if the recorded `demo-api.kalshi.co` guess is wrong — v1 notes said `external-api.demo.kalshi.co`); `get_balance()`; find an open KXBTC15M demo market; **place a real 1-contract demo limit order far from the touch (e.g. yes @ 2¢), observe the exact request/response, `get_orders` to see it resting, `cancel_order` it, `get_fills`** — then place one CROSSING 1-contract order to generate a real fill and capture the fill shape. Record ALL real shapes (order create body+response, orders, fills, positions, balance) in config.toml discovery notes; fix `create_order`/`parse_fill`/fixtures to reality. Report the verified `create_order` body in your report — this closes pre-live checklist item 1.

- [ ] **Step 6: commit** `feat(live): order/fill/position client surface, demo-verified create_order`.

---

### Task 3: `live_orders` store

**Files:**
- Modify: `src/btc_edge/store.py`, `tests/test_store_v2.py`

**Interfaces:**
- Produces: table (in `_SCHEMA`):
```sql
CREATE TABLE IF NOT EXISTS live_orders(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kalshi_order_id TEXT UNIQUE, client_order_id TEXT NOT NULL,
  prediction_id INTEGER, ticker TEXT NOT NULL, env TEXT NOT NULL,
  side TEXT NOT NULL, price_cents INTEGER NOT NULL, contracts INTEGER NOT NULL,
  filled_contracts INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'working',  -- working|cancelled|filled|lost
  placed_ts INTEGER NOT NULL, closed_ts INTEGER);
```
- DAO: `insert_live_order(conn,*,kalshi_order_id,client_order_id,prediction_id,ticker,env,side,price_cents,contracts,placed_ts)->int`; `close_live_order(conn, live_id, status, ts)` (only from 'working'); `record_live_fill(conn, live_id, add_contracts, ts)` (MIN-clamped like paper; full → status 'filled'+closed_ts); `open_live_orders(conn, ticker=None, env=None)->list[Row]`; `live_order_by_client_id(conn, client_order_id)->Row|None`.

- [ ] **Step 1: Failing tests**:

```python
def test_live_order_lifecycle(tmp_path):
    conn = _conn(tmp_path)
    lid = store.insert_live_order(conn, kalshi_order_id="k1", client_order_id="be-7",
        prediction_id=7, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=10, placed_ts=1000)
    assert len(store.open_live_orders(conn, "M1")) == 1
    assert store.live_order_by_client_id(conn, "be-7")["id"] == lid
    store.record_live_fill(conn, lid, 12, 1030)      # clamp to 10
    row = conn.execute("SELECT * FROM live_orders WHERE id=?", (lid,)).fetchone()
    assert (row["filled_contracts"], row["status"], row["closed_ts"]) == (10, "filled", 1030)
    lid2 = store.insert_live_order(conn, kalshi_order_id="k2", client_order_id="be-8",
        prediction_id=8, ticker="M1", env="demo", side="no", price_cents=40,
        contracts=5, placed_ts=1100)
    store.close_live_order(conn, lid2, "cancelled", 1130)
    assert store.open_live_orders(conn) == []
    store.close_live_order(conn, lid2, "filled", 1200)   # no-op: not working
    assert conn.execute("SELECT status FROM live_orders WHERE id=?", (lid2,)).fetchone()[0] == "cancelled"

def test_open_live_orders_env_filter(tmp_path):
    conn = _conn(tmp_path)
    store.insert_live_order(conn, kalshi_order_id="a", client_order_id="be-1",
        prediction_id=1, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=1, placed_ts=1)
    store.insert_live_order(conn, kalshi_order_id="b", client_order_id="be-2",
        prediction_id=2, ticker="M1", env="prod", side="yes", price_cents=47,
        contracts=1, placed_ts=2)
    assert len(store.open_live_orders(conn, "M1", env="demo")) == 1
```

- [ ] **Steps 2-4** (fail → implement per the paper-orders patterns incl. MIN clamp → suite green) → **Step 5: commit** `feat(live): live_orders table and DAO`.

---

### Task 4: LiveOrderEngine (place/cancel/fills/reconcile)

**Files:**
- Create: `src/btc_edge/live_engine.py`
- Test: `tests/test_live_engine.py`

**Interfaces:**
- Consumes: `quoter.QuoteAction`/`RestingOrder`, `kalshi.parse_fill`, store live DAO, `fees.taker_fee_cents`.
- Produces `LiveOrderEngine(conn, kc, cfg)`:
  - `.open_as_resting(ticker) -> list[RestingOrder]` — open_live_orders(env) mapped to RestingOrder (id = live_orders.id).
  - `.apply(acts: list[QuoteAction], ticker: str, prediction_id_for_place: Callable[[QuoteAction], int], now_ts: int)` — cancel: `kc.cancel_order(kalshi_order_id)` then `close_live_order(..., "cancelled")` (API error → log, leave 'working' for reconcile); place: `kc.create_order(ticker, side, contracts, price_cents, client_order_id=f"be-{pid}")`, insert_live_order with returned order id (create raises/timeout → insert with kalshi_order_id=None, status stays 'working' → reconcile adopts-or-cancels by client id).
  - `.poll_fills(ticker, now_ts) -> list[int]` (trade ids created) — `kc.get_fills(ticker=...)`, for each parse_fill matching one of our order ids (or client-id adopted): `record_live_fill` for the NEW quantity (fills endpoint may repeat: dedupe via trade_id remembered in state table key `live_fill:{trade_id}` using store.get_state/set_state); insert trades row: mode="live", REAL fill price_cents from the fill, fee = `taker_fee_cents(count, price)` if is_taker else 0, on_book per caller's flag — signature `.poll_fills(ticker, now_ts, on_book: int = 1)`; full fill → cancel sibling live orders (one-position rule).
  - `.reconcile(ticker, now_ts)` — `kc.get_orders(ticker, status="resting")`: (a) ours 'working' with kalshi_order_id NOT in API's resting set → poll_fills then, if still not fully filled, `close_live_order(..., "lost")` + log loudly; (b) API resting order whose client_order_id matches `be-%` but unknown kalshi_order_id → if matches a kalshi_order_id=None row: adopt (fill in the id); else cancel it via API (orphan). API state wins.
  - `.cancel_all(ticker=None, now_ts)` — cancel every open live order (used by startup/shutdown/halt).
- Pure vs I/O: engine methods are sync, exception-hardened per call (an API failure never raises out; logged, state left for reconcile).

- [ ] **Step 1: Failing tests** (FakeKC capturing calls; the essentials):

```python
import dataclasses
from btc_edge import store
from btc_edge.config import Config
from btc_edge.live_engine import LiveOrderEngine
from btc_edge.quoter import QuoteAction

class FakeKC:
    def __init__(self):
        self.created, self.cancelled = [], []
        self.fills, self.resting = [], []
        self.next_id = 100
    def create_order(self, ticker, side, count, price_cents, client_order_id):
        self.created.append((ticker, side, count, price_cents, client_order_id))
        self.next_id += 1
        return {"order": {"order_id": f"k{self.next_id}", "client_order_id": client_order_id}}
    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        return {"order": {"order_id": order_id, "status": "canceled"}}
    def get_fills(self, ticker=None, min_ts=None, limit=100):
        return {"fills": self.fills}
    def get_orders(self, ticker=None, status=None):
        return {"orders": self.resting}

CFG = dataclasses.replace(Config(), env="demo")

def _eng(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    kc = FakeKC()
    return LiveOrderEngine(conn, kc, CFG), conn, kc

def test_apply_place_and_cancel(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    acts = [QuoteAction(op="place", side="yes", price_cents=47, contracts=5)]
    eng.apply(acts, "M1", lambda a: 7, 1000)
    assert kc.created == [("M1", "yes", 5, 47, "be-7")]
    o = store.open_live_orders(conn, "M1")[0]
    assert (o["kalshi_order_id"], o["status"]) == ("k101", "working")
    eng.apply([QuoteAction(op="cancel", order_id=o["id"])], "M1", lambda a: 0, 1030)
    assert kc.cancelled == ["k101"]
    assert store.open_live_orders(conn, "M1") == []

def test_poll_fills_dedupes_and_writes_real_price(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    eng.apply([QuoteAction(op="place", side="no", price_cents=40, contracts=5)],
              "M1", lambda a: 9, 1000)
    kc.fills = [{"order_id": "k101", "trade_id": "f1", "ticker": "M1", "side": "no",
                 "count": "3", "yes_price_dollars": "0.58", "created_time": 1030,
                 "is_taker": False}]
    ids1 = eng.poll_fills("M1", 1030)
    ids2 = eng.poll_fills("M1", 1060)          # same fill again -> deduped
    assert len(ids1) == 1 and ids2 == []
    t = conn.execute("SELECT * FROM trades").fetchone()
    assert (t["mode"], t["side"], t["contracts"], t["price_cents"], t["fee_cents"]) \
        == ("live", "no", 3, 42, 0)             # 100-58: real NO fill price
    o = store.open_live_orders(conn, "M1")[0]
    assert o["filled_contracts"] == 3           # partial: still working

def test_reconcile_adopts_by_client_id_and_flags_lost(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    # ack lost: create_order raised -> row with kalshi_order_id None
    class BoomKC(FakeKC):
        def create_order(self, *a, **k):
            raise RuntimeError("timeout")
    eng.kc = BoomKC()
    eng.apply([QuoteAction(op="place", side="yes", price_cents=47, contracts=5)],
              "M1", lambda a: 7, 1000)
    row = store.open_live_orders(conn, "M1")[0]
    assert row["kalshi_order_id"] is None
    eng.kc = kc
    kc.resting = [{"order_id": "k777", "client_order_id": "be-7", "ticker": "M1"}]
    eng.reconcile("M1", 1060)
    assert store.open_live_orders(conn, "M1")[0]["kalshi_order_id"] == "k777"  # adopted
    # now API loses it without a fill -> lost + loud
    kc.resting = []
    eng.reconcile("M1", 1120)
    assert store.open_live_orders(conn, "M1") == []
    assert conn.execute("SELECT status FROM live_orders WHERE kalshi_order_id='k777'").fetchone()[0] == "lost"

def test_cancel_all(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    eng.apply([QuoteAction(op="place", side="yes", price_cents=47, contracts=5)],
              "M1", lambda a: 1, 1000)
    eng.apply([QuoteAction(op="place", side="no", price_cents=40, contracts=5)],
              "M2", lambda a: 2, 1000)
    eng.cancel_all(now_ts=1100)
    assert store.open_live_orders(conn) == [] and len(kc.cancelled) == 2
```

- [ ] **Steps 2-4** (fail → implement ~150 lines per the Interfaces block → suite green) → **Step 5: commit** `feat(live): live order engine with fills dedupe and reconciliation`.

---

### Task 5: Crash safety wiring (startup/shutdown cancel-all, SIGTERM)

**Files:**
- Modify: `src/btc_edge/scheduler.py`, `tests/test_scheduler_v2.py`

**Interfaces:**
- Produces: `run_daemon` in live mode (`cfg.mode=="live"`, any env): constructs `LiveOrderEngine`; **startup**: `engine.reconcile()` sweep then `engine.cancel_all(now)` for our series' open orders (both our DB view and API-side `be-%` orphans via reconcile's orphan rule); **shutdown**: `signal.signal(SIGTERM/SIGINT)` handler → `engine.cancel_all` best-effort then exit; `Deps` gains `engine: object = None` (last, defaulted).

- [ ] **Step 1: Failing test**:

```python
def test_live_startup_sweep_cancels_ours_and_orphans(tmp_path):
    import dataclasses
    from btc_edge.live_engine import LiveOrderEngine
    from tests.test_live_engine import FakeKC
    conn = store.connect(str(tmp_path / "t.db"))
    kc = FakeKC()
    cfg = dataclasses.replace(Config(), env="demo", mode="live")
    store.insert_live_order(conn, kalshi_order_id="k1", client_order_id="be-1",
        prediction_id=1, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=100)
    kc.resting = [{"order_id": "k1", "client_order_id": "be-1", "ticker": "M1"},
                  {"order_id": "k9", "client_order_id": "be-404", "ticker": "M1"}]
    eng = LiveOrderEngine(conn, kc, cfg)
    scheduler.live_startup_sweep(eng, conn, now_ts=200)
    assert "k1" in kc.cancelled and "k9" in kc.cancelled
    assert store.open_live_orders(conn) == []
```

- [ ] **Steps 2-4**: implement `live_startup_sweep(engine, conn, now_ts)` (reconcile per distinct open ticker + orphan cancel for unknown `be-%` resting orders + cancel_all), wire into `run_daemon` live branch + signal handlers (handler: `engine.cancel_all(now)`; wrap in try/except; then `raise SystemExit(0)`). Suite green. → **Step 5: commit** `feat(live): startup/shutdown cancel-all and orphan sweep`.

---

### Task 6: Rails + quote-loop wiring (mode-filtered risk, live money-book, depth cap, balance guard)

**Files:**
- Modify: `src/btc_edge/broker.py`, `src/btc_edge/scheduler.py`, `src/btc_edge/webapp.py` (risk status mode param), `tests/test_broker.py`, `tests/test_scheduler_v2.py`

**Interfaces:**
- `risk_state_from_db(conn, day_start_ts, killswitch_path, mode="paper")` — both queries gain `AND mode=?`. Callers: paper daemon passes "paper" (default keeps v1 tests green); live quote path passes "live"; webapp `_risk_status` uses cfg.mode.
- `quote_iteration` live matrix (when `cfg.mode=="live"`):
  - fills: `deps.engine.poll_fills(ticker, now_ts, on_book=...)` runs alongside paper `_process_fills` is NOT used for live; live fills only.
  - hard halt (killswitch): `engine.cancel_all(ticker)` + return (any env).
  - money halt (live on-book breach): `engine.cancel_all(ticker)`, notify once, then CONTINUE as paper off-book (place paper orders on_book=0 — model record continues while real money stops; the spec's live money-book rule).
  - normal: `desired_orders` diff applies via `engine.apply(...)` with depth cap first: for each place action, `contracts = min(act.contracts, max(1, int(0.25 * bid_qty_on_that_side)))`; if that side's displayed qty is 0 → drop the place (never be the only liquidity at $100 scale). Depth data from the quote row (`yes_bid_qty`/`no_bid_qty`).
  - one-position rule reads live trades for the ticker.
- `run_daemon` live startup: `kc.get_balance() < 0.8 * cfg.bankroll_cents` → `raise RuntimeError("live balance below configured bankroll")`.

- [ ] **Step 1: Failing tests** (core three):

```python
def test_risk_state_mode_filter(tmp_path):
    conn, pid = _setup(tmp_path)
    for mode, pnl in (("paper", -9000), ("live", -1000)):
        tid = store.insert_trade(conn, prediction_id=pid, ticker="M1", mode=mode,
            side="yes", contracts=1, price_cents=50, fee_cents=0, ts=1000)
        store.settle_trade(conn, tid, "no", pnl)
    rs = broker.risk_state_from_db(conn, 0, str(tmp_path / "K"), mode="live")
    assert rs.daily_loss_cents == -1000            # paper -9000 invisible

def test_live_quote_iteration_places_via_engine_with_depth_cap(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.51)     # desired yes@48x30
    import dataclasses
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")
    from tests.test_live_engine import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)
    # quote fixture has yes_bid_qty=200 -> cap 25% = 50 >= 30 -> uncapped
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert len(ekc.created) == 1 and ekc.created[0][2] == 30
    # thin book: qty 8 -> cap max(1, 2) = 2
    deps.kc.quote = store.Quote("M1", MARK + 120, 47, 48, 52, 53, 8, 150)
    ekc.created.clear()
    for o in store.open_live_orders(conn, "M1"):
        store.close_live_order(conn, o["id"], "cancelled", MARK + 115)
    scheduler.quote_iteration(deps, market, MARK + 120)
    assert ekc.created and ekc.created[0][2] == 2

def test_live_money_halt_cancels_real_continues_paper_off_book(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.51)
    import dataclasses
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")
    from tests.test_live_engine import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)
    pid = store.insert_prediction(conn, mark_ts=MARK - 900, ticker="OTHER", p_up=.5,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_yes", reason="")
    tid = store.insert_trade(conn, prediction_id=pid, ticker="OTHER", mode="live",
        side="yes", contracts=10, price_cents=60, fee_cents=0, ts=MARK - 600)
    store.settle_trade(conn, tid, "no", -1200)      # beyond live $10 cap (=1000)
    deps.cfg = dataclasses.replace(deps.cfg, max_daily_loss_cents=1000)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert ekc.created == []                        # no REAL orders while halted
    paper = store.open_paper_orders(conn, "M1")
    assert len(paper) == 1 and paper[0]["on_book"] == 0   # model record continues
```

- [ ] **Steps 2-4**: implement per interfaces (quote_iteration branches on cfg.mode for fills/halt/apply path; paper path byte-identical when mode="paper" — regression: full suite). → **Step 5: commit** `feat(live): mode-filtered risk, live money-book, depth cap, balance guard`.

---

### Task 7: Observability (notifications, health CLI, UI env badges + live orders)

**Files:**
- Create: `src/btc_edge/notify.py`
- Modify: `src/btc_edge/cli.py` (+`health`), `src/btc_edge/scheduler.py` (notify hooks), `src/btc_edge/webapp.py` (+live_orders in /api/records, env in gate blocks), `templates/base.html` (env badge), `templates/money.html` (live orders table)
- Test: `tests/test_notify.py`, extend `tests/test_webapp_results.py`

**Interfaces:**
- `notify.notify(title: str, body: str) -> bool` — macOS `osascript -e 'display notification ...'` via subprocess, 2s timeout, ALWAYS swallows errors (returns False); module flag `notify.enabled` (default True; tests set False); proper quoting via passing the script with args, never f-string shell interpolation.
- Hooks (live mode only): order placed, fill recorded, money halt tripped, reconcile flagged 'lost', daemon started (env+mode in title).
- `btc-edge health`: prints env/mode/gate, daemon last-log age (logs/daemon.err mtime), open live orders (DB) vs API resting count (only when creds available; degrade gracefully), today's both-books P&L. Exit 0 always (informational).
- `/api/records` gains `"live_orders": [...]` (open ones, with env); money.html renders a LIVE ORDERS table when non-empty (red badge styling). `gate` blocks in /api/signal + /api/records gain `"env": cfg.env`; base.html nav shows a DEMO (amber) or LIVE (red) badge when env=="demo" or (env=="prod" and mode=="live") via a context processor injecting cfg.

- [ ] **Step 1: Failing tests**:

```python
# tests/test_notify.py
from btc_edge import notify

def test_notify_never_raises(monkeypatch):
    notify.enabled = True
    monkeypatch.setattr(notify.subprocess, "run",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("no osascript")))
    assert notify.notify("t", "b") is False

def test_notify_disabled_short_circuits(monkeypatch):
    notify.enabled = False
    called = []
    monkeypatch.setattr(notify.subprocess, "run", lambda *a, **k: called.append(1))
    assert notify.notify("t", "b") is False and called == []
```

```python
# in tests/test_webapp_results.py
def test_api_records_lists_open_live_orders(tmp_path):
    import dataclasses
    from btc_edge import store, webapp
    from btc_edge.config import Config
    db = str(tmp_path / "t.db")
    conn = store.connect(db)
    store.insert_live_order(conn, kalshi_order_id="k1", client_order_id="be-1",
        prediction_id=1, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=100)
    conn.close()
    app = webapp.create_app(dataclasses.replace(Config(), db_path=db))
    app.testing = True
    data = app.test_client().get("/api/records").get_json()
    assert data["live_orders"][0]["kalshi_order_id"] == "k1"
    assert data["gate"]["env"] == "prod"
```

- [ ] **Steps 2-4** (fail → implement → suite green; scheduler hooks call `notify.notify` only when `cfg.mode=="live"`, and tests keep `notify.enabled=False` via a conftest autouse fixture added in this task) → **Step 5: commit** `feat(live): notifications, health CLI, env badges, live orders surface`.

---

### Task 8: Demo smoke (acceptance), docs, prod-paper regression

**Files:**
- Modify: `README.md` (Live stack + demo runbook + $100 sizing section), `config.toml` (final discovery notes)

- [ ] **Step 1:** Full suite green at branch tip.
- [ ] **Step 2: Demo smoke — the acceptance bar (needs demo creds; BLOCKED-on-user if absent).** Sequence (all foreground; chunked polls <10 min each):
  1. `launchctl unload ~/Library/LaunchAgents/com.jackleh.btc-edge.plist` (pause prod paper daemon; note the time — its gap rows are expected and honest).
  2. Temp demo config `/private/tmp/.../config.demo.toml`: `env="demo"`, `mode="live"`, `execution="maker"`, `bankroll_cents=10000`, `max_daily_loss_cents=1000`, `db_path="data/btc_edge.db"` (shared DB: env columns keep books separate).
  3. Run `BTC_EDGE_CONFIG=... uv run btc-edge run` — if a config-path env var doesn't exist yet, add `--config` flag to the `run` subcommand as part of this task (disclose).
  4. Watch ≥3 intervals via SQL polls + logs, collecting the spec's checklist evidence: real demo resting orders placed (live_orders rows with kalshi_order_id, visible via `get_orders` too), repricing (cancel+place sequences), ≥1 real fill reconciled with REAL fill price, position settles into trades mode="live", cap trip test (temporarily set max_daily_loss_cents=1 in the demo config, kickstart, observe cancel-all + paper off-book continuation, then restore), mid-interval Ctrl-C/SIGTERM → orders cancelled on API (verify via get_orders), restart → startup sweep clean, KILLSWITCH file → hard stop.
  5. Stop demo daemon; `launchctl load` the prod paper daemon back; verify one clean paper interval (heartbeat rows resume, no live side-effects in prod: `SELECT COUNT(*) FROM live_orders WHERE env='prod'` == 0).
- [ ] **Step 3:** README: "Live stack (demo-proven)" section — architecture, demo runbook, the $100 sizing table (bankroll 10000¢ → ~$5/trade cap, $10/day recommended cap), the user-owned go-live checklist (fund, verification order, config flip) with the gate reminder front and center.
- [ ] **Step 4:** Full suite once more → commit `feat(live): demo smoke evidence, live runbook` + report with ALL smoke evidence (SQL rows, API responses redacted of ids where sensible, log lines).

---

## Post-plan self-review (done at write time)

- Spec coverage: env/creds/gate (T1), client surface + create_order verification (T2), live_orders (T3), engine incl. fills-dedupe/reconcile/adopt-or-cancel (T4), crash safety (T5), rails (mode filter, live money-book, depth cap, balance guard) (T6), observability (T7), demo smoke + docs + prod regression (T8). User-action checklist mirrored in T2/T8 BLOCKED-on-user notes.
- Type consistency: `LiveOrderEngine` methods used in T5/T6 match T4's signatures; `risk_state_from_db(..., mode=)` default "paper" keeps all earlier tests green; `QuoteAction` fields as defined in V2 T6; live trades rows reuse the existing trades schema (mode="live", on_book semantics from the money-book design).
- Honesty guards: fills recorded only from API fill records at real prices; API wins reconciliation; demo evidence must show real order ids. No task touches prod real money; the web app remains read-only.
- Known deliberate simplifications: single series (KXBTC15M) only; notifications macOS-only best-effort; health CLI informational.
