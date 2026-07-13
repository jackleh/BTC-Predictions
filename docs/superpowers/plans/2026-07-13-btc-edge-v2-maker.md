# BTC-Edge V2 Maker Strategy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a market-anchored per-minute model, a resting-order (maker, zero-fee) quoting engine with honest print-based paper fills and candle-based replay fills, and a mid-build go/no-go checkpoint — per the approved V2 spec.

**Architecture:** Evolve the v1 daemon in place. New pure modules `quoter.py` and `fills.py`; per-minute dataset/training reusing v1's `model.py`; scheduler gains a 30s quote loop; collector gains book-size snapshots and trade-print polling; replay gains a maker mode. Model-first ordering: Tasks 1-5 (data+model) → Task 9's replay checkpoint gates Tasks 8/10's live-quoter completion — but tasks land in numeric order; the checkpoint verdict is REPORTED and only aborts remaining work if the controller says so.

**Tech Stack:** unchanged — Python 3.12/uv, xgboost, httpx, SQLite, pytest.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-07-13-btc-edge-v2-maker-design.md`. V1 spec/plan remain binding where untouched.
- Work on branch `build/v2-maker` (created in Task 1). The v1 suite (72 tests) must stay green in every task.
- All Kalshi prices integer cents; timestamps epoch seconds UTC. Maker fills pay ZERO fee; taker fallback pays `fees.taker_fee_cents`.
- Config defaults (spec): `execution="maker"`, `maker_margin_cents=2.0`, `quote_loop_seconds=30`, `quote_window_start_s=60`, `quote_window_end_s=780`, `replay_fill_volume_fraction=0.10`, `snapshot_seconds=20`, `models_v2_dir="models/v2"`.
- Pessimistic fills only: paper fills require actual trade prints at/through our price AFTER placement; replay fills use the NEXT minute candle's low/high, size-capped by `volume * replay_fill_volume_fraction`.
- One position per market, globally: any existing trade row for a ticker blocks both quoter placement and v1 `run_cycle` taker entry (skip reason `position_exists`).
- Secrets hygiene as v1 (`source ~/.kalshi/btc-edge.env`, never print). Long runs FOREGROUND only, code committed before long runs. The paper daemon is running under launchd — restart it only where a task says to.
- Live maker order placement is OUT OF SCOPE (pre-live checklist). `LiveBroker` is untouched.
- Commits end with the trailer `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`.

---

### Task 1: Branch, config additions, schema migrations, DAO

**Files:**
- Modify: `src/btc_edge/config.py`, `src/btc_edge/store.py`, `config.toml`
- Test: `tests/test_config.py` (extend), `tests/test_store_v2.py` (new)

**Interfaces:**
- Consumes: v1 `Config`, `store`.
- Produces:
  - `Config` new fields (frozen dataclass, defaults above): `execution:str="maker"`, `maker_margin_cents:float=2.0`, `quote_loop_seconds:int=30`, `quote_window_start_s:int=60`, `quote_window_end_s:int=780`, `replay_fill_volume_fraction:float=0.10`, `snapshot_seconds:int=20`, `models_v2_dir:str="models/v2"`. Validation: `execution` must be `"maker"` or `"taker"` else ValueError.
  - `store.Quote` gains defaulted fields `yes_bid_qty:int=0, no_bid_qty:int=0`; `insert_quote` writes all 8 columns explicitly.
  - Migrations in `connect()` (idempotent, `PRAGMA table_info` guarded): `quotes` +`yes_bid_qty INTEGER`, +`no_bid_qty INTEGER`; `kalshi_candles` +`yes_low INTEGER`, +`yes_high INTEGER`; new tables:
    ```sql
    CREATE TABLE IF NOT EXISTS paper_orders(
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      prediction_id INTEGER, ticker TEXT NOT NULL, side TEXT NOT NULL,
      price_cents INTEGER NOT NULL, contracts INTEGER NOT NULL,
      filled_contracts INTEGER NOT NULL DEFAULT 0,
      status TEXT NOT NULL DEFAULT 'open',   -- open|cancelled|filled
      placed_ts INTEGER NOT NULL, closed_ts INTEGER);
    CREATE TABLE IF NOT EXISTS trade_prints(
      trade_id TEXT PRIMARY KEY, ticker TEXT NOT NULL, ts INTEGER NOT NULL,
      yes_price INTEGER NOT NULL, count INTEGER NOT NULL, taker_side TEXT);
    ```
  - DAO: `insert_paper_order(conn,*,prediction_id,ticker,side,price_cents,contracts,placed_ts)->int`; `cancel_paper_order(conn,order_id,ts)`; `record_order_fill(conn,order_id,add_contracts,ts)` (increments `filled_contracts`, sets status `filled` + `closed_ts` when full); `open_paper_orders(conn,ticker=None)->list[Row]`; `insert_trade_prints(conn,rows:list[tuple])->int` (OR IGNORE; tuple order = table order); `prints_since(conn,ticker,after_ts)->list[Row]` (ts ascending, strictly `ts > after_ts`).

- [ ] **Step 1: Branch** — `cd ~/BTC-Edge && git checkout -b build/v2-maker`

- [ ] **Step 2: Failing tests** — append to `tests/test_config.py`:

```python
def test_v2_defaults_and_execution_validation(tmp_path):
    cfg = load_config(str(tmp_path / "missing.toml"))
    assert cfg.execution == "maker"
    assert cfg.maker_margin_cents == 2.0
    assert cfg.quote_loop_seconds == 30
    assert (cfg.quote_window_start_s, cfg.quote_window_end_s) == (60, 780)
    assert cfg.replay_fill_volume_fraction == 0.10
    assert cfg.snapshot_seconds == 20
    assert cfg.models_v2_dir == "models/v2"
    p = tmp_path / "bad.toml"
    p.write_text('execution = "yolo"\n')
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "execution" in str(e)
```

New `tests/test_store_v2.py`:

```python
from btc_edge import store

def _conn(tmp_path):
    return store.connect(str(tmp_path / "t.db"))

def test_quote_gains_qty_fields_roundtrip(tmp_path):
    conn = _conn(tmp_path)
    q = store.Quote("M1", 100, 48, 52, 46, 54, yes_bid_qty=250, no_bid_qty=90)
    store.insert_quote(conn, q)
    row = conn.execute("SELECT * FROM quotes").fetchone()
    assert (row["yes_bid_qty"], row["no_bid_qty"]) == (250, 90)
    store.insert_quote(conn, store.Quote("M1", 101, 48, 52, 46, 54))  # defaults OK
    assert conn.execute("SELECT COUNT(*) c FROM quotes").fetchone()["c"] == 2

def test_migration_idempotent_on_existing_db(tmp_path):
    p = str(tmp_path / "t.db")
    store.connect(p).close()
    conn = store.connect(p)  # second connect must not fail on existing columns
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(kalshi_candles)")}
    assert {"yes_low", "yes_high"} <= cols

def test_paper_order_lifecycle(tmp_path):
    conn = _conn(tmp_path)
    oid = store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="yes",
                                   price_cents=47, contracts=10, placed_ts=1000)
    assert len(store.open_paper_orders(conn, "M1")) == 1
    store.record_order_fill(conn, oid, 4, 1030)
    o = store.open_paper_orders(conn, "M1")[0]
    assert (o["filled_contracts"], o["status"]) == (4, "open")
    store.record_order_fill(conn, oid, 6, 1060)
    assert store.open_paper_orders(conn, "M1") == []
    row = conn.execute("SELECT status, closed_ts FROM paper_orders WHERE id=?", (oid,)).fetchone()
    assert (row["status"], row["closed_ts"]) == ("filled", 1060)
    oid2 = store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="no",
                                    price_cents=53, contracts=5, placed_ts=1100)
    store.cancel_paper_order(conn, oid2, 1130)
    assert store.open_paper_orders(conn) == []

def test_trade_prints_dedupe_and_since(tmp_path):
    conn = _conn(tmp_path)
    rows = [("t1", "M1", 1000, 47, 5, "no"), ("t2", "M1", 1010, 48, 3, "yes")]
    assert store.insert_trade_prints(conn, rows) == 2
    assert store.insert_trade_prints(conn, rows) == 0
    got = store.prints_since(conn, "M1", 1000)
    assert [r["trade_id"] for r in got] == ["t2"]
```

- [ ] **Step 3: Run to verify failure** — `uv run pytest tests/test_config.py tests/test_store_v2.py -v` — Expected: FAIL.

- [ ] **Step 4: Implement.** `config.py`: add the eight fields to `Config` with the defaults above; after the mode check in `load_config` add:

```python
    if cfg.execution not in ("maker", "taker"):
        raise ValueError(f"unknown execution {cfg.execution!r}")
```

`store.py`: change `Quote` to

```python
@dataclasses.dataclass(frozen=True)
class Quote:
    ticker: str; ts: int; yes_bid: int; yes_ask: int; no_bid: int; no_ask: int
    yes_bid_qty: int = 0
    no_bid_qty: int = 0
```

`insert_quote` becomes an explicit-column insert:

```python
def insert_quote(conn, q: Quote) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO quotes
           (ticker, ts, yes_bid, yes_ask, no_bid, no_ask, yes_bid_qty, no_bid_qty)
           VALUES(?,?,?,?,?,?,?,?)""", dataclasses.astuple(q))
    conn.commit()
```

Add to `_SCHEMA` the two new tables (SQL above). Add a migration helper run at the end of `connect()`:

```python
def _migrate(conn) -> None:
    def cols(table):
        return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
    for table, col in (("quotes", "yes_bid_qty"), ("quotes", "no_bid_qty"),
                       ("kalshi_candles", "yes_low"), ("kalshi_candles", "yes_high")):
        if col not in cols(table):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} INTEGER")
    conn.commit()
```

DAO functions:

```python
def insert_paper_order(conn, *, prediction_id, ticker, side, price_cents,
                       contracts, placed_ts) -> int:
    cur = conn.execute(
        """INSERT INTO paper_orders(prediction_id,ticker,side,price_cents,contracts,placed_ts)
           VALUES(?,?,?,?,?,?)""",
        (prediction_id, ticker, side, price_cents, contracts, placed_ts))
    conn.commit()
    return cur.lastrowid

def cancel_paper_order(conn, order_id: int, ts: int) -> None:
    conn.execute("UPDATE paper_orders SET status='cancelled', closed_ts=? "
                 "WHERE id=? AND status='open'", (ts, order_id))
    conn.commit()

def record_order_fill(conn, order_id: int, add_contracts: int, ts: int) -> None:
    conn.execute("UPDATE paper_orders SET filled_contracts = filled_contracts + ? "
                 "WHERE id=? AND status='open'", (add_contracts, order_id))
    conn.execute("""UPDATE paper_orders SET status='filled', closed_ts=?
                    WHERE id=? AND status='open' AND filled_contracts >= contracts""",
                 (ts, order_id))
    conn.commit()

def open_paper_orders(conn, ticker: str | None = None):
    if ticker:
        return conn.execute("SELECT * FROM paper_orders WHERE status='open' AND ticker=?",
                            (ticker,)).fetchall()
    return conn.execute("SELECT * FROM paper_orders WHERE status='open'").fetchall()

def insert_trade_prints(conn, rows: list[tuple]) -> int:
    cur = conn.executemany("INSERT OR IGNORE INTO trade_prints VALUES(?,?,?,?,?,?)", rows)
    conn.commit()
    return cur.rowcount

def prints_since(conn, ticker: str, after_ts: int):
    return conn.execute(
        "SELECT * FROM trade_prints WHERE ticker=? AND ts>? ORDER BY ts",
        (ticker, after_ts)).fetchall()
```

Add to `config.toml` under the mode lines: `execution = "maker"`.

- [ ] **Step 5: Run to verify pass** — `uv run pytest -q` — Expected: all green (v1 72 + new).

- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat(v2): config, schema migrations, paper-order and trade-print DAO"`

---

### Task 2: Kalshi client — trade prints + book sizes (with live discovery)

**Files:**
- Modify: `src/btc_edge/kalshi.py`
- Test: `tests/test_kalshi.py` (extend)

**Interfaces:**
- Consumes: `store.Quote` (now with qty fields), `_dollars_to_cents`, `_fp_to_int` (new helper).
- Produces:
  - `_fp_to_int(s) -> int` — fixed-point count strings (e.g. `"250"` or `"250.00"`) → int contracts (floor).
  - `get_quote(ticker)` now also fills `yes_bid_qty`/`no_bid_qty` from the best-bid levels' count field (0 when side empty).
  - `get_trades(ticker, min_ts=None, cursor=None, limit=100) -> dict` — GET `/markets/trades` with params `ticker`, optional `min_ts`, `cursor`, `limit`; returns raw JSON `{"trades":[...], "cursor": ...}`.
  - `parse_print(t: dict) -> tuple` — one API trade → `(trade_id, ticker, ts, yes_price_cents, count, taker_side)` matching the `trade_prints` table order. Expected fields per docs: `trade_id`, `ticker`, `created_time` (ISO or epoch — reuse `backfill.to_epoch`), `yes_price` (dollar-string or cents — verify), `count`(+`_fp` variant), `taker_side` ("yes"/"no"). **Step 5 verifies against the live API and adapts THIS function + fixtures if reality differs (v1 precedent: dollar-string `_fp` migration).**

- [ ] **Step 1: Failing tests** — append to `tests/test_kalshi.py`:

```python
def test_quote_carries_book_sizes():
    key = _key()
    def handler(request):
        return httpx.Response(200, json={"orderbook_fp": {
            "yes_dollars": [["0.47", "250"], ["0.46", "50"]],
            "no_dollars": [["0.46", "90"]]}})
    q = _client_with(handler, key).get_quote("X")
    assert (q.yes_bid, q.yes_bid_qty) == (47, 250)
    assert (q.no_bid, q.no_bid_qty) == (46, 90)

def test_quote_empty_book_zero_qty():
    key = _key()
    def handler(request):
        return httpx.Response(200, json={"orderbook_fp": {"yes_dollars": [], "no_dollars": []}})
    q = _client_with(handler, key).get_quote("X")
    assert (q.yes_bid_qty, q.no_bid_qty) == (0, 0)

def test_get_trades_and_parse_print():
    key = _key()
    def handler(request):
        assert request.url.params["ticker"] == "M1"
        return httpx.Response(200, json={"trades": [
            {"trade_id": "abc", "ticker": "M1", "created_time": "2026-07-13T10:31:05Z",
             "yes_price": "0.47", "count": "12", "taker_side": "no"}], "cursor": ""})
    kc = _client_with(handler, key)
    out = kc.get_trades("M1")
    from btc_edge.kalshi import parse_print
    row = parse_print(out["trades"][0])
    assert row == ("abc", "M1", 1783938665, 47, 12, "no")
```

- [ ] **Step 2: Verify failure** — `uv run pytest tests/test_kalshi.py -v` — Expected: new tests FAIL.

- [ ] **Step 3: Implement** in `kalshi.py`:

```python
def _fp_to_int(s) -> int:
    from decimal import Decimal
    return int(Decimal(str(s)))
```

In `get_quote`, when scanning levels track the best level's count: the best bid per side is the max-price level; set `yes_bid_qty=_fp_to_int(count)` of that level (0 if side empty). Construct `Quote(..., yes_bid_qty=yq, no_bid_qty=nq)`.

```python
def get_trades(self, ticker: str, min_ts: int | None = None,
               cursor: str | None = None, limit: int = 100) -> dict:
    params = {"ticker": ticker, "limit": limit}
    if min_ts: params["min_ts"] = min_ts
    if cursor: params["cursor"] = cursor
    return self._get("/markets/trades", params)

def parse_print(t: dict) -> tuple:
    from .backfill import to_epoch
    yp = t.get("yes_price")
    price = _dollars_to_cents(yp) if isinstance(yp, str) else int(yp)
    count = _fp_to_int(t.get("count_fp", t.get("count", 0)))
    return (str(t["trade_id"]), t["ticker"], to_epoch(t["created_time"]),
            price, count, t.get("taker_side"))
```

- [ ] **Step 4: Verify pass** — `uv run pytest tests/test_kalshi.py -v`, then full suite.

- [ ] **Step 5: Live discovery (credentials, read-only).** `source ~/.kalshi/btc-edge.env` and run a small script: fetch the current active KXBTC15M market, call `get_trades(ticker)`, print the FIRST raw trade dict and `parse_print` of it. Confirm: field names, `yes_price` format, count field, `taker_side` values and their meaning (Kalshi docs: taker_side is the side the AGGRESSOR bought — confirm "no" means an aggressive NO-buyer, i.e. a YES-seller hitting yes bids). Record findings as comments in config.toml (append to the discovery block) and in your report. Adapt `parse_print`/fixtures NOW if shapes differ. Also spot-check `get_quote` sizes against the live book.

- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat(v2): trade-print client, book sizes in quotes"`

---

### Task 3: Candle low/high backfill refresh

**Files:**
- Modify: `src/btc_edge/backfill.py` (`_cs_row`, add refresh), `src/btc_edge/cli.py` (`backfill-kalshi --refresh-candles`)
- Test: `tests/test_backfill_kalshi.py` (extend)

**Interfaces:**
- Consumes: candlestick items' `price` dict (v1 discovery: `..._dollars` string fields — lows/highs are `low_dollars`/`high_dollars` inside the `price` object; verify against one live response before coding if unsure).
- Produces: `_cs_row` now returns 8-tuple `(ticker, ts, yes_bid, yes_ask, yes_close, volume, yes_low, yes_high)`; `store.insert_kalshi_candles` updated to 8 explicit columns (INSERT OR IGNORE unchanged); `refresh_kalshi_candles(kc, conn, series) -> int` — for every settled market having candles with NULL `yes_low`: DELETE its candle rows, re-pull, re-insert; returns rows re-inserted. CLI flag `--refresh-candles` triggers it.

- [ ] **Step 1: Failing test** — extend `tests/test_backfill_kalshi.py`: FakeKC candlestick item gains `"price": {"close_dollars": "0.50", "low_dollars": "0.44", "high_dollars": "0.56"}` (keep the yes_bid/yes_ask shape your Task-6-era fixture already uses for the real API — mirror the CURRENT fixture fields and add low/high); assert the inserted row has `yes_low=44, yes_high=56`. Add `test_refresh_repulls_null_lows`: insert a legacy 6-field candle row directly via SQL (yes_low NULL), run `refresh_kalshi_candles` with the FakeKC → row now has lows/highs.

- [ ] **Step 2: Verify failure**, **Step 3: Implement** (`_cs_row` reads `price.low_dollars`/`price.high_dollars` via `_dollars_to_cents`, None-safe; `insert_kalshi_candles` explicit 8-col INSERT; refresh iterates `SELECT DISTINCT m.ticker FROM kalshi_markets m JOIN kalshi_candles c ON c.ticker=m.ticker WHERE c.yes_low IS NULL`, deletes + re-pulls with `_with_retry`), **Step 4: Verify pass** (full suite).

- [ ] **Step 5: Real refresh run.** `source ~/.kalshi/btc-edge.env && uv run btc-edge backfill-kalshi --refresh-candles` — FOREGROUND, chunked reruns if >10min (it skips already-refreshed markets). Then verify: `sqlite3 data/btc_edge.db "SELECT COUNT(*) FROM kalshi_candles WHERE yes_low IS NULL"` → should be ~0 (report exceptions). Also run plain `backfill-kalshi` once to top up new settled markets.

- [ ] **Step 6: Commit** — `git add -A && git commit -m "feat(v2): candle low/high capture and refresh backfill"`

---

### Task 4: Per-minute anchored dataset

**Files:**
- Create: `src/btc_edge/dataset_v2.py`
- Test: `tests/test_dataset_v2.py`

**Interfaces:**
- Consumes: `features.build_features/vector/FEATURE_NAMES`, `movestats.load_stats/baseline_prob`, `store.recent_closes`, tables `kalshi_markets`, `kalshi_candles`, `candles`.
- Produces:
  - `V2_FEATURE_NAMES = features.FEATURE_NAMES + ["delta_bps", "minutes_left", "market_mid", "baseline_p"]` (18 names, this exact order).
  - `build_v2(conn, stats: dict, price_source="binance", minute_lo=1, minute_hi=13) -> (X, y, split_ts, sample_meta)` — for each settled market and each minute m in [lo, hi]: minute_ts = open_ts + m*60; requires a kalshi candle at minute_ts with non-null bid/ask AND 61 clean BTC closes ending at minute_ts AND a strike; features = v1 features at minute_ts + `delta_bps = 1e4*ln(close/strike)`, `minutes_left = (close_ts - minute_ts)/60`, `market_mid = (yes_bid+yes_ask)/200` (probability 0..1), `baseline_p = movestats.baseline_prob(stats, hour_of(minute_ts), delta_bps=-delta_bps? — NO: baseline_prob(stats, hour, delta_bps=?, minutes_left=?)` where the survival threshold is the move still needed: P(final move from NOW clears back above strike) = `baseline_prob(stats, hour, delta_bps=-delta_bps, minutes_left=minutes_left)`. Think it through and TEST it: if price is ABOVE strike (delta_bps>0), YES needs the remaining move to stay > -delta_bps, so `baseline_p = baseline_prob(stats, hour, -delta_bps, minutes_left)` and must be > 0.5. y = 1 if result=="yes" else 0. `split_ts[i] = market close_ts` (ALL samples of one market share it — this is what makes v1's `walk_forward_splits` group-safe). `sample_meta[i] = (ticker, minute_ts)`.
- Leakage rules (test them): every feature computed only from data with ts ≤ minute_ts; `split_ts` = close_ts keeps whole markets on one side of any split boundary.

- [ ] **Step 1: Failing tests** — `tests/test_dataset_v2.py`:

```python
import math
import numpy as np
from btc_edge import dataset_v2, store

STATS = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
         "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}

def _seed(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    mark = 1783868400
    # 90 minutes of BTC candles around the interval
    rows = [store.Candle("binance", mark - 3600 + i * 60, 100, 100, 100,
                         100 * math.exp((i - 60) * 2 / 1e4), 1) for i in range(90)]
    store.insert_candles(conn, rows)
    store.upsert_kalshi_market(conn, ticker="M1", series="KXBTC15M", open_ts=mark,
        close_ts=mark + 900, strike=100.0, result="yes", raw_json="{}")
    store.insert_kalshi_candles(conn, [
        ("M1", mark + m * 60, 48, 52, 50, 100, 44, 56) for m in range(1, 14)])
    return conn, mark

def test_shapes_names_and_grouping(tmp_path):
    conn, mark = _seed(tmp_path)
    X, y, split_ts, meta = dataset_v2.build_v2(conn, STATS)
    assert X.shape == (13, len(dataset_v2.V2_FEATURE_NAMES))
    assert set(y) == {1}
    assert set(split_ts) == {mark + 900}          # one market → one split key
    assert meta[0] == ("M1", mark + 60)

def test_anchored_feature_values(tmp_path):
    conn, mark = _seed(tmp_path)
    X, y, split_ts, meta = dataset_v2.build_v2(conn, STATS)
    names = dataset_v2.V2_FEATURE_NAMES
    i5 = [m for m, (_, ts) in enumerate(meta) if ts == mark + 5 * 60][0]
    row = dict(zip(names, X[i5]))
    assert abs(row["minutes_left"] - 10.0) < 1e-9
    assert abs(row["market_mid"] - 0.50) < 1e-9
    # price at minute 5: close = 100*exp((65-60)*2/1e4) → delta ≈ +10 bps
    assert abs(row["delta_bps"] - 10.0) < 0.01
    assert row["baseline_p"] > 0.5               # above strike → baseline favors YES

def test_leakage_features_use_only_past(tmp_path):
    conn, mark = _seed(tmp_path)
    # corrupt FUTURE btc candles; features for minute 5 must not change
    X1, *_ = dataset_v2.build_v2(conn, STATS)
    conn.execute("UPDATE candles SET close = 999 WHERE ts > ?", (mark + 5 * 60,))
    conn.commit()
    X2, _, _, meta = dataset_v2.build_v2(conn, STATS)
    i5 = [m for m, (_, ts) in enumerate(meta) if ts == mark + 5 * 60][0]
    assert np.allclose(X1[i5], X2[i5])
```

- [ ] **Step 2: Verify failure**, **Step 3: Implement** `dataset_v2.py`:

```python
import datetime as dt
import math
import numpy as np
from . import features, movestats, store

V2_FEATURE_NAMES = features.FEATURE_NAMES + ["delta_bps", "minutes_left",
                                             "market_mid", "baseline_p"]

def build_v2(conn, stats: dict, price_source="binance", minute_lo=1, minute_hi=13):
    X, y, split_ts, meta = [], [], [], []
    markets = conn.execute(
        """SELECT ticker, close_ts, strike, result FROM kalshi_markets
           WHERE result IN ('yes','no') AND strike IS NOT NULL
           ORDER BY close_ts""").fetchall()
    for mkt in markets:
        open_ts = mkt["close_ts"] - 900
        cndls = {r["ts"]: r for r in conn.execute(
            "SELECT * FROM kalshi_candles WHERE ticker=?", (mkt["ticker"],))}
        for m in range(minute_lo, minute_hi + 1):
            ts = open_ts + m * 60
            c = cndls.get(ts)
            if c is None or c["yes_bid"] is None or c["yes_ask"] is None:
                continue
            closes = store.recent_closes(conn, price_source, ts, 61)
            f = features.build_features(closes) if len(closes) == 61 else None
            if f is None or closes[-1][0] != ts:
                continue
            px = closes[-1][1]
            if px <= 0 or mkt["strike"] <= 0:
                continue
            delta = 1e4 * math.log(px / mkt["strike"])
            mins_left = (mkt["close_ts"] - ts) / 60
            hour = dt.datetime.fromtimestamp(ts, dt.UTC).hour
            f2 = dict(f)
            f2["delta_bps"] = delta
            f2["minutes_left"] = mins_left
            f2["market_mid"] = (c["yes_bid"] + c["yes_ask"]) / 200
            f2["baseline_p"] = movestats.baseline_prob(stats, hour, -delta, mins_left)
            X.append([f2[k] for k in V2_FEATURE_NAMES])
            y.append(1 if mkt["result"] == "yes" else 0)
            split_ts.append(mkt["close_ts"])
            meta.append((mkt["ticker"], ts))
    return np.array(X), np.array(y), np.array(split_ts), meta
```

**Step 4: Verify pass** (full suite). **Step 5: Commit** — `git commit -m "feat(v2): per-minute market-anchored dataset builder"`

---

### Task 5: V2 training CLI + real training

**Files:**
- Modify: `src/btc_edge/model.py` (feature-name override), `src/btc_edge/cli.py` (`train-v2`)
- Test: `tests/test_model_v2.py`

**Interfaces:**
- Consumes: `model.train/load` (v1), `dataset_v2.build_v2`, `V2_FEATURE_NAMES`.
- Produces: `model.train(X, y, ts, out_dir, feature_names=F.FEATURE_NAMES)` gains the keyword (default keeps v1 behavior; meta.json stores whichever list is passed). `Model.predict_p_up` already reads names from meta — unchanged. CLI `train-v2 [--out DIR]` (default `cfg.models_v2_dir`): loads move stats, builds v2 dataset, trains with `feature_names=V2_FEATURE_NAMES`. Since `split_ts` is market close_ts, v1 `walk_forward_splits` groups whole markets automatically. Walk-forward params for the short history: call `walk_forward_splits(ts, train_days=30, val_days=7)` for v2 via a `train(..., train_days=540, val_days=30)` passthrough (add kwargs, defaults preserve v1).

- [ ] **Step 1: Failing test** — `tests/test_model_v2.py`:

```python
import numpy as np
from btc_edge import model
from btc_edge.dataset_v2 import V2_FEATURE_NAMES

def test_train_with_custom_feature_names_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    n = len(V2_FEATURE_NAMES)
    X = rng.normal(size=(600, n))
    y = (X[:, n - 2] + rng.normal(0, .5, 600) > 0).astype(int)  # market_mid-ish signal
    ts = np.repeat(np.arange(50), 12) * 900 + 1_700_000_000     # grouped fake markets
    model.train(X, y, ts, str(tmp_path / "m"), feature_names=V2_FEATURE_NAMES,
                train_days=0, val_days=0)   # falls back to 80/20
    m = model.load(str(tmp_path / "m"))
    p = m.predict_p_up(dict(zip(V2_FEATURE_NAMES, X[-1])))
    assert 0.01 <= p <= 0.99
```

- [ ] **Step 2: Verify failure**, **Step 3: Implement** (thread `feature_names`, `train_days`, `val_days` kwargs through `model.train`; `train_days<=0` → force the 80/20 fallback; meta.json writes the passed names). **Step 4: Verify pass** (full v1+v2 suite — v1 train test must still pass unchanged).

- [ ] **Step 5: Real training run.** `uv run btc-edge train-v2` (uses `models/move_stats.json`; dataset ≈ 80K samples; expect a few minutes, FOREGROUND). Report per-fold Brier vs base AND vs the market_mid column itself (add a printed line in the CLI: Brier of `market_mid` as forecast on each val fold — the anchored model must beat ITS OWN INPUT to be worth anything). Honest reporting; a model that can't beat market_mid is a reportable result, not a bug.

- [ ] **Step 6: Commit** — `git commit -m "feat(v2): anchored model training with custom features and market-mid baseline"`

---

### Task 6: Quoter (pure logic)

**Files:**
- Create: `src/btc_edge/quoter.py`
- Modify: `src/btc_edge/decision.py` (public `size_for`)
- Test: `tests/test_quoter.py`

**Interfaces:**
- Consumes: `store.Quote`, `Config`, `decision._size`.
- Produces:
  - `decision.size_for(p_win: float, price_cents: int, cfg, fee1_cents: int = 0) -> int` — public, fee-parameterized sizing (maker callers pass the default 0; taker paths keep using the internal `_size`, which prices in the taker fee):
    ```python
    def size_for(p_win, price_cents, cfg, fee1_cents: int = 0) -> int:
        if price_cents + fee1_cents <= 0:  # degenerate cost never sizes a trade (v1 _size pattern)
            return 0
        n = (kelly_contracts(p_win, price_cents, fee1_cents, cfg.bankroll_cents,
                             cfg.kelly_fraction) if cfg.kelly_sizing else cfg.flat_contracts)
        cap = int(cfg.max_bankroll_pct * cfg.bankroll_cents) // max(1, price_cents + fee1_cents)
        return max(0, min(n, cfg.max_contracts, cap))
    ```
  - `quoter.RestingOrder` frozen dataclass: `id:int|None, ticker:str, side:str, price_cents:int, contracts:int`.
  - `quoter.QuoteAction` frozen dataclass: `op:str` ("place"|"cancel"), `side:str=""`, `price_cents:int=0`, `contracts:int=0`, `order_id:int|None=None`.
  - `quoter.desired_price(p_win_cents: float, best_bid: int, margin: float) -> int|None` — max willing = `int(p_win_cents - margin)`; improve to `best_bid+1` if `best_bid+1 <= min(willing, 99)`; else join `best_bid` if `1 <= best_bid <= willing`; else None (also None when willing < 1). Empty side (`best_bid==0`) → place at min(willing, 99) if ≥1? NO — empty side means no bid to join; place at 1? Rule: when `best_bid == 0`, place at `min(willing, 99)` only if `willing >= 1` (we set the market).
  - `quoter.desired_orders(p_hat: float, quote: Quote, open_orders: list[RestingOrder], has_position: bool, cfg) -> list[QuoteAction]`:
    - `has_position` → cancel every open order, no placements.
    - YES side: `desired_price(p_hat*100, quote.yes_bid, cfg.maker_margin_cents)`, size `size_for(p_hat, price, cfg)`; NO side: `desired_price((1-p_hat)*100, quote.no_bid, ...)`, size `size_for(1-p_hat, price, cfg)`.
    - Per side: if an open order already matches (price AND contracts) → no action; else cancel it (if any) and place the new one (skip place when price None or size 0).

- [ ] **Step 1: Failing tests** — `tests/test_quoter.py`:

```python
import dataclasses
from btc_edge.config import Config
from btc_edge.quoter import RestingOrder, desired_orders, desired_price
from btc_edge.store import Quote

CFG = Config()  # margin 2.0, kelly on, bankroll $1000
Q = Quote("M", 0, yes_bid=47, yes_ask=48, no_bid=52, no_ask=53)

def test_desired_price_rules():
    assert desired_price(55.0, 47, 2.0) == 48   # improve: 48 <= 53 willing
    assert desired_price(50.0, 47, 2.0) == 48   # willing 48, improve exactly
    assert desired_price(49.0, 47, 2.0) == 47   # improve 48 > 47 willing → join
    assert desired_price(46.0, 47, 2.0) is None # book above willingness
    assert desired_price(55.0, 0, 2.0) == 53    # empty side → set at willing
    assert desired_price(2.5, 0, 2.0) is None   # willing < 1
    assert desired_price(150.0, 99, 2.0) == 99  # cap at 99

def test_place_both_sides_when_flat_and_wide_value():
    # p̂=0.55: YES willing 53 → improve to 48; NO willing (45−2)=43 < no_bid 52 → None
    acts = desired_orders(0.55, Q, [], False, CFG)
    assert [a.op for a in acts] == ["place"]
    a = acts[0]
    assert (a.side, a.price_cents) == ("yes", 48) and a.contracts > 0

def test_keep_matching_order_noop():
    from btc_edge.decision import size_for
    n = size_for(0.55, 48, CFG)
    existing = [RestingOrder(7, "M", "yes", 48, n)]
    assert desired_orders(0.55, Q, existing, False, CFG) == []

def test_replace_on_price_drift():
    existing = [RestingOrder(7, "M", "yes", 44, 10)]
    acts = desired_orders(0.55, Q, existing, False, CFG)
    assert [a.op for a in acts] == ["cancel", "place"]
    assert acts[0].order_id == 7 and acts[1].price_cents == 48

def test_position_cancels_everything():
    existing = [RestingOrder(7, "M", "yes", 48, 10), RestingOrder(8, "M", "no", 40, 5)]
    acts = desired_orders(0.55, Q, existing, True, CFG)
    assert sorted(a.order_id for a in acts) == [7, 8]
    assert {a.op for a in acts} == {"cancel"}
```

- [ ] **Step 2: Verify failure**, **Step 3: Implement** exactly per the Interfaces block (module ~60 lines; `size_for` added to decision.py as `def size_for(p_win, price_cents, cfg): return _size(p_win, price_cents, cfg)`). **Step 4: Verify pass.** **Step 5: Commit** — `git commit -m "feat(v2): pure quoting engine with margin/join/improve rules"`

---

### Task 7: Fill engines (prints + candles)

**Files:**
- Create: `src/btc_edge/fills.py`
- Test: `tests/test_fills.py`

**Interfaces:**
- Consumes: `quoter.RestingOrder`; print rows (`sqlite3.Row` or any mapping with `ts, yes_price, count, taker_side`); candle fields.
- Produces:
  - `fills.print_fill(order: RestingOrder, prints: list, already_filled: int) -> int` — contracts newly filled. BUY-YES resting at p: counts prints with `taker_side == "no"` (aggressor sold YES into bids) and `yes_price <= p`. BUY-NO resting at q: prints with `taker_side == "yes"` and `yes_price >= 100 - q`. Sum print counts, cap at `order.contracts - already_filled`. Prints with `taker_side` None/other are ignored (pessimistic). **The taker_side semantics were confirmed in Task 2 Step 5 — read that report; if it recorded the opposite meaning, invert here and in these tests.**
  - `fills.candle_fill(order: RestingOrder, yes_low: int|None, yes_high: int|None, volume: int, fraction: float) -> int` — BUY-YES at p fills when `yes_low is not None and yes_low <= p`; BUY-NO at q fills when `yes_high is not None and yes_high >= 100 - q`; size = `min(order.contracts, max(1, int(volume * fraction)))` when triggered, else 0.

- [ ] **Step 1: Failing tests** — `tests/test_fills.py`:

```python
from btc_edge.fills import candle_fill, print_fill
from btc_edge.quoter import RestingOrder

Y = RestingOrder(1, "M", "yes", 47, 10)
N = RestingOrder(2, "M", "no", 40, 8)   # buys NO at 40 ⇔ yes trades ≥ 60 fill it

def _p(price, count, taker):
    return {"ts": 0, "yes_price": price, "count": count, "taker_side": taker}

def test_print_fill_yes_side():
    prints = [_p(47, 4, "no"), _p(46, 3, "no"), _p(48, 9, "no"), _p(47, 5, "yes")]
    # eligible: 4+3 (≤47, seller-taker); 48 too high; taker "yes" is buy-side flow
    assert print_fill(Y, prints, 0) == 7

def test_print_fill_no_side_and_cap():
    prints = [_p(60, 5, "yes"), _p(61, 9, "yes"), _p(59, 7, "yes")]
    # eligible: 5+9 (yes_price ≥ 60); cap at contracts 8
    assert print_fill(N, prints, 0) == 8
    assert print_fill(N, prints, 6) == 2   # partial-fill remainder

def test_print_fill_ignores_unknown_taker():
    assert print_fill(Y, [_p(40, 5, None)], 0) == 0

def test_candle_fill_rules():
    assert candle_fill(Y, 46, 58, 200, 0.10) == 10   # low ≤ 47 → min(10, 20)
    assert candle_fill(Y, 48, 58, 200, 0.10) == 0    # low above bid
    assert candle_fill(Y, 46, 58, 5, 0.10) == 1      # max(1, 0) floor
    assert candle_fill(N, 46, 61, 200, 0.10) == 8    # high ≥ 60, cap contracts
    assert candle_fill(N, 46, 59, 200, 0.10) == 0
    assert candle_fill(Y, None, None, 200, 0.10) == 0
```

- [ ] **Step 2: Verify failure**, **Step 3: Implement** (~35 lines, exactly the rules above), **Step 4: Verify pass**, **Step 5: Commit** — `git commit -m "feat(v2): pessimistic print- and candle-based fill engines"`

---

### Task 8: Scheduler quote loop + collector upgrade

**Files:**
- Modify: `src/btc_edge/scheduler.py`, `src/btc_edge/broker.py` (fill→trade helper)
- Test: `tests/test_scheduler_v2.py`

**Interfaces:**
- Consumes: everything above. `Deps` gains fields `model_v2: object = None`, `quote_now: object = None` (unused placeholder removed — DO NOT add; keep Deps minimal: only `model_v2`).
- Produces:
  - `broker.apply_paper_fill(conn, order_row, add_contracts, ts) -> int` — records the fill: `store.record_order_fill`, then `store.insert_trade(prediction_id=order.prediction_id, ticker, mode="paper", side, contracts=add_contracts, price_cents=order.price_cents, fee_cents=0, ts)`; returns trade id.
  - `scheduler.quote_iteration(deps, market: dict, now_ts: int) -> None` — one loop body (sync, never raises; same hardening pattern as `process_mark`):
    1. `quote = deps.kc.get_quote(ticker)`; `store.insert_quote`.
    2. Poll prints: `last = state "prints_ts:{ticker}"` (default mark_ts); `out = deps.kc.get_trades(ticker, min_ts=last)`; parse+`insert_trade_prints`; `set_state` to max print ts.
    3. Fills first (against pre-existing orders): for each open order, `fills.print_fill(order, store.prints_since(conn, ticker, order["placed_ts"])... ` — careful: prints must be AFTER placement AND not double-counted across iterations. Rule: pass `already_filled=order["filled_contracts"]` and compute eligible prints since `placed_ts`; `print_fill` returns TOTAL eligible minus nothing... **Make it stateless-correct:** `newly = max(0, min(eligible_total, order.contracts) - order.filled_contracts)` where `eligible_total` = capped sum over prints since placed_ts. Implement exactly this in `print_fill(order, prints, already_filled)` (Task 7's signature already matches). On `newly > 0`: `broker.apply_paper_fill`; if order fully filled → cancel the sibling side's orders (one position per market).
    4. If any trade row exists for ticker (position) → cancel all open orders for ticker, return.
    5. Features at last completed minute `t0 = now_ts // 60 * 60` (closes ending `t0`; if `closes[-1][0] != t0` fall back to `t0-60`; if still stale → return, no prediction row spam): build v2 feature dict (same fields as dataset_v2, delta vs market's `floor_strike`), `p_hat = deps.model_v2.predict_p_up(f2)`.
    6. Taker fallback: `d = decision.decide(p_hat, quote, cfg, risk)` — if `d.action != "skip"` and no position: insert prediction row (`decided=d.action, reason="taker_fallback"`), `deps.broker.execute(...)`, cancel open orders, return.
    7. Maker: `acts = quoter.desired_orders(p_hat, quote, open_orders_as_RestingOrders, has_position=False, cfg)`; for each action: cancel → `store.cancel_paper_order`; place → insert prediction row (`decided=f"rest_{side}", reason=""`, p_up=p_hat, baseline/typical/strike as in v1 run_cycle) then `store.insert_paper_order(prediction_id=pid, ...)`.
  - `scheduler._quote_loop(deps)` — async: every `cfg.quote_loop_seconds`: `mark = next_mark(now) - 900` (current interval's open); if `mark + quote_window_start_s <= now <= mark + quote_window_end_s` and `cfg.execution == "maker"`: find active market (close_ts == mark+900) via `get_markets(status="open")` (cache per interval in a local var); run `quote_iteration`. Wire into `run_daemon`'s gather. Load `model_v2` from `cfg.models_v2_dir` when `execution=="maker"` (hard error if missing).
  - Startup hygiene: in `run_daemon`, before starting loops: `conn.execute("UPDATE paper_orders SET status='cancelled', closed_ts=? WHERE status='open'", (now,))` (spec: paper orders are beliefs, not commitments).
  - v1 `run_cycle` change: after finding the market, if any trade row exists for that ticker → `_skip(..., "position_exists")`.

- [ ] **Step 1: Failing tests** — `tests/test_scheduler_v2.py` (build on v1's fake pattern):

```python
import math
from btc_edge import scheduler, store
from btc_edge.config import Config
from btc_edge.broker import PaperBroker

MARK = 1783868400

class KC:
    def __init__(self):
        self.trades = []
        self.quote = store.Quote("M1", MARK + 90, 47, 48, 52, 53, 200, 150)
    def get_quote(self, t): return self.quote
    def get_trades(self, t, min_ts=None, cursor=None, limit=100):
        return {"trades": self.trades, "cursor": ""}
    def get_markets(self, **kw):
        return {"markets": [{"ticker": "M1", "close_time": MARK + 900,
                             "floor_strike": 100.0}]}

class M2:
    version = "v2test"; train_end_ts = 0
    def __init__(self, p): self.p = p
    def predict_p_up(self, f): return self.p

def _deps(tmp_path, p_hat):
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("coinbase", MARK - 3600 + i * 60, 100, 100, 100,
                         100 * math.exp(i / 2e4), 1) for i in range(70)]
    store.insert_candles(conn, rows)
    stats = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
             "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
    kc = KC()
    market = kc.get_markets()["markets"][0]
    deps = scheduler.Deps(conn=conn, cfg=Config(), kc=kc, model=M2(p_hat),
                          stats=stats, broker=PaperBroker(conn),
                          kraken_close=lambda: (0, 0.0), now=lambda: MARK + 90,
                          model_v2=M2(p_hat))
    return deps, market, conn

def test_iteration_places_resting_order(tmp_path):
    # p̂=0.51: taker EV = 51-48-2 = 1¢ < min_ev 2¢ → fallback does NOT fire;
    # maker willing = int(51-2)=49 → improve bid 47 → rest yes @48.
    deps, market, conn = _deps(tmp_path, 0.51)
    scheduler.quote_iteration(deps, market, MARK + 90)
    orders = store.open_paper_orders(conn, "M1")
    assert len(orders) == 1
    assert (orders[0]["side"], orders[0]["price_cents"]) == ("yes", 48)
    # kelly size at maker cost 48, fee 0: f*≈0.0577 → 1443¢ stake → 30 contracts
    assert orders[0]["contracts"] == 30
    assert conn.execute("SELECT decided FROM predictions").fetchone()["decided"] == "rest_yes"

def test_iteration_taker_fallback_fires_on_big_edge(tmp_path):
    # p̂=0.55: taker EV = 55-48-2 = 5¢ ≥ 2¢ → take immediately, no resting order.
    deps, market, conn = _deps(tmp_path, 0.55)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert store.open_paper_orders(conn, "M1") == []
    t = conn.execute("SELECT * FROM trades").fetchone()
    assert t is not None and t["fee_cents"] > 0   # taker path pays the fee

def test_iteration_fill_creates_zero_fee_trade_and_cancels(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.51)
    scheduler.quote_iteration(deps, market, MARK + 90)
    oid = store.open_paper_orders(conn, "M1")[0]["id"]
    deps.kc.trades = [{"trade_id": "t1", "ticker": "M1",
                       "created_time": MARK + 100, "yes_price": "0.47",
                       "count": "60", "taker_side": "no"}]
    scheduler.quote_iteration(deps, market, MARK + 120)
    trades = conn.execute("SELECT * FROM trades").fetchall()
    assert len(trades) == 1 and trades[0]["fee_cents"] == 0
    assert trades[0]["price_cents"] == 48 and trades[0]["side"] == "yes"
    assert trades[0]["contracts"] == 30   # full fill (60 eligible ≥ 30 resting)
    # position now exists → all orders closed
    assert store.open_paper_orders(conn, "M1") == []

def test_iteration_never_raises(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.55)
    conn.close()
    scheduler.quote_iteration(deps, market, MARK + 90)   # must not raise

def test_run_cycle_skips_when_position_exists(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.60)
    pid = store.insert_prediction(conn, mark_ts=MARK, ticker="M1", p_up=.6,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_yes", reason="")
    store.insert_trade(conn, prediction_id=pid, ticker="M1", mode="paper",
        side="yes", contracts=1, price_cents=50, fee_cents=0, ts=MARK)
    scheduler.run_cycle(deps, MARK)
    last = conn.execute("SELECT decided, reason FROM predictions ORDER BY id DESC").fetchone()
    assert (last["decided"], last["reason"]) == ("skip", "position_exists")
```

(Note: `test_iteration_fill...` fills at price 48 because the resting order was placed at 48; the print at 47 with taker_side "no" is at-or-below it. 60 eligible prints > order size → full fill.)

- [ ] **Step 2: Verify failure**, **Step 3: Implement** per the Interfaces block. `Deps` gains `model_v2: object = None` as its LAST field. `quote_iteration` wraps its whole body in try/except log (never raises). **Step 4: Verify pass — full suite; v1 scheduler tests must pass with the extended Deps (defaulted field keeps old constructors valid).**

- [ ] **Step 5: Commit** — `git commit -m "feat(v2): quote loop, print polling, paper maker fills in daemon"` (do NOT restart the daemon yet — Task 10 deploys).

---

### Task 9: Maker replay + GO/NO-GO CHECKPOINT

**Files:**
- Create: `src/btc_edge/replay_v2.py`
- Modify: `src/btc_edge/cli.py` (`replay-v2 [--models-dir]`)
- Test: `tests/test_replay_v2.py`

**Interfaces:**
- Consumes: `quoter.desired_orders`, `fills.candle_fill`, `dataset_v2`-style feature assembly, `model.load`, `replay.ReplayResult` (reused, plus new fields).
- Produces: `replay_v2.run_maker_replay(conn, model, stats, cfg, price_source="binance") -> ReplayResult` — extend `ReplayResult` with `orders_placed:int=0, orders_filled:int=0, unfilled_counterfactual_cents:int=0` (P&L the unfilled orders WOULD have earned — adverse-selection measure). Per settled market with `close_ts > model.train_end_ts + 900`:
  - Walk minutes m=1..13. At minute m: build v2 features (same rules as dataset_v2 — skip minute if no candle/closes); p̂; virtual orders via `desired_orders` (has_position = filled already); **fills evaluate against minute m+1's candle** (`candle_fill` with its yes_low/yes_high/volume) — orders never fill on the candle that priced them.
  - First fill wins (one position per market); zero fees; settle at result like v1 replay; Brier accounting on all evaluated markets (p̂ at minute 1 vs outcome; market yes-mid at minute 1 vs outcome).
  - **Replay is maker-only by design** (no taker fallback): the fallback's taker trades are v1-style entries already measured by v1's replay; mixing them here would blur what the maker strategy itself earns. Documented in README by Task 10.
  - Unfilled orders at interval end: counterfactual pnl per order = (100−price)·contracts if side would have won else −price·contracts; accumulate into `unfilled_counterfactual_cents`.

- [ ] **Step 1: Failing tests** — `tests/test_replay_v2.py`:

```python
import math
from btc_edge import replay_v2, store
from btc_edge.config import Config

STATS = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
         "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
MARK = 1783868400

class M2:
    version = "vstub"; train_end_ts = 0
    def __init__(self, p): self.p = p
    def predict_p_up(self, f): return self.p

def _seed(tmp_path, result="yes", low2=46, high2=58):
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("binance", MARK - 3600 + i * 60, 100, 100, 100,
                         100.0, 1) for i in range(80)]
    store.insert_candles(conn, rows)
    store.upsert_kalshi_market(conn, ticker="M1", series="S", open_ts=MARK,
        close_ts=MARK + 900, strike=100.0, result=result, raw_json="{}")
    cnd = []
    for m in range(1, 14):
        lo, hi = (low2, high2) if m == 2 else (50, 50)
        cnd.append(("M1", MARK + m * 60, 47, 48, 50, 200, lo, hi))
    store.insert_kalshi_candles(conn, cnd)
    return conn

def test_maker_replay_fill_and_win(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=46)
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config())
    # minute1: p̂=.55 → rest yes @48 (improve on bid 47). minute2 candle low 46 ≤ 48 → fill
    # size: kelly p=.55 @48, fee1=0 → cost 48, b=52/48; f*=(.55*b-.45)/b=.55-.45*48/52
    #      = .13462; stake=.13462*.25*100000=3365.4; //48 = 70; cap 5%: 5000//48=104 → 70
    # fill qty min(70, max(1, 200*.10)=20) = 20 filled, partial
    assert r.orders_placed >= 1 and r.orders_filled == 1
    assert r.trades == 1 and r.wins == 1
    # pnl = 20*100 - 20*48 - 0 = 1040
    assert r.pnl_cents == 1040
    assert r.brier_model is not None and r.brier_market is not None

def test_maker_replay_no_fill_counterfactual(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=49, high2=51)  # low never reaches 48
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config())
    assert r.trades == 0 and r.orders_filled == 0
    assert r.unfilled_counterfactual_cents > 0  # yes would have won → missed profit

def test_maker_replay_leak_boundary(tmp_path):
    conn = _seed(tmp_path)
    m = M2(0.55); m.train_end_ts = MARK  # close_ts == train_end+900 → excluded
    r = replay_v2.run_maker_replay(conn, m, STATS, Config())
    assert r.trades == 0 and r.orders_placed == 0
```

(Partial-fill note: 20 of 70 fill; position exists → quoting stops; remaining 50 count as cancelled, not counterfactual — only orders with zero fills at interval end enter the counterfactual.)

- [ ] **Step 2: Verify failure**, **Step 3: Implement** (~120 lines; reuse feature assembly by importing a small helper from `dataset_v2`: extract `sample_features(conn, stats, mkt_row, minute_ts, price_source) -> dict|None` refactored out of `build_v2` so replay and dataset share it — refactor `build_v2` to call it; keep its tests green). **Step 4: Verify pass — full suite.**

- [ ] **Step 5: CHECKPOINT (real run — this is the go/no-go).**
  1. `uv run btc-edge replay-v2 --models-dir models/v2` (FOREGROUND; a few minutes).
  2. Record: trades, fill rate (orders_filled/orders_placed), P&L, monthly P&L, Brier model vs market, unfilled counterfactual.
  3. **Spec criteria: proceed to Task 10 only if replay P&L > 0 AND brier_model < brier_market.** Report the numbers and the verdict to the controller in your final message REGARDLESS of outcome, and STOP after committing if criteria fail (controller decides whether to continue, adjust, or halt).

- [ ] **Step 6: Commit** — `git commit -m "feat(v2): maker replay with counterfactual fill-quality metrics"`

---

### Task 10: Fill-quality report, gate wiring, deploy + smoke

**Files:**
- Modify: `src/btc_edge/report.py`, `src/btc_edge/cli.py` (`gate --v2`, report additions), `README.md`
- Test: `tests/test_report_v2.py`

**Interfaces:**
- Consumes: `paper_orders` table, `replay_v2.run_maker_replay`, v1 `evaluate_gate` (unchanged logic — it consumes any ReplayResult).
- Produces:
  - `report.fill_quality(conn) -> dict`: `{"placed": n, "filled": n, "cancelled": n, "open": n, "fill_rate": float|None, "filled_pnl_cents": int (settled maker trades), "avg_fill_vs_mid_cents": float|None}` where avg_fill_vs_mid compares each filled order's price to the quote-table mid nearest its fill time (positive = we paid below mid = good). Rendered as a section in `report.render`.
  - CLI `gate --v2`: Track A via `run_maker_replay` with `models/v2` model; Track B `paper_summary` unchanged. CLI `report` prints fill-quality section when paper_orders is non-empty.
  - README: V2 section — strategy summary, new commands (`train-v2`, `replay-v2`, `gate --v2`), fill-quality interpretation, updated Current status with the checkpoint verdict from Task 9.

- [ ] **Step 1: Failing tests** — `tests/test_report_v2.py`:

```python
from btc_edge import report, store

def test_fill_quality_counts(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    a = store.insert_paper_order(conn, prediction_id=1, ticker="M", side="yes",
                                 price_cents=47, contracts=10, placed_ts=100)
    store.record_order_fill(conn, a, 10, 130)
    b = store.insert_paper_order(conn, prediction_id=1, ticker="M", side="no",
                                 price_cents=40, contracts=5, placed_ts=100)
    store.cancel_paper_order(conn, b, 140)
    store.insert_paper_order(conn, prediction_id=1, ticker="M", side="yes",
                             price_cents=45, contracts=5, placed_ts=150)
    fq = report.fill_quality(conn)
    assert (fq["placed"], fq["filled"], fq["cancelled"], fq["open"]) == (3, 1, 1, 1)
    assert abs(fq["fill_rate"] - 1 / 3) < 1e-9

def test_render_includes_fill_section_when_present(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    store.insert_paper_order(conn, prediction_id=1, ticker="M", side="yes",
                             price_cents=47, contracts=10, placed_ts=100)
    s = report.paper_summary(conn)
    s["fill_quality"] = report.fill_quality(conn)
    assert "fill" in report.render(s).lower()
```

- [ ] **Step 2: Verify failure**, **Step 3: Implement** (`fill_quality` via simple aggregates; `render` appends the section when `summary.get("fill_quality")`; `paper_summary` unchanged — CLI composes). **Step 4: Verify pass — full suite.**

- [ ] **Step 5: Deploy + smoke.** Merge-ready state only if Task 9 checkpoint said GO (otherwise this task runs in report-only form: commit code, update README with the no-go verdict, do NOT enable maker in the deployed config — set `execution = "taker"` in config.toml and note why). If GO: keep `execution = "maker"`, `launchctl kickstart -k gui/$(id -u)/com.jackleh.btc-edge`, watch `logs/daemon.err` through one full interval: expect quote-loop lines, ≥1 `rest_yes`/`rest_no` prediction row or a clean no-quote rationale, snapshots in `quotes` with qty columns, prints rows if any traded. Report evidence (SQL rows + log lines).

- [ ] **Step 6: Commit** — `git commit -m "feat(v2): fill-quality reporting, v2 gate wiring, deploy"`

---

## Post-plan self-review (done at write time)

- **Spec coverage:** anchored model (T4/T5), quoter+margins+taker fallback (T6, T8 step 6), print-based paper fills (T2/T7/T8), candle low/high + replay fills (T3/T7/T9), snapshots+sizes (T1/T2/T8), checkpoint (T9 step 5), gate/fill-quality/README (T10), one-position rule (T8 incl. run_cycle change), startup order cancel (T8), config additions (T1), out-of-scope items untouched.
- **Type consistency:** `Quote` 8 fields (T1) consumed by T2/T6/T8; `RestingOrder`/`QuoteAction` (T6) consumed by T7/T8/T9; `print_fill(order, prints, already_filled)` signature identical in T7 def and T8 usage; `ReplayResult` extension fields named identically in T9/T10; `V2_FEATURE_NAMES` order fixed in T4, stored via `feature_names` kwarg in T5, rebuilt in T8/T9 through the shared `sample_features` helper (T9 refactor keeps single source).
- **Honesty guards:** fills never same-candle (T9), never without prints (T8), counterfactual measured (T9), checkpoint reports regardless of outcome and halts on failure pending controller decision.
- **Known simplification (deliberate):** Brier in maker replay scored at minute 1 per market (one probability per market, comparable to v1); per-minute Brier is future work.
