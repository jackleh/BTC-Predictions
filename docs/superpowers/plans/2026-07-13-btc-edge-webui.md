# BTC-Edge Web UI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Localhost Flask UI: Live Signal page (buy yes/no at what %, Kelly sizing from a bankroll), Results & Audit page (records + MLB-style client-side simulator over a precomputed ledger), per the approved spec.

**Architecture:** `webapp.py` Flask app factory + `templates/`; JSON endpoints back both pages; ledger exporter reuses `replay_v2` (extended to optionally collect per-trade records); all DB access read-only; Kelly math delegated to `decision.kelly_contracts`/`size_for` — never reimplemented server-side.

**Tech Stack:** Flask (new dep), existing stack. Dark mono aesthetic borrowed from MLB-Predictions. Charts: hand-rolled canvas/SVG, single-series line per dataviz skill (thin 2px line, hover crosshair+tooltip, no legend for one series, text in ink tokens).

## Global Constraints

- Spec: `docs/superpowers/specs/2026-07-13-btc-edge-webui-design.md`. Branch `build/webui`, worktree `/Users/jackleh/.btc-edge-worktrees/webui` — ALL work happens there (`cd` there; never touch ~/BTC-Edge main tree).
- Suite must stay green (base: 115 tests at branch point). Run `uv run pytest` from the WORKTREE.
- Web app is read-only: `connect_ro` everywhere; no writes, no order placement, no daemon interaction. Binds 127.0.0.1.
- Kelly (binding, from spec): cost = price + fee (fee 0 maker / `taker_fee_cents(1, price)` taker); b=(100−cost)/cost; f★=(p·b−(1−p))/b; stake_cents = max(0,f★)·fraction·bankroll_cents; contracts = stake_cents // cost, capped by cfg.max_contracts. Server endpoints call `decision` functions.
- Staleness: newest quote-loop prediction older than 2×cfg.quote_loop_seconds OR not for the currently-open interval → `stale: true`, no signal.
- Tests use tmp DBs seeded via `store` (never data/btc_edge.db). The ONE real-DB step is Task 6's manual smoke (read-only).
- Commits end with the trailer `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`. Disclose all deviations.

---

### Task 1: Flask scaffold, connect_ro, `web` CLI

**Files:**
- Modify: `pyproject.toml` (add flask via `uv add flask`), `src/btc_edge/store.py` (+connect_ro), `src/btc_edge/cli.py` (+`web` subcommand)
- Create: `src/btc_edge/webapp.py`, `templates/base.html`, `templates/signal.html`, `templates/results.html` (skeletons)
- Test: `tests/test_webapp.py`

**Interfaces:**
- Produces: `store.connect_ro(db_path:str) -> sqlite3.Connection` — `sqlite3.connect(f"file:{path}?mode=ro", uri=True)`, row_factory=Row, raises `FileNotFoundError(db_path)` if the file doesn't exist (check first — sqlite's ro-mode error is cryptic). NO schema DDL, NO pragmas.
  `webapp.create_app(cfg) -> Flask` — app with `app.config["BTC_CFG"] = cfg`; routes `/` and `/results` render skeleton templates; per-request ro connection via helper `_db()` (flask.g cached). CLI: `web --port 8080` → `create_app(load_config()).run(host="127.0.0.1", port=args.port)`.
- Template `base.html`: dark surface (#111214), ink (#e8e8e6)/muted (#9a9a94) text tokens, mono font, `.panel` card style, nav between the two pages — self-contained CSS, no CDN.

- [ ] **Step 1: Failing tests** — `tests/test_webapp.py`:

```python
import pytest
from btc_edge import store, webapp
from btc_edge.config import Config

def _app(tmp_path):
    db = str(tmp_path / "t.db")
    store.connect(db).close()          # create schema with a WRITABLE connect
    import dataclasses
    cfg = dataclasses.replace(Config(), db_path=db)
    app = webapp.create_app(cfg)
    app.testing = True
    return app

def test_pages_render(tmp_path):
    c = _app(tmp_path).test_client()
    assert c.get("/").status_code == 200
    assert b"BTC-Edge" in c.get("/").data
    assert c.get("/results").status_code == 200

def test_connect_ro_rejects_missing_and_writes(tmp_path):
    with pytest.raises(FileNotFoundError):
        store.connect_ro(str(tmp_path / "missing.db"))
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    ro = store.connect_ro(db)
    import sqlite3
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("INSERT INTO gaps VALUES(1, 1)")
```

- [ ] **Step 2: verify failure** → **Step 3: implement** → **Step 4: full suite green** → **Step 5: commit** `feat(web): flask scaffold, read-only db access, web CLI`.

---

### Task 2: `/api/signal` + Live Signal page

**Files:**
- Modify: `src/btc_edge/webapp.py`, `templates/signal.html`
- Test: `tests/test_webapp_signal.py`

**Interfaces:**
- Produces: `GET /api/signal?bankroll=1000&fraction=0.25&flat=50` → JSON:
  ```json
  {"stale": false, "age_s": 12, "ticker": "...", "strike": 118250.5,
   "minutes_left": 9.4, "p_hat": 0.478, "market_mid": 0.505,
   "quote": {"yes_bid":47,"yes_ask":48,"no_bid":52,"no_ask":53,"yes_bid_qty":250,"no_bid_qty":90},
   "signal": {"action": "buy_no", "reason": "model 47.8% vs market 50.5%"},
   "sizing": {"taker": {"side":"no","price":53,"fee":2,"contracts":N,"cost_cents":M,"capped_by":null},
              "maker": {"side":"no","price":52,"contracts":N2,"cost_cents":M2,"capped_by":null},
              "flat": {"contracts": F}},
   "gate": {"passed": false, "mode": "paper"}}
  ```
  Data assembly (read-only SQL): newest `predictions` row where `decided IN ('rest_yes','rest_no','buy_yes','buy_no') OR reason IN ('maker_mode_no_exec','no_edge')` ordered by id DESC (that row's p_up + ticker + mark_ts); newest `quotes` row for that ticker (age from its ts). Staleness per Global Constraints. Signal rule: side = yes if p̂>market_mid else no; action = buy_side when |p̂−market_mid|·100 ≥ cfg.min_ev_cents rendered against the RELEVANT cost (edge_taker = p_side·100 − ask_side − fee; edge_maker = p_side·100 − (bid_side+1 clipped ≤99)); action "no_trade" when both edges < cfg.min_ev_cents... use maker edge for the action decision (consistent with deployed strategy), report both edges. Sizing via `decision.kelly_contracts(p_side, price, fee, bankroll_cents, fraction)` capped by cfg.max_contracts (report `capped_by: "max_contracts"` when the cap binds); maker price = min(bid_side+1, 99) (improve, mirroring quoter), taker price = ask_side.
- signal.html: renders the JSON client-side (fetch + 30s setInterval), bankroll/fraction inputs persisted to localStorage, STALE banner, both entry modes side by side, gate status footer ("PAPER MODE — live gate not passed").

- [ ] **Step 1: Failing tests** — seed tmp DB: a kalshi market row (close_ts = now+540), a fresh quote row (ts=now−10, 47/48/52/53 with qtys), a predictions row (mark_ts = interval open, p_up=0.478, decided='rest_no', created_ts=now−10 — note: assemble mark_ts/interval consistency so staleness passes with now mocked via a `now_fn` hook on create_app for tests: `create_app(cfg, now_fn=lambda: FIXED_NOW)`). Assertions:
  - fresh case: fixture p_up=0.40 → p_no=0.60; maker no price=min(no_bid 52+1, 99)=53; edge_maker = 60−53 = 7 ≥ min_ev 2 → stale=false, p_hat=0.40, signal.action=="buy_no".
  - kelly hand-math: bankroll=$1000, fraction=0.25, maker no @53 fee0: b=47/53, f★=(0.60·(47/53)−0.40)/(47/53)=0.60−0.40·53/47=0.14894; stake=0.14894·0.25·100000=3723¢; //53=70; min(70, 100)=70 → sizing.maker.contracts==70.
  - taker: price 53+? ask_no=53 fee=taker_fee_cents(1,53)=2 → cost 55, b=45/55, f★=0.6−0.4·55/45=0.11111; stake 2777¢ //55=50 → contracts 50.
  - stale case: predictions row aged now−120 (>2×30) → stale=true, no signal key.
  - flat: flat=50 (dollars) → flat.contracts = 5000//53 = 94 → min(94, max_contracts 100) = 94.
- [ ] **Steps 2-5**: fail → implement → suite green → commit `feat(web): live signal endpoint and page with kelly sizing`.

---

### Task 3: Ledger exporter + `/api/ledger`

**Files:**
- Modify: `src/btc_edge/replay_v2.py` (optional per-trade collection), `src/btc_edge/cli.py` (+`export-ledger`), `src/btc_edge/webapp.py`
- Test: `tests/test_ledger.py`

**Interfaces:**
- Produces: `run_maker_replay(..., collect: list|None = None)` — when a list is passed, appends per FILL: `{"ts": fill_minute_ts, "ticker":..., "minute": m, "side":..., "price_cents":..., "contracts":..., "p_hat": round(p̂,4), "market_mid": round(mid,4), "result":..., "won": bool}` (existing behavior/results byte-identical when collect is None — existing replay tests untouched and green).
  CLI `export-ledger [--out models/ledger.json]`: runs both legs (binance then coinbase) with the models/v2 model exactly like Task 9's checkpoint runs, concatenates records sorted by ts with `"leg"` field, writes `{"generated_ts":..., "model_version":..., "records":[...]}`.
  `GET /api/ledger` → that file's JSON (404 with `{"error":"ledger not generated"}` if missing).
- [ ] **Step 1: failing tests**: reuse the Task 9 replay fixture pattern (one seeded market, StubModel(0.55)) → collect list gets exactly 1 record with hand-checked fields (price 48, contracts 20, won true, minute 2 fill ts). Ledger endpoint: write a tiny ledger file into tmp models dir wired via cfg → GET returns it; missing → 404.
- [ ] **Steps 2-5**: fail → implement → suite green (incl. untouched test_replay_v2) → commit `feat(web): per-trade ledger export and endpoint`.

---

### Task 4: Results page — records section

**Files:**
- Modify: `src/btc_edge/webapp.py`, `templates/results.html`
- Test: `tests/test_webapp_results.py`

**Interfaces:**
- Produces: `GET /api/records` → JSON composing EXISTING report functions (no forked math): `paper_summary(conn)`, `fill_quality(conn)`, `minute_brier(conn)`, plus calibration buckets over settled paper trades (reuse `model.calibration_table(y, p)` on side-adjusted p from the same join `paper_summary` uses — expose a small `report.paper_calibration(conn, bins=10)` helper), and gate flags from config. results.html renders: summary stat tiles, fill-quality block, minute-Brier table, calibration table (model% vs actual% per bucket, n), daily P&L rows. Server-side rendering acceptable (Jinja) with the JSON endpoint for tests.
- [ ] **Step 1: failing tests**: seed 2 settled paper trades (the Task 14-v1 Brier fixture: YES-win p=0.6@52, NO-loss p=0.3@54) → /api/records returns pnl_cents=-8, settled=2, brier_model=0.325, brier_market=0.261; calibration buckets sum n=2; empty DB → zeros/nulls without error.
- [ ] **Steps 2-5** → commit `feat(web): results records section from report functions`.

---

### Task 5: Simulator — `/api/simulate` mirror + client page + equity chart

**Files:**
- Modify: `src/btc_edge/webapp.py`, `templates/results.html` (+inline JS)
- Test: `tests/test_webapp_simulate.py`

**Interfaces:**
- Produces: `simulate(records, bankroll_cents, kelly, fraction, flat_cents, fees) -> dict` (pure, in webapp.py): sequential over records — per record: fee = 0 if fees=="maker" else `taker_fee_cents(1, price_cents)`; cost=price+fee; p = record p_hat side-adjusted (p_hat if side=="yes" else 1−p_hat); contracts = kelly ? `decision.kelly_contracts(p, price_cents, fee, running_bankroll_cents, fraction)` : flat_cents//cost; skip record if contracts<1; pnl = contracts·(100−cost) if won else −contracts·cost; running bankroll += pnl (floor 0 → stop, "busted": true). Returns `{"final_bankroll_cents", "roi", "max_drawdown_pct", "hit_rate", "n_trades", "busted", "equity": [[ts, bankroll_cents], ...]}` (equity downsampled to ≤500 points, always keeping first/last).
  `GET /api/simulate?bankroll=1000&kelly=1&fraction=0.25&flat=50&fees=maker` → runs it over the ledger file.
  Client JS: SAME algorithm line-parallel in `results.html` (comment banner in both marking them mirrors); controls (bankroll, kelly toggle, fraction, flat, fees mode) with localStorage persistence; recompute on input; stat tiles + equity-curve chart.
  **Chart spec (dataviz):** single-series line, 2px, one mid-blue (#5B8DEF) on the dark panel surface; recessive dotted horizontal gridlines in rgba(255,255,255,.08); no legend (title "Equity curve — simulated bankroll"); axis labels in muted ink; hover crosshair + tooltip showing date + bankroll (12px mono, panel-styled, follows pointer, hit target = full plot width per x-position); final value direct-labeled at line end; canvas redraw on resize; drawdown NOT shaded (YAGNI).
- [ ] **Step 1: failing tests** (server mirror only — JS kept parallel by review): 3-record fixture, hand-computed: bankroll $100, kelly ¼, maker: r1 (yes,48,p̂.55,won): kelly_contracts(0.55,48,0,10000,0.25)= f★.134615→stake 336¢→7 contracts→pnl 7·52=+364; bank 10364; r2 (no,53,p̂.40→p_no .60,lost): kelly_contracts(0.60,53,0,10364,.25): f★=0.14894→stake 385.9→7 contracts→pnl −371; bank 9993; r3 flat mode check separately: flat=$5 (500¢)//cost. Assert final bankroll, hit_rate 0.5, n_trades 2 for the kelly case; assert taker mode changes r1 cost to 50 (fee 2). Downsample: 1200 synthetic records → equity length ≤500, first/last preserved. Busted: bankroll $1 → busted true.
- [ ] **Steps 2-5** → commit `feat(web): simulator endpoint, client repricing, equity chart`.

---

### Task 6: Polish, README, manual smoke (read-only)

**Files:**
- Modify: `README.md` (Web UI section: commands, pages, honesty caveats), templates as needed.

- [ ] **Step 1:** README section: `uv add`ed flask note, `uv run btc-edge export-ledger`, `uv run btc-edge web --port 8080`, what each page shows, the candle-fill-optimism caveat verbatim near the simulator docs.
- [ ] **Step 2:** Full suite green.
- [ ] **Step 3: Manual smoke (worktree, read-only against the REAL db).** A long-lived server can't run foreground within tool timeouts, so smoke via the Flask test client against real data instead — no server process needed:
  1. `cd /Users/jackleh/.btc-edge-worktrees/webui && uv run btc-edge export-ledger` (real two-leg run, foreground, few minutes).
  2. `uv run python -c "from btc_edge import webapp, config; app=webapp.create_app(config.load_config()); c=app.test_client(); r=c.get('/api/signal?bankroll=1000&fraction=0.25&flat=50'); print(r.status_code); print(r.get_json())"` — prints the LIVE signal payload from the real read-only DB.
  3. Same pattern for `/api/records` and `/api/simulate?bankroll=1000&kelly=1&fraction=0.25&fees=maker` with the real exported ledger.
  Report the real outputs (signal freshness/stale flag, records numbers, simulate result for $1000 ¼-Kelly maker).
- [ ] **Step 4:** Commit `feat(web): readme and smoke` + report.

---

## Post-plan self-review (at write time)

- Spec coverage: signal+Kelly+bankroll (T2), historical simulation vs record w/ compounding bankroll Kelly (T3+T5), audit records (T4), read-only guarantees (T1), MLB-pattern client repricing + server mirror (T5), stale handling (T2), missing-ledger CTA (T3/T4 render path), chart per dataviz (T5).
- Type consistency: ledger record keys identical in T3 producer, T5 consumer, tests; `connect_ro` used by all endpoints; sizing fields shared between /api/signal and /api/simulate semantics.
- Deliberate simplifications: JS/server parity enforced by review + shared fixtures rather than a JS runtime; no auth (localhost); calibration reuses model.calibration_table.
