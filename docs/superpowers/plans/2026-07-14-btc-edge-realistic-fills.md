# Realistic-Fill Replay + Gate Restructure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the replay's candle-touch fill fantasy (99.8% fill rate) with real trade-print fills using the live paper engine's own semantics, then make realistic-fill ROI the gate's primary Track A criterion with traded-subset Brier as the supporting anti-luck filter.

**Architecture:** Backfill historical prints into the existing `trade_prints` table (cursor pagination, idempotent). `run_maker_replay` gains `fill_mode="prints"` reusing `fills.print_fill` (extended with a backward-compatible `participation` kwarg). `ReplayResult` gains traded-subset Brier fields; `evaluate_gate` Track A restructured. Replay/gate only — zero daemon/live risk surface.

**Tech Stack:** unchanged. No new dependencies.

## Global Constraints

- Spec: `docs/superpowers/specs/2026-07-14-btc-edge-realistic-fills-design.md`. Branch `build/realistic-fills` (Task 1 creates from main, HEAD bd53cd7). Baseline 270 tests green every task.
- Canonical suite: `uv run pytest` from repo root; test claims REQUIRE a pasted same-run output tail. Test imports: `from helpers import FakeKC` style (tests/ dir on sys.path), never `from tests.*`.
- Zero live/daemon surface: no file under src/ that the daemon's live path executes may change behavior for mode=paper or mode=live daemons (fills.print_fill's default participation=1.0 keeps live paper byte-identical; replay/gate/CLI/backfill changes are offline-only). The prod daemon keeps running; never open data/btc_edge.db from tests (tmp only). Real runs in Task 4 are read-heavy + prints-insert only; use prod creds read-only endpoints (`/markets/trades` is public market data).
- Prices integer cents; timestamps epoch seconds; prints table columns (trade_id, ticker, ts, yes_price, count, taker_side); taker_side = outcome the aggressor BOUGHT ("no" fills our resting YES bids; "yes" fills our resting NO bids).
- No methodology mixing: in prints mode, markets without prints are SKIPPED (counted `no_prints`), never candle-filled.
- Honest reporting: whatever the realistic numbers say, they ship. No tuning against the replay.
- Commits end with the trailer `Co-Authored-By: Claude Fable 5 <noreply@anthropic.com>`. Disclose all deviations.

---

### Task 1: Historical trade-print backfill

**Files:**
- Modify: `src/btc_edge/backfill.py`, `src/btc_edge/cli.py`
- Test: `tests/test_backfill_prints.py` (new)

**Interfaces:**
- Consumes: `KalshiClient.get_trades(ticker, min_ts=None, cursor=None, limit=100) -> {"trades": [...], "cursor": ...}`; `kalshi.parse_print(t) -> (trade_id, ticker, ts, yes_price_cents, count, taker_side)`; `store.insert_trade_prints(conn, rows) -> int` (OR IGNORE); `backfill._with_retry`.
- Produces: `backfill.backfill_prints_history(kc, conn, series: str, max_pages_per_market: int = 200) -> tuple[int, int, int]` — `(markets_with_prints, prints_inserted, markets_no_prints)`. Iterates settled markets (`kalshi_markets WHERE result IN ('yes','no') ORDER BY close_ts`); SKIPS any market that already has ≥1 trade_prints row (idempotent top-up); paginates get_trades via cursor until empty cursor or page cap; inserts parsed prints; a market yielding zero prints after pagination counts in `markets_no_prints` (retention gap — re-attempted next run, accepted pattern); `PRAGMA wal_checkpoint(TRUNCATE)` at the end. CLI: `backfill-prints` subcommand printing the three counts.

- [ ] **Step 1: Failing tests** — `tests/test_backfill_prints.py`:

```python
from btc_edge import backfill, store

class PrintsKC:
    def __init__(self):
        self.calls = []
        # two pages for M1, none for M2 (retention gap)
        self.pages = {
            ("M1", None): {"trades": [
                {"trade_id": "t1", "ticker": "M1", "created_time": 1000,
                 "yes_price_dollars": "0.47", "count_fp": "5", "taker_side": "no"}],
                "cursor": "c1"},
            ("M1", "c1"): {"trades": [
                {"trade_id": "t2", "ticker": "M1", "created_time": 1060,
                 "yes_price_dollars": "0.48", "count_fp": "3", "taker_side": "yes"}],
                "cursor": ""},
            ("M2", None): {"trades": [], "cursor": ""},
        }
    def get_trades(self, ticker, min_ts=None, cursor=None, limit=100):
        self.calls.append((ticker, cursor))
        return self.pages[(ticker, cursor)]

def _seed(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    for tk, close in (("M1", 2000), ("M2", 3000)):
        store.upsert_kalshi_market(conn, ticker=tk, series="S", open_ts=close - 900,
            close_ts=close, strike=100.0, result="yes", raw_json="{}")
    return conn

def test_backfill_paginates_parses_and_counts(tmp_path):
    conn = _seed(tmp_path)
    done, inserted, empty = backfill.backfill_prints_history(PrintsKC(), conn, "S")
    assert (done, inserted, empty) == (1, 2, 1)
    rows = conn.execute("SELECT trade_id, yes_price, count, taker_side "
                        "FROM trade_prints ORDER BY ts").fetchall()
    assert [(r["trade_id"], r["yes_price"], r["count"], r["taker_side"]) for r in rows] \
        == [("t1", 47, 5, "no"), ("t2", 48, 3, "yes")]

def test_backfill_idempotent_skips_markets_with_prints(tmp_path):
    conn = _seed(tmp_path)
    kc = PrintsKC()
    backfill.backfill_prints_history(kc, conn, "S")
    calls_before = len(kc.calls)
    done2, inserted2, _ = backfill.backfill_prints_history(kc, conn, "S")
    assert inserted2 == 0
    # M1 skipped without any API call; only M2 (still empty) re-attempted
    assert [c for c in kc.calls[calls_before:] if c[0] == "M1"] == []
```

- [ ] **Step 2: verify failure** (`uv run pytest tests/test_backfill_prints.py -v`) → **Step 3: implement**:

```python
def backfill_prints_history(kc, conn, series: str,
                            max_pages_per_market: int = 200) -> tuple[int, int, int]:
    """Backfill real trade prints for every settled market (idempotent).

    Markets that already have >=1 print row are skipped without an API call;
    markets the API returns zero prints for (retention gap) are counted and
    re-attempted on the next run -- same accepted pattern as the candle
    refresh's zero-volume tickers.
    """
    markets_done = prints_inserted = markets_empty = 0
    rows = conn.execute(
        "SELECT ticker FROM kalshi_markets WHERE result IN ('yes','no') "
        "ORDER BY close_ts").fetchall()
    for r in rows:
        ticker = r["ticker"]
        if conn.execute("SELECT 1 FROM trade_prints WHERE ticker=? LIMIT 1",
                        (ticker,)).fetchone():
            continue
        inserted_here = 0
        cursor = None
        for _ in range(max_pages_per_market):
            page = _with_retry(kc.get_trades, ticker, cursor=cursor)
            parsed = [kalshi_parse_print(t) for t in page.get("trades", [])]
            if parsed:
                inserted_here += store.insert_trade_prints(conn, parsed)
            cursor = page.get("cursor") or None
            if not cursor:
                break
        if inserted_here:
            markets_done += 1
            prints_inserted += inserted_here
        else:
            markets_empty += 1
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return markets_done, prints_inserted, markets_empty
```

(Import: `from .kalshi import parse_print as kalshi_parse_print` at module top — backfill.py already imports store.) CLI: `backfill-prints` subcommand → `load_config()`, `store.connect(cfg.db_path)`, `kalshi.from_config(cfg)`, print the three counts.

- [ ] **Step 4: full suite green (pasted tail)** → **Step 5: commit** `feat(replay): historical trade-print backfill`.

---

### Task 2: Print-based replay fills + participation knob

**Files:**
- Modify: `src/btc_edge/fills.py`, `src/btc_edge/replay_v2.py`, `src/btc_edge/config.py`, `src/btc_edge/cli.py`
- Test: `tests/test_fills.py` (extend), `tests/test_replay_v2.py` (extend)

**Interfaces:**
- Consumes: `fills.print_fill(order, prints, already_filled)`; `store.prints_since(conn, ticker, after_ts)` (strictly >, ts ascending); `run_maker_replay`'s existing minute walk (orders placed at minute_ts m, candle fills evaluated against minute m+1, fill boundary candle_ts <= close_ts - 120).
- Produces:
  - `fills.print_fill(order, prints, already_filled, participation: float = 1.0)` — participation scales the ELIGIBLE printed volume before the contracts cap: `scaled = int(eligible_total * participation)`; `newly = max(0, min(scaled, order.contracts) - already_filled)`. Default 1.0 = byte-identical to today (live paper unchanged).
  - `Config.replay_print_participation: float = 0.5` (+ config.toml comment).
  - `run_maker_replay(conn, model, stats, cfg, price_source="binance", collect=None, fill_mode: str = "prints")` — `"candles"` preserves today's behavior exactly. `"prints"`: per minute step, a resting order placed at minute_ts fills from prints in `(minute_ts, min(next_minute_ts, close_ts - 120)]` for our-side aggressors at-or-through our price (print_fill semantics, participation=cfg.replay_print_participation); an order surviving reprice keeps accumulating across steps via `already_filled` (prints window per step = that step's interval, so no double count); markets with ZERO prints rows → `skipped["no_prints"] += 1`, market not evaluated (no Brier, no trades — no methodology mixing). `ReplayResult` gains `fill_mode: str = ""` (set on every run).
  - CLI `replay-v2` gains `--fill-mode prints|candles` (default prints) and `--participation FLOAT` (default cfg value).

- [ ] **Step 1: Failing tests** — extend `tests/test_fills.py`:

```python
def test_print_fill_participation_scales_eligible_before_cap():
    prints = [_p(47, 10, "no"), _p(46, 10, "no")]   # eligible 20
    assert print_fill(Y, prints, 0) == 10                      # cap by contracts (10)
    assert print_fill(Y, prints, 0, participation=0.5) == 10   # 20*0.5=10 -> 10
    assert print_fill(Y, prints, 0, participation=0.25) == 5   # 20*0.25=5
    assert print_fill(Y, prints, 3, participation=0.25) == 2   # 5-3
    assert print_fill(Y, prints, 0, participation=0.0) == 0
```

Extend `tests/test_replay_v2.py` (reuse the `_seed`/`STATS`/`M2` fixtures; the seeded market's minute-1 quote is 47/48 so the stub p=0.55 rests yes@48×70-kelly → capped 20 in candle mode):

```python
def _seed_prints(conn, mark, rows):
    # rows: (trade_id, ts, yes_price, count, taker_side)
    store.insert_trade_prints(conn, [(tid, "M1", ts, yp, c, side)
                                     for tid, ts, yp, c, side in rows])

def test_prints_mode_fills_only_from_real_prints(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=1)   # candle low would fill everything
    # prints: 30 contracts of yes-seller flow at 48 in minute 1->2 window
    _seed_prints(conn, 1783868400, [("p1", 1783868400 + 90, 48, 30, "no")])
    cfg = Config()   # replay_print_participation default 0.5
    r = replay_v2.run_maker_replay(conn, StubModel(0.55), STATS, cfg,
                                   fill_mode="prints")
    assert r.fill_mode == "prints"
    assert r.trades == 1 and r.orders_filled == 1
    # kelly size 70 rests; eligible 30 * 0.5 = 15 filled (partial), NOT candle 20
    t_contracts = 15
    assert r.pnl_cents == t_contracts * (100 - 48)   # yes won, fee 0

def test_prints_mode_skips_marketless_prints(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=1)   # NO prints seeded
    r = replay_v2.run_maker_replay(conn, StubModel(0.55), STATS, Config(),
                                   fill_mode="prints")
    assert r.trades == 0
    assert r.skipped.get("no_prints") == 1
    assert r.brier_model is None                    # not evaluated at all

def test_candles_mode_unchanged(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=46)
    r = replay_v2.run_maker_replay(conn, StubModel(0.55), STATS, Config(),
                                   fill_mode="candles")
    assert r.fill_mode == "candles"
    assert r.pnl_cents == 1040                      # the long-standing hand-computed case
```

(Adjust the exact hand-math in test 1 during implementation if the seeded quote/kelly numbers differ — derive and hard-code the true expected values, never approx.)

- [ ] **Step 2: verify failure** → **Step 3: implement** (fills: 3-line change; replay_v2: prints branch in the fill-evaluation step — fetch each market's prints ONCE (`SELECT * FROM trade_prints WHERE ticker=? ORDER BY ts`), pre-check emptiness for the `no_prints` skip, then per step filter the in-window slice and call `print_fill(order, window, already_filled, participation)`; config field + toml comment; CLI flags). **Step 4: full suite green (pasted tail)** → **Step 5: commit** `feat(replay): print-based fills with participation knob`.

---

### Task 3: Traded-subset Brier + gate restructure

**Files:**
- Modify: `src/btc_edge/replay_v2.py` (ReplayResult fields + accounting), `src/btc_edge/report.py` (evaluate_gate), `src/btc_edge/cli.py` (gate --v2 → prints mode)
- Test: `tests/test_replay_v2.py`, `tests/test_report_v2.py` (extend)

**Interfaces:**
- Produces:
  - `ReplayResult` gains: `brier_traded_model: float | None = None`, `brier_traded_price: float | None = None`, `n_traded: int = 0`. Accounting: over EXECUTED replay trades only — `p_side = p̂ if side=="yes" else 1-p̂`; outcome = 1.0 if that side won; model term `(p_side - won)²`; price term `(entry_price_cents/100 - won)²` (entry price is our side's own fill price — already the market's probability of our side at entry). Averaged over n_traded.
  - `report.evaluate_gate(paper, replay_result)` Track A becomes: `a_span_ok` (unchanged ≥90d), `a_pnl_ok` (unchanged, now realistic by virtue of prints mode), `a_brier_ok` = `brier_traded_model < brier_traded_price` (None-safe: fails with reason "track A: no traded-subset brier (0 trades)" when n_traded==0). Reasons text updated. `track_a_strong` unchanged (all monthly buckets positive). Track B untouched.
  - CLI `gate --v2` calls `run_maker_replay(..., fill_mode="prints")`.

- [ ] **Step 1: Failing tests** — extend `tests/test_replay_v2.py` (in the prints-mode win fixture, add):

```python
    # traded-subset brier: one trade, side yes won, p̂=0.55 entry 48
    assert r.n_traded == 1
    assert abs(r.brier_traded_model - (0.55 - 1.0) ** 2) < 1e-9
    assert abs(r.brier_traded_price - (0.48 - 1.0) ** 2) < 1e-9
```

Extend `tests/test_report_v2.py`:

```python
def test_gate_track_a_uses_traded_subset_brier():
    from btc_edge import report
    from btc_edge.replay_v2 import ReplayResult
    r = ReplayResult()
    r.pnl_cents = 1000
    r.first_close_ts, r.last_close_ts = 0, 91 * 86400
    r.monthly_pnl = {"2026-05": 500, "2026-06": 500}
    r.n_traded, r.brier_traded_model, r.brier_traded_price = 200, 0.20, 0.22
    r.brier_model, r.brier_market = 0.30, 0.20   # all-quoted WORSE: must not matter now
    g = report.evaluate_gate(_paper(days=15, settled=310), r)
    assert g["track_a_pass"] is True

def test_gate_track_a_fails_without_trades():
    from btc_edge import report
    from btc_edge.replay_v2 import ReplayResult
    r = ReplayResult()
    r.pnl_cents = 1000
    r.first_close_ts, r.last_close_ts = 0, 91 * 86400
    g = report.evaluate_gate(_paper(), r)
    assert g["track_a_pass"] is False
    assert any("traded-subset" in s for s in g["reasons"])
```

(`_paper` helper exists in that file; reuse it.)

- [ ] **Step 2: verify failure** → **Step 3: implement** → **Step 4: full suite green (pasted tail)** → **Step 5: commit** `feat(gate): realistic-fill ROI primary, traded-subset brier supporting`.

---

### Task 4: Real runs + docs (the honest numbers)

**Files:**
- Modify: `README.md`, `config.toml` (comments)

- [ ] **Step 1:** Full suite green at branch tip (pasted tail).
- [ ] **Step 2: Real print backfill.** `source ~/.kalshi/btc-edge.env && uv run btc-edge backfill-prints` — FOREGROUND; ~6,400 markets, paginated; if a pass nears ~9 min, rerun (idempotent) until counts stabilize. WAL note: this writes to the live DB while the daemon runs — prints inserts are small rows (nothing like the candle-refresh incident) and the function checkpoints at the end, but monitor `ls -la data/*.wal` between passes and pause/resume the daemon per the README ops note if WAL exceeds ~100MB (disclose what happened either way). Report counts + retention floor (`SELECT MIN(ts) FROM trade_prints`).
- [ ] **Step 3: The honest replay runs.** With the gate model (`--models-dir models/gate`):
  1. `replay-v2 --fill-mode candles` (the old fantasy, for the side-by-side)
  2. `replay-v2 --fill-mode prints --participation 1.0`
  3. `--participation 0.5` (the default/headline)
  4. `--participation 0.25`
  5. `uv run btc-edge gate --v2` (prints mode, new criteria) — expected verdict printed honestly.
  Record for each: trades, fill rate, P&L, monthly, traded-subset Briers, no_prints skip count. Predictions logged in advance (from the spec discussion): fill rate should collapse from 99.8%; if it doesn't, flag it as a fill-model bug, not a win.
- [ ] **Step 4: Docs.** README: replace the Track A description + the simulator/replay caveat blocks' "candle-fill optimism" framing with the new prints-mode reality (keep the historical note that the V2 checkpoint numbers were candle-mode); document `backfill-prints`, `--fill-mode`, `--participation`, the participation rationale (queue position unknowable → claim ≤50%, sensitivity shown); update the gate section (realistic ROI primary + traded-subset Brier supporting, with the anti-luck rationale). config.toml: comment for `replay_print_participation`.
- [ ] **Step 5:** Full suite once more (pasted tail) → commit `feat(replay): realistic-fill runs and gate docs` → report with ALL numbers, side-by-side table, and the checked predictions.

---

## Post-plan self-review (at write time)

- Spec coverage: backfill+idempotency+retention counting (T1), print_fill participation + prints mode + no-mixing skip + config knob + CLI flags (T2), traded-subset Brier + gate restructure + gate --v2 wiring (T3), sensitivity runs + side-by-side + docs + honest report (T4).
- Type consistency: `print_fill(..., participation=1.0)` default keeps live paper identical (its only production caller passes no kwarg); `fill_mode` threading matches between replay_v2/CLI/gate; ReplayResult field names identical across T2/T3/T4 consumers; `_p`/`Y` fixtures exist in test_fills.py from V2 T7.
- Honesty guards: no-mixing skip; predictions pre-registered; candles mode preserved for comparison; participation sensitivity mandatory in the report.
