# Multi-model competition harness: N models trading the same markets, live, non-destructively

**Date:** 2026-07-20
**Status:** approved (user, 2026-07-20 — decisions captured below)
**Scope:** Spec 1 of 2. This spec builds ONLY the competition harness.
Generating genuinely different candidate models that clear a backtest bar is
Spec 2 (separate brainstorm + plan). The starter challengers here reuse the
incumbent model under different knobs — no training — which exercises the full
pipeline end to end.

## What it is

A way to run several **challenger** models alongside the deployed incumbent, all
trading the same KXBTC15M markets at the same time, off the same real quotes and
fills, as a live paper competition — so we can compare trading policies faster
without disturbing the incumbent's record.

One daemon, one DB file. The apples-to-apples comparison (identical quotes,
timing, and simulated fills for every model) comes from a single process scoring
all models each tick. Non-destructiveness comes from the incumbent's code and
tables being **provably untouched**: every challenger artifact is additive, and
challenger writes land only in new `challenger_*` tables.

### Decisions (user, 2026-07-20)

- **Isolation:** one daemon, shared DB file (richest comparison), NOT separate
  daemons/DBs per model.
- **Incumbent wall:** separate `challenger_*` tables. The incumbent keeps
  writing `predictions` / `trades` / `paper_orders` byte-for-byte; challenger
  code never touches them.
- **What varies per challenger:** a full bundle — `models_dir` + strategy knob
  overrides (edge threshold, sizing, price bands, shrink-via-dir). The same
  model may appear under different policies.
- **Winning:** a leaderboard plus a deliberate, human-run `promote` command.
  Nothing swaps automatically. The winning bar is the existing gate's bar.
- **Promote knobs:** `promote` auto-applies the whitelisted knobs to
  `config.toml` and prints the non-whitelisted ones for manual entry.
- **Starter proof:** two challengers reusing `models/v2` under two different
  knob sets is sufficient for this spec.

## Non-destructiveness guarantees (the contract)

Every one of these is a testable invariant, not an aspiration:

1. **No schema mutation of incumbent tables.** Only `CREATE TABLE IF NOT
   EXISTS challenger_*`. No `ALTER` on `predictions` / `trades` /
   `paper_orders`.
2. **No challenger write to incumbent tables.** Challenger writes go through a
   `ChallengerBook` that only knows the `challenger_*` tables. Enforced by a
   row-count test (section: Testing).
3. **Incumbent code paths unedited.** `quote_iteration`, `run_cycle`,
   `report`, `gate`, `broker.reconcile`, `risk_state_from_db` keep their exact
   current SQL. New behavior is new functions, not edits to these.
4. **Additive, hardened quote-loop step.** The quote loop gains one step AFTER
   the incumbent tick: iterate challengers. It is wrapped per-challenger in the
   daemon's standard try/except, so a challenger failure is logged and dropped
   and can never affect the incumbent tick.
5. **Incumbent invariance test.** One quote tick with challengers enabled
   produces byte-identical incumbent rows to the same tick with them disabled
   (section: Testing). This is the load-bearing test.

## Challenger definition: `challengers.toml`

Challengers live in a new top-level `challengers.toml`, loaded independently so
`config.py`'s frozen `Config` and its `load_config` are untouched.

```toml
[[challenger]]
name = "tight-edge"
models_dir = "models/v2"                # reuse incumbent model for the proof
enabled = true
knobs = { maker_margin_cents = 4.0, kelly_sizing = false, flat_contracts = 5 }

[[challenger]]
name = "wide-band"
models_dir = "models/v2"
enabled = true
knobs = { high_price_cents = 70, high_price_extra_margin_cents = 3.0 }
```

- `name` → a stable slug used as `model_id` throughout the `challenger_*`
  tables and on the leaderboard.
- `models_dir` → loaded via `model.load(models_dir)` (v2-style maker model).
  Shrink-on/off/aggressive is expressed by pointing at dirs with/without a
  `shrink.json`, not a knob.
- `knobs` → a dict validated against `Config`'s field names and types (reuse
  the same "unknown/mistyped key raises" discipline `load_config` and
  `update_config_file` already enforce). A challenger's **effective config** is
  `dataclasses.replace(incumbent_cfg, **knobs)`, so every existing
  decision/quoter/fills code path runs unchanged under the challenger's knobs.
- Loader lives in a new `challengers.py`: `load_challengers(path, base_cfg) ->
  list[Challenger]`, where `Challenger` is a small frozen dataclass
  `(name, models_dir, cfg, enabled)`. Missing file → empty list (harness simply
  inactive; incumbent daemon behaves exactly as today).

Validation rules (fail loudly at daemon start, never mid-tick):
- duplicate `name` → error.
- `name` not a safe slug (`[a-z0-9-]+`) → error (it becomes a `model_id` and a
  path component in backups).
- `models_dir` missing its `model.json` → error.
- knob key not a `Config` field, or wrong type → error.

## Data model (new tables only)

```sql
-- Registry snapshot of the bundles currently competing (written at daemon
-- start from challengers.toml; the leaderboard/promote read it).
CREATE TABLE IF NOT EXISTS challenger_models(
  model_id TEXT PRIMARY KEY,
  models_dir TEXT NOT NULL,
  knobs_json JSON NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1,
  created_ts INTEGER NOT NULL);

-- Column-for-column mirrors of the incumbent trio, plus model_id.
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
  placed_ts INTEGER NOT NULL, closed_ts INTEGER, on_book INTEGER NOT NULL DEFAULT 1);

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
```

`prediction_id` in the challenger order/trade tables references
`challenger_predictions.id` (a challenger's own prediction row), never the
incumbent `predictions` table.

## Execution: shared inputs, isolated books

The quote loop already, per tick per active market: fetches the quote once,
persists it, and polls prints into the shared `trade_prints` table. Challengers
**read** those same shared inputs — observed market data, not incumbent-private
state — so every model sees identical quotes and identical fill opportunities.
That shared input is exactly what makes the competition apples-to-apples.

New pieces:

- **`ChallengerBook(conn, model_id)`** — the same method surface the maker path
  needs, bound to the `challenger_*` tables filtered by `model_id`:
  `open_orders(ticker)`, `insert_prediction(...)`, `insert_order(...)`,
  `cancel_order(id)`, `record_fill(order_row, add_contracts, ts)` (→ inserts a
  `challenger_trades` row), `has_position(ticker)`. It is the ONLY thing that
  writes challenger tables.

- **`run_maker_book(book, model, cfg, stats, market, quote, prints, now_ts)`** —
  holds the maker logic, mirroring the *paper* branch of `quote_iteration`, and
  reuses the already-pure helpers: `features.build_features`,
  `model.predict_p_up`, `movestats.*`, `quoter.desired_orders`,
  `fills.print_fill`. It:
  1. simulates fills for this book's resting orders against the shared `prints`
     (via `fills.print_fill` → `book.record_fill`), with the one-position
     sibling-cancel scoped to this book;
  2. applies this book's risk/halt state (per-`model_id`, see below);
  3. runs the position check against this book's trades (`book.has_position`);
  4. honors `quote_start_minute`;
  5. computes `desired_orders` and applies place/cancel to this book's orders,
     recording a `challenger_predictions` row per placement/heartbeat exactly as
     the incumbent records a `predictions` row.

- **Features built once per tick.** The quote loop computes
  `features.build_features(closes)` once and passes the result to the incumbent
  path AND every book, so each extra challenger costs one model prediction, one
  quoter diff, one fill simulation, and a few writes — negligible at the 2–3
  challengers this starts with.

**The incumbent is NOT rerouted through `run_maker_book`.** It keeps its own
untouched `quote_iteration`. This intentionally mirrors ~40 lines of maker
orchestration rather than sharing them, because guarantee #3 (incumbent code
unedited) is worth more than the deduplication. If a future refactor unifies
them, the incumbent-invariance test guards it.

**Wiring** happens in `_quote_tick`, which today calls `quote_iteration` inside
the quote window (`quote_window_start_s..quote_window_end_s`) and
`_cleanup_window_end` after it. Challenger books need BOTH, or their orders leak
open past window end exactly as the incumbent's would have:

- **Inside the window**, after `quote_iteration(deps, state.cached_market,
  now_ts)` returns, loop over `deps.challengers` and call `run_maker_book(book,
  ...)` for each.
- **Past window end**, after `_cleanup_window_end(...)`, call a challenger
  window-end cleanup for each book — one final fill-sim against the shared
  prints, then cancel every still-open `challenger_orders` row for the book —
  mirroring `_cleanup_window_end`'s paper branch.

Each challenger call is wrapped in its own try/except that logs and continues,
so one challenger's failure never affects the incumbent or its siblings.
Challengers only participate in the **maker** path (the incumbent's v1
`run_cycle` taker diagnostic never executes in maker mode, so challengers need
no v1 path).

## Settlement, risk, bankroll — per challenger

- **Settlement.** The mark loop's reconcile step already resolves each ticker's
  result once via `result_of` (and persists it). Add
  `settle_challenger_trades(conn, result_of)`: same win/PnL arithmetic as
  `broker.reconcile`, applied to open `challenger_trades` grouped by
  `model_id`, using the same shared `result_of` — no extra Kalshi calls. Wire it
  into the reconcile step right after the incumbent settlement, in its own
  try/except.

- **Risk & bankroll.** Each challenger carries its own effective `cfg` (its own
  `bankroll_cents`, `max_daily_loss_cents`, `max_consecutive_losses`, sizing
  knobs) and its own ledger. Add `challenger_risk_state(conn, model_id,
  day_start_ts, killswitch_path)` mirroring `risk_state_from_db` against
  `challenger_trades` filtered by `model_id` (mode is irrelevant — challengers
  are always paper). Challengers reproduce the incumbent paper off-book
  continuation semantics (a money-halt flips open orders `on_book=0` and keeps
  quoting for the model record), so a challenger's model record never stops.
  The operator killswitch halts every book, same as today.

## `btc-edge leaderboard`

Reads the incumbent trio AND each challenger's tables and prints a ranked table.
Reuse `report.py`'s aggregation, parameterized over a table set (incumbent →
`predictions`/`trades`; challenger → `challenger_*` filtered by `model_id`):

```
btc-edge leaderboard
  model_id     settled  wins   net P&L   brier_model  brier_mkt   fill%   gate
  incumbent    52       20     -11.69    0.230        0.207       0.685   no
  tight-edge   48       27     +42.10    0.198        0.207       0.640   YES*
  wide-band    31       14     -3.20     0.221        0.207       0.712   no

  * tight-edge cleared the gate bar (paper P&L positive, model Brier < market,
    >= required days/trades). Promote with:  btc-edge promote tight-edge
```

The `gate` column is computed on the **same bar the real gate uses** (Track B
style: paper P&L positive, model Brier beats market Brier, over the required
days/trades window). That flag distinguishes an earned lead from a lucky day.
`--json` emits the same data machine-readably for the web UI later (out of scope
to render here).

## `btc-edge promote <name>` (deliberate, human-run)

1. **Refuse below-bar.** Exit with a message unless `<name>` currently clears
   the gate bar on the leaderboard. `--force` overrides (prints a loud warning).
2. **Back up (reversible).** Copy the current `models/`, `models/v2`, and
   `config.toml` into `backups/promote-<utc-ts>/`.
3. **Swap the model bundle.** Copy the winner's `models_dir` contents into the
   incumbent maker slot (`models/v2`; and `models/` if a challenger ever varies
   the v1 dir — not in this spec's starters).
4. **Apply knobs.** For each of the winner's knob overrides: if the key is in
   `config.UI_EDITABLE`, write it via `config.update_config_file` (the existing
   validated, comment-preserving editor). For any key NOT whitelisted, print the
   exact line to set by hand.
5. **Instruct restart.** Print the restart command. Promotion does not restart
   the daemon or move the Track B epoch — the operator does that deliberately
   (moving `track_b_start_ts` is an existing, separate decision).

Nothing swaps automatically anywhere; `promote` only runs when you run it.

## Files touched / added

- **New:** `src/btc_edge/challengers.py` (loader + `Challenger` dataclass +
  `ChallengerBook` + `run_maker_book` + `challenger_risk_state` +
  `settle_challenger_trades`). Keeping it in one focused module keeps the
  incumbent modules unedited where possible.
- **New:** `challengers.toml` (starter: `tight-edge`, `wide-band`).
- **New CLI subcommands:** `leaderboard`, `promote` in `cli.py` (additive
  `add_parser` blocks + handlers; no change to existing subcommands).
- **Edited (additively):** `store.py` schema block gains the `CREATE TABLE IF
  NOT EXISTS challenger_*` statements. `scheduler.py` gains: load challengers at
  startup + register them in `challenger_models`; the post-incumbent challenger
  step in the quote loop; the post-incumbent challenger settlement in the
  reconcile loop; challengers added to `Deps`. Every edit is new lines guarded
  so that with an empty/absent `challengers.toml` the daemon is behaviorally
  identical to today.

## Testing

- **Incumbent invariance (load-bearing).** Seed a DB; run one quote tick and one
  reconcile with challengers disabled, snapshot incumbent `predictions` /
  `trades` / `paper_orders`; repeat with two challengers enabled; assert the
  incumbent rows are identical.
- **Table isolation.** After a full challenger tick, incumbent tables' row
  counts are unchanged; all challenger writes are in `challenger_*`.
- **Per-`model_id` isolation.** Position rule, sibling-cancel, and risk state
  for one `model_id` never read or mutate another's rows (or the incumbent's).
- **Window-end cleanup.** Challenger orders still open past `quote_window_end_s`
  are cancelled by the challenger window-end cleanup (no leaked-open orders after
  the interval), per book.
- **Settlement.** `settle_challenger_trades` produces correct `pnl_cents` per
  `model_id` for yes/no results, and is idempotent (re-running settles nothing
  new).
- **Leaderboard aggregation.** On a seeded multi-model DB, the numbers (settled,
  wins, P&L, Brier, fill%) and the gate flag match hand-computed expectations.
- **Promote.** Backs up all three artifacts; copies the bundle; auto-applies
  whitelisted knobs and prints the rest; refuses below-bar without `--force`.
- **`challengers.toml` validation.** Duplicate name, bad slug, missing
  `models_dir` model, unknown knob, mistyped knob each raise at load.
- **Empty/absent `challengers.toml`.** Daemon starts and runs a tick identically
  to today (no challenger rows written, no errors).

## Out of scope (→ Spec 2)

- Training genuinely different candidate models (varied features /
  hyperparameters / architecture) and a backtest bar they must clear before
  entering the competition.
- Rendering the leaderboard in the web UI (the `--json` output is provided; the
  page is later).
- Auto-promotion (explicitly rejected: promotion stays human-run).
- Any real-money path for challengers (they are always paper; no `live_orders`,
  no `LiveOrderEngine`, no Kalshi order placement).
