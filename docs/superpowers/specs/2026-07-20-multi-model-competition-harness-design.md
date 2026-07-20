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
- **Scale (user, 2026-07-20):** the real target is a few dozen challengers at
  once — a grid of policy specs per model version, with multiple model versions
  competing, each with its own family of challengers. Spec 1 builds the scale
  primitives (grid expansion, predict-once-per-bundle, batched decision-change
  writes, leaderboard rollup by model version) now rather than retrofitting.
- **Starter proof:** one `[[grid]]` over `models/v2` (10 challengers, no
  training) exercises the full harness at real scale for this spec.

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
`config.py`'s frozen `Config` and its `load_config` are untouched. Two ways to
declare them — explicit `[[challenger]]` blocks for one-offs, and `[[grid]]`
blocks that expand to a cartesian product of knob values (the intended way to
stand up a few dozen at once).

```toml
# --- explicit one-offs ---
[[challenger]]
name = "wide-band"
models_dir = "models/v2"
enabled = true
knobs = { high_price_cents = 70, high_price_extra_margin_cents = 3.0 }

# --- a grid: one model bundle, swept over knob axes ---
[[grid]]
model_group = "v2"                       # rollup key on the leaderboard
models_dir = "models/v2"
enabled = true
axes = { maker_margin_cents = [1.0, 2.0, 3.0, 4.0, 5.0], kelly_sizing = [true, false] }
# -> 10 challengers: v2-mm1.0-kT, v2-mm1.0-kF, v2-mm2.0-kT, ...

# a second model VERSION competes with its own family of policies:
[[grid]]
model_group = "v3"
models_dir = "models/v3"
axes = { maker_margin_cents = [2.0, 3.0, 4.0] }
```

- **`[[grid]]`** expands to one challenger per point in the product of `axes`.
  Generated `name` = `"{model_group}-{axis-abbrevs}"`, deterministic and stable
  across restarts (same toml → same names → same `model_id`s → continuous
  history). All challengers from a grid share its `model_group`.
- **`model_group`** is the leaderboard rollup key — it's how "different model
  versions, each with their own challengers" is expressed and later grouped.
  Explicit `[[challenger]]` blocks may set `model_group` too (defaults to the
  challenger's own `name`).
- `name` → a stable slug used as `model_id` throughout the `challenger_*`
  tables. `models_dir` → loaded via `model.load(models_dir)` (v2-style maker
  model); shrink-on/off/aggressive is expressed by pointing at dirs with/without
  a `shrink.json`, not a knob.
- `knobs` (per-challenger) and `axes` (grid) values are validated against
  `Config`'s field names and types — same "unknown/mistyped key raises"
  discipline `load_config`/`update_config_file` already enforce. A challenger's
  **effective config** is `dataclasses.replace(incumbent_cfg, **knobs)`, so
  every existing decision/quoter/fills path runs unchanged under its knobs.
- Loader lives in a new `challengers.py`: `load_challengers(path, base_cfg) ->
  list[Challenger]` (frozen `Challenger(name, model_group, models_dir, cfg,
  enabled)`), expanding grids and explicit blocks into one flat list. Missing
  file → empty list (harness inactive; daemon behaves exactly as today).

Validation rules (fail loudly at daemon start, never mid-tick):
- duplicate generated/explicit `name` (across grids and one-offs) → error.
- `name`/`model_group` not a safe slug (`[a-z0-9.-]+`) → error (each becomes a
  `model_id` / a path component in backups).
- `models_dir` missing its `model.json` → error.
- knob/axis key not a `Config` field, or a value of the wrong type → error.
- empty `axes` list on any axis → error (would expand to zero challengers).

## Data model (new tables only)

```sql
-- Registry snapshot of the bundles currently competing (written at daemon
-- start from challengers.toml; the leaderboard/promote read it).
CREATE TABLE IF NOT EXISTS challenger_models(
  model_id TEXT PRIMARY KEY,
  model_group TEXT NOT NULL,      -- leaderboard rollup key (grid's model_group)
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

### Cost at scale: features once, predict once per bundle

Two dedup layers keep a few dozen books cheap:

- **Features built once per tick.** `features.build_features(closes)` (and the
  `movestats` baseline/typical) are computed once and passed to the incumbent
  path AND every book.
- **Predict once per distinct model bundle.** `p_up` is a pure function of the
  model bundle (`models_dir` + its shrink artifact) and the shared features — it
  does NOT depend on any policy knob (those act downstream in
  `decide`/`desired_orders`). So the quote loop computes `p_up` once per distinct
  `models_dir` among enabled challengers and shares it across all that bundle's
  challengers. `run_maker_book` receives the precomputed `p_up`/`baseline`/
  `typical` rather than re-predicting.

Net: per tick, cost scales with the number of *distinct model bundles* (a
handful) for the expensive prediction, and with the number of *challengers*
(dozens) only for the cheap `quoter.desired_orders` diff plus writes. Forty
books over three model versions = three predictions, not forty.

### Write discipline (the WAL footgun)

Forty books each emitting a per-tick prediction heartbeat is exactly the write
pattern that has grown this DB's WAL into `database is locked` territory before.
So challenger writes are deliberately sparse and batched:

- **Batch per tick.** All challenger reads/writes for one quote tick run inside a
  single transaction, committed once at the end — minimizing the lock window
  against the collector/reconcile loops sharing the connection.
- **No per-tick heartbeat.** Challengers do NOT record a "still resting / no
  edge" prediction row every tick. A `challenger_predictions` row is written only
  on a **decision event** (a place, a taker entry, a position-held transition)
  plus **at most one calibration sample per interval per book** (the book's first
  in-window evaluation of the mark), so the model-Brier sample is aligned to
  settlement without per-tick spam. `challenger_orders`/`challenger_trades` are
  written only when an order is actually placed/cancelled/filled. Write volume
  therefore tracks trading activity, not `book_count × ticks`.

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

Before the per-book loop, `_quote_tick` computes the shared inputs once:
`build_features` + `movestats` baseline/typical, then a `{models_dir: p_up}`
map holding one prediction per distinct enabled bundle. Each `run_maker_book`
call receives its bundle's precomputed `p_up` (see "Cost at scale"). The whole
challenger loop for the tick runs in one transaction (see "Write discipline").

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

Reads the incumbent trio AND every challenger's tables and prints a ranking that
**rolls up by `model_group`** — at a few dozen books a flat 40-row list is
noise, so the default view groups challengers under their model version and
shows the best policy in each group, with per-challenger detail available under
it. Reuse `report.py`'s aggregation, parameterized over a table set (incumbent →
`predictions`/`trades`; challenger → `challenger_*` filtered by `model_id`):

```
btc-edge leaderboard                       # grouped (default)
  group / model_id     settled  wins   net P&L   brier_model  brier_mkt  fill%  gate
  incumbent            52       20     -11.69    0.230        0.207      0.685  no
  v2  (best: v2-mm4.0-kF)
    v2-mm4.0-kF        48       27     +42.10    0.198        0.207      0.640  YES*
    v2-mm3.0-kF        50       26     +31.40    0.201        0.207      0.655  no
    ... (8 more, --all to show)
  v3  (best: v3-mm3.0)
    v3-mm3.0           44       25     +38.10    0.196        0.207      0.610  YES*
    ...

  * cleared the gate bar. Promote with:  btc-edge promote v2-mm4.0-kF
```

- Default shows the incumbent, then each `model_group` with its best-P&L (or
  best-gate) member expanded; `--all` lists every challenger flat; `--group X`
  drills into one group; `--json` emits the full data machine-readably (web UI
  later, out of scope to render).
- The `gate` column is computed on the **same bar the real gate uses** (Track B
  style: paper P&L positive, model Brier beats market Brier, over the required
  days/trades window). That flag distinguishes an earned lead from a lucky day.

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

- **New:** `src/btc_edge/challengers.py` (grid/one-off loader + `Challenger`
  dataclass + `ChallengerBook` + `run_maker_book` + challenger window-end
  cleanup + `challenger_risk_state` + `settle_challenger_trades`). One focused
  module keeps the incumbent modules unedited where possible.
- **New:** `challengers.toml` (starter proof: one `[[grid]]` over `models/v2`
  sweeping `maker_margin_cents = [1..5] × kelly_sizing = [true,false]` → 10
  challengers, exercising grid expansion, predict-once dedup, and grouped
  rollup with a single model version; a second model version is added in Spec 2
  once distinct models exist).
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
  `trades` / `paper_orders`; repeat with a 10-book grid enabled; assert the
  incumbent rows are identical.
- **Grid expansion.** A `[[grid]]` with axes `{a:[1,2,3], b:[T,F]}` yields 6
  challengers with deterministic, stable names and the correct effective configs;
  a duplicate generated name, an empty axis, and an unknown axis key each raise.
- **Predict-once dedup.** With N challengers sharing one `models_dir`, the model
  is predicted once per tick (assert via a call-counting fake model), and every
  book in that bundle sees the identical `p_up`.
- **Write discipline.** Over a multi-tick window where books mostly rest, the
  `challenger_predictions` row count reflects decision events + one calibration
  sample per interval per book — NOT `book_count × ticks`; all of a tick's
  challenger writes land in a single transaction.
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
- **Leaderboard aggregation + rollup.** On a seeded multi-model DB, the numbers
  (settled, wins, P&L, Brier, fill%) and the gate flag match hand-computed
  expectations; the grouped view picks the correct best member per `model_group`
  and `--all`/`--group` render the expected rows.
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
