# Fee-aware selectivity + shrink strength: joint sweep on live-faithful replay

**Date:** 2026-07-16
**Status:** approved (user, 2026-07-16)
**Goal:** net-positive paper P&L after fees (primary), model Brier < market Brier on the traded record (gate Track B), via execution-leak fixes and shrink-strength tuning — no new features, no retraining.

## Diagnosis (measured on live paper record, 236 settled trades through 2026-07-16)

1. **Overconfidence everywhere.** Every calibration bucket's realized win rate
   sits below predicted probability; worst is 0.6–0.7 (n=61): predicted 64.9%,
   won 49.2%. Overall model Brier 0.2255 vs market 0.2136 — the market
   currently forecasts better than the model.
2. **Taker edge is gross-positive; fees eat all of it.** 200 taker-fallback
   trades: +$207.50 gross, −$199.53 fees → +$7.97 net.
3. **Maker fills are adverse selection.** 36 maker fills: −$77.82 (no fees),
   average fill 4.1¢ worse than mid at fill time — fills happen when the
   market moves through the quote. `maker_margin_cents = 2` < 4.1¢ average
   adverse move: negative expectation before starting.
4. **Replay/live mechanism mismatch (root discovery).** The V2 replay that
   validated the deployed shrink model is maker-only by design
   (`replay_v2.py` docstring), but live, the taker fallback
   (`scheduler.py` quote-loop, fires when `decide()` EV ≥ `min_ev_cents`
   net of taker fee) produced 200 of 236 trades. The dominant live path was
   never replayed; the holdout PASS covered the minority mechanism.

## Change-set

### 1. Live-faithful replay: taker-fallback arm in `replay_v2`

Extract the per-market walk in `run_maker_replay` into a shared
`_simulate_market(...)` used by both the aggregate replay and the sweep
(markets-outer/configs-inner needs per-market granularity; two
implementations of the walk would drift).

Add an optional taker-fallback arm (default **off** — existing gate replay
stays byte-identical): at each minute, after `p_hat` and quote are known,
mirror the scheduler's order of operations — run `decide(p_hat, quote, cfg,
RiskState())`; if it fires, fill at the ask + taker fee immediately
(first-fill-wins, position taken, market done: matches the live path's
cancel-resting-and-return). PnL for taker fills subtracts the fee. Traded-
subset Brier: the entry-price side of the comparison uses the ask actually
paid (fee excluded from the probability proxy, consistent with v1 replay's
convention of price-as-probability).

New optional params on `run_maker_replay`: `taker_fallback: bool = False`,
`max_close_ts: int | None = None` (selection-window upper bound),
`predict_fn: Callable | None = None` (per-(feats, ticker, minute_ts)
override so the sweep can cache raw predictions across configs).

### 2. Shrink strength λ

`shrink.apply_map` honors an optional `"scale"` key in the artifact
(default 1.0): `p = clip(mid + λ·interp(p_hat − mid), 0.01, 0.99)`.
λ=1 is byte-identical to today; λ=0 collapses to the market mid.
Deploying a λ = rewriting `models/v2/shrink.json` with the key; rollback =
restoring the backed-up artifact (existing rollback procedure unchanged).

### 3. Sweep harness: `btc-edge sweep`

Grid: λ ∈ {0.25, 0.5, 0.75, 1.0} × `maker_margin_cents` ∈ {2, 3, 4, 6, 8}
× `min_ev_cents` ∈ {2, 4, 6, 8, off} ("off" = taker fallback disabled ⇒
maker-only). 100 configs.

Structure: outer loop over selection-window markets (prints fetched once
per market), inner loop over configs; raw (pre-shrink) predictions cached
per (ticker, minute) and λ applied cheaply per config. Emits a table
(P&L, trades, trades/day, win rate, traded-Brier model vs price, monthly
P&L signs) sorted by P&L, plus JSON to `models/sweep-results.json`.

Selection window: `train_boundary < close_ts < pin_ts` (pin_ts =
1782431100, the pinned holdout start; ~4.7K markets, prints coverage
verified). The pinned holdout is **not** touched during selection.

### 4. Pre-registered selection rule

Highest selection-window P&L subject to:
- traded-subset Brier (model) < traded-subset Brier (entry price), and
- ≥ 21 trades/day pace (gate Track B needs ≥150 settled in 7 days).

If no config satisfies both constraints, relax the volume floor to
≥ 10 trades/day (slower gate accumulation, still viable) and report the
trade-off; if still none, report honestly rather than force a pick. The
Brier constraint is never relaxed — it is a hard gate criterion.

### 5. Holdout confirmation (once)

Winner config runs exactly once on `close_ts ≥ pin_ts` with taker-fallback
arm matching its config. Pass = positive P&L **and** traded-Brier better
than entry price. Fail = stop, report, do not deploy, do not iterate on
the holdout.

### 6. Deploy

On holdout pass: write λ into `models/v2/shrink.json` (backup first),
update `config.toml` (`maker_margin_cents`, `min_ev_cents` or execution
change if taker-off won), restart daemon + webapp, verify a live tick.
Track B evidence clock restarts (current 120-trade record is negative;
nothing of value is lost).

## Testing

- λ-scaling: λ=1 identity vs current apply_map; λ=0 → mid; clip bounds hold.
- Taker-fallback replay: fires only when EV clears fee+min_ev; first-fill-
  wins; fee subtracted from PnL; maker-only results unchanged when arm off.
- Refactor safety: existing replay_v2 tests pass unchanged (byte-identical
  default path).
- Sweep: smoke test on fixture DB (2–3 markets, 2 configs) checks the
  markets-outer/configs-inner accounting matches two independent
  `run_maker_replay` calls.

## Non-goals

- No new features, no model retraining, no flow features (refuted 2026-07).
- No changes to the daemon's live quoting mechanics beyond config values.
- No holdout iteration under any circumstances.
