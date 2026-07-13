# BTC-Edge V2 — Market-Anchored Maker Strategy

**Date:** 2026-07-13
**Status:** Approved by user (design review 2026-07-13)
**Supersedes nothing** — extends the v1 system (spec: 2026-07-12-btc-edge-design.md). V1's
taker path remains available behind config.

## Why V2

V1's validation verdict: the price-only model has no edge (Track A replay
-$9,807.82 / 4,205 trades under 75s timing; market Brier 0.2199 vs model
0.2508). Autopsy of our 6,400 captured markets showed:

1. **Fees are the dominant cost.** Books are ~1¢ wide (median spread 1¢,
   100% of entry-minute spreads ≤2¢) while the taker fee is ~2¢/contract at
   mid prices. V1's average loss (2.33¢/contract) ≈ fee + spread-cross.
   Kalshi charges **zero fees on resting (maker) orders**.
2. **Early-interval Kalshi pricing is well-calibrated** (±2pp, within noise),
   but **mid-interval gaps are larger** (minute-8: 20-29¢ bucket -4.9pp,
   ~2.7 SE; 50-59¢ -4.0pp).
3. Pure bias exploitation is too weak alone; but a **market-anchored model**
   (market price as input, learn corrections) needs far less data than
   predicting from scratch.

V2 = maker execution + mid-interval decision points + market-anchored model,
in one build (user-approved scope), architecture approach A: evolve the
existing daemon, model-first task ordering with a go/no-go checkpoint.

## Decisions made during design review

| Decision | Choice |
|---|---|
| Scope | All three pieces, one build |
| Architecture | Evolve v1 daemon in place; continuous quoting loop |
| Ordering | Anchored model + maker replay FIRST (checkpoint), live quoter after |
| Live maker order management | Deferred until gate passes (pre-live checklist) |
| V1 taker path | Kept, selectable via config |

## Components

### Anchored model
- One sample per **minute** of each settled market (~90K samples now, +~1,300/day).
- Features: v1 price features (from BTC 1m candles at that minute) PLUS
  `delta_bps` (current price vs interval strike), `minutes_left`,
  `market_mid` (from that minute's Kalshi candle), `baseline_p`
  (movestats vol-baseline at that delta/time).
- Target: market result (yes=1). Walk-forward splits by market `close_ts`;
  isotonic calibration; same artifact contract as v1 (`models/v2/`).
- Leakage rules: features at minute m use only data with ts ≤ that minute;
  no sample from a market whose close_ts is inside the training window of
  the model evaluating it.

### Quoter (pure logic module)
- Runs every ~30s from `mark+60s` to `mark+780s` (minutes 1–13) per active
  market. Inputs: p̂ (model), current Quote, current resting paper orders,
  config. Output: desired order set (diff → place/cancel actions).
- Willing to buy YES at ≤ `p̂·100 − maker_margin_cents` (default 2);
  NO at ≤ `(1−p̂)·100 − maker_margin_cents`. Join the best bid, or improve
  it by 1¢ only when improvement still clears the margin.
- At most one resting order per side per market; once any fill occurs in a
  market, cancel its other quotes (one position per market).
- **Taker fallback kept:** if edge vs the current ask clears v1's
  `min_ev_cents` after taker fee, take instantly (v1 decide() path).
- All v1 risk halts apply unchanged (daily loss, consecutive losses,
  killswitch, bankroll/contract caps). Sizing reuses v1 kelly/flat toggle at
  the maker price.

### Honest fill simulation (paper)
- Collector upgrade: snapshot the active market's book every 20–30s for the
  whole interval, now storing top-of-book **sizes** as well (order-flow
  dataset for the future), and poll Kalshi's **trade prints** endpoint.
- A resting paper order fills only when a real printed trade occurred
  at-or-through its price after placement; fill size capped by printed
  volume at/through that price. Partial fills allowed. No imagined fills.
- Fills settle exactly like v1 paper trades (market result), fee = 0.

### Honest fill simulation (replay)
- Backfill gains candle price **low/high** columns (schema migration + one
  full re-pull of candlestick history).
- Replay quoting at minute granularity: a resting bid fills if the candle's
  price low traded at/below it; size capped by a configurable fraction
  (default 10%) of that candle's volume. Pessimistic by construction.
- Replay runs the same quoter module — only the data source differs.

### Config additions
`execution = "maker" | "taker"` (default maker; taker = v1 behavior),
`maker_margin_cents` (default 2), `quote_loop_seconds` (default 30),
`quote_window = [60, 780]` seconds after mark, `replay_fill_volume_fraction`
(default 0.10), `snapshot_seconds` (default 20).

## Go/no-go checkpoint (mid-build)

After the anchored model + maker replay tasks land (before any live quoter
work): run maker replay over all available history. Proceed to the live
quoter only if replay P&L is positive under pessimistic fills AND model
Brier < market Brier on the replay window. Otherwise stop, report, and
revisit — same honesty rule as v1's gate. The checkpoint result is reported
to the user either way.

## Live-money gate (unchanged structure)

- **Track A:** maker replay profitable over ≥90-day span (span =
  last_close_ts − first_close_ts), model Brier < market Brier.
- **Track B:** paper trading with ≥14 days / ≥300 settled **fills**
  (shortened to 7d/150 if Track A strong: every monthly bucket positive),
  positive P&L, model Brier < market Brier.
- New first-class metric: **fill quality report** — orders placed vs filled
  vs cancelled, fill rate by price distance, P&L of filled vs
  would-have-been P&L of unfilled (adverse-selection measurement).
- Live maker trading additionally requires the pre-live checklist in README
  (create_order verification, cancel/replace management, depth-capped
  sizing, mode-filtered risk state, unknown-config-key rejection).

## Error handling deltas from v1

- Quote-loop iteration failures: log, skip that iteration, never kill the
  daemon (process_mark hardening pattern reused).
- Snapshot/trade-poll failures: resting paper orders CANNOT fill during data
  gaps (no data = no fill = conservative), and a gap row is recorded.
- Daemon restart with open resting paper orders: orders are cancelled on
  startup (paper orders are beliefs, not commitments); open positions
  reconcile exactly as v1.

## Testing

TDD throughout. Quoter: pure-function unit tests with hand-computed
place/cancel/diff cases. Fill simulator: hand-computed fill/no-fill/partial
cases for both print-based (paper) and candle-based (replay) rules.
Dataset builder: leakage tests (feature ts bounds, walk-forward boundaries).
Existing v1 suite must stay green (72 tests).

## Explicitly out of scope (YAGNI)

Live maker order placement/cancel loops; order-flow features beyond
capturing the data; multi-market/hourly series; any change to v1's gate
enforcement mechanics.
