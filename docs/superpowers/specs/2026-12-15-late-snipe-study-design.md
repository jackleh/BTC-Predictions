# Late-window snipe study: design and pre-registration (2026-12-15)

**Question.** In the last 90 seconds of a KXBTC15M market, can a taker who watches
spot BTC buy the likely winner before Kalshi's price catches up, net of fees, at a
latency a home machine can achieve?

**If it fails, the project is wrapped up as research** (user decision, 2026-12-15).
Analysis only, under `analysis/snipe/`. No change to the daemon, config or live path.

## Facts this rests on (checked 2026-12-15)
- Settlement = mean BRTI over the 60s before close; strike = the same mean before open.
  So market N's settlement value is market N+1's strike (16,433/16,433 results agree).
- Daemon data has no prints in the final 120s. `backfill-prints` skips those markets.
- DEV: 2026-05-09..07-13, 6,168 markets, prints rounded to whole cents and seconds.
- HOLDOUT: 2026-10-09..12-15 (Kalshi retention), full-precision prints in
  `data/snipe_study.db`. Outcome-linked analysis of it is forbidden until the config is frozen.

## Fair value at decision second t (tau = close - t)
Inputs known at t only: Binance 1s closes for seconds <= t-1.
- basis b = mean over the last k boundaries of (strike - Binance 60s mean).
- m = expected settlement: locked seconds at their Binance price, remaining seconds at the
  last price, plus b.
- variance = s^2 * tau^3/3/60^2 for tau <= 60, s^2 * (tau - 60 + 20) for tau > 60, plus
  basis-noise w^2. s = trailing 5-minute volatility from 5s returns.
- z = (m - strike)/sd; p_yes = logistic(a_tau * z), slope a_tau per tau bucket fit on DEV,
  cross-fitted by week whenever DEV is being scored.

## Execution model
- Each second, tau 90..5: limit = p_side - fee - theta. Send an IOC if the last print on that
  side (<= t-1, at most 5s old) is at or below the limit.
- The order arrives at t+L. It fills only against prints in [t+L, t+L+1s) whose taker bought
  our side at <= limit, at the printed price, taking at most 25% of printed size.
- One filled order per market, max 10 contracts. Fee = `btc_edge.fees.taker_fee_cents`.
- Excluded: prices at 0/100, zero-count and block prints. DEV prices outside 10-90c are
  penalised 0.5c for rounding.
- Held to settlement. Latency curve L = 0.5, 1, 2, 5, 10, 30s (DEV: 0.5 cannot be resolved).

## Stages and stop rules
1. **Proxy check (DEV).** Report the settlement-proxy error in bps against the distance from
   strike in markets still priced 5-95c.
2. **DEV simulation at L = 2s.** Grid: theta in {2,4,6,8}c x tau window in {5-30, 5-60, 30-90};
   k in {1,4}. STOP and wrap up if no config has net P&L with a 95% CI above zero.
3. **Freeze** the single best DEV config by t-statistic. Commit it.
4. **HOLDOUT, once, L = 2s.** PASS needs all of: >= 300 filled markets; net P&L after fees > 0;
   95% day-block bootstrap CI excludes zero. Anything else is FAIL.

Other latencies and sizes (1, 100 contracts) are reported, never used to rescue a FAIL.

## Known optimism / pessimism
- Optimistic: our order is assumed not to move the book, and nobody reacts to it.
- Pessimistic: no fill is credited unless someone else traded at that price in that second.
- The fee schedule in code is the one effective 2026-07-07, applied to both periods.
