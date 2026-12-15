# Late-window snipe study: findings (2026-12-15)

**Verdict: STOP at stage 2. No tradable late-window edge at a 2s delay.** None of the 24
pre-registered DEV configs has net P&L with a 95% CI above zero, so the stop rule fired and
the October-December holdout was not used.

DEV = 2026-05-09..07-13. 4,570 of 6,182 markets had a live price (1-99c) in the last 100s.

| | result |
|---|---|
| Best config (k4, theta 8c, 30-90s left) | +$116, CI [-$123, +$347], t = 0.97, 1,131 trades, max 10 contracts |
| Configs with CI above zero | 0 of 24 (18 negative, 6 positive totals) |
| Model's claimed win rate vs actual, best config | 50% vs 37% at a 34.5c average price |
| Brier, model vs market, 60s / 30s / 10s left | 0.063 vs 0.059 / 0.053 vs 0.040 / 0.069 vs 0.021 |

## Why (exploratory, run after the stop; cannot reverse it)
- **The test has power.** Leaking future Binance prices into the same simulator: +3s gives
  +$485 (t = 4.2), +10s gives +$1,300 (t = 9.0).
- **No measurable Kalshi lag at 2 seconds or later.** After a model-probability move, Kalshi's mid moves
  +0.229 +/- 0.033 per 1.00 in the next second, then +0.013 +/- 0.017, -0.011 +/- 0.032,
  +0.014 +/- 0.030 over 1-2s, 2-5s, 5-10s. The
  0-1s figure is partly an artifact (whole-second timestamps, mid built from prints up to 5s
  old), so it is not evidence of a capturable sub-second edge.
- **The market price already holds the model's information.** Weight on the model when it
  disagrees with the market: 0.00-0.16 at 75/60/45/30/15s left, no CI excluding zero.
- P&L does not decay with latency from 1 to 10s (+$120, +$116, +$52, +$92), which is what
  noise looks like, not a speed edge.

- **What it actually traded:** mostly underdogs, not cheap near-certain winners (34.5c average
  price, 37% won). Near the close the market knew more than the Binance-based estimate did.

## Limits
- The CI does not rule out a small edge (upper bound roughly 3c per contract).
- Spot is Binance, not the BRTI feed: proxy error 0.6 bps, as large as the typical final
  distance from strike inside 30s. A real BRTI feed would do better there; competing traders
  likely have one, but that was not checked.
- DEV timestamps are whole seconds, so sub-second edge was not measured.

Files: `proxy_check.json`, `dev_results.json`, `diagnose_results.json`. Rerun with
`python -m analysis.snipe.{proxy_check,dev,diagnose}`.
