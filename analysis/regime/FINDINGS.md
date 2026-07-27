# Regime characterization findings (2026-07-27)

## Question

Does the deployed v2 model's Brier-vs-market edge concentrate in identifiable
regimes (vol / time / spread / strike distance / price band), enough to build
a selectivity filter?

## Data

- **Calibration:** 1,040 first-eval markets, model `v202607142217`,
  2026-07-14 → 2026-07-27 (as_of_ts 1785189134). Edge = mean(sq_market −
  sq_model); positive = model better than the market mid it was anchored to.
- **Economics:** 2,000 settled on-book kF-challenger **maker** trades (flat
  sizing = deployed config; taker excluded as un-deployable).
- **Temporal:** 6 weekly replay windows, 2026-06-19 → epoch instant, flat-sized
  (today's config). The 07-24 window traded 0 — binance candles end 2026-07-20
  (backfill not topped up), so the curve effectively covers 06-19 → 07-20.

37 CI tests per family at 95% → **~2 spurious "sig" flags expected per family
by chance** (pre-stated, rule 1).

## Headline result

**No bucket qualifies as a positive-edge regime under the pre-registered
rules — there is no deployable "trade only here" filter in this data.** The
only calibration bucket significantly in the model's favor (`abs_delta_bps`
q5, far-from-strike: +0.0070 [+0.0006, +0.0134]) has significantly *negative*
maker economics on the same bucket (−7.51¢/trade [−12.38, −2.70]), failing
rule 2(b). Overall the model is slightly *worse*-calibrated than the market
at first eval (−0.0027 [−0.0058, +0.0004], n=1,040, not significant), and the
kF maker book loses −4.58¢/trade [−6.60, −2.60] overall.

## Slice results (see results/slices.md for full tables)

**Calibration flags (6 of 37; ~2 expected by chance):** five are
model-*worse* (session 06-12; vol_15m q2; abs_delta q1, q2, q4) and one
model-better (abs_delta q5). The negative flags are consistent with the
global slightly-negative edge rather than evidence of specific bad regimes.

**Economics flags (19 of 37 — far above chance, but):** the book's *global*
mean is significantly negative, so most flags are buckets inheriting the
global loss, not regime information. One positive outlier: abs_delta q2
(+8.57¢ [+4.02, +13.06]) — sandwiched between negative q1 and q3, a
non-monotonic pattern that reads as noise, and its calibration edge is
significantly *negative* (−0.0081), so it also fails rule 2.

**Half-split stability (rule 3), computed for every flagged candidate:**
- abs_delta q5 calibration: +0.0086 / +0.0047 — stable, but already failed 2(b).
- abs_delta q1: −0.0054 / −0.0077; q4: −0.0089 / −0.0055 — stably negative in
  BOTH populations (see below).
- vol_15m q4 calibration: −0.0024 / +0.0002 — sign flips, unstable.

**Spread slice was uninformative:** every first-eval quote in the population
was 1-2¢ wide; the slice collapsed to one bucket.

## The mirror reading (explicitly NOT pre-registered — logged as the next
hypothesis, not a conclusion)

The rules were written for *positive* concentration ("trade only here"). Their
symmetric mirror — "stop trading where both populations agree it's bad" — has
two buckets that would qualify: **abs_delta_bps q1 and q4** (calibration
significantly negative AND economics significantly negative AND stable
half-splits). Together they carried 880/2,000 (44%) of kF maker trades at
−13.27¢ and −8.58¢/trade; excluding both would have moved this sample's book
+$95.70. Reasons for restraint: (a) this reading was formed after seeing the
data; (b) q2 sitting positive between them makes the delta pattern
non-monotonic, i.e. noise-shaped; (c) the nearest-strike bucket (q1) is the
direct analog of the MLB pickem-band slice that failed validation. **Logged as
a pre-registered hypothesis for the post-epoch evidence window:** once the
kelly-off kF books accumulate ≥500 fresh maker trades, test whether excluding
delta q1∪q4 (edges frozen from this run: quintile_edges in slices.json)
improves the book on data none of this analysis has seen.

## Temporal curve (results/windows.md)

| window | n | P&L (flat) | brier model | brier entry-price | vol (bps/min) |
|---|---|---|---|---|---|
| 06-19 | 417 | +$89.53 | 0.2226 | 0.2659 | 6.3 |
| 06-26 | 468 | +$64.80 | 0.2258 | 0.2473 | 6.7 |
| 07-03 | 386 | +$71.06 | 0.2346 | 0.2695 | 5.4 |
| 07-10 | 293 | +$60.78 | 0.2180 | 0.2595 | 4.6 |
| 07-17 | 125* | +$24.79 | 0.2213 | 0.2619 | 4.0 |
| 07-24 | 0* | — | — | — | — |

*candle coverage ends 07-20; last two windows partial/empty.

**No sign flips:** replay P&L is positive and traded-Brier beats own entry
prices in every scoreable window. The "regime flip" mystery that motivated
this study — replay profitable while live loses over the same period — is NOT
a temporal regime effect. It decomposes into three now-known mechanical gaps:
1. **Taker fallback** (−$95.36 of the live epoch's −$82.53) is not simulated
   by the gate/candidates replay at all (`taker_fallback=False` everywhere but
   sweep.py) and can never run live (config.py rejects live+taker).
2. **Kelly sizing** (live default-True until 2026-07-27; replay here ran
   flat) — the fleet A/B showed it amplifying losses ~4.6x on the maker path.
3. **Fill optimism:** the 07-17 window replay filled 125 trades where the live
   daemon's maker path filled 55. Directionally both are positive (+$24.79
   replay vs +$12.83 live maker-only) — consistent once sizing and taker are
   removed, with replay's magnitude inflated by fills.

Also note the two Brier benchmarks differ by construction (replay scores
against own entry prices; the live gate scores against quote mids near fill) —
"beats entry prices in replay" and "loses to quote mids live" can both be true
and largely reflect the benchmark, not the window.

Window realized vol declines monotonically (6.3 → 4.0 bps/min) alongside
replay P&L (+$89 → +$25). Five points, suggestive at most — and it points the
opposite way from the economics vol slice (higher live vol quintiles = worse
P&L), so no vol conclusion is drawn.

## Verdict per the pre-registered rules

**No positive-edge regime; no filter deployed.** What would change this:
- The overall calibration deficit (−0.0027) sits inside a ±0.0031 CI at
  n=1,040. Resolving an effect of that size needs roughly 4× the data
  (~4,400 markets ≈ 6 more weeks at current rates) — or a bigger effect.
- The pre-registered avoid-hypothesis (delta q1∪q4) gets tested on post-epoch
  data only, once ≥500 fresh kF maker trades exist (~2 weeks at current fill
  rates). If it survives out-of-sample, it becomes a config-level selectivity
  change (maker quoting skips marks whose |delta_bps| falls in the frozen q1
  or q4 ranges).
- Top up the candles/prints backfill before any future replay-based analysis
  (07-20 coverage edge corrupted one window here).
