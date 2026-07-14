# BTC-Edge Deviation Shrinkage (Calibrated Disagreement)

**Date:** 2026-07-14
**Status:** Design approved; spec review pending
**Motivated by:** three builds of evidence that the model's failure mode is
overconfident disagreement with the market, not missing signal: traded-subset
Brier loses to entry prices for the incumbent (0.23575 vs 0.22933), for the
pinned baseline (0.23391 vs 0.22632), and got worse with flow features
(0.23615 — refuted). Round 2 stops hunting new signal and right-sizes the
deviations we already produce: if a 6-cent disagreement historically carried
2 cents of truth, the model should claim 2 cents.

## Decisions already made (user-approved)

- Direction: post-hoc deviation shrinkage, isotonic on out-of-fold deviations
  (Approach 1; bucketed-λ and in-model regularization declined).
- Rollout (carried from round 1): PASS → deploy; FAIL or INCONCLUSIVE →
  incumbent stays, edge-lab record. No deploy-anyway.
- Underlying model: `models/holdout/baseline` (the round-1 pinned control,
  18 features, train_end_ts 1781826300) — treatment vs control on the
  IDENTICAL model, only shrinkage differs.

## 1. The shrinkage map

- **Fit data:** out-of-fold (OOF) triples `(p̂, mid, y)` collected during
  walk-forward training on the pinned era (rows with close_ts ≤ PIN_TS =
  1782431100, 18-feature dataset — the same build the round-1 baseline used).
  For each walk-forward split, the fold model predicts its validation fold
  (calibrated as at serve time); those predictions are OOF by construction.
  In-sample deviations are forbidden as fit data — they understate the
  shrinkage needed at serve time.
- **Form:** isotonic regression of `(y − mid)` on `d = p̂ − mid` over the OOF
  triples (mid = the `market_mid` feature value, probability units).
  Monotone by construction; handles asymmetric over/under-confidence.
- **Serving:** `p_final = clip(mid + iso(d), 0.01, 0.99)`. The map is
  anchored so `iso(0) = 0` (center by subtracting the fitted value at
  d=0): a zero-deviation prediction never moves away from mid. Outside
  the fitted deviation range the map extrapolates flat (clamps to its end
  values) — standard isotonic behavior, stated here so serving on an
  extreme deviation is defined.
- **Artifact:** `shrink.json` — the isotonic breakpoints (x thresholds, y
  values) plus fit metadata (n_oof, pin_ts, fitted_at). Stored alongside the
  model artifacts it wraps.

## 2. Serving integration (zero new surface)

`model.load` reads `shrink.json` when present in the model dir; when absent,
`Model` behaves exactly as today (byte-identical — the deployed `models/v2`
has no shrink.json, so merging this build changes nothing live).
`Model.predict_p_up(feats)` applies shrinkage after the existing isotonic
step, reading `feats["market_mid"]`. Replay and scheduler therefore serve
shrinkage with no changes of their own: the same `predict_p_up` call they
already make. `feature_names` is unchanged (shrinkage adds no features).

## 3. Training/pinning

- New CLI `train-shrunk [--pin-end 1782431100] [--out models/holdout/shrunk]`:
  rebuilds the pinned 18-feature dataset (`build_v2(max_close_ts=pin_end)`),
  runs the same walk-forward training as `train-holdout`'s baseline leg while
  capturing OOF triples per fold, fits the isotonic map on the pooled OOF
  triples, and writes a complete model dir: model artifacts + `shrink.json`.
- The dir sits under `models/holdout/` — already protected by the round-1
  pinning guard (`train`/`train-v2` refuse it). `train-shrunk` may write
  there by design, mirroring `train-holdout`.
- The wrapped model's `train_end_ts` and 18-feature list must match the
  round-1 baseline's (same data, same procedure — the only delta is the
  shrink.json), keeping the comparison controlled.

## 4. Pre-registered criteria (frozen before any fitting run)

Evaluated ONCE on the same holdout as round 1 (`min_close_ts = PIN_TS +
horizon*60`, prints mode, participation = cfg default), via `holdout-eval`
extended to include `models/holdout/shrunk` when present:

- **PASS requires ALL of:** (a) shrunk `brier_traded_model` <
  `brier_traded_price`; (b) shrunk `brier_traded_model` < the raw
  baseline's `brier_traded_model` from the SAME `holdout-eval` run (the
  baseline is re-evaluated in every run because the holdout settled set
  grows daily; its round-1 published 0.23391 on the 1,662-market snapshot
  is reference context, not the comparator); (c) `n_traded ≥ 200`.
- **INCONCLUSIVE:** criteria (a) and (b) hold but `n_traded < 200`
  (over-shrinking produced too few trades for the comparison to mean
  anything). Treated as not-PASS for rollout.
- **FAIL:** (a) or (b) false.
- P&L, fill rate, and trade counts reported; not criteria.
- Single-run discipline: crash → fix bug, disclose, rerun; criteria
  outcome → final, no tweaking, no refits against the holdout.

## 5. Deployment on PASS

Copy the shrunk artifacts (including shrink.json) to `models/v2/` per the
existing convention; daemon restart per quiet-zone procedure. `gate --v2`
continues to read the deployed dir and inherits shrinkage automatically via
`model.load`. FAIL/INCONCLUSIVE → nothing changes; verdict recorded in
README + ledger.

## 6. Non-goals

New features of any kind; selective-trading meta-model; regime-conditioned
shrinkage (global isotonic first — per-regime diagnostics reported for a
possible round 3, but not fit as separate maps); changing quoter/edge
thresholds; gate-criteria changes; Track B changes.

## 7. Verification

- TDD throughout. Hand-computed isotonic fixtures: known OOF triples →
  exact breakpoint map → exact shrunk predictions, including identity
  behavior when deviations are perfectly informative and full-shrink when
  pure noise; clip bounds; d=0 maps to mid exactly (iso(0) anchored so a
  zero-deviation prediction never moves away from mid — pin with a test).
- OOF purity test: the fit path must raise/refuse if asked to fit on rows
  the fold model trained on (constructed leak scenario).
- Serving parity: `Model.load` with shrink.json vs without — identical
  predictions when shrink.json encodes the identity map; byte-identical
  behavior when the file is absent (the merged-but-undeployed state).
- Controlled-pair check in `train-shrunk` output: assert the wrapped model's
  train_end_ts equals the round-1 baseline's (1781826300) and feature list
  matches; print both.
- Real runs: one `train-shrunk`, one `holdout-eval`; all numbers reported
  honestly, whatever they say, with per-regime deviation diagnostics
  (informational) in the report.
