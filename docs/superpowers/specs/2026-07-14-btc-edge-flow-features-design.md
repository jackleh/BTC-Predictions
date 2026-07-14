# BTC-Edge Order-Flow Features + Pinned Holdout Evaluation

**Date:** 2026-07-14
**Status:** Design approved; spec review pending
**Motivated by:** the realistic-fills verdict — prints-mode replay P&L is positive
(+$3,148.57 @0.5 participation) but the traded-subset Brier fails in every mode
(model 0.23575 vs entry prices 0.22933): the model's probabilities are worse
forecasts than the prices it trades at, so the P&L is not attributable to skill.
The 64M-print dataset (v2.1-prints-history release) contains order-flow
information the model has never seen as features. This build tests whether that
information closes the calibration gap, judged out-of-sample under
pre-registered criteria.

## Decisions already made (user-approved)

- Direction: flow features + pinned holdout evaluation in one build.
- Rollout: holdout PASS → flow model replaces the incumbent in the paper
  daemon; FAIL → incumbent stays, result documented edge-lab style (no
  deploy-anyway; unlike the V2 checkpoint, shipping a failed model adds
  nothing — the fill engine is unchanged and Track B accrues either way).
- Approach: feature lab inside the existing pipeline with a matched-baseline
  pair (no offline research fork).

## 1. Split & pinning

- **Frozen boundary:** the incumbent's existing `train_end_ts = 1782431100`
  (2026-06-26 00:25 UTC). Verified: replay/gate already exclude markets with
  `close_ts <= train_end_ts + horizon*60` (leak guard in replay.py/replay_v2.py),
  so the holdout below is genuinely out-of-sample for all three models compared.
- **Training era (new models):** prints-covered settled markets,
  close_ts in [2026-05-09 retention floor, boundary] — ~4,500 markets.
- **Holdout:** close_ts > boundary + horizon*60, through the evaluation
  cutoff chosen at run time (the settled set as of the eval run; ≥ the 1,662
  markets T4 characterized). The holdout is used ONCE per model for the
  pre-registered verdict — no tuning against it.
- **Pinned artifacts:** new dir `models/holdout/` with subdirs `baseline/` and
  `flow/`. The routine `train` command must refuse to write into
  `models/holdout/` (pinning is enforced in code, not by convention).
- The existing published incumbent numbers on this window (traded Brier
  0.23575 vs 0.22933; +$3,148.57 prints@0.5) stand as reference; the incumbent
  is not retrained.

## 2. The controlled pair

| Model | Features | Training rows |
|---|---|---|
| `models/holdout/baseline` | existing 18 (v2 anchored set) | flow-era rows exactly |
| `models/holdout/flow` | 18 + flow features (§3) | same rows exactly |

Identical training procedure, calibration, and hyperparameters as the v2
train path. The only difference between the pair is the feature columns —
delta on the holdout is the flow contribution, controlled for data era.

## 3. Flow features

All computed from `trade_prints` only (the same table replay fills from and
the daemon polls live), relative to a decision timestamp `t` within market
`M` whose open is `open_ts`, with prior interval's market `P`:

1. `flow_imb_open` — signed aggressor imbalance since open:
   (yes-bought volume − no-bought volume) / max(total volume, 1), prints in
   (open_ts, t]. taker_side semantics as live-verified: taker_side is the
   outcome the aggressor BOUGHT.
2. `flow_imb_3m` — same, prints in (t−180, t].
3. `flow_vol_rate` — total printed contracts in (open_ts, t] divided by
   minutes since open.
4. `flow_print_count` — number of prints in (open_ts, t].
5. `flow_vwap_dev` — volume-weighted mean yes-price of prints in (open_ts, t]
   minus current market_mid (both in probability units); 0.0 when no prints.
6. `flow_last_dev` — last print's yes-price minus market_mid; 0.0 when no
   prints.
7. `flow_last_age_s` — seconds since last print in (open_ts, t]; capped at
   900; 900 when no prints.
8. `flow_prev_imb_close` — market P's signed aggressor imbalance over its
   final 5 minutes before close.
9. `flow_prev_volume` — market P's total printed contracts (log1p-transformed).

Empty-window semantics are part of the definitions above (never NaN). If
market P is unknown/uncovered (first market after a coverage gap), features
8-9 are 0.0 — and the same rule must hold identically in training, replay,
and live.

**Excluded from this build:** book-depth features (no historical capture
before 2026-07-13 — revisit once quotes accumulate); regime conditioning;
any feature reading prints at or after `t` (leak).

## 4. Pre-registered pass criteria (frozen before any training run)

Evaluated once, on the holdout, via prints-mode replay at participation 0.5
with the pinned model:

- **PASS requires BOTH:** (a) flow model's `brier_traded_model` <
  `brier_traded_price` on the holdout; (b) flow model's `brier_traded_model`
  < matched baseline's `brier_traded_model` on the same holdout run
  configuration.
- P&L, fill rate, n_traded, and the baseline/incumbent comparisons are all
  reported but are NOT criteria (holdout P&L is too small a sample to outvote
  calibration).
- FAIL → incumbent stays deployed; numbers and verdict recorded in README +
  ledger like the MLB edge-lab (failed theories stay on the record).

## 5. Shared feature builder (replay/live parity by construction)

One module computes flow features from a DB connection + (ticker, open_ts,
prior_ticker, t, market_mid): used by the dataset builder (training), the
replay (per decision minute), and the scheduler (live quote path, on PASS
only). No duplicated feature math anywhere. The daemon already has the data
live: `_poll_prints` fills `trade_prints` for the active market, and the
prior interval's prints were polled during its own window.

Model loading is already feature-name-driven (`meta.json` feature_names), so
the scheduler/replay pick up the wider vector without signature changes.

## 6. Deployment on PASS

- Config `models_v2_dir` flipped to the flow artifacts (copied to
  `models/v2/` per the existing convention, with `models/holdout/` retained
  as the frozen evaluation record).
- Daemon restart per the quiet-zone procedure. Gate machinery unchanged —
  this build is model selection; `gate --v2` continues to read the deployed
  model dir.

## 7. Non-goals

Book-depth features; regime conditioning; queue-position fill modeling; any
gate-criteria change; Track B changes; retraining the incumbent.

## 8. Verification

- TDD throughout. Hand-computed feature fixtures: known print sequences →
  exact expected values for every feature, including empty-market, no-prior-
  market, and single-print edge cases.
- Leak test: feature builder called at `t` must produce identical output
  whether or not prints ≥ `t` exist in the DB.
- Parity test: same (ticker, minute) computed via the dataset-builder path
  and the replay/live path yields an identical feature vector.
- Pinning test: `train` refuses `models/holdout/` as an output dir.
- Real runs: train both models; single holdout evaluation per model; all
  numbers reported honestly, whatever they say, with the pre-registered
  criteria checked explicitly in the report.
