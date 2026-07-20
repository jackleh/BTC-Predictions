# Candidate model generation (Spec 2): train variant models, bar them on backtest, feed the competition

**Date:** 2026-07-20
**Status:** approved (user, 2026-07-20 — decisions captured below)
**Scope:** Spec 2 of 2, landing on the same branch/PR as the Spec 1 harness.
Spec 1 built the competition harness (challenger tables, grid loader, per-book
execution, leaderboard, promote). This spec generates the actual candidate
model versions that enter it.

## What it is

A three-stage pipeline — `btc-edge candidates <train|eval|register>` — that
trains a grid of model variants into `models/candidates/<name>/`, replays them
head-to-head against the incumbent on an identical out-of-sample window, and
appends the survivors to `challengers.toml` so the live paper competition
(Spec 1) judges them for real.

### Decisions (user, 2026-07-20)

- **What varies (harness-compatible axes only):** XGBoost hyperparameters,
  training-window length (`train_days`), feature **subset** presets of the
  current V2 set, and shrink on/off. No new engineered features and no
  harness/daemon changes — a subset-trained model reads its own names from the
  harness's shared feature vector as-is.
- **Backtest bar (head-to-head):** a candidate enters the competition only if,
  on the identical replay window with identical knobs:
  `pnl > incumbent_replay_pnl AND pnl > 0 AND
  brier_traded_model < brier_traded_price`.
- **Survivor entry:** one `[[challenger]]` block per survivor, **no knobs**
  (incumbent policy — clean model-vs-model comparison), own `model_group`.
  Widening a strong survivor into a policy grid stays manual.

## Non-destructiveness (same contract as Spec 1)

- All new logic in a new `src/btc_edge/candidates.py`; one new CLI parser.
- The ONLY touch to existing code paths: `model.train` gains
  `params: dict | None = None`, merged over the module `_PARAMS`
  (`_PARAMS | params`) in both the fold loop and the final fit. Default `None`
  keeps behavior byte-identical; every existing caller is unchanged and the
  existing model tests must pass unmodified.
- No daemon, scheduler, harness, leaderboard, or promote changes. Survivors
  flow through the existing `challengers.toml` loader.
- The pinned holdout stays pinned: the existing `_refuse_holdout_dir` guard
  applies to every candidate output path; candidates train and evaluate
  without ever reading or writing `models/holdout`. The eval window is a lab
  replay window, not the pinned holdout — dozens of candidate evaluations must
  not burn the holdout through repeated peeking.

## `candidates.toml` — the variant grid

Mirrors `challengers.toml`'s declaration style (reuses the same axis-expansion
approach: deterministic, stable, unique names; duplicates raise):

```toml
[candidates]
eval_days = 21          # OOS replay window; candidates train up to now - eval_days

[[grid]]
name_prefix = "cand"
axes = { max_depth = [3, 7], learning_rate = [0.03, 0.10], train_days = [180, 540] }
# -> 8 candidates, names like cand-md7-lr0.1-td540

[[candidate]]           # explicit one-offs (e.g. feature-subset variants)
name = "cand-prices"
features = "prices"
```

Per-candidate fields (grid axes or one-off keys):

- **Hyperparameters** — whitelisted to the keys of `model._PARAMS`
  (`n_estimators`, `max_depth`, `learning_rate`, `subsample`,
  `colsample_bytree`); an unknown hyperparam key raises at load (same
  fail-loudly discipline as `challengers.toml`).
- **`train_days`** — walk-forward training-window length passed to
  `model.train` (existing parameter).
- **`features`** — a named preset, validated against the preset table:
  `"v2"` = full `V2_FEATURE_NAMES` (default); `"prices"` =
  `features.FEATURE_NAMES` only (the 14 price/time features, no
  market-anchored features). Presets are strict subsets of the V2 vector, so
  every candidate is compatible with the harness's shared features and with
  `replay_v2`'s sample assembly. (Flow features are not in the deployed V2
  set and are out of scope.)
- **`shrink`** — bool, default false. True fits a deviation-shrinkage map for
  this candidate using the existing recipe (`model.train(..., oof_out=...)` →
  `d = p_cal − market_mid`, `resid = y − market_mid` →
  `shrink.fit_deviation_map(d, resid, n_oof, pin_ts=cutoff)` →
  `shrink.save_map` into the candidate dir). If the candidate's fold
  structure yields **< 1000 OOF rows**, the model still trains but the shrink
  fit is skipped LOUDLY (recorded in the stage output and in
  `results.json`) — never a silent half-artifact. Note: `"prices"`-preset
  candidates cannot use `shrink=true` (the recipe needs `market_mid` in the
  feature matrix); that combination raises at load.

Validation at load (before any training): duplicate/unsafe names, unknown
hyperparam keys, unknown preset, empty axes, `prices+shrink` — all raise.

## Stage 1: `btc-edge candidates train`

- Expands the grid; trains each candidate into `models/candidates/<name>/`
  via `dataset_v2.build_v2(conn, stats, max_close_ts=cutoff)` +
  `model.train(X, y, ts, out_dir, feature_names=<preset>,
  train_days=<axis>, params=<hyperparams>)`.
- **Shared cutoff discipline:** every candidate trains on data up to the same
  `cutoff = now − eval_days` (from `[candidates].eval_days`). This single
  cutoff is what makes the eval window honest for the whole batch at once.
  The cutoff is stored in `models/candidates/batch.json` (cutoff, eval_days,
  candidate list) when the stage starts; `eval` refuses to run against a
  batch whose cutoff it can't read.
- **Idempotent/resumable:** a candidate dir already containing `model.json`
  is skipped (printed as skipped), so a crashed batch resumes where it left
  off. `--retrain` forces a fresh train of everything.
- Feature-subset training: `build_v2` returns the full V2 matrix; the stage
  selects the preset's columns before calling `model.train` with the preset's
  `feature_names` (so `meta.json` records exactly the names the model needs —
  which is all `Model.predict_p_up` reads at inference).

## Stage 2: `btc-edge candidates eval`

- Replays the **incumbent (`cfg.models_v2_dir`) and every trained candidate on
  the identical window** — `[cutoff, latest settled market]`, prints
  fill-mode, the incumbent's current knobs (one shared `Config`) for every
  model. Policy held constant; only the model varies.
- Replay bounds: `replay_v2.run_maker_replay` already accepts
  `min_close_ts`/`max_close_ts`, and its internal boundary is
  `max(train_end + horizon, min_close_ts)`. The stage passes the same
  explicit `min_close_ts = cutoff + horizon` and a fixed
  `max_close_ts` (latest settled close at eval start) to EVERY run —
  without the common `min_close_ts`, the incumbent (older train-end) would
  replay a longer window and the comparison would be invalid; the fixed
  `max_close_ts` keeps a long batch's windows identical end-to-end.
- Writes `models/candidates/results.json`: the window, the incumbent baseline
  metrics, and per-candidate `{pnl_cents, brier_traded_model,
  brier_traded_price, n_traded, orders_placed/filled, shrink_skipped,
  passes_bar}`.
- Prints a ranked table (by pnl) with each candidate's bar verdict.
- **The bar** is a pure function `passes_bar(cand, incumbent) -> bool`:
  `cand.pnl_cents > incumbent.pnl_cents AND cand.pnl_cents > 0 AND
  cand.brier_traded_model < cand.brier_traded_price` (both Briers non-None;
  `n_traded == 0` fails the bar).
- Candidates whose replay errors are recorded as failed (loudly) without
  aborting the batch; the incumbent's replay failing aborts eval (no baseline
  → no bar).

## Stage 3: `btc-edge candidates register`

- Reads `results.json`; for each candidate with `passes_bar == true`, appends
  to `challengers.toml`:

  ```toml
  [[challenger]]
  name = "cand-md7-lr0.1-td540"
  model_group = "cand-md7-lr0.1-td540"
  models_dir = "models/candidates/cand-md7-lr0.1-td540"
  ```

  (No `knobs` — incumbent policy, per the survivor-entry decision.)
- **Idempotent:** names already present in `challengers.toml` are skipped.
  The append is validated by re-running `load_challengers` on the result
  BEFORE the file is replaced (temp-file + validate + atomic replace, the
  same pattern `update_config_file` uses) — a register can never leave a
  `challengers.toml` the daemon would refuse to load.
- Prints what it added and reminds the operator to restart the daemon.
  Nothing auto-registers; the operator runs this stage deliberately.

## Files touched / added

- **New:** `src/btc_edge/candidates.py` — grid loader/validation, the three
  stages, `passes_bar`, results-JSON read/write.
- **New:** `candidates.toml` — starter: the 8-candidate grid above plus
  `cand-prices` (9 total; modest on purpose — minutes-per-candidate training).
- **Edited (additively):** `src/btc_edge/model.py` — `params: dict | None`
  override on `train` (default-None, byte-identical). `src/btc_edge/cli.py` —
  one `candidates` parser with a positional `stage` in
  `{train, eval, register}` (+ `--retrain` for train stage).

## Testing

- Grid expansion + validation: hyperparam whitelist, preset validation,
  `prices+shrink` raises, duplicate names, deterministic naming.
- `model.train` params override: merged params reach the classifier; the
  default path is byte-identical (existing model tests pass unmodified).
- Cutoff discipline: train stage passes `max_close_ts=cutoff` and records
  `batch.json`; eval refuses without it.
- `passes_bar`: boundary cases (pnl equal to incumbent fails; pnl positive but
  below incumbent fails; Brier tie fails; `n_traded == 0` fails).
- Train-stage idempotency: existing `model.json` dir skipped; `--retrain`
  retrains.
- Eval orchestration through a seam (fake replay results): ranking, baseline
  handling, per-candidate failure recorded without aborting, incumbent
  failure aborting.
- Register: appends exactly the survivors, idempotent on re-run, output file
  re-validated via `load_challengers` before replace, atomic (original intact
  on validation failure).
- Holdout guard: any candidate path resolving into `models/holdout` refuses.
- Shrink path: `oof_out` recipe fits and saves a map when OOF rows suffice;
  < 1000 rows → model trained, shrink skipped loudly, recorded.
- Training in tests uses tiny synthetic matrices (the existing
  `test_model.py` pattern) so the suite stays fast.

## Out of scope

- New engineered features / `dataset_v3` / flow features (explicitly rejected
  for Spec 2 — harness-compatible axes only).
- Auto-widening a survivor into a policy grid; auto-promotion; any scheduler,
  harness, leaderboard, or promote change.
- Scheduled/automated retraining cadence (the pipeline is operator-run).
