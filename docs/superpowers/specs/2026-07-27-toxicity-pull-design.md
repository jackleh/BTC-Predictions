# Toxicity-pull quoting — design (approved 2026-07-27)

## Problem & evidence

The kF maker book's net loss (−4.58¢/trade, n=2,000) approximately equals its
average fill-vs-mid cost (−4.48¢): the book's bleed IS adverse selection, not
prediction error. The 2026-07-27 diagnostic (`analysis/fills/diagnose.py`,
commit 5ca3e6f) showed fill toxicity is predictable *before* the fill:

- Signed 60s pre-fill mid drift separates winners from losers:
  diff +0.0373 [+0.0292, +0.0453] (pooled kF, n=2,016). Losing fills follow
  ~5 prob-points of adverse drift.
- Signed spot 1-minute momentum: diff +1.16bps [+0.88, +1.44].
- Post-fill drift confirms continuation (the classic picked-off signature).
- Book imbalance separated only in pooled data, not the single book —
  EXCLUDED from this design.

In-sample counterfactuals (v2-mm5.0-kF): pull-if-drift<−0.02 flips the book
−$10.46 → +$10.03; pull-if-mom<−2bps keeps 69% of volume at +$3.59. Those
thresholds are post-hoc; this feature exists to test them OUT-OF-SAMPLE as
challenger books. **No threshold search in this build — 0.02 and 2.0 are
frozen.**

## Config knobs (both default-off; incumbent byte-identical by default)

```python
# config.py, Config dataclass
toxicity_pull_drift: float = 0.0    # prob units; 0 disables
toxicity_pull_mom_bps: float = 0.0  # bps; 0 disables
```

Semantics: a resting side is **toxic** when its signed signal is worse than
−threshold (signals signed so positive = toward that side = favorable).
Both knobs join `UI_EDITABLE` (so Settings/`promote` can write them) and the
`_FIELD_TYPES` challenger-knob surface (automatic via dataclass fields).

## New module: `src/btc_edge/toxicity.py`

```python
def raw_signals(conn, ticker, now_ts, mid_now, ret_1m) -> tuple | None:
    """(drift_toward_yes: float, mom_bps_toward_yes: float) or None.

    drift = mid_now - mid_prev, where mid_prev is the mid of the quote row
    nearest ts in [now_ts-120, now_ts-45] anchored at now_ts-60 (identical
    windows to analysis/fills/diagnose.py). mom_bps = ret_1m * 1e4.
    Returns None when no valid prior quote exists (just-listed market,
    degenerate book) -- caller treats None as NO PULL (fail-open)."""

def toxic_sides(raw, cfg) -> set[str]:
    """Subset of {"yes", "no"}. Pure. Empty when raw is None or both knobs
    are 0. For each side s: signed = raw value if s == "yes" else -value;
    s is toxic if (cfg.toxicity_pull_drift > 0 and signed_drift <
    -cfg.toxicity_pull_drift) or (cfg.toxicity_pull_mom_bps > 0 and
    signed_mom < -cfg.toxicity_pull_mom_bps)."""
```

Disabled fast-path: when BOTH knobs are 0 for every consumer of a tick, the
scheduler skips `raw_signals` entirely (no DB read). The signal is computed
**once per market tick** in the scheduler and passed into each book —
20 books share one lookup.

## Integration

**Challenger path (`challengers.run_maker_book`)**: new parameter
`tox_raw=None`. In step 7 (maker diff), before applying `desired_orders`
actions: compute `toxic = toxicity.toxic_sides(tox_raw, cfg)`; cancel any
open resting order whose side is toxic; suppress (skip) any `place` action
on a toxic side. When a placement was suppressed and nothing else was placed,
record a prediction view with `reason="toxicity_pull"` — every suppressed
quote becomes a scored counterfactual row for later evaluation.

**Incumbent path (`scheduler.quote_iteration` maker section)**: same filter,
same helper. Knobs default 0.0 → no behavior change until explicitly set in
config.toml (promotion path). The scheduler computes `tox_raw` once per
market tick iff any active cfg (incumbent or challenger) has a knob > 0.

**Taker path: untouched.** The evidence is about maker fills. Out of scope.

## challengers.toml — 15 new books, group `v2tox`

```toml
# drift-only and drift+mom (10 books)
[[grid]]
model_group = "v2tox"
models_dir = "models/v2"
enabled = true
axes = { maker_margin_cents = [1.0, 2.0, 3.0, 4.0, 5.0], kelly_sizing = [false], toxicity_pull_drift = [0.02], toxicity_pull_mom_bps = [0.0, 2.0] }

# momentum-only (5 books)
[[grid]]
model_group = "v2tox"
models_dir = "models/v2"
enabled = true
axes = { maker_margin_cents = [1.0, 2.0, 3.0, 4.0, 5.0], kelly_sizing = [false], toxicity_pull_drift = [0.0], toxicity_pull_mom_bps = [2.0] }
```

The existing 5-book kF grid stays untouched as margin-matched controls.
No off/off cell (it would duplicate the controls).

## Success criteria & evaluation

Run ≥2 weeks, until pull books have ≥300 settled on-book trades each. A
variant earns promotion consideration when it beats its margin-matched kF
control on net P&L with consistent sign across margins (leaderboard rollup,
same gate_flag bar as everything else). Promotion via existing
`btc-edge promote` (knobs whitelisted). The `reason="toxicity_pull"` rows
enable a supplementary counterfactual: score suppressed quotes against
settlement to measure what the pull avoided.

## Testing

- Unit (`tests/test_toxicity.py`): per-side sign semantics; both-knobs-zero →
  empty set; raw None → empty set (fail-open); drift-only and mom-only
  configurations; threshold boundary (signed == −threshold is NOT toxic,
  strictly-less-than pulls).
- Invariance: knobs at default → `toxic_sides` returns empty without a DB
  read; existing incumbent/challenger behavior byte-identical (existing
  `test_incumbent_invariance` continues to pass unmodified).
- Integration: `run_maker_book` with a toxic side cancels that side's open
  order, suppresses placement, records `reason="toxicity_pull"`; the
  non-toxic side still places.
- Restart-safe by construction: no new state; signals derive from the quotes
  table each tick.

## Out of scope (recorded, not forgotten)

- Book-imbalance signal (didn't separate on the single book).
- Taker-path gating.
- Replay/gate simulation of the pull (challenger books are live-paper).
- Threshold sweeps (frozen at 0.02 / 2.0 until the out-of-sample verdict).
