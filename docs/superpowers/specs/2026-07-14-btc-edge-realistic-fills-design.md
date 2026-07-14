# BTC-Edge Realistic-Fill Replay + Gate Restructure

**Date:** 2026-07-14
**Status:** Feasibility verified (historical prints served back to ~2026-05-08); spec review pending
**Motivated by:** the V2 checkpoint's 99.8% candle-touch fill rate — the replay ROI
(+$4,413) is untrustworthy because touch ≠ fill. The live paper daemon already
fills honestly from real trade prints; this aligns Track A with that same
methodology, then restructures the gate so realistic ROI is primary.

## Components

### 1. Historical trade-print backfill
- `backfill-prints-history` CLI: for every settled KXBTC15M market, paginate
  `GET /markets/trades` (cursor) into the existing `trade_prints` table
  (idempotent via trade_id PK; WAL checkpoint at end; 404/retention-expired
  markets skipped and counted, like the candle refresh).
- Incremental top-up mode for newly settled markets (same command, re-run).
- Expected retention gap: markets before ~2026-05-08 (~2 days of the floor).

### 2. Print-based replay fills (`fill_mode="prints"`)
- `run_maker_replay(..., fill_mode="prints"|"candles")`, default **prints**;
  candles mode kept for comparison.
- Fill rule = the SAME semantics as the live paper engine (`fills.print_fill`):
  a resting order fills only from prints strictly AFTER its placement minute,
  aggressor on the opposite side (taker_side semantics as live-verified),
  price at-or-through ours; partial fills accumulate; capped by printed volume.
- One added conservatism knob: `replay_print_participation` (default 0.5) —
  we claim at most 50% of eligible printed volume (queue position is
  unknowable historically; claiming 100% of every eligible print is still
  optimistic). Sensitivity reported at 0.25/0.5/1.0.
- Markets lacking prints (retention gap) are skipped and counted, not
  candle-filled — no mixing of methodologies within one run.

### 3. Gate restructure (Track A criteria)
Track A (replay) becomes:
1. **Primary: realistic-fill ROI** — print-based replay P&L positive over a
   ≥90-day span (span rule unchanged).
2. **Supporting: traded-subset Brier** — over the trades the replay actually
   took, side-adjusted model probability must beat the entry price as a
   forecast (was: all-quoted-markets Brier vs mid). Rationale: aligns the
   calibration test with P&L relevance; still co-required as the
   anti-fake-ROI filter (luck can turn a P&L positive; it can't hold a
   traded-subset Brier advantage over a large sample).
- Track B unchanged. `gate --v2` uses print-mode replay. README updated with
  the reasoning (including why Brier remains co-required).

### 4. Honest reporting
- Replay output gains: fill rate under prints mode (expected to CRASH from
  99.8% — that is the point), participation sensitivity table, skipped
  (no-prints) market count, and side-by-side candles-vs-prints comparison for
  the same window so the fill-assumption impact is explicit and preserved.

## Non-goals
Queue-position modeling beyond the participation knob; changing Track B;
changing live/daemon behavior (this is replay/gate only — zero risk surface).

## Verification
TDD throughout; hand-computed print-fill sequences incl. placement-time
boundaries and participation cap; backfill idempotency; a real full-history
backfill run + real replay runs (both modes) with results reported honestly —
whatever they say.
