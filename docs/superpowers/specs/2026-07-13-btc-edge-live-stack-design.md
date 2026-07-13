# BTC-Edge Live Trading Stack — Demo-First

**Date:** 2026-07-13
**Status:** Direction approved by user (roadmap review 2026-07-13); spec review pending
**Extends:** v1 spec (2026-07-12), V2 maker spec (2026-07-13). Gate rules unchanged.

## Goal

Build the complete real-money trading stack now and prove it end-to-end
against **Kalshi's demo environment** (real API, fake money), so that if/when
the two-track gate passes, going live on real money is a single config flip
on battle-tested code. Design point: **$100 starting bankroll**.

Real money remains blocked by the unchanged gate (Track A ≥90-day profitable
replay with model Brier < market; Track B on-book paper record). Nothing in
this build weakens it. The final flip (funding, first verification order,
`env="prod"` + `mode="live"` + `[gate] passed=true`) is performed by the
user, by hand.

## Decisions made during roadmap review

| Decision | Choice |
|---|---|
| Build order | Full live stack now, verified on demo, ahead of gate evidence |
| Bankroll design point | $100 (`bankroll_cents=10000`); live daily loss cap default $10 (`max_daily_loss_cents=1000` recommended for live config) |
| Gate | Untouched; enforced for real money only (demo is fake money) |
| Live maker model | Same quoter/decision code as paper — orders become real; no forked logic |

## Environments

New config knob `env = "prod" | "demo"` (default `"prod"`):

- **prod:** `api.elections.kalshi.com/trade-api/v2` — current behavior.
- **demo:** `demo-api.kalshi.co` family (exact base verified at build time
  from Kalshi docs; v1 discovery recorded `external-api.demo.kalshi.co`).
  Credentials from `~/.kalshi/btc-edge-demo.env`
  (`KALSHI_DEMO_API_KEY_ID` / `KALSHI_DEMO_PRIVATE_KEY_PATH`); the loader
  picks the env-matching pair. **User action required: create a Kalshi demo
  account + API key before the demo smoke task.**

Gate enforcement becomes env-aware: `mode="live"` requires `gate_passed`
**only when `env="prod"`**. Demo live-mode runs freely — that's its purpose.
KILLSWITCH and all risk caps work identically in both envs.

## Components

### 1. Live order engine (the core build)

A `LiveMakerBroker` executing the SAME quoter decisions that paper uses —
`quoter.desired_orders` output becomes real order actions:

- **Place:** POST limit order (body shape verified against demo — the
  never-live-verified `create_order` gets its real test here, first task).
- **Cancel / replace:** on reprice, cancel-then-place (never naked replace);
  at most one working order per side per market (same invariant as paper).
- **State:** new `live_orders` table mirroring `paper_orders` +
  `kalshi_order_id`, `env` columns; every transition recorded.
- **Fills:** poll Kalshi's fills endpoint (shape discovered on demo);
  partial fills tracked exactly like paper's `record_order_fill`; trades
  rows written with `mode="live"` and real fill prices/fees from the API —
  never assumed from our limit price.
- **Reconciliation:** periodic positions/fills sync; discrepancies between
  our state and the API's are logged loudly and resolved in the API's favor.

### 2. Crash safety (non-negotiable invariants)

- **Startup:** fetch all open orders from the API for our series; cancel
  everything (orders are beliefs, not commitments — same doctrine as paper).
- **Shutdown (SIGTERM from launchd):** best-effort cancel-all before exit.
- **Watchdog:** if order placement succeeds but the ack is lost (timeout),
  next reconcile pass adopts-or-cancels by `client_order_id` lookup —
  placement is idempotent via deterministic client IDs (`be-{prediction_id}`).

### 3. Safety rails extended to live

- `risk_state_from_db` filters by mode: live halts read live on-book trades
  only; paper history can never trip (or mask) a live halt.
- **Money-book semantics carry over:** when the live cap trips, real orders
  are cancelled and real placement stops (money flow halts — for real), while
  the daemon continues paper off-book model testing. Live account = money
  book; paper = model record. Same architecture, now with real dollars.
- **Depth-capped sizing:** live contracts ≤ min(size_for(...), 25% of the
  displayed best-bid size on our side) — never be most of the book at $100
  scale (in practice the $5/trade cap usually binds first).
- **Balance guard:** on live startup, fetch API balance; refuse to trade if
  balance < 80% of configured bankroll_cents (config drift protection).

### 4. Observability

- macOS notification (osascript, best-effort) on: live order placed, live
  fill, halt tripped, reconcile discrepancy, daemon start in live mode.
- `btc-edge health` CLI: daemon liveness (log mtime), open orders (ours vs
  API's), today's both-books P&L, env/mode/gate banner.
- UI: env badge site-wide (DEMO amber / PROD LIVE red when applicable);
  trades table already badges LIVE $; live_orders surface on the Money page.

### 5. Config (live-relevant defaults)

`env="prod"`, `bankroll_cents` stays user-set (design point 10000),
recommended live overrides documented in config.toml comments:
`max_daily_loss_cents=1000` ($10/day at $100), `kelly_fraction=0.25`,
`max_contracts=100` (the 5%/bankroll cap ≈ $5/trade binds far earlier).
Unknown-key rejection already enforced.

## Verification (all on demo, fake money)

1. Unit/TDD throughout, as ever (fake KC for order engine; hand-computed
   fill/partial/cancel sequences).
2. **Demo discovery task:** create_order/fills/positions/balance real
   response shapes recorded in config.toml discovery notes (expect the
   dollar-string `_fp` conventions).
3. **Demo smoke (the acceptance bar):** daemon in `env=demo mode=live`
   through ≥3 intervals: places real demo resting orders, repricing observed,
   ≥1 fill reconciled with real fill price, position settles, cap trip
   cancels orders and flips to off-book paper, kickstart mid-interval
   recovers cleanly (startup cancel-all), KILLSWITCH hard-stops.
4. Paper mode regression: full suite green; paper behavior byte-identical
   when `env="prod" mode="paper"` (the running daemon is untouched until
   deploy, and its behavior must not change after).

## Explicitly out of scope

Real-money flip (user-owned, gate-gated, prod env only); model iteration
(order-flow features etc. — separate effort); multi-market; UI order entry
(the web app stays read-only and can never place orders).

## User actions checklist (in order, when asked)

1. Now-ish: create Kalshi demo account + demo API key → save per the
   credentials layout above (I'll give the exact commands, same hygiene as
   before).
2. After demo smoke passes + gate passes (if it does): fund real account
   with the amount you'd set as bankroll; place/authorize the 1-contract
   prod verification order; hand-edit config (`env`, `mode`, `[gate]`) and
   restart.
