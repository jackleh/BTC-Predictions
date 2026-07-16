# Demo ops canary: rehearse the real order path, record only anomalies

**Date:** 2026-07-16
**Status:** approved (user, 2026-07-16 — "hookup the demo app just for preparing
for prod problems... shouldn't even track wins or P/L")
**Probe verdict (same day):** demo lists KXBTC15M with a live current-interval
market, junk prices (yes 1/3), real bot trade flow, working auth ($149.74 demo
balance). Canary is viable.

## What it is

A second daemon (`env = "demo"`, `mode = "live"`, its own DB) running the
production signal pipeline against the Kalshi demo exchange. Its ONLY output
is an operational anomaly log. Explicitly NOT tracked or displayed: P&L, wins,
Brier, anything money-shaped. Demo economics are meaningless (thin bot-traffic
book); the value is the first-ever real execution of the live order path —
auth, place, cancel/replace at the real 30s cadence, rate limits, fill
reconciliation, halt-driven cancel_all. Expected findings: none. Any finding
is critical (the fabricated-fills class of bug, found once before in review).

The prod paper daemon and the go-live gate are untouched: the money book
remains the economics evidence; the canary can never write to the prod DB.

## ops_events

New table in the (demo) DB:

```sql
CREATE TABLE ops_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts INTEGER NOT NULL,
  env TEXT NOT NULL,            -- 'demo' (schema ready for prod later)
  ticker TEXT,                  -- nullable: client-level events have none
  kind TEXT NOT NULL,
  detail TEXT                   -- JSON blob: error text, latency, counts
);
```

Kinds (critical ⇒ push notification via notify.notify, once per kind per
UTC hour to avoid storms):

| kind | source | critical |
|---|---|---|
| `order_rejected` | engine.place create_order error | yes |
| `cancel_failed` | engine cancel error | yes |
| `unreconciled_fill` | poll_fills sees a fill with no matching live order | yes |
| `stuck_order` | order still resting after market close + grace | yes |
| `rate_limited` | HTTP 429 anywhere in the client | no (counted) |
| `api_error` | HTTP 5xx / timeout / transport error | no (counted) |
| `partial_fill` | fill qty < order qty at terminal state | no (informational) |

Instrumentation points:
1. `kalshi.KalshiClient` — one wrapper around the request path classifying
   429/5xx/timeouts. The client gains an optional `ops_hook` callable
   (`(kind, ticker, detail) -> None`); default None keeps every existing
   caller byte-identical.
2. `live_engine` — order placement rejects, cancel failures, unreconciled
   fills (fill row whose order_id is unknown), partial-fill terminal states.
   Same optional hook pattern.
3. `scheduler` — wires the hook to a store-backed recorder when
   `cfg.mode == "live"`; detects stuck orders during window-end cleanup
   (resting order whose market close_ts + 120s has passed).

## ops-report

`btc-edge ops-report [--hours 168]`: counts by kind over the trailing
window, newest critical events verbatim, exit code 1 if any critical events
occurred (cron/scripting-friendly). Zeros = healthy = the expected outcome.

## Deployment

- `config-demo.toml`: env=demo, mode=live, db_path=data/btc_edge_demo.db,
  execution=maker (live is maker-only by design), same thresholds as prod
  (margin 10 / min_ev 10 / shrink scale via shared models/v2), bankroll
  $100-scaled caps.
- `launchd/com.jackleh.btc-edge-demo.plist`: mirrors the prod plist, sources
  `~/.kalshi/btc-edge-demo.env`, runs `btc-edge run --config config-demo.toml`.
- Separate DB ⇒ the demo daemon needs its own price candles (its coinbase
  poll loop populates them) and reads shared model artifacts (read-only).

## Success criteria / exit

Run alongside the Track B gate accumulation (7+ days). Healthy = zero
critical events for the whole span, with nonzero placed/cancelled order
counts proving it actually exercised the path. Any critical event blocks
go-live until root-caused. The canary retires when real-money trading starts
(or graduates into a prod ops monitor using the same table — out of scope).

## Non-goals

- No P&L, win-rate, Brier, or ledger surface for demo anywhere (dashboard
  included). The existing env-tagged live_orders panel may show resting demo
  orders; that is order-state, not economics, and stays.
- No changes to gate criteria in this change-set (the "N clean ops days"
  criterion becomes a manual checklist item for now).
- No prod instrumentation activation (hook wired only in live mode; paper
  daemon behavior byte-identical).
