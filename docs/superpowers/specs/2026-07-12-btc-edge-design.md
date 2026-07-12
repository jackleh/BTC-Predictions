# BTC-Edge — 15-Minute BTC Event-Contract Predictor

**Date:** 2026-07-12
**Status:** Approved by user (design review 2026-07-12)

## Goal

Every 15 minutes at :00/:15/:30/:45, predict whether BTC's price at the next
mark will be higher or lower than its price now, as a **calibrated
probability**, and trade the matching Kalshi event contract when the model's
probability diverges from the contract price by more than fees + spread.

Profit comes from calibration gaps versus the contract price, not from raw
directional accuracy: if the model says 58% and YES asks 52¢, that is the
edge. The app trades only when expected value after fees clears a threshold.

## Decisions made during design review

| Decision | Choice |
|---|---|
| Venue | Kalshi (direct API) |
| Execution mode | Paper-trade first; live mode is a config flag, gated |
| Model | XGBoost on engineered price features, isotonic calibration |
| Runtime | Always-on asyncio daemon on this Mac, managed by launchd |
| Architecture | Single modular daemon (approach A) + Kalshi orderbook capture from day one |

## Live-money gate

Paper trading converts to live only when **all** of the following hold:

1. ≥ 14 days of continuous paper trading
2. ≥ 300 settled paper trades
3. Positive net P&L after real Kalshi fees
4. Brier score better than the market-implied baseline (Kalshi price as forecast)

Failing the gate is a valid outcome. The app keeps paper trading or we revisit
features. No manual override that skips the gate.

## Components

### Collector
- Every minute: BTC 1m candles from Coinbase (primary) and Binance
  (cross-check) via REST.
- Around each mark: snapshots of the active Kalshi 15-min BTC market — best
  bid/ask for YES/NO, last price, volume, orderbook depth.
- All writes go to SQLite. Capturing Kalshi quotes from day one builds the
  historical quote record that public sources lack.

### Features
- Pure functions: candles in → feature vector out. Multi-lookback returns,
  realized volatility, momentum, position-in-recent-range, time-of-day,
  day-of-week, volatility regime.
- **Price-only by design** so the model trains on 5+ years of free Binance 1m
  history (Kalshi didn't exist for most of it). Kalshi-derived features (order
  flow, implied probability) are a later enhancement once we have our own
  captured history; they enter the decision layer, not the model, until then.

### Model
- XGBoost binary classifier; target = `close(t+15m) > close(t)`.
- Isotonic calibration on a held-out window; walk-forward validation only
  (no random splits — leakage).
- Nightly recalibration job inside the daemon; full retrain on demand via CLI.

### Decision engine
- The only module that sees Kalshi prices. Computes EV per side:
  model probability vs YES ask and NO ask, minus Kalshi's real per-contract
  fee formula and any spread cost.
- Trades only if EV ≥ configurable threshold (default 2¢/contract).
- Sizing: fractional Kelly, capped by max contracts and max bankroll %.
- Risk controls: max daily loss halt, consecutive-loss halt, kill-switch file
  (touch a file → daemon stops trading, keeps collecting).
- Skips the window when: spread too wide, book too thin, data sources
  disagree, or any input is stale.

### Broker interface
- `Broker` protocol with two implementations:
  - `PaperBroker`: fills at the real Kalshi ask (taker), charges the real
    Kalshi fee formula, settles against Kalshi's actual reported market
    result fetched after the mark.
  - `KalshiBroker`: real orders via Kalshi REST v2 (RSA-signed requests).
- `mode: paper | live` in config is the only switch. Live requires the gate
  (above) to have passed, recorded in config by hand.

### Scheduler
- asyncio daemon; launchd keeps it alive across crashes and reboots.
- Shortly after each mark, once the interval's strike is known: fetch the
  freshest Kalshi quote, build features from latest candles, predict, decide,
  log. Entry delay after the mark is a tunable (default 5 seconds).
- Predictions are always logged before outcomes are knowable. A missed window
  is recorded as a gap — never backfilled.

### Storage (SQLite)
Tables: `candles`, `kalshi_quotes`, `predictions`, `trades`, `settlements`,
`gaps`, `daily_summary`.

### Reporting
- `report` CLI: net P&L, hit rate, Brier vs market baseline, calibration
  table, daily breakdown, gap count.

### Backtest harness
- Replays historical candles through the same feature + model code used live.

## Two-stage validation (honesty constraint)

1. **Backtest (model skill):** on years of 1m history, the model must beat
   no-skill (50/50) and simple momentum baselines on Brier score and
   calibration. This proves the model is not noise. It cannot prove
   profitability, because historical Kalshi quotes for these markets are not
   publicly available in useful depth.
2. **Paper trading (edge):** against live Kalshi quotes, per the live-money
   gate above. This is the only evidence that counts for going live.

## Error handling

| Failure | Behavior |
|---|---|
| Mac asleep / missed mark | Log gap row, skip window, resume cleanly |
| Coinbase vs Binance divergence beyond threshold | Skip window, log |
| Kalshi API down at decision time | Skip window, log |
| Crash | launchd restarts; on startup reconcile unsettled paper positions from Kalshi results |
| Clock drift | NTP-synced wall clock; every decision row carries its timestamp |

## Testing

TDD throughout (superpowers test-driven-development):
- Feature functions: golden-fixture tests (fixed candles → exact vector).
- Fee math, Kelly sizing, EV decision logic: unit tests with hand-computed cases.
- PaperBroker fill/settlement simulation: unit tests.
- Walk-forward backtest is a validation activity, not a CI test.

## Stack

Python 3.12 + uv, xgboost (libomp already fixed on this machine), httpx,
SQLite (stdlib), cryptography (Kalshi RSA request signing), pytest.
Project root: `~/BTC-Edge`.

## Prerequisites / open items

- **Kalshi account + API key** (user action; needed even for paper mode to
  read market data).
- **Series discovery at build time:** confirm via the Kalshi API which BTC
  up/down series are currently listed (15-min vs hourly) and the exact series
  ticker + settlement source. Horizon is a config value; if 15-min contracts
  are not listed, the same app runs on hourly.
- Confirm the exact current Kalshi fee formula from their docs during
  implementation and encode it in one tested function.
