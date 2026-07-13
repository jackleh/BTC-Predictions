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

Going live requires **both** validation tracks to pass:

**Track A — historical replay** (real captured Kalshi quotes + results):
1. Profitable net of real Kalshi fees over ≥ 3 months of replayed history
2. Brier score better than the market-implied baseline over that window

**Track B — paper trading** (live quotes, honest fill test):
1. Continuous paper trading: 14 days / ≥ 300 settled trades normally,
   **shortened to 7 days / ≥ 150 settled trades if Track A passed strongly**
   (profitable in each of the 3 replayed months, not just in aggregate)
2. Positive net P&L after real Kalshi fees
3. Brier score better than the market-implied baseline (Kalshi price as forecast)

Failing either gate is a valid outcome. The app keeps paper trading or we
revisit features. No manual override that skips the gate.

## Components

### Collector
- Every minute: BTC 1m candles from Coinbase (primary) and Binance
  (cross-check) via REST.
- Around each mark: snapshots of the active Kalshi 15-min BTC market — best
  bid/ask for YES/NO, last price, volume, orderbook depth.
- **Historical backfill:** one-time (then incrementally topped-up) pull of all
  settled Kalshi 15-min BTC markets via the Kalshi API — market metadata,
  minute-level candlesticks (YES price OHLC, bid/ask), and final results.
  This is the dataset for the historical-replay validation track and the
  move-distribution analysis.
- All writes go to SQLite. Live capture from day one extends the same record.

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
- Label rule: close(t+15m) >= close(t) — ties settle YES per live Kalshi rules (Task 5 discovery).
- Isotonic calibration on a held-out window; walk-forward validation only
  (no random splits — leakage).
- Nightly recalibration job inside the daemon; full retrain on demand via CLI.

### Decision engine
- The only module that sees Kalshi prices. Computes EV per side:
  model probability vs YES ask and NO ask, minus Kalshi's real per-contract
  fee formula and any spread cost.
- Trades only if EV ≥ configurable threshold (default 2¢/contract).
- Sizing: config parameter `kelly_sizing: on | off`.
  - **on:** fractional Kelly from model edge, capped by max contracts and max
    bankroll %.
  - **off:** flat stake — a fixed, configurable number of contracts per trade.
  - Caps (max contracts, max bankroll %, daily loss) apply in both modes.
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

### Move-distribution analysis
- From captured history: the empirical distribution of 15-minute BTC moves —
  average/median magnitude, split by time-of-day and volatility regime.
- Uses:
  1. A **volatility-baseline model**: P(close > strike) computed from the
     empirical move distribution given current conditions. XGBoost must beat
     this baseline, not just 50/50, to prove it adds signal.
  2. Each interval, the app logs the strike (what the closing price needs to
     beat) alongside the typical move size for that time-of-day/regime, so
     every decision row shows how far price needed to travel vs how far it
     usually does.

### Backtest / replay harness
- **Price backtest:** replays historical candles through the same feature +
  model code used live (model skill on 5+ years of data).
- **Kalshi historical replay:** replays the backfilled Kalshi quote history
  through the same feature + model + decision + fee code, settling each
  simulated trade with the market's actual recorded result. Same code path as
  live — only the data source differs.

## Three-stage validation (honesty constraint)

1. **Price backtest (model skill):** on years of 1m history, the model must
   beat no-skill (50/50), simple momentum baselines, and the
   volatility-baseline model on Brier score and calibration. Proves the model
   is not noise; cannot prove profitability.
2. **Kalshi historical replay (Track A):** simulated trading against real
   historical Kalshi quotes with real settlements and real fees. Proves the
   edge existed historically. Limitation, stated plainly: replay assumes our
   orders fill at the historical ask without moving the market.
3. **Paper trading (Track B):** against live Kalshi quotes, per the
   live-money gate above. The honest fill test; both tracks are required to
   go live.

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
- **Backfill depth check:** confirm at build time how far back Kalshi's
  candlestick history goes for the BTC series. If less than 3 months exists,
  Track A's window is "all available history" and the shortened-paper option
  does not apply until 3 months have accumulated (backfill + our own capture).
