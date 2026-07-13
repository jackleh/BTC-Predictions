# BTC-Edge

BTC-Edge is a fully-automated trading bot for Kalshi's 15-minute Bitcoin
up/down markets (`KXBTC15M`). Every 15-minute mark it pulls a minute of
recent BTC price history from Coinbase (cross-checked against Kraken), builds
a feature vector, scores it with a walk-forward-trained, isotonic-calibrated
XGBoost model to get `p_up`, compares that against the live Kalshi quote and
a historical move-distribution baseline, and — if there's positive expected
value after fees and the risk limits allow it — places a Kelly- or
flat-sized paper (or, once gated, real-money) trade. A background loop
reconciles settled markets against open trades and a scheduler loop detects
and logs any missed marks. Everything is local: SQLite for storage, no
external services besides Coinbase/Kraken/Binance (price data) and Kalshi
(quotes, market data, order placement).

## Setup

```bash
uv sync
```

Requires Python 3.12+ (managed via `uv`) and a Kalshi account.

### Kalshi API key

1. In the Kalshi web UI, go to **Account → API Keys** and create a new key.
   Kalshi generates an RSA keypair and shows you the private key once —
   save it immediately.
2. Store the private key locally and lock down its permissions:

   ```bash
   mkdir -p ~/.kalshi
   # paste the downloaded PEM into ~/.kalshi/btc-edge.pem
   chmod 600 ~/.kalshi/btc-edge.pem
   ```
3. Put the key id (not the PEM contents) and the PEM path in an env file the
   daemon can source, e.g. `~/.kalshi/btc-edge.env`:

   ```bash
   KALSHI_API_KEY_ID=<your-key-id>
   KALSHI_PRIVATE_KEY_PATH=/Users/<you>/.kalshi/btc-edge.pem
   ```

   `chmod 600` that file too. Never commit it, print it, or echo its
   contents.

## One-time backfills, training, move stats

Run these once to populate `data/btc_edge.db` and `models/` before the
daemon has anything to score against:

```bash
source ~/.kalshi/btc-edge.env

# Bulk historical BTC-USD minute candles (Binance monthly archives) plus a
# recent-days top-up from Coinbase, e.g.:
uv run btc-edge backfill-prices --start 2026-01 --end 2026-06

# Settled Kalshi KXBTC15M markets + their candlesticks (idempotent; re-run
# periodically to extend coverage forward)
uv run btc-edge backfill-kalshi

# 15-minute move-distribution stats used for the baseline/typical-move logging
uv run btc-edge movestats

# Walk-forward train + isotonic-calibrate the model into models/
uv run btc-edge train
```

Sanity-check before going further:

```bash
uv run btc-edge replay      # Track A: historical replay P&L + Brier vs market
uv run btc-edge backtest    # price-only backtest vs baselines
uv run btc-edge gate        # prints overall=true/false and why
```

## Daemon install (launchd)

The daemon runs continuously, waking at each 15-minute mark, aligned via
`asyncio.sleep` to `now`. `launchd` (not a shell loop) owns the process so
it restarts on crash and on login, independent of any terminal session.

```bash
mkdir -p ~/BTC-Edge/logs
source ~/.kalshi/btc-edge.env
sed "s/FILL_ME_AT_INSTALL/$KALSHI_API_KEY_ID/" launchd/com.jackleh.btc-edge.plist \
  > ~/Library/LaunchAgents/com.jackleh.btc-edge.plist
chmod 600 ~/Library/LaunchAgents/com.jackleh.btc-edge.plist
launchctl load ~/Library/LaunchAgents/com.jackleh.btc-edge.plist
tail -f logs/daemon.log logs/daemon.err
```

Note: Python's `logging` module writes to stderr by default and the daemon
never overrides that, so in practice all operational log lines (collector
fetches, mark decisions, reconcile events) land in `logs/daemon.err`, not
`logs/daemon.log` — `daemon.log` stays empty in normal operation.
`daemon.err` is the one to `tail -f`; it is not itself a sign of failure.

The committed `launchd/com.jackleh.btc-edge.plist` keeps the
`FILL_ME_AT_INSTALL` placeholder in `KALSHI_API_KEY_ID` — it's an
install-time credential slot, not a bug; the `sed` step above fills it from
your sourced env without ever printing the key. `KALSHI_PRIVATE_KEY_PATH`
points at the PEM directly (a file path, not a secret value, so it's safe to
leave in the committed plist).

Useful commands once installed:

```bash
launchctl list | grep btc-edge     # confirm it's loaded/running (PID, last exit code)
launchctl unload ~/Library/LaunchAgents/com.jackleh.btc-edge.plist   # stop
launchctl load ~/Library/LaunchAgents/com.jackleh.btc-edge.plist     # (re)start
```

### Killswitch

Touch the file at `cfg.killswitch_path` (default `KILLSWITCH`, i.e.
`/Users/jackleh/BTC-Edge/KILLSWITCH`) to immediately halt new trading —
the decision engine checks for it every cycle and skips with a killswitch
reason. Remove the file (`rm KILLSWITCH`) to resume. The daemon itself keeps
running (collector, mark loop, reconciliation) either way; only new trade
placement is gated.

```bash
touch KILLSWITCH   # halt
rm KILLSWITCH       # resume
```

### Reports and the go/no-go gate

```bash
uv run btc-edge report   # paper-trading summary: span, settled trades, wins,
                          # net P&L, Brier (model vs market), missed marks
uv run btc-edge gate     # evaluates both validation tracks; exits 0 iff overall=true
```

### Going live

Live mode requires **both** validation tracks to pass:

- **Track A** (historical replay): positive P&L over ≥3 distinct months and
  model Brier score better than the market's, using `uv run btc-edge
  replay`.
- **Track B** (paper trading): ≥7 days/150 settled trades (if Track A was
  "strong" — every month profitable) or ≥14 days/300 settled trades
  otherwise, with positive paper P&L and model Brier better than market.

Once `uv run btc-edge gate` prints `overall: true`:

1. Set `[gate] passed = true` and `mode = "live"` in `config.toml`.
2. Restart the daemon: `launchctl unload ...` then `launchctl load ...` (or
   just `launchctl kickstart -k gui/$(id -u)/com.jackleh.btc-edge` if
   loaded).

`config.py` refuses to construct a `live`-mode `Config` unless
`[gate] passed = true`, so a half-finished flip (mode changed, gate not
flipped, or vice versa) fails fast at startup instead of trading live
without validation.

### Sleep caveat

The plist wraps the run command in `caffeinate -i`, which prevents *idle*
sleep while the Mac is plugged in and awake. It does **not** prevent
lid-closed sleep on battery, or a manual sleep/reboot. If the machine sleeps
through one or more marks, the scheduler notices the gap on wake (via
`missed_marks`), logs it to the `gaps` table, and simply resumes at the next
live mark — this is logged, not fatal, and shows up in `uv run btc-edge
report` as "missed marks."

### Nightly retrain

Model recalibration is deliberately manual/weekly rather than automated
in-daemon during the paper-trading phase (YAGNI until the gate proves the
model is worth automating further). Suggested cadence: run
`uv run btc-edge train` weekly, either by hand or via a `cron`/`launchd`
entry of your own, then re-check `uv run btc-edge gate` before considering
any change to `mode`/`[gate] passed`.

## Current status

- **Mode:** `paper` (config.toml `mode = "paper"`, `[gate] passed = false`).
- **Track A gate: FAILS.** Historical replay over the ~2.2 months of
  available Kalshi settlement history (2026-05-06 onward) shows the model
  has no edge versus Kalshi's own pricing: replay P&L is **-$6,851** over
  May–June 2026, and the market's Brier score is better calibrated than the
  model's. Track A requires positive P&L across ≥3 distinct months and
  model Brier < market Brier — neither holds today.
- **Live mode is blocked** by `[gate] passed = false` in `config.toml`
  (enforced at `Config` construction time, not just convention) — the
  daemon cannot trade real money until Track A and Track B both pass.
- **Next research directions:** the price-only feature set isn't beating a
  market that already prices in order flow; likely next steps are (1)
  Kalshi order-book/order-flow features (imbalance, recent trade pressure)
  rather than price-only inputs, and (2) regime conditioning (e.g.
  volatility-bucketed models or baselines) instead of one global model
  across all market conditions.
- **Observed at smoke-test time (2026-07-13):** all three real marks
  watched during install (09:45, 10:00, 10:15 UTC) skipped with
  `no_market` — the model/quote path never even ran. Root cause: Kalshi's
  next-window market doesn't appear via `GET /markets?status=open` exactly
  at its nominal `open_time`; it showed up ~40s later in manual checks,
  while the daemon queries at `mark_ts + entry_delay_s` (default 5s) — too
  early. This is a real listing-latency characteristic of Kalshi's API, not
  a crash, and it self-heals every 15 minutes, but at `entry_delay_s=5` the
  daemon may skip most/all marks with `no_market` and rarely reach a real
  trade decision. Recommended follow-up: bump `entry_delay_s` to ~30-45s in
  `config.toml` (not changed here — out of scope for this task) and
  re-verify.
- **Known data gap:** 2026-07-01 through 2026-07-05 is missing from the
  1-minute price archive. Coinbase's public candles endpoint only serves a
  recent rolling window, so this gap is backfillable via Coinbase *only* if
  their API still serves that range by the time anyone tries — otherwise it
  is a permanent hole in the dataset. Binance's monthly archives don't cover
  partial-month gaps either. Downstream code (dataset building, replay) is
  gap-tolerant (it doesn't assume contiguous history), so this doesn't block
  operation, just shrinks the effective training/replay window slightly.
