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

- **Track A** (historical replay): positive P&L over a replay span of ≥90
  days (`last_close_ts - first_close_ts`, not a count of calendar-month
  buckets) and model Brier score better than the market's, using `uv run
  btc-edge replay`.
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
without validation. `run_daemon` also asserts `cfg.gate_passed` immediately
before constructing `LiveBroker`, as defense in depth for any code path that
builds a `Config` directly (e.g. tests, scripts) rather than through
`load_config`.

### Before ever flipping to live

`uv run btc-edge gate` printing `overall: true` is necessary but not
sufficient. Before ever setting `mode = "live"` against real money, also:

1. **Re-verify `create_order`'s body shape** against Kalshi's current docs
   with a real 1-contract test order. `kalshi.py`'s order-creation payload
   was written from docs research and kept as-is because `PaperBroker` never
   calls it — it has never been live-verified, and Kalshi has already
   migrated other endpoints (fills/settlements, orderbook) to a
   dollar-string/fixed-point shape since this was written.
2. **Make `load_config` reject unknown TOML keys** instead of silently
   dropping anything not in `Config`'s known field set, so a typo'd key in
   `config.toml` fails loudly at startup instead of being silently ignored.
3. **Add a mode filter to `risk_state_from_db`.** It currently sums
   `pnl_cents` across *all* settled trades regardless of `mode`, so once
   paper and live trades share the `trades` table, paper P&L would pollute
   the daily-loss/consecutive-loss killswitch counters meant to gate live
   trading (and vice versa).
4. **Cap paper/live sizing by displayed book depth.** Sizing today assumes a
   full fill at the top-of-book ask — Track B's paper-trading P&L should be
   read as an *upper bound* on what real fills would produce until sizing is
   capped by displayed depth.
5. **Reconcile `LiveBroker` fills against Kalshi's fills API** rather than
   assuming every order fills in full at the requested price/size —
   `_reconcile_loop` today only checks market *result*, not actual fill
   quantity/price.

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
  has no edge versus Kalshi's own pricing. Under the current config
  (`entry_delay_s = 75`, recomputed 2026-07-13): **-$9,807.82 over 4,205
  trades**, model Brier 0.25082 vs market Brier **0.21989** — the market is
  clearly better calibrated. (The earlier 5s-timing run showed -$6,851 over
  May–June; entering a minute later makes the market's informational edge
  even larger; both sets of figures are inline here for the record.)
  Track A requires positive P&L across a ≥90-day replay span and model
  Brier < market Brier — neither holds under any tested timing.
- **Track A "strong" simplification:** the strong check (all monthly
  buckets positive) counts partial edge months — the first/last calendar
  month of the replay window, which may hold only a few days of data — the
  same as full months; a known, conservative-enough simplification for now.
- **Track A doesn't simulate live risk halts:** the replay measures raw
  edge without simulating daily-loss/consecutive-loss halts (the live
  daemon enforces them); with the current losing model this overstates
  losses, i.e. is conservative.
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
  `no_market` — Kalshi's next-window market doesn't appear via
  `GET /markets?status=open` at its nominal `open_time`; it showed up ~40s
  later in manual checks, while the daemon was querying at
  `mark_ts + entry_delay_s` with the old default of 5s — too early.
  **Resolved:** `entry_delay_s = 75` in `config.toml` (applied and daemon
  restarted the same day). Note the knob is shared with replay/gate
  (replay fills at the first market candle at/after `mark + entry_delay_s`),
  so Track A numbers were recomputed under 75s — see Track A bullet above.
  The full pipeline (features → model → baseline → live quote → decision →
  paper broker) was separately proven end-to-end during the smoke test by
  invoking the daemon's own `run_cycle` once the 10:15 market listed: it
  recorded `p_up=0.471 → buy_no`, 69 contracts @ 44¢ (paper trade id=1).
- **Known data gap:** 2026-07-01 through 2026-07-05 is missing from the
  1-minute price archive. Coinbase's public candles endpoint only serves a
  recent rolling window, so this gap is backfillable via Coinbase *only* if
  their API still serves that range by the time anyone tries — otherwise it
  is a permanent hole in the dataset. Binance's monthly archives don't cover
  partial-month gaps either. Downstream code (dataset building, replay) is
  gap-tolerant (it doesn't assume contiguous history), so this doesn't block
  operation, just shrinks the effective training/replay window slightly.
