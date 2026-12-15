# BTC-Edge

> **Status: concluded as research on 2026-12-15. Not profitable, never traded real money.**
> Both daemons are stopped and disabled. Start with the [Post-mortem](#post-mortem-2026-12-15);
> everything after it is kept as the historical record and describes the system as it ran.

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

A second strategy, **V2 (market-anchored maker)**, runs alongside/in place
of the above depending on `config.toml`'s `execution` setting — see
[V2: market-anchored maker strategy](#v2-market-anchored-maker-strategy)
below.

## Post-mortem (2026-12-15)

**Question:** can an automated trader make money on Kalshi's 15-minute Bitcoin up/down
market (`KXBTC15M`)? **Answer: not with anything tried here.** The market price was a better
forecast than the model, and resting orders were mostly filled when the price was moving
against them.

### Result

Paper trading, 2026-07-27 to 2026-12-15, after the last strategy change. One contract per trade.

| | Trades | P&L |
|---|---|---|
| Main model | 2,560 | -$19.69 |
| 20 challenger books combined | 162,057 | -$4,233 (all 20 lost; about -2.6c per trade) |

The model's forecasts were significantly worse than the market's over 9,384 markets (Brier edge
-0.0027, 95% CI [-0.0038, -0.0017]). The go-live gate never passed.

### What was tried

| Idea | Outcome |
|---|---|
| V1: predict direction, take the ask | Failed the replay gate |
| V2: quote resting orders around a market-anchored model | Positive in replay, lost in live paper trading |
| Order-flow features | Failed the pinned holdout |
| Deviation shrinkage | Passed the holdout and was deployed; did not hold up live |
| Kelly sizing | Amplified losses; turned off 2026-07-27 |
| 26 retrained or re-tuned model variants | None beat the deployed model |
| Trading only in favorable regimes | No qualifying regime (`analysis/regime/FINDINGS.md`) |
| Pulling quotes when the price drifts against us | Lost less than matched controls at all 5 margins, still lost money |
| Sniping the last 90 seconds | Stopped: 0 of 24 configs profitable (`analysis/snipe/FINDINGS.md`) |

### Lessons

1. **Replay profit was not evidence.** Replay was positive in every scoreable window while live
   paper lost. It modeled only resting orders, filled more often than live did, and used
   different sizing from what was deployed.
2. **A one-tick peek can invent an edge.** The "pull the quote" rule looked like +$714 in
   hindsight. Using only what the live rule could see, the same fills give -$389, which agrees
   with the live books. A train/test split does not catch this
   (`analysis/fills/lookahead_check.py`). The July diagnostic that motivated the rule has the
   same flaw.
3. **Check that the inputs are still arriving.** The gate's 90-day span could never have been
   met by waiting: Kalshi candles stopped on 2026-07-21 and Binance candles on 2026-07-27,
   because only manual backfills wrote them.
4. **Add a positive control.** Leaking 3 seconds of future prices into the snipe simulator made
   it clearly profitable, which is what makes its negative result believable.

### Left unresolved

- **Taker trades did not lose.** Since 2026-07-27 they made +1.3c (main model), +1.3c (controls)
  and +2.8c (toxicity books) per trade, but every 95% CI includes zero, the groups overlap
  heavily, and the split was made after the fact (`analysis/fills/path_split.py`). Live mode
  refuses taker orders, so this was never a deployable path.
- **Demo order placement has returned 404 since about 2026-08-01.** Not investigated. The live
  path may use the same endpoint.

### What is reusable

- **Trade prints:** 63.9M prints for 6,301 markets, 2026-05-09 to 07-14, on the
  `v2.1-prints-history` release. Kalshi serves only about 66 days, so they can't be re-fetched.
- **Order books, quotes and the paper-trading record:** July to 2026-12-15, on the
  `v3.0-final-research` release (333 MB). Order books and quotes stop about 2 minutes before
  each market closes.
- **Deleted 2026-12-15:** the original 21 GB `data/btc_edge.db`. All that was lost is the prints
  after 2026-07-14, which were partial. The daemon and analysis scripts need a database restored
  from the releases to that path before they will run.
- **Exact settlement values:** a market's settlement average equals the next market's strike
  (16,433 of 16,433 checked).
- The fill-realistic replay engine, the multi-book paper-trading harness, and the
  pre-registered holdout workflow.

### Restarting the daemons

They are disabled, so the `launchctl load` commands below will not work until re-enabled:

```bash
launchctl enable gui/$UID/com.jackleh.btc-edge
launchctl bootstrap gui/$UID ~/Library/LaunchAgents/com.jackleh.btc-edge.plist
# demo: same two commands with com.jackleh.btc-edge-demo
```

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

# Real Kalshi trade prints for every settled market (idempotent, resumable;
# feeds --fill-mode prints below) -- see "Real prints backfill" ops note
uv run btc-edge backfill-prints
```

**Ops note:** `backfill-kalshi` (both the normal top-up and
`--refresh-candles`) checkpoints its own WAL (`PRAGMA
wal_checkpoint(TRUNCATE)`) when it finishes, but avoid running a bulk
`backfill-kalshi` against the **live** DB (`data/btc_edge.db`) while the
daemon is running — a V2 Task 3 incident saw a live refresh's write volume
grow the WAL to 395MB mid-run, causing ~20 `database is locked` errors and
one skipped daemon mark before the WAL was manually checkpointed. Prefer
running bulk backfills against a copy of the DB, or during a window when the
daemon is stopped.

**Real prints backfill:** `backfill-prints` pulls every settled market's
actual trades from `GET /markets/trades` (read-only) into `trade_prints` —
the data `--fill-mode prints` replay (and the live quote loop) score fills
against. It is idempotent per market (a market with ≥1 print row already
stored is skipped without an API call) and resumable (a mid-pagination
transport error rolls back that market's partial rows and retries it next
run), so it is safe to re-run repeatedly until `markets with no prints
(retention gap)` stops shrinking between runs. **Scale warning (measured
2026-07-14):** this series prints ~5K trades per 15-minute market in May
2026 rising to ~15–36K by July — a full historical backfill is ~30M+ rows
and, at the CLI's 100-prints-per-page pagination, hundreds of thousands of
API calls (many hours), not the minutes the row counts alone would suggest.
Note also `max_pages_per_market=200` caps a market at 20K prints at that
page size — markets above it (common in July) get silently truncated.
Prints inserts are small per-page rows, not one big candle rewrite, so WAL
growth against the live DB is comparably mild — but still watch `ls -la
data/*.wal` between passes and prefer running against a DB copy or a
stopped daemon if it grows unexpectedly large. Retention floor observed:
no prints served for markets closing before **2026-05-09 00:00 UTC**.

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

### Risk limits (user-configurable)

The daemon's risk halts are plain config values in `config.toml` — edit and
restart to apply (`launchctl kickstart -k gui/$UID/com.jackleh.btc-edge`):

| Key | Default | Meaning |
|---|---|---|
| `max_daily_loss_cents` | `5000` ($50) | Daily loss cap on the **money book** (see below) |
| `max_consecutive_losses` | `6` | Consecutive-loss cap, same money-book semantics |
| `max_contracts` | `100` | Per-trade size cap |
| `bankroll_cents` | `100000` ($1,000) | Paper bankroll used for Kelly sizing |

**Risk caps halt the money book, not the daemon.** Paper trading exists to
test the model under load, so the daemon never stops predicting, quoting,
filling, and settling. What a cap freezes is the flow of money:

- **Paper mode:** when today's on-book settled P&L (UTC day) crosses −cap,
  the on-book ledger freezes exactly where a live account would have
  stopped — resting on-book orders flip off-book, and all further trades
  that day are recorded with `on_book=0`. Track B / bankroll metrics read
  on-book only (live-faithful); model diagnostics (minute-Brier, fill
  quality, calibration) include everything. The on-book ledger resumes at
  00:00 UTC.
- **Live mode:** the same caps cancel every real resting order via the
  Kalshi API — that part is a genuine hard stop of REAL money flow — and
  then fall through to the *exact same* off-book continuation paper mode
  uses (a paper order/trade with `on_book=0`): the daemon keeps testing the
  model non-stop, live or paper. Live-verified during the Task 8 demo smoke
  (real cap trip → real API cancel → off-book paper continuation, all
  observed against the demo account).
- **KILLSWITCH** (touch the file) hard-stops new positions in every mode —
  it's the operator's manual brake, not a money-book rule. Unlike a
  daily-loss/consecutive-loss trip, KILLSWITCH returns immediately with no
  continuation at all (not even off-book).

All money values are integer **cents**. Typo'd or unknown keys make startup
fail loudly (by design — a silently-ignored risk key is worse than a crash).
The signal page shows the cap, today's on-book usage, and — when the money
book is frozen — the count of off-book trades still being recorded.

### Reports and the go/no-go gate

```bash
uv run btc-edge report   # paper-trading summary: span, settled trades, wins,
                          # net P&L, Brier (model vs market), missed marks, and
                          # (once any paper_orders exist) a fill-quality section
uv run btc-edge gate     # evaluates both validation tracks; exits 0 iff overall=true
uv run btc-edge gate --v2  # same, but Track A runs the v2 maker replay
                            # (models/v2) instead of v1's taker replay
```

### Going live

Live mode requires **both** validation tracks to pass:

- **Track A** (historical replay): a ≥90-day replay span
  (`last_close_ts - first_close_ts`, not a count of calendar-month buckets)
  plus two co-required criteria whose composition differs by strategy:
  - **v1** (`uv run btc-edge replay`, taker): replay P&L positive, and
    model Brier better than the market's, over **every quoted mark**
    (`brier_model < brier_market`).
  - **v2** (`uv run btc-edge replay-v2` / `gate --v2`, maker): **realistic
    (prints-mode) replay ROI positive is the primary criterion** — P&L
    measured against real historical trade prints (`--fill-mode prints`,
    the default), not the optimistic candle-touch simulation (see
    [Real prints backfill](#one-time-backfills-training-move-stats) and
    the `--fill-mode`/`--participation` docs above). **Traded-subset
    Brier is the supporting, co-required anti-luck filter**:
    `brier_traded_model < brier_traded_price`, computed only over the
    trades the replay actually executed (side-adjusted model probability
    vs. the entry price as a forecast), not the all-quoted-market Brier
    v1 uses. Rationale: a lucky run can produce a positive P&L on noise
    alone, but it can't also hold a traded-subset Brier edge over a large
    sample — the two together make the gate resistant to a fill model
    (or a model) that got positive P&L for the wrong reasons. Both
    tracks share the same `evaluate_gate` span/pass/reasons logic; only
    which Brier feeds `a_brier_ok` differs by `fill_mode`.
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
6. ~~Resolve the `_mark_loop`/`_quote_loop` race~~ — **FIXED 2026-07-13**
   (found live during the V2 Task 10 deploy smoke; fixed same day,
   controller-authorized). `run_daemon` runs `_mark_loop` (v1's `run_cycle`)
   *in addition to* `_quote_loop` in maker mode, and `run_cycle`'s
   fixed-timing taker entry at `mark + entry_delay_s` (75s — only 15s after
   the quote window opens) reliably claimed each market's one position
   before the quote loop could rest an order, so `execution = "maker"`
   never actually quoted. Fix: in maker mode, `run_cycle` still records its
   per-mark prediction row (the v1 diagnostic record, `decided` unchanged)
   but sets `reason = "maker_mode_no_exec"` and never calls
   `broker.execute` — the quote loop is the only trader in maker mode (its
   taker fallback covers big-edge cases, using the v2 model). v1 behavior is
   preserved under `execution = "taker"`. Kept in this list as a record of
   the failure mode; re-verify the suppression before any live flip.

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

## V2: market-anchored maker strategy

V1's taker-only strategy showed no edge (see the Track A numbers under
[Current status](#current-status)): fees plus spread-crossing ate the whole
model edge, and autopsy of captured markets showed Kalshi's own pricing is
already well-calibrated early in each interval. V2 keeps v1's model/pipeline
architecture but changes three things at once (full design:
`docs/superpowers/specs/2026-07-13-btc-edge-v2-maker-design.md`):

1. **Maker execution.** Kalshi charges zero fees on resting orders. A
   continuous quote loop (`_quote_loop` in `scheduler.py`, active whenever
   `config.toml`'s `execution = "maker"`) runs every `quote_loop_seconds`
   (default 30s) from `mark+quote_window_start_s` to `mark+quote_window_end_s`
   (default minutes 1–13 of each interval), resting a single YES or NO order
   at a price that clears `maker_margin_cents` versus the model's estimate,
   joining or improving the best bid by 1¢. A taker fallback (v1's `decide()`
   path) still fires if edge vs. the current ask clears `min_ev_cents`
   outright. At most one resting order per side per market; any fill cancels
   the sibling order (one position per market).
2. **A market-anchored model** (`train-v2` → `models/v2/`). One sample per
   *minute* of each settled market (not one per market), with v1's price
   features plus `delta_bps` (price vs. strike), `minutes_left`,
   `market_mid` (the Kalshi quote itself, as an input), and `baseline_p`.
   Because the market price is an input feature, this model only has to
   learn the *correction* to Kalshi's own pricing, not predict from scratch.
3. **Honest fill simulation**, both live and in replay. Live: a resting
   paper order only fills against real printed trades (`trade_prints`
   table, polled from Kalshi's `/markets/trades` endpoint) at or through
   its price — no imagined fills. Replay (default `--fill-mode prints`,
   since the realistic-fills build): the same print-based rule against
   historically backfilled trade prints, scaled by the
   `replay_print_participation` knob; fills still only evaluate against
   prints strictly after the order's placement minute, and never inside
   the last 120s the live loop can't observe. The original candle-touch
   rule (`--fill-mode candles`, next-minute `yes_low`/`yes_high` trigger,
   10%-of-volume sizing) is kept for comparison only.

### New commands

```bash
uv run btc-edge train-v2          # walk-forward train the anchored model -> models/v2/
uv run btc-edge replay-v2         # Track-A-style maker replay: P&L + Brier + fill-rate +
                                   # counterfactual P&L of orders that never filled
uv run btc-edge replay-v2 --fill-mode candles     # legacy candle-triggered fill sim
                                                   # (kept for comparison; see caveat below)
uv run btc-edge replay-v2 --fill-mode prints \    # default mode: fills scored against
  --participation 0.5                             # real trade_prints only, sized to a
                                                    # claimed fraction of eligible printed
                                                    # volume per fill check (see below)
uv run btc-edge gate --v2         # live-money gate, Track A via the v2 maker replay
                                   # (prints mode, cfg.replay_print_participation;
                                   # Track B/paper_summary is unchanged either way)
```

`--fill-mode` (default `prints`, also on `replay-v2`'s CLI; `gate --v2`
always uses `prints`):

- **`prints`** — an order fills only against real Kalshi trade prints
  (`trade_prints`, populated by `backfill-prints`) that traded at or through
  its price, scaled by `--participation`/`cfg.replay_print_participation`.
  Markets with zero backfilled prints are skipped (`skipped.no_prints`), not
  silently scored as no-fill — see `backfill-prints` above.
- **`candles`** — the original (optimistic) rule: a fill triggers if the
  *next* minute's candle traded through the order's price at all, sized to
  a fixed fraction (`replay_fill_volume_fraction`, default 10%) of that
  candle's volume, with no participation knob. Kept only as the historical
  comparison point — see the candle-vs-prints caveat below.

`--participation` (`replay_print_participation` in `config.toml`, prints
mode only, default `0.5`): the fraction of a fill check's *eligible* printed
volume (real opposite-side prints at-or-through the order's price, within
the one-minute fill window) a resting order is allowed to claim. Historical
replay has no way to know this order's actual queue position among however
many other resting orders were also eligible for the same prints, so
claiming 100% of eligible volume (`--participation 1.0`) is a deliberately
optimistic upper bound, not a claim that queue position was favorable.
`0.5` is the default/headline number — an arbitrary-but-documented midpoint,
not a measured queue-position estimate — with `1.0` and `0.25` run
alongside it as an explicit sensitivity band rather than presented as if a
single number were ground truth. The live daemon itself is unaffected: its
only production caller of `fills.print_fill` passes no `participation`
kwarg, so it always uses the function's own default (`1.0`, i.e. claim every
eligible print) — participation is a replay-only pessimism knob, not a
change to what the live quoter actually claims against real fills.

### Fill-quality report

Once any `paper_orders` rows exist, `uv run btc-edge report` prints a
fill-quality section (`report.fill_quality`):

- `placed` / `filled` / `cancelled` / `open` — order-lifecycle counts and
  `fill_rate = filled / placed`.
- `filled_pnl_cents` — settled P&L of trades that originated from a maker
  fill (`predictions.decided LIKE 'rest_%'`), separate from any taker-path
  trades in the same `trades` table.
- `avg_fill_vs_mid_cents` — each filled order's price vs. the `quotes` mid
  nearest its fill time, averaged; **positive means we paid below mid**
  (good execution). This is the live, honest counterpart to replay's
  candle-fill simulation — it is the number that actually measures adverse
  selection, since live fills require a real counter-trade to have printed.
- `minute_brier` (`report.minute_brier`) — reporting-only (does not feed the
  gate): Brier of each settled paper trade's side-adjusted `p_up` vs.
  outcome, bucketed by `minute = (trade.ts − prediction.mark_ts) // 60`
  (minutes elapsed between the order's placement-time prediction row and the
  trade's settlement). Lets you see whether fills that took longer to
  trigger (price had to move further, plausibly more adverse) score worse
  than fast fills.

### Why paper-deployed despite a NO-GO checkpoint

The V2 design's mid-build checkpoint (after the anchored model + maker
replay landed, before any live quoter code) required **both** replay P&L
positive **and** `brier_model < brier_market` on the same replay window
before proceeding. The real checkpoint run (`task-9-v2-report.md`) came back
**mixed**: combined replay P&L was **+$4,412.95 over 1,049 maker trades**
(win rate 56.6%), but `brier_model` (0.23676) was **not** better than
`brier_market` (0.23125) — a formal **NO-GO** on the letter of the
criterion. (Historical note: these figures were computed under the
pre-final-review replay fill boundary; the boundary was tightened
afterward — fills now cut at `close_ts − 120` to match what the live loop
can observe — so a rerun of `replay-v2` today produces slightly fewer
fills than the recorded checkpoint numbers.)

Digging into *why* the fill rate was so high (99.8%, essentially zero
counterfactual P&L left on the table by unfilled orders) showed this isn't
a logic bug: Kalshi's 1-minute candle width on `KXBTC15M` has a median of
12¢ (mean 14.5¢) on a genuinely volatile underlying, so a maker order
resting 1¢ inside the touch is very likely triggered by *some* trade within
the next minute — but replay's candle-fill rule only checks whether price
*traded through* the order, not whether a real counterparty was willing to
trade the *full size* at that exact price against *this* order specifically.
In other words: **replay's pessimistic-by-construction fill rule is still
too generous to measure real adverse selection** — the honest test needs
Kalshi's actual trade prints.

**Realistic-fills follow-up (2026-07-14):** historical trade prints were
backfilled (`backfill-prints`; ~29M prints; Kalshi's retention floor
observed at 2026-05-09 00:00 UTC) and the replay re-run in prints mode.
The replay window — all 1,662 settled markets past the train boundary —
had **100% print coverage for these runs (zero `no_prints` skips)**, so
the identical trade set across modes below is genuine fill-model behavior,
not a coverage artifact.
Result: the fill *rate* did **not** collapse (99.8% → 94–95%) — on a series
printing tens of thousands of trades per 15-minute market, some opposite-
side print at-or-through a resting order's price lands within the next
minute almost surely, and the first-fill-wins rule converts any nonzero
claimed size into a trade. What prints mode *does* change is fill **size**
(participation caps the claimed share of eligible printed volume) and
therefore P&L: the checkpoint's +$4,412.95 candle-mode P&L becomes
**+$3,222.25 / +$3,148.57 / +$2,865.27** at participation 1.0 / 0.5 / 0.25
over the *same* 1,049 trades, and the traded-subset model Brier is **worse
than the entry price's** in every configuration — candles included
(n-weighted: 0.23607 vs 0.23112 candles; 0.23616 vs 0.22957 @1.0;
0.23575 vs 0.22933 @0.5; 0.23606 vs 0.22990 @0.25) — so `gate --v2` under the restructured
Track A criteria prints `overall: false`, failing on both span (<90 days of
print-era history) and the traded-subset Brier anti-luck filter. The
positive-but-shrinking P&L with a failing traded-subset Brier is exactly
the pattern the co-required criteria were designed to catch.

Given that, the controller/user made an explicit, documented decision
(2026-07-13, recorded in `.superpowers/sdd/progress.md` and
`.superpowers/sdd/task-9-v2-report.md`): **deploy the paper maker anyway.**
Rationale:
- It is paper money — no real capital is at risk either way.
- Track B (live paper trading with the honest print-based fill engine,
  §"Honest fill simulation" above) is *specifically designed* to answer the
  exact question the replay's fill model can't: does this strategy earn a
  real edge net of genuine adverse selection?
- **The live-money gate is completely unchanged.** `report.evaluate_gate`'s
  logic and thresholds (Track A: ≥90-day span, positive P&L, model Brier <
  market Brier; Track B: ≥7d/150 or ≥14d/300 settled fills, same P&L/Brier
  bars) are untouched by this decision — `[gate] passed` still requires
  both tracks to formally pass, so this decision cannot let money go live
  without independently satisfying the same bar v1 was held to. Paper
  deployment only accumulates the Track B evidence that answers whether V2
  is worth pursuing further; it does not bypass anything.

## Web UI

A small local Flask app for watching the live signal and reviewing
historical results, read-only against the daemon's own SQLite DB (opened via
`store.connect_ro`, never written to by the web process). Flask is already
in `pyproject.toml`'s `dependencies` (`flask>=3.1.3`, added via `uv add
flask`) — `uv sync` installs it along with everything else, no separate
step needed.

```bash
uv run btc-edge web --port 8080     # http://127.0.0.1:8080 (default port 8080)
```

**Signals** (`/`, the index page) shows the newest quote-loop prediction:
ticker, strike, minutes left, quote (bid/ask/size both sides), the model's
`p_hat` vs. market mid, the resulting action, and Kelly-sized taker/maker/flat
contract counts for a bankroll/fraction/flat-stake you control in the page's
controls (persisted to `localStorage`). It polls `/api/signal` every 30s.
**This page mirrors the daemon's own live `p̂` and decision logic** (same
`kelly_contracts`/fee math, same "newest prediction row" query the daemon
itself writes) — it does not compute an independent view. That "newest row"
is usually the quote loop's v2 (market-anchored) prediction, but it may
briefly be `_mark_loop`'s v1 per-mark diagnostic row instead (recorded with
`reason="maker_mode_no_exec"` when the quote loop hasn't written since); the
page renders `model_version` under the p̂ block so you can always see which
model actually produced the displayed number. If the daemon is down, or the
newest prediction is older than `2 * quote_loop_seconds`, or the market
interval has closed, the page shows a **STALE** banner instead of numbers:
there is no live signal to act on in that state, mirrored or not.

**Results** (`/results`) shows the audit trail: settled trades, win rate, net
P&L, model vs. market Brier, the fill-quality table (placed/filled/cancelled,
fill rate, avg fill-vs-mid), the calibration table, minute-Brier (when any
maker fills exist), and daily P&L, all from `report`'s existing functions via
`/api/records` — no new aggregation logic, this is the same math `uv run
btc-edge report` prints.

The same page also hosts a **Simulator**: it replays an exported per-trade
ledger against a bankroll/Kelly-fraction/fee mode you control, client-side
(instant re-pricing as you move the controls, MLB-Predictions-style) with a
server-side mirror at `/api/simulate` as the tested source of truth and a
no-JS fallback. Generate the ledger first:

```bash
uv run btc-edge export-ledger       # writes <cfg.models_dir>/ledger.json
```

Until that file exists, the Results page shows a "no ledger yet" panel with
this same command instead of the simulator. Read the caveats panel on that
page before trusting a simulated number. The key fill-realism caveat has
CHANGED since the panel was written:

> **Prints-mode fills (current).** `export-ledger` now generates the ledger
> with `fill_mode="prints"`: a replayed resting order fills only against
> real historical trade prints at or through its price, scaled by
> `replay_print_participation` (see the `--fill-mode`/`--participation`
> docs under [New commands](#new-commands)). Markets whose prints predate
> Kalshi's trade-retention window are skipped entirely rather than
> candle-filled. This replaces the old candle-touch rule that produced the
> V2 checkpoint's 99.8% fill rate.
>
> **Candle-fill optimism (historical).** The V2 checkpoint numbers
> (+$4,412.95 / 1,049 trades) were produced under the old
> `fill_mode="candles"` rule, which triggered a fill whenever the next
> minute's candle *traded through* the order price — Kalshi's 1-minute
> candle width on `KXBTC15M` (median 12¢, mean 14.5¢) made that nearly
> always true, without ever checking that a real counterparty traded the
> full size at that price against *this* order. That rule is kept only as
> `--fill-mode candles` for comparison. **A ledger exported before
> 2026-07-14 (including the one shipped with the V2 release) is
> candle-era data** — if the simulator's totals look like the checkpoint's
> +$4,412.95, regenerate with `uv run btc-edge export-ledger`; the
> on-page caveats panel says the same.

(The simulator replays the exported ledger's real recorded outcomes under
counterfactual bankroll/Kelly parameters — it is a backtest of history you
already have, not a forecast. Sizing uses the same `kelly_contracts` formula
and the daemon's `max_contracts` cap, but assumes every historical fill was
available at the simulated size — real book depth (and prints mode's
participation cap) would constrain large stakes further.)

## Live stack (demo-proven)

Everything below trades **real Kalshi orders** — fake money on Kalshi's demo
environment when `env = "demo"`, real money on prod when `env = "prod"`.
Paper mode (the default, `mode = "paper"`) never touches this code path at
all: `PaperBroker`/`paper_orders` are entirely separate from everything
described here. The live stack was built test-first (Live-Stack Tasks 1–7)
and then proven end-to-end against Kalshi's funded demo account
(Live-Stack Task 8, 2026-07-13) — real orders placed, repriced, filled, and
settled; real cap-trip, SIGTERM, restart, and KILLSWITCH behavior all
observed against the live demo API. See
`.superpowers/sdd/task-8-ls-report.md` for the full evidence (real order
ids, a real fill dict, log lines).

### Architecture

- **`kalshi.py`** — `KalshiClient`: `create_order`/`cancel_order` (the real
  V2 surface, `POST`/`DELETE /portfolio/events/orders`; buying NO is
  expressed as selling YES at the complementary price, since Kalshi's order
  book only has a YES side), `get_orders`, `get_fills`, `get_positions`,
  `get_balance`. `parse_fill()` turns one raw fill object into
  `{kalshi_order_id, trade_id, ticker, side, count, price_cents, ts,
  is_taker}` — side/price are always **our** side and the price **we**
  paid, regardless of which side of the book Kalshi's own fields describe.
- **`live_orders` table + DAO (`store.py`)** — the local source of truth for
  every order this process has placed or adopted: `kalshi_order_id`,
  `client_order_id` (`be-{prediction_id}`, used to re-identify an order
  across a crash), `env`, `status` (`working`/`filled`/`cancelled`/`lost`),
  `filled_contracts`. `apply_live_fill_txn` commits the fill-dedupe claim,
  the fill-quantity update, and the `trades` row **in one SQLite
  transaction** — a crash mid-fill can never double-credit or silently drop
  money.
- **`LiveOrderEngine` (`live_engine.py`)** — `apply()` (place/cancel),
  `poll_fills()` (dedupe + credit real fills into `trades` with
  `mode="live"`), `reconcile()` (adopt orders whose ack was lost but
  landed; flag genuinely lost orders loudly), `age_out_phantom_orders()`
  (backstop for orders that filled/cancelled before ever being seen
  resting), `cancel_all()` (used by startup, SIGTERM/SIGINT, KILLSWITCH,
  and money-book halts).
- **Scheduler wiring (`scheduler.py`)** — `quote_iteration`'s live branch:
  real fills only (no paper trade-print matching), killswitch hard-stops
  with a real `cancel_all`, a money-book halt (daily-loss/consecutive-loss)
  cancels real orders and **continues off-book** exactly like paper mode
  (see the corrected risk-limits note below), and real placement is capped
  to 25% of displayed bid depth. `run_daemon` runs `live_startup_sweep`
  before the event loop starts (reconcile → age-out → cancel-all, so a
  restart never leaves an order unaccounted for) and installs `SIGTERM`/
  `SIGINT` handlers that cancel every real order before exiting.
- **Rails** — `config.py` rejects `mode="live"` + `execution="taker"`
  outright (the live wiring only supports the maker/quote-loop path);
  `risk_state_from_db` is mode-filtered (paper P&L can never trip or mask a
  live halt, or vice versa); real placement is depth-capped; `run_daemon`
  refuses to start if the real account balance has drifted more than 20%
  below the configured `bankroll_cents` (config-drift protection); prod
  live additionally requires `[gate] passed = true` (demo live does not —
  it's fake money, meant for exactly this kind of rehearsal).

### Demo runbook

1. **Fund a demo account** (one-time, ~2 minutes, browser only — this step
   is not automatable and this codebase will never attempt it: entering
   payment details, even a published test card, is out of scope for any
   agent/script). Go to `demo.kalshi.co`, sign up/log in, and fund the
   account using Kalshi's published test debit card flow (a few dollars of
   fake money is plenty for maker-scale test orders).
2. **Create a demo API key** (Account → API Keys, on the demo site — a
   separate keypair from your prod key) and store it like the prod key
   (`~/.kalshi/btc-edge-demo.env`, `chmod 600`, never commit/print/echo):

   ```bash
   KALSHI_DEMO_API_KEY_ID=<demo-key-id>
   KALSHI_DEMO_PRIVATE_KEY_PATH=/Users/<you>/.kalshi/btc-edge-demo.pem
   ```
3. **Write a demo config** — a *separate* `config.toml`-shaped file, and
   point `db_path` at a *separate* database file so demo activity never
   mixes with prod's paper-trading history:

   ```toml
   env = "demo"
   mode = "live"
   execution = "maker"          # the only live-supported path
   bankroll_cents = 10000       # $100 demo bankroll -- see sizing table below
   db_path = "/path/to/a/scratch/demo.db"
   killswitch_path = "/path/to/a/scratch/KILLSWITCH_DEMO"   # keep distinct from prod's
   ```
4. **Run it** with the `--config` flag (added in Task 8 for exactly this):

   ```bash
   source ~/.kalshi/btc-edge-demo.env
   uv run btc-edge run --config /path/to/demo-config.toml
   ```

   `run_daemon` asserts the balance guard before doing anything else — if
   the demo account's real balance has drifted below 80% of
   `bankroll_cents`, it refuses to start rather than size trades against
   money that isn't there.
5. **Watch it**: `uv run btc-edge health` (open live orders, today's
   live-book P&L), `tail -f` its log, or query the scratch DB directly
   (`SELECT * FROM live_orders`, `SELECT * FROM trades WHERE mode='live'`).
6. **Stop it** with `Ctrl-C`/`SIGTERM` (cancels every real resting order
   before exiting) or by touching the configured `killswitch_path` (halts
   new placement immediately; remove the file to resume).

### $100 sizing table

With `bankroll_cents = 10000` and every other sizing knob at its default:

| Knob | Value | Effect |
|---|---|---|
| `bankroll_cents` | `10000` | $100 total bankroll, used for Kelly/flat sizing |
| `max_bankroll_pct` | `0.05` (default) | ≤ **$5** total stake per trade (`contracts × price_cents ≤ 500¢`) |
| `max_daily_loss_cents` | `1000` (**recommended**, not the repo default) | **$10/day** on-book loss cap — freezes the live ledger and continues off-book (see below) past this |
| `max_consecutive_losses` | `6` (default) | halts after 6 straight losing settlements |
| `max_contracts` | `100` (default) | hard per-trade ceiling; only binds below the $5 stake cap when price < 5¢ |

`max_daily_loss_cents` is **not** overridden by `bankroll_cents` — set it
explicitly in your demo/live config (the repo default, `5000`, is sized for
the $1,000 paper bankroll and is 50% of a $100 account, far too loose).

### Going live for real — user-owned checklist

**The gate is the whole point of this list — read it first, not last.**
`uv run btc-edge gate` (or `gate --v2`) must print `overall: true` before
step 4 below is anything but a live-fire test with real money and no
statistical backing. As of this writing **the gate has never passed**: v1's
Track A fails outright (see [Current status](#current-status)) and v2's
checkpoint was a formal NO-GO. `config.py` enforces this in code for
`env="prod"` (`load_config` raises if `mode="live"` and `[gate] passed` is
not `true`), but that check only stops a *half-finished* flip — it cannot
stop you from setting `passed = true` by hand before the gate has actually
earned it. Don't.

When the gate does genuinely pass:

1. **Fund the real account** — same test-card-style browser flow as demo,
   but on `kalshi.com` with a real payment method and real money. Size the
   initial funding to what you're willing to lose; the sizing table above
   applies identically to prod (same knobs, same formulas).
2. **Generate a prod API key** if you haven't already (see
   [Kalshi API key](#kalshi-api-key) above) — a separate keypair from demo.
3. **Verification order** (each step gates the next; do not skip ahead):
   1. Full test suite green (`uv run pytest -q`).
   2. A demo smoke run like the one this section documents, on a *current*
      build — re-run it after any change touching `kalshi.py`,
      `live_engine.py`, or `scheduler.py`'s live branch, not just once ever.
   3. `uv run btc-edge gate` (or `gate --v2`, matching whichever
      `execution` you intend to run) prints `overall: true`.
4. **Flip the config** — both of these together, never one without the
   other:
   ```toml
   mode = "live"
   [gate]
   passed = true
   ```
   (`env` is unset/`"prod"` by default — do not set `env = "demo"` here, or
   you'll be live-trading fake money against a real-money-shaped config.)
5. **Restart the daemon** (`launchctl unload` then `launchctl load`, or
   `launchctl kickstart -k gui/$(id -u)/com.jackleh.btc-edge`) and watch the
   first several intervals closely (`uv run btc-edge health`, `tail -f
   logs/daemon.err`, `get_orders` against the real API) before trusting it
   unattended.

### Risk-limit halt behavior (corrected)

`config.toml`'s risk-limit comment previously said a live-mode cap
"hard-stops real orders," which read as if the whole daemon stopped. It
doesn't. Live-verified during the Task 8 demo smoke (a real cap trip,
watched end to end): a daily-loss/consecutive-loss breach cancels every
**real** resting order via the Kalshi API — that part genuinely is a hard
stop of real money flow — and then the tick falls through to the exact
same off-book continuation paper mode already uses (a paper order/trade
recorded with `on_book=0`): the daemon keeps testing the model non-stop,
live or paper, exactly like a daily-loss halt in paper mode. The only
control that's a true full stop with no continuation at all is
**KILLSWITCH** — see [Killswitch](#killswitch) above.

## Current status

*Historical, as of July 2026. See the [Post-mortem](#post-mortem-2026-12-15) for the outcome.*

### V1 (taker)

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

### V2 (maker)

- **Checkpoint verdict (Task 9, 2026-07-13): formal NO-GO.** Combined maker
  replay P&L was **+$4,412.95 over 1,049 trades** (56.6% win rate), but
  `brier_model` (0.23676) was **not** better than `brier_market` (0.23125) —
  fails the second spec criterion (both required). The 99.8% replay fill
  rate (essentially zero counterfactual P&L left by unfilled orders) turned
  out to be a genuine property of Kalshi's 1-minute candle width on this
  series (median 12¢) rather than a bug, but it also means replay's
  candle-fill rule can't measure real adverse selection — only live trade
  prints can. (Historical: candle-mode numbers, kept for the side-by-side
  below.)
- **Realistic-fills replay (2026-07-14, prints mode, real backfilled
  trade prints, same window/model as the checkpoint — in-sample caveat
  unchanged):** the replay window (all 1,662 settled markets past the
  train boundary) had **100% print coverage for this run — zero
  `no_prints` skips in every leg** — so the identical 1,049-trade set
  across modes is genuine fill-model behavior, not a coverage artifact.
  Same 1,049 trades on both legs; fill rate 99.81% (candles)
  vs 94.68% / 94.42% / 94.08% (prints @ participation 1.0 / 0.5 / 0.25);
  P&L +$4,412.95 (candles) vs **+$3,222.25 / +$3,148.57 / +$2,865.27** —
  participation caps fill *size*, not fill *events*, on a series printing
  ~15–36K trades per 15-minute market, so the fill-rate "collapse" the
  prints methodology was expected to show did not materialize; the P&L
  haircut (-27% to -35%) is the real effect. Traded-subset Brier
  (`brier_traded_model` vs `brier_traded_price`, n=1,049, n-weighted
  across legs): 0.23607 vs 0.23112 (candles), 0.23616 vs 0.22957 (@1.0),
  0.23575 vs 0.22933 (@0.5), 0.23606 vs 0.22990 (@0.25) — **model worse
  than its own entry prices in every configuration, candles included**,
  so the restructured Track A fails its anti-luck filter honestly. `uv run btc-edge gate --v2` verdict: **`overall:
  false`** (track A: span <90d + traded-subset Brier; track B: sample
  size + Brier). Full numbers: `.superpowers/sdd/task-4-rf-report.md`.
- **Deployed anyway (controller/user decision, 2026-07-13):** paper only,
  no real money; Track B's live print-based fill engine is specifically the
  honest test replay's fill model can't provide; **the live-money gate
  (`[gate] passed`, Track A/B thresholds) is completely unchanged** by this
  decision — see [Why paper-deployed despite a NO-GO checkpoint](#why-paper-deployed-despite-a-no-go-checkpoint).
- **Deploy + smoke (2026-07-13):** `launchctl kickstart` picked up all V2
  code (quote loop, `model_v2`, print polling — the prior process predated
  V2 Task 8). Watched two consecutive 15-minute intervals. Quote-loop
  activity confirmed: `quotes` snapshots with qty columns updating every
  ~30s, `trade_prints` growing continuously from live `/markets/trades`
  polling, zero exceptions in `logs/daemon.err` post-restart.
- **Finding (fixed same day): no `rest_yes`/`rest_no` maker order was
  placed in the first two watched intervals.** v1's `_mark_loop`
  (`run_cycle`, taker path) originally ran its trade unconditionally
  *alongside* `_quote_loop` in maker mode, and with `entry_delay_s=75` only
  15s after `quote_window_start_s=60`, `run_cycle` reliably claimed the
  one-position-per-market slot before the quote loop could rest an order
  (e.g. interval 14:45–15:00 UTC: `run_cycle` fired `buy_no` at
  mark+75s=14:46:16; `quote_iteration`'s one earlier tick at 14:46:06 wrote
  no order). **Fixed (controller-authorized, same day):** `run_cycle` in
  maker mode now records its per-mark prediction row with
  `reason="maker_mode_no_exec"` and never executes — the quote loop is the
  only trader in maker mode. See "Before ever flipping to live" item 6 for
  the full writeup. Note: v1-style taker trades recorded *before* this fix
  (2026-07-13 and earlier) are in the `trades` table alongside maker fills;
  `report.fill_quality`'s `filled_pnl_cents` already filters to
  `rest_%`-originated trades only, but `paper_summary`'s headline Track B
  numbers include both.
- **First real maker fill (2026-07-13 15:16 UTC, post-fix):** the quote
  loop rested `no` @ 56¢ × 61 on `KXBTC15M-26JUL131130-30` (prediction
  `rest_no`, v2 model p_up=0.379) and it fully filled 30 seconds later
  against real trade prints — a zero-fee maker trade, the first honest
  Track B fill. `uv run btc-edge report` now includes the fill-quality
  section automatically (it appears whenever `paper_orders` is non-empty).
- **Second same-day fix (controller-authorized): risk halts now gate the
  maker path.** The same smoke evidence showed that first order was placed
  while the account was *daily-loss-halted*: `quote_iteration` routed only
  its taker fallback through `decide()`'s risk halts, so maker placements
  bypassed daily-loss/consecutive-loss/killswitch entirely — violating the
  design spec's "all v1 risk halts apply unchanged". `quote_iteration` now
  checks `risk_state_from_db` before quoting; when halted it cancels any
  resting orders for the market, logs `quote halt: <reason>`, and places
  nothing (log only, no prediction-row spam).

## Order-flow features (2026-07-14)

**Goal:** test whether 9 features computed from real Kalshi trade prints
(order-flow imbalance, volume, VWAP deviation, recency, previous-market
context) improve the v2 market-anchored model, on a pinned split with a
pre-registered pass/fail bar, evaluated exactly once.

**The 9 features** (`src/btc_edge/flow.py`, `FLOW_FEATURE_NAMES`; every
value computed only from prints with `ts` in `(open_ts, t]` — strictly
after the market opened, never after the prediction time `t`, so there is
no leak):

1. `flow_imb_open` — order-flow imbalance since market open:
   `(yes_vol − no_vol) / (yes_vol + no_vol)` over every print from open
   through `t` (`taker_side` = the outcome the aggressor bought).
2. `flow_imb_3m` — same imbalance restricted to the trailing 3 minutes
   (`ts > t − 180`).
3. `flow_vol_rate` — total contracts traded since open, per minute elapsed.
4. `flow_print_count` — number of trade prints since open through `t`.
5. `flow_vwap_dev` — volume-weighted average trade price since open
   (probability units) minus `market_mid`.
6. `flow_last_dev` — most recent print's price (probability units) minus
   `market_mid`.
7. `flow_last_age_s` — seconds since the last print, capped at 900 (900 =
   no prints yet this market).
8. `flow_prev_imb_close` — order-flow imbalance in the last 5 minutes of
   trading on the *previous* market in the same series (0.0 if absent or
   printless — leak-safe, only reads the prior market's own closed
   history).
9. `flow_prev_volume` — `log1p(total contracts)` traded in the previous
   market through its close.

All 9 default to `0.0` on an empty window (`flow_last_age_s` defaults to
`900.0`) — never `NaN`.

**Pinned split (frozen before any holdout number was seen):**
- `PIN_TS = 1782431100` (2026-06-25 23:45:00 UTC — the incumbent v2
  model's own `train_end_ts`).
- Two models trained by `train-holdout` on the identical dataset build
  (`build_v2(..., max_close_ts=PIN_TS)`, walk-forward `train_days=30,
  val_days=7`): `baseline` (the 18 existing v2 features) and `flow`
  (baseline + the 9 features above, 27 total) — same rows, same split,
  only the flow columns differ.
- Holdout boundary for **both** models: `close_ts > PIN_TS +
  horizon_minutes*60` = `close_ts > 1782432000` (2026-06-26 00:00:00
  UTC) — markets that close strictly after the pin, entirely untouched
  during training.
- `holdout-eval` runs the maker replay (`fill_mode="prints"`,
  `participation=0.5`, the config default) on that untouched window, once.

**Pre-registered criteria (frozen, spec 2026-07-14 flow-features §4,
printed verbatim by `holdout-eval`):** PASS requires **both** (a) flow
`brier_traded_model` < flow `brier_traded_price` (beats its own entry
prices) **and** (b) flow `brier_traded_model` < baseline
`brier_traded_model` (beats the matched baseline). P&L is reported for
context, **not** a criterion. `holdout-eval` runs once — no
rerun-until-green.

**Results (`train-holdout` then `holdout-eval`, single run, 2026-07-14):**

Pinned dataset: `n=62267` rows, `27` columns (flow) / `18` columns
(baseline slice). Both models: `train_end_ts=1781826300` (2026-06-18
23:45:00 UTC, ≤ PIN_TS as required), version `v202607142053`.

| model | n_traded | fill rate | P&L | brier_traded_model | brier_traded_price |
|---|---|---|---|---|---|
| baseline (18 feat) | 480 | 94.67% | +$1,517.11 | 0.23391 | 0.22632 |
| flow (27 feat) | 480 | 94.12% | +$1,480.28 | 0.23615 | 0.22460 |
| *incumbent reference (already-published deployed v2 gate replay, n=1,049, same settled-market universe)* | — | — | +$3,148.57 | 0.23575 | 0.22933 |

(The incumbent-reference row is kept for context only — it is not a
like-for-like column, but the reason is *not* the evaluation window: the
window is identical. `PIN_TS` deliberately equals the incumbent's
`train_end_ts`, so both replays' boundaries compute to the same
`close_ts > 1782432000`, and the settled-market universe behind both is
the same 1,662 `KXBTC15M` markets — DB-verified: `SELECT count(*) FROM
kalshi_markets WHERE ticker LIKE 'KXBTC15M%' AND result IN ('yes','no')
AND close_ts > 1782432000` → 1,662. The 480 vs 1,049 trade-count gap is
model-instance behavior: walk-forward `val_days=7` sets the holdout
pair's `train_end_ts` to 1781826300, ~7 days earlier than the
incumbent's 1782431100, and the pair trained only on prints-covered-era
rows — so these models produce a different p̂ distribution and take
fewer perceived edges on the same markets. Both this holdout's baseline
and flow briers land close to the incumbent reference, so the holdout
evaluation looks representative of the model family's usual behavior,
not an outlier slice.)

**Criteria:**
- (a) flow beats entry prices: **False** (0.23615 > 0.22460)
- (b) flow beats matched baseline: **False** (0.23615 > 0.23391)

**VERDICT: FAIL.** The flow model is worse than both its own entry prices
and the matched baseline on this untouched holdout — the 9 order-flow
features did not add signal on this window; the baseline (no flow
features) actually holds up marginally better than the flow variant here,
though both remain worse than the market's own entry prices, consistent
with the broader v2 pattern already documented above.

**Next step per rollout policy (user-approved, frozen before this run
per the FLOW-FEATURES BUILD ledger entry):** FAIL → **the incumbent v2
model stays deployed, unchanged.** No config flip, no daemon restart —
the live paper daemon (already gated to compute flow features only when
a deployed model's `feature_names` demand them, so it stays inert for the
incumbent) continues running exactly as before this task. This run is
recorded as an edge-lab entry
(`.superpowers/sdd/progress.md` FLOW-FEATURES BUILD section and
`.superpowers/sdd/task-6-ff-report.md`), not deployed. `models/holdout/`
(both `baseline/` and `flow/`) are pinned evaluation artifacts only —
`train`/`train-v2` refuse to write into that directory.

## Deviation shrinkage (2026-07-14)

**Goal:** the flow-features round above showed extra features didn't add
signal on this holdout. This round asks a different question: instead of
adding inputs, can we *right-size how much we trust the model's existing
disagreement with the market*? For every prediction the model already
disagrees with `market_mid` by some amount `d = p_hat - market_mid`; the
question is whether that raw `d` should be taken at face value, shrunk
toward zero, or (in principle) amplified, and by how much depending on
the size of `d` itself.

**Mechanism:** fit an isotonic (monotone) regression mapping the model's
raw disagreement `d = p_hat - market_mid` to the *actual* residual
`y - market_mid` observed on held-out data (`src/btc_edge/shrink.py`,
`fit_deviation_map`). The map is anchored so `map(0) = 0` exactly — a
prediction that agrees with the market is never nudged away from it —
and extrapolates flat beyond the observed deviation range (no
unconstrained behavior on `d` values larger than anything seen in
training). At serve time (`model.predict_p_up`, gated on `shrink.json`
being present), the model's raw `p_hat` is replaced by `market_mid +
map(d)`, clipped to `[0.01, 0.99]`.

**OOF-purity rule:** the map is fit *only* on out-of-fold rows — the
walk-forward loop's validation-fold predictions, which the model never
saw during its own fitting or calibration. The final isotonic
calibrator's own validation rows are excluded from the fit set, because
a residual measured on data the calibrator was tuned against would look
artificially trustworthy and understate the shrinkage actually needed at
serve time. This is enforced structurally (`train(..., oof_out=)` only
captures fold-loop `va` rows, which are disjoint from the final
calibrator's rows by construction of walk-forward non-overlap) and by a
CLI floor: `train-shrunk` exits before fitting if fewer than 1,000 OOF
rows are available.

**Pinned run, controlled pair:** `PIN_TS=1782431100`, same as the
flow-features round. `train-shrunk` trains a fresh model on
`build_v2(..., max_close_ts=PIN_TS)` — same dataset build, same
walk-forward `train_days=30, val_days=7` — as `models/holdout/baseline`,
then asserts its `train_end_ts` and `feature_names` match
`models/holdout/baseline/meta.json` exactly before writing anything,
refusing to pair a shrink map with a different underlying model
(controlled pair). This run: `train_end_ts=1781826300` (== baseline),
18 features — `train-shrunk` printed `controlled pair OK:
train_end_ts=1781826300 == baseline`.

**Frozen criteria (spec 2026-07-14 deviation-shrinkage §4, printed
verbatim by `holdout-eval`):** PASS requires **all three**: (a) shrunk
`brier_traded_model` < shrunk `brier_traded_price` (beats its own entry
prices), (b) shrunk `brier_traded_model` < the **same-run** baseline's
`brier_traded_model` (the baseline reevaluated inside this same
`holdout-eval` invocation — the same frozen round-1 artifact
(`v202607142053`), never retrained, given a fresh same-run replay — not
the round-1 published number, which may drift as the holdout window
grows daily), (c) `n_traded >= 200` (a
trade-count floor so a PASS can't be won on a handful of lucky trades).
If (a) and (b) hold but (c) doesn't, the verdict is **INCONCLUSIVE**
(exit 2) — not a rollout trigger either way. Any other combination is
**FAIL** (exit 1). `holdout-eval` runs once — no rerun-until-green.

**Results (`train-shrunk` then `holdout-eval`, single run, 2026-07-14):**

Pinned dataset: `n=62267` rows (identical build to the flow-features
round — `max_close_ts=PIN_TS`). Model version `v202607142217`,
`train_end_ts=1781826300`. OOF capture: `n_oof=8508` rows (well above
the 1,000-row floor).

**The shrink map itself** (`models/holdout/shrunk/shrink.json`, 65
isotonic knots fit on the 8,508 OOF `(d, resid)` pairs):
- `x` (raw deviation `p_hat - market_mid`) range: `[-0.7738, +0.9175]`
- `y` (mapped/trusted deviation) range: `[-0.8795, +0.9655]`
- anchored: `map(0) = 0` exactly
- flat extrapolation for any `d` outside the observed `x` range

Sample points — what the map does with a raw disagreement `d` (how much
of it survives into `market_mid + map(d)`):

| raw deviation `d` | mapped/trusted deviation | fraction trusted |
|---|---|---|
| −0.10 | −0.0627 | 63% |
| −0.05 | −0.0268 | 54% |
| −0.02 | 0.0000 | 0% (dead zone) |
| 0.00 | 0.0000 | — (anchor) |
| +0.02 | +0.0272 | 136%\* |
| +0.05 | +0.0272 | 54% |
| +0.10 | +0.0604 | 60% |

\*The `+0.02` point falls inside a flat isotonic step (knots at
`d=0.01676` and `d=0.05214` both map to `+0.02717`), so its "fraction
trusted" briefly exceeds 100% — a piecewise-constant-fit artifact, not a
claim that 2-cent disagreements carry more signal than 5-cent ones; the
map remains monotone non-decreasing in `d` throughout.

There is a **dead zone** at `d ∈ [-0.038, +0.012]`: any raw disagreement
in that band maps to exactly zero — whenever the model's own estimate is
within roughly 1 to 4 cents of the market's, it defers to the market
entirely. Outside the dead zone, the map keeps roughly half to two-thirds
of the raw disagreement (54–63% at the ±0.05/±0.10 points above). Put
plainly: this holdout's OOF data does not support trusting the model's
full disagreement with the market — small disagreements are treated as
noise, and even large ones are only followed about halfway.

**Skipped diagnostic (disclosed):** the task brief also called for
per-regime OOF diagnostics — mean `|d|` and the mean `resid/d` slope by
`minutes_left` tercile (informational, not a criterion). These were
never computed during the pinned run, and `train-shrunk` persists only
the fitted knots (`shrink.json`), not the raw 8,508 OOF `(d, resid,
minutes_left)` triples — so for **this** pinned run they are
**permanently unrecoverable**: regenerating them would require rerunning
`train-shrunk`, which would violate the single-run discipline this
verdict rests on. Follow-up for any future round: `train-shrunk` should
persist the OOF triples (e.g. an `oof.npz` alongside `shrink.json`) so
per-regime diagnostics can be computed after the fact without touching
the run.

**Full table (baseline + shrunk, same run, plus prior-round references
for context):**

| model | n_traded | fill rate | P&L | brier_traded_model | brier_traded_price |
|---|---|---|---|---|---|
| baseline (this run, 18 feat) | 480 | 94.67% | +$1,517.11 | 0.23391 | 0.22632 |
| shrunk (18 feat + shrink.json) | 480 | 94.49% | +$1,636.20 | 0.22349 | 0.22596 |
| *round-1 baseline reference (published, same PIN_TS)* | 480 | 94.67% | +$1,517.11 | 0.23391 | 0.22632 |
| *incumbent reference (deployed v2 gate replay, n=1,049)* | — | — | +$3,148.57 | 0.23575 | 0.22933 |

This run's same-run baseline landed bit-identical to the round-1
published baseline. That is *replay* determinism, not training-pipeline
stability: `holdout-eval` never retrains anything — it loads the
unchanged round-1 baseline artifact (`models/holdout/baseline`,
`v202607142053`) and re-replays it, so bit-identical numbers mean only
that the same frozen model file met the same frozen evaluation window
(no new evaluable markets entered the holdout between the two runs).
The comparison is still a fresh same-run replay, not a stale published
number. On trade composition: both models trade the identical 480-market
set (0 markets swapped in or out — the identical count is a
fill-saturation ceiling, both models filling 100% of the 480
price-data-covered holdout markets, not evidence of map inertness), but
the shrunk model flips the traded *side* on 15/480 markets and changes
the fill price on 45/480 — direct evidence the map alters real trading
behavior, not just the scoring of otherwise-identical trades.

**Criteria:**
- (a) shrunk beats entry prices: **True** (0.22349 < 0.22596)
- (b) shrunk beats same-run baseline: **True** (0.22349 < 0.23391)
- (c) n_traded >= 200: **True** (n=480)

**VERDICT: PASS** (exit 0). The shrinkage map improves the traded Brier
score against both the market's own entry prices and the same-run
baseline replay (the frozen round-1 artifact, freshly re-replayed), on
480 held-out trades — clear of the 200-trade floor, so there is no
INCONCLUSIVE ambiguity. P&L also improved (+$1,636.20 vs +$1,517.11)
though P&L is contextual, not a criterion. Caveats: this is a single
holdout window (one pinned split, one contiguous post-PIN_TS period —
no cross-window replication yet), and the rollout target is the paper
daemon only — no live capital rides on this verdict.

**Next step per rollout policy (frozen, SHRINKAGE BUILD ledger, PASS
branch):** deploy — copy the `models/holdout/shrunk` artifacts
(including `shrink.json`) to `models/v2` and restart the daemon during a
quiet zone (no open positions). This is a controller/user-owned
operation, not automated by this task — Task 4 delivers the verdict and
documentation only. `models/holdout/` (including `shrunk/`) remains a
pinned evaluation artifact directory only; `train`/`train-v2` refuse to
write into it.

Deployment procedure notes (final-review conditions): back up the
incumbent `models/v2/` first, and any ROLLBACK must also `rm
models/v2/shrink.json` — `model.load` applies whatever shrink.json is
present, so restoring the incumbent's three files without deleting the
map silently pairs the old model with the new shrinkage. Before
restarting, verify all FOUR files landed (model.json, calib.joblib,
meta.json, shrink.json): a partial copy serves the new model UNSHRUNK
with no error, because shrink.json absence is by design a silent no-op.
After restart, confirm new predictions rows carry
`model_version=v202607142217`. Post-deploy, `gate --v2` and
`export-ledger` inherit shrinkage automatically via `model.load`, and
the deployed `train_end_ts` moves to 1781826300 (2026-06-18, ~7 days
earlier than the incumbent's) — the gate replay window widens
accordingly and prior published gate numbers stop being directly
comparable.

