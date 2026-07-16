import math
from btc_edge import flow, scheduler, store
from btc_edge.config import Config
from btc_edge.broker import PaperBroker

MARK = 1783868400

class KC:
    def __init__(self):
        self.trades = []
        self.quote = store.Quote("M1", MARK + 90, 47, 48, 52, 53, 200, 150)
    def get_quote(self, t): return self.quote
    def get_trades(self, t, min_ts=None, cursor=None, limit=100):
        return {"trades": self.trades, "cursor": ""}
    def get_markets(self, **kw):
        return {"markets": [{"ticker": "M1", "close_time": MARK + 900,
                             "floor_strike": 100.0}]}

class M2:
    version = "v2test"; train_end_ts = 0
    feature_names: list = []  # no flow names -> gate stays inert by default
    def __init__(self, p): self.p = p
    def predict_p_up(self, f): return self.p

class M2Flow(M2):
    """Same fixed-p behavior as M2, but with caller-supplied feature_names --
    used to flip the live flow-feature gate on for parity/inertness tests."""
    def __init__(self, p, feature_names):
        super().__init__(p)
        self.feature_names = feature_names

def _deps(tmp_path, p_hat):
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("coinbase", MARK - 3600 + i * 60, 100, 100, 100,
                         100 * math.exp(i / 2e4), 1) for i in range(70)]
    store.insert_candles(conn, rows)
    stats = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
             "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
    kc = KC()
    market = kc.get_markets()["markets"][0]
    deps = scheduler.Deps(conn=conn, cfg=Config(), kc=kc, model=M2(p_hat),
                          stats=stats, broker=PaperBroker(conn),
                          kraken_close=lambda: (0, 0.0), now=lambda: MARK + 90,
                          model_v2=M2(p_hat))
    return deps, market, conn

def test_iteration_places_resting_order(tmp_path):
    # p̂=0.51: taker EV = 51-48-2 = 1¢ < min_ev 2¢ → fallback does NOT fire;
    # maker willing = int(51-2)=49 → improve bid 47 → rest yes @48.
    deps, market, conn = _deps(tmp_path, 0.51)
    scheduler.quote_iteration(deps, market, MARK + 90)
    orders = store.open_paper_orders(conn, "M1")
    assert len(orders) == 1
    assert (orders[0]["side"], orders[0]["price_cents"]) == ("yes", 48)
    # kelly size at maker cost 48, fee 0: f*≈0.0577 → 1443¢ stake → 30 contracts
    assert orders[0]["contracts"] == 30
    assert conn.execute("SELECT decided FROM predictions").fetchone()["decided"] == "rest_yes"

def test_iteration_taker_fallback_fires_on_big_edge(tmp_path):
    # p̂=0.55: taker EV = 55-48-2 = 5¢ ≥ 2¢ → take immediately, no resting order.
    deps, market, conn = _deps(tmp_path, 0.55)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert store.open_paper_orders(conn, "M1") == []
    t = conn.execute("SELECT * FROM trades").fetchone()
    assert t is not None and t["fee_cents"] > 0   # taker path pays the fee

def test_iteration_fill_creates_zero_fee_trade_and_cancels(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.51)
    scheduler.quote_iteration(deps, market, MARK + 90)
    oid = store.open_paper_orders(conn, "M1")[0]["id"]
    deps.kc.trades = [{"trade_id": "t1", "ticker": "M1",
                       "created_time": MARK + 100, "yes_price": "0.47",
                       "count": "60", "taker_side": "no"}]
    scheduler.quote_iteration(deps, market, MARK + 120)
    trades = conn.execute("SELECT * FROM trades").fetchall()
    assert len(trades) == 1 and trades[0]["fee_cents"] == 0
    assert trades[0]["price_cents"] == 48 and trades[0]["side"] == "yes"
    assert trades[0]["contracts"] == 30   # full fill (60 eligible ≥ 30 resting)
    # position now exists → all orders closed
    assert store.open_paper_orders(conn, "M1") == []

def test_iteration_never_raises(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.55)
    conn.close()
    scheduler.quote_iteration(deps, market, MARK + 90)   # must not raise

# NOTE (Task 6): a prior version of this file had
# test_quote_iteration_halts_on_daily_loss_live_mode asserting that a live
# daily-loss breach hard-stops everything (nothing new, pre-existing order
# just cancelled) -- the same as killswitch. The live-stack design spec
# supersedes that: a live money-book breach cancels REAL orders and stops
# REAL placement, but does NOT hard-stop the tick -- it continues exactly
# like a paper daemon, off-book, so the model record never stops (see
# test_live_money_halt_cancels_real_continues_paper_off_book below). Only
# killswitch keeps the old hard-stop-and-return semantics (see
# test_live_killswitch_cancels_engine_and_returns below). The obsolete test
# was removed rather than left asserting disproven behavior.

def test_quote_iteration_paper_continues_off_book_on_daily_loss(tmp_path):
    # PAPER mode: the cap freezes the MONEY book only. The daemon keeps
    # testing the model; existing open orders flip off-book (live would have
    # cancelled them) and new placements are off-book.
    deps, market, conn = _deps(tmp_path, 0.51)   # 0.51 rests yes@48x30 normally
    pid = store.insert_prediction(conn, mark_ts=MARK - 900, ticker="OTHER", p_up=.5,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_yes", reason="")
    tid = store.insert_trade(conn, prediction_id=pid, ticker="OTHER", mode="paper",
        side="yes", contracts=100, price_cents=60, fee_cents=0, ts=MARK - 600)
    store.settle_trade(conn, tid, "no", -6000)
    scheduler.quote_iteration(deps, market, MARK + 90)
    orders = store.open_paper_orders(conn, "M1")
    assert len(orders) == 1
    assert (orders[0]["price_cents"], orders[0]["contracts"], orders[0]["on_book"]) \
        == (48, 30, 0)
    assert conn.execute(
        "SELECT COUNT(*) c FROM predictions WHERE decided='rest_yes'").fetchone()["c"] == 1

def test_paper_off_book_fill_keeps_money_book_frozen(tmp_path):
    # An off-book resting order fills -> trade recorded on_book=0; the money
    # book (risk state) is unaffected, so the halt doesn't deepen or clear.
    from btc_edge import broker as broker_mod
    deps, market, conn = _deps(tmp_path, 0.51)
    pid = store.insert_prediction(conn, mark_ts=MARK - 900, ticker="OTHER", p_up=.5,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_yes", reason="")
    tid = store.insert_trade(conn, prediction_id=pid, ticker="OTHER", mode="paper",
        side="yes", contracts=100, price_cents=60, fee_cents=0, ts=MARK - 600)
    store.settle_trade(conn, tid, "no", -6000)
    scheduler.quote_iteration(deps, market, MARK + 90)      # rests yes@48 off-book
    deps.kc.trades = [{"trade_id": "t1", "ticker": "M1",
                       "created_time": MARK + 100, "yes_price": "0.47",
                       "count": "60", "taker_side": "no"}]
    scheduler.quote_iteration(deps, market, MARK + 120)      # fill it
    t = conn.execute("SELECT * FROM trades WHERE ticker='M1'").fetchone()
    assert t is not None and t["on_book"] == 0 and t["fee_cents"] == 0
    rs = broker_mod.risk_state_from_db(conn, day_start_ts=0,
                                       killswitch_path=str(tmp_path / "K"))
    assert rs.daily_loss_cents == -6000          # unchanged by off-book activity

def test_quote_iteration_halts_on_killswitch(tmp_path):
    import dataclasses
    deps, market, conn = _deps(tmp_path, 0.51)
    ks = tmp_path / "KILLSWITCH"
    ks.touch()
    deps.cfg = dataclasses.replace(Config(), killswitch_path=str(ks))
    oid = store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="yes",
        price_cents=47, contracts=10, placed_ts=MARK + 30)
    scheduler.quote_iteration(deps, market, MARK + 90)
    row = conn.execute("SELECT status FROM paper_orders WHERE id=?", (oid,)).fetchone()
    assert row["status"] == "cancelled"
    assert store.open_paper_orders(conn, "M1") == []
    assert conn.execute("SELECT COUNT(*) c FROM paper_orders").fetchone()["c"] == 1
    assert conn.execute("SELECT COUNT(*) c FROM trades").fetchone()["c"] == 0
    assert conn.execute("SELECT COUNT(*) c FROM predictions").fetchone()["c"] == 0

def test_run_cycle_maker_mode_records_but_does_not_execute(tmp_path):
    # Default Config has execution="maker": run_cycle must still record its
    # per-mark decision (the v1 diagnostic prediction row, decided=buy_yes)
    # but must NOT execute it -- in maker mode the quote loop is the only
    # trader (its taker fallback covers big-edge cases with the v2 model).
    # reason="maker_mode_no_exec" distinguishes would-have-traded rows from
    # real v1 taker trades in reports.
    deps, market, conn = _deps(tmp_path, 0.60)
    scheduler.run_cycle(deps, MARK)
    pred = conn.execute("SELECT decided, reason FROM predictions").fetchone()
    assert (pred["decided"], pred["reason"]) == ("buy_yes", "maker_mode_no_exec")
    assert conn.execute("SELECT * FROM trades").fetchall() == []

def test_run_cycle_skips_when_position_exists(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.60)
    pid = store.insert_prediction(conn, mark_ts=MARK, ticker="M1", p_up=.6,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_yes", reason="")
    store.insert_trade(conn, prediction_id=pid, ticker="M1", mode="paper",
        side="yes", contracts=1, price_cents=50, fee_cents=0, ts=MARK)
    scheduler.run_cycle(deps, MARK)
    last = conn.execute("SELECT decided, reason FROM predictions ORDER BY id DESC").fetchone()
    assert (last["decided"], last["reason"]) == ("skip", "position_exists")

# --- FIX 2: _quote_loop must not cache a not-yet-listed market as a
# permanent None for the rest of the interval. ---

class KCNoMarketThenMarket:
    """First get_markets() call returns nothing (market not listed yet);
    the second returns it -- the not-yet-listed case the None-cache bug
    left stuck for the whole interval."""
    def __init__(self):
        self.calls = 0
        self.trades = []
        self.quote = store.Quote("M1", MARK + 90, 47, 48, 52, 53, 200, 150)
    def get_quote(self, t): return self.quote
    def get_trades(self, t, min_ts=None, cursor=None, limit=100):
        return {"trades": self.trades, "cursor": ""}
    def get_markets(self, **kw):
        self.calls += 1
        if self.calls == 1:
            return {"markets": []}
        return {"markets": [{"ticker": "M1", "close_time": MARK + 900,
                             "floor_strike": 100.0}]}

def test_quote_tick_retries_market_lookup_until_found(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.51)
    deps.kc = KCNoMarketThenMarket()
    state = scheduler._QuoteLoopState()
    # First tick (mark not yet listed): no lookup success -> no quoting.
    scheduler._quote_tick(deps, state, MARK + 90)
    assert state.cached_market is None
    assert store.open_paper_orders(conn, "M1") == []
    assert conn.execute("SELECT COUNT(*) c FROM predictions").fetchone()["c"] == 0
    # Second tick, same interval: lookup now succeeds -> quotes immediately,
    # not stuck waiting out the rest of the interval on a cached None.
    scheduler._quote_tick(deps, state, MARK + 91)
    assert state.cached_market is not None
    orders = store.open_paper_orders(conn, "M1")
    assert len(orders) == 1
    assert conn.execute("SELECT COUNT(*) c FROM predictions").fetchone()["c"] == 1

# --- FIX 3: end-of-quote-window cleanup (live side). ---

class CountingTradesKC(KC):
    def __init__(self):
        super().__init__()
        self.get_trades_calls = 0
    def get_trades(self, t, min_ts=None, cursor=None, limit=100):
        self.get_trades_calls += 1
        return {"trades": self.trades, "cursor": ""}

def test_quote_tick_cleans_up_orders_after_window_end(tmp_path):
    # Default Config: quote_window_end_s=780 (minute 13). Advance now to
    # MARK+800 -- past the window, still inside the same 15-min interval
    # (next mark rolls at MARK+900) -- the minutes-13-15 gap the live loop
    # previously never polled at all, orphaning any still-resting order.
    deps, market, conn = _deps(tmp_path, 0.51)
    counting_kc = CountingTradesKC()
    deps.kc = counting_kc
    oid = store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="yes",
        price_cents=47, contracts=10, placed_ts=MARK + 30)
    state = scheduler._QuoteLoopState(cached_mark=MARK, cached_market=market)
    scheduler._quote_tick(deps, state, MARK + 800)
    assert counting_kc.get_trades_calls == 1   # prints polled once
    row = conn.execute("SELECT status FROM paper_orders WHERE id=?", (oid,)).fetchone()
    assert row["status"] == "cancelled"
    # Idempotent: a later tick with nothing left open shouldn't re-poll.
    scheduler._quote_tick(deps, state, MARK + 810)
    assert counting_kc.get_trades_calls == 1

def test_quote_tick_window_end_cleanup_processes_a_late_fill_first(tmp_path):
    # A fill landing in the final seconds must still be recorded before the
    # order is cancelled -- "poll prints once more, process fills, THEN
    # cancel whatever's left."
    deps, market, conn = _deps(tmp_path, 0.51)
    kc = CountingTradesKC()
    kc.trades = [{"trade_id": "t1", "ticker": "M1", "created_time": MARK + 790,
                 "yes_price": "0.47", "count": "10", "taker_side": "no"}]
    deps.kc = kc
    oid = store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="yes",
        price_cents=47, contracts=10, placed_ts=MARK + 30)
    state = scheduler._QuoteLoopState(cached_mark=MARK, cached_market=market)
    scheduler._quote_tick(deps, state, MARK + 800)
    trades = conn.execute("SELECT * FROM trades").fetchall()
    assert len(trades) == 1 and trades[0]["contracts"] == 10
    row = conn.execute("SELECT status, filled_contracts FROM paper_orders WHERE id=?",
                       (oid,)).fetchone()
    assert row["status"] == "filled" and row["filled_contracts"] == 10

# --- FIX 4: any fill (partial or complete) cancels the sibling order. ---

def test_process_fills_partial_fill_cancels_sibling_immediately(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.51)
    yes_id = store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="yes",
        price_cents=48, contracts=10, placed_ts=MARK)
    no_id = store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="no",
        price_cents=40, contracts=10, placed_ts=MARK)
    store.insert_trade_prints(conn, [
        ("t1", "M1", MARK + 10, 45, 5, "no"),    # partially fills the yes order (5 of 10)
        ("t2", "M1", MARK + 11, 65, 20, "yes"),  # would fully fill the no order, IF reached
    ])
    scheduler._process_fills(deps, "M1", MARK + 90)
    trades = conn.execute("SELECT * FROM trades").fetchall()
    assert len(trades) == 1
    assert trades[0]["side"] == "yes" and trades[0]["contracts"] == 5
    assert conn.execute("SELECT COUNT(*) c FROM trades WHERE side='no'").fetchone()["c"] == 0
    yes_row = conn.execute("SELECT status, filled_contracts FROM paper_orders WHERE id=?",
                           (yes_id,)).fetchone()
    assert yes_row["status"] == "open" and yes_row["filled_contracts"] == 5
    no_row = conn.execute("SELECT status FROM paper_orders WHERE id=?", (no_id,)).fetchone()
    assert no_row["status"] == "cancelled"

def test_run_cycle_taker_paper_trades_off_book_when_capped(tmp_path):
    # v1 taker path in paper: cap breach no longer skips -- it executes
    # off-book so the model record continues while the money book is frozen.
    import dataclasses
    deps, market, conn = _deps(tmp_path, 0.60)
    deps.cfg = dataclasses.replace(Config(), execution="taker")
    pid = store.insert_prediction(conn, mark_ts=MARK - 900, ticker="OTHER", p_up=.5,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_yes", reason="")
    tid = store.insert_trade(conn, prediction_id=pid, ticker="OTHER", mode="paper",
        side="yes", contracts=100, price_cents=60, fee_cents=0, ts=MARK - 600)
    store.settle_trade(conn, tid, "no", -6000)
    scheduler.run_cycle(deps, MARK)
    last = conn.execute(
        "SELECT decided, reason FROM predictions ORDER BY id DESC").fetchone()
    assert last["decided"] == "buy_yes" and last["reason"] == ""
    t = conn.execute("SELECT * FROM trades WHERE ticker='M1'").fetchone()
    assert t is not None and t["on_book"] == 0

def test_quote_iteration_records_view_while_positioned(tmp_path):
    # Positions gate ORDERS, not evaluation: with a position held, each tick
    # still records the model's view (skip/position_held) so the signal page
    # stays fresh and the model record gains a continuous p-hat stream.
    deps, market, conn = _deps(tmp_path, 0.51)
    pid = store.insert_prediction(conn, mark_ts=MARK, ticker="M1", p_up=.5,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_no", reason="")
    store.insert_trade(conn, prediction_id=pid, ticker="M1", mode="paper",
        side="no", contracts=5, price_cents=50, fee_cents=0, ts=MARK + 40)
    oid = store.insert_paper_order(conn, prediction_id=pid, ticker="M1", side="yes",
        price_cents=47, contracts=10, placed_ts=MARK + 30)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert store.open_paper_orders(conn, "M1") == []          # teardown unchanged
    last = conn.execute(
        "SELECT decided, reason, p_up FROM predictions ORDER BY id DESC").fetchone()
    assert (last["decided"], last["reason"]) == ("skip", "position_held")
    assert abs(last["p_up"] - 0.51) < 1e-9
    assert conn.execute("SELECT COUNT(*) c FROM trades").fetchone()["c"] == 1  # no new

def test_quote_iteration_records_resting_heartbeat(tmp_path):
    # Flat with a resting order that already matches the desired quote: no
    # order churn, but the tick still records the current model view.
    from btc_edge.decision import size_for
    deps, market, conn = _deps(tmp_path, 0.51)
    n = size_for(0.51, 48, Config())
    store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="yes",
        price_cents=48, contracts=n, placed_ts=MARK + 30)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert len(store.open_paper_orders(conn, "M1")) == 1       # unchanged order
    last = conn.execute(
        "SELECT decided, reason FROM predictions ORDER BY id DESC").fetchone()
    assert (last["decided"], last["reason"]) == ("skip", "resting")

def test_quote_iteration_upserts_active_market(tmp_path):
    # The signal endpoint needs the ACTIVE market in kalshi_markets (backfill
    # only writes settled ones); the quote loop registers what it quotes.
    deps, market, conn = _deps(tmp_path, 0.51)
    scheduler.quote_iteration(deps, market, MARK + 90)
    row = conn.execute("SELECT * FROM kalshi_markets WHERE ticker='M1'").fetchone()
    assert row is not None
    assert (row["close_ts"], row["strike"], row["result"]) == (MARK + 900, 100.0, None)

def test_quote_iteration_never_clobbers_settled_market(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.51)
    store.upsert_kalshi_market(conn, ticker="M1", series="KXBTC15M",
        open_ts=MARK, close_ts=MARK + 900, strike=100.0, result="yes", raw_json="{}")
    scheduler.quote_iteration(deps, market, MARK + 90)
    row = conn.execute("SELECT result FROM kalshi_markets WHERE ticker='M1'").fetchone()
    assert row["result"] == "yes"

# --- Task 6: mode-filtered risk, live money-book, depth cap, balance guard. ---

def test_live_quote_iteration_places_via_engine_with_depth_cap(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.51)     # desired yes@48x30
    import dataclasses
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")
    from helpers import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)
    # quote fixture has yes_bid_qty=200 -> cap 25% = 50 >= 30 -> uncapped
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert len(ekc.created) == 1 and ekc.created[0][2] == 30
    # thin book: qty 8 -> cap max(1, 2) = 2
    deps.kc.quote = store.Quote("M1", MARK + 120, 47, 48, 52, 53, 8, 150)
    ekc.created.clear()
    for o in store.open_live_orders(conn, "M1"):
        store.close_live_order(conn, o["id"], "cancelled", MARK + 115)
    scheduler.quote_iteration(deps, market, MARK + 120)
    assert ekc.created and ekc.created[0][2] == 2

def test_live_depth_cap_zero_fraction_disables_cap(tmp_path):
    # Ops-canary finding #0: on the demo exchange's frequently-empty book the
    # cap zeroes every place. maker_depth_cap_fraction=0 must disable the cap
    # so the canary can quote into an empty side at full desired size.
    deps, market, conn = _deps(tmp_path, 0.51)
    import dataclasses
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live",
                                   maker_depth_cap_fraction=0)
    from helpers import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)
    # empty yes side (qty 0): capped run would drop the place entirely
    deps.kc.quote = store.Quote("M1", MARK + 90, 47, 48, 52, 53, 0, 150)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert ekc.created and ekc.created[0][2] == 30   # full uncapped size

def test_live_depth_cap_no_churn_when_existing_already_at_capped_size(tmp_path):
    # I1: the depth cap must be applied BEFORE the existing-order diff, so an
    # order already resting at the capped size/price is a no-op -- not a
    # cancel+place churn cycle every tick (losing queue priority on a thin
    # book). Continues from the thin-book leg above: a working order is now
    # resting at yes@48x2 (capped from an uncapped ~30). A further tick with
    # the SAME thin book and SAME p_hat must place/cancel nothing.
    deps, market, conn = _deps(tmp_path, 0.51)
    import dataclasses
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")
    from helpers import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)
    deps.kc.quote = store.Quote("M1", MARK + 90, 47, 48, 52, 53, 8, 150)  # thin: cap 2
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert ekc.created and ekc.created[0][2] == 2   # first tick rests capped size 2
    ekc.created.clear()
    ekc.cancelled.clear()
    scheduler.quote_iteration(deps, market, MARK + 120)   # second tick, same thin book
    assert ekc.created == [] and ekc.cancelled == []       # no churn

def test_live_money_halt_cancels_real_continues_paper_off_book(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.51)
    import dataclasses
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")
    from helpers import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)
    pid = store.insert_prediction(conn, mark_ts=MARK - 900, ticker="OTHER", p_up=.5,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_yes", reason="")
    tid = store.insert_trade(conn, prediction_id=pid, ticker="OTHER", mode="live",
        side="yes", contracts=10, price_cents=60, fee_cents=0, ts=MARK - 600)
    store.settle_trade(conn, tid, "no", -1200)      # beyond live $10 cap (=1000)
    deps.cfg = dataclasses.replace(deps.cfg, max_daily_loss_cents=1000)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert ekc.created == []                        # no REAL orders while halted
    paper = store.open_paper_orders(conn, "M1")
    assert len(paper) == 1 and paper[0]["on_book"] == 0   # model record continues

def test_live_consec_loss_halt_cancels_real_continues_paper_off_book(tmp_path):
    # Same live money-book continuation as the daily-loss case, but tripped
    # via consecutive_losses instead: a run of live on-book losses >=
    # max_consecutive_losses halts real placement (engine.cancel_all, no new
    # real order) while the model record continues off-book.
    deps, market, conn = _deps(tmp_path, 0.51)
    import dataclasses
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live",
                                   max_consecutive_losses=3)
    from helpers import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)
    pid = store.insert_prediction(conn, mark_ts=MARK - 900, ticker="OTHER", p_up=.5,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_yes", reason="")
    for _ in range(3):   # 3 live on-book losses -> consec run == max
        tid = store.insert_trade(conn, prediction_id=pid, ticker="OTHER", mode="live",
            side="yes", contracts=1, price_cents=50, fee_cents=0, ts=MARK - 600)
        store.settle_trade(conn, tid, "no", -50)   # small losses: daily cap NOT tripped
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert ekc.created == []                        # no REAL orders while halted
    paper = store.open_paper_orders(conn, "M1")
    assert len(paper) == 1 and paper[0]["on_book"] == 0   # model record continues

def test_live_killswitch_cancels_engine_and_returns(tmp_path):
    # Killswitch is a hard stop in every env/mode -- unlike a money-book
    # breach, it must cancel real orders AND return immediately (no
    # paper-off-book continuation, no new predictions this tick).
    import dataclasses
    deps, market, conn = _deps(tmp_path, 0.51)
    ks = tmp_path / "KILLSWITCH"
    ks.touch()
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live",
                                   killswitch_path=str(ks))
    from helpers import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    from btc_edge.quoter import QuoteAction
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)
    deps.engine.apply([QuoteAction(op="place", side="yes", price_cents=47, contracts=5)],
                      "M1", lambda a: 1, MARK)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert store.open_live_orders(conn, "M1") == []
    assert "k101" in ekc.cancelled
    assert conn.execute("SELECT COUNT(*) c FROM predictions").fetchone()["c"] == 0
    assert store.open_paper_orders(conn, "M1") == []

# --- Task 5: crash safety wiring (startup/shutdown cancel-all, SIGTERM). ---

def test_live_startup_sweep_cancels_ours_and_orphans(tmp_path):
    import dataclasses
    from btc_edge.live_engine import LiveOrderEngine
    from helpers import FakeKC
    conn = store.connect(str(tmp_path / "t.db"))
    kc = FakeKC()
    cfg = dataclasses.replace(Config(), env="demo", mode="live")
    store.insert_live_order(conn, kalshi_order_id="k1", client_order_id="be-1",
        prediction_id=1, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=100)
    kc.resting = [{"order_id": "k1", "client_order_id": "be-1", "ticker": "M1"},
                  {"order_id": "k9", "client_order_id": "be-404", "ticker": "M1"}]
    eng = LiveOrderEngine(conn, kc, cfg)
    scheduler.live_startup_sweep(eng, conn, now_ts=200)
    assert "k1" in kc.cancelled and "k9" in kc.cancelled
    assert store.open_live_orders(conn) == []

def test_live_startup_sweep_reaches_phantom_age_out(tmp_path):
    # A NULL-id 'working' row (create_order's ack was lost) that's old
    # enough (>120s) and whose order already filled at the exchange before
    # ever appearing in a resting snapshot -- reconcile alone can't adopt
    # it (it isn't resting), so the sweep must also reach age_out, which
    # adopts it via the any-status query rather than mislabeling it 'lost'.
    # cancel_all then closes it out like every other surviving open order.
    import dataclasses
    from btc_edge.live_engine import LiveOrderEngine
    from helpers import FakeKC
    conn = store.connect(str(tmp_path / "t.db"))
    kc = FakeKC()
    cfg = dataclasses.replace(Config(), env="demo", mode="live")
    store.insert_live_order(conn, kalshi_order_id=None, client_order_id="be-7",
        prediction_id=7, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=0)
    kc.resting = [{"order_id": "k777", "client_order_id": "be-7", "ticker": "M1",
                   "status": "filled"}]
    eng = LiveOrderEngine(conn, kc, cfg)
    scheduler.live_startup_sweep(eng, conn, now_ts=200)  # 200s old, well past 120s
    row = conn.execute("SELECT status, kalshi_order_id FROM live_orders "
                       "WHERE client_order_id='be-7'").fetchone()
    assert row["kalshi_order_id"] == "k777"   # adopted, never 'lost'
    assert row["status"] == "cancelled"       # then cancel_all closed it out
    assert "k777" in kc.cancelled

def test_live_gate_ok_env_aware():
    # Directive: run_daemon's live-mode gate must only block PROD live
    # without a gate pass -- a DEMO live daemon (paper-money rehearsal
    # against the real API) must be able to start regardless of gate_passed.
    import dataclasses
    prod_ungated = dataclasses.replace(Config(), mode="live", env="prod", gate_passed=False)
    prod_gated = dataclasses.replace(Config(), mode="live", env="prod", gate_passed=True)
    demo_ungated = dataclasses.replace(Config(), mode="live", env="demo", gate_passed=False)
    paper_prod_ungated = dataclasses.replace(Config(), mode="paper", env="prod", gate_passed=False)
    assert scheduler._live_gate_ok(prod_ungated) is False
    assert scheduler._live_gate_ok(prod_gated) is True
    assert scheduler._live_gate_ok(demo_ungated) is True
    assert scheduler._live_gate_ok(paper_prod_ungated) is True

def test_balance_guard_blocks_below_80pct_of_bankroll():
    # Config drift protection: run_daemon's live startup must refuse to
    # trade if the real account balance has fallen materially below the
    # configured bankroll_cents (sizing math would be wrong otherwise).
    cfg = Config()  # bankroll_cents=100_000 -> floor is 80_000

    class BalanceKC:
        def __init__(self, balance):
            self.balance = balance
        def get_balance(self):
            return self.balance

    assert scheduler._balance_guard_ok(cfg, BalanceKC(79_999)) is False
    assert scheduler._balance_guard_ok(cfg, BalanceKC(80_000)) is True    # exactly at floor
    assert scheduler._balance_guard_ok(cfg, BalanceKC(100_000)) is True

# --- Task 7: notify hooks (live mode only). ---

def test_live_order_placed_and_fill_recorded_notify(tmp_path, monkeypatch):
    deps, market, conn = _deps(tmp_path, 0.51)     # desired yes@48x30
    import dataclasses
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")
    from helpers import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)
    calls = []
    monkeypatch.setattr(scheduler.notify, "notify",
                        lambda t, b: calls.append((t, b)) or True)

    scheduler.quote_iteration(deps, market, MARK + 90)
    assert len(ekc.created) == 1                            # real order placed
    assert any("order placed" in t for t, _ in calls)
    assert all(cfg_env_tag in t for t, _ in calls for cfg_env_tag in ["[demo/live]"])

    calls.clear()
    ekc.fills = [{"order_id": "k101", "trade_id": "f1", "ticker": "M1", "side": "yes",
                 "count": "5", "yes_price_dollars": "0.48", "created_time": MARK + 100,
                 "is_taker": False}]
    scheduler.quote_iteration(deps, market, MARK + 120)
    assert any("fill recorded" in t for t, _ in calls)

def test_paper_mode_quote_iteration_never_notifies(tmp_path, monkeypatch):
    # ONLY cfg.mode == "live" may notify -- the default paper daemon (which
    # is what's actually deployed today) must stay completely silent.
    deps, market, conn = _deps(tmp_path, 0.51)
    calls = []
    monkeypatch.setattr(scheduler.notify, "notify",
                        lambda t, b: calls.append((t, b)) or True)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert calls == []

def test_live_money_halt_notifies_once(tmp_path, monkeypatch):
    deps, market, conn = _deps(tmp_path, 0.51)
    import dataclasses
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")
    from helpers import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)
    pid = store.insert_prediction(conn, mark_ts=MARK - 900, ticker="OTHER", p_up=.5,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_yes", reason="")
    tid = store.insert_trade(conn, prediction_id=pid, ticker="OTHER", mode="live",
        side="yes", contracts=10, price_cents=60, fee_cents=0, ts=MARK - 600)
    store.settle_trade(conn, tid, "no", -1200)
    deps.cfg = dataclasses.replace(deps.cfg, max_daily_loss_cents=1000)
    calls = []
    monkeypatch.setattr(scheduler.notify, "notify",
                        lambda t, b: calls.append((t, b)) or True)

    scheduler.quote_iteration(deps, market, MARK + 90)
    assert len(calls) == 1 and "MONEY HALT" in calls[0][0]

    # Same halt persists into the next tick -- the notify-once latch (already
    # covering the log.error) must also suppress a second notification.
    scheduler.quote_iteration(deps, market, MARK + 120)
    assert len(calls) == 1

def test_live_startup_sweep_notifies_lost_order(tmp_path, monkeypatch):
    import dataclasses
    from btc_edge.live_engine import LiveOrderEngine
    from helpers import FakeKC
    conn = store.connect(str(tmp_path / "t.db"))
    kc = FakeKC()
    cfg = dataclasses.replace(Config(), env="demo", mode="live")
    store.insert_live_order(conn, kalshi_order_id="k1", client_order_id="be-1",
        prediction_id=1, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=100)
    kc.resting = []  # API no longer resting it and it never filled -> 'lost'
    eng = LiveOrderEngine(conn, kc, cfg)
    calls = []
    monkeypatch.setattr(scheduler.notify, "notify",
                        lambda t, b: calls.append((t, b)) or True)
    # now_ts well past the reconcile lost-closure age grace (max_age_s=120):
    # this order is genuinely gone (age 200s), not within the resting-list
    # propagation window, so it must be closed 'lost' and notified.
    scheduler.live_startup_sweep(eng, conn, now_ts=300)
    row = conn.execute("SELECT status FROM live_orders WHERE client_order_id='be-1'").fetchone()
    assert row["status"] == "lost"
    # Two pushes for one lost order: the startup sweep's own notify plus the
    # ops-canary critical (ops.record "order_lost", spec 2026-07-16).
    titles = [t for t, _ in calls]
    assert any("order lost" in t for t in titles)
    assert any("OPS CRITICAL: order_lost" in t for t in titles)
    sweep_body = next(b for t, b in calls if "order lost" in t)
    assert "live_id=" in sweep_body and "kalshi_order_id=k1" in sweep_body

# --- C1: live taker fallback must never fabricate a fill via LiveBroker --
# it must suppress and fall through to the maker resting-order path. ---

def test_live_taker_fallback_suppressed_falls_through_to_maker(tmp_path):
    # p̂=0.55: taker EV = 55-48-2 = 5¢ >= min_ev -> decide() picks buy_yes,
    # the taker-worthy edge that used to fire deps.broker.execute (a real
    # LiveBroker POST assuming an instant full fill, with no live_orders row
    # and no real fill -- uncancellable by halt/killswitch). Live is
    # maker/resting-only; this must be suppressed, recorded, and fall
    # through to the maker section so a resting order still gets placed.
    deps, market, conn = _deps(tmp_path, 0.55)
    import dataclasses
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")
    from helpers import FakeKC as EngineKC
    from btc_edge.live_engine import LiveOrderEngine
    from btc_edge import broker as broker_mod
    ekc = EngineKC()
    deps.engine = LiveOrderEngine(conn, ekc, deps.cfg)

    class CountingLiveBroker(broker_mod.LiveBroker):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.calls = 0
        def execute(self, *a, **k):
            self.calls += 1
            return super().execute(*a, **k)

    lb = CountingLiveBroker(conn, ekc)
    deps.broker = lb   # mirrors run_daemon's real live wiring (LiveBroker)

    scheduler.quote_iteration(deps, market, MARK + 90)

    assert lb.calls == 0   # deps.broker.execute (LiveBroker) NEVER called
    assert conn.execute(
        "SELECT COUNT(*) c FROM trades WHERE mode='live'").fetchone()["c"] == 0
    row = conn.execute(
        "SELECT * FROM predictions WHERE reason='live_taker_suppressed'").fetchone()
    assert row is not None
    assert ekc.created != []   # maker path still placed a real resting order
    assert store.open_live_orders(conn, "M1") != []

def test_paper_taker_fallback_unchanged_on_big_edge(tmp_path):
    # Paper mode taker fallback must be byte-identical to before C1: still
    # executes via PaperBroker, on_book flag applied, returns (no maker
    # fallthrough). This mirrors the pre-existing
    # test_iteration_taker_fallback_fires_on_big_edge but adds the
    # reason="taker_fallback" and no-maker-section checks C1 could regress.
    deps, market, conn = _deps(tmp_path, 0.55)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert store.open_paper_orders(conn, "M1") == []
    t = conn.execute("SELECT * FROM trades").fetchone()
    assert t is not None and t["mode"] == "paper" and t["fee_cents"] > 0
    pred = conn.execute(
        "SELECT reason FROM predictions ORDER BY id DESC").fetchone()
    assert pred["reason"] == "taker_fallback"

# --- C2: live reconcile/cleanup must run mid-run (window-end cleanup and
# the periodic reconcile loop), not just at daemon startup. ---

def test_cleanup_window_end_live_polls_fills_and_cancels(tmp_path):
    from helpers import FakeKC
    import dataclasses
    from btc_edge.live_engine import LiveOrderEngine
    from btc_edge.quoter import QuoteAction
    deps, market, conn = _deps(tmp_path, 0.51)
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")

    class CountingKC(FakeKC):
        def __init__(self):
            super().__init__()
            self.get_fills_calls = 0
        def get_fills(self, ticker=None, min_ts=None, limit=100):
            self.get_fills_calls += 1
            return super().get_fills(ticker=ticker, min_ts=min_ts, limit=limit)

    kc = CountingKC()
    deps.kc = kc
    deps.engine = LiveOrderEngine(conn, kc, deps.cfg)
    deps.engine.apply([QuoteAction(op="place", side="yes", price_cents=47, contracts=5)],
                      "M1", lambda a: 1, MARK)
    assert store.open_live_orders(conn, "M1") != []

    scheduler._cleanup_window_end(deps, market, MARK + 800)

    assert kc.get_fills_calls == 1                 # fills polled once more
    assert store.open_live_orders(conn, "M1") == [] # then cancelled
    assert "k101" in kc.cancelled

def test_reconcile_tick_runs_live_engine_reconcile_outside_startup(tmp_path):
    # Before C2, engine.reconcile/age_out_phantom_orders only ran inside
    # live_startup_sweep -- a daemon that never restarts never reconciles
    # mid-run. _reconcile_tick (the extracted, unit-testable body of the
    # 60s _reconcile_loop) must now also drive this for live mode.
    from helpers import FakeKC
    import dataclasses
    from btc_edge.live_engine import LiveOrderEngine
    deps, market, conn = _deps(tmp_path, 0.51)
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")
    kc = FakeKC()
    deps.kc = kc
    deps.engine = LiveOrderEngine(conn, kc, deps.cfg)
    store.insert_live_order(conn, kalshi_order_id="k1", client_order_id="be-1",
        prediction_id=1, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=100)
    kc.resting = []   # API no longer resting it and it never filled -> 'lost'

    scheduler._reconcile_tick(deps)

    row = conn.execute(
        "SELECT status FROM live_orders WHERE client_order_id='be-1'").fetchone()
    assert row["status"] == "lost"

def test_reconcile_tick_paper_mode_skips_live_engine_pass(tmp_path):
    # cfg.mode != "live" (or no engine wired): the live reconcile/age-out
    # pass must not run at all -- nothing to break if deps.engine is None,
    # which is exactly the default paper daemon's wiring.
    deps, market, conn = _deps(tmp_path, 0.51)
    assert deps.engine is None
    scheduler._reconcile_tick(deps)   # must not raise

def test_reconcile_tick_never_raises_on_a_bad_pass(tmp_path, monkeypatch):
    # Exception-hardened: a bad pass (e.g. store lookup blows up) must not
    # kill the loop -- mirrors quote_iteration/process_mark's hardening.
    from helpers import FakeKC
    import dataclasses
    from btc_edge.live_engine import LiveOrderEngine
    deps, market, conn = _deps(tmp_path, 0.51)
    deps.cfg = dataclasses.replace(Config(), env="demo", mode="live")
    kc = FakeKC()
    deps.engine = LiveOrderEngine(conn, kc, deps.cfg)
    conn.close()   # any DB access in the reconcile pass now raises
    scheduler._reconcile_tick(deps)   # must not raise

# --- Task 5 (flow-features): model-driven flow features on the live path. ---

def test_v2_features_flow_model_parity_with_direct_flow_call(tmp_path):
    # A model whose feature_names include a flow name flips the gate on:
    # _v2_features must add all 9 flow keys, matching a direct flow.
    # flow_features call over the identical (series, ticker, open_ts, t0,
    # market_mid) window -- proving the live wiring, not just gate presence.
    deps, market, conn = _deps(tmp_path, 0.51)
    deps.model_v2 = M2Flow(0.51, list(flow.FLOW_FEATURE_NAMES))
    store.insert_trade_prints(conn, [
        ("p1", "M1", MARK + 30, 48, 10, "yes"),
        ("p2", "M1", MARK + 45, 46, 5, "no"),
    ])
    t0 = MARK + 60
    closes = store.recent_closes(conn, "coinbase", t0, 61)
    quote = deps.kc.get_quote("M1")
    built = scheduler._v2_features(deps, market, t0, closes, quote)
    assert built is not None
    f2, strike, hour = built
    assert all(k in f2 for k in flow.FLOW_FEATURE_NAMES)
    market_mid = (quote.yes_bid + quote.yes_ask) / 200
    direct = flow.flow_features(conn, deps.cfg.series_ticker, "M1",
                                MARK, t0, market_mid)
    for k in flow.FLOW_FEATURE_NAMES:
        assert f2[k] == direct[k]

def test_v2_features_inert_for_non_flow_model(tmp_path, monkeypatch):
    # Inertness: with the incumbent model (feature_names carries no flow
    # name, the default for M2/_deps), _v2_features must (a) add no flow
    # keys and (b) never even call flow.flow_features -- the gate check
    # short-circuits BEFORE any flow SQL runs. The monkeypatch raises if
    # it's reached at all, proving the short-circuit rather than merely
    # inferring it from output shape.
    deps, market, conn = _deps(tmp_path, 0.51)
    def _boom(*a, **k):
        raise AssertionError("flow.flow_features must not be called for a non-flow model")
    monkeypatch.setattr(scheduler.flow_mod, "flow_features", _boom)
    t0 = MARK + 60
    closes = store.recent_closes(conn, "coinbase", t0, 61)
    quote = deps.kc.get_quote("M1")
    built = scheduler._v2_features(deps, market, t0, closes, quote)
    assert built is not None
    f2, strike, hour = built
    assert not any(k in f2 for k in flow.FLOW_FEATURE_NAMES)

def test_v2_features_output_byte_identical_with_and_without_model_v2(tmp_path):
    # Inertness, output form: a non-flow model_v2 (or none at all) must
    # yield the exact same f2 dict -- the gate must not perturb existing
    # v2 feature computation in any way for models that don't ask for flow.
    deps, market, conn = _deps(tmp_path, 0.51)
    t0 = MARK + 60
    closes = store.recent_closes(conn, "coinbase", t0, 61)
    quote = deps.kc.get_quote("M1")
    with_model = scheduler._v2_features(deps, market, t0, closes, quote)
    deps.model_v2 = None
    without_model = scheduler._v2_features(deps, market, t0, closes, quote)
    assert with_model == without_model
