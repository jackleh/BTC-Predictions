import math
from btc_edge import flow, replay_v2, store
from btc_edge.config import Config

STATS = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
         "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
MARK = 1783868400

class M2:
    version = "vstub"; train_end_ts = 0
    feature_names: list = []  # no flow names -> needs_flow gate stays False
    def __init__(self, p): self.p = p
    def predict_p_up(self, f): return self.p

class M2Recording(M2):
    """Same fixed-p behavior as M2, but records every feats dict it's handed
    so wiring (did sample_features get flow=True and pass flow keys through)
    can be asserted directly, not just inferred from trade outcomes."""
    def __init__(self, p, feature_names):
        super().__init__(p)
        self.feature_names = feature_names
        self.seen_feats = []
    def predict_p_up(self, f):
        self.seen_feats.append(f)
        return self.p

def _seed(tmp_path, result="yes", low2=46, high2=58):
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("binance", MARK - 3600 + i * 60, 100, 100, 100,
                         100.0, 1) for i in range(80)]
    store.insert_candles(conn, rows)
    store.upsert_kalshi_market(conn, ticker="M1", series="S", open_ts=MARK,
        close_ts=MARK + 900, strike=100.0, result=result, raw_json="{}")
    cnd = []
    for m in range(1, 14):
        lo, hi = (low2, high2) if m == 2 else (50, 50)
        cnd.append(("M1", MARK + m * 60, 47, 48, 50, 200, lo, hi))
    store.insert_kalshi_candles(conn, cnd)
    return conn

def test_maker_replay_fill_and_win(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=46)
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(), fill_mode="candles")
    # minute1: p̂=.55 → rest yes @48 (improve on bid 47). minute2 candle low 46 ≤ 48 → fill
    # size: kelly p=.55 @48, fee1=0 → cost 48, b=52/48; f*=(.55*b-.45)/b=.55-.45*48/52
    #      = .13462; stake=.13462*.25*100000=3365.4; //48 = 70; cap 5%: 5000//48=104 → 70
    # fill qty min(70, max(1, 200*.10)=20) = 20 filled, partial
    assert r.orders_placed >= 1 and r.orders_filled == 1
    assert r.trades == 1 and r.wins == 1
    # pnl = 20*100 - 20*48 - 0 = 1040
    assert r.pnl_cents == 1040
    assert r.brier_model is not None and r.brier_market is not None

def test_maker_replay_no_fill_counterfactual(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=49, high2=51)  # low never reaches 48
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(), fill_mode="candles")
    assert r.trades == 0 and r.orders_filled == 0
    assert r.unfilled_counterfactual_cents > 0  # yes would have won → missed profit

def test_maker_replay_leak_boundary(tmp_path):
    conn = _seed(tmp_path)
    m = M2(0.55); m.train_end_ts = MARK  # close_ts == train_end+900 → excluded
    r = replay_v2.run_maker_replay(conn, m, STATS, Config(), fill_mode="candles")
    assert r.trades == 0 and r.orders_placed == 0

def _seed_minute13_boundary(tmp_path, result="yes"):
    # Minutes 1-13 all neutral (candle low/high 50/50 -> never triggers a
    # fill against a resting yes order @48). Minute 14's candle IS extreme
    # (low 40) and WOULD trigger a fill for an order still resting from
    # minute 13 -- but FIX 3's alignment boundary (a fill candle must
    # satisfy candle_ts <= close_ts - 120, i.e. no later than minute 13's
    # own candle) must exclude it: the live loop's quote_window_end_s=780
    # (minute 13) means minute 14's prints are never observed live either.
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("binance", MARK - 3600 + i * 60, 100, 100, 100,
                         100.0, 1) for i in range(80)]
    store.insert_candles(conn, rows)
    store.upsert_kalshi_market(conn, ticker="M1", series="S", open_ts=MARK,
        close_ts=MARK + 900, strike=100.0, result=result, raw_json="{}")
    cnd = [("M1", MARK + m * 60, 47, 48, 50, 200, 50, 50) for m in range(1, 14)]
    cnd.append(("M1", MARK + 14 * 60, 47, 48, 50, 200, 40, 60))
    store.insert_kalshi_candles(conn, cnd)
    return conn

def test_maker_replay_order_at_minute_13_never_fills_on_minute_14_candle(tmp_path):
    conn = _seed_minute13_boundary(tmp_path, result="yes")
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(), fill_mode="candles")
    assert r.orders_placed >= 1
    assert r.trades == 0 and r.orders_filled == 0
    # yes would have won -> the still-resting, never-filled order counts as
    # missed profit, not a phantom fill.
    assert r.unfilled_counterfactual_cents > 0

def test_maker_replay_standard_fixture_fills_at_minute_2_unaffected(tmp_path):
    # Sanity check per the fix spec: the existing minute-1-place/minute-2-fill
    # fixture is well within the new boundary (close_ts - 120 = minute 13's
    # ts) and must behave exactly as before.
    conn = _seed(tmp_path, result="yes", low2=46)
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(), fill_mode="candles")
    assert r.orders_filled == 1 and r.trades == 1 and r.pnl_cents == 1040

def _seed_prints(conn, mark, rows):
    # rows: (trade_id, ts, yes_price, count, taker_side)
    store.insert_trade_prints(conn, [(tid, "M1", ts, yp, c, side)
                                     for tid, ts, yp, c, side in rows])

def test_prints_mode_fills_only_from_real_prints(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=1)   # candle low would fill everything
    # prints: 30 contracts of yes-seller flow at 48 in minute 1->2 window
    _seed_prints(conn, 1783868400, [("p1", 1783868400 + 90, 48, 30, "no")])
    cfg = Config()   # replay_print_participation default 0.5
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, cfg,
                                   fill_mode="prints")
    assert r.fill_mode == "prints"
    assert r.trades == 1 and r.orders_filled == 1
    # kelly size 70 rests; eligible 30 * 0.5 = 15 filled (partial), NOT candle 20
    t_contracts = 15
    assert r.pnl_cents == t_contracts * (100 - 48)   # yes won, fee 0
    # traded-subset brier: one trade, side yes won, p̂=0.55 entry 48
    assert r.n_traded == 1
    assert abs(r.brier_traded_model - (0.55 - 1.0) ** 2) < 1e-9
    assert abs(r.brier_traded_price - (0.48 - 1.0) ** 2) < 1e-9

def test_prints_mode_no_side_traded_brier_uses_own_side_price(tmp_path):
    # NO-side maker fill: p̂=0.45 → rest NO @53 (improve on no_bid 52;
    # willing = 55-2 = 53). A maker fill's price_cents is ALREADY denominated
    # in our own traded side's terms ("NO at price_cents ⇔ YES at
    # 100-price_cents" -- fills.py), so the traded-price brier term must use
    # 0.53 directly; only p̂ (always YES-denominated) takes the 1-p̂ flip.
    conn = _seed(tmp_path, result="no")
    # aggressive YES-buyer flow at yes_price 47 (= 100-53) in minute 1->2 window
    _seed_prints(conn, MARK, [("p1", MARK + 90, 47, 30, "yes")])
    r = replay_v2.run_maker_replay(conn, M2(0.45), STATS, Config(),
                                   fill_mode="prints")
    assert r.trades == 1 and r.wins == 1        # NO side, NO won
    assert r.n_traded == 1
    # model term: p_side = 1-0.45 = 0.55; won -> (0.55-1)^2 = 0.2025
    assert abs(r.brier_traded_model - (0.55 - 1.0) ** 2) < 1e-9
    # price term: our entry 53c IS our side's probability -> (0.53-1)^2
    # = 0.2209, NOT the complement (0.47-1)^2 = 0.2809
    assert abs(r.brier_traded_price - (0.53 - 1.0) ** 2) < 1e-9

def test_prints_mode_skips_marketless_prints(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=1)   # NO prints seeded
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(),
                                   fill_mode="prints")
    assert r.trades == 0
    assert r.skipped.get("no_prints") == 1
    assert r.brier_model is None                    # not evaluated at all

def test_candles_mode_unchanged(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=46)
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(),
                                   fill_mode="candles")
    assert r.fill_mode == "candles"
    assert r.pnl_cents == 1040                      # the long-standing hand-computed case

def test_maker_replay_flow_model_wiring_matches_non_flow_trades(tmp_path):
    # Model's fixed-p behavior means trades are identical regardless of flow
    # gating -- this proves the flow=True/series wiring runs without breaking
    # anything (not that flow signal moves p_hat, which it deliberately
    # doesn't here). Wiring itself is confirmed via seen_feats below.
    conn = _seed(tmp_path, result="yes", low2=1)   # candle low would fill everything
    _seed_prints(conn, MARK, [("p1", MARK + 90, 48, 30, "no")])
    cfg = Config()
    non_flow = M2Recording(0.55, ["delta_bps"])
    flowed = M2Recording(0.55, ["delta_bps", "flow_imb_open"])
    r1 = replay_v2.run_maker_replay(conn, non_flow, STATS, cfg, fill_mode="prints")
    r2 = replay_v2.run_maker_replay(conn, flowed, STATS, cfg, fill_mode="prints")
    assert r1.trades == r2.trades == 1
    assert r1.orders_filled == r2.orders_filled == 1
    assert r1.pnl_cents == r2.pnl_cents
    # wiring proof: the flow model's feats carry flow keys, the non-flow
    # model's don't.
    assert not any(k in feats for feats in non_flow.seen_feats
                   for k in flow.FLOW_FEATURE_NAMES)
    assert all(k in feats for feats in flowed.seen_feats
               for k in flow.FLOW_FEATURE_NAMES)

def test_maker_replay_min_close_ts_raises_boundary(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=46)
    baseline = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(),
                                          fill_mode="candles")
    assert baseline.trades == 1                     # sanity: this market normally trades
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(),
                                   fill_mode="candles", min_close_ts=MARK + 901)
    assert r.trades == 0 and r.orders_placed == 0    # close_ts == MARK+900, now below boundary

def test_maker_replay_max_close_ts_excludes_market(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=46)
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(),
                                   fill_mode="candles", max_close_ts=MARK + 899)
    assert r.trades == 0 and r.orders_placed == 0    # close_ts MARK+900 > max -> excluded

def test_taker_fallback_fires_and_pays_fee(tmp_path):
    # p̂=0.80 vs ask 48: EV = 80 - 48 - fee(1@48)=2 -> 30c >= min_ev 2c -> taker
    # fires at minute 1, BEFORE any maker order is placed (mirrors scheduler
    # order of operations: decide() -> execute -> cancel resting -> return).
    # kelly @ p=.8 cost 50 -> f*=0.6, stake .6*.25*100000=15000 //50=300,
    # capped: max_contracts 100, bankroll 5000//50=100 -> 100 contracts.
    # fee = ceil(0.07*100*.48*.52*100) = ceil(174.72) = 175
    # pnl (yes won) = 100*100 - 100*48 - 175 = 5025
    conn = _seed(tmp_path, result="yes", low2=49, high2=51)  # maker would never fill
    r = replay_v2.run_maker_replay(conn, M2(0.80), STATS, Config(),
                                   fill_mode="candles", taker_fallback=True)
    assert r.trades == 1 and r.wins == 1
    assert r.taker_trades == 1
    assert r.orders_placed == 0 and r.orders_filled == 0
    assert r.pnl_cents == 5025
    # traded-subset brier: p_side=0.8 won -> 0.04; entry ask 0.48 -> 0.2704
    assert abs(r.brier_traded_model - 0.04) < 1e-9
    assert abs(r.brier_traded_price - 0.2704) < 1e-9

def test_taker_fallback_loss_includes_fee(tmp_path):
    conn = _seed(tmp_path, result="no", low2=49, high2=51)
    r = replay_v2.run_maker_replay(conn, M2(0.80), STATS, Config(),
                                   fill_mode="candles", taker_fallback=True)
    assert r.trades == 1 and r.wins == 0 and r.taker_trades == 1
    # loss = -(100*48 + 175) = -4975
    assert r.pnl_cents == -4975

def test_taker_fallback_respects_min_ev(tmp_path):
    import dataclasses as dc
    cfg = dc.replace(Config(), min_ev_cents=50.0)   # EV 30c < 50c -> no taker
    conn = _seed(tmp_path, result="yes", low2=46)
    r = replay_v2.run_maker_replay(conn, M2(0.80), STATS, cfg,
                                   fill_mode="candles", taker_fallback=True)
    assert r.taker_trades == 0
    assert r.orders_placed >= 1                      # falls through to maker

def test_taker_fallback_off_by_default(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=49, high2=51)
    r = replay_v2.run_maker_replay(conn, M2(0.80), STATS, Config(),
                                   fill_mode="candles")
    assert r.taker_trades == 0                       # arm exists but defaults off

def test_taker_fire_cancels_resting_orders_no_counterfactual(tmp_path):
    # minute 1: p̂=0.51 -> taker EV = 51-48-2 = 1c < min_ev 2c, so no taker;
    # maker rests yes@48 (willing 49, improve 48; never fills: low 49).
    # minute 2: p̂=0.80 -> taker fires; the resting order is cancelled (live
    # would cancel it), so it must NOT count toward unfilled counterfactual.
    conn = _seed(tmp_path, result="yes", low2=49, high2=51)
    p_by_minute = {1: 0.51}
    def p_lookup(ticker, minute_ts, mid):
        m = (minute_ts - MARK) // 60
        return p_by_minute.get(m, 0.80)
    r = replay_v2.run_maker_replay(conn, None, STATS, Config(),
                                   fill_mode="candles", taker_fallback=True,
                                   p_lookup=p_lookup)
    assert r.taker_trades == 1 and r.orders_placed == 1
    assert r.unfilled_counterfactual_cents == 0

def test_quote_start_minute_gates_actions_not_scoring(tmp_path):
    import dataclasses as dc
    conn = _seed(tmp_path, result="yes", low2=46)
    # start=3: the minute-1 order (which fills on minute 2's candle in the
    # baseline) must never exist; scoring still anchors at minute 1.
    cfg = dc.replace(Config(), quote_start_minute=3)
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, cfg,
                                   fill_mode="candles")
    base = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(),
                                      fill_mode="candles")
    assert base.trades == 1                       # sanity: fills at minute 2
    assert r.trades == 0                          # gated: no minute-1/2 orders
    assert r.orders_placed > 0                    # quoting resumes at minute 3
    assert r.brier_model == base.brier_model      # scoring anchor unchanged
    assert r.brier_market == base.brier_market

def test_quote_start_minute_gates_taker_too(tmp_path):
    import dataclasses as dc
    conn = _seed(tmp_path, result="yes", low2=49, high2=51)
    p_seen = []
    def p_lookup(ticker, minute_ts, mid):
        m = (minute_ts - MARK) // 60
        p_seen.append(m)
        return 0.80
    cfg = dc.replace(Config(), quote_start_minute=4)
    r = replay_v2.run_maker_replay(conn, None, STATS, cfg,
                                   fill_mode="candles", taker_fallback=True,
                                   p_lookup=p_lookup)
    # taker EV clears from minute 1 but must not fire until minute 4
    assert r.taker_trades == 1
    assert min(p_seen) == 1                       # evaluation ran every minute
    # fill row minute: position taken at minute 4 exactly
    collected = []
    r2 = replay_v2.run_maker_replay(conn, None, STATS, cfg,
                                    fill_mode="candles", taker_fallback=True,
                                    p_lookup=lambda t, ts, mid: 0.80,
                                    collect=collected)
    assert collected[0]["minute"] == 4

def test_p_lookup_matches_model_path(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=46)
    via_model = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(),
                                           fill_mode="candles")
    via_lookup = replay_v2.run_maker_replay(conn, None, STATS, Config(),
                                            fill_mode="candles",
                                            p_lookup=lambda t, ts, mid: 0.55)
    assert via_lookup.trades == via_model.trades == 1
    assert via_lookup.pnl_cents == via_model.pnl_cents == 1040
    assert via_lookup.brier_traded_model == via_model.brier_traded_model
    assert via_lookup.brier_model == via_model.brier_model
