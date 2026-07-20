import dataclasses
from btc_edge import store, challengers as C
from btc_edge.config import Config

MARK = 1783868400
TICKER = "M1"

def _mk(conn):
    return C.ChallengerBook(conn, "m1")

def _market():
    return {"ticker": TICKER, "close_time": MARK + 900, "floor_strike": 100.0}

def _feats():
    # a minimal V2 feature dict; run_maker_book only reads market_mid for shrink,
    # which is unused here (no shrink), plus whatever quoter needs from the quote.
    return {"market_mid": 0.5}

def _run(conn, cfg, p_up, prints, now_ts):
    q = store.Quote(TICKER, MARK + 90, 47, 48, 52, 53, 200, 150)
    C.run_maker_book(_mk(conn), p_up=p_up, feats=_feats(), strike=100.0,
        baseline=0.5, typical=15.0, model_version="v", cfg=cfg, market=_market(),
        mark_ts=MARK, t0=MARK + 60, quote=q, prints=prints, now_ts=now_ts,
        killswitch_path="/nonexistent/KILLSWITCH")
    conn.commit()

def test_places_resting_order_in_challenger_table(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _run(conn, Config(), 0.51, [], MARK + 90)
    orders = conn.execute("SELECT * FROM challenger_orders WHERE status='open'").fetchall()
    assert len(orders) == 1 and orders[0]["side"] == "yes" and orders[0]["price_cents"] == 48
    # incumbent tables untouched
    assert conn.execute("SELECT COUNT(*) c FROM paper_orders").fetchone()["c"] == 0

def test_first_eval_records_one_calibration_prediction(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    # A book sitting ABOVE willingness on both sides -> no maker order and no
    # taker edge at p_up=0.50, so the only prediction row written is the
    # first-eval calibration sample ("eval").
    q = store.Quote(TICKER, MARK + 90, 49, 51, 49, 51, 200, 150)
    def run(now_ts):
        C.run_maker_book(_mk(conn), p_up=0.50, feats=_feats(), strike=100.0,
            baseline=0.5, typical=15.0, model_version="v", cfg=Config(), market=_market(),
            mark_ts=MARK, t0=MARK + 60, quote=q, prints=[], now_ts=now_ts,
            killswitch_path="/nonexistent/KILLSWITCH")
        conn.commit()
    run(MARK + 90)
    preds = conn.execute("SELECT * FROM challenger_predictions").fetchall()
    assert len(preds) == 1 and preds[0]["reason"] == "eval"
    # a second tick of the same mark with still no edge does NOT add a heartbeat
    run(MARK + 120)
    assert conn.execute("SELECT COUNT(*) c FROM challenger_predictions").fetchone()["c"] == 1

def test_position_gate_tears_down_and_records_view(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b = _mk(conn)
    p = b.insert_prediction(mark_ts=MARK, ticker=TICKER, p_up=0.6, baseline_p=0.5,
        strike=100.0, typical_move_bps=15.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    b.insert_trade(prediction_id=p, ticker=TICKER, side="yes", contracts=10,
        price_cents=48, fee_cents=0, ts=MARK + 80, on_book=1)
    conn.commit()
    _run(conn, Config(), 0.99, [], MARK + 90)   # already positioned
    assert conn.execute("SELECT COUNT(*) c FROM challenger_orders WHERE status='open'").fetchone()["c"] == 0
    assert conn.execute(
        "SELECT reason FROM challenger_predictions ORDER BY id DESC LIMIT 1"
    ).fetchone()["reason"] == "position_held"

def test_killswitch_cancels_and_returns(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    ks = tmp_path / "KILLSWITCH"; ks.write_text("halt")
    b = _mk(conn)
    p = b.insert_prediction(mark_ts=MARK, ticker=TICKER, p_up=0.6, baseline_p=0.5,
        strike=100.0, typical_move_bps=15.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    b.insert_order(prediction_id=p, ticker=TICKER, side="yes", price_cents=48,
        contracts=10, placed_ts=MARK + 60, on_book=1)
    conn.commit()
    q = store.Quote(TICKER, MARK + 90, 47, 48, 52, 53, 200, 150)
    C.run_maker_book(b, p_up=0.6, feats=_feats(), strike=100.0, baseline=0.5,
        typical=15.0, model_version="v", cfg=Config(), market=_market(),
        mark_ts=MARK, t0=MARK + 60, quote=q, prints=[], now_ts=MARK + 90,
        killswitch_path=str(ks))
    conn.commit()
    assert conn.execute("SELECT COUNT(*) c FROM challenger_orders WHERE status='open'").fetchone()["c"] == 0

def test_window_end_cleanup_cancels_open_orders(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b = _mk(conn)
    p = b.insert_prediction(mark_ts=MARK, ticker=TICKER, p_up=0.6, baseline_p=0.5,
        strike=100.0, typical_move_bps=15.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    b.insert_order(prediction_id=p, ticker=TICKER, side="yes", price_cents=48,
        contracts=10, placed_ts=MARK + 60, on_book=1)
    conn.commit()
    C.cleanup_book_window_end(b, market=_market(), prints=[], now_ts=MARK + 800)
    conn.commit()
    assert conn.execute("SELECT COUNT(*) c FROM challenger_orders WHERE status='open'").fetchone()["c"] == 0

def test_risk_state_scoped_to_model(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b = _mk(conn)
    # one settled loss on-book for m1
    tid = b.insert_trade(prediction_id=None, ticker=TICKER, side="yes", contracts=10,
        price_cents=60, fee_cents=0, ts=MARK, on_book=1)
    conn.execute("UPDATE challenger_trades SET status='settled', result='no', pnl_cents=-600 WHERE id=?", (tid,))
    conn.commit()
    rs = C.challenger_risk_state(conn, "m1", 0, "/nonexistent/KILLSWITCH")
    assert rs.daily_loss_cents == -600 and rs.consecutive_losses == 1
    rs2 = C.challenger_risk_state(conn, "m2", 0, "/nonexistent/KILLSWITCH")
    assert rs2.daily_loss_cents == 0 and rs2.consecutive_losses == 0

def test_apply_book_fills_fills_yes_and_cancels_sibling_no(tmp_path):
    # One book, both sides resting ("one position per market" setup): a print
    # that crosses the yes order (aggressive NO-side taker selling YES down to
    # 45 <= the yes order's 48c) must fill the yes order and, per the sibling-
    # cancel rule, cancel the resting no order -- even though nothing in the
    # prints touches the no side at all.
    conn = store.connect(str(tmp_path / "t.db"))
    b = _mk(conn)
    yes_id = b.insert_order(prediction_id=None, ticker=TICKER, side="yes",
        price_cents=48, contracts=10, placed_ts=MARK + 60, on_book=1)
    no_id = b.insert_order(prediction_id=None, ticker=TICKER, side="no",
        price_cents=40, contracts=10, placed_ts=MARK + 60, on_book=1)
    conn.commit()
    # taker_side="no" selling at yes_price=45 <= 48 fills the resting yes
    # order per fills.print_fill's yes-side rule; ts must be > placed_ts.
    prints = [{"ts": MARK + 70, "yes_price": 45, "count": 10, "taker_side": "no"}]
    C._apply_book_fills(b, TICKER, prints, MARK + 90)
    conn.commit()

    yes_row = conn.execute("SELECT * FROM challenger_orders WHERE id=?", (yes_id,)).fetchone()
    assert yes_row["status"] == "filled" and yes_row["filled_contracts"] == 10
    no_row = conn.execute("SELECT * FROM challenger_orders WHERE id=?", (no_id,)).fetchone()
    assert no_row["status"] == "cancelled"
    trade = conn.execute("SELECT * FROM challenger_trades WHERE model_id='m1'").fetchone()
    assert trade is not None
    assert (trade["side"], trade["contracts"], trade["price_cents"], trade["fee_cents"]) \
        == ("yes", 10, 48, 0)

def test_taker_fallback_records_trade_and_prediction(tmp_path):
    # p_up=0.55 against the shared _run quote (yes_ask=48): taker EV =
    # 55-48-2 = 5c >= min_ev 2c -> decide() fires buy_yes immediately,
    # mirroring test_iteration_taker_fallback_fires_on_big_edge in
    # test_scheduler_v2.py. run_maker_book must record a challenger_trades
    # row at the decision price with a real (non-zero) taker fee and a linked
    # challenger_predictions row reasoned "taker_fallback", with no resting
    # orders left open.
    conn = store.connect(str(tmp_path / "t.db"))
    _run(conn, Config(), 0.55, [], MARK + 90)

    trade = conn.execute("SELECT * FROM challenger_trades").fetchone()
    assert trade is not None
    assert trade["side"] == "yes" and trade["price_cents"] == 48
    assert trade["fee_cents"] > 0   # taker path pays the fee (unlike a maker fill)

    pred = conn.execute("SELECT * FROM challenger_predictions WHERE id=?",
        (trade["prediction_id"],)).fetchone()
    assert pred is not None
    assert pred["decided"] == "buy_yes" and pred["reason"] == "taker_fallback"

    assert conn.execute(
        "SELECT COUNT(*) c FROM challenger_orders WHERE status='open'").fetchone()["c"] == 0

def test_money_halt_continues_off_book_evaluation(tmp_path):
    # Seed 6 settled, on-book losses for model m1 (max_consecutive_losses
    # default is 6) on a DIFFERENT ticker ("OTHER") so book.has_position(M1)
    # stays clear -- only risk state (scoped by model_id, not ticker) should
    # be affected. All six ts values sit well inside the same UTC day as
    # now_ts=MARK+90 (MARK is 15:00:00 UTC, so MARK-3000..MARK-1000 is still
    # 2026-07-12). Once money_halted trips, run_maker_book must still place
    # the maker order for M1 (evaluation continues -- a prediction row is
    # written) but mark it on_book=0, matching the incumbent's paper
    # off-book-continuation semantics rather than hard-halting the tick.
    conn = store.connect(str(tmp_path / "t.db"))
    b = _mk(conn)
    for i in range(6):
        tid = b.insert_trade(prediction_id=None, ticker="OTHER", side="yes", contracts=10,
            price_cents=60, fee_cents=0, ts=MARK - 3000 + i * 400, on_book=1)
        conn.execute(
            "UPDATE challenger_trades SET status='settled', result='no', pnl_cents=-600 WHERE id=?",
            (tid,))
    conn.commit()
    # sanity: the seeded losses actually trip the halt condition run_maker_book
    # will compute internally (same _utc_midnight(now_ts) scoping).
    rs = C.challenger_risk_state(conn, "m1", C._utc_midnight(MARK + 90), "/nonexistent/KILLSWITCH")
    assert rs.consecutive_losses == 6

    _run(conn, Config(), 0.51, [], MARK + 90)   # normally rests yes@48x30, on_book=1

    order = conn.execute("SELECT * FROM challenger_orders WHERE status='open'").fetchone()
    assert order is not None and order["side"] == "yes" and order["price_cents"] == 48
    assert order["on_book"] == 0   # off-book continuation, not a hard halt
    pred = conn.execute(
        "SELECT decided, reason FROM challenger_predictions ORDER BY id DESC LIMIT 1").fetchone()
    assert pred["decided"] == "rest_yes"   # evaluation continued despite the halt
