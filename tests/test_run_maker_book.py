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
