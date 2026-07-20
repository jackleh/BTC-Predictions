from btc_edge import store, challengers as C
from btc_edge.config import Config

def _row(conn, sql, *args):
    return conn.execute(sql, args).fetchone()

def test_book_writes_only_challenger_tables(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    book = C.ChallengerBook(conn, "m1")
    pid = book.insert_prediction(mark_ts=100, ticker="T", p_up=0.6, baseline_p=0.5,
        strike=1.0, typical_move_bps=10.0, features_json="{}",
        model_version="v", decided="rest_yes", reason="")
    oid = book.insert_order(prediction_id=pid, ticker="T", side="yes",
        price_cents=48, contracts=10, placed_ts=100, on_book=1)
    conn.commit()
    # incumbent tables untouched
    assert _row(conn, "SELECT COUNT(*) c FROM predictions")["c"] == 0
    assert _row(conn, "SELECT COUNT(*) c FROM paper_orders")["c"] == 0
    assert _row(conn, "SELECT COUNT(*) c FROM trades")["c"] == 0
    # challenger rows carry the model_id
    assert _row(conn, "SELECT model_id FROM challenger_predictions WHERE id=?", pid)["model_id"] == "m1"
    assert _row(conn, "SELECT model_id FROM challenger_orders WHERE id=?", oid)["model_id"] == "m1"

def test_methods_do_not_commit(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    book = C.ChallengerBook(conn, "m1")
    book.insert_prediction(mark_ts=1, ticker="T", p_up=0.6, baseline_p=0.5,
        strike=1.0, typical_move_bps=1.0, features_json="{}",
        model_version="v", decided="skip", reason="eval")
    conn.rollback()  # nothing committed yet -> rolled back
    assert conn.execute("SELECT COUNT(*) c FROM challenger_predictions").fetchone()["c"] == 0

def test_position_and_orders_scoped_by_model_id(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b1, b2 = C.ChallengerBook(conn, "m1"), C.ChallengerBook(conn, "m2")
    p1 = b1.insert_prediction(mark_ts=1, ticker="T", p_up=0.6, baseline_p=0.5,
        strike=1.0, typical_move_bps=1.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    o1 = b1.insert_order(prediction_id=p1, ticker="T", side="yes", price_cents=48,
        contracts=10, placed_ts=1, on_book=1)
    conn.commit()
    assert len(b1.open_orders("T")) == 1
    assert len(b2.open_orders("T")) == 0        # scoped out
    assert b1.has_position("T") is False        # no trade yet
    b1.insert_trade(prediction_id=p1, ticker="T", side="yes", contracts=10,
        price_cents=48, fee_cents=0, ts=1, on_book=1)
    conn.commit()
    assert b1.has_position("T") is True
    assert b2.has_position("T") is False

def test_record_fill_updates_order_and_creates_trade(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b = C.ChallengerBook(conn, "m1")
    p = b.insert_prediction(mark_ts=1, ticker="T", p_up=0.6, baseline_p=0.5,
        strike=1.0, typical_move_bps=1.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    o = b.insert_order(prediction_id=p, ticker="T", side="yes", price_cents=48,
        contracts=10, placed_ts=1, on_book=1)
    conn.commit()
    order_row = conn.execute("SELECT * FROM challenger_orders WHERE id=?", (o,)).fetchone()
    b.record_fill(order_row, 10, ts=2, on_book=1)
    conn.commit()
    updated = conn.execute("SELECT * FROM challenger_orders WHERE id=?", (o,)).fetchone()
    assert updated["status"] == "filled" and updated["filled_contracts"] == 10
    tr = conn.execute("SELECT * FROM challenger_trades WHERE model_id='m1'").fetchone()
    assert tr["contracts"] == 10 and tr["side"] == "yes" and tr["price_cents"] == 48

def test_register_challengers_upserts_registry(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    cs = [C.Challenger("v2-mm1.0", "v2", "models/v2", Config(), True)]
    C.register_challengers(conn, cs)
    row = conn.execute("SELECT * FROM challenger_models WHERE model_id='v2-mm1.0'").fetchone()
    assert row["model_group"] == "v2" and row["models_dir"] == "models/v2" and row["enabled"] == 1
    C.register_challengers(conn, cs)  # idempotent
    assert conn.execute("SELECT COUNT(*) c FROM challenger_models").fetchone()["c"] == 1

def test_cancel_and_fill_are_noops_across_models(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    b1, b2 = C.ChallengerBook(conn, "m1"), C.ChallengerBook(conn, "m2")
    p = b1.insert_prediction(mark_ts=1, ticker="T", p_up=0.6, baseline_p=0.5,
        strike=1.0, typical_move_bps=1.0, features_json="{}", model_version="v",
        decided="rest_yes", reason="")
    o = b1.insert_order(prediction_id=p, ticker="T", side="yes", price_cents=48,
        contracts=10, placed_ts=1, on_book=1)
    conn.commit()
    order_row = conn.execute("SELECT * FROM challenger_orders WHERE id=?", (o,)).fetchone()
    # b2 must NOT be able to cancel or fill b1's order
    b2.cancel_order(o, ts=2)
    b2.record_fill(order_row, 10, ts=2, on_book=1)
    conn.commit()
    still = conn.execute("SELECT * FROM challenger_orders WHERE id=?", (o,)).fetchone()
    assert still["status"] == "open" and still["filled_contracts"] == 0
    # b2 also must not have created a trade from b1's order
    assert conn.execute("SELECT COUNT(*) c FROM challenger_trades").fetchone()["c"] == 0
    # b1 CAN still cancel its own order
    b1.cancel_order(o, ts=3)
    conn.commit()
    assert conn.execute("SELECT status FROM challenger_orders WHERE id=?", (o,)).fetchone()["status"] == "cancelled"
