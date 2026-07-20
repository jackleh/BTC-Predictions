from btc_edge import store, challengers as C

def _open_trade(conn, model_id, side, price, contracts, ticker="T"):
    b = C.ChallengerBook(conn, model_id)
    tid = b.insert_trade(prediction_id=None, ticker=ticker, side=side,
        contracts=contracts, price_cents=price, fee_cents=0, ts=1, on_book=1)
    conn.commit()
    return tid

def test_settles_by_result_and_computes_pnl(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    win = _open_trade(conn, "m1", "yes", 40, 10)   # cost 400, wins 1000 -> +600
    lose = _open_trade(conn, "m2", "no", 55, 10)   # cost 550, result yes -> -550
    settled = C.settle_challenger_trades(conn, lambda t: "yes")
    by_id = {tid: pnl for (_m, tid, pnl) in settled}
    assert by_id[win] == 600 and by_id[lose] == -550
    assert conn.execute("SELECT status FROM challenger_trades WHERE id=?", (win,)).fetchone()["status"] == "settled"

def test_idempotent(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _open_trade(conn, "m1", "yes", 40, 10)
    assert len(C.settle_challenger_trades(conn, lambda t: "yes")) == 1
    assert C.settle_challenger_trades(conn, lambda t: "yes") == []   # nothing left open

def test_unresolved_result_left_open(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _open_trade(conn, "m1", "yes", 40, 10)
    assert C.settle_challenger_trades(conn, lambda t: None) == []
    assert conn.execute("SELECT status FROM challenger_trades").fetchone()["status"] == "open"
