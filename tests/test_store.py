from btc_edge import store

def _conn(tmp_path):
    return store.connect(str(tmp_path / "t.db"))

def test_candles_roundtrip_and_idempotent(tmp_path):
    conn = _conn(tmp_path)
    c = store.Candle("coinbase", 600, 1.0, 2.0, 0.5, 1.5, 9.0)
    assert store.insert_candles(conn, [c]) == 1
    assert store.insert_candles(conn, [c]) == 0
    rows = store.recent_closes(conn, "coinbase", end_ts=600, n=5)
    assert rows == [(600, 1.5)]

def test_prediction_trade_settle(tmp_path):
    conn = _conn(tmp_path)
    pid = store.insert_prediction(conn, mark_ts=900, ticker="M1", p_up=0.6,
        baseline_p=0.5, strike=100.0, typical_move_bps=8.0,
        features_json="{}", model_version="v1", decided="buy_yes", reason="")
    tid = store.insert_trade(conn, prediction_id=pid, ticker="M1", mode="paper",
        side="yes", contracts=10, price_cents=52, fee_cents=9, ts=905)
    assert len(store.open_trades(conn)) == 1
    store.settle_trade(conn, tid, "yes", 471)
    assert store.open_trades(conn) == []

def test_state_and_gaps(tmp_path):
    conn = _conn(tmp_path)
    assert store.get_state(conn, "last_mark") is None
    store.set_state(conn, "last_mark", "900")
    store.set_state(conn, "last_mark", "1800")
    assert store.get_state(conn, "last_mark") == "1800"
    store.insert_gap(conn, 900)
    store.insert_gap(conn, 900)  # idempotent
