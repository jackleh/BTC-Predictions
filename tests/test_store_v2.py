from btc_edge import store

def _conn(tmp_path):
    return store.connect(str(tmp_path / "t.db"))

def test_quote_gains_qty_fields_roundtrip(tmp_path):
    conn = _conn(tmp_path)
    q = store.Quote("M1", 100, 48, 52, 46, 54, yes_bid_qty=250, no_bid_qty=90)
    store.insert_quote(conn, q)
    row = conn.execute("SELECT * FROM quotes").fetchone()
    assert (row["yes_bid_qty"], row["no_bid_qty"]) == (250, 90)
    store.insert_quote(conn, store.Quote("M1", 101, 48, 52, 46, 54))  # defaults OK
    assert conn.execute("SELECT COUNT(*) c FROM quotes").fetchone()["c"] == 2
    row2 = conn.execute("SELECT * FROM quotes WHERE ts=101").fetchone()
    assert (row2["yes_bid_qty"], row2["no_bid_qty"]) == (0, 0)

def test_migration_idempotent_on_existing_db(tmp_path):
    p = str(tmp_path / "t.db")
    store.connect(p).close()
    conn = store.connect(p)  # second connect must not fail on existing columns
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(kalshi_candles)")}
    assert {"yes_low", "yes_high"} <= cols

def test_paper_order_lifecycle(tmp_path):
    conn = _conn(tmp_path)
    oid = store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="yes",
                                   price_cents=47, contracts=10, placed_ts=1000)
    assert len(store.open_paper_orders(conn, "M1")) == 1
    store.record_order_fill(conn, oid, 4, 1030)
    o = store.open_paper_orders(conn, "M1")[0]
    assert (o["filled_contracts"], o["status"]) == (4, "open")
    store.record_order_fill(conn, oid, 6, 1060)
    assert store.open_paper_orders(conn, "M1") == []
    row = conn.execute("SELECT status, closed_ts FROM paper_orders WHERE id=?", (oid,)).fetchone()
    assert (row["status"], row["closed_ts"]) == ("filled", 1060)
    oid2 = store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="no",
                                    price_cents=53, contracts=5, placed_ts=1100)
    store.cancel_paper_order(conn, oid2, 1130)
    assert store.open_paper_orders(conn) == []

def test_record_order_fill_clamps_overshoot(tmp_path):
    conn = _conn(tmp_path)
    oid = store.insert_paper_order(conn, prediction_id=1, ticker="M1", side="yes",
                                   price_cents=47, contracts=10, placed_ts=1000)
    store.record_order_fill(conn, oid, 4, 1030)
    store.record_order_fill(conn, oid, 8, 1060)  # 4+8=12 must clamp to 10
    row = conn.execute("SELECT filled_contracts, status FROM paper_orders WHERE id=?",
                       (oid,)).fetchone()
    assert (row["filled_contracts"], row["status"]) == (10, "filled")

def test_trade_prints_dedupe_and_since(tmp_path):
    conn = _conn(tmp_path)
    rows = [("t1", "M1", 1000, 47, 5, "no"), ("t2", "M1", 1010, 48, 3, "yes")]
    assert store.insert_trade_prints(conn, rows) == 2
    assert store.insert_trade_prints(conn, rows) == 0
    got = store.prints_since(conn, "M1", 1000)
    assert [r["trade_id"] for r in got] == ["t2"]

def test_trades_and_orders_gain_on_book_flag(tmp_path):
    conn = _conn(tmp_path)
    # defaults: on-book
    tid = store.insert_trade(conn, prediction_id=1, ticker="M", mode="paper",
                             side="yes", contracts=1, price_cents=50, fee_cents=0, ts=10)
    oid = store.insert_paper_order(conn, prediction_id=1, ticker="M", side="yes",
                                   price_cents=47, contracts=5, placed_ts=10)
    assert conn.execute("SELECT on_book FROM trades WHERE id=?", (tid,)).fetchone()[0] == 1
    assert conn.execute("SELECT on_book FROM paper_orders WHERE id=?", (oid,)).fetchone()[0] == 1
    # explicit off-book
    tid2 = store.insert_trade(conn, prediction_id=1, ticker="M", mode="paper",
                              side="no", contracts=1, price_cents=50, fee_cents=0,
                              ts=11, on_book=0)
    oid2 = store.insert_paper_order(conn, prediction_id=1, ticker="M", side="no",
                                    price_cents=40, contracts=5, placed_ts=11, on_book=0)
    assert conn.execute("SELECT on_book FROM trades WHERE id=?", (tid2,)).fetchone()[0] == 0
    assert conn.execute("SELECT on_book FROM paper_orders WHERE id=?", (oid2,)).fetchone()[0] == 0

def test_mark_open_orders_off_book(tmp_path):
    conn = _conn(tmp_path)
    a = store.insert_paper_order(conn, prediction_id=1, ticker="M", side="yes",
                                 price_cents=47, contracts=5, placed_ts=10)
    b = store.insert_paper_order(conn, prediction_id=1, ticker="M", side="no",
                                 price_cents=40, contracts=5, placed_ts=10)
    store.cancel_paper_order(conn, b, 11)
    store.mark_open_orders_off_book(conn, "M")
    assert conn.execute("SELECT on_book FROM paper_orders WHERE id=?", (a,)).fetchone()[0] == 0
    assert conn.execute("SELECT on_book FROM paper_orders WHERE id=?", (b,)).fetchone()[0] == 1  # closed rows untouched

def test_live_order_lifecycle(tmp_path):
    conn = _conn(tmp_path)
    lid = store.insert_live_order(conn, kalshi_order_id="k1", client_order_id="be-7",
        prediction_id=7, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=10, placed_ts=1000)
    assert len(store.open_live_orders(conn, "M1")) == 1
    assert store.live_order_by_client_id(conn, "be-7")["id"] == lid
    store.record_live_fill(conn, lid, 12, 1030)      # clamp to 10
    row = conn.execute("SELECT * FROM live_orders WHERE id=?", (lid,)).fetchone()
    assert (row["filled_contracts"], row["status"], row["closed_ts"]) == (10, "filled", 1030)
    lid2 = store.insert_live_order(conn, kalshi_order_id="k2", client_order_id="be-8",
        prediction_id=8, ticker="M1", env="demo", side="no", price_cents=40,
        contracts=5, placed_ts=1100)
    store.close_live_order(conn, lid2, "cancelled", 1130)
    assert store.open_live_orders(conn) == []
    store.close_live_order(conn, lid2, "filled", 1200)   # no-op: not working
    assert conn.execute("SELECT status FROM live_orders WHERE id=?", (lid2,)).fetchone()[0] == "cancelled"

def test_open_live_orders_env_filter(tmp_path):
    conn = _conn(tmp_path)
    store.insert_live_order(conn, kalshi_order_id="a", client_order_id="be-1",
        prediction_id=1, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=1, placed_ts=1)
    store.insert_live_order(conn, kalshi_order_id="b", client_order_id="be-2",
        prediction_id=2, ticker="M1", env="prod", side="yes", price_cents=47,
        contracts=1, placed_ts=2)
    assert len(store.open_live_orders(conn, "M1", env="demo")) == 1
