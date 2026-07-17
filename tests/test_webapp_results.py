import dataclasses

import pytest

from btc_edge import store, webapp
from btc_edge.config import Config


def _make_app(tmp_path):
    """Create a fresh app with seeded test database."""
    db = str(tmp_path / "t.db")
    store.connect(db).close()  # create schema
    cfg = dataclasses.replace(Config(), db_path=db)
    app = webapp.create_app(cfg)
    app.testing = True
    return app, db


def _pred(conn, *, mark_ts, p_up):
    """Insert a prediction row."""
    return store.insert_prediction(
        conn, mark_ts=mark_ts, ticker="M", p_up=p_up, baseline_p=0.5, strike=100.0,
        typical_move_bps=10.0, features_json="{}", model_version="v2",
        decided="rest_yes", reason="")


def _settled(conn, *, pid, ts, side, price_cents, result, pnl_cents):
    """Insert and settle a trade (fee_cents=1 per the Task 14-v1 fixture)."""
    tid = store.insert_trade(
        conn, prediction_id=pid, ticker="M", mode="paper", side=side,
        contracts=1, price_cents=price_cents, fee_cents=1, ts=ts)
    store.settle_trade(conn, tid, result, pnl_cents)


def test_api_records_with_brier_fixture(tmp_path):
    """Test /api/records with the Task 14-v1 Brier fixture.

    Fixture: YES-win p=0.6@52 (pnl +47), NO-loss p=0.3@54 (pnl -55), fee 1c each.
    Expected: pnl_cents=-8, settled=2, brier_model=0.325, brier_market=0.261.
    """
    app, db = _make_app(tmp_path)
    conn = store.connect(db)

    # Trade 1: YES-win p=0.6@52, fee 1 -> pnl = 100 - 52 - 1 = 47
    # mark_ts=1000, ts=1060 -> minute (1060-1000)//60 = 1
    # p_model = 0.6, won = 1.0, sq_m = (0.6-1)^2 = 0.16
    # p_mkt = 52/100 = 0.52, sq_k = (0.52-1)^2 = 0.2304
    pid1 = _pred(conn, mark_ts=1000, p_up=0.6)
    _settled(conn, pid=pid1, ts=1060, side="yes", price_cents=52,
            result="yes", pnl_cents=47)

    # Trade 2: NO-loss p=0.3@54, fee 1 -> pnl = -(54 + 1) = -55
    # mark_ts=2000, ts=2180 -> minute (2180-2000)//60 = 3
    # p_model = 1-0.3 = 0.7, won = 0.0, sq_m = (0.7-0)^2 = 0.49
    # p_mkt = 54/100 = 0.54, sq_k = (0.54-0)^2 = 0.2916
    pid2 = _pred(conn, mark_ts=2000, p_up=0.3)
    _settled(conn, pid=pid2, ts=2180, side="no", price_cents=54,
            result="yes", pnl_cents=-55)

    conn.close()

    # Test /api/records
    c = app.test_client()
    r = c.get("/api/records")
    assert r.status_code == 200
    body = r.get_json()

    # Check paper_summary fields
    assert body["settled"] == 2
    assert body["pnl_cents"] == -8  # 47 - 55
    assert body["wins"] == 1  # Only trade 1 won
    assert body["brier_model"] == pytest.approx(0.325)
    assert body["brier_market"] == pytest.approx(0.261)

    # Check calibration buckets exist and sum n=2
    assert "calibration" in body
    assert isinstance(body["calibration"], list)
    n_sum = sum(b.get("n", 0) for b in body["calibration"])
    assert n_sum == 2

    # minute_brier is present with the fixture's overall value. Note: this
    # branch's minute_brier predates the maker-only filter, so we assert what
    # THIS branch computes; semantics reconcile at the V2 merge.
    mb = body["minute_brier"]
    assert mb is not None
    assert mb["overall"] == pytest.approx((0.16 + 0.49) / 2)  # 0.325
    # JSON object keys are strings; buckets are minute 1 and minute 3.
    assert mb["by_minute"]["1"]["n"] == 1
    assert mb["by_minute"]["1"]["brier"] == pytest.approx(0.16)
    assert mb["by_minute"]["3"]["n"] == 1
    assert mb["by_minute"]["3"]["brier"] == pytest.approx(0.49)


def test_api_records_empty_db(tmp_path):
    """Test /api/records with empty database returns zeros/nulls without error."""
    app, db = _make_app(tmp_path)

    c = app.test_client()
    r = c.get("/api/records")
    assert r.status_code == 200
    body = r.get_json()

    # Check for empty DB sentinel values
    assert body["settled"] == 0
    assert body["pnl_cents"] == 0
    assert body["brier_model"] is None
    assert body["brier_market"] is None
    assert body["minute_brier"] is None  # report.minute_brier -> None, no settled trades
    assert isinstance(body["calibration"], list)
    assert len(body["calibration"]) > 0  # calibration table exists but all bins empty


def test_api_records_includes_fill_quality(tmp_path):
    """Test that /api/records includes fill_quality data."""
    app, db = _make_app(tmp_path)
    conn = store.connect(db)

    # Seed a paper order
    store.insert_paper_order(conn, prediction_id=1, ticker="M", side="yes",
                            price_cents=47, contracts=10, placed_ts=100)
    conn.close()

    c = app.test_client()
    r = c.get("/api/records")
    assert r.status_code == 200
    body = r.get_json()

    assert "fill_quality" in body
    assert body["fill_quality"]["placed"] == 1


def test_api_records_includes_gate_flags(tmp_path):
    """Test that /api/records includes gate flags from config."""
    app, db = _make_app(tmp_path)

    c = app.test_client()
    r = c.get("/api/records")
    assert r.status_code == 200
    body = r.get_json()

    assert "gate" in body
    assert "passed" in body["gate"]
    assert "mode" in body["gate"]


def test_api_trades_lists_both_books_with_badges_fields(tmp_path):
    import dataclasses
    from btc_edge import store, webapp
    from btc_edge.config import Config
    db = str(tmp_path / "t.db")
    conn = store.connect(db)
    pid = store.insert_prediction(conn, mark_ts=900, ticker="M", p_up=0.6,
        baseline_p=0.5, strike=1.0, typical_move_bps=1.0, features_json="{}",
        model_version="v", decided="rest_yes", reason="")
    a = store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper",
        side="yes", contracts=10, price_cents=52, fee_cents=0, ts=1000)
    store.settle_trade(conn, a, "yes", 480)
    store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper",
        side="no", contracts=5, price_cents=40, fee_cents=0, ts=2000, on_book=0)
    conn.close()
    cfg = dataclasses.replace(Config(), db_path=db)
    app = webapp.create_app(cfg)
    app.testing = True
    data = app.test_client().get("/api/trades").get_json()
    assert len(data["trades"]) == 2
    newest = data["trades"][0]                     # ordered newest first
    assert (newest["on_book"], newest["status"], newest["side"]) == (0, "open", "no")
    oldest = data["trades"][1]
    assert (oldest["on_book"], oldest["pnl_cents"], oldest["p_up"]) == (1, 480, 0.6)
    assert data["mode"] == "paper"

def test_api_records_carries_model_record_block(tmp_path):
    import dataclasses
    from btc_edge import store, webapp
    from btc_edge.config import Config
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db)
    app = webapp.create_app(cfg)
    app.testing = True
    data = app.test_client().get("/api/records").get_json()
    assert "model_record" in data
    assert data["model_record"]["settled"] == 0


def test_api_records_carries_risk_status(tmp_path):
    # money.html consumes /api/records for its risk/gate footers (chosen over a
    # second fetch to /api/signal -- see ui-restructure-report.md deviations).
    app, db = _make_app(tmp_path)
    data = app.test_client().get("/api/records").get_json()
    assert data["risk"] == {"max_daily_loss_cents": 5000,
                            "daily_loss_cents_today": 0,
                            "max_consecutive_losses": 6, "consecutive_losses": 0,
                            "halted": False,
                            "off_book_trades_today": 0, "mode": "paper"}


def test_paper_summary_since_ts_windows_the_evidence(tmp_path):
    # Track B epoch: trades before since_ts stay in the DB but leave the
    # money book / gate evidence entirely (settled counts, P&L, Brier, daily).
    from btc_edge import report
    app, db = _make_app(tmp_path)
    conn = store.connect(db)
    pid_old = _pred(conn, mark_ts=900, p_up=0.6)
    _settled(conn, pid=pid_old, ts=1000, side="yes", price_cents=50,
             result="no", pnl_cents=-5000)                  # old-era loss
    pid_new = _pred(conn, mark_ts=90_900, p_up=0.6)
    _settled(conn, pid=pid_new, ts=91_000, side="yes", price_cents=50,
             result="yes", pnl_cents=47)                    # current era
    full = report.paper_summary(conn)
    windowed = report.paper_summary(conn, since_ts=90_000)
    assert full["settled"] == 2 and full["pnl_cents"] == -4953
    assert windowed["settled"] == 1 and windowed["pnl_cents"] == 47
    assert len(windowed["daily"]) == 1
    # raw data untouched
    assert conn.execute("SELECT COUNT(*) c FROM trades").fetchone()["c"] == 2


def test_api_records_reports_consecutive_loss_halt(tmp_path):
    # Regression for the 2026-07-14 incident: 6 straight on-book losses tripped
    # the daemon's consec-loss halt (scheduler.py) but the dashboard's risk
    # block only ever checked daily_loss_cents_today, so it kept reporting
    # halted=False through ~28h of the money book actually being frozen.
    import time
    now = int(time.time())
    app, db = _make_app(tmp_path)
    conn = store.connect(db)
    pid = _pred(conn, mark_ts=now - 900, p_up=0.6)
    for i in range(6):
        _settled(conn, pid=pid, ts=now - (6 - i), side="yes", price_cents=50,
                result="no", pnl_cents=-10)
    conn.close()
    data = app.test_client().get("/api/records").get_json()
    assert data["risk"]["consecutive_losses"] == 6
    assert data["risk"]["max_consecutive_losses"] == 6
    assert data["risk"]["halted"] is True


def test_api_trades_book_param_filters_on_book_only(tmp_path):
    app, db = _make_app(tmp_path)
    conn = store.connect(db)
    pid = _pred(conn, mark_ts=900, p_up=0.6)
    store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper", side="yes",
        contracts=10, price_cents=52, fee_cents=0, ts=1000, on_book=1)
    store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper", side="no",
        contracts=5, price_cents=40, fee_cents=0, ts=2000, on_book=0)
    conn.close()
    data = app.test_client().get("/api/trades?book=on").get_json()
    assert len(data["trades"]) == 1
    assert data["trades"][0]["on_book"] == 1


def test_api_trades_book_param_filters_off_book_only(tmp_path):
    app, db = _make_app(tmp_path)
    conn = store.connect(db)
    pid = _pred(conn, mark_ts=900, p_up=0.6)
    store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper", side="yes",
        contracts=10, price_cents=52, fee_cents=0, ts=1000, on_book=1)
    store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper", side="no",
        contracts=5, price_cents=40, fee_cents=0, ts=2000, on_book=0)
    conn.close()
    data = app.test_client().get("/api/trades?book=off").get_json()
    assert len(data["trades"]) == 1
    assert data["trades"][0]["on_book"] == 0


def test_api_records_lists_open_live_orders(tmp_path):
    import dataclasses
    from btc_edge import store, webapp
    from btc_edge.config import Config
    db = str(tmp_path / "t.db")
    conn = store.connect(db)
    store.insert_live_order(conn, kalshi_order_id="k1", client_order_id="be-1",
        prediction_id=1, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=100)
    conn.close()
    app = webapp.create_app(dataclasses.replace(Config(), db_path=db))
    app.testing = True
    data = app.test_client().get("/api/records").get_json()
    assert data["live_orders"][0]["kalshi_order_id"] == "k1"
    assert data["gate"]["env"] == "prod"


def test_api_records_omits_closed_live_orders_and_includes_env_per_row(tmp_path):
    import dataclasses
    from btc_edge import store, webapp
    from btc_edge.config import Config
    db = str(tmp_path / "t.db")
    conn = store.connect(db)
    store.insert_live_order(conn, kalshi_order_id="k1", client_order_id="be-1",
        prediction_id=1, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=100)
    store.insert_live_order(conn, kalshi_order_id="k2", client_order_id="be-2",
        prediction_id=2, ticker="M2", env="prod", side="no", price_cents=52,
        contracts=3, placed_ts=200)
    store.close_live_order(conn, 2, "cancelled", 250)  # k2 no longer open
    conn.close()
    app = webapp.create_app(dataclasses.replace(Config(), db_path=db))
    app.testing = True
    data = app.test_client().get("/api/records").get_json()
    assert len(data["live_orders"]) == 1
    assert data["live_orders"][0]["env"] == "demo"


def test_api_trades_book_param_default_and_all_returns_both(tmp_path):
    app, db = _make_app(tmp_path)
    conn = store.connect(db)
    pid = _pred(conn, mark_ts=900, p_up=0.6)
    store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper", side="yes",
        contracts=10, price_cents=52, fee_cents=0, ts=1000, on_book=1)
    store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper", side="no",
        contracts=5, price_cents=40, fee_cents=0, ts=2000, on_book=0)
    conn.close()
    c = app.test_client()
    assert len(c.get("/api/trades").get_json()["trades"]) == 2  # default: no filter
    assert len(c.get("/api/trades?book=all").get_json()["trades"]) == 2
