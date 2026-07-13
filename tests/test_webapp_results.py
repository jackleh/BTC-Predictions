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
    """Insert and settle a trade."""
    tid = store.insert_trade(
        conn, prediction_id=pid, ticker="M", mode="paper", side=side,
        contracts=1, price_cents=price_cents, fee_cents=0, ts=ts)
    store.settle_trade(conn, tid, result, pnl_cents)


def test_api_records_with_brier_fixture(tmp_path):
    """Test /api/records with the Task 14-v1 Brier fixture.

    Fixture: YES-win p=0.6@52, NO-loss p=0.3@54
    Expected: pnl_cents=-7 (47-54), settled=2, brier_model=0.325, brier_market=0.261
    """
    app, db = _make_app(tmp_path)
    conn = store.connect(db)

    # Trade 1: YES-win p=0.6@52
    # mark_ts=1000, ts=1060, side="yes", p_up=0.6, result="yes"
    # p_model = 0.6, won = 1.0, sq_m = (0.6-1)^2 = 0.16
    # p_mkt = 52/100 = 0.52, sq_k = (0.52-1)^2 = 0.2304
    pid1 = _pred(conn, mark_ts=1000, p_up=0.6)
    _settled(conn, pid=pid1, ts=1060, side="yes", price_cents=52,
            result="yes", pnl_cents=47)

    # Trade 2: NO-loss p=0.3@54
    # mark_ts=2000, ts=2180, side="no", p_up=0.3, result="yes"
    # p_model = 1-0.3 = 0.7, won = 0.0, sq_m = (0.7-0)^2 = 0.49
    # p_mkt = 54/100 = 0.54, sq_k = (0.54-0)^2 = 0.2916
    pid2 = _pred(conn, mark_ts=2000, p_up=0.3)
    _settled(conn, pid=pid2, ts=2180, side="no", price_cents=54,
            result="yes", pnl_cents=-54)

    conn.close()

    # Test /api/records
    c = app.test_client()
    r = c.get("/api/records")
    assert r.status_code == 200
    body = r.get_json()

    # Check paper_summary fields
    assert body["settled"] == 2
    assert body["pnl_cents"] == 47 + (-54)  # -7
    assert body["wins"] == 1  # Only trade 1 won
    assert body["brier_model"] == pytest.approx(0.325)
    assert body["brier_market"] == pytest.approx(0.261)

    # Check calibration buckets exist and sum n=2
    assert "calibration" in body
    assert isinstance(body["calibration"], list)
    n_sum = sum(b.get("n", 0) for b in body["calibration"])
    assert n_sum == 2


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
