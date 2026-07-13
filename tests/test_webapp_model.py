import dataclasses

from btc_edge import store, webapp
from btc_edge.config import Config


def _make_app(tmp_path):
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db)
    app = webapp.create_app(cfg)
    app.testing = True
    return app, db


def _insert_pred(conn, *, mark_ts, ticker, p_up, created_ts, decided="skip",
                 reason="no_edge", model_version="v2"):
    """Raw INSERT (not store.insert_prediction) so created_ts is controllable --
    the heartbeat/current-interval tests need distinct, ordered created_ts values."""
    conn.execute(
        """INSERT INTO predictions(mark_ts,ticker,p_up,baseline_p,strike,typical_move_bps,
           features,model_version,decided,reason,created_ts)
           VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        (mark_ts, ticker, p_up, 0.5, 100.0, 10.0, "{}", model_version, decided, reason,
         created_ts))
    conn.commit()


def test_api_model_recent_last_40_newest_first_with_expected_fields(tmp_path):
    app, db = _make_app(tmp_path)
    conn = store.connect(db)
    for i in range(3):
        _insert_pred(conn, mark_ts=1000 + i, ticker="M", p_up=0.5 + i * 0.01,
                    created_ts=100 + i, decided="rest_yes", reason="", model_version="v2")
    conn.close()

    data = app.test_client().get("/api/model").get_json()
    recent = data["recent"]
    assert len(recent) == 3
    newest = recent[0]
    assert newest["created_ts"] == 102
    assert newest["mark_ts"] == 1002
    assert newest["ticker"] == "M"
    assert newest["p_up"] == 0.52
    assert newest["decided"] == "rest_yes"
    assert newest["reason"] == ""
    assert newest["model_version"] == "v2"
    assert set(newest.keys()) == {
        "id", "created_ts", "mark_ts", "ticker", "p_up", "decided", "reason",
        "model_version"}
    # oldest of the three is last.
    assert recent[-1]["created_ts"] == 100


def test_api_model_recent_capped_at_40(tmp_path):
    app, db = _make_app(tmp_path)
    conn = store.connect(db)
    for i in range(45):
        _insert_pred(conn, mark_ts=1000 + i, ticker="M", p_up=0.5, created_ts=100 + i)
    conn.close()

    data = app.test_client().get("/api/model").get_json()
    assert len(data["recent"]) == 40
    assert data["recent"][0]["created_ts"] == 144  # newest of the 45 inserted


def test_api_model_current_interval_scoped_to_newest_mark_ts_for_ticker(tmp_path):
    app, db = _make_app(tmp_path)
    conn = store.connect(db)
    # Ticker A, older minute (mark_ts=1000): two heartbeat rows.
    _insert_pred(conn, mark_ts=1000, ticker="A", p_up=0.51, created_ts=100)
    _insert_pred(conn, mark_ts=1000, ticker="A", p_up=0.52, created_ts=130)
    # Ticker A, newest minute (mark_ts=1060): two more heartbeat rows.
    _insert_pred(conn, mark_ts=1060, ticker="A", p_up=0.55, created_ts=200)
    _insert_pred(conn, mark_ts=1060, ticker="A", p_up=0.57, created_ts=210)
    conn.close()

    data = app.test_client().get("/api/model").get_json()
    ci = data["current_interval"]
    assert ci["ticker"] == "A"
    assert ci["points"] == [[200, 0.55], [210, 0.57]]  # ascending, mark_ts==1060 only


def test_api_model_current_interval_follows_newest_prediction_ticker(tmp_path):
    app, db = _make_app(tmp_path)
    conn = store.connect(db)
    _insert_pred(conn, mark_ts=1000, ticker="A", p_up=0.51, created_ts=100)
    _insert_pred(conn, mark_ts=1000, ticker="A", p_up=0.52, created_ts=130)
    # Ticker B is newer overall (higher id), even though it has fewer rows.
    _insert_pred(conn, mark_ts=5000, ticker="B", p_up=0.61, created_ts=300)
    conn.close()

    data = app.test_client().get("/api/model").get_json()
    ci = data["current_interval"]
    assert ci["ticker"] == "B"
    assert ci["points"] == [[300, 0.61]]


def test_api_model_current_interval_empty_when_no_predictions(tmp_path):
    app, db = _make_app(tmp_path)
    data = app.test_client().get("/api/model").get_json()
    assert data["current_interval"] == {"ticker": None, "points": []}


def test_api_model_recent_empty_list_when_no_predictions(tmp_path):
    app, db = _make_app(tmp_path)
    data = app.test_client().get("/api/model").get_json()
    assert data["recent"] == []


def test_api_model_carries_report_blocks(tmp_path):
    app, db = _make_app(tmp_path)
    data = app.test_client().get("/api/model").get_json()
    assert data["model_record"] == {
        "settled": 0, "wins": 0, "pnl_cents": 0, "brier_model": None,
        "on_book_settled": 0, "off_book_settled": 0}
    assert data["minute_brier"] is None
    assert isinstance(data["calibration"], list)
    assert data["fill_quality"]["placed"] == 0
