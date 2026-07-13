import dataclasses
import json

from btc_edge import store, webapp
from btc_edge.config import Config


def _make_app(tmp_path):
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db)
    app = webapp.create_app(cfg)
    app.testing = True
    return app, db


def test_api_stream_once_emits_single_update_event(tmp_path):
    app, db = _make_app(tmp_path)
    r = app.test_client().get("/api/stream?once=1")
    assert r.status_code == 200
    assert r.mimetype == "text/event-stream"
    assert r.headers.get("Cache-Control") == "no-cache"
    body = r.get_data(as_text=True)
    assert "event: update" in body
    assert "data:" in body


def test_api_stream_once_reports_current_pred_id(tmp_path):
    app, db = _make_app(tmp_path)
    conn = store.connect(db)
    pid = store.insert_prediction(
        conn, mark_ts=1000, ticker="M", p_up=0.5, baseline_p=0.5, strike=100.0,
        typical_move_bps=10.0, features_json="{}", model_version="v2",
        decided="rest_yes", reason="")
    conn.close()

    r = app.test_client().get("/api/stream?once=1")
    body = r.get_data(as_text=True)
    data_line = next(line for line in body.splitlines() if line.startswith("data:"))
    payload = json.loads(data_line[len("data:"):].strip())
    assert payload["pred_id"] == pid


def test_api_stream_once_with_no_predictions_reports_null_pred_id(tmp_path):
    app, db = _make_app(tmp_path)
    r = app.test_client().get("/api/stream?once=1")
    body = r.get_data(as_text=True)
    data_line = next(line for line in body.splitlines() if line.startswith("data:"))
    payload = json.loads(data_line[len("data:"):].strip())
    assert payload["pred_id"] is None
