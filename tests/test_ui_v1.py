import dataclasses

from btc_edge import store, webapp
from btc_edge.config import Config


def _app(tmp_path):
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db,
                              demo_db_path=str(tmp_path / "none.db"))
    app = webapp.create_app(cfg, now_fn=lambda: 2000)
    app.testing = True
    return app


def test_new_pages_render(tmp_path):
    c = _app(tmp_path).test_client()
    for path, marker in (("/", b"RIGHT NOW"),
                         ("/performance", b"Performance"),
                         ("/activity", b"Activity"),
                         ("/system", b"System"),
                         ("/settings", b"Settings")):
        r = c.get(path)
        assert r.status_code == 200 and marker in r.data, path


def test_old_pages_still_reachable(tmp_path):
    c = _app(tmp_path).test_client()
    for path in ("/signal", "/model", "/money", "/simulator", "/health"):
        assert c.get(path).status_code == 200, path


def test_api_overview_shape_on_empty_db(tmp_path):
    d = _app(tmp_path).test_client().get("/api/overview").get_json()
    assert set(d) >= {"now", "signal", "today", "gate", "book", "system"}
    assert d["today"]["trades"] == 0
    g = d["gate"]
    assert g["passed"] is False and 0 <= g["progress"] <= 1
    assert g["checks"]["trades"]["need"] == 150
    assert d["book"]["settled"] == 0
    assert "ok" in d["system"]
