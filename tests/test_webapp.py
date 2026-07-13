import pytest
from btc_edge import store, webapp
from btc_edge.config import Config


def _app(tmp_path):
    db = str(tmp_path / "t.db")
    store.connect(db).close()          # create schema with a WRITABLE connect
    import dataclasses
    cfg = dataclasses.replace(Config(), db_path=db)
    app = webapp.create_app(cfg)
    app.testing = True
    return app


def test_pages_render(tmp_path):
    c = _app(tmp_path).test_client()
    assert c.get("/").status_code == 200
    assert b"BTC-Edge" in c.get("/").data
    assert c.get("/results").status_code == 200


def test_static_pages_render_even_with_missing_db(tmp_path):
    # / and /results only render templates -- they must not 500 just because
    # the DB file doesn't exist yet (dead _db() calls removed from both routes;
    # store.connect_ro would raise FileNotFoundError if either route still
    # called it).
    import dataclasses
    cfg = dataclasses.replace(Config(), db_path=str(tmp_path / "missing.db"))
    app = webapp.create_app(cfg)
    app.testing = True
    c = app.test_client()
    assert c.get("/").status_code == 200
    assert c.get("/results").status_code == 200


def test_connect_ro_rejects_missing_and_writes(tmp_path):
    with pytest.raises(FileNotFoundError):
        store.connect_ro(str(tmp_path / "missing.db"))
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    ro = store.connect_ro(db)
    import sqlite3
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("INSERT INTO gaps VALUES(1, 1)")
