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
    assert c.get("/model").status_code == 200
    assert c.get("/money").status_code == 200
    assert c.get("/simulator").status_code == 200


def test_results_redirects_to_money_for_bookmarks(tmp_path):
    c = _app(tmp_path).test_client()
    r = c.get("/results")
    assert r.status_code == 302
    assert r.headers["Location"] == "/money"


def test_nav_lists_primary_and_advanced_pages(tmp_path):
    # V1 redesign (2026-07-16): plain-language primary nav, dense operator
    # pages preserved as Advanced links on the right.
    body = _app(tmp_path).test_client().get("/").data
    assert b'href="/"' in body
    assert b'href="/performance"' in body
    assert b'href="/activity"' in body
    assert b'href="/system"' in body
    assert b'href="/settings"' in body
    for advanced in (b'href="/signal"', b'href="/model"', b'href="/money"',
                     b'href="/simulator"', b'href="/health"'):
        assert advanced in body


def test_money_page_has_money_book_badge(tmp_path):
    body = _app(tmp_path).test_client().get("/money").data
    assert b"MONEY BOOK" in body


def test_model_page_has_model_record_badge_and_chart_canvas(tmp_path):
    body = _app(tmp_path).test_client().get("/model").data
    assert b"MODEL RECORD" in body
    assert b'id="phatChart"' in body


def test_simulator_page_has_ledger_cta_and_equity_chart(tmp_path):
    body = _app(tmp_path).test_client().get("/simulator").data
    assert b'id="ledgerCta"' in body
    assert b'id="equityChart"' in body
    assert b'data-max-contracts="100"' in body


def test_signal_page_has_live_indicator(tmp_path):
    # moved from / to /signal in the V1 redesign; content unchanged
    body = _app(tmp_path).test_client().get("/signal").data
    assert b'id="live-dot"' in body


def test_static_pages_render_even_with_missing_db(tmp_path):
    # These pages only render templates -- they must not 500 just because the
    # DB file doesn't exist yet (dead _db() calls removed from these routes;
    # store.connect_ro would raise FileNotFoundError if any of them still
    # called it). /results is a plain redirect, also DB-free.
    import dataclasses
    cfg = dataclasses.replace(Config(), db_path=str(tmp_path / "missing.db"))
    app = webapp.create_app(cfg)
    app.testing = True
    c = app.test_client()
    assert c.get("/").status_code == 200
    assert c.get("/model").status_code == 200
    assert c.get("/money").status_code == 200
    assert c.get("/simulator").status_code == 200
    assert c.get("/results").status_code == 302


def test_connect_ro_rejects_missing_and_writes(tmp_path):
    with pytest.raises(FileNotFoundError):
        store.connect_ro(str(tmp_path / "missing.db"))
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    ro = store.connect_ro(db)
    import sqlite3
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("INSERT INTO gaps VALUES(1, 1)")
