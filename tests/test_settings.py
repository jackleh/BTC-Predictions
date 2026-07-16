import dataclasses
import json

import pytest

from btc_edge import store, webapp
from btc_edge.config import Config, load_config, update_config_file

BASE_TOML = """\
# leading comment survives
mode = "paper"
max_daily_loss_cents = 5000
# a comment between keys
maker_margin_cents = 10.0
min_ev_cents = 10.0

[gate]
passed = false
"""


def _write(tmp_path, text=BASE_TOML):
    p = tmp_path / "config.toml"
    p.write_text(text)
    return str(p)


def test_update_rewrites_existing_key_preserving_comments(tmp_path):
    path = _write(tmp_path)
    update_config_file(path, {"max_daily_loss_cents": 750})
    text = open(path).read()
    assert "max_daily_loss_cents = 750" in text
    assert "# leading comment survives" in text
    assert "# a comment between keys" in text
    assert load_config(path).max_daily_loss_cents == 750


def test_update_inserts_new_key_above_section(tmp_path):
    path = _write(tmp_path)
    update_config_file(path, {"bankroll_cents": 10000, "kelly_sizing": False})
    cfg = load_config(path)
    assert cfg.bankroll_cents == 10000 and cfg.kelly_sizing is False
    text = open(path).read()
    assert text.index("bankroll_cents") < text.index("[gate]")
    # gate section untouched
    assert cfg.gate_passed is False


def test_update_rejects_non_whitelisted_and_mistyped(tmp_path):
    path = _write(tmp_path)
    before = open(path).read()
    with pytest.raises(ValueError, match="not editable"):
        update_config_file(path, {"db_path": "evil.db"})
    with pytest.raises(ValueError, match="must be a bool"):
        update_config_file(path, {"kelly_sizing": 1})
    with pytest.raises(ValueError, match="must be a number"):
        update_config_file(path, {"min_ev_cents": "ten"})
    assert open(path).read() == before  # untouched on every rejection


def test_update_validation_failure_leaves_file_untouched(tmp_path):
    # The temp-validate backstop: if the file is already broken (here, a key
    # load_config fails loudly on), the writer must refuse and leave every
    # byte alone rather than persist a config the daemon can't boot from.
    path = _write(tmp_path, BASE_TOML.replace(
        "[gate]", "bogus_key = 1\n\n[gate]"))
    before = open(path).read()
    with pytest.raises(ValueError, match="unknown config key"):
        update_config_file(path, {"max_bankroll_pct": 0.05})
    assert open(path).read() == before


def _app(tmp_path):
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg_path = _write(tmp_path)
    cfg = dataclasses.replace(Config(), db_path=db,
                              demo_db_path=str(tmp_path / "none.db"))
    app = webapp.create_app(cfg, config_path=cfg_path)
    app.testing = True
    return app, db, cfg_path


def test_api_config_get_reads_file_and_daemon_snapshot(tmp_path):
    app, db, cfg_path = _app(tmp_path)
    c = app.test_client()
    d = c.get("/api/config").get_json()
    assert d["file"]["max_daily_loss_cents"] == 5000
    assert d["daemon"] is None and d["daemon_stale"] is False
    # daemon snapshot present and matching -> not stale
    conn = store.connect(db)
    snap = {k: d["file"][k] for k in d["file"]} | {"_started_ts": 1}
    store.set_state(conn, "daemon_config", json.dumps(snap))
    conn.close()
    d2 = c.get("/api/config").get_json()
    assert d2["daemon_stale"] is False
    # file drifts -> stale
    update_config_file(cfg_path, {"max_daily_loss_cents": 900})
    d3 = c.get("/api/config").get_json()
    assert d3["daemon_stale"] is True


def test_api_config_post_writes_and_echoes(tmp_path):
    app, db, cfg_path = _app(tmp_path)
    c = app.test_client()
    r = c.post("/api/config", json={"bankroll_cents": 20000,
                                    "kelly_fraction": 0.5})
    assert r.status_code == 200
    d = r.get_json()
    assert d["file"]["bankroll_cents"] == 20000
    assert load_config(cfg_path).kelly_fraction == 0.5


def test_api_config_post_rejects_bad_keys(tmp_path):
    app, db, cfg_path = _app(tmp_path)
    c = app.test_client()
    before = open(cfg_path).read()
    r = c.post("/api/config", json={"db_path": "evil.db"})
    assert r.status_code == 400 and "not editable" in r.get_json()["error"]
    r2 = c.post("/api/config", json={})
    assert r2.status_code == 400
    assert open(cfg_path).read() == before


def test_api_daemon_restart_signals_prod_pattern_only(tmp_path, monkeypatch):
    app, db, cfg_path = _app(tmp_path)
    seen = {}
    class _R:
        returncode = 0
    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return _R()
    import subprocess
    monkeypatch.setattr(subprocess, "run", fake_run)
    r = app.test_client().post("/api/daemon/restart")
    assert r.get_json()["signalled"] is True
    assert seen["cmd"][:2] == ["pkill", "-f"]
    assert seen["cmd"][2].endswith("btc-edge run$")   # anchored: excludes demo


def test_live_cfg_refreshes_editable_knobs_from_file(tmp_path):
    # The webapp must serve CURRENT file values for UI-editable knobs without
    # a process restart: file wins over the startup cfg snapshot, and a later
    # file edit is picked up on the next request (mtime-cached).
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg_path = _write(tmp_path)          # file says max_daily_loss_cents 5000
    cfg = dataclasses.replace(Config(), db_path=db, max_daily_loss_cents=1234,
                              demo_db_path=str(tmp_path / "none.db"))
    app = webapp.create_app(cfg, config_path=cfg_path)
    app.testing = True
    c = app.test_client()
    assert c.get("/api/records").get_json()["risk"]["max_daily_loss_cents"] == 5000
    update_config_file(cfg_path, {"max_daily_loss_cents": 900})
    assert c.get("/api/records").get_json()["risk"]["max_daily_loss_cents"] == 900


def test_static_cfg_without_config_path(tmp_path):
    # No config_path (tests/embedding): cfg is pinned exactly as passed, even
    # when a config.toml exists somewhere.
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db, max_daily_loss_cents=1234,
                              demo_db_path=str(tmp_path / "none.db"))
    app = webapp.create_app(cfg)
    app.testing = True
    d = app.test_client().get("/api/records").get_json()
    assert d["risk"]["max_daily_loss_cents"] == 1234


def test_settings_page_renders(tmp_path):
    app, db, cfg_path = _app(tmp_path)
    r = app.test_client().get("/settings")
    assert r.status_code == 200 and b"Settings" in r.data
