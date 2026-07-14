import dataclasses

from btc_edge import cli, store
from btc_edge.config import Config


def test_health_smoke_on_tmp_db_exits_zero_and_never_crashes(tmp_path, monkeypatch, capsys):
    """`btc-edge health` against a freshly-created (empty) tmp DB, no
    credentials configured, no logs/daemon.err in cwd -- every optional
    piece must degrade gracefully rather than raising, and the process must
    still report success (exit 0)."""
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db, kalshi_key_id="", kalshi_private_key_path="")
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.chdir(tmp_path)  # no logs/daemon.err here -> "not found" path

    cli.main(["health"])  # must not raise -- SystemExit or otherwise

    out = capsys.readouterr().out
    assert "env=prod" in out
    assert "mode=paper" in out
    assert "not found" in out  # daemon.err missing
    assert "skipped (no credentials configured)" in out
    assert "today's paper-book P&L" in out
    assert "today's live-book P&L" in out


def test_health_reports_open_live_orders_and_daemon_log_age(tmp_path, monkeypatch, capsys):
    db = str(tmp_path / "t.db")
    conn = store.connect(db)
    store.insert_live_order(conn, kalshi_order_id="k1", client_order_id="be-1",
        prediction_id=1, ticker="M1", env="prod", side="yes", price_cents=47,
        contracts=5, placed_ts=100)
    conn.close()
    cfg = dataclasses.replace(Config(), db_path=db, env="prod")
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "daemon.err").write_text("hello\n")

    cli.main(["health"])

    out = capsys.readouterr().out
    assert "open live orders (DB, env=prod): 1" in out
    assert "last write" in out


def test_health_survives_db_connect_failure(tmp_path, monkeypatch, capsys):
    """Never crash: a missing/unreadable DB must not raise out of `health`."""
    cfg = dataclasses.replace(Config(), db_path=str(tmp_path / "nonexistent.db"))
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.chdir(tmp_path)

    cli.main(["health"])  # must not raise

    out = capsys.readouterr().out
    assert "unavailable" in out


def test_run_passes_config_flag_path_to_load_config(monkeypatch):
    """`btc-edge run --config PATH` must load that exact path (so a demo
    smoke run can point at a scratch config.toml without touching the
    daemon's default `config.toml`) and hand the resulting Config straight
    to `scheduler.run_daemon`."""
    from btc_edge import scheduler
    seen = {}
    def fake_load_config(path=None):
        seen["path"] = path
        return "CFG"
    monkeypatch.setattr(cli, "load_config", fake_load_config)
    monkeypatch.setattr(scheduler, "run_daemon", lambda cfg: seen.__setitem__("cfg", cfg))

    cli.main(["run", "--config", "/tmp/some-config.toml"])

    assert seen["path"] == "/tmp/some-config.toml"
    assert seen["cfg"] == "CFG"


def test_replay_v2_participation_flag_rejects_out_of_range(capsys):
    """--participation outside (0, 1] must error cleanly at argparse time
    (exit 2), never reaching the replay with a silent 5x fill multiplier."""
    for bad in ("0.0", "5.0", "-0.5"):
        try:
            cli.main(["replay-v2", "--participation", bad])
            assert False, "expected SystemExit"
        except SystemExit as e:
            assert e.code == 2
    assert "participation" in capsys.readouterr().err


def test_run_without_config_flag_uses_default(monkeypatch):
    """No `--config` given -> load_config() gets no path arg (None), i.e.
    the existing default-`config.toml`-in-cwd behavior is unchanged."""
    from btc_edge import scheduler
    seen = {}
    def fake_load_config(path=None):
        seen["path"] = path
        return "CFG"
    monkeypatch.setattr(cli, "load_config", fake_load_config)
    monkeypatch.setattr(scheduler, "run_daemon", lambda cfg: None)

    cli.main(["run"])

    assert seen["path"] is None
