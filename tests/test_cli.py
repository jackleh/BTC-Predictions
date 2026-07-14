import dataclasses

import pytest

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


def test_gate_v2_cli_runs_prints_mode_with_config_participation(tmp_path, monkeypatch, capsys):
    """`btc-edge gate --v2` must drive run_maker_replay in prints mode with
    the loaded config (whose replay_print_participation governs print fills
    -- gate has no --participation override), and the printed verdict must
    be evaluate_gate over that replay result: here the fake's traded-subset
    brier wins Track A (all-positive months -> strong), while the empty tmp
    paper book fails Track B, so overall is False and the process exits 1."""
    from btc_edge import model as model_mod, movestats, replay_v2
    from btc_edge.replay import ReplayResult

    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db, replay_print_participation=0.37)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)

    class FakeModel:
        version = "v2-test"
        train_end_ts = 0
    monkeypatch.setattr(model_mod, "load", lambda d: FakeModel())
    monkeypatch.setattr(movestats, "load_stats", lambda p: {"buckets": {}})

    seen = {}
    def fake_replay(conn, m, stats, cfg_arg, price_source="binance",
                    collect=None, fill_mode="candles"):
        seen["fill_mode"] = fill_mode
        seen["participation"] = cfg_arg.replay_print_participation
        r = ReplayResult()
        r.fill_mode = fill_mode
        r.pnl_cents = 1000
        r.first_close_ts, r.last_close_ts = 0, 91 * 86400
        r.monthly_pnl = {"2026-05": 500, "2026-06": 500}
        r.n_traded = 40
        r.brier_traded_model, r.brier_traded_price = 0.20, 0.22
        return r
    monkeypatch.setattr(replay_v2, "run_maker_replay", fake_replay)

    with pytest.raises(SystemExit) as ei:
        cli.main(["gate", "--v2"])
    assert ei.value.code == 1                      # Track B empty -> overall False

    out = capsys.readouterr().out
    assert seen["fill_mode"] == "prints"           # v2 gate path is prints-mode
    assert seen["participation"] == 0.37           # cfg value reaches the replay
    assert "v2=True" in out
    assert '"track_a_pass": true' in out           # traded-subset brier won
    assert '"track_a_strong": true' in out         # all monthly buckets positive
    assert '"overall": false' in out
    assert "track A" not in out                    # no track A failure reasons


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
