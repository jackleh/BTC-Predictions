import os
import textwrap
from btc_edge.config import load_config

def test_defaults(tmp_path):
    cfg = load_config(str(tmp_path / "missing.toml"))
    assert cfg.mode == "paper"
    assert cfg.series_ticker == "KXBTC15M"
    assert cfg.entry_delay_s == 5
    assert cfg.min_ev_cents == 2.0
    assert cfg.kelly_sizing is True
    assert cfg.gate_passed is False

def test_toml_overrides_and_env_secrets(tmp_path, monkeypatch):
    p = tmp_path / "config.toml"
    p.write_text(textwrap.dedent("""
        mode = "paper"
        kelly_sizing = false
        flat_contracts = 3
        [gate]
        passed = false
    """))
    monkeypatch.setenv("KALSHI_API_KEY_ID", "key-123")
    monkeypatch.setenv("KALSHI_PRIVATE_KEY_PATH", "/tmp/k.pem")
    cfg = load_config(str(p))
    assert cfg.kelly_sizing is False
    assert cfg.flat_contracts == 3
    assert cfg.kalshi_key_id == "key-123"

def test_live_requires_gate(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('mode = "live"\n')
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "gate" in str(e)

def test_v2_defaults_and_execution_validation(tmp_path):
    cfg = load_config(str(tmp_path / "missing.toml"))
    assert cfg.execution == "maker"
    assert cfg.maker_margin_cents == 2.0
    assert cfg.quote_loop_seconds == 30
    assert (cfg.quote_window_start_s, cfg.quote_window_end_s) == (60, 780)
    assert cfg.replay_fill_volume_fraction == 0.10
    assert cfg.snapshot_seconds == 20
    assert cfg.models_v2_dir == "models/v2"
    p = tmp_path / "bad.toml"
    p.write_text('execution = "yolo"\n')
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "execution" in str(e)

def test_unknown_toplevel_key_raises(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('max_daily_loss_cent = 9999\n')  # typo: missing trailing s
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "max_daily_loss_cent" in str(e)

def test_unknown_gate_key_raises(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('[gate]\npased = true\n')  # typo
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "pased" in str(e)

def test_env_validation_and_demo_resolution(tmp_path, monkeypatch):
    p = tmp_path / "config.toml"
    # db_path set to a scratch path: env=demo now requires a non-default
    # db_path (see I2's test_demo_env_rejects_default_db_path below) -- this
    # test is about env/gate resolution, not that guard, so it opts out with
    # a harmless custom path rather than tripping it.
    p.write_text('env = "demo"\nmode = "live"\ndb_path = "data/demo.db"\n')   # no gate: demo needs none
    monkeypatch.setenv("KALSHI_DEMO_API_KEY_ID", "demo-key")
    monkeypatch.setenv("KALSHI_DEMO_PRIVATE_KEY_PATH", "/tmp/demo.pem")
    monkeypatch.setenv("KALSHI_API_KEY_ID", "prod-key")
    cfg = load_config(str(p))
    assert cfg.env == "demo"
    assert "demo" in cfg.kalshi_base
    assert cfg.kalshi_key_id == "demo-key"
    assert cfg.kalshi_private_key_path == "/tmp/demo.pem"

def test_prod_live_still_requires_gate(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('env = "prod"\nmode = "live"\n')
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "gate" in str(e)

def test_live_taker_combo_rejected(tmp_path, monkeypatch):
    # The live rails wire only the maker path; live+taker would place real
    # taker orders blind to real losses (run_cycle's risk read is paper-
    # scoped). load_config must reject it outright.
    monkeypatch.setenv("KALSHI_DEMO_API_KEY_ID", "demo-key")
    monkeypatch.setenv("KALSHI_DEMO_PRIVATE_KEY_PATH", "/tmp/demo.pem")
    p = tmp_path / "config.toml"
    p.write_text('env = "demo"\nmode = "live"\nexecution = "taker"\n')
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "execution=maker" in str(e)
    # live+maker+demo still loads fine (custom db_path: see I2's demo/db_path
    # guard below -- unrelated to this test's execution-combo focus)
    p.write_text('env = "demo"\nmode = "live"\nexecution = "maker"\n'
                 'db_path = "data/demo.db"\n')
    assert load_config(str(p)).execution == "maker"
    # paper+taker is unaffected (no live real-money path)
    p.write_text('mode = "paper"\nexecution = "taker"\n')
    assert load_config(str(p)).execution == "taker"

def test_bad_env_rejected(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('env = "staging"\n')
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "env" in str(e)

# --- I2: env=demo must not share the production db_path (cheap guard --
# trades has no env column, so a demo fill on a shared DB is indistinguishable
# from prod in risk_state_from_db(mode=live), and a demo win could mask a
# prod daily-loss halt). ---

def test_demo_env_rejects_default_db_path(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('env = "demo"\n')   # db_path left at the Config default
    try:
        load_config(str(p))
        assert False, "expected ValueError"
    except ValueError as e:
        assert "db_path" in str(e)

def test_demo_env_with_custom_db_path_loads(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('env = "demo"\ndb_path = "data/demo.db"\n')
    cfg = load_config(str(p))
    assert cfg.env == "demo" and cfg.db_path == "data/demo.db"

def test_prod_env_with_default_db_path_loads(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('env = "prod"\n')   # prod is exempt from the demo/db_path guard
    cfg = load_config(str(p))
    assert cfg.env == "prod" and cfg.db_path == "data/btc_edge.db"

# --- Realistic-Fills Task 2 fix wave 1: replay_print_participation must be in
# (0, 1] -- an out-of-range value (e.g. 5.0) would silently scale replay fills
# 5x, corrupting every gate/replay number downstream. ---

def test_replay_print_participation_in_range_accepted(tmp_path):
    p = tmp_path / "config.toml"
    p.write_text('replay_print_participation = 0.25\n')
    assert load_config(str(p)).replay_print_participation == 0.25
    p.write_text('replay_print_participation = 1.0\n')
    assert load_config(str(p)).replay_print_participation == 1.0

def test_replay_print_participation_out_of_range_rejected(tmp_path):
    p = tmp_path / "config.toml"
    for bad in ("0.0", "1.5"):
        p.write_text(f'replay_print_participation = {bad}\n')
        try:
            load_config(str(p))
            assert False, "expected ValueError"
        except ValueError as e:
            assert "replay_print_participation" in str(e)
