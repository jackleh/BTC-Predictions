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
