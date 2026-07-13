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
