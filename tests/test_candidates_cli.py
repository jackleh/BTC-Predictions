import dataclasses
import json
from btc_edge import cli
from btc_edge.config import Config

def test_cli_register_appends_and_prints(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "models" / "candidates"
    root.mkdir(parents=True)
    (root / "results.json").write_text(json.dumps(
        {"incumbent": {"pnl_cents": 0},
         "candidates": {"cand-a": {"pnl_cents": 100, "passes_bar": True}}}))
    (tmp_path / "challengers.toml").write_text("")
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: Config())
    cli.main(["candidates", "register"])
    out = capsys.readouterr().out
    assert "cand-a" in out and "restart" in out.lower()
    assert 'name = "cand-a"' in (tmp_path / "challengers.toml").read_text()

def test_starter_candidates_toml_loads_to_nine():
    from btc_edge.candidates import load_candidates
    settings, cands = load_candidates("candidates.toml")
    assert len(cands) == 9
    assert settings["eval_days"] == 21
    names = {c.name for c in cands}
    assert "cand-prices" in names
    assert sum(1 for c in cands if c.features == "prices") == 1
