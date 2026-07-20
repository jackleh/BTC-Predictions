import pytest
from btc_edge import candidates as CD
from btc_edge.config import Config

def _results(**cands):
    return {"incumbent": {"pnl_cents": 500},
            "candidates": {n: {"pnl_cents": 900, "passes_bar": passes}
                           for n, passes in cands.items()}}

def test_appends_survivors_only(tmp_path):
    path = tmp_path / "challengers.toml"
    path.write_text('[[challenger]]\nname = "existing"\nmodels_dir = "models/v2"\n')
    added = CD.register_stage(_results(**{"cand-a": True, "cand-b": False}),
                              Config(), challengers_path=str(path),
                              candidates_root="models/candidates")
    assert added == ["cand-a"]
    text = path.read_text()
    assert 'name = "cand-a"' in text
    assert 'models_dir = "models/candidates/cand-a"' in text
    assert 'model_group = "cand-a"' in text
    assert "cand-b" not in text
    assert 'name = "existing"' in text            # original preserved

def test_idempotent(tmp_path):
    path = tmp_path / "challengers.toml"
    path.write_text("")
    r = _results(**{"cand-a": True})
    assert CD.register_stage(r, Config(), challengers_path=str(path)) == ["cand-a"]
    assert CD.register_stage(r, Config(), challengers_path=str(path)) == []
    assert path.read_text().count('name = "cand-a"') == 1

def test_no_survivors_no_touch(tmp_path):
    path = tmp_path / "challengers.toml"
    path.write_text("# untouched\n")
    assert CD.register_stage(_results(**{"cand-a": False}), Config(),
                             challengers_path=str(path)) == []
    assert path.read_text() == "# untouched\n"

def test_invalid_survivor_name_leaves_file_intact(tmp_path):
    path = tmp_path / "challengers.toml"
    original = '[[challenger]]\nname = "existing"\nmodels_dir = "models/v2"\n'
    path.write_text(original)
    bad = {"incumbent": {"pnl_cents": 0},
           "candidates": {"bad name!": {"pnl_cents": 1, "passes_bar": True}}}
    with pytest.raises(ValueError):
        CD.register_stage(bad, Config(), challengers_path=str(path))
    assert path.read_text() == original           # atomic: original untouched

def test_missing_challengers_file_created(tmp_path):
    path = tmp_path / "challengers.toml"
    added = CD.register_stage(_results(**{"cand-a": True}), Config(),
                              challengers_path=str(path))
    assert added == ["cand-a"] and path.exists()

def test_read_results(tmp_path):
    root = tmp_path / "c"; root.mkdir()
    (root / "results.json").write_text('{"incumbent": {}, "candidates": {}}')
    assert CD.read_results(str(root)) == {"incumbent": {}, "candidates": {}}
    with pytest.raises(ValueError, match="candidates eval"):
        CD.read_results(str(tmp_path / "nope"))
