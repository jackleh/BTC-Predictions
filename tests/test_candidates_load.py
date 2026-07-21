import pytest
from btc_edge import candidates as CD

def _write(tmp_path, text):
    p = tmp_path / "candidates.toml"
    p.write_text(text)
    return str(p)

def test_missing_file_is_empty(tmp_path):
    settings, cands = CD.load_candidates(str(tmp_path / "nope.toml"))
    assert settings["eval_days"] == 21 and cands == []

def test_grid_expands_with_deterministic_names(tmp_path):
    path = _write(tmp_path, '''
[candidates]
eval_days = 14

[[grid]]
name_prefix = "cand"
axes = { max_depth = [3, 7], learning_rate = [0.03, 0.1], train_days = [180, 540] }
''')
    settings, cands = CD.load_candidates(path)
    assert settings["eval_days"] == 14
    assert len(cands) == 8
    names = {c.name for c in cands}
    assert "cand-md3-lr0.03-td180" in names and "cand-md7-lr0.1-td540" in names
    c = next(c for c in cands if c.name == "cand-md7-lr0.1-td540")
    assert c.params == {"max_depth": 7, "learning_rate": 0.1}
    assert c.train_days == 540 and c.features == "v2" and c.shrink is False

def test_oneoff_with_preset_and_defaults(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "cand-prices"
features = "prices"
''')
    _, cands = CD.load_candidates(path)
    assert len(cands) == 1
    c = cands[0]
    assert c.features == "prices" and c.params == {} and c.train_days == 540

def test_unknown_hyperparam_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "bad"
gamma = 1.0
''')
    with pytest.raises(ValueError, match="gamma"):
        CD.load_candidates(path)

def test_unknown_preset_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "bad"
features = "quantum"
''')
    with pytest.raises(ValueError, match="quantum"):
        CD.load_candidates(path)

def test_prices_plus_shrink_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "bad"
features = "prices"
shrink = true
''')
    with pytest.raises(ValueError, match="shrink"):
        CD.load_candidates(path)

def test_duplicate_name_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "dup"
[[candidate]]
name = "dup"
''')
    with pytest.raises(ValueError, match="duplicate"):
        CD.load_candidates(path)

def test_empty_axis_raises(tmp_path):
    path = _write(tmp_path, '''
[[grid]]
name_prefix = "cand"
axes = { max_depth = [] }
''')
    with pytest.raises(ValueError, match="empty"):
        CD.load_candidates(path)

def test_nonpositive_eval_days_raises(tmp_path):
    path = _write(tmp_path, '''
[candidates]
eval_days = 0
''')
    with pytest.raises(ValueError, match="eval_days"):
        CD.load_candidates(path)

def test_unsafe_slug_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "bad name!"
''')
    with pytest.raises(ValueError, match="slug"):
        CD.load_candidates(path)

def test_cross_source_duplicate_raises(tmp_path):
    # a grid-generated name colliding with an explicit one-off
    path = _write(tmp_path, '''
[[grid]]
name_prefix = "cand"
axes = { max_depth = [3] }

[[candidate]]
name = "cand-md3"
''')
    with pytest.raises(ValueError, match="duplicate"):
        CD.load_candidates(path)

def test_grid_without_axes_raises(tmp_path):
    path = _write(tmp_path, '''
[[grid]]
name_prefix = "cand"
''')
    with pytest.raises(ValueError, match="axes"):
        CD.load_candidates(path)

def test_presets_are_v2_subsets():
    from btc_edge.dataset_v2 import V2_FEATURE_NAMES
    for name, cols in CD.FEATURE_PRESETS.items():
        assert set(cols) <= set(V2_FEATURE_NAMES), name

def test_val_days_axis_and_default(tmp_path):
    path = _write(tmp_path, '''
[[grid]]
name_prefix = "cand"
axes = { max_depth = [3], val_days = [7, 14] }

[[candidate]]
name = "cand-plain"
''')
    _, cands = CD.load_candidates(path)
    names = {c.name for c in cands}
    assert "cand-md3-vd7" in names and "cand-md3-vd14" in names
    c7 = next(c for c in cands if c.name == "cand-md3-vd7")
    assert c7.val_days == 7
    plain = next(c for c in cands if c.name == "cand-plain")
    assert plain.val_days == 30          # default matches model.train's

def test_nonpositive_val_days_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "bad"
val_days = 0
''')
    with pytest.raises(ValueError, match="val_days"):
        CD.load_candidates(path)

def test_shrink_scale_axis(tmp_path):
    path = _write(tmp_path, '''
[[grid]]
name_prefix = "cand"
axes = { max_depth = [3], shrink = [true], shrink_scale = [0.5, 0.75] }
''')
    _, cands = CD.load_candidates(path)
    names = {c.name for c in cands}
    assert "cand-md3-shT-sc0.5" in names and "cand-md3-shT-sc0.75" in names
    c = next(c for c in cands if c.name == "cand-md3-shT-sc0.75")
    assert c.shrink_scale == 0.75 and c.shrink is True

def test_shrink_scale_default_is_one(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "plain"
shrink = true
''')
    _, cands = CD.load_candidates(path)
    assert cands[0].shrink_scale == 1.0

def test_shrink_scale_without_shrink_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "bad"
shrink_scale = 0.75
''')
    with pytest.raises(ValueError, match="shrink_scale"):
        CD.load_candidates(path)

def test_nonpositive_shrink_scale_raises(tmp_path):
    path = _write(tmp_path, '''
[[candidate]]
name = "bad"
shrink = true
shrink_scale = 0.0
''')
    with pytest.raises(ValueError, match="shrink_scale"):
        CD.load_candidates(path)
