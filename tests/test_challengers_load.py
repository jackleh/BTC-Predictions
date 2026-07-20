import pytest
from btc_edge.config import Config
from btc_edge import challengers as C

def _write(tmp_path, text):
    p = tmp_path / "challengers.toml"
    p.write_text(text)
    return str(p)

def test_missing_file_is_empty(tmp_path):
    assert C.load_challengers(str(tmp_path / "nope.toml"), Config()) == []

def test_explicit_challenger(tmp_path):
    path = _write(tmp_path, '''
[[challenger]]
name = "wide-band"
models_dir = "models/v2"
knobs = { maker_margin_cents = 4.0, kelly_sizing = false }
''')
    cs = C.load_challengers(path, Config())
    assert len(cs) == 1
    c = cs[0]
    assert c.name == "wide-band" and c.model_group == "wide-band"
    assert c.models_dir == "models/v2" and c.enabled is True
    assert c.cfg.maker_margin_cents == 4.0 and c.cfg.kelly_sizing is False
    # untouched knob inherits the base config
    assert c.cfg.min_ev_cents == Config().min_ev_cents

def test_grid_expands_to_product(tmp_path):
    path = _write(tmp_path, '''
[[grid]]
model_group = "v2"
models_dir = "models/v2"
axes = { maker_margin_cents = [1.0, 2.0, 3.0], kelly_sizing = [true, false] }
''')
    cs = C.load_challengers(path, Config())
    assert len(cs) == 6
    assert all(c.model_group == "v2" for c in cs)
    # deterministic, stable, unique names
    names = [c.name for c in cs]
    assert len(set(names)) == 6
    assert "v2-mm1.0-kT" in names and "v2-mm3.0-kF" in names
    # effective configs are correct
    got = {(c.cfg.maker_margin_cents, c.cfg.kelly_sizing) for c in cs}
    assert got == {(1.0, True), (1.0, False), (2.0, True), (2.0, False),
                   (3.0, True), (3.0, False)}

def test_duplicate_name_raises(tmp_path):
    path = _write(tmp_path, '''
[[challenger]]
name = "dup"
models_dir = "models/v2"
[[challenger]]
name = "dup"
models_dir = "models/v2"
''')
    with pytest.raises(ValueError, match="duplicate"):
        C.load_challengers(path, Config())

def test_unknown_knob_raises(tmp_path):
    path = _write(tmp_path, '''
[[challenger]]
name = "bad"
models_dir = "models/v2"
knobs = { not_a_real_knob = 1 }
''')
    with pytest.raises(ValueError, match="not_a_real_knob"):
        C.load_challengers(path, Config())

def test_bad_slug_raises(tmp_path):
    path = _write(tmp_path, '''
[[challenger]]
name = "Has Spaces"
models_dir = "models/v2"
''')
    with pytest.raises(ValueError, match="slug"):
        C.load_challengers(path, Config())

def test_empty_axis_raises(tmp_path):
    path = _write(tmp_path, '''
[[grid]]
model_group = "v2"
models_dir = "models/v2"
axes = { maker_margin_cents = [] }
''')
    with pytest.raises(ValueError, match="empty"):
        C.load_challengers(path, Config())
