import dataclasses
import os
from pathlib import Path
import pytest
from btc_edge import store, promote
from btc_edge import challengers as C
from btc_edge.config import Config

def _register(conn, name, knobs, models_dir):
    cfg = dataclasses.replace(Config(), **knobs)
    C.register_challengers(conn, [C.Challenger(name, "v2", models_dir, cfg, True, knobs)])

def _win(conn, name):  # make `name` clear the gate bar: many winning settled trades
    b = C.ChallengerBook(conn, name)
    for i in range(300):
        pid = b.insert_prediction(mark_ts=i, ticker="T", p_up=0.6, baseline_p=0.5,
            strike=1.0, typical_move_bps=1.0, features_json="{}", model_version="v",
            decided="rest_yes", reason="")
        tid = b.insert_trade(prediction_id=pid, ticker="T", side="yes", contracts=1,
            price_cents=40, fee_cents=0, ts=i * 6000, on_book=1)  # spans > 14 days
        conn.execute("UPDATE challenger_trades SET status='settled', result='yes', pnl_cents=60 WHERE id=?", (tid,))
    conn.commit()

def _setup_fs(tmp_path):
    models = tmp_path / "models" / "v2"; models.mkdir(parents=True)
    (models / "model.json").write_text("{}")
    cfg = tmp_path / "config.toml"
    cfg.write_text('mode = "paper"\nmaker_margin_cents = 2.0\n')
    return str(tmp_path / "models"), str(cfg)

def test_refuses_below_bar(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _register(conn, "v2-weak", {"maker_margin_cents": 4.0}, str(tmp_path / "unused-src"))
    models_root, cfgp = _setup_fs(tmp_path)
    with pytest.raises(ValueError, match="bar"):
        promote.promote(conn, "v2-weak", config_path=cfgp, models_root=models_root)

def test_promote_backs_up_copies_and_applies_whitelisted(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    src = tmp_path / "win-src"; src.mkdir()
    (src / "model.json").write_text('{"marker":"winner-bundle"}')
    _register(conn, "v2-strong", {"maker_margin_cents": 4.0}, str(src))
    _win(conn, "v2-strong")
    models_root, cfgp = _setup_fs(tmp_path)
    report = promote.promote(conn, "v2-strong", config_path=cfgp, models_root=models_root,
                             backups_root=str(tmp_path / "backups"), now_ts=123)
    # backup exists
    assert os.path.isdir(str(tmp_path / "backups" / "promote-123"))
    # whitelisted knob applied to config
    assert "maker_margin_cents = 4" in open(cfgp).read()
    assert "v2-strong" in report
    # the winner's OWN bundle landed in the incumbent slot (not stale/real data)
    assert '"marker":"winner-bundle"' in (Path(models_root) / "v2" / "model.json").read_text()

def test_force_promotes_below_bar(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    src = tmp_path / "force-src"; src.mkdir()
    (src / "model.json").write_text('{"marker":"force-bundle"}')
    _register(conn, "v2-weak-force", {"maker_margin_cents": 4.0}, str(src))
    models_root, cfgp = _setup_fs(tmp_path)
    backups_root = str(tmp_path / "backups")
    report = promote.promote(conn, "v2-weak-force", force=True, config_path=cfgp,
                              models_root=models_root, backups_root=backups_root, now_ts=456)
    assert report
    assert os.path.isdir(os.path.join(backups_root, "promote-456"))
    assert '"marker":"force-bundle"' in (Path(models_root) / "v2" / "model.json").read_text()

def test_unknown_name_raises(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    models_root, cfgp = _setup_fs(tmp_path)
    with pytest.raises(ValueError, match="unknown"):
        promote.promote(conn, "nope", config_path=cfgp, models_root=models_root)
