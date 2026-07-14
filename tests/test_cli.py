import dataclasses
import os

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


def test_train_guards_models_holdout_early_before_config(tmp_path, monkeypatch, capsys):
    """train --out models/holdout/x must exit early with the guard message,
    before touching config/DB. Uses a fail-loudly load_config to prove guard
    runs first."""
    def fail_loudly(*args, **kwargs):
        raise RuntimeError("load_config called -- guard failed to exit early!")
    monkeypatch.setattr(cli, "load_config", fail_loudly)

    with pytest.raises(SystemExit) as ei:
        cli.main(["train", "--out", "models/holdout/x"])
    assert "refusing to write into models/holdout" in str(ei.value.code)

    # Bare models/holdout (exact match, no trailing component) is refused too
    with pytest.raises(SystemExit) as ei:
        cli.main(["train", "--out", "models/holdout"])
    assert "refusing to write into models/holdout" in str(ei.value.code)


def test_train_guard_allows_sibling_dirs_like_holdout2(monkeypatch):
    """The guard must be os.sep-safe: a sibling dir such as models/holdout2/x
    shares the string prefix 'models/holdout' but is NOT inside it, so the
    guard must let execution proceed. We prove passage by monkeypatching
    load_config with a fail-loud marker exception and asserting THAT marker
    is raised (i.e. we got past the guard), not the refusal SystemExit."""
    class GuardPassed(Exception):
        pass
    def marker(*args, **kwargs):
        raise GuardPassed("reached load_config -- guard correctly let us through")
    monkeypatch.setattr(cli, "load_config", marker)

    with pytest.raises(GuardPassed):
        cli.main(["train", "--out", "models/holdout2/x"])
    with pytest.raises(GuardPassed):
        cli.main(["train-v2", "--out", "models/holdout2/x"])


def test_train_v2_guards_models_holdout_early_before_config(tmp_path, monkeypatch, capsys):
    """train-v2 --out models/holdout/x must exit early with the guard message,
    before touching config/DB. Uses a fail-loudly load_config to prove guard
    runs first."""
    def fail_loudly(*args, **kwargs):
        raise RuntimeError("load_config called -- guard failed to exit early!")
    monkeypatch.setattr(cli, "load_config", fail_loudly)

    with pytest.raises(SystemExit) as ei:
        cli.main(["train-v2", "--out", "models/holdout/x"])
    assert "refusing to write into models/holdout" in str(ei.value.code)


def test_train_holdout_trains_both_baseline_and_flow(tmp_path, monkeypatch, capsys):
    """train-holdout with pin-end and out-root trains baseline and flow models
    from a single flow=True dataset, slicing baseline to V2_FEATURE_NAMES columns,
    and prints both versions and row count."""
    from btc_edge import dataset_v2, model

    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)

    # Monkeypatch dataset_v2.build_v2 to return a minimal synthetic dataset
    import numpy as np
    X_flow = np.random.randn(100, len(dataset_v2.V2_FLOW_FEATURE_NAMES))
    y = np.random.randint(0, 2, 100)
    ts = np.arange(100, dtype=float)
    meta = {}

    def fake_build_v2(conn, stats, flow=False, max_close_ts=None):
        return (X_flow, y, ts, meta)

    monkeypatch.setattr(dataset_v2, "build_v2", fake_build_v2)

    # Monkeypatch model.train to capture calls and return version strings
    train_calls = []
    def fake_train(X, y_arg, ts_arg, out_dir, feature_names=None, train_days=None, val_days=None):
        train_calls.append({
            "X_shape": X.shape,
            "out_dir": out_dir,
            "feature_names": feature_names,
            "train_days": train_days,
            "val_days": val_days,
        })
        return "v1-fake"

    monkeypatch.setattr(model, "train", fake_train)

    pin_end = 1782431100
    out_root = str(tmp_path / "models" / "holdout")
    cli.main(["train-holdout", "--pin-end", str(pin_end), "--out-root", out_root])

    out = capsys.readouterr().out
    assert f"pinned dataset: n=100 features={len(dataset_v2.V2_FLOW_FEATURE_NAMES)}" in out
    assert f"baseline=v1-fake flow=v1-fake -> {out_root}" in out

    # Verify train was called twice with correct args
    assert len(train_calls) == 2

    # First call: baseline (sliced to V2_FEATURE_NAMES)
    baseline_call = train_calls[0]
    assert baseline_call["X_shape"][0] == 100
    assert baseline_call["X_shape"][1] == len(dataset_v2.V2_FEATURE_NAMES)
    assert baseline_call["out_dir"] == f"{out_root}/baseline"
    assert baseline_call["feature_names"] == dataset_v2.V2_FEATURE_NAMES
    assert baseline_call["train_days"] == 30
    assert baseline_call["val_days"] == 7

    # Second call: flow (full feature set)
    flow_call = train_calls[1]
    assert flow_call["X_shape"][0] == 100
    assert flow_call["X_shape"][1] == len(dataset_v2.V2_FLOW_FEATURE_NAMES)
    assert flow_call["out_dir"] == f"{out_root}/flow"
    assert flow_call["feature_names"] == dataset_v2.V2_FLOW_FEATURE_NAMES
    assert flow_call["train_days"] == 30
    assert flow_call["val_days"] == 7


def test_holdout_eval_verdict_both_criteria_pass(tmp_path, monkeypatch, capsys):
    """`btc-edge holdout-eval --pin-end 1782431100` evaluates models/holdout/baseline
    and models/holdout/flow via run_maker_replay with fill_mode="prints" and
    min_close_ts = pin_end + cfg.horizon_minutes*60 (900 for 15-min horizon).
    Prints per-model metrics (n_traded, pnl, fill-rate, brier_traded_model,
    brier_traded_price), then the verdict block. When both criteria pass,
    exits 0 with PASS verdict."""
    from btc_edge import model as model_mod, movestats, replay_v2
    from btc_edge.replay import ReplayResult

    # cwd isolation: the repo cwd now contains a real models/holdout/shrunk
    # artifact (sanctioned T4 run), which would divert holdout-eval to the
    # round-2 branch. This round-1 test needs the shrunk dir ABSENT; a tmp
    # cwd provides that (loads/replays are mocked, so no other fs deps).
    monkeypatch.chdir(tmp_path)
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db, horizon_minutes=15,
                               replay_print_participation=0.5)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)

    class FakeModel:
        def __init__(self, dir_path):
            self.version = "test-v1"
            self.train_end_ts = 0
            self.feature_names = ["f1", "f2"]
            self.dir_path = dir_path

    def fake_model_load(d):
        return FakeModel(d)

    monkeypatch.setattr(model_mod, "load", fake_model_load)
    monkeypatch.setattr(movestats, "load_stats", lambda p: {"buckets": {}})

    replay_calls = []
    def fake_replay(conn, m, stats, cfg_arg, price_source="binance",
                    collect=None, fill_mode="candles", min_close_ts=None):
        replay_calls.append({
            "fill_mode": fill_mode,
            "min_close_ts": min_close_ts,
            "participation": cfg_arg.replay_print_participation,
        })
        r = ReplayResult()
        r.fill_mode = fill_mode
        r.n_traded = 20
        r.pnl_cents = 5000
        r.orders_placed = 50
        r.orders_filled = 40
        # Baseline: brier_traded_model=0.25; Flow: brier_traded_model=0.20
        # (flow beats baseline for criterion b)
        # brier_traded_price=0.22, so flow beats price for criterion a
        if "baseline" in m.dir_path:
            r.brier_traded_model = 0.25
        else:
            r.brier_traded_model = 0.20
        r.brier_traded_price = 0.22
        return r

    monkeypatch.setattr(replay_v2, "run_maker_replay", fake_replay)

    with pytest.raises(SystemExit) as ei:
        cli.main(["holdout-eval", "--pin-end", "1782431100"])
    assert ei.value.code == 0  # Both criteria pass -> PASS -> exit 0

    out = capsys.readouterr().out
    # Verify correct parameters passed to replays
    assert len(replay_calls) == 2
    for call in replay_calls:
        assert call["fill_mode"] == "prints"
        assert call["min_close_ts"] == 1782431100 + 900
        assert call["participation"] == 0.5
    # Verify verdict criteria output
    assert "PRE-REGISTERED CRITERIA" in out
    assert "(a) flow traded-brier beats entry prices: True" in out
    assert "(b) flow traded-brier beats matched baseline: True" in out
    assert "VERDICT: PASS" in out


def test_holdout_eval_verdict_fails_when_criterion_a_false(tmp_path, monkeypatch, capsys):
    """When flow's traded-brier does not beat entry prices (criterion a is false),
    verdict is FAIL and process exits 1."""
    from btc_edge import model as model_mod, movestats, replay_v2
    from btc_edge.replay import ReplayResult

    # cwd isolation: keep the repo's real models/holdout/shrunk (post-T4)
    # from diverting this round-1 test to the round-2 branch.
    monkeypatch.chdir(tmp_path)
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db, horizon_minutes=15,
                               replay_print_participation=0.5)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)

    class FakeModel:
        def __init__(self, dir_path):
            self.version = "test-v1"
            self.train_end_ts = 0
            self.feature_names = ["f1", "f2"]
            self.dir_path = dir_path

    monkeypatch.setattr(model_mod, "load", lambda d: FakeModel(d))
    monkeypatch.setattr(movestats, "load_stats", lambda p: {"buckets": {}})

    def fake_replay(conn, m, stats, cfg_arg, price_source="binance",
                    collect=None, fill_mode="candles", min_close_ts=None):
        r = ReplayResult()
        r.fill_mode = fill_mode
        r.n_traded = 20
        r.pnl_cents = 5000
        r.orders_placed = 50
        r.orders_filled = 40
        r.brier_traded_model = 0.25  # flow brier > price, fails criterion a
        r.brier_traded_price = 0.22
        return r

    monkeypatch.setattr(replay_v2, "run_maker_replay", fake_replay)

    with pytest.raises(SystemExit) as ei:
        cli.main(["holdout-eval", "--pin-end", "1782431100"])
    assert ei.value.code == 1  # Criterion a false -> FAIL -> exit 1

    out = capsys.readouterr().out
    assert "(a) flow traded-brier beats entry prices: False" in out
    assert "VERDICT: FAIL" in out


def test_holdout_eval_verdict_fails_when_brier_none_safe(tmp_path, monkeypatch, capsys):
    """When flow's traded-brier is None (0-trade result), verdict is FAIL and
    process does not crash."""
    from btc_edge import model as model_mod, movestats, replay_v2
    from btc_edge.replay import ReplayResult

    # cwd isolation: keep the repo's real models/holdout/shrunk (post-T4)
    # from diverting this round-1 test to the round-2 branch.
    monkeypatch.chdir(tmp_path)
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db, horizon_minutes=15)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)

    class FakeModel:
        def __init__(self, dir_path):
            self.version = "test-v1"
            self.train_end_ts = 0
            self.feature_names = ["f1", "f2"]
            self.dir_path = dir_path

    monkeypatch.setattr(model_mod, "load", lambda d: FakeModel(d))
    monkeypatch.setattr(movestats, "load_stats", lambda p: {"buckets": {}})

    def fake_replay(conn, m, stats, cfg_arg, price_source="binance",
                    collect=None, fill_mode="candles", min_close_ts=None):
        r = ReplayResult()
        r.fill_mode = fill_mode
        r.n_traded = 0
        r.pnl_cents = 0
        r.orders_placed = 0
        r.orders_filled = 0
        r.brier_traded_model = None  # 0-trade case
        r.brier_traded_price = None
        return r

    monkeypatch.setattr(replay_v2, "run_maker_replay", fake_replay)

    with pytest.raises(SystemExit) as ei:
        cli.main(["holdout-eval", "--pin-end", "1782431100"])
    assert ei.value.code == 1  # None -> FAIL -> exit 1, no crash

    out = capsys.readouterr().out
    assert "(a) flow traded-brier beats entry prices: False" in out
    assert "VERDICT: FAIL" in out


# ---------------------------------------------------------------------------
# train-shrunk (Task 3, round 2: deviation-shrinkage pinned artifact)
# ---------------------------------------------------------------------------

def test_train_shrunk_happy_path_anchored_map_and_controlled_pair_ok(tmp_path, monkeypatch, capsys):
    """`btc-edge train-shrunk` pins a dataset at --pin-end, trains via
    model.train with oof_out capture, fits a deviation map from the OOF
    (p_cal, mid, y) triples, saves it (shrink.save_map), then re-loads the
    shrunk model and checks it against models/holdout/baseline/meta.json for
    the controlled-pair invariant (same train_end_ts + feature_names). The
    saved map must be anchored: map(0) == 0 exactly, per shrink.fit_deviation_map's
    contract (it subtracts the fitted value at d=0 from every y so a zero
    deviation never moves a prediction off mid)."""
    import json
    import numpy as np
    from btc_edge import dataset_v2, model, movestats, shrink

    monkeypatch.chdir(tmp_path)
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(movestats, "load_stats", lambda p: {"buckets": {}})

    # Baseline meta.json the controlled-pair check compares against -- the
    # CLI reads this from a hardcoded relative path, hence the chdir above.
    os.makedirs("models/holdout/baseline", exist_ok=True)
    with open("models/holdout/baseline/meta.json", "w") as f:
        json.dump({"train_end_ts": 1782000000,
                   "feature_names": dataset_v2.V2_FEATURE_NAMES}, f)

    n = 1500
    rng = np.random.default_rng(0)
    mid_col = dataset_v2.V2_FEATURE_NAMES.index("market_mid")
    X = rng.normal(size=(n, len(dataset_v2.V2_FEATURE_NAMES)))
    X[:, mid_col] = rng.uniform(0.05, 0.95, n)  # market_mid must be a valid prob
    y = rng.integers(0, 2, n)
    ts = np.arange(n, dtype=float)

    def fake_build_v2(conn, stats, max_close_ts=None):
        return X, y, ts, {}
    monkeypatch.setattr(dataset_v2, "build_v2", fake_build_v2)

    def fake_train(X_arg, y_arg, ts_arg, out_dir, feature_names=None,
                   train_days=None, val_days=None, oof_out=None):
        oof_out["idx"] = np.arange(n)
        oof_out["p_cal"] = np.clip(X_arg[:, mid_col] + rng.normal(0, 0.05, n), 0.01, 0.99)
        oof_out["final_va_idx"] = np.array([], dtype=int)
        return "v-fake-shrunk"
    monkeypatch.setattr(model, "train", fake_train)

    saved = {}
    def fake_save_map(art, models_dir):
        saved["art"] = art
        saved["dir"] = models_dir
    monkeypatch.setattr(shrink, "save_map", fake_save_map)

    class FakeShrunkModel:
        train_end_ts = 1782000000
        feature_names = dataset_v2.V2_FEATURE_NAMES
    monkeypatch.setattr(model, "load", lambda d: FakeShrunkModel())

    cli.main(["train-shrunk", "--pin-end", "1782431100", "--out", "models/holdout/shrunk"])

    out = capsys.readouterr().out
    assert "pinned dataset: n=1500 pin_end=1782431100" in out
    assert "controlled pair OK: train_end_ts=1782000000" in out
    assert "shrunk model v-fake-shrunk -> models/holdout/shrunk (n_oof=1500)" in out

    assert saved["dir"] == "models/holdout/shrunk"
    art = saved["art"]
    assert np.interp(0.0, art["x"], art["y"]) == pytest.approx(0.0, abs=1e-9)
    assert art["n_oof"] == 1500
    assert art["pin_ts"] == 1782431100


def test_train_shrunk_exits_on_controlled_pair_mismatch(tmp_path, monkeypatch, capsys):
    """When the shrunk model's train_end_ts/feature_names don't match
    models/holdout/baseline/meta.json, train-shrunk must exit non-zero with
    a controlled-pair mismatch message rather than silently saving a map fit
    against a differently-trained baseline."""
    import json
    import numpy as np
    from btc_edge import dataset_v2, model, movestats, shrink

    monkeypatch.chdir(tmp_path)
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(movestats, "load_stats", lambda p: {"buckets": {}})

    os.makedirs("models/holdout/baseline", exist_ok=True)
    with open("models/holdout/baseline/meta.json", "w") as f:
        json.dump({"train_end_ts": 999999,  # deliberately mismatched
                   "feature_names": dataset_v2.V2_FEATURE_NAMES}, f)

    n = 1500
    rng = np.random.default_rng(1)
    mid_col = dataset_v2.V2_FEATURE_NAMES.index("market_mid")
    X = rng.normal(size=(n, len(dataset_v2.V2_FEATURE_NAMES)))
    X[:, mid_col] = rng.uniform(0.05, 0.95, n)
    y = rng.integers(0, 2, n)
    ts = np.arange(n, dtype=float)

    monkeypatch.setattr(dataset_v2, "build_v2",
                        lambda conn, stats, max_close_ts=None: (X, y, ts, {}))

    def fake_train(X_arg, y_arg, ts_arg, out_dir, feature_names=None,
                   train_days=None, val_days=None, oof_out=None):
        oof_out["idx"] = np.arange(n)
        oof_out["p_cal"] = np.clip(X_arg[:, mid_col] + rng.normal(0, 0.05, n), 0.01, 0.99)
        oof_out["final_va_idx"] = np.array([], dtype=int)
        return "v-fake-shrunk"
    monkeypatch.setattr(model, "train", fake_train)
    monkeypatch.setattr(shrink, "save_map", lambda art, models_dir: None)

    class FakeShrunkModel:
        train_end_ts = 1782000000  # differs from baseline's 999999
        feature_names = dataset_v2.V2_FEATURE_NAMES
    monkeypatch.setattr(model, "load", lambda d: FakeShrunkModel())

    with pytest.raises(SystemExit) as ei:
        cli.main(["train-shrunk", "--pin-end", "1782431100", "--out", "models/holdout/shrunk"])
    assert "controlled-pair mismatch" in str(ei.value.code)


def test_train_shrunk_exits_on_insufficient_oof_rows(tmp_path, monkeypatch, capsys):
    """When model.train's OOF capture yields fewer than 1000 rows, the
    shrinkage fit would be unreliable -- train-shrunk must exit before
    fitting or saving any map."""
    import numpy as np
    from btc_edge import dataset_v2, model, movestats, shrink

    monkeypatch.chdir(tmp_path)
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)
    monkeypatch.setattr(movestats, "load_stats", lambda p: {"buckets": {}})

    n = 1500
    rng = np.random.default_rng(2)
    X = rng.normal(size=(n, len(dataset_v2.V2_FEATURE_NAMES)))
    y = rng.integers(0, 2, n)
    ts = np.arange(n, dtype=float)
    monkeypatch.setattr(dataset_v2, "build_v2",
                        lambda conn, stats, max_close_ts=None: (X, y, ts, {}))

    def fake_train(X_arg, y_arg, ts_arg, out_dir, feature_names=None,
                   train_days=None, val_days=None, oof_out=None):
        oof_out["idx"] = np.arange(500)  # < 1000
        oof_out["p_cal"] = np.full(500, 0.5)
        oof_out["final_va_idx"] = np.array([], dtype=int)
        return "v-fake"
    monkeypatch.setattr(model, "train", fake_train)

    def fail_save_map(*a, **k):
        raise AssertionError("save_map must not be called when OOF rows < 1000")
    monkeypatch.setattr(shrink, "save_map", fail_save_map)

    with pytest.raises(SystemExit) as ei:
        cli.main(["train-shrunk", "--pin-end", "1782431100", "--out", "models/holdout/shrunk"])
    assert "insufficient OOF rows" in str(ei.value.code)
    assert "500" in str(ei.value.code)


# ---------------------------------------------------------------------------
# holdout-eval shrinkage verdict (Task 3, round 2)
# ---------------------------------------------------------------------------

def _holdout_eval_shrunk_setup(tmp_path, monkeypatch):
    """Shared scaffolding for the three holdout-eval-with-shrunk-dir tests:
    tmp cwd with models/holdout/shrunk present, tmp DB, and model_mod.load
    faked to distinguish baseline vs shrunk by directory path."""
    from btc_edge import model as model_mod, movestats

    monkeypatch.chdir(tmp_path)
    os.makedirs("models/holdout/shrunk", exist_ok=True)
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db, horizon_minutes=15,
                              replay_print_participation=0.5)
    monkeypatch.setattr(cli, "load_config", lambda: cfg)

    class FakeModel:
        def __init__(self, dir_path):
            self.version = "test-v1"
            self.train_end_ts = 0
            self.feature_names = ["f1", "f2"]
            self.dir_path = dir_path
    monkeypatch.setattr(model_mod, "load", lambda d: FakeModel(d))
    monkeypatch.setattr(movestats, "load_stats", lambda p: {"buckets": {}})
    return cfg


def test_holdout_eval_shrunk_verdict_pass_exit_0(tmp_path, monkeypatch, capsys):
    """With models/holdout/shrunk present, holdout-eval evaluates baseline +
    shrunk only (flow is skipped -- it was refuted by the round-1 verdict)
    and prints the ROUND-2 verdict block. All three criteria true -> PASS,
    exit 0."""
    from btc_edge import replay_v2
    from btc_edge.replay import ReplayResult

    _holdout_eval_shrunk_setup(tmp_path, monkeypatch)

    replay_calls = []
    def fake_replay(conn, m, stats, cfg_arg, price_source="binance",
                    collect=None, fill_mode="candles", min_close_ts=None):
        replay_calls.append({"dir": m.dir_path, "fill_mode": fill_mode,
                             "min_close_ts": min_close_ts})
        r = ReplayResult()
        r.fill_mode = fill_mode
        r.orders_placed = 300
        r.orders_filled = 250
        r.pnl_cents = 9000
        r.brier_traded_price = 0.22
        if "shrunk" in m.dir_path:
            r.n_traded = 250          # >= 200
            r.brier_traded_model = 0.15  # beats price (0.22) and baseline (0.25)
        else:
            r.n_traded = 250
            r.brier_traded_model = 0.25
        return r
    monkeypatch.setattr(replay_v2, "run_maker_replay", fake_replay)

    with pytest.raises(SystemExit) as ei:
        cli.main(["holdout-eval", "--pin-end", "1782431100"])
    assert ei.value.code == 0

    out = capsys.readouterr().out
    assert len(replay_calls) == 2  # baseline + shrunk only, flow skipped
    for call in replay_calls:
        assert call["fill_mode"] == "prints"
        assert call["min_close_ts"] == 1782431100 + 900
    assert "flow: n_traded=" not in out  # flow evaluation disclosed as skipped
    assert "skipping flow evaluation" in out
    assert "PRE-REGISTERED CRITERIA (spec 2026-07-14 deviation-shrinkage §4):" in out
    assert "(a) shrunk traded-brier beats entry prices: True" in out
    assert "(b) shrunk traded-brier beats same-run baseline: True" in out
    assert "(c) n_traded >= 200: True (n=250)" in out
    assert "VERDICT: PASS" in out


def test_holdout_eval_shrunk_verdict_inconclusive_exit_2(tmp_path, monkeypatch, capsys):
    """a & b true but n_traded=150 (< 200 floor) -> INCONCLUSIVE, exit 2."""
    from btc_edge import replay_v2
    from btc_edge.replay import ReplayResult

    _holdout_eval_shrunk_setup(tmp_path, monkeypatch)

    def fake_replay(conn, m, stats, cfg_arg, price_source="binance",
                    collect=None, fill_mode="candles", min_close_ts=None):
        r = ReplayResult()
        r.fill_mode = fill_mode
        r.orders_placed = 200
        r.orders_filled = 150
        r.pnl_cents = 4000
        r.brier_traded_price = 0.22
        if "shrunk" in m.dir_path:
            r.n_traded = 150  # below 200 floor
            r.brier_traded_model = 0.15
        else:
            r.n_traded = 150
            r.brier_traded_model = 0.25
        return r
    monkeypatch.setattr(replay_v2, "run_maker_replay", fake_replay)

    with pytest.raises(SystemExit) as ei:
        cli.main(["holdout-eval", "--pin-end", "1782431100"])
    assert ei.value.code == 2

    out = capsys.readouterr().out
    assert "(a) shrunk traded-brier beats entry prices: True" in out
    assert "(b) shrunk traded-brier beats same-run baseline: True" in out
    assert "(c) n_traded >= 200: False (n=150)" in out
    assert "VERDICT: INCONCLUSIVE (trade-count floor)" in out


def test_holdout_eval_shrunk_verdict_fail_exit_1(tmp_path, monkeypatch, capsys):
    """Criterion (a) false (shrunk traded-brier does not beat entry prices)
    -> FAIL, exit 1, regardless of n_traded."""
    from btc_edge import replay_v2
    from btc_edge.replay import ReplayResult

    _holdout_eval_shrunk_setup(tmp_path, monkeypatch)

    def fake_replay(conn, m, stats, cfg_arg, price_source="binance",
                    collect=None, fill_mode="candles", min_close_ts=None):
        r = ReplayResult()
        r.fill_mode = fill_mode
        r.orders_placed = 300
        r.orders_filled = 250
        r.pnl_cents = 9000
        r.brier_traded_price = 0.22
        if "shrunk" in m.dir_path:
            r.n_traded = 250
            r.brier_traded_model = 0.30  # worse than price -> crit_a False
        else:
            r.n_traded = 250
            r.brier_traded_model = 0.25
        return r
    monkeypatch.setattr(replay_v2, "run_maker_replay", fake_replay)

    with pytest.raises(SystemExit) as ei:
        cli.main(["holdout-eval", "--pin-end", "1782431100"])
    assert ei.value.code == 1

    out = capsys.readouterr().out
    assert "(a) shrunk traded-brier beats entry prices: False" in out
    assert "VERDICT: FAIL" in out


def test_holdout_eval_shrunk_verdict_fail_when_crit_b_false_alone(tmp_path, monkeypatch, capsys):
    """Pins crit_b into BOTH verdict gates: shrunk beats its entry prices
    (a=True) and clears the trade floor (c=True) but does NOT beat the
    same-run baseline (b=False) -> FAIL, exit 1. Kills two mutants the rest
    of the suite misses: (1) PASS gate weakened to `crit_a and crit_c`
    would wrongly PASS/exit 0 here; (2) INCONCLUSIVE gate weakened to
    `if crit_a:` would wrongly exit 2 here. Beating the market but not the
    same-run baseline means shrinkage added nothing over the plain model --
    a refuted hypothesis, not a pass."""
    from btc_edge import replay_v2
    from btc_edge.replay import ReplayResult

    _holdout_eval_shrunk_setup(tmp_path, monkeypatch)

    def fake_replay(conn, m, stats, cfg_arg, price_source="binance",
                    collect=None, fill_mode="candles", min_close_ts=None):
        r = ReplayResult()
        r.fill_mode = fill_mode
        r.orders_placed = 300
        r.orders_filled = 250
        r.pnl_cents = 9000
        r.brier_traded_price = 0.22
        if "shrunk" in m.dir_path:
            r.n_traded = 250             # c True (>= 200)
            r.brier_traded_model = 0.20  # beats price 0.22 (a True) ...
        else:
            r.n_traded = 250
            r.brier_traded_model = 0.15  # ... but NOT baseline 0.15 (b False)
        return r
    monkeypatch.setattr(replay_v2, "run_maker_replay", fake_replay)

    with pytest.raises(SystemExit) as ei:
        cli.main(["holdout-eval", "--pin-end", "1782431100"])
    assert ei.value.code == 1

    out = capsys.readouterr().out
    assert "(a) shrunk traded-brier beats entry prices: True" in out
    assert "(b) shrunk traded-brier beats same-run baseline: False" in out
    assert "(c) n_traded >= 200: True (n=250)" in out
    assert "VERDICT: FAIL" in out
    assert "VERDICT: PASS" not in out
    assert "INCONCLUSIVE" not in out
