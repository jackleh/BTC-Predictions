import json
import pytest
from btc_edge import candidates as CD
from btc_edge.config import Config

def _metrics(pnl, btm=0.20, btp=0.21, n_traded=10):
    return {"pnl_cents": pnl, "trades": n_traded, "wins": n_traded // 2,
            "n_traded": n_traded, "orders_placed": 20, "orders_filled": n_traded,
            "brier_traded_model": btm, "brier_traded_price": btp}

def test_passes_bar_boundaries():
    inc = _metrics(500)
    assert CD.passes_bar(_metrics(600), inc) is True
    assert CD.passes_bar(_metrics(500), inc) is False          # tie with incumbent
    assert CD.passes_bar(_metrics(400), inc) is False          # below incumbent
    assert CD.passes_bar(_metrics(600, btm=0.21, btp=0.21), inc) is False  # brier tie
    assert CD.passes_bar(_metrics(600, n_traded=0), inc) is False
    neg_inc = _metrics(-100)
    assert CD.passes_bar(_metrics(-50), neg_inc) is False      # beats inc but pnl<=0

class _R:  # minimal ReplayResult stand-in
    def __init__(self, pnl, btm=0.20, btp=0.21, n_traded=10):
        self.pnl_cents = pnl; self.trades = n_traded; self.wins = n_traded // 2
        self.n_traded = n_traded; self.orders_placed = 20; self.orders_filled = n_traded
        self.brier_traded_model = btm; self.brier_traded_price = btp
        self.first_close_ts = 0; self.last_close_ts = 0; self.fill_mode = "prints"

def _setup(tmp_path, cand_names):
    root = tmp_path / "cands"
    root.mkdir()
    (root / "batch.json").write_text(json.dumps(
        {"cutoff": 1000, "eval_days": 21, "candidates": cand_names}))
    for n in cand_names:
        d = root / n; d.mkdir(); (d / "model.json").write_text("{}")
    return str(root)

class _FakeConn:
    def execute(self, *a):
        class Row:
            def fetchone(self):
                return {"m": 999_999}
        return Row()

def test_eval_ranks_and_bars(tmp_path):
    root = _setup(tmp_path, ["good", "bad"])
    replays = {"models/v2": _R(500), f"{root}/good": _R(900), f"{root}/bad": _R(100)}
    def load_fn(d): return d                     # "model" is just its dir
    def replay_fn(m): return replays[m]
    results = CD.eval_stage(_FakeConn(), Config(), candidates_root=root,
                            replay_fn=replay_fn, load_fn=load_fn)
    assert results["incumbent"]["pnl_cents"] == 500
    assert results["candidates"]["good"]["passes_bar"] is True
    assert results["candidates"]["bad"]["passes_bar"] is False
    on_disk = json.load(open(f"{root}/results.json"))
    assert on_disk == results
    table = CD.render_eval(results)
    assert "good" in table and "incumbent" in table

def test_candidate_failure_recorded_not_fatal(tmp_path):
    root = _setup(tmp_path, ["boom", "ok"])
    def load_fn(d): return d
    def replay_fn(m):
        if "boom" in m:
            raise RuntimeError("kaput")
        return _R(900) if "ok" in m else _R(500)
    results = CD.eval_stage(_FakeConn(), Config(), candidates_root=root,
                            replay_fn=replay_fn, load_fn=load_fn)
    assert results["candidates"]["boom"]["passes_bar"] is False
    assert "kaput" in results["candidates"]["boom"]["error"]
    assert results["candidates"]["ok"]["passes_bar"] is True

def test_incumbent_failure_aborts(tmp_path):
    root = _setup(tmp_path, ["a"])
    def load_fn(d): return d
    def replay_fn(m):
        if m == "models/v2":
            raise RuntimeError("no baseline")
        return _R(900)
    with pytest.raises(RuntimeError, match="no baseline"):
        CD.eval_stage(_FakeConn(), Config(), candidates_root=root,
                      replay_fn=replay_fn, load_fn=load_fn)

def test_eval_without_batch_refuses(tmp_path):
    with pytest.raises(ValueError, match="candidates train"):
        CD.eval_stage(_FakeConn(), Config(), candidates_root=str(tmp_path / "empty"))

class _IncModel:  # incumbent "model" carrying only train_end_ts
    def __init__(self, train_end_ts):
        self.train_end_ts = train_end_ts

def test_eval_window_raised_when_incumbent_newer_than_cutoff(tmp_path):
    # batch cutoff == 1000 (see _setup); incumbent retrained well after that,
    # so its own boundary (train_end_ts + horizon) lands past cutoff+horizon
    # and must become the window for EVERY replay (candidates included).
    root = _setup(tmp_path, ["a"])
    inc_train_end = 5000
    def load_fn(d):
        return _IncModel(inc_train_end) if d == "models/v2" else d
    def replay_fn(m):
        return _R(500) if isinstance(m, _IncModel) else _R(900)
    results = CD.eval_stage(_FakeConn(), Config(), candidates_root=root,
                            replay_fn=replay_fn, load_fn=load_fn)
    horizon_s = Config().horizon_minutes * 60
    assert results["window"]["min_close_ts"] == inc_train_end + horizon_s
    assert results["window"]["raised_for_incumbent"] is True

def test_eval_window_unchanged_when_incumbent_old(tmp_path):
    # incumbent's train_end_ts is at/below the batch cutoff (the normal
    # case) -- min_close stays cutoff+horizon and no raise is recorded.
    root = _setup(tmp_path, ["a"])
    def load_fn(d):
        return _IncModel(0) if d == "models/v2" else d
    def replay_fn(m):
        return _R(500) if isinstance(m, _IncModel) else _R(900)
    results = CD.eval_stage(_FakeConn(), Config(), candidates_root=root,
                            replay_fn=replay_fn, load_fn=load_fn)
    horizon_s = Config().horizon_minutes * 60
    assert results["window"]["min_close_ts"] == 1000 + horizon_s
    assert results["window"].get("raised_for_incumbent", False) is False
