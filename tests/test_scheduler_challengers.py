import math
from btc_edge import scheduler, store, challengers as C
from btc_edge.config import Config
from btc_edge.broker import PaperBroker

MARK = 1783868400

class KC:
    def __init__(self):
        self.quote = store.Quote("M1", MARK + 90, 47, 48, 52, 53, 200, 150)
    def get_quote(self, t): return self.quote
    def get_trades(self, t, min_ts=None, cursor=None, limit=100):
        return {"trades": [], "cursor": ""}
    def get_markets(self, **kw):
        return {"markets": [{"ticker": "M1", "close_time": MARK + 900, "floor_strike": 100.0}]}

class M2:
    version = "v2test"; train_end_ts = 0; feature_names: list = []
    def __init__(self, p): self.p = p
    def predict_p_up(self, f): return self.p

def _deps(tmp_path, p_hat, challengers, challenger_models):
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("coinbase", MARK - 3600 + i * 60, 100, 100, 100,
                         100 * math.exp(i / 2e4), 1) for i in range(70)]
    store.insert_candles(conn, rows)
    stats = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
             "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
    kc = KC()
    deps = scheduler.Deps(conn=conn, cfg=Config(), kc=kc, model=M2(p_hat),
        stats=stats, broker=PaperBroker(conn), kraken_close=lambda: (0, 0.0),
        now=lambda: MARK + 90, model_v2=M2(p_hat),
        challengers=challengers, challenger_models=challenger_models)
    return deps, conn

def _snapshot(conn):
    return {t: conn.execute(f"SELECT * FROM {t} ORDER BY id").fetchall()
            for t in ("predictions", "paper_orders", "trades")}

def test_incumbent_invariance(monkeypatch, tmp_path):
    # Same tick, challengers OFF vs ON -> identical incumbent rows. Time is
    # frozen so `created_ts` (set from wall-clock int(time.time()) in both
    # store.insert_prediction/insert_trade and ChallengerBook.insert_prediction)
    # is identical across the two sequential runs -- otherwise the full-dict
    # comparison below is flaky against a real-clock second boundary, on the
    # very test guarding the non-destructiveness guarantee.
    monkeypatch.setattr("time.time", lambda: 1783868500)

    d0, c0 = _deps(tmp_path / "a", 0.51, [], {})
    scheduler._quote_tick(d0, scheduler._QuoteLoopState(), MARK + 90)
    base = _snapshot(c0)
    assert len(base["predictions"]) >= 1, "invariance test is vacuous: incumbent wrote no rows"

    # A GRID of >=2 challengers sharing one models_dir, not just one.
    grid = [C.Challenger("v2-a", "v2", "models/v2", Config(), True),
            C.Challenger("v2-b", "v2", "models/v2", Config(), True)]
    d1, c1 = _deps(tmp_path / "b", 0.51, grid, {"models/v2": M2(0.51)})
    scheduler._quote_tick(d1, scheduler._QuoteLoopState(), MARK + 90)
    got = _snapshot(c1)

    assert [dict(r) for r in got["predictions"]] == [dict(r) for r in base["predictions"]]
    assert [dict(r) for r in got["paper_orders"]] == [dict(r) for r in base["paper_orders"]]
    assert [dict(r) for r in got["trades"]] == [dict(r) for r in base["trades"]]
    # and BOTH challengers in the grid DID act
    assert c1.execute(
        "SELECT COUNT(DISTINCT model_id) c FROM challenger_orders").fetchone()["c"] >= 2

# `_QuoteLoopState` and `_quote_tick` are the real scheduler internals; the fake
# KC returns a constant quote so the incumbent tick and the challenger tick read
# identical inputs.

def test_reconcile_invariance_with_challenger(monkeypatch, tmp_path):
    # Proves the reconcile/settlement path (_reconcile_tick: result_of ->
    # deps.broker.reconcile(result_of) -> C.settle_challenger_trades) doesn't
    # disturb incumbent settlement when challengers are present. Mirrors
    # test_result_of_memoized_across_incumbent_and_challenger_settlement's
    # direct-call pattern for driving _reconcile_tick as the innermost
    # synchronous unit.
    monkeypatch.setattr("time.time", lambda: 1783868500)

    class SettleKC(KC):
        def get_market(self, t):
            return {"result": "yes"}

    def _seed_incumbent_trade(conn):
        return store.insert_trade(conn, prediction_id=None, ticker="M1", mode="paper",
            side="yes", contracts=10, price_cents=40, fee_cents=0, ts=1)

    # Run WITHOUT any challenger.
    d0, c0 = _deps(tmp_path / "solo", 0.51, [], {})
    d0.kc = SettleKC()
    trade_id0 = _seed_incumbent_trade(c0)
    c0.commit()
    scheduler._reconcile_tick(d0)
    solo_row = c0.execute("SELECT status, pnl_cents FROM trades WHERE id=?",
                          (trade_id0,)).fetchone()

    # Run WITH a challenger holding an OPEN trade on the SAME ticker.
    challenger = C.Challenger("v2-mmX", "v2", "models/v2", Config(), True)
    d1, c1 = _deps(tmp_path / "with_challenger", 0.51, [challenger], {"models/v2": M2(0.51)})
    d1.kc = SettleKC()
    trade_id1 = _seed_incumbent_trade(c1)
    chal_trade_id = C.ChallengerBook(c1, "v2-mmX").insert_trade(
        prediction_id=None, ticker="M1", side="yes", contracts=10,
        price_cents=40, fee_cents=0, ts=1, on_book=1)
    c1.commit()
    scheduler._reconcile_tick(d1)
    with_row = c1.execute("SELECT status, pnl_cents FROM trades WHERE id=?",
                          (trade_id1,)).fetchone()
    chal_row = c1.execute("SELECT status, pnl_cents FROM challenger_trades WHERE id=?",
                          (chal_trade_id,)).fetchone()

    # Incumbent settlement is unaffected by the presence of the challenger.
    assert dict(with_row) == dict(solo_row)
    assert with_row["status"] == "settled"
    # And the challenger trade settled too.
    assert chal_row["status"] == "settled"
    assert chal_row["pnl_cents"] == with_row["pnl_cents"]

def test_predict_once_per_bundle(tmp_path):
    class Counting(M2):
        def __init__(self, p): super().__init__(p); self.calls = 0
        def predict_p_up(self, f): self.calls += 1; return self.p
    shared = Counting(0.51)
    cs = [C.Challenger("a", "v2", "models/v2", Config(), True),
          C.Challenger("b", "v2", "models/v2", Config(), True)]
    deps, conn = _deps(tmp_path, 0.51, cs, {"models/v2": shared})
    scheduler._quote_tick(deps, scheduler._QuoteLoopState(), MARK + 90)
    assert shared.calls == 1     # one prediction shared by both challengers
    assert conn.execute("SELECT COUNT(DISTINCT model_id) c FROM challenger_orders").fetchone()["c"] == 2

def test_disabled_challenger_does_not_trade(tmp_path):
    cs = [C.Challenger("off", "v2", "models/v2", Config(), False)]
    deps, conn = _deps(tmp_path, 0.51, cs, {"models/v2": M2(0.51)})
    scheduler._quote_tick(deps, scheduler._QuoteLoopState(), MARK + 90)
    assert conn.execute("SELECT COUNT(*) c FROM challenger_orders").fetchone()["c"] == 0

def test_one_bad_bundle_does_not_stop_siblings(tmp_path):
    # Two challengers on DIFFERENT models_dir; one bundle's model raises on
    # predict_p_up. Before the fix, an unwrapped predict loop let that
    # exception escape to _run_challengers' function-level except, aborting
    # the WHOLE challenger step for the tick -- the healthy bundle's book
    # never got a chance to trade either, contradicting the "siblings
    # unaffected" docstring claim.
    class Boom(M2):
        def predict_p_up(self, f):
            raise KeyError("missing_feature")
    cs = [C.Challenger("bad", "g1", "models/bad", Config(), True),
          C.Challenger("good", "g2", "models/v2", Config(), True)]
    deps, conn = _deps(tmp_path, 0.51, cs,
                       {"models/bad": Boom(0.51), "models/v2": M2(0.51)})
    scheduler._quote_tick(deps, scheduler._QuoteLoopState(), MARK + 90)  # must not raise
    got = conn.execute("SELECT DISTINCT model_id FROM challenger_orders").fetchall()
    ids = {r["model_id"] for r in got}
    assert "good" in ids and "bad" not in ids

def test_result_of_memoized_across_incumbent_and_challenger_settlement(tmp_path):
    # A ticker held by BOTH the incumbent and >=1 challenger must trigger only
    # ONE deps.kc.get_market call per reconcile tick. settle_challenger_trades
    # calls result_of once per OPEN challenger_trade row in addition to
    # broker.reconcile's own call -- without memoization the API call count
    # (and the api_health double-counting) scales with challenger count.
    class CountingKC(KC):
        def __init__(self):
            super().__init__()
            self.get_market_calls = 0
        def get_market(self, t):
            self.get_market_calls += 1
            return {"result": "yes"}

    deps, conn = _deps(tmp_path, 0.51, [], {})
    deps.kc = CountingKC()
    store.insert_trade(conn, prediction_id=None, ticker="M1", mode="paper",
                       side="yes", contracts=10, price_cents=40, fee_cents=0, ts=1)
    C.ChallengerBook(conn, "chalX").insert_trade(
        prediction_id=None, ticker="M1", side="yes", contracts=10,
        price_cents=40, fee_cents=0, ts=1, on_book=1)
    conn.commit()

    scheduler._reconcile_tick(deps)

    assert deps.kc.get_market_calls == 1
    assert conn.execute("SELECT status FROM trades").fetchone()["status"] == "settled"
    assert conn.execute(
        "SELECT status FROM challenger_trades").fetchone()["status"] == "settled"
