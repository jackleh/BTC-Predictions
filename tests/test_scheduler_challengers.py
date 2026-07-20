import math
from btc_edge import scheduler, store, challengers as C
from btc_edge.config import Config
from btc_edge.broker import PaperBroker

MARK = 1783868400

class KC:
    def __init__(self):
        self.quote = store.Quote("M1", MARK + 90, 47, 48, 52, 53, 200, 150)
    def get_quote(self, t): return self.quote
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

def test_incumbent_invariance(tmp_path):
    # Same tick, challengers OFF vs ON -> identical incumbent rows.
    d0, c0 = _deps(tmp_path / "a", 0.51, [], {})
    scheduler._quote_tick(d0, scheduler._QuoteLoopState(), MARK + 90)
    base = _snapshot(c0)

    challenger = C.Challenger("v2-mmX", "v2", "models/v2", Config(), True)
    d1, c1 = _deps(tmp_path / "b", 0.51, [challenger], {"models/v2": M2(0.51)})
    scheduler._quote_tick(d1, scheduler._QuoteLoopState(), MARK + 90)
    got = _snapshot(c1)

    assert [dict(r) for r in got["predictions"]] == [dict(r) for r in base["predictions"]]
    assert [dict(r) for r in got["paper_orders"]] == [dict(r) for r in base["paper_orders"]]
    assert [dict(r) for r in got["trades"]] == [dict(r) for r in base["trades"]]
    # and the challenger DID act
    assert c1.execute("SELECT COUNT(*) c FROM challenger_orders").fetchone()["c"] >= 1

# `_QuoteLoopState` and `_quote_tick` are the real scheduler internals; the fake
# KC returns a constant quote so the incumbent tick and the challenger tick read
# identical inputs.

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
