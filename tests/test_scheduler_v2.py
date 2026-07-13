import math
from btc_edge import scheduler, store
from btc_edge.config import Config
from btc_edge.broker import PaperBroker

MARK = 1783868400

class KC:
    def __init__(self):
        self.trades = []
        self.quote = store.Quote("M1", MARK + 90, 47, 48, 52, 53, 200, 150)
    def get_quote(self, t): return self.quote
    def get_trades(self, t, min_ts=None, cursor=None, limit=100):
        return {"trades": self.trades, "cursor": ""}
    def get_markets(self, **kw):
        return {"markets": [{"ticker": "M1", "close_time": MARK + 900,
                             "floor_strike": 100.0}]}

class M2:
    version = "v2test"; train_end_ts = 0
    def __init__(self, p): self.p = p
    def predict_p_up(self, f): return self.p

def _deps(tmp_path, p_hat):
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("coinbase", MARK - 3600 + i * 60, 100, 100, 100,
                         100 * math.exp(i / 2e4), 1) for i in range(70)]
    store.insert_candles(conn, rows)
    stats = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
             "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
    kc = KC()
    market = kc.get_markets()["markets"][0]
    deps = scheduler.Deps(conn=conn, cfg=Config(), kc=kc, model=M2(p_hat),
                          stats=stats, broker=PaperBroker(conn),
                          kraken_close=lambda: (0, 0.0), now=lambda: MARK + 90,
                          model_v2=M2(p_hat))
    return deps, market, conn

def test_iteration_places_resting_order(tmp_path):
    # p̂=0.51: taker EV = 51-48-2 = 1¢ < min_ev 2¢ → fallback does NOT fire;
    # maker willing = int(51-2)=49 → improve bid 47 → rest yes @48.
    deps, market, conn = _deps(tmp_path, 0.51)
    scheduler.quote_iteration(deps, market, MARK + 90)
    orders = store.open_paper_orders(conn, "M1")
    assert len(orders) == 1
    assert (orders[0]["side"], orders[0]["price_cents"]) == ("yes", 48)
    # kelly size at maker cost 48, fee 0: f*≈0.0577 → 1443¢ stake → 30 contracts
    assert orders[0]["contracts"] == 30
    assert conn.execute("SELECT decided FROM predictions").fetchone()["decided"] == "rest_yes"

def test_iteration_taker_fallback_fires_on_big_edge(tmp_path):
    # p̂=0.55: taker EV = 55-48-2 = 5¢ ≥ 2¢ → take immediately, no resting order.
    deps, market, conn = _deps(tmp_path, 0.55)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert store.open_paper_orders(conn, "M1") == []
    t = conn.execute("SELECT * FROM trades").fetchone()
    assert t is not None and t["fee_cents"] > 0   # taker path pays the fee

def test_iteration_fill_creates_zero_fee_trade_and_cancels(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.51)
    scheduler.quote_iteration(deps, market, MARK + 90)
    oid = store.open_paper_orders(conn, "M1")[0]["id"]
    deps.kc.trades = [{"trade_id": "t1", "ticker": "M1",
                       "created_time": MARK + 100, "yes_price": "0.47",
                       "count": "60", "taker_side": "no"}]
    scheduler.quote_iteration(deps, market, MARK + 120)
    trades = conn.execute("SELECT * FROM trades").fetchall()
    assert len(trades) == 1 and trades[0]["fee_cents"] == 0
    assert trades[0]["price_cents"] == 48 and trades[0]["side"] == "yes"
    assert trades[0]["contracts"] == 30   # full fill (60 eligible ≥ 30 resting)
    # position now exists → all orders closed
    assert store.open_paper_orders(conn, "M1") == []

def test_iteration_never_raises(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.55)
    conn.close()
    scheduler.quote_iteration(deps, market, MARK + 90)   # must not raise

def test_run_cycle_maker_mode_records_but_does_not_execute(tmp_path):
    # Default Config has execution="maker": run_cycle must still record its
    # per-mark decision (the v1 diagnostic prediction row, decided=buy_yes)
    # but must NOT execute it -- in maker mode the quote loop is the only
    # trader (its taker fallback covers big-edge cases with the v2 model).
    # reason="maker_mode_no_exec" distinguishes would-have-traded rows from
    # real v1 taker trades in reports.
    deps, market, conn = _deps(tmp_path, 0.60)
    scheduler.run_cycle(deps, MARK)
    pred = conn.execute("SELECT decided, reason FROM predictions").fetchone()
    assert (pred["decided"], pred["reason"]) == ("buy_yes", "maker_mode_no_exec")
    assert conn.execute("SELECT * FROM trades").fetchall() == []

def test_run_cycle_skips_when_position_exists(tmp_path):
    deps, market, conn = _deps(tmp_path, 0.60)
    pid = store.insert_prediction(conn, mark_ts=MARK, ticker="M1", p_up=.6,
        baseline_p=.5, strike=100.0, typical_move_bps=8.0, features_json="{}",
        model_version="x", decided="buy_yes", reason="")
    store.insert_trade(conn, prediction_id=pid, ticker="M1", mode="paper",
        side="yes", contracts=1, price_cents=50, fee_cents=0, ts=MARK)
    scheduler.run_cycle(deps, MARK)
    last = conn.execute("SELECT decided, reason FROM predictions ORDER BY id DESC").fetchone()
    assert (last["decided"], last["reason"]) == ("skip", "position_exists")
