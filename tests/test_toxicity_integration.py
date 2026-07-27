import dataclasses
import math

from btc_edge import scheduler, store, challengers as C
from btc_edge.broker import PaperBroker
from btc_edge.config import Config

MARK = 1783868400
TICKER = "M1"


def _mk(conn):
    return C.ChallengerBook(conn, "m1")


def _market():
    return {"ticker": TICKER, "close_time": MARK + 900, "floor_strike": 100.0}


def _tick(conn, cfg, now_ts, tox_raw=None, p_up=0.51):
    q = store.Quote(TICKER, now_ts, 47, 48, 52, 53, 200, 150)
    C.run_maker_book(_mk(conn), p_up=p_up, feats={"market_mid": 0.5},
        strike=100.0, baseline=0.5, typical=15.0, model_version="v", cfg=cfg,
        market=_market(), mark_ts=MARK, t0=MARK + 60, quote=q, prints=[],
        now_ts=now_ts, killswitch_path="/nonexistent/KILLSWITCH",
        tox_raw=tox_raw)
    conn.commit()


def test_toxic_side_cancels_and_suppresses(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    cfg = dataclasses.replace(Config(), toxicity_pull_drift=0.02)
    # tick 1, no toxicity: places the yes resting order
    _tick(conn, cfg, MARK + 90)
    assert conn.execute(
        "SELECT COUNT(*) c FROM challenger_orders WHERE status='open'"
    ).fetchone()["c"] == 1
    # tick 2: drift 5 points against yes -> cancel the open yes, place nothing
    _tick(conn, cfg, MARK + 120, tox_raw=(-0.05, 0.0))
    assert conn.execute(
        "SELECT COUNT(*) c FROM challenger_orders WHERE status='open'"
    ).fetchone()["c"] == 0
    reasons = [r["reason"] for r in conn.execute(
        "SELECT reason FROM challenger_predictions").fetchall()]
    assert "toxicity_pull" in reasons


def test_tox_raw_none_is_passthrough(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    cfg = dataclasses.replace(Config(), toxicity_pull_drift=0.02,
                              toxicity_pull_mom_bps=2.0)
    _tick(conn, cfg, MARK + 90, tox_raw=None)
    orders = conn.execute(
        "SELECT * FROM challenger_orders WHERE status='open'").fetchall()
    assert len(orders) == 1 and orders[0]["side"] == "yes"
    reasons = [r["reason"] for r in conn.execute(
        "SELECT reason FROM challenger_predictions").fetchall()]
    assert "toxicity_pull" not in reasons


def test_favorable_drift_places_normally(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    cfg = dataclasses.replace(Config(), toxicity_pull_drift=0.02)
    # drift toward yes is POSITIVE -> yes side favorable, order places
    _tick(conn, cfg, MARK + 90, tox_raw=(0.05, 0.0))
    orders = conn.execute(
        "SELECT * FROM challenger_orders WHERE status='open'").fetchall()
    assert len(orders) == 1 and orders[0]["side"] == "yes"


# ---- incumbent path (quote_iteration), fixture mirrors test_scheduler_v2 ----

class _KC:
    def __init__(self):
        self.quote = store.Quote(TICKER, MARK + 90, 47, 48, 52, 53, 200, 150)
    def get_quote(self, t): return self.quote
    def get_trades(self, t, min_ts=None, cursor=None, limit=100):
        return {"trades": [], "cursor": ""}
    def get_markets(self, **kw):
        return {"markets": [{"ticker": TICKER, "close_time": MARK + 900,
                             "floor_strike": 100.0}]}


class _M2:
    version = "v2test"; train_end_ts = 0
    feature_names: list = []
    def __init__(self, p): self.p = p
    def predict_p_up(self, f): return self.p


def _inc_deps(tmp_path, p_hat, cfg):
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("coinbase", MARK - 3600 + i * 60, 100, 100, 100,
                         100 * math.exp(i / 2e4), 1) for i in range(70)]
    store.insert_candles(conn, rows)
    stats = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
             "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
    kc = _KC()
    market = kc.get_markets()["markets"][0]
    deps = scheduler.Deps(conn=conn, cfg=cfg, kc=kc, model=_M2(p_hat),
                          stats=stats, broker=PaperBroker(conn),
                          kraken_close=lambda: (0, 0.0), now=lambda: MARK + 90,
                          model_v2=_M2(p_hat))
    return deps, market, conn


def _seed_adverse_prior_quote(conn):
    # prior mid 0.53 at now-60; current book (47/48) gives mid ~0.475
    # -> drift toward yes = -0.055 < -0.02 -> yes side toxic
    store.insert_quote(conn, store.Quote(TICKER, MARK + 30, 52, 54, 46, 48, 200, 150))


def test_incumbent_pull_suppresses_yes_rest(tmp_path):
    cfg = dataclasses.replace(Config(), toxicity_pull_drift=0.02)
    deps, market, conn = _inc_deps(tmp_path, 0.51, cfg)
    _seed_adverse_prior_quote(conn)
    scheduler.quote_iteration(deps, market, MARK + 90)
    assert store.open_paper_orders(conn, TICKER) == []
    reasons = [r["reason"] for r in conn.execute(
        "SELECT reason FROM predictions").fetchall()]
    assert "toxicity_pull" in reasons


def test_incumbent_default_knobs_unchanged(tmp_path):
    # Same adverse prior quote, knobs at default: behavior byte-identical to
    # the plain resting-order test (yes @48 placed, no toxicity_pull rows).
    deps, market, conn = _inc_deps(tmp_path, 0.51, Config())
    _seed_adverse_prior_quote(conn)
    scheduler.quote_iteration(deps, market, MARK + 90)
    orders = store.open_paper_orders(conn, TICKER)
    assert len(orders) == 1
    assert (orders[0]["side"], orders[0]["price_cents"]) == ("yes", 48)
    reasons = [r["reason"] for r in conn.execute(
        "SELECT reason FROM predictions").fetchall()]
    assert "toxicity_pull" not in reasons
