import dataclasses

from btc_edge import store, challengers as C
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
