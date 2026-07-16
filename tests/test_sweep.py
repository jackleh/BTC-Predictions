import dataclasses

from btc_edge import replay_v2, shrink, store, sweep
from btc_edge.config import Config

STATS = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
         "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
MARK = 1783868400

# Near-identity shrink map: wide enough that swept scales stay inside it.
ART = {"x": [-0.5, 0.0, 0.5], "y": [-0.5, 0.0, 0.5],
       "n_oof": 3, "pin_ts": 1, "fitted_at": "t"}


class BaseModel:
    """Raw (pre-shrink) model stub: fixed p regardless of features."""
    version = "vstub"
    train_end_ts = 0
    feature_names: list = []

    def __init__(self, p):
        self.p = p

    def predict_p_up(self, f):
        return self.p


def _seed(tmp_path, *, n_markets=2, result="yes"):
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("binance", MARK - 3600 + i * 60, 100, 100, 100,
                         100.0, 1) for i in range(80 + n_markets * 15)]
    store.insert_candles(conn, rows)
    prints = []
    for k in range(n_markets):
        tkr = f"M{k + 1}"
        close = MARK + 900 + k * 900
        store.upsert_kalshi_market(conn, ticker=tkr, series="S",
            open_ts=close - 900, close_ts=close, strike=100.0,
            result=result, raw_json="{}")
        cnd = [(tkr, close - 900 + m * 60, 47, 48, 50, 200, 50, 50)
               for m in range(1, 14)]
        store.insert_kalshi_candles(conn, cnd)
        # yes-seller flow at 48 in the minute-1 fill window of each market
        prints.append((f"p{k}", tkr, close - 900 + 90, 48, 30, "no"))
    store.insert_trade_prints(conn, prints)
    return conn


def test_sweep_rows_match_independent_replays(tmp_path):
    """The markets-outer/configs-inner accounting must equal what two
    independent run_maker_replay calls produce for the same configs --
    this is the guard against the sweep loop drifting from the walk."""
    conn = _seed(tmp_path, n_markets=2)
    base = BaseModel(0.55)
    scales, margins, min_evs = (0.5, 1.0), (2.0,), (2.0, None)
    results = sweep.run_sweep(conn, Config(), base, ART, STATS,
                              min_close_ts=0, max_close_ts=None,
                              scales=scales, margins=margins, min_evs=min_evs)
    assert len(results) == 4
    for r in results:
        cfgv = dataclasses.replace(
            Config(), maker_margin_cents=r["margin"],
            min_ev_cents=r["min_ev"] if r["min_ev"] is not None else 2.0)
        scaled_art = dict(ART, scale=r["scale"])
        ref = replay_v2.run_maker_replay(
            conn, None, STATS, cfgv, fill_mode="prints",
            taker_fallback=r["min_ev"] is not None,
            p_lookup=lambda t, ts, mid, a=scaled_art: shrink.apply_map(
                a, base.p, mid))
        assert r["trades"] == ref.trades
        assert r["taker_trades"] == ref.taker_trades
        assert r["pnl_cents"] == ref.pnl_cents
        assert r["wins"] == ref.wins
        assert r["orders_placed"] == ref.orders_placed
        assert r["brier_traded_model"] == ref.brier_traded_model
        assert r["brier_traded_price"] == ref.brier_traded_price


def test_prefetch_paths_equal_query_paths(tmp_path):
    """simulate_market with prints_by_minute + candles prefetches must give
    identical results to the per-minute query path."""
    conn = _seed(tmp_path, n_markets=1)
    mkt = conn.execute("SELECT * FROM kalshi_markets").fetchone()
    market_prints = conn.execute(
        "SELECT * FROM trade_prints WHERE ticker=? ORDER BY ts",
        (mkt["ticker"],)).fetchall()
    candles = {c["ts"]: c for c in conn.execute(
        "SELECT * FROM kalshi_candles WHERE ticker=?", (mkt["ticker"],))}
    buckets = replay_v2.bucket_prints(
        market_prints, mkt["close_ts"] - 900, mkt["close_ts"])
    kw = dict(fill_mode="prints", market_prints=market_prints,
              taker_fallback=True, p_lookup=lambda t, ts, mid: 0.55)
    plain = replay_v2.simulate_market(conn, mkt, Config(), **kw)
    fast = replay_v2.simulate_market(conn, mkt, Config(), **kw,
                                     prints_by_minute=buckets, candles=candles)
    assert dataclasses.asdict(plain) == dataclasses.asdict(fast)


def test_select_winner_prefers_pnl_within_constraints():
    day = 86400.0
    mk = lambda pnl, tpd, bm, bp: {
        "pnl_cents": pnl, "trades_per_day": tpd,
        "brier_traded_model": bm, "brier_traded_price": bp,
        "scale": 1.0, "margin": 2.0, "min_ev": 2.0}
    # highest pnl fails brier; second-highest fails volume; third wins
    results = [mk(9000, 30.0, 0.25, 0.20),   # brier worse than price -> out
               mk(8000, 5.0, 0.18, 0.20),    # volume below both floors -> out
               mk(7000, 25.0, 0.18, 0.20),   # qualifies at strict floor
               mk(6000, 40.0, 0.15, 0.20)]
    winner, floor = sweep.select_winner(results)
    assert winner["pnl_cents"] == 7000 and floor == 21.0


def test_select_winner_relaxes_volume_floor_only():
    mk = lambda pnl, tpd, bm, bp: {
        "pnl_cents": pnl, "trades_per_day": tpd,
        "brier_traded_model": bm, "brier_traded_price": bp,
        "scale": 1.0, "margin": 2.0, "min_ev": None}
    results = [mk(9000, 12.0, 0.18, 0.20),   # only qualifies at relaxed floor
               mk(5000, 12.0, 0.25, 0.20)]   # brier fail stays out regardless
    winner, floor = sweep.select_winner(results)
    assert winner["pnl_cents"] == 9000 and floor == 10.0


def test_select_winner_none_when_brier_never_passes():
    results = [{"pnl_cents": 9999, "trades_per_day": 99.0,
                "brier_traded_model": 0.25, "brier_traded_price": 0.20,
                "scale": 1.0, "margin": 2.0, "min_ev": 2.0}]
    winner, floor = sweep.select_winner(results)
    assert winner is None and floor is None
