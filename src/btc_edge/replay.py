import dataclasses
import datetime as dt
from . import features, movestats, store
from .decision import RiskState, decide
from .fees import taker_fee_cents
from .store import Quote

@dataclasses.dataclass
class ReplayResult:
    trades: int = 0
    wins: int = 0
    pnl_cents: int = 0
    monthly_pnl: dict = dataclasses.field(default_factory=dict)
    brier_model: float | None = None
    brier_market: float | None = None
    skipped: dict = dataclasses.field(default_factory=dict)
    first_close_ts: int = 0
    last_close_ts: int = 0
    # v2 maker-replay fields (unused/zero for v1's taker replay).
    orders_placed: int = 0
    orders_filled: int = 0
    unfilled_counterfactual_cents: int = 0
    fill_mode: str = ""
    # Traded-subset Brier: calculated over EXECUTED trades only (n_traded > 0).
    brier_traded_model: float | None = None
    brier_traded_price: float | None = None
    n_traded: int = 0
    # v2 taker-fallback arm: trades that crossed the spread (fee-paying)
    # instead of resting. Counted in trades/wins/pnl above as well; this
    # splits the mechanism. Always 0 when the arm is off (the default).
    taker_trades: int = 0

def run_replay(conn, model, cfg, price_source="binance") -> ReplayResult:
    r = ReplayResult()
    sq_m, sq_k, n_scored = 0.0, 0.0, 0
    # model.train_end_ts is the last mark_ts (feature timestamp) the model's
    # isotonic calibrator was fit on, not a close_ts. A market whose
    # mark_ts == train_end_ts has close_ts == train_end_ts + horizon*60,
    # which would pass a bare `close_ts > train_end_ts` filter while
    # replaying the exact (feature, label) pair already used in training.
    # Compare on the equivalent close_ts boundary to keep the excluded set
    # aligned with mark_ts > train_end_ts (true no-leakage).
    train_boundary_close_ts = model.train_end_ts + cfg.horizon_minutes * 60
    markets = conn.execute(
        """SELECT * FROM kalshi_markets WHERE result IN ('yes','no') AND close_ts > ?
           ORDER BY close_ts""", (train_boundary_close_ts,)).fetchall()
    for mkt in markets:
        mark_ts = mkt["close_ts"] - cfg.horizon_minutes * 60
        entry_ts = mark_ts + cfg.entry_delay_s
        cndl = conn.execute(
            """SELECT * FROM kalshi_candles WHERE ticker=? AND ts>=? AND ts<=?
               ORDER BY ts LIMIT 1""",
            (mkt["ticker"], entry_ts, entry_ts + 120)).fetchone()
        if cndl is None or cndl["yes_ask"] is None or cndl["yes_bid"] is None:
            r.skipped["no_quote"] = r.skipped.get("no_quote", 0) + 1
            continue
        closes = store.recent_closes(conn, price_source, mark_ts, 61)
        # Guard against a stale/short archive: recent_closes only filters by
        # ts<=mark_ts, so past the end of a price source's coverage it keeps
        # returning the same trailing 61 rows for every later mark_ts. That
        # would silently feed identical, out-of-date features into every
        # subsequent replay row instead of surfacing a data gap. Requiring
        # the window's last close to land exactly on mark_ts turns that into
        # an honest no_price_data skip.
        feats = (features.build_features(closes)
                 if len(closes) == 61 and closes[-1][0] == mark_ts else None)
        if feats is None:
            r.skipped["no_price_data"] = r.skipped.get("no_price_data", 0) + 1
            continue
        quote = Quote(mkt["ticker"], cndl["ts"], cndl["yes_bid"], cndl["yes_ask"],
                      100 - cndl["yes_ask"], 100 - cndl["yes_bid"])
        p_up = model.predict_p_up(feats)
        outcome = 1.0 if mkt["result"] == "yes" else 0.0
        sq_m += (p_up - outcome) ** 2
        sq_k += (cndl["yes_ask"] / 100 - outcome) ** 2
        n_scored += 1
        if r.first_close_ts == 0:
            r.first_close_ts = mkt["close_ts"]
        r.last_close_ts = mkt["close_ts"]
        d = decide(p_up, quote, cfg, RiskState())
        if d.action == "skip":
            r.skipped[d.reason] = r.skipped.get(d.reason, 0) + 1
            continue
        fee = taker_fee_cents(d.contracts, d.price_cents)
        cost = d.contracts * d.price_cents + fee
        won = (d.action == "buy_yes") == (mkt["result"] == "yes")
        pnl = d.contracts * 100 - cost if won else -cost
        r.trades += 1
        r.wins += won
        r.pnl_cents += pnl
        month = dt.datetime.fromtimestamp(mkt["close_ts"], dt.UTC).strftime("%Y-%m")
        r.monthly_pnl[month] = r.monthly_pnl.get(month, 0) + pnl
    if n_scored:
        r.brier_model = sq_m / n_scored
        r.brier_market = sq_k / n_scored
    return r

def run_price_backtest(conn, model, cfg, source="binance") -> dict:
    from . import dataset, model as model_mod
    import numpy as np
    X, y, ts = dataset.build(conn, source=source, start_ts=model.train_end_ts + 1)
    if not len(X):
        return {"n": 0}
    names = features.FEATURE_NAMES
    p_model = np.array([model.predict_p_up(dict(zip(names, row))) for row in X])
    ret15_idx = names.index("ret_15m")
    p_mom = np.where(X[:, ret15_idx] > 0, 0.65, 0.35)
    stats = movestats.compute_move_stats(conn, source=source,
                                         horizon_min=cfg.horizon_minutes)
    hours = [dt.datetime.fromtimestamp(int(t), dt.UTC).hour for t in ts]
    p_base = np.array([movestats.baseline_prob(stats, h) for h in hours])
    return {"n": int(len(y)),
            "brier_model": model_mod.brier(y, p_model),
            "brier_50": 0.25,
            "brier_momentum": model_mod.brier(y, p_mom),
            "brier_baseline": model_mod.brier(y, p_base)}
