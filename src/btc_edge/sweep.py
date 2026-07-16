"""Joint parameter sweep: shrink scale x maker margin x taker min-EV.

Runs the live-faithful replay (maker quoting + optional taker fallback,
prints-mode fills) for every grid config over a market window, sharing one
pass of feature computation / raw model predictions across all configs
(markets-outer, configs-inner; see spec 2026-07-16 fee-aware selectivity
design §3-4). The pinned holdout (close_ts >= the shrink artifact's pin_ts)
must NOT be part of the selection window -- selection there burns the
holdout. run_sweep does not enforce that boundary itself; the CLI defaults
do.
"""
import dataclasses
import datetime as dt
import json

from . import dataset_v2
from . import flow as flow_mod
from . import shrink as shrink_mod
from .config import Config
from .replay_v2 import bucket_prints, simulate_market

SCALES = (0.25, 0.5, 0.75, 1.0)
MARGINS = (2.0, 3.0, 4.0, 6.0, 8.0)
MIN_EVS = (2.0, 4.0, 6.0, 8.0, None)  # None = taker fallback off (maker-only)
STARTS = (1,)          # quote_start_minute grid (1 = quote from the first minute)
IMPROVES = (True,)     # maker_improve grid (True = improve-by-1c behavior)
EXTRAS = (0.0,)        # high-price extra-margin grid (0 = band disabled; band edge 60c)
HIGH_PRICE_CENTS = 60  # fixed band edge for the extras dimension

@dataclasses.dataclass
class SweepRow:
    scale: float
    margin: float
    min_ev: float | None
    start: int = 1
    improve: bool = True
    extra: float = 0.0
    trades: int = 0
    wins: int = 0
    taker_trades: int = 0
    pnl_cents: int = 0
    orders_placed: int = 0
    n_traded: int = 0
    sq_m: float = 0.0
    sq_p: float = 0.0
    monthly_pnl: dict = dataclasses.field(default_factory=dict)
    first_close_ts: int = 0
    last_close_ts: int = 0

    def result(self) -> dict:
        days = (max(0, self.last_close_ts - self.first_close_ts) / 86400
                if self.first_close_ts else 0.0)
        return {
            "scale": self.scale, "margin": self.margin, "min_ev": self.min_ev,
            "start": self.start, "improve": self.improve, "extra": self.extra,
            "trades": self.trades, "wins": self.wins,
            "taker_trades": self.taker_trades,
            "maker_fills": self.trades - self.taker_trades,
            "pnl_cents": self.pnl_cents,
            "orders_placed": self.orders_placed,
            "win_rate": self.wins / self.trades if self.trades else None,
            "trades_per_day": self.trades / days if days else 0.0,
            "days": days,
            "brier_traded_model": self.sq_m / self.n_traded if self.n_traded else None,
            "brier_traded_price": self.sq_p / self.n_traded if self.n_traded else None,
            "monthly_pnl": dict(sorted(self.monthly_pnl.items())),
        }

def build_p_cache(conn, base_model, stats, cfg: Config, markets,
                  price_source="binance", progress=None) -> dict:
    """One features+predict pass: {(ticker, minute_ts): p_raw | None}.
    base_model must be loaded with apply_shrink=False -- the sweep applies
    each config's scaled shrink map itself at lookup time."""
    needs_flow = any(n in base_model.feature_names
                     for n in flow_mod.FLOW_FEATURE_NAMES)
    cache: dict = {}
    for i, mkt in enumerate(markets):
        open_ts = mkt["close_ts"] - cfg.horizon_minutes * 60
        for m in range(1, 14):
            ts = open_ts + m * 60
            feats = dataset_v2.sample_features(
                conn, stats, mkt, ts, price_source,
                flow=needs_flow, series=cfg.series_ticker)
            cache[(mkt["ticker"], ts)] = (
                None if feats is None else base_model.predict_p_up(feats))
        if progress and (i + 1) % 500 == 0:
            progress(f"p-cache: {i + 1}/{len(markets)} markets")
    return cache

def _make_p_lookup(cache: dict, art: dict | None, scale: float):
    """Config-scaled prediction lookup for simulate_market. With a shrink
    artifact, scale multiplies the fitted deviation map; without one (plain
    models), it scales the raw deviation from mid directly."""
    if art is not None:
        scaled = dict(art, scale=scale)
        def p_lookup(ticker, minute_ts, mid):
            p_raw = cache.get((ticker, minute_ts))
            if p_raw is None:
                return None
            return shrink_mod.apply_map(scaled, p_raw, mid)
    else:
        def p_lookup(ticker, minute_ts, mid):
            p_raw = cache.get((ticker, minute_ts))
            if p_raw is None:
                return None
            return min(0.99, max(0.01, mid + scale * (p_raw - mid)))
    return p_lookup

def run_sweep(conn, cfg: Config, base_model, shrink_art: dict | None, stats,
              min_close_ts: int, max_close_ts: int | None,
              scales=SCALES, margins=MARGINS, min_evs=MIN_EVS,
              starts=STARTS, improves=IMPROVES, extras=EXTRAS,
              fill_mode="prints",
              price_source="binance", progress=None) -> list[dict]:
    train_boundary = max(base_model.train_end_ts + cfg.horizon_minutes * 60,
                         min_close_ts or 0)
    sql = """SELECT * FROM kalshi_markets WHERE result IN ('yes','no')
             AND strike IS NOT NULL AND close_ts > ?"""
    params: list = [train_boundary]
    if max_close_ts is not None:
        sql += " AND close_ts <= ?"
        params.append(max_close_ts)
    markets = conn.execute(sql + " ORDER BY close_ts", params).fetchall()
    if progress:
        progress(f"{len(markets)} markets in window")
    cache = build_p_cache(conn, base_model, stats, cfg, markets,
                          price_source, progress)

    configs = [(s, mg, ev, st, im, ex) for s in scales for mg in margins
               for ev in min_evs for st in starts for im in improves
               for ex in extras]
    rows = {c: SweepRow(*c) for c in configs}
    cfg_variants = {(mg, ev, st, im, ex): dataclasses.replace(
                        cfg, maker_margin_cents=mg,
                        min_ev_cents=ev if ev is not None else cfg.min_ev_cents,
                        quote_start_minute=st, maker_improve=im,
                        high_price_cents=HIGH_PRICE_CENTS,
                        high_price_extra_margin_cents=ex)
                    for mg in margins for ev in min_evs
                    for st in starts for im in improves for ex in extras}
    lookups = {s: _make_p_lookup(cache, shrink_art, s) for s in scales}

    skipped_no_prints = 0
    for i, mkt in enumerate(markets):
        market_prints = None
        buckets = None
        if fill_mode == "prints":
            market_prints = conn.execute(
                "SELECT * FROM trade_prints WHERE ticker=? ORDER BY ts",
                (mkt["ticker"],)).fetchall()
            if not market_prints:
                skipped_no_prints += 1
                continue
            buckets = bucket_prints(market_prints,
                                    mkt["close_ts"] - cfg.horizon_minutes * 60,
                                    mkt["close_ts"])
        candles = {c["ts"]: c for c in conn.execute(
            "SELECT * FROM kalshi_candles WHERE ticker=?", (mkt["ticker"],))}
        outcome_yes = mkt["result"] == "yes"
        month = dt.datetime.fromtimestamp(
            mkt["close_ts"], dt.UTC).strftime("%Y-%m")
        for c in configs:
            s, mg, ev, st, im, ex = c
            sim = simulate_market(
                conn, mkt, cfg_variants[(mg, ev, st, im, ex)],
                fill_mode=fill_mode,
                market_prints=market_prints, prints_by_minute=buckets,
                candles=candles, taker_fallback=ev is not None,
                p_lookup=lookups[s])
            row = rows[c]
            row.orders_placed += sim.orders_placed
            if sim.scored:
                if row.first_close_ts == 0:
                    row.first_close_ts = mkt["close_ts"]
                row.last_close_ts = mkt["close_ts"]
            if sim.position is not None:
                side, price, qty, p_hat, fee, is_taker = sim.position
                won = (side == "yes") == outcome_yes
                pnl = (qty * 100 - qty * price - fee if won
                       else -(qty * price + fee))
                row.trades += 1
                row.wins += won
                row.taker_trades += is_taker
                row.pnl_cents += pnl
                row.monthly_pnl[month] = row.monthly_pnl.get(month, 0) + pnl
                outcome = 1.0 if won else 0.0
                p_side = p_hat if side == "yes" else 1 - p_hat
                row.sq_m += (p_side - outcome) ** 2
                row.sq_p += (price / 100 - outcome) ** 2
                row.n_traded += 1
        if progress and (i + 1) % 500 == 0:
            progress(f"sweep: {i + 1}/{len(markets)} markets")
    if progress and skipped_no_prints:
        progress(f"skipped {skipped_no_prints} markets with no prints")
    return [rows[c].result() for c in configs]

def select_winner(results: list[dict], trades_per_day_floor: float = 21.0,
                  relaxed_floor: float = 10.0) -> tuple[dict | None, float | None]:
    """Pre-registered rule (spec §4): highest P&L among configs whose
    traded-subset model Brier beats their entry prices, at the strictest
    volume floor that admits any candidate. The Brier constraint is never
    relaxed. Returns (winner, floor_used) or (None, None)."""
    brier_ok = [r for r in results
                if r["brier_traded_model"] is not None
                and r["brier_traded_price"] is not None
                and r["brier_traded_model"] < r["brier_traded_price"]]
    for floor in (trades_per_day_floor, relaxed_floor):
        candidates = [r for r in brier_ok if r["trades_per_day"] >= floor]
        if candidates:
            return max(candidates, key=lambda r: r["pnl_cents"]), floor
    return None, None

def render_table(results: list[dict], limit: int = 25) -> str:
    hdr = (f"{'scale':>5} {'margin':>6} {'min_ev':>6} {'st':>3} {'imp':>3} "
           f"{'trades':>6} {'tk':>5} {'win%':>5} {'t/day':>5} {'pnl$':>9} "
           f"{'brier_m':>8} {'brier_p':>8}")
    lines = [hdr, "-" * len(hdr)]
    for r in sorted(results, key=lambda r: r["pnl_cents"], reverse=True)[:limit]:
        ev = "off" if r["min_ev"] is None else f"{r['min_ev']:g}"
        wr = f"{100 * r['win_rate']:.1f}" if r["win_rate"] is not None else "-"
        bm = (f"{r['brier_traded_model']:.4f}"
              if r["brier_traded_model"] is not None else "-")
        bp = (f"{r['brier_traded_price']:.4f}"
              if r["brier_traded_price"] is not None else "-")
        lines.append(
            f"{r['scale']:>5g} {r['margin']:>6g} {ev:>6} "
            f"{r.get('start', 1):>3} {'y' if r.get('improve', True) else 'n':>3} "
            f"{r['trades']:>6} {r['taker_trades']:>5} {wr:>5} "
            f"{r['trades_per_day']:>5.1f} {r['pnl_cents'] / 100:>9.2f} "
            f"{bm:>8} {bp:>8}")
    return "\n".join(lines)
