"""Late-window snipe study: fair value + taker execution simulator.
Spec: docs/superpowers/specs/2026-12-15-late-snipe-study-design.md"""
import os
import sqlite3
from datetime import date, datetime, timedelta, timezone

import numpy as np

from btc_edge.fees import taker_fee_cents

TAUS = np.arange(90, 4, -1)                      # decision seconds before close
BUCKETS = [(5, 10), (10, 20), (20, 30), (30, 45), (45, 60), (60, 91)]
QUOTE_AGE_S, FILL_WINDOW_S, PARTICIPATION = 5, 1.0, 0.25


class Spot:
    """Binance 1s closes; value at second s is only known from s+1 onward."""
    def __init__(self, start_ts: int, closes: np.ndarray):
        self.t0 = start_ts
        self.raw = closes
        idx = np.where(np.isnan(closes), 0, np.arange(len(closes)))
        self.px = closes[np.maximum.accumulate(idx)]      # forward-fill only
        self.cum = np.concatenate([[0.0], np.nancumsum(self.px)])

    @classmethod
    def load(cls, d: str, a: str, b: str):
        day, end, parts = date.fromisoformat(a), date.fromisoformat(b), []
        t0 = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())
        while day <= end:
            p = os.path.join(d, f"{day}.npy")
            parts.append(np.load(p) if os.path.exists(p) else np.full(86400, np.nan))
            day += timedelta(1)
        return cls(t0, np.concatenate(parts))

    def covered(self, a: int, b: int) -> bool:
        i, j = a - self.t0, b - self.t0
        return i >= 0 and j <= len(self.raw) and np.isnan(self.raw[i:j]).mean() < 0.05

    def total(self, a, b):                                # sum over seconds [a, b)
        return self.cum[b - self.t0] - self.cum[a - self.t0]

    def at(self, s):
        return self.px[s - self.t0]


def basis_bps(spot: Spot, boundary: int, strike: float) -> float:
    return (strike / (spot.total(boundary - 60, boundary) / 60) - 1) * 1e4


def fair(spot: Spot, close: int, strike: float, b_bps: float, w_bps: float):
    """-> (z, m_bps, sd_bps) per TAUS entry, using only seconds <= t-1."""
    t = close - TAUS
    last = spot.at(t - 1)
    n_locked = np.maximum(60 - TAUS, 0)
    locked = np.where(n_locked > 0, spot.total(np.full_like(t, close - 60), np.maximum(t, close - 60)), 0.0)
    m = (locked + (60 - n_locked) * last) / 60 * (1 + b_bps / 1e4)
    m_bps = (m / strike - 1) * 1e4
    sig = np.empty(len(t))
    for i, s in enumerate(t):
        r = np.diff(np.log(spot.at(np.arange(s - 301, s, 5)))) * 1e4
        sig[i] = max(np.sqrt(np.mean(r * r) / 5), 0.05)   # bps per sqrt(second)
    v = np.where(TAUS <= 60, TAUS ** 3 / 3 / 3600, TAUS - 40.0)
    sd = np.sqrt(sig ** 2 * v + w_bps ** 2)
    return m_bps / sd, m_bps, sd


def bucket_of(taus):
    return np.array([next(i for i, (a, b) in enumerate(BUCKETS) if a <= x < b) for x in taus])


def fit_slopes(Z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """One logistic slope per tau bucket (no intercept). Z: markets x TAUS."""
    bk, out = bucket_of(TAUS), []
    for i in range(len(BUCKETS)):
        z = Z[:, bk == i][:, ::5].ravel()
        yy = np.repeat(y, len(z) // len(y))
        a = 1.7
        for _ in range(50):                               # Newton
            p = 1 / (1 + np.exp(-np.clip(a * z, -35, 35)))
            step = np.sum((yy - p) * z) / max(np.sum(p * (1 - p) * z * z), 1e-9)
            a = float(np.clip(a + np.clip(step, -0.5, 0.5), 0.05, 10))
            if abs(step) < 1e-6: break
        out.append(a)
    return np.array(out)


def prob(z: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(slopes[bucket_of(TAUS)] * z, -35, 35)))


def simulate(close, p_yes, won_yes, prints, *, latency, theta, tau_lo, tau_hi, size=10):
    """prints: dict of arrays ts (float s), yes_c (cents), qty, side ('yes'/'no'), sorted by ts.
    -> None or dict(pnl_cents, side, price, qty, tau). Max one filled order per market."""
    ts, side = prints["ts"], prints["side"]
    cost = {"yes": prints["yes_c"], "no": 100 - prints["yes_c"]}
    for i, tau in enumerate(TAUS):
        if not (tau_lo <= tau <= tau_hi): continue
        t = close - tau
        for s in ("yes", "no"):
            p = p_yes[i] if s == "yes" else 1 - p_yes[i]
            # highest price c with p*100 - c - fee(c) >= theta
            c = p * 100 - theta
            for _ in range(8): c = p * 100 - theta - 7 * (c / 100) * (1 - c / 100)
            if c <= 0: continue
            seen = np.flatnonzero((side == s) & (ts >= t - QUOTE_AGE_S) & (ts < t))
            if not len(seen) or cost[s][seen[-1]] > c: continue
            a = t + latency
            hit = np.flatnonzero((side == s) & (ts >= a) & (ts < min(a + FILL_WINDOW_S, close))
                                 & (cost[s] <= c))
            if not len(hit): continue
            take = np.minimum(np.cumsum(prints["qty"][hit] * PARTICIPATION), size)
            q = int(take[-1] + 1e-9)
            if q < 1: continue
            w = np.minimum(np.diff(np.concatenate([[0], take])), q)
            px = float(np.sum(w * cost[s][hit]) / np.sum(w))
            won = won_yes == (s == "yes")
            return dict(pnl_cents=q * ((100 if won else 0) - px) - taker_fee_cents(q, px),
                        side=s, price=px, qty=q, tau=int(tau), won=bool(won), p=float(p))
    return None


def day_bootstrap(pnl, days, B=5000, seed=7):
    """Total P&L with a day-block bootstrap 95% CI and the day-level t-stat."""
    u, inv = np.unique(days, return_inverse=True)
    d = np.bincount(inv, weights=pnl)
    tot = np.random.default_rng(seed).choice(d, (B, len(d))).sum(1)
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 2 and d.std() > 0 else 0.0
    return float(d.sum()), float(np.quantile(tot, .025)), float(np.quantile(tot, .975)), float(t)


def load_markets(db, lo, hi):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    strikes = dict(con.execute("SELECT close_ts-900, strike FROM kalshi_markets WHERE strike IS NOT NULL"))
    ms = con.execute("""SELECT ticker, close_ts, strike, result FROM kalshi_markets
        WHERE result IN ('yes','no') AND strike IS NOT NULL AND close_ts BETWEEN ? AND ?
        ORDER BY close_ts""", (lo, hi)).fetchall()
    return con, ms, strikes


def trailing_basis(spot, strikes, open_ts, k):
    bs = [basis_bps(spot, T, strikes[T]) for T in range(open_ts, open_ts - 900 * k, -900)
          if T in strikes and spot.covered(T - 60, T)]
    return float(np.mean(bs)) if bs else None
