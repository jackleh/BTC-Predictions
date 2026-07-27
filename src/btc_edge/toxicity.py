"""Toxicity-pull quoting: cancel/suppress a resting maker side when pre-fill
signals turn against it (spec docs/superpowers/specs/2026-07-27-toxicity-
pull-design.md; evidence analysis/fills/diagnose.py, commit 5ca3e6f).

Signals are signed so positive = toward the side = favorable. Windows match
the diagnostic exactly: prior quote nearest ts in [now-120, now-45],
anchored at now-60. Missing/degenerate prior quote -> None -> NO pull."""
from .quoter import QuoteAction


def raw_signals(conn, ticker, now_ts, mid_now, ret_1m):
    q = conn.execute(
        """SELECT yes_bid, yes_ask FROM quotes WHERE ticker=?
           AND ts BETWEEN ? AND ? ORDER BY ABS(ts-?) LIMIT 1""",
        (ticker, now_ts - 120, now_ts - 45, now_ts - 60)).fetchone()
    if q is None:
        return None
    bid, ask = q["yes_bid"], q["yes_ask"]
    if bid is None or ask is None or not (0 < ask < 100) or bid <= 0:
        return None
    mid_prev = (bid + ask) / 200
    return (mid_now - mid_prev, ret_1m * 1e4)


def toxic_sides(raw, cfg) -> set:
    if raw is None:
        return set()
    d_th, m_th = cfg.toxicity_pull_drift, cfg.toxicity_pull_mom_bps
    if d_th <= 0 and m_th <= 0:
        return set()
    drift_yes, mom_yes = raw
    out = set()
    for side, sign in (("yes", 1.0), ("no", -1.0)):
        if d_th > 0 and sign * drift_yes < -d_th:
            out.add(side)
        elif m_th > 0 and sign * mom_yes < -m_th:
            out.add(side)
    return out


def filter_acts(acts, open_orders, toxic):
    """Drop place-actions on toxic sides; add cancels for open orders on
    toxic sides not already being cancelled. Returns (acts, suppressed_place,
    cancelled_open)."""
    if not toxic:
        return list(acts), False, False
    already = {a.order_id for a in acts if a.op == "cancel"}
    out, suppressed = [], False
    for a in acts:
        if a.op == "place" and a.side in toxic:
            suppressed = True
            continue
        out.append(a)
    cancelled = False
    for o in open_orders:
        if o.side in toxic and o.id not in already:
            out.append(QuoteAction(op="cancel", order_id=o.id))
            cancelled = True
    return out, suppressed, cancelled
