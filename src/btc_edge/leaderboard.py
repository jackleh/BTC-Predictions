# src/btc_edge/leaderboard.py
from . import report

# Track B bar (matches report.evaluate_gate's non-strong thresholds).
_REQ_DAYS, _REQ_TRADES = 14, 300


def summarize(conn, *, pred_table, trade_table, order_table, model_id=None) -> dict:
    """On-book money-book view: settled, on_book=1 trades only.

    Mirrors report.paper_summary / evaluate_gate's Track B scope so that
    gate_flag here agrees with the real promotion gate -- off-book trades
    are halt-continuation trades a live account would not have placed
    (kept only for the model record), and including them would inflate
    P&L/wins/Brier and could flip gate_flag to YES when the money book
    didn't actually clear the bar.

    Note: unlike paper_summary, this does NOT apply the incumbent's
    track_b_start_ts evidence epoch -- it's a full-history-of-current-data
    view, not a since-epoch gate check.
    """
    # mode='paper' scopes the incumbent row to its paper book (challenger trades
    # are always paper) so the competition compares like with like.
    where = "t.status='settled' AND t.mode='paper' AND t.on_book=1"
    params: list = []
    if model_id is not None:
        where += " AND t.model_id=?"
        params.append(model_id)
    rows = conn.execute(
        f"""SELECT t.*, p.p_up, p.decided FROM {trade_table} t
            JOIN {pred_table} p ON p.id=t.prediction_id
            WHERE {where} ORDER BY t.ts""", params).fetchall()
    placed = filled = 0
    if order_table:
        oq = "1=1" + (" AND model_id=?" if model_id is not None else "")
        op = [model_id] if model_id is not None else []
        placed = conn.execute(f"SELECT COUNT(*) c FROM {order_table} WHERE {oq}", op).fetchone()["c"]
        filled = conn.execute(
            f"SELECT COUNT(*) c FROM {order_table} WHERE status='filled' AND {oq}", op).fetchone()["c"]
    if not rows:
        return {"days": 0.0, "settled": 0, "wins": 0, "pnl_cents": 0,
                "brier_model": None, "brier_market": None, "placed": placed, "filled": filled}
    sq_m = sq_k = 0.0
    for t in rows:
        won = 1.0 if t["result"] == t["side"] else 0.0
        p_model = t["p_up"] if t["side"] == "yes" else 1 - t["p_up"]
        p_mkt, _ = report._p_mkt_for_trade(conn, t)
        sq_m += (p_model - won) ** 2
        sq_k += (p_mkt - won) ** 2
    return {"days": (rows[-1]["ts"] - rows[0]["ts"]) / 86400, "settled": len(rows),
            "wins": sum(1 for t in rows if t["result"] == t["side"]),
            "pnl_cents": sum(t["pnl_cents"] for t in rows),
            "brier_model": sq_m / len(rows), "brier_market": sq_k / len(rows),
            "placed": placed, "filled": filled}


def gate_flag(s: dict) -> bool:
    return bool(s["settled"] >= _REQ_TRADES and s["days"] >= _REQ_DAYS
                and s["pnl_cents"] > 0 and s["brier_model"] is not None
                and s["brier_market"] is not None and s["brier_model"] < s["brier_market"])


def build(conn) -> dict:
    incumbent = summarize(conn, pred_table="predictions", trade_table="trades",
                          order_table="paper_orders")
    groups: dict = {}
    for r in conn.execute("SELECT model_id, model_group FROM challenger_models WHERE enabled=1 ORDER BY model_id"):
        s = summarize(conn, pred_table="challenger_predictions",
                      trade_table="challenger_trades", order_table="challenger_orders",
                      model_id=r["model_id"])
        groups.setdefault(r["model_group"], {"members": []})["members"].append((r["model_id"], s))
    for g in groups.values():
        g["best"] = max(g["members"], key=lambda ms: ms[1]["pnl_cents"])[0]
    return {"incumbent": incumbent, "groups": groups}


def _fmt(model_id: str, s: dict) -> str:
    def b(x): return "-" if x is None else f"{x:.3f}"
    fill = "-" if not s["placed"] else f"{s['filled'] / s['placed']:.3f}"
    gate = "YES" if gate_flag(s) else "no"
    return (f"  {model_id:<20} {s['settled']:>5} {s['wins']:>5} "
            f"{s['pnl_cents'] / 100:>+9.2f} {b(s['brier_model']):>8} "
            f"{b(s['brier_market']):>8} {fill:>6} {gate:>4}")


def render(data: dict, *, show_all=False, group=None) -> str:
    lines = ["  model_id              settled  wins   net P&L  brier_m  brier_k  fill%  gate",
             _fmt("incumbent", data["incumbent"])]
    for gname, g in sorted(data["groups"].items()):
        if group is not None and gname != group:
            continue
        lines.append(f"  {gname}  (best: {g['best']})")
        members = g["members"] if (show_all or group == gname) else \
            [m for m in g["members"] if m[0] == g["best"]]
        for model_id, s in sorted(members, key=lambda ms: ms[1]["pnl_cents"], reverse=True):
            lines.append("  " + _fmt(model_id, s))
    return "\n".join(lines)
