def paper_summary(conn) -> dict:
    rows = conn.execute(
        """SELECT t.*, p.p_up FROM trades t JOIN predictions p ON p.id=t.prediction_id
           WHERE t.status='settled' AND t.mode='paper' ORDER BY t.ts""").fetchall()
    if not rows:
        return {"days": 0.0, "settled": 0, "wins": 0, "pnl_cents": 0,
                "brier_model": None, "brier_market": None,
                "gaps": _gaps(conn), "daily": []}
    sq_m = sq_k = 0.0
    daily: dict[str, int] = {}
    import datetime as dt
    for t in rows:
        won = 1.0 if t["result"] == t["side"] else 0.0
        p_model = t["p_up"] if t["side"] == "yes" else 1 - t["p_up"]
        p_mkt = t["price_cents"] / 100
        sq_m += (p_model - won) ** 2
        sq_k += (p_mkt - won) ** 2
        day = dt.datetime.fromtimestamp(t["ts"], dt.UTC).strftime("%Y-%m-%d")
        daily[day] = daily.get(day, 0) + t["pnl_cents"]
    span_days = (rows[-1]["ts"] - rows[0]["ts"]) / 86400
    return {"days": span_days, "settled": len(rows),
            "wins": sum(1 for t in rows if t["result"] == t["side"]),
            "pnl_cents": sum(t["pnl_cents"] for t in rows),
            "brier_model": sq_m / len(rows), "brier_market": sq_k / len(rows),
            "gaps": _gaps(conn),
            "daily": [{"day": d, "pnl_cents": v} for d, v in sorted(daily.items())]}

def _gaps(conn) -> int:
    return conn.execute("SELECT COUNT(*) c FROM gaps").fetchone()["c"]

def render(s: dict) -> str:
    lines = [
        "BTC-Edge paper trading report",
        f"  span: {round(s['days'], 1)} days   settled: {s['settled']}   wins: {s['wins']}",
        f"  net P&L: {s['pnl_cents'] / 100:+.2f} USD",
        f"  Brier (model): {s['brier_model'] if s['brier_model'] is None else round(s['brier_model'], 5)}"
        f"   Brier (market): {s['brier_market'] if s['brier_market'] is None else round(s['brier_market'], 5)}",
        f"  missed marks (gaps): {s['gaps']}",
    ]
    for d in s["daily"][-14:]:
        lines.append(f"    {d['day']}  {d['pnl_cents'] / 100:+9.2f}")
    return "\n".join(lines)

def evaluate_gate(paper: dict, replay_result) -> dict:
    reasons = []
    months = replay_result.monthly_pnl
    a_months_ok = (replay_result.last_close_ts - replay_result.first_close_ts) >= 90 * 86400
    a_pnl_ok = replay_result.pnl_cents > 0
    a_brier_ok = (replay_result.brier_model is not None
                  and replay_result.brier_market is not None
                  and replay_result.brier_model < replay_result.brier_market)
    track_a = a_months_ok and a_pnl_ok and a_brier_ok
    if not a_months_ok: reasons.append("track A: replay span < 90 days")
    if not a_pnl_ok: reasons.append("track A: replay P&L not positive")
    if not a_brier_ok: reasons.append("track A: model Brier not better than market")
    strong = track_a and all(v > 0 for v in months.values())
    req_days, req_trades = (7, 150) if strong else (14, 300)
    b_pnl_ok = paper["pnl_cents"] > 0
    b_brier_ok = (paper["brier_model"] is not None
                  and paper["brier_market"] is not None
                  and paper["brier_model"] < paper["brier_market"])
    b_len_ok = paper["days"] >= req_days and paper["settled"] >= req_trades
    track_b = b_pnl_ok and b_brier_ok and b_len_ok
    if not b_len_ok:
        reasons.append(f"track B: need ≥{req_days}d and ≥{req_trades} settled "
                       f"(have {paper['days']:.1f}d, {paper['settled']})")
    if not b_pnl_ok: reasons.append("track B: paper P&L not positive")
    if not b_brier_ok: reasons.append("track B: model Brier not better than market")
    return {"track_a_pass": track_a, "track_a_strong": strong,
            "track_b_required_days": req_days, "track_b_required_trades": req_trades,
            "track_b_pass": track_b, "overall": track_a and track_b,
            "reasons": reasons}
