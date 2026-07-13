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

def fill_quality(conn) -> dict:
    """Maker-order fill-quality diagnostics from the `paper_orders` table.

    `filled_pnl_cents` sums settled trades whose originating prediction was a
    maker rest decision (`predictions.decided LIKE 'rest_%'`), i.e. excludes
    taker-fallback trades so this stays a pure maker-fill measure.
    `avg_fill_vs_mid_cents` compares each filled order's price against the
    quotes-table mid nearest its fill time (positive = we paid below mid =
    good execution vs. the prevailing market at fill time).
    """
    rows = conn.execute("SELECT status FROM paper_orders").fetchall()
    placed = len(rows)
    filled = sum(1 for r in rows if r["status"] == "filled")
    cancelled = sum(1 for r in rows if r["status"] == "cancelled")
    open_ = sum(1 for r in rows if r["status"] == "open")
    fill_rate = (filled / placed) if placed else None

    pnl_rows = conn.execute(
        """SELECT t.pnl_cents FROM trades t JOIN predictions p ON p.id = t.prediction_id
           WHERE t.status='settled' AND t.mode='paper' AND p.decided LIKE 'rest_%'""").fetchall()
    filled_pnl_cents = sum(r["pnl_cents"] for r in pnl_rows)

    diffs = []
    for o in conn.execute("SELECT * FROM paper_orders WHERE status='filled'").fetchall():
        if o["closed_ts"] is None:
            continue
        q = conn.execute(
            """SELECT yes_bid, yes_ask, no_bid, no_ask FROM quotes WHERE ticker=?
               ORDER BY ABS(ts - ?) LIMIT 1""", (o["ticker"], o["closed_ts"])).fetchone()
        if q is None:
            continue
        mid = ((q["yes_bid"] + q["yes_ask"]) / 2 if o["side"] == "yes"
               else (q["no_bid"] + q["no_ask"]) / 2)
        diffs.append(mid - o["price_cents"])
    avg_fill_vs_mid_cents = (sum(diffs) / len(diffs)) if diffs else None

    return {"placed": placed, "filled": filled, "cancelled": cancelled, "open": open_,
            "fill_rate": fill_rate, "filled_pnl_cents": filled_pnl_cents,
            "avg_fill_vs_mid_cents": avg_fill_vs_mid_cents}

def minute_brier(conn) -> dict | None:
    """Per-traded-minute Brier of settled MAKER paper trades vs their p_up.

    Maker-only (`p.decided LIKE 'rest_%'`), matching `fill_quality`'s
    convention -- it renders under the "fill quality (maker orders)" header,
    so v1-style taker trades must not leak into it. Same side-adjusted Brier
    as `paper_summary`'s `brier_model` (probability assigned to the side
    actually taken vs. the realized outcome), but also bucketed by
    minute = (t.ts - p.mark_ts) // 60 -- minutes elapsed between the
    prediction row backing the trade (placed_ts-anchored for maker rest
    decisions) and the trade's settlement timestamp. Reporting only; does
    not feed the formal go/no-go gate criteria.
    """
    rows = conn.execute(
        """SELECT t.*, p.p_up, p.mark_ts FROM trades t
           JOIN predictions p ON p.id = t.prediction_id
           WHERE t.status='settled' AND t.mode='paper'
           AND p.decided LIKE 'rest_%'""").fetchall()
    if not rows:
        return None
    sq_total = 0.0
    by_minute: dict[int, list[float]] = {}
    for t in rows:
        won = 1.0 if t["result"] == t["side"] else 0.0
        p_model = t["p_up"] if t["side"] == "yes" else 1 - t["p_up"]
        sq = (p_model - won) ** 2
        sq_total += sq
        minute = (t["ts"] - t["mark_ts"]) // 60
        by_minute.setdefault(minute, []).append(sq)
    return {"overall": sq_total / len(rows),
            "by_minute": {m: {"n": len(v), "brier": sum(v) / len(v)}
                         for m, v in by_minute.items()}}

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
    fq = s.get("fill_quality")
    if fq:
        fr = fq["fill_rate"]
        avg = fq["avg_fill_vs_mid_cents"]
        lines.append("  fill quality (maker orders):")
        lines.append(f"    placed: {fq['placed']}   filled: {fq['filled']}   "
                     f"cancelled: {fq['cancelled']}   open: {fq['open']}")
        lines.append(f"    fill rate: {fr if fr is None else round(fr, 4)}")
        lines.append(f"    filled P&L: {fq['filled_pnl_cents'] / 100:+.2f} USD")
        avg_s = "n/a" if avg is None else f"{round(avg, 3)}c"
        lines.append(f"    avg fill vs mid: {avg_s} "
                     f"(positive = paid below mid = good)")
        mb = s.get("minute_brier")
        if mb:
            lines.append(f"    minute Brier (overall): {round(mb['overall'], 5)}")
            for m in sorted(mb["by_minute"]):
                b = mb["by_minute"][m]
                lines.append(f"      minute {m}: n={b['n']}  brier={round(b['brier'], 5)}")
    return "\n".join(lines)

def evaluate_gate(paper: dict, replay_result) -> dict:
    reasons = []
    months = replay_result.monthly_pnl
    a_span_ok = (replay_result.last_close_ts - replay_result.first_close_ts) >= 90 * 86400
    a_pnl_ok = replay_result.pnl_cents > 0
    a_brier_ok = (replay_result.brier_model is not None
                  and replay_result.brier_market is not None
                  and replay_result.brier_model < replay_result.brier_market)
    track_a = a_span_ok and a_pnl_ok and a_brier_ok
    if not a_span_ok: reasons.append("track A: replay span < 90 days")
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
