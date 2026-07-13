import json
import os
import time

import flask

from . import decision, fees, report, store
from .fees import taker_fee_cents

# Picks the newest quote-loop-produced predictions row per the Task 2 brief's data
# assembly rule (decided already set, or reason marks a recorded-but-not-executed cycle).
_DECIDED_VALUES = ("rest_yes", "rest_no", "buy_yes", "buy_no")
_REASON_VALUES = ("maker_mode_no_exec", "no_edge", "position_held", "resting")

_PREDICTION_SQL = f"""
    SELECT * FROM predictions
    WHERE decided IN ({",".join("?" * len(_DECIDED_VALUES))})
       OR reason IN ({",".join("?" * len(_REASON_VALUES))})
    ORDER BY id DESC LIMIT 1
"""


def _downsample_equity(points, cap=500):
    """Downsample an [[ts, bankroll_cents], ...] curve to at most `cap` points,
    always keeping the first and last point."""
    n = len(points)
    if n <= cap:
        return points
    # Python round() is half-even vs JS Math.round() half-up: exact .5 index
    # ties may pick a neighboring point (harmless; first/last kept regardless).
    idx = sorted({round(i * (n - 1) / (cap - 1)) for i in range(cap)})
    return [points[i] for i in idx]


# MIRROR: this is the source-of-truth simulation; templates/results.html's
# client-side JS re-implements this same algorithm line-parallel (look for the
# matching "MIRROR" banner there). Keep both in sync when editing either.
def simulate(records, bankroll_cents, kelly, fraction, flat_cents, fees, max_contracts) -> dict:
    """Replay `records` (ledger-shaped dicts) sequentially against a compounding
    (kelly) or fixed (flat) bankroll, pure function (no I/O) per the Task 5 brief.

    fees: "maker" (fee 0) or "taker" (fees.taker_fee_cents(1, price_cents)).
    max_contracts: per-trade cap (mirrors the daemon's own cfg.max_contracts
    cap via decision._size); applied to both kelly and flat sizing, since
    neither is otherwise bounded by it (kelly's uncapped stake grows without
    limit as bankroll compounds; flat is a fixed dollar stake regardless of
    price).
    Stops early ("busted") if the running bankroll is driven to <=0 (floored to
    0); kelly sizing can never do this by construction (stake <= fraction *
    bankroll), but flat sizing is not bankroll-bounded and can.
    """
    running = bankroll_cents
    equity = []
    wins = 0
    n_trades = 0
    busted = False
    peak = bankroll_cents
    max_dd = 0.0
    for rec in records:
        ts = rec["ts"]
        price_cents = rec["price_cents"]
        side = rec["side"]
        p_hat = rec["p_hat"]
        won = rec["won"]
        fee = 0 if fees == "maker" else taker_fee_cents(1, price_cents)
        cost = price_cents + fee
        p = p_hat if side == "yes" else 1 - p_hat
        if kelly:
            contracts = decision.kelly_contracts(p, price_cents, fee, running, fraction)
        else:
            contracts = flat_cents // cost if cost > 0 else 0
        contracts = min(contracts, max_contracts)
        if contracts < 1:
            equity.append([ts, running])
            continue
        pnl = contracts * (100 - cost) if won else -contracts * cost
        running += pnl
        n_trades += 1
        if won:
            wins += 1
        # Floor BEFORE the drawdown update so drawdown is computed on the same
        # floored value the bankroll semantics use (busted = 100%, never more).
        if running <= 0:
            running = 0
            busted = True
        if running > peak:
            peak = running
        elif peak > 0:
            max_dd = max(max_dd, (peak - running) / peak)
        equity.append([ts, running])
        if busted:
            break

    hit_rate = wins / n_trades if n_trades else 0.0
    roi = (running - bankroll_cents) / bankroll_cents if bankroll_cents else 0.0
    return {
        "final_bankroll_cents": running,
        "roi": roi,
        "max_drawdown_pct": max_dd * 100,
        "hit_rate": hit_rate,
        "n_trades": n_trades,
        "busted": busted,
        "equity": _downsample_equity(equity),
    }


def create_app(cfg, now_fn=time.time):
    """Create and configure the Flask application.

    Args:
        cfg: Config object with db_path and other settings
        now_fn: zero-arg callable returning the current epoch seconds; overridable
            in tests so staleness/interval checks can be pinned to a fixed instant.

    Returns:
        Flask app instance
    """
    app = flask.Flask(__name__, template_folder="../../templates")
    app.config["BTC_CFG"] = cfg

    def _db():
        """Get a read-only database connection, cached in flask.g for the request."""
        if "db" not in flask.g:
            flask.g.db = store.connect_ro(cfg.db_path)
        return flask.g.db

    @app.teardown_appcontext
    def close_db(error):
        """Close the database connection at the end of the request."""
        db = flask.g.pop("db", None)
        if db is not None:
            db.close()

    @app.route("/")
    def index():
        """Render the index page (static template; no DB access needed)."""
        return flask.render_template("signal.html", title="BTC-Edge Signals")

    @app.route("/results")
    def results():
        """Render the results page (static template; no DB access needed).

        max_contracts is passed through so the client-side simulator mirror can
        apply the same per-trade cap the server-side simulate() enforces.
        """
        return flask.render_template(
            "results.html", title="BTC-Edge Results", max_contracts=cfg.max_contracts)

    @app.route("/api/signal")
    def api_signal():
        """Live signal: newest quote-loop prediction + quote, Kelly-sized both ways."""
        return flask.jsonify(_build_signal(_db(), cfg, now_fn()))

    @app.route("/api/ledger")
    def api_ledger():
        """Per-trade ledger exported by `btc-edge export-ledger`, or 404 if absent."""
        path = os.path.join(cfg.models_dir, "ledger.json")
        if not os.path.exists(path):
            return flask.jsonify({"error": "ledger not generated"}), 404
        with open(path) as f:
            return flask.jsonify(json.load(f))

    @app.route("/api/simulate")
    def api_simulate():
        """Server-side mirror of the client-side simulator repricing (source of
        truth for tests, and a no-JS fallback): runs `simulate()` over the
        exported ledger file, or 404 if it hasn't been generated yet."""
        path = os.path.join(cfg.models_dir, "ledger.json")
        if not os.path.exists(path):
            return flask.jsonify({"error": "ledger not generated"}), 404
        with open(path) as f:
            records = json.load(f).get("records", [])

        bankroll_cents = round(float(flask.request.args.get(
            "bankroll", cfg.bankroll_cents / 100)) * 100)
        kelly = flask.request.args.get("kelly", "1") not in ("0", "false", "False")
        fraction = float(flask.request.args.get("fraction", cfg.kelly_fraction))
        flat_cents = round(float(flask.request.args.get(
            "flat", cfg.flat_contracts)) * 100)
        fees_mode = flask.request.args.get("fees", cfg.execution)

        return flask.jsonify(
            simulate(records, bankroll_cents, kelly, fraction, flat_cents, fees_mode,
                     cfg.max_contracts))

    @app.route("/api/records")
    def api_records():
        """Results page records: paper_summary (money book), model_record (all
        trades incl. off-book), fill_quality, calibration, minute Brier, gate."""
        db = _db()
        return flask.jsonify({
            **report.paper_summary(db),  # money book: on-book settled only
            "model_record": report.model_record_summary(db),
            "fill_quality": report.fill_quality(db),
            "calibration": report.paper_calibration(db),
            "minute_brier": report.minute_brier(db),  # None when no settled trades
            "gate": {"passed": cfg.gate_passed, "mode": cfg.mode},
        })

    @app.route("/api/trades")
    def api_trades():
        """Recent individual trades, newest first, with book/mode context so
        the UI can show paper (off-book) vs simulated-money (on-book) vs live
        rows distinctly."""
        limit = min(int(flask.request.args.get("limit", 100)), 500)
        rows = _db().execute(
            """SELECT t.id, t.ts, t.ticker, t.mode, t.side, t.contracts,
                      t.price_cents, t.fee_cents, t.status, t.result,
                      t.pnl_cents, t.on_book, p.p_up, p.decided
               FROM trades t LEFT JOIN predictions p ON p.id = t.prediction_id
               ORDER BY t.id DESC LIMIT ?""", (limit,)).fetchall()
        return flask.jsonify({"mode": cfg.mode,
                              "trades": [dict(r) for r in rows]})

    return app


def _size_side(*, p_side, price_cents, fee_cents, bankroll_cents, fraction, max_contracts,
               max_bankroll_pct):
    """Kelly-size one entry (taker or maker) and report the cap reason if it binds.

    Mirrors decision.size_for's two caps (max_contracts, and max_bankroll_pct of
    bankroll at this price+fee) so the signal page's displayed sizing matches
    what the daemon would actually place. Whichever cap is numerically tighter
    is the one reported in capped_by when it's what determines the final count.
    """
    raw = decision.kelly_contracts(p_side, price_cents, fee_cents, bankroll_cents, fraction)
    bankroll_cap = int(max_bankroll_pct * bankroll_cents) // max(1, price_cents + fee_cents)
    cap_name, cap_val = min(
        ("max_contracts", max_contracts), ("max_bankroll_pct", bankroll_cap),
        key=lambda pair: pair[1])
    capped_by = cap_name if raw > cap_val else None
    contracts = min(raw, cap_val)
    return {
        "price": price_cents,
        "contracts": contracts,
        "cost_cents": contracts * (price_cents + fee_cents),
        "capped_by": capped_by,
    }


def _risk_status(db, cfg, now) -> dict:
    """Configured daily loss cap vs today's ON-BOOK settled paper P&L (UTC day).

    Mirrors the daemon's money-book arithmetic (broker.risk_state_from_db):
    risk caps freeze the money ledger, not the daemon — in paper mode trading
    continues off-book for the model record. `halted` here means the money
    book is frozen; `off_book_trades_today` shows the testing that continued.
    """
    day_start = now - (now % 86400)
    row = db.execute(
        "SELECT COALESCE(SUM(pnl_cents),0) s FROM trades "
        "WHERE status='settled' AND on_book=1 AND ts>=?", (day_start,)).fetchone()
    today = row["s"]
    off_book = db.execute(
        "SELECT COUNT(*) c FROM trades WHERE on_book=0 AND ts>=?",
        (day_start,)).fetchone()["c"]
    return {"max_daily_loss_cents": cfg.max_daily_loss_cents,
            "daily_loss_cents_today": today,
            "halted": today <= -cfg.max_daily_loss_cents,
            "off_book_trades_today": off_book,
            "mode": cfg.mode}


def _build_signal(db, cfg, now) -> dict:
    risk = _risk_status(db, cfg, now)
    gate = {"passed": cfg.gate_passed, "mode": cfg.mode}
    pred = db.execute(_PREDICTION_SQL, (*_DECIDED_VALUES, *_REASON_VALUES)).fetchone()
    if pred is None:
        return {"stale": True, "age_s": None, "risk": risk, "gate": gate}

    age_s = now - pred["created_ts"]
    market = db.execute(
        "SELECT * FROM kalshi_markets WHERE ticker=?", (pred["ticker"],)).fetchone()
    stale = age_s > 2 * cfg.quote_loop_seconds
    if market is None or not (market["open_ts"] <= now < market["close_ts"]):
        stale = True

    quote = None
    if not stale:
        quote = db.execute(
            "SELECT * FROM quotes WHERE ticker=? ORDER BY ts DESC LIMIT 1",
            (pred["ticker"],)).fetchone()
        if quote is None:
            stale = True

    if stale:
        return {"stale": True, "age_s": round(age_s), "ticker": pred["ticker"],
                "risk": risk, "gate": gate}

    p_hat = pred["p_up"]
    market_mid = (quote["yes_bid"] + quote["yes_ask"]) / 2 / 100.0
    side = "yes" if p_hat > market_mid else "no"
    p_side = p_hat if side == "yes" else 1 - p_hat

    ask_side = quote["yes_ask"] if side == "yes" else quote["no_ask"]
    bid_side = quote["yes_bid"] if side == "yes" else quote["no_bid"]
    fee_taker = fees.taker_fee_cents(1, ask_side)
    maker_price = min(bid_side + 1, 99)

    edge_taker = p_side * 100 - ask_side - fee_taker
    edge_maker = p_side * 100 - maker_price

    # Action decision uses the maker edge (consistent with the deployed maker
    # strategy); both edges are reported for the operator's information.
    if edge_maker >= cfg.min_ev_cents:
        action = f"buy_{side}"
    else:
        action = "no_trade"
    reason = (f"model {p_hat * 100:.1f}% vs market {market_mid * 100:.1f}% "
              f"(edge_maker={edge_maker:.1f}c, edge_taker={edge_taker:.1f}c)")

    bankroll_cents = round(float(flask.request.args.get(
        "bankroll", cfg.bankroll_cents / 100)) * 100)
    fraction = float(flask.request.args.get("fraction", cfg.kelly_fraction))
    flat_cents = round(float(flask.request.args.get(
        "flat", cfg.flat_contracts)) * 100)

    taker = _size_side(p_side=p_side, price_cents=ask_side, fee_cents=fee_taker,
                       bankroll_cents=bankroll_cents, fraction=fraction,
                       max_contracts=cfg.max_contracts, max_bankroll_pct=cfg.max_bankroll_pct)
    taker = {"side": side, **taker, "fee": fee_taker}
    # Reorder to match the documented field order (side, price, fee, contracts, ...).
    taker = {k: taker[k] for k in
             ("side", "price", "fee", "contracts", "cost_cents", "capped_by")}

    maker = _size_side(p_side=p_side, price_cents=maker_price, fee_cents=0,
                       bankroll_cents=bankroll_cents, fraction=fraction,
                       max_contracts=cfg.max_contracts, max_bankroll_pct=cfg.max_bankroll_pct)
    maker = {"side": side, **maker}

    flat_contracts = min(flat_cents // ask_side, cfg.max_contracts) if ask_side > 0 else 0

    return {
        "stale": False,
        "age_s": round(age_s),
        "ticker": pred["ticker"],
        "strike": market["strike"],
        "minutes_left": (market["close_ts"] - now) / 60.0,
        "p_hat": p_hat,
        "model_version": pred["model_version"],
        "market_mid": market_mid,
        "quote": {
            "yes_bid": quote["yes_bid"], "yes_ask": quote["yes_ask"],
            "no_bid": quote["no_bid"], "no_ask": quote["no_ask"],
            "yes_bid_qty": quote["yes_bid_qty"], "no_bid_qty": quote["no_bid_qty"],
        },
        "signal": {"action": action, "reason": reason},
        "sizing": {"taker": taker, "maker": maker, "flat": {"contracts": flat_contracts}},
        "gate": gate,
        "risk": risk,
    }
