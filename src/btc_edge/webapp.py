import json
import os
import time

import flask

from . import decision, fees, report, store

# Picks the newest quote-loop-produced predictions row per the Task 2 brief's data
# assembly rule (decided already set, or reason marks a recorded-but-not-executed cycle).
_DECIDED_VALUES = ("rest_yes", "rest_no", "buy_yes", "buy_no")
_REASON_VALUES = ("maker_mode_no_exec", "no_edge")

_PREDICTION_SQL = f"""
    SELECT * FROM predictions
    WHERE decided IN ({",".join("?" * len(_DECIDED_VALUES))})
       OR reason IN ({",".join("?" * len(_REASON_VALUES))})
    ORDER BY id DESC LIMIT 1
"""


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
        """Render the index page."""
        db = _db()
        return flask.render_template("signal.html", title="BTC-Edge Signals")

    @app.route("/results")
    def results():
        """Render the results page."""
        db = _db()
        return flask.render_template("results.html", title="BTC-Edge Results")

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

    @app.route("/api/records")
    def api_records():
        """Results page records section: paper_summary, fill_quality, calibration, gate flags."""
        db = _db()
        summary = report.paper_summary(db)
        fq = report.fill_quality(db)
        calibration = report.paper_calibration(db)
        # minute_brier may not exist in this branch point (added in V2 merge)
        minute_brier = None
        try:
            minute_brier = report.minute_brier(db)
        except AttributeError:
            # minute_brier function may not exist; omit it from response
            pass

        result = {
            **summary,  # settled, wins, pnl_cents, brier_model, brier_market, gaps, daily
            "fill_quality": fq,
            "calibration": calibration,
            "gate": {"passed": cfg.gate_passed, "mode": cfg.mode},
        }
        if minute_brier is not None:
            result["minute_brier"] = minute_brier

        return flask.jsonify(result)

    return app


def _size_side(*, p_side, price_cents, fee_cents, bankroll_cents, fraction, max_contracts):
    """Kelly-size one entry (taker or maker) and report the cap reason if it binds."""
    raw = decision.kelly_contracts(p_side, price_cents, fee_cents, bankroll_cents, fraction)
    capped_by = "max_contracts" if raw > max_contracts else None
    contracts = min(raw, max_contracts)
    return {
        "price": price_cents,
        "contracts": contracts,
        "cost_cents": contracts * (price_cents + fee_cents),
        "capped_by": capped_by,
    }


def _build_signal(db, cfg, now) -> dict:
    pred = db.execute(_PREDICTION_SQL, (*_DECIDED_VALUES, *_REASON_VALUES)).fetchone()
    if pred is None:
        return {"stale": True, "age_s": None}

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
        return {"stale": True, "age_s": round(age_s), "ticker": pred["ticker"]}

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
                       max_contracts=cfg.max_contracts)
    taker = {"side": side, **taker, "fee": fee_taker}
    # Reorder to match the documented field order (side, price, fee, contracts, ...).
    taker = {k: taker[k] for k in
             ("side", "price", "fee", "contracts", "cost_cents", "capped_by")}

    maker = _size_side(p_side=p_side, price_cents=maker_price, fee_cents=0,
                       bankroll_cents=bankroll_cents, fraction=fraction,
                       max_contracts=cfg.max_contracts)
    maker = {"side": side, **maker}

    flat_contracts = min(flat_cents // ask_side, cfg.max_contracts) if ask_side > 0 else 0

    return {
        "stale": False,
        "age_s": round(age_s),
        "ticker": pred["ticker"],
        "strike": market["strike"],
        "minutes_left": (market["close_ts"] - now) / 60.0,
        "p_hat": p_hat,
        "market_mid": market_mid,
        "quote": {
            "yes_bid": quote["yes_bid"], "yes_ask": quote["yes_ask"],
            "no_bid": quote["no_bid"], "no_ask": quote["no_ask"],
            "yes_bid_qty": quote["yes_bid_qty"], "no_bid_qty": quote["no_bid_qty"],
        },
        "signal": {"action": action, "reason": reason},
        "sizing": {"taker": taker, "maker": maker, "flat": {"contracts": flat_contracts}},
        "gate": {"passed": cfg.gate_passed, "mode": cfg.mode},
    }
