import dataclasses
import json
import os
import time

import flask

from . import broker, decision, fees, ops, report, store
from .fees import taker_fee_cents

# Picks the newest quote-loop-produced predictions row per the Task 2 brief's data
# assembly rule (decided already set, or reason marks a recorded-but-not-executed cycle).
_DECIDED_VALUES = ("rest_yes", "rest_no", "buy_yes", "buy_no")
_REASON_VALUES = ("maker_mode_no_exec", "no_edge", "position_held", "resting",
                  "pre_quote_start")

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


# MIRROR: this is the source-of-truth simulation; templates/simulator.html's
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


def create_app(cfg, now_fn=time.time, config_path: str | None = None):
    """Create and configure the Flask application.

    Args:
        cfg: Config object with db_path and other settings
        now_fn: zero-arg callable returning the current epoch seconds; overridable
            in tests so staleness/interval checks can be pinned to a fixed instant.
        config_path: the TOML file the Settings page reads/writes and
            live_cfg() hot-refreshes the UI-editable knobs from. None (the
            default, and what tests get) pins cfg exactly as passed; the
            `btc-edge web` CLI passes the real path.

    Returns:
        Flask app instance
    """
    app = flask.Flask(__name__, template_folder="../../templates")
    app.config["BTC_CFG"] = cfg
    app.config["BTC_CONFIG_PATH"] = config_path

    _live = {"cfg": cfg, "mtime": None}

    def live_cfg():
        """cfg with the UI-editable knobs refreshed from config_path whenever
        the file changes (mtime-cached), so pages show current sizing/risk
        values the moment Settings saves -- no process restart. Identity
        settings (db paths, env, mode) stay pinned from process start: a
        dashboard silently switching databases mid-session would be a bug,
        not a feature. config_path None (tests/embedding) = static cfg."""
        if not config_path:
            return cfg
        try:
            mt = os.path.getmtime(config_path)
        except OSError:
            return _live["cfg"]
        if mt != _live["mtime"]:
            try:
                from .config import UI_EDITABLE, load_config
                fresh = load_config(config_path)
                _live["cfg"] = dataclasses.replace(
                    cfg, **{k: getattr(fresh, k) for k in UI_EDITABLE})
                _live["mtime"] = mt
            except Exception:
                pass  # unreadable/invalid file: keep serving the last good cfg
        return _live["cfg"]

    @app.context_processor
    def _inject_cfg():
        """Make `cfg` available to every template (base.html's nav env badge:
        DEMO/LIVE, or hidden for prod+paper)."""
        return {"cfg": cfg}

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
        """Overview: the plain-language home page (V1 redesign 2026-07-16)."""
        return flask.render_template("overview.html")

    @app.route("/signal")
    def signal_page():
        """The original dense live-signal page, kept under Advanced."""
        return flask.render_template("signal.html", title="BTC-Edge Signals")

    @app.route("/model")
    def model_page():
        """Render the Model page (static template; no DB access needed --
        all data is loaded client-side from /api/model)."""
        return flask.render_template("model.html", title="BTC-Edge Model")

    @app.route("/money")
    def money_page():
        """Render the Money Book page (static template; no DB access needed --
        all data is loaded client-side from /api/records + /api/trades)."""
        return flask.render_template("money.html", title="BTC-Edge Money Book")

    @app.route("/health")
    def health_page():
        return flask.render_template("health.html")

    @app.route("/settings")
    def settings_page():
        return flask.render_template("settings.html")

    @app.route("/performance")
    def performance_page():
        return flask.render_template("performance.html")

    @app.route("/activity")
    def activity_page():
        return flask.render_template("activity.html")

    @app.route("/system")
    def system_page():
        return flask.render_template("system.html")

    @app.route("/api/overview")
    def api_overview():
        """Everything the Overview page needs in one call, in decision-ready
        form: current stance, today's book, go-live progress, system rollup."""
        db = _db()
        now = int(now_fn())
        lc = live_cfg()
        sig = _build_signal(db, lc, now)
        paper = report.paper_summary(db, lc.track_b_start_ts)
        risk = sig.get("risk") or {}
        # Go-live (Track B fast path): >=7 days, >=150 settled, P&L positive,
        # model forecast accuracy better than the market's price.
        checks = {
            "days": {"have": round(paper.get("days") or 0, 1), "need": 7},
            "trades": {"have": paper.get("settled") or 0, "need": 150},
            "profit": {"ok": (paper.get("pnl_cents") or 0) > 0,
                       "pnl_cents": paper.get("pnl_cents") or 0},
            "accuracy": {"ok": (paper.get("brier_model") is not None
                                and paper.get("brier_market") is not None
                                and paper["brier_model"] < paper["brier_market"])},
        }
        gate_pct = min(1.0, min(
            (checks["days"]["have"] / 7) if checks["days"]["have"] else 0,
            (checks["trades"]["have"] / 150) if checks["trades"]["have"] else 0,
        ))
        # System rollup: prod liveness + demo canary criticals.
        prod = _daemon_health(db, "trading engine", lc.env, now)
        sys_ok = ((prod["last_prediction_age_s"] or 9e9) < 300
                  and prod["ops"]["critical_total"] == 0)
        demo_crit = 0
        if lc.demo_db_path and os.path.exists(lc.demo_db_path):
            dconn = store.connect_ro(lc.demo_db_path)
            try:
                demo_crit = ops.summary(dconn, now - 86400)["critical_total"]
            finally:
                dconn.close()
        # Today's book (on-book settled trades placed since UTC midnight).
        day_start = now - now % 86400
        today = db.execute(
            """SELECT COUNT(*) n, COALESCE(SUM(pnl_cents),0) pnl,
                      SUM(CASE WHEN pnl_cents>0 THEN 1 ELSE 0 END) wins
               FROM trades WHERE status='settled' AND mode='paper'
               AND on_book=1 AND ts>=?""", (day_start,)).fetchone()
        return flask.jsonify({
            "now": now,
            "signal": sig,
            "today": {"trades": today["n"], "pnl_cents": today["pnl"],
                      "wins": today["wins"] or 0,
                      "halted": risk.get("halted", False),
                      "cap_cents": risk.get("max_daily_loss_cents"),
                      "used_cents": risk.get("daily_loss_cents_today")},
            "gate": {"checks": checks, "progress": gate_pct,
                     "passed": lc.gate_passed},
            "book": {"pnl_cents": paper.get("pnl_cents") or 0,
                     "settled": paper.get("settled") or 0,
                     "wins": paper.get("wins") or 0},
            "system": {"ok": sys_ok and demo_crit == 0,
                       "prod_prediction_age_s": prod["last_prediction_age_s"],
                       "prod_criticals": prod["ops"]["critical_total"],
                       "demo_criticals": demo_crit,
                       "api_errors_24h": prod["total_errors_24h"]},
        })

    @app.route("/api/config", methods=["GET"])
    def api_config_get():
        """Current UI-editable knob values from the config FILE (re-read
        every call -- the file is the source of truth, this app's own cfg
        snapshot may be stale), plus the running daemon's loaded snapshot so
        the page can flag drift (file edited, daemon not restarted yet)."""
        from .config import UI_EDITABLE, load_config
        file_cfg = load_config(app.config.get("BTC_CONFIG_PATH") or "config.toml")
        file_vals = {k: getattr(file_cfg, k) for k in UI_EDITABLE}
        raw = store.get_state(_db(), "daemon_config")
        daemon_vals = json.loads(raw) if raw else None
        stale = (daemon_vals is not None
                 and any(daemon_vals.get(k) != v for k, v in file_vals.items()))
        return flask.jsonify({
            "file": file_vals,
            "daemon": daemon_vals,
            "daemon_stale": stale,
            "types": {k: t.__name__ for k, t in UI_EDITABLE.items()},
        })

    @app.route("/api/config", methods=["POST"])
    def api_config_post():
        """Validate + write whitelisted knobs into config.toml. The daemon
        only picks changes up on restart (see /api/daemon/restart); the
        response echoes the fresh file state."""
        from .config import update_config_file
        changes = flask.request.get_json(force=True, silent=True) or {}
        if not changes:
            return flask.jsonify({"error": "no changes supplied"}), 400
        try:
            update_config_file(
                app.config.get("BTC_CONFIG_PATH") or "config.toml", changes)
        except (ValueError, OSError) as e:
            return flask.jsonify({"error": str(e)}), 400
        return api_config_get()

    @app.route("/api/daemon/restart", methods=["POST"])
    def api_daemon_restart():
        """Kill the PROD daemon process; launchd's KeepAlive restarts it with
        the current config.toml within seconds. The pattern's trailing anchor
        deliberately excludes the demo canary ('... run --config
        config-demo.toml')."""
        import subprocess
        r = subprocess.run(["pkill", "-f", "btc-edge run$"],
                           capture_output=True, timeout=10)
        return flask.jsonify({"signalled": r.returncode == 0})

    @app.route("/api/health")
    def api_health():
        """Outbound-Kalshi-call health for every daemon whose DB we can see:
        this app's own DB (prod paper daemon) plus the demo canary's DB when
        present. Hourly api_health buckets, ops_events summary, liveness."""
        now = int(now_fn())
        daemons = [_daemon_health(_db(), "prod paper daemon", cfg.env, now)]
        demo_path = cfg.demo_db_path
        if (demo_path and demo_path != cfg.db_path
                and os.path.exists(demo_path)):
            dconn = store.connect_ro(demo_path)
            try:
                daemons.append(_daemon_health(dconn, "demo ops canary", "demo", now))
            finally:
                dconn.close()
        return flask.jsonify({"now": now, "daemons": daemons})

    @app.route("/simulator")
    def simulator_page():
        """Render the Simulator page (static template; no DB access needed).

        max_contracts is passed through so the client-side simulator mirror can
        apply the same per-trade cap the server-side simulate() enforces.
        """
        return flask.render_template(
            "simulator.html", title="BTC-Edge Simulator",
            max_contracts=live_cfg().max_contracts)

    @app.route("/results")
    def results():
        """Old results page, split into /money + /model + /simulator; redirect
        bookmarks/links to its money-book successor."""
        return flask.redirect(flask.url_for("money_page"), code=302)

    @app.route("/api/signal")
    def api_signal():
        """Live signal: newest quote-loop prediction + quote, Kelly-sized both ways."""
        return flask.jsonify(_build_signal(_db(), live_cfg(), now_fn()))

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

        lc = live_cfg()
        bankroll_cents = round(float(flask.request.args.get(
            "bankroll", lc.bankroll_cents / 100)) * 100)
        kelly = flask.request.args.get("kelly", "1") not in ("0", "false", "False")
        fraction = float(flask.request.args.get("fraction", lc.kelly_fraction))
        flat_cents = round(float(flask.request.args.get(
            "flat", lc.flat_contracts)) * 100)
        fees_mode = flask.request.args.get("fees", lc.execution)

        return flask.jsonify(
            simulate(records, bankroll_cents, kelly, fraction, flat_cents, fees_mode,
                     lc.max_contracts))

    @app.route("/api/records")
    def api_records():
        """Money page records: paper_summary (money book), model_record (all
        trades incl. off-book), fill_quality, calibration, minute Brier, gate,
        risk. risk is included here (rather than a second fetch to /api/signal)
        so the money page's risk/gate footers cost one round trip -- see the
        ui-restructure-report.md deviations note."""
        db = _db()
        return flask.jsonify({
            **report.paper_summary(db, live_cfg().track_b_start_ts),  # money book: on-book settled only
            "model_record": report.model_record_summary(db),
            "fill_quality": report.fill_quality(db),
            "calibration": report.paper_calibration(db),
            "minute_brier": report.minute_brier(db),  # None when no settled trades
            "gate": {"passed": cfg.gate_passed, "mode": cfg.mode, "env": cfg.env},
            "risk": _risk_status(db, live_cfg(), now_fn()),
            # Open live (real-money) orders across ALL envs, each row tagged with
            # its own "env" -- NOT filtered to cfg.env -- so the money page can
            # show a demo daemon's resting orders alongside a prod one if both
            # ever share this DB (see task-7 brief: "gains live_orders ... with
            # env").
            "live_orders": [dict(r) for r in store.open_live_orders(db)],
        })

    @app.route("/api/trades")
    def api_trades():
        """Recent individual trades, newest first, with book/mode context so
        the UI can show paper (off-book) vs simulated-money (on-book) vs live
        rows distinctly.

        ?book=on|off|all (default all) filters on trades.on_book; any other
        value is treated as "all" (no filter)."""
        limit = min(int(flask.request.args.get("limit", 100)), 500)
        book = flask.request.args.get("book", "all")
        where = {"on": "WHERE t.on_book=1", "off": "WHERE t.on_book=0"}.get(book, "")
        rows = _db().execute(
            f"""SELECT t.id, t.ts, t.ticker, t.mode, t.side, t.contracts,
                      t.price_cents, t.fee_cents, t.status, t.result,
                      t.pnl_cents, t.on_book, p.p_up, p.decided
               FROM trades t LEFT JOIN predictions p ON p.id = t.prediction_id
               {where}
               ORDER BY t.id DESC LIMIT ?""", (limit,)).fetchall()
        return flask.jsonify({"mode": cfg.mode,
                              "trades": [dict(r) for r in rows]})

    @app.route("/api/model")
    def api_model():
        """Model page records: model_record (all books), minute Brier,
        calibration, fill_quality, recent prediction/heartbeat rows, and the
        live p-hat trace for the current ticker's current interval."""
        db = _db()
        return flask.jsonify({
            "model_record": report.model_record_summary(db),
            "minute_brier": report.minute_brier(db),
            "calibration": report.paper_calibration(db),
            "fill_quality": report.fill_quality(db),
            "recent": _recent_predictions(db),
            "current_interval": _current_interval(db),
        })

    @app.route("/api/stream")
    def api_stream():
        """SSE notify channel: emits an `update` event whenever the newest
        predictions row or quotes row changes, else a keepalive comment, every
        2s. NOTIFY only -- clients re-fetch their own JSON endpoints on
        `update` rather than being pushed a payload here, so sizing params stay
        server-computed with one source of truth (see the design note in the
        UI restructure brief).

        Uses its own store.connect_ro (not flask.g/_db()) because this
        connection must outlive the request-scoped teardown_appcontext hook
        for as long as the generator is being consumed by the client; it is
        closed explicitly in the generator's `finally`.

        ?once=1 is a test hook: emit exactly one `update` event for the
        current state and return, instead of looping forever every 2s.
        """
        once = flask.request.args.get("once") == "1"

        def _state(conn):
            row = conn.execute(
                "SELECT (SELECT MAX(id) FROM predictions) AS pred_id, "
                "(SELECT MAX(ts) FROM quotes) AS quote_ts").fetchone()
            return row["pred_id"], row["quote_ts"]

        def gen():
            conn = store.connect_ro(cfg.db_path)
            try:
                _unset = object()
                last = (_unset, _unset)
                while True:
                    state = _state(conn)
                    if once or state != last:
                        last = state
                        pred_id, _quote_ts = state
                        yield ("event: update\n"
                              f"data: {json.dumps({'pred_id': pred_id})}\n\n")
                    else:
                        yield ": keepalive\n\n"
                    if once:
                        return
                    time.sleep(2)
            finally:
                conn.close()

        return flask.Response(gen(), mimetype="text/event-stream",
                              headers={"Cache-Control": "no-cache"})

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


def _recent_predictions(db, limit=40) -> list:
    """Last `limit` prediction/heartbeat rows, newest first, for the Model
    page's recent-views table."""
    rows = db.execute(
        """SELECT id, created_ts, mark_ts, ticker, p_up, decided, reason, model_version
           FROM predictions ORDER BY id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(r) for r in rows]


def _current_interval(db) -> dict:
    """Live p-hat trace for the Model page's chart: the newest prediction
    row's ticker, and every row for that ticker sharing its newest mark_ts
    (i.e. the current one-minute heartbeat bucket), ascending by created_ts."""
    newest = db.execute(
        "SELECT ticker FROM predictions ORDER BY id DESC LIMIT 1").fetchone()
    if newest is None:
        return {"ticker": None, "points": []}
    ticker = newest["ticker"]
    mark_ts = db.execute(
        "SELECT MAX(mark_ts) m FROM predictions WHERE ticker=?", (ticker,)).fetchone()["m"]
    rows = db.execute(
        """SELECT created_ts, p_up FROM predictions
           WHERE ticker=? AND mark_ts=? ORDER BY created_ts ASC""",
        (ticker, mark_ts)).fetchall()
    return {"ticker": ticker, "points": [[r["created_ts"], r["p_up"]] for r in rows]}


def _daemon_health(db, label: str, env: str, now: int) -> dict:
    """One daemon's health block: 24h per-endpoint API stats, hour-by-hour
    call/error timeline, ops anomaly summary, and liveness ages."""
    day_ago = now - 86400
    endpoints = []
    for e in store.api_health_summary(db, env, day_ago):
        calls = e["calls"] or 0
        endpoints.append({
            "endpoint": e["endpoint"], "calls": calls,
            "errors": e["errors"], "err_429": e["err_429"],
            "err_5xx": e["err_5xx"],
            "error_rate": e["errors"] / calls if calls else None,
            "avg_ms": e["total_latency_ms"] / calls if calls else None,
            "max_ms": e["max_latency_ms"],
            "last_ok_age_s": now - e["last_ok_ts"] if e["last_ok_ts"] else None,
            "last_err_age_s": now - e["last_err_ts"] if e["last_err_ts"] else None,
        })
    hourly = store.api_health_hourly(db, env, day_ago)
    last_pred = db.execute(
        "SELECT MAX(created_ts) m FROM predictions").fetchone()["m"]
    last_candle = db.execute(
        "SELECT MAX(ts) m FROM candles WHERE source='coinbase'").fetchone()["m"]
    return {
        "label": label, "env": env,
        "endpoints": endpoints,
        "hourly": hourly,
        "ops": ops.summary(db, day_ago),
        "last_prediction_age_s": now - last_pred if last_pred else None,
        "last_candle_age_s": now - last_candle if last_candle else None,
        "total_calls_24h": sum(e["calls"] for e in endpoints),
        "total_errors_24h": sum(e["errors"] for e in endpoints),
    }


def _risk_status(db, cfg, now) -> dict:
    """Configured risk caps vs today's ON-BOOK settled paper P&L (UTC day).

    Delegates to broker.risk_state_from_db -- the same function the daemon's
    scheduler uses to decide on_book placement -- so this can't drift from
    the daemon's actual halt condition the way a hand-rolled daily-loss-only
    check did (that version reported `halted: false` through a ~28h
    consecutive-loss freeze on 2026-07-14/15 because it never checked
    consecutive_losses at all). `halted` here means the money book is
    frozen; `off_book_trades_today` shows the testing that continued.
    """
    day_start = now - (now % 86400)
    risk = broker.risk_state_from_db(db, day_start, cfg.killswitch_path, mode=cfg.mode)
    off_book = db.execute(
        "SELECT COUNT(*) c FROM trades WHERE on_book=0 AND ts>=?",
        (day_start,)).fetchone()["c"]
    return {"max_daily_loss_cents": cfg.max_daily_loss_cents,
            "daily_loss_cents_today": risk.daily_loss_cents,
            "max_consecutive_losses": cfg.max_consecutive_losses,
            "consecutive_losses": risk.consecutive_losses,
            "halted": (risk.daily_loss_cents <= -cfg.max_daily_loss_cents
                      or risk.consecutive_losses >= cfg.max_consecutive_losses),
            "off_book_trades_today": off_book,
            "mode": cfg.mode}


def _build_signal(db, cfg, now) -> dict:
    risk = _risk_status(db, cfg, now)
    gate = {"passed": cfg.gate_passed, "mode": cfg.mode, "env": cfg.env}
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
