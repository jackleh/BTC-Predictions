"""Operational anomaly recording for the real (live/demo) order path.

The demo ops canary (spec 2026-07-16) judges the order-path plumbing by the
absence of these events -- there is deliberately no P&L anywhere in here.
record() must never raise: it runs inside exception-hardened engine paths
whose guarantees ("an API failure is logged and never propagates") must
survive the instrumentation that observes them.
"""
import datetime as dt
import logging
import time

from . import notify, store

log = logging.getLogger("btc_edge")

# Critical kinds push-notify (throttled); the rest are counted for the report.
CRITICAL = {"order_rejected", "cancel_failed", "unreconciled_fill",
            "order_lost", "stuck_order"}
KINDS = CRITICAL | {"rate_limited", "api_error", "partial_fill"}

def record(conn, env: str, kind: str, ticker: str | None = None,
           detail: str = "", now: int | None = None) -> None:
    try:
        ts = int(now if now is not None else time.time())
        conn.execute(
            "INSERT INTO ops_events(ts, env, ticker, kind, detail) VALUES(?,?,?,?,?)",
            (ts, env, ticker, kind, detail[:2000]))
        conn.commit()
        if kind in CRITICAL:
            _notify_throttled(conn, env, kind, ticker, detail, ts)
    except Exception:
        log.exception("ops.record failed (kind=%s) -- event dropped", kind)

def _notify_throttled(conn, env, kind, ticker, detail, ts) -> None:
    """At most one push per (kind, UTC hour): a broken cancel path during a
    busy interval must not turn into a hundred pushes."""
    hour = dt.datetime.fromtimestamp(ts, dt.UTC).strftime("%Y%m%d%H")
    key = f"ops_notified:{kind}:{hour}"
    if store.get_state(conn, key) is not None:
        return
    store.set_state(conn, key, "1")
    notify.notify(f"[{env}] OPS CRITICAL: {kind}",
                  f"{ticker or '-'}: {detail[:200]}")

def summary(conn, since_ts: int) -> dict:
    """Event counts by kind plus the critical rows verbatim, newest first."""
    counts = {r["kind"]: r["c"] for r in conn.execute(
        "SELECT kind, COUNT(*) c FROM ops_events WHERE ts>=? GROUP BY kind",
        (since_ts,))}
    crit_rows = [dict(r) for r in conn.execute(
        f"""SELECT ts, env, ticker, kind, detail FROM ops_events
            WHERE ts>=? AND kind IN ({",".join("?" * len(CRITICAL))})
            ORDER BY ts DESC LIMIT 50""",
        (since_ts, *sorted(CRITICAL)))]
    return {"counts": counts, "critical": crit_rows,
            "critical_total": sum(counts.get(k, 0) for k in CRITICAL)}
