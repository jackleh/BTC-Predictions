"""Read-only extraction of the regime-analysis populations.

Every function takes as_of_ts so results are frozen/reproducible while the
live daemon keeps appending rows. DB is opened mode=ro -- analysis must
never contend for the daemon's WAL write lock.
"""
import json
import sqlite3


def connect_ro(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def load_calibration(conn, model_version: str, as_of_ts: int) -> list[dict]:
    """One row per settled market: the FIRST prediction row (min id) the
    deployed model recorded for that ticker, scored against the outcome.
    market_mid comes from the stored features JSON (the mid the model was
    anchored to at that mark), so sq_market is the market's own Brier term."""
    rows = conn.execute(
        """SELECT p.*, m.result FROM predictions p
           JOIN kalshi_markets m ON m.ticker=p.ticker
           WHERE p.id IN (
             SELECT MIN(p2.id) FROM predictions p2
             WHERE p2.model_version=? AND p2.mark_ts < ?
               AND p2.features IS NOT NULL
             GROUP BY p2.ticker)
           AND m.result IN ('yes','no')""", (model_version, as_of_ts)).fetchall()
    out = []
    for r in rows:
        feats = json.loads(r["features"])
        mid = feats.get("market_mid")
        if mid is None or not (0.0 < mid < 1.0):
            continue
        outcome = 1.0 if r["result"] == "yes" else 0.0
        out.append({
            "ticker": r["ticker"], "mark_ts": r["mark_ts"], "p_up": r["p_up"],
            "market_mid": mid, "outcome": outcome,
            "sq_model": (r["p_up"] - outcome) ** 2,
            "sq_market": (mid - outcome) ** 2,
            "typical_move_bps": r["typical_move_bps"], **feats})
    return out


def _path(decided: str) -> str:
    return "maker" if (decided or "").startswith("rest_") else "taker"


def load_trades(conn, as_of_ts: int) -> list[dict]:
    """Settled on-book paper trades for the incumbent and every challenger,
    labeled with book and execution path."""
    out = []
    for r in conn.execute(
            """SELECT t.ticker, t.ts, t.side, t.pnl_cents, p.p_up, p.decided
               FROM trades t JOIN predictions p ON p.id=t.prediction_id
               WHERE t.status='settled' AND t.mode='paper' AND t.on_book=1
                 AND t.ts < ?""", (as_of_ts,)):
        out.append({"book": "incumbent", "path": _path(r["decided"]),
                    "ticker": r["ticker"], "ts": r["ts"], "side": r["side"],
                    "pnl_cents": r["pnl_cents"], "p_up": r["p_up"],
                    "decided": r["decided"]})
    for r in conn.execute(
            """SELECT t.model_id, t.ticker, t.ts, t.side, t.pnl_cents,
                      p.p_up, p.decided
               FROM challenger_trades t
               JOIN challenger_predictions p
                 ON p.id=t.prediction_id AND p.model_id=t.model_id
               WHERE t.status='settled' AND t.mode='paper' AND t.on_book=1
                 AND t.ts < ?""", (as_of_ts,)):
        out.append({"book": r["model_id"], "path": _path(r["decided"]),
                    "ticker": r["ticker"], "ts": r["ts"], "side": r["side"],
                    "pnl_cents": r["pnl_cents"], "p_up": r["p_up"],
                    "decided": r["decided"]})
    return out
