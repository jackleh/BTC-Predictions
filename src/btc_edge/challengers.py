import dataclasses
import itertools
import json
import os
import re
import time
import tomllib

from .config import Config

_SLUG = re.compile(r"^[a-zA-Z0-9.-]+$")
_FIELD_TYPES = {f.name: f.type for f in dataclasses.fields(Config)}


@dataclasses.dataclass(frozen=True)
class Challenger:
    name: str
    model_group: str
    models_dir: str
    cfg: Config
    enabled: bool
    knobs: dict = dataclasses.field(default_factory=dict)  # raw overrides only


def _check_knob(key, value):
    if key not in _FIELD_TYPES:
        raise ValueError(f"challengers.toml: unknown knob {key!r} (not a Config field)")
    # bool must be matched first: bool is a subclass of int
    field = _FIELD_TYPES[key]
    if field in ("bool", bool):
        if not isinstance(value, bool):
            raise ValueError(f"challengers.toml: knob {key} must be a bool")
    elif field in ("int", int):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"challengers.toml: knob {key} must be an int")
    elif field in ("float", float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"challengers.toml: knob {key} must be a number")
    else:  # str
        if not isinstance(value, str):
            raise ValueError(f"challengers.toml: knob {key} must be a string")


def _effective_cfg(base_cfg: Config, knobs: dict) -> Config:
    for k, v in knobs.items():
        _check_knob(k, v)
    return dataclasses.replace(base_cfg, **knobs)


def _abbrev(key: str, value) -> str:
    parts = key.split("_")
    # Take all parts except the last one (e.g., "maker_margin_cents" -> "mm", "kelly_sizing" -> "k")
    initials = "".join(part[0] for part in parts[:-1]) if len(parts) > 1 else parts[0][0]
    if isinstance(value, bool):
        return f"{initials}{'T' if value else 'F'}"
    return f"{initials}{value}"


def _expand_grid(block: dict, base_cfg: Config) -> list[Challenger]:
    group = block["model_group"]
    models_dir = block["models_dir"]
    enabled = bool(block.get("enabled", True))
    axes = block.get("axes", {})
    if not axes:
        raise ValueError(f"challengers.toml: grid {group!r} has no axes")
    keys = list(axes)
    for k in keys:
        if not axes[k]:
            raise ValueError(f"challengers.toml: grid {group!r} axis {k} is empty")
    out = []
    for combo in itertools.product(*(axes[k] for k in keys)):
        knobs = dict(zip(keys, combo))
        suffix = "-".join(_abbrev(k, v) for k, v in knobs.items())
        name = f"{group}-{suffix}"
        out.append(Challenger(name=name, model_group=group, models_dir=models_dir,
                              cfg=_effective_cfg(base_cfg, knobs), enabled=enabled,
                              knobs=knobs))
    return out


def load_challengers(path: str, base_cfg: Config) -> list[Challenger]:
    if not os.path.exists(path):
        return []
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    out: list[Challenger] = []
    for block in raw.get("grid", []):
        out.extend(_expand_grid(block, base_cfg))
    for block in raw.get("challenger", []):
        name = block["name"]
        knobs = block.get("knobs", {})
        out.append(Challenger(
            name=name,
            model_group=block.get("model_group", name),
            models_dir=block["models_dir"],
            cfg=_effective_cfg(base_cfg, knobs),
            enabled=bool(block.get("enabled", True)),
            knobs=knobs))
    seen = set()
    for c in out:
        for slug in (c.name, c.model_group):
            if not _SLUG.match(slug):
                raise ValueError(
                    f"challengers.toml: {slug!r} is not a safe slug {_SLUG.pattern!r}")
        if c.name in seen:
            raise ValueError(f"challengers.toml: duplicate challenger name {c.name!r}")
        seen.add(c.name)
    return out


class ChallengerBook:
    """Table-bound paper book for one challenger (model_id). Every method writes
    ONLY the challenger_* tables and NEVER commits -- the per-tick caller wraps a
    whole book in one transaction (savepoint) and commits once."""

    def __init__(self, conn, model_id: str):
        self.conn = conn
        self.model_id = model_id

    def open_orders(self, ticker: str):
        return self.conn.execute(
            "SELECT * FROM challenger_orders WHERE status='open' AND model_id=? AND ticker=?",
            (self.model_id, ticker)).fetchall()

    def has_position(self, ticker: str) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM challenger_trades WHERE model_id=? AND ticker=? LIMIT 1",
            (self.model_id, ticker)).fetchone() is not None

    def has_prediction_for_mark(self, mark_ts: int) -> bool:
        return self.conn.execute(
            "SELECT 1 FROM challenger_predictions WHERE model_id=? AND mark_ts=? LIMIT 1",
            (self.model_id, mark_ts)).fetchone() is not None

    def insert_prediction(self, *, mark_ts, ticker, p_up, baseline_p, strike,
                          typical_move_bps, features_json, model_version,
                          decided, reason) -> int:
        cur = self.conn.execute(
            """INSERT INTO challenger_predictions(model_id,mark_ts,ticker,p_up,baseline_p,
               strike,typical_move_bps,features,model_version,decided,reason,created_ts)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (self.model_id, mark_ts, ticker, p_up, baseline_p, strike,
             typical_move_bps, features_json, model_version, decided, reason,
             int(time.time())))
        return cur.lastrowid

    def insert_order(self, *, prediction_id, ticker, side, price_cents,
                     contracts, placed_ts, on_book) -> int:
        cur = self.conn.execute(
            """INSERT INTO challenger_orders(model_id,prediction_id,ticker,side,
               price_cents,contracts,placed_ts,on_book)
               VALUES(?,?,?,?,?,?,?,?)""",
            (self.model_id, prediction_id, ticker, side, price_cents, contracts,
             placed_ts, on_book))
        return cur.lastrowid

    def cancel_order(self, order_id: int, ts: int) -> None:
        self.conn.execute(
            "UPDATE challenger_orders SET status='cancelled', closed_ts=? "
            "WHERE id=? AND status='open' AND model_id=?", (ts, order_id, self.model_id))

    def insert_trade(self, *, prediction_id, ticker, side, contracts,
                     price_cents, fee_cents, ts, on_book) -> int:
        cur = self.conn.execute(
            """INSERT INTO challenger_trades(model_id,prediction_id,ticker,mode,side,
               contracts,price_cents,fee_cents,ts,on_book)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (self.model_id, prediction_id, ticker, "paper", side, contracts,
             price_cents, fee_cents, ts, on_book))
        return cur.lastrowid

    def record_fill(self, order_row, add_contracts: int, ts: int, on_book: int) -> int:
        # Verify the order belongs to this model before recording the fill
        order = self.conn.execute(
            "SELECT 1 FROM challenger_orders WHERE id=? AND model_id=?",
            (order_row["id"], self.model_id)).fetchone()
        if order is None:
            return None  # Cross-model fill attempt is a no-op
        self.conn.execute(
            "UPDATE challenger_orders SET filled_contracts = MIN(filled_contracts + ?, contracts) "
            "WHERE id=? AND status='open' AND model_id=?", (add_contracts, order_row["id"], self.model_id))
        self.conn.execute(
            "UPDATE challenger_orders SET status='filled', closed_ts=? "
            "WHERE id=? AND status='open' AND filled_contracts >= contracts AND model_id=?",
            (ts, order_row["id"], self.model_id))
        return self.insert_trade(
            prediction_id=order_row["prediction_id"], ticker=order_row["ticker"],
            side=order_row["side"], contracts=add_contracts,
            price_cents=order_row["price_cents"], fee_cents=0, ts=ts, on_book=on_book)

    def mark_off_book(self, ticker: str) -> None:
        self.conn.execute(
            "UPDATE challenger_orders SET on_book=0 WHERE model_id=? AND ticker=? AND status='open'",
            (self.model_id, ticker))


import datetime as dt

from . import fills, movestats, quoter, store, toxicity
from .decision import RiskState, decide
from .fees import taker_fee_cents


def challenger_risk_state(conn, model_id: str, day_start_ts: int,
                          killswitch_path: str) -> RiskState:
    """Money-book risk state for one challenger, scoped to challenger_trades by
    model_id. Mirrors broker.risk_state_from_db (on-book, settled, >= day start)."""
    row = conn.execute(
        "SELECT COALESCE(SUM(pnl_cents),0) s FROM challenger_trades "
        "WHERE model_id=? AND status='settled' AND on_book=1 AND ts>=?",
        (model_id, day_start_ts)).fetchone()
    daily = min(0, row["s"])
    consec = 0
    for t in conn.execute(
            "SELECT pnl_cents FROM challenger_trades WHERE model_id=? AND status='settled' "
            "AND on_book=1 AND ts>=? ORDER BY id DESC LIMIT 20", (model_id, day_start_ts)):
        if t["pnl_cents"] < 0:
            consec += 1
        else:
            break
    return RiskState(daily_loss_cents=daily, consecutive_losses=consec,
                     killswitch=os.path.exists(killswitch_path))


def _utc_midnight(ts: int) -> int:
    d = dt.datetime.fromtimestamp(ts, dt.UTC)
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.UTC).timestamp())


def _apply_book_fills(book: ChallengerBook, ticker: str, prints: list, now_ts: int) -> None:
    open_orders = book.open_orders(ticker)
    skip = set()
    for order in open_orders:
        if order["id"] in skip:
            continue
        resting = quoter.RestingOrder(order["id"], order["ticker"], order["side"],
                                      order["price_cents"], order["contracts"])
        newly = fills.print_fill(resting, [p for p in prints if p["ts"] > order["placed_ts"]],
                                 order["filled_contracts"])
        if newly > 0:
            book.record_fill(order, newly, now_ts, on_book=order["on_book"])
            for sib in open_orders:
                if sib["side"] != order["side"] and sib["id"] not in skip:
                    book.cancel_order(sib["id"], now_ts)
                    skip.add(sib["id"])


def run_maker_book(book: ChallengerBook, *, p_up, feats, strike, baseline, typical,
                   model_version, cfg, market, mark_ts, t0, quote, prints, now_ts,
                   killswitch_path, tox_raw=None) -> None:
    """One challenger maker tick. Mirrors quote_iteration's PAPER branch against
    this book's challenger_* tables. Records a prediction row only on a decision
    event or the first evaluation of the mark (no per-tick heartbeat)."""
    ticker = market["ticker"]
    features_json = json.dumps(feats)

    def record_view(reason: str, decided: str = "skip") -> int:
        return book.insert_prediction(mark_ts=t0, ticker=ticker, p_up=p_up,
            baseline_p=baseline, strike=strike, typical_move_bps=typical,
            features_json=features_json, model_version=model_version,
            decided=decided, reason=reason)

    # 1. fills from shared prints
    _apply_book_fills(book, ticker, prints, now_ts)

    # 2. risk / halts
    risk = challenger_risk_state(book.conn, book.model_id, _utc_midnight(now_ts),
                                 killswitch_path)
    money_halted = (risk.daily_loss_cents <= -cfg.max_daily_loss_cents
                    or risk.consecutive_losses >= cfg.max_consecutive_losses)
    if risk.killswitch:
        for o in book.open_orders(ticker):
            book.cancel_order(o["id"], now_ts)
        return
    if money_halted:
        book.mark_off_book(ticker)
    on_book = 0 if money_halted else 1

    # 3. one calibration sample per interval per book (before any early return)
    first_eval = not book.has_prediction_for_mark(t0)

    # 4. position gate
    if book.has_position(ticker):
        for o in book.open_orders(ticker):
            book.cancel_order(o["id"], now_ts)
        record_view("position_held")
        return

    # 5. quote-start gate
    if (t0 - mark_ts) // 60 < cfg.quote_start_minute:
        if first_eval:
            record_view("pre_quote_start")
        return

    # 6. taker fallback (paper parity): a taker-worthy edge takes at the quote
    d = decide(p_up, quote, cfg, RiskState() if money_halted else risk)
    if d.action != "skip":
        pid = record_view("taker_fallback", decided=d.action)
        side = "yes" if d.action == "buy_yes" else "no"
        fee = taker_fee_cents(d.contracts, d.price_cents)
        book.insert_trade(prediction_id=pid, ticker=ticker, side=side,
            contracts=d.contracts, price_cents=d.price_cents, fee_cents=fee,
            ts=now_ts, on_book=on_book)
        for o in book.open_orders(ticker):
            book.cancel_order(o["id"], now_ts)
        return

    # 7. maker: diff desired resting orders against this book's open orders
    open_orders = [quoter.RestingOrder(o["id"], o["ticker"], o["side"],
                                       o["price_cents"], o["contracts"])
                   for o in book.open_orders(ticker)]
    acts = quoter.desired_orders(p_up, quote, open_orders, False, cfg)
    acts, tox_suppressed, tox_cancelled = toxicity.filter_acts(
        acts, open_orders, toxicity.toxic_sides(tox_raw, cfg))
    placed = False
    for act in acts:
        if act.op == "cancel":
            book.cancel_order(act.order_id, now_ts)
        elif act.op == "place":
            placed = True
            pid = record_view("", decided=f"rest_{act.side}")
            book.insert_order(prediction_id=pid, ticker=ticker, side=act.side,
                price_cents=act.price_cents, contracts=act.contracts,
                placed_ts=now_ts, on_book=on_book)
    if not placed:
        if tox_cancelled or (tox_suppressed and first_eval):
            record_view("toxicity_pull")  # decision event, not a heartbeat
        elif first_eval:
            record_view("eval")


def cleanup_book_window_end(book: ChallengerBook, *, market, prints, now_ts) -> None:
    """End-of-window: one last fill-sim, then cancel every still-open order."""
    ticker = market["ticker"]
    if not book.open_orders(ticker):
        return
    _apply_book_fills(book, ticker, prints, now_ts)
    for o in book.open_orders(ticker):
        book.cancel_order(o["id"], now_ts)


def register_challengers(conn, challengers: list) -> None:
    now = int(time.time())
    for c in challengers:
        conn.execute(
            """INSERT INTO challenger_models(model_id,model_group,models_dir,knobs_json,
               enabled,created_ts) VALUES(?,?,?,?,?,?)
               ON CONFLICT(model_id) DO UPDATE SET
                 model_group=excluded.model_group, models_dir=excluded.models_dir,
                 knobs_json=excluded.knobs_json, enabled=excluded.enabled""",
            (c.name, c.model_group, c.models_dir, json.dumps(c.knobs),
             1 if c.enabled else 0, now))
    conn.commit()


def settle_challenger_trades(conn, get_result) -> list:
    """Settle open challenger_trades using the shared per-ticker result lookup
    (same win/PnL arithmetic as broker.reconcile). Returns (model_id, trade_id,
    pnl_cents) for each newly settled trade."""
    settled = []
    rows = conn.execute("SELECT * FROM challenger_trades WHERE status='open'").fetchall()
    for t in rows:
        result = get_result(t["ticker"])
        if result not in ("yes", "no"):
            continue
        cost = t["contracts"] * t["price_cents"] + t["fee_cents"]
        won = (t["side"] == result)
        pnl = t["contracts"] * 100 - cost if won else -cost
        conn.execute(
            "UPDATE challenger_trades SET status='settled', result=?, pnl_cents=? WHERE id=?",
            (result, pnl, t["id"]))
        settled.append((t["model_id"], t["id"], pnl))
    conn.commit()
    return settled
