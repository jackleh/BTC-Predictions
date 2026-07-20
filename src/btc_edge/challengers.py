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
                raise ValueError(f"challengers.toml: {slug!r} is not a safe slug [a-z0-9.-]+")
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
