import json
import os
import shutil
import time

from . import leaderboard
from .config import UI_EDITABLE, update_config_file


def promote(conn, name: str, *, force: bool = False, config_path: str = "config.toml",
            models_root: str = "models", backups_root: str = "backups",
            now_ts: int | None = None) -> str:
    now_ts = int(time.time()) if now_ts is None else now_ts
    row = conn.execute(
        "SELECT * FROM challenger_models WHERE model_id=?", (name,)).fetchone()
    if row is None:
        raise ValueError(f"unknown challenger {name!r}")

    s = leaderboard.summarize(conn, pred_table="challenger_predictions",
        trade_table="challenger_trades", order_table="challenger_orders", model_id=name)
    if not force and not leaderboard.gate_flag(s):
        raise ValueError(
            f"{name} has not cleared the gate bar "
            f"(settled={s['settled']}, days={s['days']:.1f}, pnl={s['pnl_cents']/100:+.2f}); "
            f"use force=True to override")

    # 1. back up (reversible)
    backup = os.path.join(backups_root, f"promote-{now_ts}")
    os.makedirs(backup, exist_ok=True)
    v2_slot = os.path.join(models_root, "v2")
    if os.path.isdir(v2_slot):
        shutil.copytree(v2_slot, os.path.join(backup, "v2"))
    if os.path.exists(config_path):
        shutil.copy2(config_path, os.path.join(backup, os.path.basename(config_path)))

    # 2. swap the model bundle into the maker slot
    lines = [f"promoting {name!r} to the incumbent maker slot",
             f"backed up models/v2 + {os.path.basename(config_path)} -> {backup}"]
    src = row["models_dir"]
    if os.path.abspath(src) != os.path.abspath(v2_slot):
        shutil.rmtree(v2_slot, ignore_errors=True)
        shutil.copytree(src, v2_slot)
        lines.append(f"copied {src} -> {v2_slot}")
    else:
        lines.append(f"model bundle unchanged ({src} is the incumbent slot)")

    # 3. apply knobs: whitelisted auto, others printed for manual entry
    knobs = json.loads(row["knobs_json"])
    base = json.loads(_base_config_snapshot(config_path))
    changed = {k: v for k, v in knobs.items() if base.get(k) != v}
    auto = {k: v for k, v in changed.items() if k in UI_EDITABLE}
    if auto:
        update_config_file(config_path, auto)
        for k, v in auto.items():
            lines.append(f"config.toml: set {k} = {v}  [applied]")
    for k, v in changed.items():
        if k not in UI_EDITABLE:
            lines.append(f"MANUAL: set {k} = {v} in {config_path} yourself")
    lines.append("-> then restart the daemon")
    return "\n".join(lines)


def _base_config_snapshot(config_path: str) -> str:
    """The current effective config as JSON, for diffing which knobs actually
    change. Uses load_config so type coercion matches what the daemon runs."""
    from .config import load_config
    import dataclasses
    return json.dumps(dataclasses.asdict(load_config(config_path)))
