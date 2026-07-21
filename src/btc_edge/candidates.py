"""Spec 2: candidate model generation -- train harness-compatible model
variants to a shared cutoff, replay them head-to-head vs the incumbent on an
identical OOS window, and append survivors to challengers.toml.

Candidates are always subsets of the V2 feature vector, so every survivor
plugs into the Spec 1 harness with zero scheduler/daemon changes."""
import dataclasses
import itertools
import json
import os
import re
import tomllib

from . import dataset_v2
from . import features as features_mod

_SLUG = re.compile(r"^[a-zA-Z0-9.-]+$")
HYPERPARAM_KEYS = {"n_estimators", "max_depth", "learning_rate",
                   "subsample", "colsample_bytree"}
_NON_PARAM_KEYS = {"name", "name_prefix", "axes", "train_days", "val_days",
                   "features", "shrink", "shrink_scale"}
_ABBREV = {"max_depth": "md", "learning_rate": "lr", "n_estimators": "ne",
           "subsample": "ss", "colsample_bytree": "cb", "train_days": "td",
           "val_days": "vd", "features": "f", "shrink": "sh",
           "shrink_scale": "sc"}
FEATURE_PRESETS = {
    "v2": list(dataset_v2.V2_FEATURE_NAMES),
    "prices": list(features_mod.FEATURE_NAMES),
}


@dataclasses.dataclass(frozen=True)
class Candidate:
    name: str
    params: dict
    train_days: int
    features: str
    shrink: bool
    # Walk-forward validation-window length passed to model.train. Exposed
    # because shrink fitting needs >=2 folds' OOF rows: on this series' short
    # history the default 30d window can't produce them (train-shrunk's recipe
    # uses 7d for the same reason).
    val_days: int = 30
    # Deviation-scale ("shrink strength") stored in the fitted map's `scale`
    # key -- apply_map multiplies the deviation by it everywhere (replay AND
    # the live harness). The incumbent's own 0.75 came from the edge-lab
    # sweep of exactly this dial. 1.0 = the raw fit.
    shrink_scale: float = 1.0


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _split_keys(flat: dict) -> tuple[dict, int, int, str, bool]:
    """Split a flat candidate key set into (hyperparams, train_days, val_days,
    features, shrink), validating every key and value."""
    params = {}
    for k, v in flat.items():
        if k in _NON_PARAM_KEYS:
            continue
        if k not in HYPERPARAM_KEYS:
            raise ValueError(f"candidates.toml: unknown key {k!r} "
                             f"(hyperparams allowed: {sorted(HYPERPARAM_KEYS)})")
        params[k] = v
    features = flat.get("features", "v2")
    if features not in FEATURE_PRESETS:
        raise ValueError(f"candidates.toml: unknown features preset {features!r} "
                         f"(allowed: {sorted(FEATURE_PRESETS)})")
    shrink = bool(flat.get("shrink", False))
    if shrink and "market_mid" not in FEATURE_PRESETS[features]:
        raise ValueError(f"candidates.toml: shrink=true requires a preset with "
                         f"market_mid (preset {features!r} lacks it)")
    val_days = int(flat.get("val_days", 30))
    if val_days <= 0:
        raise ValueError("candidates.toml: val_days must be positive")
    shrink_scale = float(flat.get("shrink_scale", 1.0))
    if shrink_scale <= 0:
        raise ValueError("candidates.toml: shrink_scale must be positive")
    if shrink_scale != 1.0 and not shrink:
        raise ValueError("candidates.toml: shrink_scale requires shrink = true")
    return (params, int(flat.get("train_days", 540)), val_days, features,
            shrink, shrink_scale)


def _expand_grid(block: dict) -> list[Candidate]:
    prefix = block.get("name_prefix", "cand")
    axes = block.get("axes", {})
    if not axes:
        raise ValueError(f"candidates.toml: grid {prefix!r} has no axes")
    keys = list(axes)
    for k in keys:
        if not axes[k]:
            raise ValueError(f"candidates.toml: grid axis {k} is empty")
    out = []
    for combo in itertools.product(*(axes[k] for k in keys)):
        flat = dict(zip(keys, combo))
        suffix = "-".join(f"{_ABBREV.get(k, k)}{_fmt(v)}" for k, v in flat.items())
        params, train_days, val_days, features, shrink, shrink_scale = _split_keys(flat)
        out.append(Candidate(name=f"{prefix}-{suffix}", params=params,
                             train_days=train_days, val_days=val_days,
                             features=features, shrink=shrink,
                             shrink_scale=shrink_scale))
    return out


def load_candidates(path: str) -> tuple[dict, list[Candidate]]:
    if not os.path.exists(path):
        return {"eval_days": 21}, []
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    settings = {"eval_days": int(raw.get("candidates", {}).get("eval_days", 21))}
    if settings["eval_days"] <= 0:
        raise ValueError("candidates.toml: eval_days must be positive")
    out: list[Candidate] = []
    for block in raw.get("grid", []):
        out.extend(_expand_grid(block))
    for block in raw.get("candidate", []):
        params, train_days, val_days, features, shrink, shrink_scale = _split_keys(block)
        out.append(Candidate(name=block["name"], params=params,
                             train_days=train_days, val_days=val_days,
                             features=features, shrink=shrink,
                             shrink_scale=shrink_scale))
    seen = set()
    for c in out:
        if not _SLUG.match(c.name):
            raise ValueError(f"candidates.toml: {c.name!r} is not a safe slug "
                             f"{_SLUG.pattern!r}")
        if c.name in seen:
            raise ValueError(f"candidates.toml: duplicate candidate name {c.name!r}")
        seen.add(c.name)
    return settings, out


from . import model as model_mod
from . import shrink as shrink_mod

BATCH_FILE = "batch.json"
RESULTS_FILE = "results.json"


def _refuse_holdout(path: str) -> None:
    holdout = os.path.abspath("models/holdout")
    p = os.path.abspath(path)
    if p == holdout or p.startswith(holdout + os.sep):
        raise ValueError(
            "refusing to write into models/holdout (pinned evaluation artifacts)")


def _default_dataset(conn, stats, cutoff):
    return dataset_v2.build_v2(conn, stats, max_close_ts=int(cutoff))


def _fit_candidate_shrink(X_full, y, oof: dict, cutoff: int, out_dir: str,
                          scale: float = 1.0) -> bool:
    """Fit deviation shrinkage from the candidate's own OOF predictions
    (train-shrunk recipe). `scale` is stored in the artifact's `scale` key,
    which apply_map multiplies into the deviation everywhere (replay and the
    live harness alike). Returns False (fit skipped) when OOF is too thin --
    the model itself remains valid, just unshrunk."""
    idx = oof.get("idx")
    if idx is None or len(idx) < 1000:
        return False
    mid_col = dataset_v2.V2_FEATURE_NAMES.index("market_mid")
    mid = X_full[idx, mid_col]
    d = oof["p_cal"] - mid
    resid = y[idx] - mid
    art = shrink_mod.fit_deviation_map(d, resid, n_oof=len(d), pin_ts=int(cutoff))
    art["scale"] = float(scale)
    shrink_mod.save_map(art, out_dir)
    return True


def train_stage(conn, settings: dict, cands: list, *, now_ts: int, stats=None,
                candidates_root: str = "models/candidates",
                dataset_fn=None, train_fn=None, retrain: bool = False) -> dict:
    """Train every candidate to the SHARED cutoff = now - eval_days. The full
    V2 dataset is built once and column-subset per candidate; batch.json
    records the cutoff so eval replays the exact same window later."""
    _refuse_holdout(candidates_root)
    cutoff = int(now_ts - settings["eval_days"] * 86400)
    os.makedirs(candidates_root, exist_ok=True)
    batch_path = os.path.join(candidates_root, BATCH_FILE)
    fd, tmp = tempfile.mkstemp(suffix=".json", dir=candidates_root)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump({"cutoff": cutoff, "eval_days": settings["eval_days"],
                       "candidates": [c.name for c in cands],
                       "created_ts": int(now_ts)}, f)
    except Exception:
        os.unlink(tmp)
        raise
    os.replace(tmp, batch_path)
    X, y, ts, _meta = (dataset_fn or _default_dataset)(conn, stats, cutoff)
    train = train_fn or model_mod.train
    out = {"cutoff": cutoff, "trained": [], "skipped": [], "shrink_skipped": []}
    for c in cands:
        out_dir = os.path.join(candidates_root, c.name)
        _refuse_holdout(out_dir)
        if os.path.exists(os.path.join(out_dir, "model.json")) and not retrain:
            out["skipped"].append(c.name)
            continue
        if retrain:
            # Unconditional on c.shrink: a shrink=true candidate retrained
            # into a thin-OOF situation trains a NEW model but must not keep
            # the OLD shrink.json (fit against the previous model) as a
            # silent stale artifact. _fit_candidate_shrink re-creates it only
            # when the fresh fit succeeds.
            leftover = os.path.join(out_dir, "shrink.json")
            if os.path.exists(leftover):
                os.unlink(leftover)
        names = FEATURE_PRESETS[c.features]
        idx = [dataset_v2.V2_FEATURE_NAMES.index(n) for n in names]
        oof: dict | None = {} if c.shrink else None
        train(X[:, idx], y, ts, out_dir, feature_names=names,
              train_days=c.train_days, val_days=c.val_days,
              oof_out=oof, params=c.params)
        if c.shrink and not _fit_candidate_shrink(X, y, oof, cutoff, out_dir,
                                                  scale=c.shrink_scale):
            out["shrink_skipped"].append(c.name)
        out["trained"].append(c.name)
    return out


def passes_bar(cand: dict, incumbent: dict) -> bool:
    """Head-to-head bar (user decision 2026-07-20): beat the incumbent's replay
    P&L on the identical window, be positive, and beat the market's Brier on
    the traded subset. n_traded == 0 or missing Briers fail."""
    return bool(cand.get("n_traded", 0) > 0
                and cand.get("brier_traded_model") is not None
                and cand.get("brier_traded_price") is not None
                and cand["pnl_cents"] > incumbent["pnl_cents"]
                and cand["pnl_cents"] > 0
                and cand["brier_traded_model"] < cand["brier_traded_price"])


def _replay_metrics(r) -> dict:
    return {"pnl_cents": r.pnl_cents, "trades": r.trades, "wins": r.wins,
            "n_traded": r.n_traded, "orders_placed": r.orders_placed,
            "orders_filled": r.orders_filled,
            "brier_traded_model": r.brier_traded_model,
            "brier_traded_price": r.brier_traded_price,
            "first_close_ts": r.first_close_ts, "last_close_ts": r.last_close_ts,
            "fill_mode": r.fill_mode}


def eval_stage(conn, cfg, *, stats=None, candidates_root: str = "models/candidates",
               replay_fn=None, load_fn=None) -> dict:
    """Replay incumbent + every trained candidate on the identical window
    [cutoff+horizon, latest settled close], prints fills, incumbent knobs.
    The incumbent failing aborts (no baseline -> no bar); a candidate failing
    is recorded loudly and skipped.

    Candidates train to `cutoff`, so their replay boundary (inside
    run_maker_replay: max(train_end_ts+horizon, min_close_ts)) equals
    min_close exactly. But if the incumbent was retrained more recently than
    `cutoff`, its own train_end_ts pushes its boundary PAST min_close, giving
    it a strictly shorter (and different) window than every candidate --
    pnl_cents is a sum over markets, so a shorter incumbent window is not a
    fair head-to-head. When that happens, raise min_close to the incumbent's
    boundary for every replay so the window is identical for all models."""
    batch_path = os.path.join(candidates_root, BATCH_FILE)
    if not os.path.exists(batch_path):
        raise ValueError("no batch.json -- run `btc-edge candidates train` first")
    with open(batch_path) as f:
        batch = json.load(f)
    min_close = int(batch["cutoff"]) + cfg.horizon_minutes * 60
    max_close = conn.execute(
        "SELECT MAX(close_ts) m FROM kalshi_markets WHERE result IN ('yes','no')"
    ).fetchone()["m"]
    load = load_fn or model_mod.load
    inc_model = load(cfg.models_v2_dir)
    inc_train_end = getattr(inc_model, "train_end_ts", 0)
    raised_for_incumbent = False
    inc_boundary = inc_train_end + cfg.horizon_minutes * 60
    if inc_boundary > min_close:
        min_close = inc_boundary
        raised_for_incumbent = True
    if replay_fn is None:
        from . import replay_v2
        def replay_fn(m):
            return replay_v2.run_maker_replay(conn, m, stats, cfg,
                                              min_close_ts=min_close,
                                              max_close_ts=max_close)
    incumbent = _replay_metrics(replay_fn(inc_model))
    results = {"window": {"min_close_ts": min_close, "max_close_ts": max_close,
                          "cutoff": int(batch["cutoff"]),
                          "raised_for_incumbent": raised_for_incumbent},
               "incumbent": incumbent, "candidates": {}}
    for name in batch["candidates"]:
        cdir = os.path.join(candidates_root, name)
        try:
            met = _replay_metrics(replay_fn(load(cdir)))
            met["passes_bar"] = passes_bar(met, incumbent)
        except Exception as e:
            met = {"error": f"{type(e).__name__}: {e}", "passes_bar": False}
        results["candidates"][name] = met
    with open(os.path.join(candidates_root, RESULTS_FILE), "w") as f:
        json.dump(results, f, indent=2)
    return results


def render_eval(results: dict) -> str:
    def row(name, m):
        if "error" in m:
            return f"  {name:<28} ERROR: {m['error']}"
        def b(x):
            return "-" if x is None else f"{x:.4f}"
        bar = "PASS" if m.get("passes_bar") else ("base" if name == "incumbent" else "no")
        return (f"  {name:<28} {m['pnl_cents'] / 100:>+9.2f} {m['n_traded']:>5} "
                f"{b(m['brier_traded_model']):>8} {b(m['brier_traded_price']):>8} {bar:>5}")
    lines = ["  model                          net P&L  traded  brier_m  brier_p   bar",
             row("incumbent", results["incumbent"])]
    ranked = sorted(results["candidates"].items(),
                    key=lambda kv: kv[1].get("pnl_cents", float("-inf")), reverse=True)
    lines += [row(n, m) for n, m in ranked]
    return "\n".join(lines)


import tempfile


def read_results(candidates_root: str = "models/candidates") -> dict:
    path = os.path.join(candidates_root, RESULTS_FILE)
    if not os.path.exists(path):
        raise ValueError("no results.json -- run `btc-edge candidates eval` first")
    with open(path) as f:
        return json.load(f)


def register_stage(results: dict, base_cfg, *,
                   challengers_path: str = "challengers.toml",
                   candidates_root: str = "models/candidates") -> list[str]:
    """Append one knob-less [[challenger]] block per bar-passing candidate
    (incumbent policy -- user decision 2026-07-20). Idempotent by name.
    Atomic: the appended file is validated by load_challengers on a temp copy
    BEFORE replacing the original, so register can never leave a
    challengers.toml the daemon would refuse to load."""
    from . import challengers as challengers_mod
    survivors = sorted(n for n, m in results["candidates"].items()
                       if m.get("passes_bar"))
    existing = {c.name for c in
                challengers_mod.load_challengers(challengers_path, base_cfg)}
    to_add = [n for n in survivors if n not in existing]
    if not to_add:
        return []
    text = ""
    if os.path.exists(challengers_path):
        with open(challengers_path) as f:
            text = f.read()
    for n in to_add:
        text += (f'\n[[challenger]]\nname = "{n}"\nmodel_group = "{n}"\n'
                 f'models_dir = "{candidates_root}/{n}"\n')
    fd, tmp = tempfile.mkstemp(suffix=".toml",
                               dir=os.path.dirname(challengers_path) or ".")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
        challengers_mod.load_challengers(tmp, base_cfg)  # raises on invalid
    except Exception:
        os.unlink(tmp)
        raise
    os.replace(tmp, challengers_path)
    return to_add
