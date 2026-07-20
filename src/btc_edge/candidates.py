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
_NON_PARAM_KEYS = {"name", "name_prefix", "axes", "train_days", "features", "shrink"}
_ABBREV = {"max_depth": "md", "learning_rate": "lr", "n_estimators": "ne",
           "subsample": "ss", "colsample_bytree": "cb", "train_days": "td",
           "features": "f", "shrink": "sh"}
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


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "T" if v else "F"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _split_keys(flat: dict) -> tuple[dict, int, str, bool]:
    """Split a flat candidate key set into (hyperparams, train_days, features,
    shrink), validating every key and value."""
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
    return params, int(flat.get("train_days", 540)), features, shrink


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
        params, train_days, features, shrink = _split_keys(flat)
        out.append(Candidate(name=f"{prefix}-{suffix}", params=params,
                             train_days=train_days, features=features, shrink=shrink))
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
        params, train_days, features, shrink = _split_keys(block)
        out.append(Candidate(name=block["name"], params=params,
                             train_days=train_days, features=features, shrink=shrink))
    seen = set()
    for c in out:
        if not _SLUG.match(c.name):
            raise ValueError(f"candidates.toml: {c.name!r} is not a safe slug "
                             f"{_SLUG.pattern!r}")
        if c.name in seen:
            raise ValueError(f"candidates.toml: duplicate candidate name {c.name!r}")
        seen.add(c.name)
    return settings, out
