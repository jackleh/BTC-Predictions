import dataclasses
import itertools
import os
import re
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
