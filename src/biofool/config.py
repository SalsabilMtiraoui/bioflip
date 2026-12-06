"""YAML configuration: a file, optionally on top of a `base:` file, then a hardware profile, then --set overrides."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


class Config(dict):
    """A dict whose keys can also be read as attributes: cfg.encoder.model_id."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as e:
            raise AttributeError(key) from e
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value


def _merge(base: dict, other: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in other.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _load(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "base" in cfg:
        cfg = _merge(_load(path.parent / cfg.pop("base")), cfg)
    return cfg


def load_config(path: str | Path = ROOT / "configs/default.yaml", overrides: list[str] | None = None,
                profile: str | None = None, subset: str | None = None) -> Config:
    """Default config, then configs/subsets/<subset>.yaml, then configs/profiles/<profile>.yaml (or the
    BIOFOOL_PROFILE environment variable), then `key=value` overrides."""
    cfg = _load(Path(path))
    if subset:
        cfg = _merge(cfg, {"subset": _load(ROOT / "configs/subsets" / f"{subset}.yaml")})
    profile = profile or os.environ.get("BIOFOOL_PROFILE")
    if profile:
        cfg = _merge(cfg, _load(ROOT / "configs/profiles" / f"{profile}.yaml"))
        cfg["profile"] = profile
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        *parents, last = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(value)
    return Config(cfg)
