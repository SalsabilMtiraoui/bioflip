"""Shared command-line options: --subset, --profile and --set key=value overrides."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, load_config


def parse(description: str, add_args=None):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subset", default="full", help="configs/subsets/<name>.yaml: full | oak | top50 ...")
    p.add_argument("--profile", default=None, help="configs/profiles/<name>.yaml: rtx2060 | t4")
    p.add_argument("--config", default=str(ROOT / "configs/default.yaml"))
    if add_args:
        add_args(p)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = p.parse_args()
    cfg = load_config(args.config, args.set, profile=args.profile, subset=args.subset)
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        print("WARNING: CUDA is not available, running on the CPU (slow)")
        cfg["device"] = "cpu"
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    return args, cfg


def feature_dir(cfg, split: str, subset: str | None = None) -> Path:
    return Path(cfg.paths.outputs) / "features" / (subset or cfg.subset.name) / split


def probe_path(cfg) -> Path:
    return Path(cfg.paths.outputs) / "probes" / f"{cfg.subset.name}.pt"


def attack_dir(cfg, name: str) -> Path:
    return Path(cfg.paths.outputs) / "attacks" / name
