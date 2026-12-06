"""The whole project, steps 1 to 5, on the fake dataset and the tiny DINOv3, through the real scripts."""

import json
import subprocess
import sys

import pandas as pd

from conftest import ROOT


def run(script, cfg, *args):
    sets = [f"{k}={v}" for k, v in _flat(cfg).items()]
    cmd = [sys.executable, str(ROOT / "scripts" / script), *args, "--set", *sets]
    subprocess.run(cmd, check=True, cwd=ROOT)


def _flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if k in ("subset", "profile"):
            continue
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = json.dumps(v) if isinstance(v, list) else v
    return out


def test_steps_1_to_5(cfg, tmp_path):
    out = tmp_path / "outputs"
    run("03_features.py", cfg, "--subset", "full")
    assert (out / "features/full/train/DONE").exists()
    run("03_features.py", cfg, "--subset", "oak")              # filtered from the full features, no GPU
    assert (out / "features/oak/val/DONE").exists()
    run("04_probe.py", cfg, "--subset", "full")
    metrics = json.loads((tmp_path / "results/tables/probe_full.json").read_text())
    assert metrics["n_classes"] == 5 and 0 <= metrics["val"]["macro_f1"] <= 1
    run("05_attack.py", cfg, "--subset", "full", "--method", "cw", "--goal", "species", "--no-lpips")
    run("05_attack.py", cfg, "--subset", "full", "--method", "pgd", "--goal", "escape:family", "--no-lpips")
    run("05_attack.py", cfg, "--subset", "full", "--method", "cw", "--goal", "within:genus", "--no-lpips")
    cw = pd.read_csv(out / "attacks/full_cw_species/results.csv")
    assert len(cw) > 0 and {"success", "l2", "ssim", "shared_ranks", "pred_name"} <= set(cw.columns)
    n_before = len(cw)
    run("05_attack.py", cfg, "--subset", "full", "--method", "cw", "--goal", "species", "--no-lpips")
    assert len(pd.read_csv(out / "attacks/full_cw_species/results.csv")) == n_before   # resumed, nothing redone
    pgd = pd.read_csv(out / "attacks/full_pgd_escape-family/results.csv")
    assert set(pgd.eps_255.unique()) == {2.0, 16.0}
    within = pd.read_csv(out / "attacks/full_cw_within-genus/results.csv")
    assert (~within[within.species_id == 102].applicable).all()   # Fagus has no other species in its genus
    run("06_report.py", cfg)
    assert (tmp_path / "results/tables/attacks.md").exists() and (tmp_path / "results/tables/hierarchy.md").exists()
    assert list((tmp_path / "results/figures").glob("examples_*.png"))
