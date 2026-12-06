"""Step 3: logistic regression (BioBench's linear probe) on the embeddings; macro F1 on the val split.
Target for the full dataset: macro F1 = 43.0 for DINOv3 ViT-S/16 (BioBench, task plantnet).

Example:  python scripts/04_probe.py --subset full --profile rtx2060
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from biofool.cli import feature_dir, parse, probe_path  # noqa: E402
from biofool.features import load_features  # noqa: E402
from biofool.probe import evaluate, predict, save_probe, train_probe  # noqa: E402

BIOBENCH_F1 = 0.4296  # docs/data/results.json of BioBench: plantnet, dinov3_vits16


def main():
    _, cfg = parse(__doc__)
    xtr, str_, _ = load_features(feature_dir(cfg, "train"))
    xva, sva, _ = load_features(feature_dir(cfg, "val"))
    classes = sorted(set(str_) | set(sva))
    index = {s: i for i, s in enumerate(classes)}
    ytr = np.array([index[s] for s in str_])
    yva = np.array([index[s] for s in sva])
    print(f"{cfg.subset.name}: {len(classes)} classes, {len(ytr)} train / {len(yva)} val embeddings of dim {xtr.shape[1]}")
    p = cfg.probe
    head = train_probe(xtr, ytr, len(classes), p.n_steps, p.batch_size, p.lr, p.weight_decay, cfg.device, cfg.seed)
    metrics = {"val": evaluate(yva, predict(head, xva, cfg.device)),
               "train": evaluate(ytr, predict(head, xtr, cfg.device)), "n_classes": len(classes)}
    print(json.dumps(metrics, indent=2))
    if cfg.subset.name == "full":
        print(f"BioBench reference: macro F1 {BIOBENCH_F1:.3f} -> ours {metrics['val']['macro_f1']:.3f}")
    save_probe(probe_path(cfg), head, classes, metrics, cfg)
    out = Path(cfg.paths.results) / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"probe_{cfg.subset.name}.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved {probe_path(cfg)}")


if __name__ == "__main__":
    main()
