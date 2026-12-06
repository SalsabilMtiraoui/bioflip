"""Step 1 at scale: DINOv3 embeddings of every image of the train and val splits of a subset (resumable shards).
If the embeddings of the full dataset exist already, a subset is simply filtered from them (no GPU needed).

Examples:
  python scripts/03_features.py --subset oak --profile rtx2060
  python scripts/03_features.py --subset full --profile rtx2060     (~275k images, about 30-60 min on an RTX 2060)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from biofool.cli import feature_dir, parse  # noqa: E402
from biofool.data import PlantNet  # noqa: E402
from biofool.features import extract, load_features  # noqa: E402


def add_args(p):
    p.add_argument("--splits", nargs="+", default=["train", "val"])


def main():
    args, cfg = parse(__doc__, add_args)
    ds = PlantNet(cfg.paths.plantnet)
    species = ds.select_species(cfg.subset)
    print(f"subset {cfg.subset.name}: {len(species)} species")
    encoder = None
    for split in args.splits:
        out = feature_dir(cfg, split)
        if (out / "DONE").exists():
            print(f"{out} complete")
            continue
        full = feature_dir(cfg, split, "full")
        if cfg.subset.name != "full" and (full / "DONE").exists():
            x, sid, iid = load_features(full)
            keep = np.isin(sid, species)
            out.mkdir(parents=True, exist_ok=True)
            np.savez(out / "shard_0000.npz", x=x[keep], species_id=sid[keep], image_id=iid[keep])
            (out / "DONE").write_text(f"{keep.sum()}\n")
            print(f"{split}: {keep.sum()} embeddings filtered from the full dataset")
            continue
        if encoder is None:
            from biofool.encoder import load_encoder
            encoder = load_encoder(cfg)
        extract(encoder, ds, cfg.paths.plantnet, split, species, out, cfg)


if __name__ == "__main__":
    main()
