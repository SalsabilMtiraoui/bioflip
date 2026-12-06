"""Embeddings of every image of a split, computed once and saved in shards (resumable)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ImageDataset, PlantNet, pixel_transform

SHARD = 10_000


def shard_paths(out_dir: Path) -> list[Path]:
    return sorted(out_dir.glob("shard_*.npz"))


@torch.no_grad()
def extract(encoder, dataset: PlantNet, root, split: str, species: list[str], out_dir: str | Path, cfg, log=print):
    """Writes out_dir/shard_XXXX.npz (x float16 [n, dim], species_id, image_id). Existing shards are kept."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = dataset.split(split, species)
    n_shards = (len(items) + SHARD - 1) // SHARD
    log(f"{split}: {len(items)} images of {len(species)} species, {n_shards} shards -> {out_dir}")
    for s in range(n_shards):
        path = out_dir / f"shard_{s:04d}.npz"
        if path.exists():
            continue
        part = items[s * SHARD:(s + 1) * SHARD]
        loader = DataLoader(ImageDataset(root, part, pixel_transform(cfg.encoder.size_px)),
                            batch_size=cfg.encoder.batch_size, num_workers=cfg.encoder.num_workers,
                            pin_memory=cfg.device.startswith("cuda"))
        feats = []
        for j, (x, _, _) in enumerate(loader):
            with torch.autocast(cfg.device.split(":")[0], dtype=torch.float16,
                                enabled=cfg.encoder.fp16 and cfg.device.startswith("cuda")):
                feats.append(encoder(x.to(cfg.device, non_blocking=True)).float().cpu())
            if j % 20 == 0:
                log(f"  shard {s + 1}/{n_shards}: {min((j + 1) * loader.batch_size, len(part))}/{len(part)}")
        tmp = out_dir / f"shard_{s:04d}.tmp.npz"
        np.savez(tmp, x=torch.cat(feats).numpy().astype(np.float16),
                 species_id=np.array([it.species_id for it in part]), image_id=np.array([it.image_id for it in part]))
        tmp.replace(path)  # atomic: an interrupted shard is never mistaken for a finished one
    (out_dir / "DONE").write_text(f"{len(items)}\n")


def load_features(out_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out_dir = Path(out_dir)
    if not (out_dir / "DONE").exists():
        raise FileNotFoundError(f"{out_dir} is not complete: run scripts/03_features.py first")
    parts = [np.load(p) for p in shard_paths(out_dir)]
    return (np.concatenate([p["x"] for p in parts]), np.concatenate([p["species_id"] for p in parts]),
            np.concatenate([p["image_id"] for p in parts]))
