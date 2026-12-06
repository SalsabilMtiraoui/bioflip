"""Check the installation: GPU, DINOv3 weights (gated on Hugging Face), the dataset if already downloaded.

Example:  python scripts/00_check.py --profile rtx2060
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from biofool.cli import parse  # noqa: E402
from biofool.encoder import load_encoder  # noqa: E402


def main():
    _, cfg = parse(__doc__)
    print(f"torch {torch.__version__}, CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB")
    enc = load_encoder(cfg)
    x = torch.rand(8, 3, cfg.encoder.size_px, cfg.encoder.size_px, device=cfg.device)
    with torch.no_grad():
        enc(x)
        if cfg.device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        z = enc(x)
        if cfg.device.startswith("cuda"):
            torch.cuda.synchronize()
    print(f"DINOv3 OK: {tuple(x.shape)} -> embedding {tuple(z.shape)}, {(time.perf_counter() - t0) / 8 * 1000:.1f} ms/image")
    xg = x[:2].clone().requires_grad_(True)
    enc(xg).sum().backward()
    print(f"gradient w.r.t. the pixels OK (norm {xg.grad.norm():.3g}): the attacks will work")
    root = Path(cfg.paths.plantnet)
    if root.exists():
        from biofool.data import PlantNet
        ds = PlantNet(root)
        n = {s: sum(it.split == s for it in ds.items) for s in ("train", "val", "test")}
        print(f"Pl@ntNet OK: {n}, {len({it.species_id for it in ds.items})} species, "
              f"{len(ds.names)} species names")
    else:
        print(f"dataset not found at {root} (run scripts/01_download.py)")
    print("check OK")


if __name__ == "__main__":
    main()
