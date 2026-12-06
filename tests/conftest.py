"""Offline fixtures: a fake Pl@ntNet zip (3 genera, 2 families) and a tiny random DINOv3 saved like a HF model."""

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SPECIES = {"100": "Quercus robur L.", "101": "Quercus ilex L.", "102": "Fagus sylvatica L.",
           "200": "Rosa canina L.", "201": "Rosa arvensis Huds."}
TAXO = {"Quercus": ("Fagales", "Fagaceae"), "Fagus": ("Fagales", "Fagaceae"), "Rosa": ("Rosales", "Rosaceae")}


def _img(seed, sid):
    rng = np.random.default_rng(seed)
    base = np.zeros((40, 48, 3), dtype=np.uint8)
    base[..., int(sid) % 3] = 120 + (int(sid) % 7) * 15          # a colour per species: learnable
    noise = rng.integers(0, 40, size=base.shape, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(base + noise).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture(scope="session")
def fake_zip(tmp_path_factory):
    d = tmp_path_factory.mktemp("plantnet")
    path = d / "plantnet_300K.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("plantnet_300K/plantnet300K_species_id_2_name.json", json.dumps(SPECIES))
        k = 0
        for sid in SPECIES:
            for split, n in (("train", 12), ("val", 4), ("test", 2)):
                for _ in range(n):
                    zf.writestr(f"plantnet_300K/images/{split}/{sid}/img{k:05d}.jpg", _img(k, sid))
                    k += 1
    return path


@pytest.fixture(scope="session")
def taxonomy_csv(tmp_path_factory):
    import pandas as pd
    rows = []
    for sid, name in SPECIES.items():
        genus = name.split()[0]
        order, family = TAXO[genus]
        rows.append(dict(species_id=sid, name=name, domain="Eukaryota", kingdom="Plantae", phylum="Tracheophyta",
                         **{"class": "Magnoliopsida"}, order=order, family=family, genus=genus,
                         species=" ".join(name.split()[:2]), match="EXACT"))
    p = tmp_path_factory.mktemp("tax") / "plantnet_taxonomy.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


@pytest.fixture(scope="session")
def tiny_dino(tmp_path_factory):
    import torch
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    torch.manual_seed(0)
    cfg = DINOv3ViTConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                          patch_size=16, image_size=64, num_register_tokens=2)
    d = tmp_path_factory.mktemp("dino")
    DINOv3ViTModel(cfg).save_pretrained(d)
    return d


@pytest.fixture
def cfg(fake_zip, taxonomy_csv, tiny_dino, tmp_path):
    from biofool.config import load_config
    return load_config(overrides=[f"paths.plantnet={fake_zip}", f"paths.taxonomy={taxonomy_csv}",
                                  f"paths.outputs={tmp_path / 'outputs'}", f"paths.results={tmp_path / 'results'}",
                                  f"encoder.model_id={tiny_dino}", "encoder.size_px=64", "encoder.batch_size=8",
                                  "encoder.num_workers=0", "device=cpu", "probe.n_steps=300", "probe.batch_size=32",
                                  "probe.lr=0.01", "attack.n_images=6", "attack.batch_size=4",
                                  "attack.cw.steps=30", "attack.cw.search_steps=2", "attack.cw.lr=0.05",
                                  "attack.pgd.steps=10", "attack.pgd.eps=[2,16]"])
