"""Step 2: Pl@ntNet-300K (v1, the version used by BioBench: 1081 species, https://zenodo.org/records/5645731).

The dataset is read either directly from the downloaded zip (no need to extract 30 GB) or from an extracted folder.
Layout (anywhere inside the zip / folder):
    .../images/{train,val,test}/<species_id>/<image_hash>.jpg
    .../plantnet300K_species_id_2_name.json      {"<species_id>": "Quercus robur L.", ...}
"""

from __future__ import annotations

import io
import json
import os
import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMG_RE = re.compile(r"(?:^|/)images/(train|val|test)/([^/]+)/([^/]+\.jpe?g)$", re.IGNORECASE)
NAMES_FILE = "plantnet300K_species_id_2_name.json"


@dataclass(frozen=True)
class Item:
    split: str
    species_id: str
    path: str          # member name in the zip, or path relative to the folder

    @property
    def image_id(self) -> str:
        return Path(self.path).stem


class PlantNet:
    """Index of the dataset: every image (split, species, path) and the species names."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"{self.root} not found: download the dataset first (scripts/01_download.py)")
        self.is_zip = self.root.is_file() and zipfile.is_zipfile(self.root)
        if self.is_zip:
            with zipfile.ZipFile(self.root) as zf:
                names = zf.namelist()
                json_member = next((n for n in names if n.endswith(NAMES_FILE)), None)
                self.names = json.loads(zf.read(json_member)) if json_member else {}
        else:
            names = [str(p.relative_to(self.root)).replace(os.sep, "/") for p in self.root.rglob("*.jp*g")]
            json_file = next(self.root.rglob(NAMES_FILE), None)
            self.names = json.loads(json_file.read_text(encoding="utf-8")) if json_file else {}
        self.items: list[Item] = []
        for n in names:
            m = IMG_RE.search(n)
            if m:
                self.items.append(Item(m.group(1).lower(), m.group(2), n))
        self.items.sort(key=lambda it: (it.split, it.species_id, it.path))
        if not self.items:
            raise RuntimeError(f"no image found in {self.root}: expected .../images/<split>/<species_id>/<file>.jpg")

    def name(self, species_id: str) -> str:
        return self.names.get(species_id, species_id)

    def binomial(self, species_id: str) -> str:
        return " ".join(self.name(species_id).split()[:2])

    def counts(self, split: str = "train") -> Counter:
        return Counter(it.species_id for it in self.items if it.split == split)

    def select_species(self, subset) -> list[str]:
        """The species of a subset config (mode: all | genus | top_k | species_ids), sorted."""
        all_ids = sorted({it.species_id for it in self.items})
        mode = subset.get("mode", "all")
        if mode == "all":
            chosen = all_ids
        elif mode == "genus":
            genera = {g.lower() for g in subset["genera"]}
            chosen = [s for s in all_ids if self.binomial(s).split(" ")[0].lower() in genera]
        elif mode == "top_k":
            chosen = [s for s, _ in self.counts("train").most_common(subset["top_k"])]
        elif mode == "species_ids":
            chosen = [str(s) for s in subset["species_ids"]]
        else:
            raise ValueError(f"unknown subset mode {mode!r}")
        if not chosen:
            raise RuntimeError(f"subset {subset.get('name')} selects no species")
        return sorted(chosen)

    def split(self, split: str, species: list[str]) -> list[Item]:
        keep = set(species)
        return [it for it in self.items if it.split == split and it.species_id in keep]


def pixel_transform(size_px: int):
    """Resize (shorter side) + center crop + [0, 1] tensor. Normalisation is done inside the model, so that attacks
    work directly on pixels."""
    return transforms.Compose([
        transforms.Resize(size_px, interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
        transforms.CenterCrop(size_px),
        transforms.ToTensor(),
    ])


class ImageDataset(Dataset):
    """Images of a list of Items, read from the zip (one handle per DataLoader worker) or from the folder."""

    def __init__(self, root: str | Path, items: list[Item], transform, labels: dict[str, int] | None = None):
        self.root, self.items, self.transform, self.labels = Path(root), items, transform, labels
        self.is_zip = self.root.is_file()
        self._zf = None

    def __len__(self):
        return len(self.items)

    def load(self, item: Item) -> Image.Image:
        if self.is_zip:
            if self._zf is None:
                self._zf = zipfile.ZipFile(self.root)
            return Image.open(io.BytesIO(self._zf.read(item.path))).convert("RGB")
        return Image.open(self.root / item.path).convert("RGB")

    def __getitem__(self, i):
        item = self.items[i]
        x = self.transform(self.load(item))
        y = self.labels[item.species_id] if self.labels else -1
        return x, y, i

    def __getstate__(self):  # DataLoader workers: never pickle an open zip handle
        state = self.__dict__.copy()
        state["_zf"] = None
        return state
