"""The taxonomic hierarchy of the Pl@ntNet species (needed for step 5).

Pl@ntNet-300K only gives the species name. scripts/02_taxonomy.py looks every name up in the GBIF backbone
taxonomy and writes data/plantnet_taxonomy.csv: species_id, name, domain, kingdom, phylum, class, order, family,
genus, species. Domain is Eukaryota for every plant, so the ranks that can differ are kingdom ... species.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]


def gbif_match(name: str, retries: int = 4) -> dict:
    url = "https://api.gbif.org/v1/species/match?" + urllib.parse.urlencode({"name": name, "kingdom": "Plantae"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except OSError:
            time.sleep(2 ** attempt)
    return {}


def build_taxonomy(names: dict[str, str]) -> pd.DataFrame:
    rows = []
    for i, (sid, name) in enumerate(sorted(names.items())):
        g = gbif_match(name)
        binomial = " ".join(name.split()[:2])
        rows.append(dict(species_id=sid, name=name, domain="Eukaryota",
                         kingdom=g.get("kingdom", "Plantae"), phylum=g.get("phylum", ""), **{"class": g.get("class", "")},
                         order=g.get("order", ""), family=g.get("family", ""),
                         genus=g.get("genus") or binomial.split(" ")[0], species=g.get("species") or binomial,
                         match=g.get("matchType", "NONE")))
        if i % 50 == 0:
            print(f"{i}/{len(names)} {name} -> {rows[-1]['family']}")
    return pd.DataFrame(rows)


class Hierarchy:
    """For the classes of a probe (species ids in class order): an integer group id per class and per rank, so that
    'same genus', 'different family', ... are cheap tensor comparisons."""

    def __init__(self, species_ids: list[str], taxonomy_csv: str | Path | None = None, names: dict | None = None):
        tax = None
        if taxonomy_csv and Path(taxonomy_csv).exists():
            tax = pd.read_csv(taxonomy_csv, dtype=str).fillna("").set_index("species_id")
        self.lineages = []
        for sid in species_ids:
            if tax is not None and sid in tax.index:
                r = tax.loc[sid]
                lin = tuple((r[k] or f"?{k}:{sid}") for k in RANKS)
            else:  # no taxonomy file: only genus and species are known (from the name)
                binomial = " ".join((names or {}).get(sid, sid).split()[:2])
                lin = ("?",) * 5 + (binomial.split(" ")[0], binomial)
            self.lineages.append(lin)
        self.groups = {}
        for r, rank in enumerate(RANKS):
            values = {v: i for i, v in enumerate(sorted({lin[r] for lin in self.lineages}))}
            self.groups[rank] = np.array([values[lin[r]] for lin in self.lineages])
        self.complete = tax is not None

    def shared_ranks(self, a: int, b: int) -> int:
        """Ranks shared by classes a and b, from kingdom: 7 = same species, 6 = same genus, ..."""
        n = 0
        for x, y in zip(self.lineages[a], self.lineages[b]):
            if x != y:
                break
            n += 1
        return n
