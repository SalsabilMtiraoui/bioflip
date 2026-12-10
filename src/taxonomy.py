import json
import time
import urllib.parse
import urllib.request
import torch

import pandas as pd

RANKS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]

def gbif_match(name, retries=4):
    url = "https://api.gbif.org/v1/species/match?" + urllib.parse.urlencode({
        "name": name,
        "kingdom": "Plantae"
    })

    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.load(r)
        except OSError:
            time.sleep(2 ** attempt)
    return {}

def build_taxonomy(names):
    rows = []

    for i, (sid, name) in enumerate(sorted(names.items())):
        g = gbif_match(name)
        binomial = " ".join(name.split()[:2])

        rows.append({
            "species_id": str(sid),
            "name": name,
            "domain": "Eukaryota",
            "kingdom": g.get("kingdom", "Plantae"),
            "phylum": g.get("phylum", ""),
            "class": g.get("class", ""),
            "order": g.get("order", ""),
            "family": g.get("family", ""),
            "genus": g.get("genus") or binomial.split()[0],
            "species": g.get("species") or binomial,
            "match": g.get("matchType", "NONE")
        })

        if i % 50 == 0:
            print(f"{i}/{len(names)}: {name} -> {rows[-1]['family']}")

    return pd.DataFrame(rows)

def make_rank_ids(rank, taxonomy, classes, device):
    tax = taxonomy.set_index("species_id")

    values = [
        tax.loc[str(c), rank] if str(c) in tax.index else ""
        for c in classes
    ]
    values = [
        v if pd.notna(v) and v else f"UNKNOWN_{c}"
        for v, c in zip(values, classes)
    ]

    unique = sorted(set(values))
    mapping = {v: i for i, v in enumerate(unique)}

    return torch.tensor([mapping[v] for v in values], device=device)