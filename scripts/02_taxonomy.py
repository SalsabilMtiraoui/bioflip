"""Step 2 (hierarchy): kingdom > phylum > class > order > family > genus > species of every Pl@ntNet species, from
the GBIF backbone taxonomy (needs internet, about 10 minutes for 1081 species). Writes data/plantnet_taxonomy.csv,
which is small and should be committed to git.

Example:  python scripts/02_taxonomy.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from biofool.cli import parse  # noqa: E402
from biofool.data import PlantNet  # noqa: E402
from biofool.taxonomy import RANKS, build_taxonomy  # noqa: E402


def main():
    _, cfg = parse(__doc__)
    out = Path(cfg.paths.taxonomy)
    if out.exists():
        print(f"{out} exists: delete it to rebuild")
        return
    ds = PlantNet(cfg.paths.plantnet)
    if not ds.names:
        sys.exit("species names not found (plantnet300K_species_id_2_name.json): use the v1.1 zip from Zenodo")
    df = build_taxonomy(ds.names)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}: {len(df)} species")
    print("distinct taxa per rank:", {r: df[r].nunique() for r in RANKS})
    bad = df[df["match"] != "EXACT"]
    print(f"{len(bad)} names not matched exactly by GBIF (check them by hand if many): {bad.name.head(10).tolist()}")


if __name__ == "__main__":
    main()
