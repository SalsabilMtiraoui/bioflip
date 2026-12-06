"""Optional: do the attacks transfer to BioCLIP? Zero-shot BioCLIP (closed set over the subset's species, labels =
full taxonomy as in the BioCLIP paper) on the original and on the attacked images of a run. The attack never saw
BioCLIP (black-box transfer).

Example:  python scripts/07_transfer_bioclip.py --subset top50 --run top50_cw_species
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from biofool.cli import attack_dir, parse, probe_path  # noqa: E402
from biofool.data import PlantNet  # noqa: E402
from biofool.probe import load_probe  # noqa: E402
from biofool.taxonomy import Hierarchy  # noqa: E402


def add_args(p):
    p.add_argument("--run", required=True)
    p.add_argument("--model", default="hf-hub:imageomics/bioclip")


@torch.no_grad()
def main():
    import open_clip

    args, cfg = parse(__doc__, add_args)
    _, classes, _ = load_probe(probe_path(cfg), "cpu")
    ds = PlantNet(cfg.paths.plantnet)
    hier = Hierarchy(classes, cfg.paths.taxonomy, ds.names)
    model, _, pre = open_clip.create_model_and_transforms(args.model)
    tok = open_clip.get_tokenizer(args.model)
    model = model.to(cfg.device).eval()
    labels = [f"a photo of {' '.join(lin[:-1])} {lin[-1].split(' ')[-1]}." for lin in hier.lineages]
    text = torch.nn.functional.normalize(model.encode_text(tok(labels).to(cfg.device)).float(), dim=-1)
    run = attack_dir(cfg, args.run)
    df = pd.read_csv(run / "results.csv")
    df = df[df.success & df.eps_255.isna()] if df.eps_255.isna().any() else df[df.success]
    index = {s: i for i, s in enumerate(classes)}
    rows = []
    for r in df.itertuples():
        tag = "" if pd.isna(r.eps_255) else f"_eps{float(r.eps_255):g}"
        ims = [Image.open(run / "images" / f"{r.image_id}_orig.png"), Image.open(run / "images" / f"{r.image_id}_adv{tag}.png")]
        x = torch.stack([pre(im.convert("RGB")) for im in ims]).to(cfg.device)
        pred = (torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1) @ text.T).argmax(1).tolist()
        y = index[str(r.species_id)]
        rows.append(dict(image_id=r.image_id, bioclip_clean_ok=pred[0] == y, bioclip_adv_ok=pred[1] == y))
    out = pd.DataFrame(rows)
    out.to_csv(run / "transfer_bioclip.csv", index=False)
    clean = out[out.bioclip_clean_ok]
    print(f"{len(out)} successful attacks; BioCLIP correct on {len(clean)} originals; "
          f"fooled on {(~clean.bioclip_adv_ok).mean():.1%} of those (transfer rate)")


if __name__ == "__main__":
    main()
