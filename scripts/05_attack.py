"""Steps 4 and 5: attack correctly classified val images of the subset through DINOv3 + logistic regression.

Every image: original and attacked versions saved as PNG, plus one row per (image, budget) in results.csv:
success (re-checked after 8-bit quantisation, i.e. on the saved PNG), predicted species, ranks shared with the true
species, and how visible E is (L2, L_inf, PSNR, SSIM, LPIPS). Resumable: images already in results.csv are skipped.

Examples:
  python scripts/05_attack.py --subset oak --method cw --goal species                 (step 4)
  python scripts/05_attack.py --subset top50 --method pgd --goal species              (step 4, budget curve)
  python scripts/05_attack.py --subset full --method cw --goal escape:family          (step 5)
  python scripts/05_attack.py --subset full --method cw --goal within:genus           (step 5)
"""

import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from torchvision.utils import save_image  # noqa: E402

from biofool import metrics as M  # noqa: E402
from biofool.attacks import cw_attack, goal_mask, is_success, pgd_attack, quantize  # noqa: E402
from biofool.cli import attack_dir, parse, probe_path  # noqa: E402
from biofool.data import ImageDataset, PlantNet, pixel_transform  # noqa: E402
from biofool.encoder import Classifier, load_encoder  # noqa: E402
from biofool.probe import load_probe  # noqa: E402
from biofool.taxonomy import Hierarchy  # noqa: E402

FIELDS = ["image_id", "species_id", "true_name", "method", "goal", "eps_255", "applicable", "success_raw", "success",
          "pred_species_id", "pred_name", "shared_ranks", "clean_conf", "l2", "linf_255", "psnr", "ssim", "lpips"]


def add_args(p):
    p.add_argument("--method", choices=["cw", "pgd"], default=None)
    p.add_argument("--goal", default=None, help="species | escape:<rank> | within:<rank>")
    p.add_argument("--n-images", type=int, default=None)
    p.add_argument("--name", default=None, help="run name (default: <subset>_<method>_<goal>)")
    p.add_argument("--no-lpips", action="store_true")


def main():
    args, cfg = parse(__doc__, add_args)
    a = cfg.attack
    method, goal = args.method or a.method, args.goal or a.goal
    n_images = args.n_images or a.n_images
    name = args.name or f"{cfg.subset.name}_{method}_{goal.replace(':', '-')}"
    out = attack_dir(cfg, name)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({"method": method, "goal": goal, **cfg}, indent=2))
    device = cfg.device
    use_fp16 = bool(a.fp16) and device.startswith("cuda")

    head, classes, probe_metrics = load_probe(probe_path(cfg), device)
    model = Classifier(load_encoder(cfg), head).eval()
    ds = PlantNet(cfg.paths.plantnet)
    hier = Hierarchy(classes, cfg.paths.taxonomy, ds.names)
    if goal != "species" and not hier.complete:
        print("WARNING: no taxonomy file (scripts/02_taxonomy.py): only genus-level goals are meaningful")
    index = {s: i for i, s in enumerate(classes)}
    items = ds.split(a.split, classes)
    random.Random(cfg.seed).shuffle(items)
    data = ImageDataset(cfg.paths.plantnet, items, pixel_transform(cfg.encoder.size_px), index)
    lp = None if args.no_lpips else _try_lpips(device)

    results = out / "results.csv"
    done = set()
    if results.exists():
        with open(results, newline="", encoding="utf-8") as f:
            done = {r["image_id"] for r in csv.DictReader(f)}
    f = open(results, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if not done:
        writer.writeheader()
    n_attacked = len(done)
    print(f"{name}: probe {probe_metrics['val']}, attacking up to {n_images} correctly classified {a.split} images")

    pos = 0
    while n_attacked < n_images and pos < len(items):
        batch = []
        while len(batch) < a.batch_size and pos < len(items):
            if items[pos].image_id not in done:
                batch.append(data[pos])
            pos += 1
        if not batch:
            break
        x = torch.stack([b[0] for b in batch]).to(device)
        y = torch.tensor([b[1] for b in batch], device=device)
        idx = [b[2] for b in batch]
        with torch.no_grad():
            probs = model(x).float().softmax(1)
        keep = (probs.argmax(1) == y).nonzero().flatten()       # attack only correctly classified images
        keep = keep[: n_images - n_attacked]
        if len(keep) == 0:
            continue
        x, y, conf = x[keep], y[keep], probs[keep, y[keep]]
        idx = [idx[i] for i in keep.tolist()]
        T = goal_mask(goal, y, hier, len(classes))
        applicable = T.any(1)                                    # e.g. within:genus needs another species of the genus
        budgets = [None] if method == "cw" else [e / 255 for e in a.pgd.eps]
        for eps in budgets:
            if method == "cw":
                adv, ok = cw_attack(model, x, T, a.cw.steps, a.cw.lr, a.cw.c_init, a.cw.search_steps, a.cw.kappa,
                                    autocast=use_fp16)
            else:
                adv, ok = pgd_attack(model, x, T, eps, a.pgd.steps, a.pgd.rel_step, autocast=use_fp16)
            adv = quantize(adv)
            with torch.no_grad():
                logits = model(adv).float()
                ok_q = is_success(logits, T) & applicable
                pred = logits.argmax(1)
                stats = dict(l2=M.l2(x, adv), linf_255=M.linf_255(x, adv), psnr=M.psnr(x, adv), ssim=M.ssim(x, adv))
                stats["lpips"] = lp(x, adv) if lp else torch.full((len(x),), float("nan"))
            tag = "" if eps is None else f"_eps{eps * 255:g}"
            for j in range(len(x)):
                item = items[idx[j]]
                save_image(x[j], out / "images" / f"{item.image_id}_orig.png")
                save_image(adv[j], out / "images" / f"{item.image_id}_adv{tag}.png")
                p = int(pred[j])
                writer.writerow(dict(
                    image_id=item.image_id, species_id=item.species_id, true_name=ds.name(item.species_id),
                    method=method, goal=goal, eps_255="" if eps is None else round(eps * 255, 3),
                    applicable=bool(applicable[j]), success_raw=bool(ok[j] & applicable[j]), success=bool(ok_q[j]),
                    pred_species_id=classes[p], pred_name=ds.name(classes[p]),
                    shared_ranks=hier.shared_ranks(int(y[j]), p), clean_conf=round(float(conf[j]), 4),
                    **{k: round(float(v[j]), 5) for k, v in stats.items()}))
        f.flush()
        n_attacked += len(x)
        print(f"{n_attacked}/{n_images} images attacked")
    f.close()
    print(f"results: {results}")


def _try_lpips(device):
    try:
        return M.LPIPS(device)
    except Exception as e:  # optional dependency / weights not downloadable
        print(f"LPIPS disabled ({e})")
        return None


if __name__ == "__main__":
    main()
