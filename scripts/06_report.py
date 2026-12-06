"""Tables and figures from all the attack runs (outputs/attacks/*/results.csv) -> results/.

  tables/attacks.md|tex      one row per run (and budget): success rate, how visible E is
  tables/hierarchy.md        step 5: success rate per goal, and where in the tree the new prediction lands
  figures/pgd_budget.png     success rate against the L_inf budget eps (PGD)
  figures/cw_l2.png          size of the minimal perturbation per goal (CW)
  figures/shared_ranks.png   after an attack, how many ranks the prediction still shares with the truth
  figures/examples_<run>.png original / attacked / |E| x 10, for a few images
  --fid                      FID between original and attacked images of each run (needs torch-fidelity)

Example:  python scripts/06_report.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from biofool.cli import parse  # noqa: E402
from biofool.taxonomy import RANKS  # noqa: E402


def add_args(p):
    p.add_argument("--fid", action="store_true")
    p.add_argument("--examples", type=int, default=4)


def save(df, path):
    df = df.round(3)
    path.with_suffix(".md").write_text(df.to_markdown(index=False), encoding="utf-8")
    path.with_suffix(".tex").write_text(df.to_latex(index=False, float_format="%.3f", na_rep="--"), encoding="utf-8")
    print(f"\n== {path.name}\n{df.to_markdown(index=False)}")


def examples(run_dir: Path, df: pd.DataFrame, out: Path, k: int):
    ok = df[df.success].head(k)
    if ok.empty:
        return
    fig, axes = plt.subplots(len(ok), 3, figsize=(7.5, 2.6 * len(ok)), squeeze=False)
    for ax, r in zip(axes, ok.itertuples()):
        tag = "" if pd.isna(r.eps_255) or r.eps_255 == "" else f"_eps{float(r.eps_255):g}"
        o = np.asarray(Image.open(run_dir / "images" / f"{r.image_id}_orig.png"), dtype=np.float32) / 255
        a = np.asarray(Image.open(run_dir / "images" / f"{r.image_id}_adv{tag}.png"), dtype=np.float32) / 255
        ax[0].imshow(o)
        ax[0].set_title(f"original: {' '.join(str(r.true_name).split()[:2])}", fontsize=8)
        ax[1].imshow(a)
        ax[1].set_title(f"attacked: {' '.join(str(r.pred_name).split()[:2])}", fontsize=8)
        ax[2].imshow(np.clip(0.5 + 10 * (a - o), 0, 1))
        ax[2].set_title(f"E x 10 (L2 {r.l2:.2f}, SSIM {r.ssim:.3f})", fontsize=8)
        for x in ax:
            x.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"examples_{run_dir.name}.png", dpi=150)
    plt.close(fig)


def main():
    args, cfg = parse(__doc__, add_args)
    runs = sorted(Path(cfg.paths.outputs, "attacks").glob("*/results.csv"))
    if not runs:
        sys.exit("no attack results yet: run scripts/05_attack.py first")
    out_t, out_f = Path(cfg.paths.results, "tables"), Path(cfg.paths.results, "figures")
    out_t.mkdir(parents=True, exist_ok=True)
    out_f.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_csv(r).assign(run=r.parent.name) for r in runs], ignore_index=True)
    df["eps_255"] = pd.to_numeric(df["eps_255"], errors="coerce")
    app = df[df.applicable]

    agg = dict(n=("success", "size"), success_rate=("success", "mean"), success_before_png=("success_raw", "mean"))
    vis = {m: (m, "median") for m in ("l2", "linf_255", "psnr", "ssim", "lpips")}
    summary = app.groupby(["run", "method", "goal", "eps_255"], dropna=False).agg(**agg).reset_index()
    seen = app[app.success].groupby(["run", "method", "goal", "eps_255"], dropna=False).agg(**vis).reset_index()
    summary = summary.merge(seen, how="left", on=["run", "method", "goal", "eps_255"])
    save(summary, out_t / "attacks")

    # step 5: where does the attacked prediction land in the tree?
    rows = []
    for (run, goal, eps), g in app.groupby(["run", "goal", "eps_255"], dropna=False):
        s = g[g.success]
        row = dict(run=run, goal=goal, eps_255=eps, n=len(g), success_rate=g.success.mean(),
                   not_applicable=int((~df[(df.run == run)].applicable).sum()))
        for r, rank in enumerate(RANKS[:-1]):
            row[f"wrong_{rank}"] = (s.shared_ranks <= r).mean() if len(s) else np.nan
        rows.append(row)
    save(pd.DataFrame(rows), out_t / "hierarchy")

    pgd = summary[summary.method == "pgd"]
    if len(pgd):
        fig, ax = plt.subplots(figsize=(6, 3.5))
        for run, g in pgd.groupby("run"):
            ax.plot(g.eps_255, g.success_rate, marker="o", label=run)
        ax.set(xscale="log", xlabel="L_inf budget eps (x/255)", ylabel="attack success rate", ylim=(0, 1.02))
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out_f / "pgd_budget.png", dpi=200)
        plt.close(fig)
    cw = app[(app.method == "cw") & app.success]
    if len(cw):
        fig, ax = plt.subplots(figsize=(7, 3.5))
        groups = list(cw.groupby("run"))
        ax.boxplot([g.l2 for _, g in groups], showfliers=False)
        ax.set_xticks(range(1, len(groups) + 1), [r for r, _ in groups], rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("||E||_2 of the minimal attack")
        fig.tight_layout()
        fig.savefig(out_f / "cw_l2.png", dpi=200)
        plt.close(fig)
    ok = app[app.success]
    if len(ok):
        tab = ok.groupby("run").shared_ranks.value_counts(normalize=True).unstack(fill_value=0)
        ax = tab.plot.bar(stacked=True, figsize=(8, 3.5), rot=30)
        ax.set(ylabel="share of successful attacks", title="ranks shared with the true species (6 = same genus)")
        ax.legend(fontsize=7, title="shared ranks")
        ax.figure.tight_layout()
        ax.figure.savefig(out_f / "shared_ranks.png", dpi=200)
        plt.close(ax.figure)
    for r in runs:
        examples(r.parent, df[df.run == r.parent.name], out_f, args.examples)

    if args.fid:
        import torch
        from biofool.metrics import fid
        rows = []
        for r in runs:
            d = df[(df.run == r.parent.name) & df.success].drop_duplicates("image_id")
            load = lambda name: torch.from_numpy(np.asarray(Image.open(r.parent / "images" / name))).permute(2, 0, 1)
            if len(d) < 50:
                continue
            real = torch.stack([load(f"{i}_orig.png") for i in d.image_id]).float() / 255
            fake = torch.stack([load(f"{i}_adv.png") for i in d.image_id if (r.parent / "images" / f"{i}_adv.png").exists()]).float() / 255
            rows.append(dict(run=r.parent.name, n=len(fake), fid=fid(real, fake, cfg.device)))
        if rows:
            save(pd.DataFrame(rows), out_t / "fid")


if __name__ == "__main__":
    main()
