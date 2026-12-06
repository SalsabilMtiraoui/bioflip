"""Perceptibility study (can a human see E?). Each annotator sees the original and the attacked image side by side,
in random order, and answers which one was modified (or "can't tell"). Detection near 50% = imperceptible.

  python scripts/08_perceptibility.py annotate --run top50_cw_species --annotator alice   (opens a browser page)
  python scripts/08_perceptibility.py report --run top50_cw_species
"""

import argparse
import csv
import random
from pathlib import Path

import pandas as pd

OUT = Path("outputs/attacks")


def annotate(run: str, annotator: str, n: int):
    import gradio as gr

    d = OUT / run
    df = pd.read_csv(d / "results.csv")
    df = df[df.success].drop_duplicates("image_id").head(n)
    rng = random.Random(annotator)
    answers = d / f"perceptibility_{annotator}.csv"
    done = set(pd.read_csv(answers).image_id.astype(str)) if answers.exists() else set()
    todo = [r for r in df.itertuples() if str(r.image_id) not in done]
    order = {str(r.image_id): rng.random() < 0.5 for r in todo}  # True: attacked image on the left

    def adv_path(r):
        tag = "" if pd.isna(r.eps_255) else f"_eps{float(r.eps_255):g}"
        return str(d / "images" / f"{r.image_id}_adv{tag}.png")

    def show(i):
        if i >= len(todo):
            return None, None, "Done, thank you!", i
        r = todo[i]
        o, a = str(d / "images" / f"{r.image_id}_orig.png"), adv_path(r)
        left, right = (a, o) if order[str(r.image_id)] else (o, a)
        return left, right, f"{i + 1}/{len(todo)}: which image has been modified?", i

    def answer(choice, i):
        if i < len(todo):
            r = todo[i]
            truth = "left" if order[str(r.image_id)] else "right"
            new = not answers.exists()
            with open(answers, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["image_id", "annotator", "answer", "truth", "correct"])
                w.writerow([r.image_id, annotator, choice, truth, choice == truth])
        return show(i + 1)

    with gr.Blocks() as app:
        idx = gr.State(0)
        txt = gr.Markdown()
        with gr.Row():
            left, right = gr.Image(height=384), gr.Image(height=384)
        with gr.Row():
            buttons = [gr.Button(v) for v in ("left", "right", "can't tell")]
        for b in buttons:
            b.click(answer, [gr.State(b.value), idx], [left, right, txt, idx])
        app.load(show, idx, [left, right, txt, idx])
    app.launch()


def report(run: str):
    files = list((OUT / run).glob("perceptibility_*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files])
    print(f"{len(df)} answers from {df.annotator.nunique()} annotators")
    cant = (df.answer == "can't tell").mean()
    print(f"modified image found: {df.correct.mean():.1%} (50% = chance = imperceptible); can't tell: {cant:.1%}")
    print(df.groupby("annotator").correct.mean().round(3).to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("annotate")
    a.add_argument("--run", required=True)
    a.add_argument("--annotator", required=True)
    a.add_argument("--n", type=int, default=60)
    r = sub.add_parser("report")
    r.add_argument("--run", required=True)
    args = p.parse_args()
    annotate(args.run, args.annotator, args.n) if args.cmd == "annotate" else report(args.run)
