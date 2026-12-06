# Fooling a plant classifier with adversarial noise

We build a plant classifier as in [BioBench](https://imageomics.github.io/biobench/) (**DINOv3 ViT-S/16 embeddings +
logistic regression on Pl@ntNet-300K**), then learn small perturbations E so that `classifier(Image + E)` is wrong
while E stays (nearly) invisible. We then steer the error through the taxonomy: wrong species but right genus,
wrong family, wrong order...

| Step | What | Code |
|---|---|---|
| 1 | Image → DINOv3 ViT-S/16 → embedding (BioBench preprocessing: resize 256, crop 256, CLIP mean/std, CLS token) | `src/biofool/encoder.py`, `scripts/00_check.py` |
| 2 | Pl@ntNet-300K v1 (306k images, 1081 species), read directly from the zip; subsets (oaks, top-50, full); taxonomy from GBIF | `src/biofool/data.py`, `scripts/01_download.py`, `scripts/02_taxonomy.py` |
| 3 | Logistic regression on the embeddings, macro F1 on val. **Target: 43.0** (BioBench, DINOv3 ViT-S/16) | `src/biofool/probe.py`, `scripts/03_features.py`, `scripts/04_probe.py` |
| 4 | Attack: `LR(Image + E) ≠ class`, minimise ‖E‖ with Adam (Carlini-Wagner L2, as recommended by Tramèr et al. 2020); PGD with an L∞ budget; visibility: L2, L∞, PSNR, SSIM, LPIPS, FID, human test | `src/biofool/attacks.py`, `src/biofool/metrics.py`, `scripts/05_attack.py`, `scripts/08_perceptibility.py` |
| 5 | Hierarchical goals: `within:genus` (wrong species, right genus), `escape:family`, `escape:order`, ... | `goal_mask` in `src/biofool/attacks.py` |
| — | Tables and figures; optional transfer to BioCLIP | `scripts/06_report.py`, `scripts/07_transfer_bioclip.py` |

The notebook `notebooks/project.ipynb` follows the same steps and shows the results.

## Quick start

Step-by-step guide (Windows, RTX 2060, in French): **[docs/GUIDE_FR.md](docs/GUIDE_FR.md)**.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # your CUDA build
pip install -r requirements.txt && pip install -e .
hf auth login                      # then accept the DINOv3 licence on its Hugging Face page
python scripts/00_check.py         # GPU, DINOv3, gradients
python scripts/01_download.py      # Pl@ntNet-300K, 29.5 GB, resumable
python scripts/02_taxonomy.py      # hierarchy from GBIF -> data/plantnet_taxonomy.csv
python scripts/03_features.py --subset full
python scripts/04_probe.py --subset full                       # macro F1, target 43.0
python scripts/05_attack.py --subset full --method cw --goal species
python scripts/05_attack.py --subset full --method cw --goal escape:family
python scripts/06_report.py                                    # results/tables, results/figures
pytest                             # offline tests: the whole pipeline on a fake dataset and a tiny DINOv3
```

All scripts accept `--subset full|oak|top50`, `--profile rtx2060|t4` and `--set key=value` (see
`configs/default.yaml`). Long steps are resumable: feature shards and attacked images already on disk are skipped.

## Attack goals

For each image the goal defines a set T of "success" classes; both attacks minimise
`max_{j∉T} z_j − max_{j∈T} z_j` (logits z):

| `--goal` | success means |
|---|---|
| `species` | any wrong species |
| `within:genus` | another species of the same genus (the error stays low in the tree) |
| `escape:genus`, `escape:family`, `escape:order`, `escape:class` | a species of another genus / family / order / class |

Success is always re-checked on the saved 8-bit PNG.

## References

Siméoni et al., *DINOv3*, 2025 · Garcin et al., *Pl@ntNet-300K*, NeurIPS Datasets & Benchmarks 2021 ·
Stevens et al., *BioBench* · Carlini & Wagner, *Towards Evaluating the Robustness of Neural Networks*, S&P 2017 ·
Madry et al., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018 · Tramèr et al.,
*On Adaptive Attacks to Adversarial Example Defenses*, NeurIPS 2020 · Zhang et al., *LPIPS*, CVPR 2018.
