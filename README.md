# BioFlip: fooling species classifiers with invisible noise

MSGAI26 course project. We build a plant classifier exactly as in [BioBench](https://imageomics.github.io/biobench/)
(frozen **DINOv3 ViT-S/16** + logistic regression on **Pl@ntNet-300K**), then optimise a small noise `E` so that
`classifier(image + E)` is wrong while `E` stays invisible.

1. **White-box attacks** on DINOv3 + LR (upper bound): minimal-norm attack (Carlini–Wagner style, Adam) and PGD,
   at the species level and at higher taxonomic levels (genus, family, order, class).
2. **Black-box 1**: do the attacked images also fool **BioCLIP** + the same classifier?
3. **Black-box 2**: do they fool the public **Pl@ntNet API**?
4. **Extension**: the same experiments on **iNat21** images from all kingdoms (up to phylum and kingdom).

## Repository

| Path | Content |
|---|---|
| `notebooks/project.ipynb` | the whole project, step by step, with results |
| `src/embeddings.py` | embedding extraction, saved in resumable shards |
| `src/taxonomy.py` | GBIF taxonomy lookup and rank ids |
| `src/attacks.py` | minimal-norm attack, PGD, transfer evaluation, SSIM |
| `data/plantnet_taxonomy.csv` | GBIF hierarchy of the 1,081 Pl@ntNet species |
| `outputs/dinov3/` | white-box results (CSV + figures) |
| `outputs/bioclip/` | transfer to BioCLIP + LR |
| `outputs/plantnet_api/` | transfer to the Pl@ntNet API |
| `outputs/inat21/results/` | iNat21 extension |

## How to run

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # PyTorch for your CUDA
pip install -r requirements.txt
```

1. Request access to [DINOv3 ViT-S/16](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) on
   Hugging Face and create a token.
2. Optional: get a [Pl@ntNet API key](https://my.plantnet.org/) (500 requests per day).
3. Open `notebooks/project.ipynb` and run all cells. The notebook asks for the keys (never stored in the code),
   downloads Pl@ntNet-300K (29.5 GB, Zenodo) and iNat21 val (8.4 GB), and saves everything in `data/` and
   `outputs/`. Long steps are resumable.

We ran it on an NVIDIA RTX 4090 (University of Bern cluster). The minimal-norm attack (100 Adam steps) on
389 images takes about one minute there.

## Main results

| | Result |
|---|---|
| DINOv3 + LR, Pl@ntNet val macro F1 | **43.0** (BioBench: 43.0) |
| BioCLIP + LR, Pl@ntNet val macro F1 | 43.2 |
| White-box minimal-norm attack (species), 389 images | **97.4 %** fooled, median L2 1.61, SSIM 0.996 |
| White-box, other ranks (genus / family / order / class) | 96.9 / 96.9 / 97.4 / 99.2 % |
| White-box PGD, max change 2/255 per pixel (smallest budget tested) | 100 % fooled |
| Transfer to BioCLIP (conditional ASR): minimal-norm (all ranks) / PGD 8/255 / PGD 16/255 | ≤ 1.1 / 15.1 / 29.9 % (random noise 16/255: 16.5 %) |
| Transfer to Pl@ntNet API, 125 images (conditional ASR): minimal-norm (all ranks) / PGD 8/255 / PGD 16/255 | ≤ 1.8 / 12.4 / 18.6 % (random noise 16/255: 6.2 %) |
| iNat21 (3,000 species, all kingdoms): white-box species → kingdom | 93.1 → 97.7 % fooled |
| iNat21 transfer to BioCLIP: PGD 16/255 vs random noise 16/255 | 35.7 % vs 23.6 % |

Conditional ASR = share of images fooled among those the target model recognised before the attack.
Success is always measured after rounding to 8-bit images.

## References

Siméoni et al., *DINOv3*, 2025 · Stevens et al., *BioCLIP*, CVPR 2024 · Stevens, *BioBench*, NeurIPS 2025 Imageomics Workshop ·
Garcin et al., *Pl@ntNet-300K*, NeurIPS Datasets & Benchmarks 2021 · Van Horn et al., *iNat21*, CVPR 2021 ·
Carlini & Wagner, S&P 2017 · Madry et al., ICLR 2018 · Tramèr et al., *On Adaptive Attacks to Adversarial
Example Defenses*, NeurIPS 2020 · Wang et al., *SSIM*, IEEE TIP 2004.
