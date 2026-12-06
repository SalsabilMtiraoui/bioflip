# Report outline (ICML template, 7-8 pages)

1. **Introduction**: plant identification apps (Pl@ntNet) rely on frozen foundation models + simple classifiers; how
   robust are they to small, invisible perturbations? Contributions.
2. **Background**: DINOv3; Pl@ntNet-300K (long tail, ambiguity); BioBench linear probing; adversarial examples
   (Szegedy, Carlini-Wagner, PGD, Tramèr et al. on adaptive attacks); perceptual metrics (SSIM, LPIPS, FID).
3. **Classifier (steps 1-3)**: preprocessing, embeddings, logistic regression; reproduction of BioBench
   (table `results/tables/probe_full.json`: our macro F1 vs 43.0).
4. **Attacks (step 4)**: problem `LR(x + E) != y, min ||E||`; CW L2 with Adam and binary search; PGD L_inf;
   8-bit quantisation check. Results: `results/tables/attacks.md`, `figures/pgd_budget.png`, `figures/examples_*.png`.
5. **Hierarchical attacks (step 5)**: goal sets (within:<rank>, escape:<rank>); results `tables/hierarchy.md`,
   `figures/cw_l2.png` (is it harder to change the family than the species?), `figures/shared_ranks.png`.
6. **Perceptibility**: SSIM / LPIPS / FID and the human two-alternative test (`scripts/08_perceptibility.py`).
7. **Transfer (optional)**: do the perturbations fool BioCLIP?
8. **Discussion, limitations, ethics**: white-box threat model, single backbone, responsible disclosure; step 6.
9. **Conclusion** + link to the repository.

Summary figure: image -> DINOv3 -> LR -> species, with the attack loop (Adam on E) and the taxonomy goal.
