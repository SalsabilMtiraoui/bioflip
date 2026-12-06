# Guide : faire tourner le projet sur une RTX 2060 (Windows, PowerShell)

Toutes les commandes se lancent depuis le dossier du dépôt, avec l'environnement activé (`(.venv)` au début de la
ligne). Les durées sont des estimations pour une RTX 2060 : la sortie des scripts affiche la vraie progression.

## 0. Une seule fois : installation

Il faut Python 3.11 (python.org, cocher « Add to PATH ») et Git.

```powershell
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
pip install -e .
```

**Hugging Face (DINOv3 est soumis à une licence) :**
1. Connecte-toi sur https://huggingface.co, ouvre https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m et
   accepte la licence (bouton en haut de la page). L'accès peut prendre quelques minutes.
2. Crée un token *Read* sur https://huggingface.co/settings/tokens, puis :

```powershell
hf auth login
```

**Vérification :**

```powershell
pytest
python scripts/00_check.py --profile rtx2060
```

`pytest` fait tourner tout le pipeline sur un faux mini-jeu de données (≈ 1 min, sans GPU ni internet).
`00_check.py` doit afficher `DINOv3 OK`, `gradient w.r.t. the pixels OK` et `check OK`.

## 1. Les données (étape 2)

```powershell
python scripts/01_download.py --verify
```

29,5 Go depuis Zenodo, dans `data\plantnet_300K.zip` (il faut ≈ 35 Go libres). **Si le téléchargement s'arrête,
relance la même commande : il reprend où il en était.** On ne dézippe pas : les scripts lisent le zip directement.

```powershell
python scripts/02_taxonomy.py
```

Environ 10 minutes : cherche le règne, l'embranchement, la classe, l'ordre, la famille et le genre de chaque espèce
dans GBIF, et écrit `data\plantnet_taxonomy.csv`. **Committe ce fichier** (il est petit).

## 2. Petit pipeline complet sur les chênes (étapes 1 à 4, ≈ 15 min)

```powershell
python scripts/03_features.py --subset oak --profile rtx2060
python scripts/04_probe.py --subset oak --profile rtx2060
python scripts/05_attack.py --subset oak --method cw --goal species --n-images 40 --profile rtx2060
python scripts/06_report.py
```

Regarde `results\tables\attacks.md` (`Ctrl+Shift+V` dans VS Code) et `results\figures\examples_oak_cw_species.png`.

## 3. Reproduire BioBench : F1 = 43,0 (étape 3)

```powershell
python scripts/03_features.py --subset full --profile rtx2060
python scripts/04_probe.py --subset full --profile rtx2060
```

La première commande calcule les embeddings des ≈ 275 000 images train + val (≈ 30-60 min, **reprenable** : les
paquets de 10 000 images déjà faits sont gardés). Ensuite, les sous-ensembles (`oak`, `top50`) sont filtrés à partir
de ces embeddings, sans GPU. La seconde affiche `BioBench reference: macro F1 0.430 -> ours 0.xxx`.

## 4. Attaques (étapes 4 et 5)

Une commande = un « run », sauvegardé dans `outputs\attacks\<subset>_<méthode>_<but>\` (images originales et
attaquées + `results.csv`). Chaque run est reprenable.

**Étape 4 — juste se tromper d'espèce, avec le plus petit bruit possible :**

```powershell
python scripts/05_attack.py --subset full --method cw --goal species --profile rtx2060
python scripts/05_attack.py --subset full --method pgd --goal species --profile rtx2060
```

`cw` (Carlini-Wagner, Adam) cherche le bruit minimal ; `pgd` mesure le taux de réussite pour des budgets fixes
(ε = 0,5, 1, 2, 4, 8 sur 255 par pixel). Compte 15-30 min par run de 200 images.

**Étape 5 — viser un niveau de la hiérarchie :**

```powershell
python scripts/05_attack.py --subset full --method cw --goal within:genus --profile rtx2060
python scripts/05_attack.py --subset full --method cw --goal escape:genus --profile rtx2060
python scripts/05_attack.py --subset full --method cw --goal escape:family --profile rtx2060
python scripts/05_attack.py --subset full --method cw --goal escape:order --profile rtx2060
python scripts/05_attack.py --subset full --method cw --goal escape:class --profile rtx2060
```

`within:genus` = mauvaise espèce mais bon genre ; `escape:family` = une espèce d'une autre famille, etc.

**Tableaux et figures :**

```powershell
python scripts/06_report.py
```

→ `results\tables\attacks.md` (taux de réussite, taille du bruit : L2, L∞, PSNR, SSIM, LPIPS),
`results\tables\hierarchy.md` (étape 5), `results\figures\` (courbe PGD, tailles de bruit, exemples).

## 5. Perceptibilité humaine (chacun, ≈ 10 min)

```powershell
python scripts/08_perceptibility.py annotate --run full_cw_species --annotator prenom
python scripts/08_perceptibility.py report --run full_cw_species
```

Le navigateur montre l'image originale et l'image attaquée côte à côte, dans un ordre aléatoire : il faut dire
laquelle a été modifiée. Un score proche de 50 % veut dire que le bruit est invisible.

## 6. Optionnel

```powershell
python scripts/07_transfer_bioclip.py --subset full --run full_cw_species
python scripts/06_report.py --fid
```

Le premier mesure si les attaques trompent aussi BioCLIP (qu'elles n'ont jamais vu). Le second calcule le FID
(il faut d'abord `pip install torch-fidelity`).

**Étape 6 (API Pl@ntNet)** : non implémentée. Envoyer volontairement des images trompeuses au service en ligne de
Pl@ntNet doit d'abord être validé par l'équipe enseignante (et si besoin par Pl@ntNet), conditions d'utilisation de
l'API en main.

## Le notebook

`notebooks\project.ipynb` suit les étapes 1 à 5 et affiche les résultats ; c'est celui à partager avec Gert. Dans VS
Code : ouvre-le, choisis le noyau `.venv` en haut à droite, puis *Run All*.

## Ce qui va dans git

Le code, `data\plantnet_taxonomy.csv`, `results\` (tableaux et figures). **Pas** le zip, ni `outputs\` (des Go
d'embeddings et d'images) : c'est réglé dans `.gitignore`.

## Si quelque chose casse

| Message | Solution |
|---|---|
| `DINOv3 weights are gated` / `401` | accepter la licence sur la page du modèle, puis `hf auth login` |
| `CUDA out of memory` | `--set attack.batch_size=4` ou `--set encoder.batch_size=32` |
| `... is not complete: run scripts/03_features.py first` | lancer l'étape 03 pour ce `--subset` |
| téléchargement coupé | relancer `python scripts/01_download.py` |
| autre | envoyer les 20 dernières lignes affichées |
