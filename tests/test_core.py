import numpy as np
import pytest
import torch

from biofool.attacks import cw_attack, goal_mask, is_success, margin, pgd_attack, quantize
from biofool.data import ImageDataset, PlantNet, pixel_transform
from biofool.encoder import Classifier, DinoEncoder
from biofool.metrics import l2, linf_255, psnr, ssim
from biofool.probe import evaluate, load_probe, make_head, predict, save_probe, train_probe
from biofool.taxonomy import Hierarchy


def test_dataset_from_zip(fake_zip):
    ds = PlantNet(fake_zip)
    assert ds.is_zip and len(ds.items) == 5 * 18 and ds.binomial("100") == "Quercus robur"
    assert ds.select_species({"mode": "genus", "genera": ["Quercus"]}) == ["100", "101"]
    assert ds.select_species({"mode": "top_k", "top_k": 2}) == ["100", "101"]  # ties: first seen
    assert len(ds.select_species({"mode": "all"})) == 5
    items = ds.split("val", ["100", "200"])
    data = ImageDataset(fake_zip, items, pixel_transform(32), {"100": 0, "200": 1})
    x, y, i = data[0]
    assert x.shape == (3, 32, 32) and 0 <= x.min() and x.max() <= 1 and y in (0, 1)


def test_dataset_from_folder(fake_zip, tmp_path):
    import zipfile
    zipfile.ZipFile(fake_zip).extractall(tmp_path)
    ds = PlantNet(tmp_path)
    assert not ds.is_zip and len(ds.items) == 90 and ds.names["101"] == "Quercus ilex L."


def test_hierarchy_and_goals(taxonomy_csv):
    classes = ["100", "101", "102", "200", "201"]          # Q. robur, Q. ilex, Fagus, Rosa x2
    h = Hierarchy(classes, taxonomy_csv)
    assert h.shared_ranks(0, 0) == 7 and h.shared_ranks(0, 1) == 6 and h.shared_ranks(0, 2) == 5
    assert h.shared_ranks(0, 3) == 3                       # same class (Magnoliopsida), other order
    y = torch.tensor([0, 2])
    assert goal_mask("species", y, h, 5).tolist() == [[False, True, True, True, True], [True, True, False, True, True]]
    assert goal_mask("within:genus", y, h, 5).tolist()[0] == [False, True, False, False, False]
    assert not goal_mask("within:genus", y, h, 5)[1].any()  # Fagus is alone in its genus: not applicable
    assert goal_mask("escape:family", y, h, 5).tolist()[0] == [False, False, False, True, True]
    with pytest.raises(ValueError):
        goal_mask("escape:species", y, h, 5)


def test_margin():
    logits = torch.tensor([[3.0, 1.0, 2.0]])
    T = torch.tensor([[False, True, True]])
    assert margin(logits, T).item() == pytest.approx(1.0) and not is_success(logits, T).item()


def test_encoder_gradient(tiny_dino):
    enc = DinoEncoder(str(tiny_dino), [0.5] * 3, [0.25] * 3)
    x = torch.rand(2, 3, 64, 64, requires_grad=True)
    z = enc(x)
    assert z.shape == (2, 32)
    z.sum().backward()
    assert x.grad is not None and x.grad.abs().sum() > 0
    assert not any(p.requires_grad for p in enc.parameters())   # the encoder is frozen


def test_probe_learns_and_roundtrips(tmp_path):
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(4, 16)) * 3
    y = rng.integers(0, 4, 400)
    x = centers[y] + rng.normal(size=(400, 16))
    head = train_probe(x, y, 4, n_steps=300, batch_size=64, lr=0.01, device="cpu", log=lambda *_: None)
    m = evaluate(y, predict(head, x, "cpu"))
    assert m["macro_f1"] > 0.95
    save_probe(tmp_path / "p.pt", head, ["a", "b", "c", "d"], m, {})
    head2, classes, m2 = load_probe(tmp_path / "p.pt", "cpu")
    assert classes == ["a", "b", "c", "d"] and np.array_equal(predict(head2, x, "cpu"), predict(head, x, "cpu"))


def _toy_model():
    """A fixed random classifier on 3x16x16 images (no training needed to test the attacks)."""
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(768, 5)).eval().requires_grad_(False)


def test_cw_finds_small_perturbations():
    model = _toy_model()
    x = torch.rand(6, 3, 16, 16)
    y = model(x).argmax(1)
    T = torch.arange(5)[None] != y[:, None]
    adv, ok = cw_attack(model, x, T, steps=100, lr=0.05, search_steps=4)
    assert ok.all()
    assert is_success(model(adv), T).all()
    assert (adv >= 0).all() and (adv <= 1).all()
    assert l2(x, adv).max() < 3.0                        # far smaller than the image norm (~16)
    assert ssim(x, adv).min() > 0.5 and (psnr(x, adv) > 20).all()


def test_pgd_success_grows_with_budget():
    model = _toy_model()
    x = torch.rand(16, 3, 16, 16)
    y = model(x).argmax(1)
    T = torch.arange(5)[None] != y[:, None]
    rates = []
    for eps in (0.2 / 255, 32 / 255):
        adv, ok = pgd_attack(model, x, T, eps, steps=20)
        assert (linf_255(x, adv) <= eps * 255 + 1e-3).all()
        rates.append(ok.float().mean().item())
    assert rates[1] >= rates[0] and rates[1] == 1.0
    assert torch.equal(quantize(torch.tensor([0.1234])), torch.round(torch.tensor([0.1234]) * 255) / 255)


def test_full_classifier_is_differentiable(tiny_dino):
    model = Classifier(DinoEncoder(str(tiny_dino), [0.5] * 3, [0.25] * 3), make_head(32, 5)).eval()
    x = torch.rand(2, 3, 64, 64)
    T = torch.ones(2, 5, dtype=torch.bool)
    T[:, 0] = False
    adv, ok = pgd_attack(model, x, T, 8 / 255, steps=3)
    assert adv.shape == x.shape
