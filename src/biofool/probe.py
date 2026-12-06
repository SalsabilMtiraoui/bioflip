"""Step 3: logistic regression on the embeddings.

Exactly BioBench's linear probe (src/biobench/linear_probing.py): LayerNorm + Linear, soft-max cross-entropy
(= multinomial logistic regression on normalised features), AdamW (lr 3e-4, weight decay 1e-2 on the weight matrix
only), batch 2048, 10 000 steps, cosine decay to 1% of the learning rate. Evaluation: macro F1 on the val split.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn


def make_head(dim: int, n_classes: int) -> nn.Module:
    return nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, n_classes))


def train_probe(x: np.ndarray, y: np.ndarray, n_classes: int, n_steps=10_000, batch_size=2048, lr=3e-4,
                weight_decay=1e-2, device="cuda", seed=0, log=print) -> nn.Module:
    torch.manual_seed(seed)
    xt = torch.from_numpy(x.astype(np.float32)).to(device)
    yt = torch.from_numpy(y.astype(np.int64)).to(device)
    head = make_head(x.shape[1], n_classes).to(device).train()
    decay = [p for p in head.parameters() if p.ndim > 1]
    no_decay = [p for p in head.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr)
    g = torch.Generator(device="cpu").manual_seed(seed)
    perm, pos = torch.randperm(len(xt), generator=g), 0
    for step in range(n_steps):
        if pos + batch_size > len(perm):
            perm, pos = torch.randperm(len(xt), generator=g), 0
        idx = perm[pos:pos + batch_size].to(device)
        pos += batch_size
        loss = nn.functional.cross_entropy(head(xt[idx]), yt[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        cur = lr * 1e-2 + 0.5 * (lr - lr * 1e-2) * (1 + math.cos(math.pi * (step + 1) / n_steps))
        for group in opt.param_groups:
            group["lr"] = cur
        if step % max(1, n_steps // 10) == 0 or step == n_steps - 1:
            log(f"step {step:6d}/{n_steps}  loss {loss.item():.4f}")
    return head.eval()


@torch.no_grad()
def predict(head: nn.Module, x: np.ndarray, device="cuda", batch=8192) -> np.ndarray:
    out = []
    for i in range(0, len(x), batch):
        out.append(head(torch.from_numpy(x[i:i + batch].astype(np.float32)).to(device)).argmax(1).cpu())
    return torch.cat(out).numpy()


def evaluate(y_true, y_pred) -> dict:
    return {"macro_f1": float(f1_score(y_true, y_pred, average="macro")),
            "accuracy": float(accuracy_score(y_true, y_pred)), "n": int(len(y_true))}


def save_probe(path: str | Path, head: nn.Module, classes: list[str], metrics: dict, cfg: dict):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "classes": classes, "metrics": metrics, "config": dict(cfg)}, path)


def load_probe(path: str | Path, device="cuda") -> tuple[nn.Module, list[str], dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    w = ckpt["state_dict"]["1.weight"]
    head = make_head(w.shape[1], w.shape[0])
    head.load_state_dict(ckpt["state_dict"])
    return head.to(device).eval().requires_grad_(False), ckpt["classes"], ckpt["metrics"]
