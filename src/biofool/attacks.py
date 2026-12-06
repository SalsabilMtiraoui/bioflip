"""Steps 4 and 5: adversarial perturbations E such that classifier(Image + E) is wrong, with ||E|| small.

Goal of an attack = a set T of "success" classes for each image (step 5 = choosing T with the taxonomy):
    species          T = every class except the true one                    (step 4: just be wrong)
    escape:<rank>    T = classes from another <rank> than the true one     (e.g. escape:family = wrong family)
    within:<rank>    T = other species of the SAME <rank> than the true one (e.g. within:genus = wrong species,
                         right genus: the error stays low in the tree)
Success = the predicted class is in T. Both attacks minimise the margin
    f(x) = max_{j not in T} z_j - max_{j in T} z_j      (negative = success; z = logits)

cw   Carlini & Wagner L2 (the standard strong attack recommended by Tramer et al., "On Adaptive Attacks to
     Adversarial Example Defenses", 2020): minimise ||E||_2^2 + c * max(f, -kappa) with Adam, the image kept in
     [0, 1] by the change of variable x = (tanh(w) + 1) / 2, and a binary search on c per image.
pgd  Projected gradient descent with a fixed L_inf budget eps (Madry et al., 2018): the success rate as a function
     of eps measures how small a perturbation can be.
"""

from __future__ import annotations

import torch

from .taxonomy import RANKS, Hierarchy


def goal_mask(goal: str, y: torch.Tensor, hier: Hierarchy, n_classes: int) -> torch.Tensor:
    """[B, n_classes] boolean: which predictions count as a success for each image."""
    device = y.device
    classes = torch.arange(n_classes, device=device)
    if goal == "species":
        return classes[None, :] != y[:, None]
    kind, _, rank = goal.partition(":")
    if rank not in RANKS[:-1]:
        raise ValueError(f"goal {goal!r}: rank must be one of {RANKS[:-1]}")
    g = torch.as_tensor(hier.groups[rank], device=device)
    same = g[None, :] == g[y][:, None]
    if kind == "escape":
        return ~same
    if kind == "within":
        return same & (classes[None, :] != y[:, None])
    raise ValueError(f"unknown goal {goal!r}")


def margin(logits: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """max over non-success classes minus max over success classes (< 0 means success)."""
    neg = torch.finfo(logits.dtype).min
    best_in = logits.masked_fill(~T, neg).max(1).values
    best_out = logits.masked_fill(T, neg).max(1).values
    return best_out - best_in


def is_success(logits: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    return T[torch.arange(len(T), device=T.device), logits.argmax(1)]


def cw_attack(model, x: torch.Tensor, T: torch.Tensor, steps=200, lr=0.01, c_init=1.0, search_steps=5, kappa=0.0,
              autocast=False):
    """Carlini-Wagner L2. Returns (x_adv, success): the smallest successful perturbation found for each image
    (x_adv = x where the attack failed)."""
    B = len(x)
    c = torch.full((B,), float(c_init), device=x.device)
    lower = torch.zeros(B, device=x.device)
    upper = torch.full((B,), 1e10, device=x.device)
    best_l2 = torch.full((B,), float("inf"), device=x.device)
    best = x.clone()
    w0 = torch.atanh((x * 2 - 1).clamp(-1 + 1e-6, 1 - 1e-6))
    for _ in range(search_steps):
        w = w0.clone().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)
        found = torch.zeros(B, dtype=torch.bool, device=x.device)
        for _ in range(steps):
            adv = (torch.tanh(w) + 1) / 2
            with torch.autocast(x.device.type, dtype=torch.float16, enabled=autocast):
                logits = model(adv).float()
            f = margin(logits, T)
            l2 = ((adv - x) ** 2).flatten(1).sum(1)
            loss = (l2 + c * f.clamp(min=-kappa)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                ok = is_success(logits, T)
                better = ok & (l2 < best_l2)
                best_l2 = torch.where(better, l2.detach(), best_l2)
                best[better] = adv.detach()[better]
                found |= ok
        # binary search: success -> try a smaller c (smaller perturbation); failure -> larger c
        upper = torch.where(found, torch.minimum(upper, c), upper)
        lower = torch.where(found, lower, torch.maximum(lower, c))
        c = torch.where(upper < 1e9, (lower + upper) / 2, c * 10)
    return best, torch.isfinite(best_l2)


def pgd_attack(model, x: torch.Tensor, T: torch.Tensor, eps: float, steps=50, rel_step=0.25, autocast=False):
    """L_inf PGD with budget eps (pixels in [0, 1]). Returns (x_adv, success); keeps the first successful image."""
    alpha = rel_step * eps
    delta = (torch.rand_like(x) * 2 - 1) * eps
    delta = ((x + delta).clamp(0, 1) - x).requires_grad_(True)
    best = x.clone()
    done = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    for _ in range(steps):
        adv = x + delta
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=autocast):
            logits = model(adv).float()
        f = margin(logits, T)
        grad, = torch.autograd.grad(f.sum(), delta)
        with torch.no_grad():
            ok = is_success(logits, T) & ~done
            best[ok] = adv.detach()[ok]
            done |= ok
            delta -= alpha * grad.sign()
            delta.clamp_(-eps, eps)
            delta.copy_((x + delta).clamp(0, 1) - x)
    with torch.no_grad():  # the last iterate may succeed too
        adv = x + delta
        ok = is_success(model(adv).float(), T) & ~done
        best[ok] = adv[ok]
        done |= ok
    return best, done


def quantize(x: torch.Tensor) -> torch.Tensor:
    """What survives saving as an 8-bit PNG: attacks are re-checked on this image."""
    return torch.round(x * 255) / 255
