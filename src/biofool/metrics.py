"""How visible is E? Per-image distances between the original image and the attacked one (pixels in [0, 1])."""

from __future__ import annotations

import torch


def l2(x, adv) -> torch.Tensor:
    return (adv - x).flatten(1).norm(dim=1)


def linf_255(x, adv) -> torch.Tensor:
    return (adv - x).abs().flatten(1).max(1).values * 255


def psnr(x, adv) -> torch.Tensor:
    mse = ((adv - x) ** 2).flatten(1).mean(1).clamp_min(1e-12)
    return 10 * torch.log10(1 / mse)


def ssim(x, adv) -> torch.Tensor:
    """Structural similarity (1 = identical)."""
    from torchmetrics.functional.image import structural_similarity_index_measure
    return structural_similarity_index_measure(adv, x, data_range=1.0, reduction="none")


class LPIPS:
    """Learned perceptual distance (Zhang et al. 2018; 0 = identical, about 0.1 starts to be visible).
    Optional: needs `pip install lpips` and downloads AlexNet weights the first time."""

    def __init__(self, device):
        import lpips
        self.net = lpips.LPIPS(net="alex", verbose=False).to(device).eval()

    @torch.no_grad()
    def __call__(self, x, adv) -> torch.Tensor:
        return self.net(x * 2 - 1, adv * 2 - 1).flatten()


def fid(real: torch.Tensor, fake: torch.Tensor, device) -> float:
    """Frechet Inception Distance between two SETS of images (needs `pip install torch-fidelity`). Only meaningful
    with a few hundred images or more."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    m = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    for i in range(0, len(real), 32):
        m.update(real[i:i + 32].to(device), real=True)
        m.update(fake[i:i + 32].to(device), real=False)
    return float(m.compute())
