"""Step 1: image -> DINOv3 ViT-S/16 encoder -> embedding (384 numbers).

The encoder takes pixels in [0, 1] and normalises them itself, so that the whole chain
pixels -> encoder -> classifier is differentiable with respect to the pixels (needed by the attacks of step 4).
"""

from __future__ import annotations

import torch
from torch import nn


class DinoEncoder(nn.Module):
    def __init__(self, model_id: str, mean, std, model: nn.Module | None = None):
        super().__init__()
        if model is None:
            from transformers import AutoModel
            model = AutoModel.from_pretrained(model_id)
        self.model = model.eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    @property
    def dim(self) -> int:
        return self.model.config.hidden_size

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels [B, 3, H, W] in [0, 1] -> normalised CLS token [B, dim] (as BioBench's x_norm_cls)."""
        x = (pixels - self.mean) / self.std
        return self.model(pixel_values=x).pooler_output


def load_encoder(cfg) -> DinoEncoder:
    e = cfg.encoder
    try:
        enc = DinoEncoder(e.model_id, e.mean, e.std)
    except OSError as err:
        raise OSError(f"{err}\n\nDINOv3 weights are gated: open https://huggingface.co/{e.model_id}, accept the "
                      f"licence with your account, then run `hf auth login`.") from err
    return enc.to(cfg.device)


class Classifier(nn.Module):
    """Encoder + probe: pixels -> logits over the species. This is the model that the attacks fool."""

    def __init__(self, encoder: DinoEncoder, head: nn.Module):
        super().__init__()
        self.encoder, self.head = encoder, head

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(pixels).float())
