from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from aom_repro.models import ClipZeroShotClassifier


class AOMClassifier(nn.Module):
    """Anchor-guided One-step linear Movement for zero-shot CLIP."""

    def __init__(
        self,
        base: ClipZeroShotClassifier,
        sigma: float = 0.18,
        alpha: float = 1.2,
        noise_samples: int = 10,
    ) -> None:
        super().__init__()
        self.base = base
        self.sigma = float(sigma)
        self.alpha = float(alpha)
        self.noise_samples = int(noise_samples)

    def moved_features(self, images: torch.Tensor) -> torch.Tensor:
        source = self.base.encode_image(images)
        normalized_images = self.base.normalize_images(images.to(self.base.device))
        anchor_features = []

        for _ in range(self.noise_samples):
            noisy = normalized_images + torch.randn_like(normalized_images) * self.sigma
            noisy = self.base.normalize_images(
                torch.clamp(self.base.denormalize_images(noisy), 0.0, 1.0)
            )
            anchor_features.append(self.base.encode_normalized_image(noisy))

        anchor = torch.stack(anchor_features, dim=0).mean(dim=0)
        moved = (1.0 - self.alpha) * source + self.alpha * anchor
        return F.normalize(moved, dim=-1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.base.logits_from_features(self.moved_features(images))
