from __future__ import annotations

import torch
import torch.nn.functional as F


def pgd_linf(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float = 1.0 / 255.0,
    steps: int = 10,
    step_size: float | None = None,
    random_start: bool = True,
    attack_size: int | None = None,
) -> torch.Tensor:
    """Untargeted L_inf PGD in pixel space for images scaled to [0, 1]."""
    model.eval()
    device = next(model.parameters()).device
    images = images.to(device)
    labels = labels.to(device)
    step_size = step_size if step_size is not None else epsilon / max(2 * steps, 1)
    model_images = images

    if attack_size is not None and attack_size != images.shape[-1]:
        images = F.interpolate(images, size=(attack_size, attack_size), mode="bicubic", align_corners=False)
        images = torch.clamp(images, 0.0, 1.0)

    def resize_for_model(batch: torch.Tensor) -> torch.Tensor:
        if attack_size is None or attack_size == model_images.shape[-1]:
            return batch
        resized = F.interpolate(batch, size=model_images.shape[-2:], mode="bicubic", align_corners=False)
        return torch.clamp(resized, 0.0, 1.0)

    if random_start:
        adv = images + torch.empty_like(images).uniform_(-epsilon, epsilon)
        adv = torch.clamp(adv, 0.0, 1.0)
    else:
        adv = images.clone()

    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(resize_for_model(adv)), labels)
        grad = torch.autograd.grad(loss, adv)[0]
        adv = adv + step_size * grad.sign()
        adv = torch.max(torch.min(adv, images + epsilon), images - epsilon)
        adv = torch.clamp(adv, 0.0, 1.0)

    return resize_for_model(adv).detach()
