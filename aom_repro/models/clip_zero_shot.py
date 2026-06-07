from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

import open_clip


class ClipZeroShotClassifier(nn.Module):
    """CLIP classifier that accepts unnormalized image tensors in [0, 1]."""

    def __init__(
        self,
        class_names: list[str],
        prompt_template: str,
        model_name: str = "ViT-B-32-quickgelu",
        pretrained: str = "openai",
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model.eval().to(self.device)
        for param in self.model.parameters():
            param.requires_grad_(False)

        tokenizer = open_clip.get_tokenizer(model_name)
        prompts = [prompt_template.format(name) for name in class_names]
        tokens = tokenizer(prompts).to(self.device)

        with torch.no_grad():
            text_features = self.model.encode_text(tokens)
            text_features = F.normalize(text_features, dim=-1)

        self.register_buffer("text_features", text_features)
        self.register_buffer(
            "mean",
            torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.logit_scale = 100.0

    def normalize_images(self, images: torch.Tensor) -> torch.Tensor:
        return (images - self.mean) / self.std

    def denormalize_images(self, images: torch.Tensor) -> torch.Tensor:
        return images * self.std + self.mean

    def encode_normalized_image(self, images: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        images = images.to(self.device)
        encoded = self.model.encode_image(images)
        return F.normalize(encoded, dim=-1) if normalize else encoded

    def encode_image(self, images: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        images = images.to(self.device)
        return self.encode_normalized_image(self.normalize_images(images), normalize=normalize)

    def logits_from_features(self, image_features: torch.Tensor) -> torch.Tensor:
        image_features = F.normalize(image_features, dim=-1)
        return self.logit_scale * image_features @ self.text_features.T

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.logits_from_features(self.encode_image(images))
