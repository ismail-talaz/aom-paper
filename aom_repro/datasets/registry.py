from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Callable

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


@dataclass(frozen=True)
class DatasetBundle:
    name: str
    classes: list[str]
    loader: DataLoader
    prompt_template: str


DatasetBuilder = Callable[[dict], DatasetBundle]
_REGISTRY: dict[str, DatasetBuilder] = {}


def register_dataset(name: str) -> Callable[[DatasetBuilder], DatasetBuilder]:
    def decorator(builder: DatasetBuilder) -> DatasetBuilder:
        _REGISTRY[name] = builder
        return builder

    return decorator


def build_dataset(config: dict) -> DatasetBundle:
    name = config["name"].lower()
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"Unknown dataset '{name}'. Available datasets: {available}")
    return _REGISTRY[name](config)


def image_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.Lambda(lambda image: image.convert("RGB")),
            transforms.ToTensor(),
        ]
    )


def make_loader(dataset: Dataset, config: dict) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(config.get("batch_size", 10)),
        shuffle=False,
        num_workers=int(config.get("num_workers", 2)),
        pin_memory=torch.cuda.is_available(),
    )


def normalize_class_name(name: str) -> str:
    return str(name).replace("_", " ").replace("-", " ").strip()


def _load_hf_dataset(config: dict):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install the Hugging Face datasets package first: pip install datasets") from exc

    kwargs = {}
    if config.get("cache_dir"):
        kwargs["cache_dir"] = config["cache_dir"]
    if config.get("trust_remote_code") is not None:
        kwargs["trust_remote_code"] = bool(config["trust_remote_code"])

    return load_dataset(
        config["hf_path"],
        config.get("hf_name"),
        split=config.get("split", "test"),
        **kwargs,
    )


def _resolve_wordnet_ids(names: list[str], config: dict) -> list[str]:
    if config.get("hf_path") != "zh-plus/tiny-imagenet":
        return names
    if not names or not all(re.fullmatch(r"n\d{8}", name) for name in names):
        return names

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return names

    try:
        classes_path = hf_hub_download(
            repo_id="zh-plus/tiny-imagenet",
            filename="classes.py",
            repo_type="dataset",
            cache_dir=config.get("cache_dir"),
        )
        text = open(classes_path, "r", encoding="utf-8").read()
        mapping_text = text[text.index("{") : text.rindex("}") + 1]
        mapping = ast.literal_eval(mapping_text)
    except (OSError, ValueError, SyntaxError):
        return names

    resolved = []
    for name in names:
        human_name = mapping.get(name, name)
        resolved.append(human_name.split(",", maxsplit=1)[0])
    return resolved


def _infer_class_names(hf_dataset, label_column: str, config: dict) -> list[str]:
    if config.get("class_names"):
        return [normalize_class_name(name) for name in config["class_names"]]

    label_feature = hf_dataset.features.get(label_column)
    names = getattr(label_feature, "names", None)
    if names:
        return [normalize_class_name(name) for name in _resolve_wordnet_ids(names, config)]

    unique_labels = sorted(set(hf_dataset[label_column]))
    return [str(label) for label in unique_labels]


def _select_max_samples(hf_dataset, label_column: str, config: dict):
    max_samples = config.get("max_samples")
    if not max_samples:
        return hf_dataset

    max_samples = min(int(max_samples), len(hf_dataset))
    if config.get("sample_strategy") != "stratified":
        return hf_dataset.select(range(max_samples))

    labels = list(map(int, hf_dataset[label_column]))
    by_label: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        by_label.setdefault(label, []).append(index)

    selected = []
    round_index = 0
    label_ids = sorted(by_label)
    while len(selected) < max_samples:
        added = False
        for label in label_ids:
            indices = by_label[label]
            if round_index < len(indices):
                selected.append(indices[round_index])
                added = True
                if len(selected) == max_samples:
                    break
        if not added:
            break
        round_index += 1

    return hf_dataset.select(selected)


class HuggingFaceImageDataset(Dataset):
    def __init__(
        self,
        hf_dataset,
        image_column: str,
        label_column: str,
        transform: transforms.Compose,
    ) -> None:
        self.hf_dataset = hf_dataset
        self.image_column = image_column
        self.label_column = label_column
        self.transform = transform

    def __len__(self) -> int:
        return len(self.hf_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.hf_dataset[int(index)]
        image = row[self.image_column]
        label = int(row[self.label_column])
        return self.transform(image), label


@register_dataset("hf_image_classification")
def build_hf_image_classification(config: dict) -> DatasetBundle:
    hf_dataset = _load_hf_dataset(config)
    image_column = config.get("image_column", "image")
    label_column = config.get("label_column", "label")
    classes = _infer_class_names(hf_dataset, label_column, config)
    hf_dataset = _select_max_samples(hf_dataset, label_column, config)
    dataset = HuggingFaceImageDataset(hf_dataset, image_column, label_column, image_transform())
    return DatasetBundle(
        name=config.get("display_name", config["hf_path"].split("/")[-1]),
        classes=classes,
        loader=make_loader(dataset, config),
        prompt_template=config.get("prompt_template", "a photo of a {}"),
    )


@register_dataset("cifar10")
def build_cifar10(config: dict) -> DatasetBundle:
    config = {
        "hf_path": "uoft-cs/cifar10",
        "split": "test",
        "image_column": "img",
        "label_column": "label",
        "display_name": "cifar10",
        **config,
        "name": "hf_image_classification",
    }
    return build_hf_image_classification(config)


@register_dataset("oxfordpets")
def build_oxfordpets(config: dict) -> DatasetBundle:
    config = {
        "hf_path": "timm/oxford-iiit-pet",
        "split": "test",
        "image_column": "image",
        "label_column": "label",
        "display_name": "oxfordpets",
        **config,
        "name": "hf_image_classification",
    }
    return build_hf_image_classification(config)


@register_dataset("tinyimagenet")
def build_tinyimagenet(config: dict) -> DatasetBundle:
    config = {
        "hf_path": "zh-plus/tiny-imagenet",
        "split": "valid",
        "image_column": "image",
        "label_column": "label",
        "display_name": "tinyimagenet",
        **config,
        "name": "hf_image_classification",
    }
    return build_hf_image_classification(config)
