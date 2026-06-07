from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

from aom_repro.attacks import pgd_linf
from aom_repro.config import load_yaml
from aom_repro.datasets import build_dataset
from aom_repro.methods import AOMClassifier
from aom_repro.models import ClipZeroShotClassifier


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> int:
    return int((logits.argmax(dim=-1) == labels).sum().item())


def build_method(args: argparse.Namespace, class_names: list[str], prompt_template: str) -> torch.nn.Module:
    base = ClipZeroShotClassifier(
        class_names=class_names,
        prompt_template=prompt_template,
        model_name=args.model_name,
        pretrained=args.pretrained,
        device=args.device,
    )
    if args.method == "clip":
        return base
    if args.method == "aom":
        return AOMClassifier(base, sigma=args.sigma, alpha=args.alpha, noise_samples=args.noise_samples)
    raise ValueError(f"Unknown method: {args.method}")


def evaluate_clean(model: torch.nn.Module, loader: torch.utils.data.DataLoader, device: str) -> tuple[int, int]:
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for images, labels in tqdm(loader, desc="clean"):
            images = images.to(device)
            labels = labels.to(device)
            correct += accuracy(model(images), labels)
            total += labels.numel()
    return correct, total


def evaluate_pgd(
    model: torch.nn.Module,
    attack_model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
    epsilon: float,
    steps: int,
    step_size: float | None,
    random_start: bool,
    attack_size: int | None,
) -> tuple[int, int]:
    correct = 0
    total = 0
    model.eval()
    attack_model.eval()
    for images, labels in tqdm(loader, desc=f"pgd-{steps}"):
        images = images.to(device)
        labels = labels.to(device)
        adv = pgd_linf(
            attack_model,
            images,
            labels,
            epsilon=epsilon,
            steps=steps,
            step_size=step_size,
            random_start=random_start,
            attack_size=attack_size,
        )
        with torch.no_grad():
            correct += accuracy(model(adv), labels)
        total += labels.numel()
    return correct, total


def evaluate_autoattack(
    model: torch.nn.Module,
    attack_model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
    epsilon: float,
) -> tuple[int, int]:
    try:
        from autoattack import AutoAttack
    except ImportError as exc:
        raise RuntimeError("AutoAttack is not installed. Install requirements.txt first.") from exc

    adversary = AutoAttack(attack_model, norm="Linf", eps=epsilon, version="standard")
    correct = 0
    total = 0
    model.eval()
    attack_model.eval()

    for images, labels in tqdm(loader, desc="autoattack"):
        images = images.to(device)
        labels = labels.to(device)
        adv = adversary.run_standard_evaluation(images, labels, bs=images.shape[0])
        with torch.no_grad():
            correct += accuracy(model(adv), labels)
        total += labels.numel()
    return correct, total


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CLIP/AOM on a registered dataset.")
    parser.add_argument("--dataset-config", required=True, help="Path to dataset YAML config.")
    parser.add_argument("--method", choices=["clip", "aom"], default="aom")
    parser.add_argument("--attack", choices=["clean", "pgd", "autoattack"], default="clean")
    parser.add_argument("--attack-target", choices=["clip", "method"], default="clip")
    parser.add_argument("--model-name", default="ViT-B-32-quickgelu")
    parser.add_argument("--pretrained", default="openai")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epsilon", type=float, default=1.0 / 255.0)
    parser.add_argument("--pgd-steps", type=int, default=10)
    parser.add_argument("--pgd-step-size", type=float, default=None)
    parser.add_argument("--no-random-start", action="store_true")
    parser.add_argument("--attack-input-size", type=int, default=None)
    parser.add_argument("--sigma", type=float, default=0.18)
    parser.add_argument("--alpha", type=float, default=1.2)
    parser.add_argument("--noise-samples", type=int, default=10)
    parser.add_argument("--output", default="results/results.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_config = load_yaml(args.dataset_config)
    attack_input_size = args.attack_input_size
    if attack_input_size is None and dataset_config.get("attack_input_size"):
        attack_input_size = int(dataset_config["attack_input_size"])
    pgd_step_size = args.pgd_step_size
    if pgd_step_size is None:
        pgd_step_size = args.epsilon / max(2 * args.pgd_steps, 1)
    bundle = build_dataset(dataset_config)
    model = build_method(args, bundle.classes, bundle.prompt_template).to(args.device)

    attack_model = model
    if args.attack_target == "clip" and args.method != "clip":
        attack_model = model.base

    if args.attack == "clean":
        correct, total = evaluate_clean(model, bundle.loader, args.device)
    elif args.attack == "pgd":
        correct, total = evaluate_pgd(
            model,
            attack_model,
            bundle.loader,
            args.device,
            args.epsilon,
            args.pgd_steps,
            pgd_step_size,
            not args.no_random_start,
            attack_input_size,
        )
    else:
        correct, total = evaluate_autoattack(model, attack_model, bundle.loader, args.device, args.epsilon)

    row = {
        "dataset": bundle.name,
        "method": args.method,
        "attack": args.attack,
        "attack_target": args.attack_target,
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
        "epsilon": args.epsilon,
        "pgd_step_size": pgd_step_size if args.attack == "pgd" else None,
        "random_start": not args.no_random_start if args.attack == "pgd" else None,
        "sigma": args.sigma if args.method == "aom" else None,
        "alpha": args.alpha if args.method == "aom" else None,
        "noise_samples": args.noise_samples if args.method == "aom" else None,
        "attack_input_size": attack_input_size,
        "dataset_config": str(args.dataset_config),
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([row])
    if output.exists():
        frame = pd.concat([pd.read_csv(output), frame], ignore_index=True)
    frame.to_csv(output, index=False)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
