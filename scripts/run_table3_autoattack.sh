#!/usr/bin/env bash
set -euo pipefail

DATASETS=(
  "configs/datasets/cifar10.yaml"
  "configs/datasets/tinyimagenet.yaml"
  "configs/datasets/oxfordpets.yaml"
)

METHODS=("clip" "aom")
EPSILON="0.00392156862745098"
OUTPUT="results/table3_autoattack.csv"

for dataset in "${DATASETS[@]}"; do
  for method in "${METHODS[@]}"; do
    python -m aom_repro.evaluate \
      --dataset-config "${dataset}" \
      --method "${method}" \
      --attack autoattack \
      --attack-target clip \
      --epsilon "${EPSILON}" \
      --output "${OUTPUT}"
  done
done
