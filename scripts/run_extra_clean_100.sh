#!/usr/bin/env bash
set -euo pipefail

DATASETS=(
  "configs/datasets/eurosat_100.yaml"
  "configs/datasets/dtd_100.yaml"
)

METHODS=("clip" "aom")
OUTPUT="results/extra_clean_100.csv"

for dataset in "${DATASETS[@]}"; do
  for method in "${METHODS[@]}"; do
    python -m aom_repro.evaluate \
      --dataset-config "${dataset}" \
      --method "${method}" \
      --attack clean \
      --output "${OUTPUT}"
  done
done
