#!/usr/bin/env bash
set -euo pipefail

DATASETS=(
  "configs/datasets/eurosat.yaml"
  "configs/datasets/dtd.yaml"
)

METHODS=("clip" "aom")
OUTPUT="results/extra_table1_clean.csv"

for dataset in "${DATASETS[@]}"; do
  for method in "${METHODS[@]}"; do
    python -m aom_repro.evaluate \
      --dataset-config "${dataset}" \
      --method "${method}" \
      --attack clean \
      --output "${OUTPUT}"
  done
done
