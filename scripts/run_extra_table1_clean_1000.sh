#!/usr/bin/env bash
set -euo pipefail

OUTPUT="results/extra_table1_clean_1000.csv"

for dataset in eurosat dtd; do
  for method in clip aom; do
    python -m aom_repro.evaluate \
      --dataset-config "configs/datasets/${dataset}_1000.yaml" \
      --method "${method}" \
      --attack clean \
      --output "${OUTPUT}"
  done
done
