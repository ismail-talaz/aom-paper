#!/usr/bin/env bash
set -euo pipefail

DATASET="${1:-configs/datasets/cifar10.yaml}"

for sigma in 0.08 0.12 0.18; do
  for alpha in 1.0 1.2 1.4; do
    python -m aom_repro.evaluate \
      --dataset-config "${DATASET}" \
      --method aom \
      --attack pgd \
      --pgd-steps 10 \
      --epsilon 0.00392156862745098 \
      --sigma "${sigma}" \
      --alpha "${alpha}" \
      --output results/sigma_alpha_sweep.csv
  done
done

