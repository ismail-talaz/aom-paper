#!/usr/bin/env bash
set -euo pipefail

PGD_EPSILON="0.00392156862745098"
PGD_STEP_SIZE="0.000196078431372549"
OUTPUT="results/extra_table2_pgd10_1000.csv"

for dataset in eurosat dtd; do
  for method in clip aom; do
    attack_target="clip"
    if [[ "${method}" == "aom" ]]; then
      attack_target="method"
    fi

    python -m aom_repro.evaluate \
      --dataset-config "configs/datasets/${dataset}_1000.yaml" \
      --method "${method}" \
      --attack pgd \
      --attack-target "${attack_target}" \
      --pgd-steps 10 \
      --epsilon "${PGD_EPSILON}" \
      --pgd-step-size "${PGD_STEP_SIZE}" \
      --output "${OUTPUT}"
  done
done
