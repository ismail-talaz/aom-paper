#!/usr/bin/env bash
set -euo pipefail

DATASETS=(
  "configs/datasets/cifar10.yaml"
  "configs/datasets/tinyimagenet.yaml"
  "configs/datasets/oxfordpets.yaml"
)

METHODS=("clip" "aom")
PGD_EPSILON="0.00392156862745098"
PGD_STEP_SIZE="0.000196078431372549"
OUTPUT="results/table2_pgd10.csv"

for dataset in "${DATASETS[@]}"; do
  for method in "${METHODS[@]}"; do
    attack_target="clip"
    if [[ "${method}" == "aom" ]]; then
      attack_target="method"
    fi

    python -m aom_repro.evaluate \
      --dataset-config "${dataset}" \
      --method "${method}" \
      --attack pgd \
      --attack-target "${attack_target}" \
      --pgd-steps 10 \
      --epsilon "${PGD_EPSILON}" \
      --pgd-step-size "${PGD_STEP_SIZE}" \
      --output "${OUTPUT}"
  done
done
