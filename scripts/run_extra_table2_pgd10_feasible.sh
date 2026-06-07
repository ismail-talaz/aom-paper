#!/usr/bin/env bash
set -euo pipefail

PGD_EPSILON="0.00392156862745098"
PGD_STEP_SIZE="0.000196078431372549"
OUTPUT="results/extra_table2_pgd10_feasible.csv"

# Full DTD PGD-10 with the same adaptive AOM setting used in the main Table 2.
for method in clip aom; do
  attack_target="clip"
  if [[ "${method}" == "aom" ]]; then
    attack_target="method"
  fi

  python -m aom_repro.evaluate \
    --dataset-config configs/datasets/dtd.yaml \
    --method "${method}" \
    --attack pgd \
    --attack-target "${attack_target}" \
    --pgd-steps 10 \
    --epsilon "${PGD_EPSILON}" \
    --pgd-step-size "${PGD_STEP_SIZE}" \
    --output "${OUTPUT}"
done

# EuroSAT CLIP is feasible on the full split. EuroSAT adaptive AOM PGD is not
# included here because 27,000 images with adaptive AOM backprop is a multi-hour
# run on a 6GB laptop GPU.
python -m aom_repro.evaluate \
  --dataset-config configs/datasets/eurosat.yaml \
  --method clip \
  --attack pgd \
  --attack-target clip \
  --pgd-steps 10 \
  --epsilon "${PGD_EPSILON}" \
  --pgd-step-size "${PGD_STEP_SIZE}" \
  --output "${OUTPUT}"
