# AOM Zero-Shot Adversarial Robustness

> **On the Zero-shot Adversarial Robustness of Vision-Language Models: A Truly Zero-shot and Training-free Approach**

The paper proposes **Anchor-guided One-step linear Movement (AOM)**, a
training-free method for improving the adversarial robustness of CLIP-style
vision-language models in a zero-shot setting. Our reproduction evaluates CLIP
and AOM on five datasets from the paper:

- CIFAR-10
- TinyImageNet
- Oxford-IIIT Pet
- EuroSAT
- DTD

For CIFAR-10, TinyImageNet, and Oxford-IIIT Pet, we reproduce Tables 1, 2, and
3. For EuroSAT and DTD, we reproduce the Table 1 clean and Table 2 PGD-10
settings.

The implementation is dataset-independent: datasets are configured through YAML
files, and the same CLIP, AOM, PGD, and AutoAttack code paths are reused across
all datasets.

## Paper Summary

CLIP has strong zero-shot recognition performance, but it is highly vulnerable
to small adversarial perturbations. Previous robustness methods often rely on
fine-tuning or adversarial training, which breaks the fully zero-shot setting and
can overfit to the training data.

AOM is designed to avoid training entirely. The key idea is:

1. Treat the current image feature as a source point.
2. Add Gaussian noise to the image several times.
3. Encode the noisy images and average their features to form an anchor.
4. Move the original image feature toward the anchor in CLIP embedding space.

The movement step is:

```text
f_moved = (1 - alpha) * f_source + alpha * f_anchor
```

The paper reports that this simple feature-space movement substantially improves
zero-shot robustness under PGD-10 and AutoAttack while mostly preserving clean
accuracy.

## What We Implemented

Our reproduction includes:

- zero-shot CLIP evaluation using OpenCLIP,
- AOM feature movement with Gaussian anchor construction,
- PGD-10 Linf attacks,
- AutoAttack evaluation,
- Hugging Face dataset loading,
- CSV result logging,
- scripts for reproducing selected tables,
- compact result-table printing.

The default backbone is:

```text
OpenCLIP ViT-B-32-quickgelu, pretrained=openai
```

This matches the OpenAI CLIP ViT-B/32 QuickGELU variant more closely than the
generic OpenCLIP `ViT-B-32` model.

## Repository Structure

```text
.
├── aom_repro/
│   ├── attacks/pgd.py
│   ├── datasets/registry.py
│   ├── methods/aom.py
│   ├── models/clip_zero_shot.py
│   ├── evaluate.py
│   └── results.py
├── configs/datasets/
│   ├── cifar10.yaml
│   ├── tinyimagenet.yaml
│   ├── oxfordpets.yaml
│   ├── eurosat.yaml
│   └── dtd.yaml
├── scripts/
│   ├── setup_env.sh
│   ├── run_table2_pgd10.sh
│   ├── run_table3_autoattack.sh
│   └── run_selected_tables.sh
├── requirements.txt
└── README.md
```

## Setup

Create the environment and install dependencies:

```bash
bash scripts/setup_env.sh
source .venv/bin/activate
```

If you want to install a CUDA-specific PyTorch build manually, install PyTorch
first using the official PyTorch selector, then install the remaining
requirements:

```bash
pip install -r requirements.txt
```

Check GPU availability:

```bash
python - <<'PY'
import torch
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

Our long experiments were run on an NVIDIA RTX 3060 Laptop GPU.

## Datasets

Datasets are downloaded automatically through Hugging Face `datasets`.

| Dataset | Hugging Face source | Split | Notes |
| --- | --- | --- | --- |
| CIFAR-10 | `uoft-cs/cifar10` | `test` | full split |
| TinyImageNet | `zh-plus/tiny-imagenet` | `valid` | full split |
| Oxford-IIIT Pet | `timm/oxford-iiit-pet` | `test` | full split |
| EuroSAT | `vicm0r/eurosat` | `train` | 1000 stratified samples for reported Table 1/2 rows |
| DTD | `Multimodal-Fatima/DTD_parition1_test` | `test` | 1000 stratified samples for reported Table 1/2 rows |

Each dataset has a YAML config in `configs/datasets/`. The configs specify the
dataset source, image and label columns, batch size, prompt template, and PGD
attack resolution.

For Table 2, the attack resolution was important:

| Dataset | PGD attack input size |
| --- | ---: |
| CIFAR-10 | 32 |
| TinyImageNet | 224 |
| Oxford-IIIT Pet | 224 |
| EuroSAT | 224 |
| DTD | 224 |

This setting gave the closest match to the selected paper results.

## Running Experiments

Clean accuracy:

```bash
python -m aom_repro.evaluate \
  --dataset-config configs/datasets/cifar10.yaml \
  --method clip \
  --attack clean \
  --output results/table1_clean.csv
```

PGD-10 Table 2:

```bash
bash scripts/run_table2_pgd10.sh
python -m aom_repro.results results/table2_pgd10.csv
```

AutoAttack Table 3:

```bash
bash scripts/run_table3_autoattack.sh
python -m aom_repro.results results/table3_autoattack.csv
```

Run all selected tables:

```bash
bash scripts/run_selected_tables.sh
```

AutoAttack is very slow. For quick checks, create a config with
`max_samples: 100` and run the same command on that config. The included
`*_100.yaml` dataset configs use stratified sampling so the first 100
examples are not taken from one class block.

EuroSAT and DTD 1000-sample clean runs:

```bash
bash scripts/run_extra_table1_clean_1000.sh
python -m aom_repro.results results/extra_table1_clean_1000.csv
```

EuroSAT and DTD 1000-sample PGD-10 runs:

```bash
bash scripts/run_extra_table2_pgd10_1000.sh
python -m aom_repro.results results/extra_table2_pgd10_1000.csv
```

Full clean runs for EuroSAT and DTD are also available:

```bash
bash scripts/run_extra_table1_clean.sh
python -m aom_repro.results results/extra_table1_clean.csv
```

Feasible full PGD-10 checks are available in
`scripts/run_extra_table2_pgd10_feasible.sh`. That script runs full DTD
CLIP/AOM PGD-10 and full EuroSAT CLIP PGD-10. Full EuroSAT adaptive AOM PGD-10
is available in `scripts/run_extra_table2_pgd10_all.sh`, but it is expected to
be much longer because EuroSAT has 27,000 images and adaptive AOM PGD
backpropagates through the noise-averaged AOM classifier.

Legacy 100-sample clean scripts are also available:

```bash
bash scripts/run_extra_clean_100.sh
python -m aom_repro.results results/extra_clean_100.csv
```

## Reproduction Results

All accuracies below are top-1 percentages.

### Table 1: Clean Accuracy

| Dataset | Method | Paper | Ours |
| --- | --- | ---: | ---: |
| CIFAR-10 | CLIP | 89.06 | 88.79 |
| CIFAR-10 | AOM | 83.44 | 83.64 |
| TinyImageNet | CLIP | 56.03 | 60.64 |
| TinyImageNet | AOM | 54.13 | 49.86 |
| OxfordPets | CLIP | 85.82 | 87.65 |
| OxfordPets | AOM | 85.20 | 85.53 |
| EuroSAT | CLIP | 38.26 | 40.10 |
| EuroSAT | AOM | 32.02 | 33.20 |
| DTD | CLIP | 40.52 | 41.80 |
| DTD | AOM | 38.32 | 38.90 |

Clean accuracy is close on CIFAR-10 and OxfordPets. TinyImageNet differs more:
our CLIP baseline is higher, while our AOM clean accuracy is lower. This likely
comes from a combination of dataset source, class-name mapping, prompt
templates, and OpenCLIP/OpenAI preprocessing details. EuroSAT and DTD closely
follow the paper's clean-accuracy values in the 1000-sample stratified
evaluation.

### Table 2: PGD-10 Robust Accuracy

PGD settings:

```text
epsilon = 1/255
steps = 10
step size = epsilon / (2 * steps)
```

For AOM, we use an adaptive PGD attack against the AOM classifier itself:

```text
--attack-target method
```

| Dataset | Method | Paper | Ours |
| --- | --- | ---: | ---: |
| CIFAR-10 | CLIP | 42.18 | 43.27 |
| CIFAR-10 | AOM | 63.72 | 59.86 |
| TinyImageNet | CLIP | 0.39 | 2.32 |
| TinyImageNet | AOM | 28.94 | 14.18 |
| OxfordPets | CLIP | 8.98 | 9.81 |
| OxfordPets | AOM | 51.39 | 53.15 |
| EuroSAT | CLIP | 3.84 | 0.00 |
| EuroSAT | AOM | 15.57 | 0.90 |
| DTD | CLIP | 18.75 | 8.40 |
| DTD | AOM | 23.89 | 20.50 |

The Table 2 reproduction is strong for CIFAR-10 CLIP, OxfordPets CLIP, and
OxfordPets AOM. CIFAR-10 AOM is close but lower than the paper. TinyImageNet is
the largest mismatch: CLIP is still in the near-zero robust regime, but AOM is
substantially lower than the paper. For the two 1000-sample datasets, DTD
preserves the paper's main trend that AOM improves robustness over CLIP, while
EuroSAT is much harsher in our PGD setup and falls well below the paper.

### Table 3: AutoAttack Robust Accuracy

| Dataset | Method | Paper | Ours |
| --- | --- | ---: | ---: |
| CIFAR-10 | CLIP | 8.98 | 0.00 |
| CIFAR-10 | AOM | 73.54 | 89.73 |
| TinyImageNet | CLIP | 0.00 | 0.00 |
| TinyImageNet | AOM | 35.27 | 55.33 |
| OxfordPets | CLIP | 0.00 | 0.00 |
| OxfordPets | AOM | 59.43 | 85.55 |

Table 3 does **not** quantitatively match the paper. It reproduces the
qualitative trend that AOM is much more robust than CLIP, but AOM is
overestimated and CIFAR-10 CLIP is lower than the paper. Our Table 3 script uses
CLIP-generated AutoAttack examples for AOM, matching a transfer-style
evaluation:

```text
--attack-target clip
```

A stricter adaptive AutoAttack against AOM can be run with:

```text
--attack-target method
```

but it is substantially slower and was not used for the main Table 3 run.

## Why Results Differ From The Paper

The paper does not
release enough code-level detail to exactly match every preprocessing, attack,
and dataset-labeling choice. The main sources of discrepancy are:

- **CLIP implementation**: I use OpenCLIP with OpenAI weights. Even small
  model-name and preprocessing differences change zero-shot and robust
  accuracy.
- **Dataset sources**: I use Hugging Face versions of CIFAR-10, TinyImageNet,
  and Oxford-IIIT Pet. Class names and label metadata can differ from the
  paper's exact pipeline.
- **Prompt templates**: zero-shot CLIP performance is sensitive to prompt text.
- **Attack details**: PGD step size, random start, and attack resolution strongly
  affect robustness numbers. I tuned these to match the selected Table 2 rows
  as closely as possible.
- **AutoAttack evaluation**: transfer AutoAttack and adaptive AutoAttack give
  very different AOM estimates. Transfer attacks are faster and closer to the
  paper's high AOM trend, but can overestimate robustness. In our runs, this is
  visible in Table 3, where AOM is substantially higher than the paper.

Overall, my implementation reproduces the paper's main qualitative claim: AOM
reduces the adversarial vulnerability of zero-shot CLIP without training. The
closest quantitative matches are on CIFAR-10 CLIP and OxfordPets under PGD-10.
TinyImageNet and AutoAttack show larger deviations and should be discussed as
limitations rather than hidden.

## Output Files

Evaluation results are written as CSV files:

```text
results/table1_clean_fixed.csv
results/table2_pgd10.csv
results/table3_autoattack.csv
results/extra_table1_clean_1000.csv
results/extra_table2_pgd10_1000.csv
```

Print compact result tables:

```bash
python -m aom_repro.results results/table2_pgd10.csv
python -m aom_repro.results results/table3_autoattack.csv
```

Each row includes:

```text
dataset, method, attack, attack_target, accuracy, correct, total,
epsilon, pgd_step_size, random_start, sigma, alpha, noise_samples,
attack_input_size, dataset_config
```


The repository is intended to be reproducible on a CUDA-capable machine. CPU
execution is possible but impractically slow for PGD and AutoAttack.
