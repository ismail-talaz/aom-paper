#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt

python - <<'PY'
import importlib.util

packages = [
    "torch",
    "torchvision",
    "open_clip",
    "datasets",
    "huggingface_hub",
    "autoattack",
    "yaml",
    "pandas",
    "tqdm",
]

missing = [name for name in packages if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"Missing packages after setup: {', '.join(missing)}")

print("Environment setup complete.")
PY
