#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON=${PYTHON:-python3.10}
"$PYTHON" -m venv .venv
INDEX=${GEOACQUIRE_PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}
.venv/bin/python -m pip install --index-url "$INDEX" -r requirements.txt || \
  .venv/bin/python -m pip install --index-url https://pypi.org/simple -r requirements.txt
.venv/bin/python -m pip install --no-deps --no-build-isolation -e .
