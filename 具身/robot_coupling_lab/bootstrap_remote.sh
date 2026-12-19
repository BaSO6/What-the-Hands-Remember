#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs vendor models datasets runs manifests
if [[ ! -x .venv/bin/python ]]; then
  /home/ma-user/anaconda3/envs/python-3.9.11/bin/python -m venv .venv
fi
.venv/bin/python -m pip install --upgrade 'pip<26' 'setuptools<81' wheel
.venv/bin/python -m pip install -r requirements-runtime.txt
.venv/bin/python prepare_assets.py
.venv/bin/python -m pip install --no-deps -e vendor/LIBERO
.venv/bin/python -m pip freeze > manifests/pip-freeze.txt
touch manifests/bootstrap.complete
