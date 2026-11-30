#!/usr/bin/env bash
# Runs the whole pipeline. Extra options are passed on, e.g.:  bash run.sh --no-tuning
set -euo pipefail
cd "$(dirname "$0")"
python src/main.py --config src/config.yaml "$@"
