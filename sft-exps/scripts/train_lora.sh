#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

cd "${REPO_DIR}"
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" train.py configs/train_precond_full.json
