#!/usr/bin/env bash
set -euo pipefail

: "${SELF_CHECKPOINT:?self checkpoint required}"
kvtraj-split-eval --input data/examples/edit_eval.jsonl --output-dir outputs/eval_splits --seed 43
kvtraj-edit --config configs/exp3_self_edit.yaml

