#!/usr/bin/env bash
set -euo pipefail

: "${LARGE_TARGET_CHECKPOINT:?large target checkpoint required}"
: "${SMALL_SOURCE_CHECKPOINT_0:?first small checkpoint required}"
: "${SMALL_SOURCE_CHECKPOINT_1:?second small checkpoint required}"

kvtraj-split-eval --input data/examples/edit_eval.jsonl --output-dir outputs/eval_splits --seed 42
kvtraj-edit --config configs/exp2_cross_model_edit.yaml

