#!/usr/bin/env bash
set -euo pipefail

: "${SMALL_CHECKPOINTS:?colon-separated small checkpoints required}"
: "${LARGE_CHECKPOINTS:?colon-separated large checkpoints required}"

IFS=':' read -r -a small_checkpoints <<< "${SMALL_CHECKPOINTS}"
IFS=':' read -r -a large_checkpoints <<< "${LARGE_CHECKPOINTS}"
if [[ ${#small_checkpoints[@]} -ne ${#large_checkpoints[@]} ]]; then
  echo "Checkpoint lists must have equal lengths" >&2
  exit 2
fi
checkpoint_labels=()
if [[ -n "${CHECKPOINT_LABELS:-}" ]]; then
  IFS=':' read -r -a checkpoint_labels <<< "${CHECKPOINT_LABELS}"
  if [[ ${#checkpoint_labels[@]} -ne ${#small_checkpoints[@]} ]]; then
    echo "CHECKPOINT_LABELS must match the checkpoint-list lengths" >&2
    exit 2
  fi
fi

exp1_output_root="${EXP1_OUTPUT_ROOT:-outputs/exp1}"
extract_config="${EXTRACT_CONFIG:-configs/extract_kv.yaml}"
mapper_config="${MAPPER_CONFIG:-configs/fit_mapper.yaml}"
extraction_timeout_seconds="${EXTRACTION_TIMEOUT_SECONDS:-21600}"
mkdir -p "${exp1_output_root}"
labels=()
mappers=()
for index in "${!small_checkpoints[@]}"; do
  if [[ ${#checkpoint_labels[@]} -gt 0 ]]; then
    label="${checkpoint_labels[$index]}"
  else
    label=$(printf 'pair_%03d' "${index}")
  fi
  labels+=("${label}")
  export BASE_MODEL_OVERRIDE="${SMALL_BASE_MODEL_OVERRIDE:-${QWEN_SMALL_MODEL:-}}"
  export TOKENIZER_SOURCE="${SMALL_TOKENIZER_SOURCE:-${BASE_MODEL_OVERRIDE}}"
  export MODEL_CHECKPOINT="${small_checkpoints[$index]}"
  export KV_OUTPUT="${exp1_output_root}/${label}_small_kv"
  echo "[progress] pair=${label} stage=extract_small checkpoint=${MODEL_CHECKPOINT}"
  timeout --signal=TERM --kill-after=60s "${extraction_timeout_seconds}" \
    python -m kvtrajectory.cli.extract_kv --config "${extract_config}"
  export SOURCE_KV="${KV_OUTPUT}"

  export BASE_MODEL_OVERRIDE="${LARGE_BASE_MODEL_OVERRIDE:-${QWEN_LARGE_MODEL:-}}"
  export TOKENIZER_SOURCE="${LARGE_TOKENIZER_SOURCE:-${BASE_MODEL_OVERRIDE}}"
  export MODEL_CHECKPOINT="${large_checkpoints[$index]}"
  export KV_OUTPUT="${exp1_output_root}/${label}_large_kv"
  echo "[progress] pair=${label} stage=extract_large checkpoint=${MODEL_CHECKPOINT}"
  timeout --signal=TERM --kill-after=60s "${extraction_timeout_seconds}" \
    python -m kvtrajectory.cli.extract_kv --config "${extract_config}"
  export TARGET_KV="${KV_OUTPUT}"

  export MAPPER_OUTPUT="${exp1_output_root}/${label}_mapper"
  echo "[progress] pair=${label} stage=fit_mapper"
  python -m kvtrajectory.cli.fit_mapper --config "${mapper_config}"
  mappers+=("${MAPPER_OUTPUT}")
done

python -m kvtrajectory.cli.analyze_trajectory \
  --labels "${labels[@]}" \
  --mappers "${mappers[@]}" \
  --output-dir "${exp1_output_root}/trajectory_analysis"

