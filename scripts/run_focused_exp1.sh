#!/usr/bin/env bash
set -euo pipefail

: "${SMALL_CHECKPOINTS:?colon-separated 0.6B checkpoints required}"
: "${LARGE_CHECKPOINTS:?colon-separated 14B checkpoints required}"
: "${CHECKPOINT_LABELS:?colon-separated checkpoint labels required}"
: "${CALIBRATION_DATA_PATH:?500-row prompt-only MATH calibration JSONL required}"
: "${FOCUSED_TARGET_LAYERS:?space-separated zero-based 14B target layers required}"

IFS=':' read -r -a small_checkpoints <<< "${SMALL_CHECKPOINTS}"
IFS=':' read -r -a large_checkpoints <<< "${LARGE_CHECKPOINTS}"
IFS=':' read -r -a labels <<< "${CHECKPOINT_LABELS}"
if [[ ${#small_checkpoints[@]} -ne ${#large_checkpoints[@]} || \
      ${#labels[@]} -ne ${#small_checkpoints[@]} ]]; then
  echo "Checkpoint and label lists must have equal lengths" >&2
  exit 2
fi
if [[ "${labels[0]}" != "base" ]]; then
  echo "The first focused checkpoint must be base so it can freeze top-5 layer selection" >&2
  exit 2
fi

read -r -a target_layers <<< "${FOCUSED_TARGET_LAYERS}"
output_root="${FOCUSED_OUTPUT_ROOT:-outputs/exp1_math500_focused}"
extract_config="${FOCUSED_EXTRACT_CONFIG:-configs/wolffe/exp1_math500_focused_extract.yaml}"
mapper_config="${FOCUSED_MAPPER_CONFIG:-configs/wolffe/exp1_math500_focused_mapper.yaml}"
mkdir -p "${output_root}"

mapper_paths=()
selection_manifest=""
selected_source_layers=()
for index in "${!labels[@]}"; do
  label="${labels[$index]}"
  pair_root="${output_root}/${label}"
  small_kv="${pair_root}/small_kv"
  large_kv="${pair_root}/large_kv"
  mapper="${pair_root}/mapper"
  mkdir -p "${pair_root}"

  export BASE_MODEL_OVERRIDE="${SMALL_BASE_MODEL_OVERRIDE:-${QWEN_SMALL_MODEL:-}}"
  export TOKENIZER_SOURCE="${SMALL_TOKENIZER_SOURCE:-${BASE_MODEL_OVERRIDE}}"
  export MODEL_CHECKPOINT="${small_checkpoints[$index]}"
  export KV_OUTPUT="${small_kv}"
  if [[ ! -f "${small_kv}/manifest.json" ]]; then
    echo "[focused] label=${label} stage=extract_small checkpoint=${MODEL_CHECKPOINT}"
    if [[ ${#selected_source_layers[@]} -eq 0 ]]; then
      python -m kvtrajectory.cli.extract_kv --config "${extract_config}"
    else
      python -m kvtrajectory.cli.extract_kv --config "${extract_config}" \
        --layers "${selected_source_layers[@]}"
    fi
  fi

  export BASE_MODEL_OVERRIDE="${LARGE_BASE_MODEL_OVERRIDE:-${QWEN_LARGE_MODEL:-}}"
  export TOKENIZER_SOURCE="${LARGE_TOKENIZER_SOURCE:-${BASE_MODEL_OVERRIDE}}"
  export MODEL_CHECKPOINT="${large_checkpoints[$index]}"
  export KV_OUTPUT="${large_kv}"
  if [[ ! -f "${large_kv}/manifest.json" ]]; then
    echo "[focused] label=${label} stage=extract_large checkpoint=${MODEL_CHECKPOINT}"
    python -m kvtrajectory.cli.extract_kv --config "${extract_config}" \
      --layers "${target_layers[@]}"
  fi

  export SOURCE_KV="${small_kv}"
  export TARGET_KV="${large_kv}"
  export MAPPER_OUTPUT="${mapper}"
  if [[ ! -f "${mapper}/manifest.json" ]]; then
    echo "[focused] label=${label} stage=fit_top5_mapper"
    mapper_args=(
      --config "${mapper_config}"
      --target-layers "${target_layers[@]}"
    )
    if [[ -n "${selection_manifest}" ]]; then
      mapper_args+=(--fixed-selection-manifest "${selection_manifest}")
    fi
    python -m kvtrajectory.cli.fit_focused_mapper "${mapper_args[@]}"
  fi
  mapper_paths+=("${mapper}")

  if [[ ${index} -eq 0 ]]; then
    selection_manifest="${mapper}/manifest.json"
    mapfile -t selected_source_layers < <(
      python - "${selection_manifest}" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    manifest = json.load(handle)
print("\n".join(str(layer) for layer in sorted({
    layer
    for entry in manifest["layers"]
    for layer in entry["selected_source_layers"]
})))
PY
    )
    printf '[focused] frozen small source layers:'
    printf ' %s' "${selected_source_layers[@]}"
    printf '\n'
  fi
done

echo "[focused] stage=compare_global_projections checkpoint_count=${#labels[@]}"
python -m kvtrajectory.cli.analyze_focused_trajectory \
  --labels "${labels[@]}" \
  --mappers "${mapper_paths[@]}" \
  --output-dir "${output_root}/trajectory_analysis"
