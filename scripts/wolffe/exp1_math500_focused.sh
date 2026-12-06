#!/usr/bin/env bash
set -euo pipefail

test "${USER}" = "22173342" || { echo "Unexpected user: ${USER}" >&2; exit 2; }
: "${PROJECT_DIR:?PROJECT_DIR is required}"
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${CALIBRATION_DATA_PATH:?CALIBRATION_DATA_PATH is required}"

PYTHON_ENV="${PYTHON_ENV:-$HOME/conda-envs/esdgrpo310}"
PERSISTENT_SMALL_MODEL="${QWEN_SMALL_MODEL:-${PROJECT_DIR}/models/Qwen3-0.6B}"
PERSISTENT_LARGE_MODEL="${QWEN_LARGE_MODEL:-${PROJECT_DIR}/models/Qwen3-14B}"
STAGING_TIMEOUT_SECONDS="${STAGING_TIMEOUT_SECONDS:-3600}"

cd "${PROJECT_DIR}"
test -f "${CALIBRATION_DATA_PATH}" || { echo "Missing calibration data" >&2; exit 2; }
test "$(wc -l < "${CALIBRATION_DATA_PATH}")" -eq 500 || {
  echo "Focused calibration data must contain exactly 500 rows" >&2
  exit 2
}
test -d "${PERSISTENT_SMALL_MODEL}" || { echo "Missing 0.6B model" >&2; exit 2; }
test -d "${PERSISTENT_LARGE_MODEL}" || { echo "Missing 14B model" >&2; exit 2; }

module purge
module load anaconda/conda3
export PATH="${PYTHON_ENV}/bin:${PATH}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
FOCUSED_SCRATCH="${TMPDIR}/kvtrajectory_math500_${SLURM_JOB_ID:-manual}"
export HF_HOME="${FOCUSED_SCRATCH}/hf_home"
export HF_DATASETS_CACHE="${FOCUSED_SCRATCH}/hf_datasets"
export TRITON_CACHE_DIR="${FOCUSED_SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${FOCUSED_SCRATCH}/torchinductor"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p \
  "${HF_HOME}" "${HF_DATASETS_CACHE}" "${TRITON_CACHE_DIR}" \
  "${TORCHINDUCTOR_CACHE_DIR}" "${FOCUSED_SCRATCH}/models/Qwen3-0.6B" \
  "${FOCUSED_SCRATCH}/tokenizers/Qwen3-14B" "${FOCUSED_SCRATCH}/data" \
  "${RUN_ROOT}/metadata"

LOCAL_SMALL_MODEL="${FOCUSED_SCRATCH}/models/Qwen3-0.6B"
LOCAL_LARGE_TOKENIZER="${FOCUSED_SCRATCH}/tokenizers/Qwen3-14B"
LOCAL_CALIBRATION="${FOCUSED_SCRATCH}/data/math_train_prompt_calibration_500.jsonl"
echo "[focused] staging calibration, 0.6B base, and 14B tokenizer"
timeout --signal=TERM --kill-after=60s "${STAGING_TIMEOUT_SECONDS}" \
  rsync -a --whole-file "${CALIBRATION_DATA_PATH}" "${LOCAL_CALIBRATION}"
timeout --signal=TERM --kill-after=60s "${STAGING_TIMEOUT_SECONDS}" \
  rsync -a --whole-file --info=progress2 \
  "${PERSISTENT_SMALL_MODEL}/" "${LOCAL_SMALL_MODEL}/"
timeout --signal=TERM --kill-after=60s "${STAGING_TIMEOUT_SECONDS}" \
  rsync -a --whole-file --exclude='*.safetensors' \
  --exclude='model.safetensors.index.json' \
  "${PERSISTENT_LARGE_MODEL}/" "${LOCAL_LARGE_TOKENIZER}/"

export CALIBRATION_DATA_PATH="${LOCAL_CALIBRATION}"
export SMALL_BASE_MODEL_OVERRIDE="${LOCAL_SMALL_MODEL}"
export LARGE_BASE_MODEL_OVERRIDE="${PERSISTENT_LARGE_MODEL}"
export SMALL_TOKENIZER_SOURCE="${LOCAL_SMALL_MODEL}"
export LARGE_TOKENIZER_SOURCE="${LOCAL_LARGE_TOKENIZER}"

SMALL_ROOT="${RUN_ROOT}/sft/qwen3-0.6b"
LARGE_ROOT="${RUN_ROOT}/sft/qwen3-14b"
small_checkpoints=("${PERSISTENT_SMALL_MODEL}")
large_checkpoints=("${PERSISTENT_LARGE_MODEL}")
labels=("base")
mapfile -t steps < <(
  find "${SMALL_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' \
    | sed 's/^checkpoint-//' | sort -n
)
for step in "${steps[@]}"; do
  if [[ -f "${LARGE_ROOT}/checkpoint-${step}/adapter_config.json" ]]; then
    small_checkpoints+=("${SMALL_ROOT}/checkpoint-${step}")
    large_checkpoints+=("${LARGE_ROOT}/checkpoint-${step}")
    labels+=("step_${step}")
  fi
done
small_checkpoints+=("${SMALL_ROOT}/final")
large_checkpoints+=("${LARGE_ROOT}/final")
labels+=("final")

read -r large_middle large_last < <(
  python - "${PERSISTENT_LARGE_MODEL}" <<'PY'
import sys
from transformers import AutoConfig

layers = int(AutoConfig.from_pretrained(sys.argv[1], local_files_only=True).num_hidden_layers)
print((layers - 1) // 2, layers - 1)
PY
)
export FOCUSED_TARGET_LAYERS="${large_middle} ${large_last}"
export SMALL_CHECKPOINTS
SMALL_CHECKPOINTS=$(IFS=:; echo "${small_checkpoints[*]}")
export LARGE_CHECKPOINTS
LARGE_CHECKPOINTS=$(IFS=:; echo "${large_checkpoints[*]}")
export CHECKPOINT_LABELS
CHECKPOINT_LABELS=$(IFS=:; echo "${labels[*]}")
export FOCUSED_OUTPUT_ROOT="${FOCUSED_OUTPUT_ROOT:-${RUN_ROOT}/exp1_math500_focused_small_to_large}"

printf 'label\tsmall_checkpoint\tlarge_checkpoint\n' > \
  "${FOCUSED_OUTPUT_ROOT}_checkpoint_pairs.tsv"
for index in "${!labels[@]}"; do
  printf '%s\t%s\t%s\n' \
    "${labels[$index]}" "${small_checkpoints[$index]}" "${large_checkpoints[$index]}" >> \
    "${FOCUSED_OUTPUT_ROOT}_checkpoint_pairs.tsv"
done

echo "[focused] direction=0.6B_to_14B target_layers=${FOCUSED_TARGET_LAYERS} pairs=${#labels[@]}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
bash scripts/run_focused_exp1.sh
echo "[focused] complete output=${FOCUSED_OUTPUT_ROOT}"
