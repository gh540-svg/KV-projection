#!/usr/bin/env bash
set -euo pipefail

test "${USER}" = "22173342" || { echo "Refusing to run as ${USER}; expected 22173342" >&2; exit 2; }

PROJECT_DIR="${PROJECT_DIR:-$HOME/experiments/EvoStrategy/qwen3_continual_baselines/kv_learning}"
RUN_ROOT="${RUN_ROOT:?RUN_ROOT must identify this unique experiment run}"
CALIBRATION_DATA_PATH="${CALIBRATION_DATA_PATH:?CALIBRATION_DATA_PATH must point to held-out calibration JSON/JSONL/Parquet data}"
PYTHON_ENV="${PYTHON_ENV:-$HOME/conda-envs/esdgrpo310}"
STAGING_TIMEOUT_SECONDS="${STAGING_TIMEOUT_SECONDS:-3600}"

cd "${PROJECT_DIR}" || exit 1
test -f "${CALIBRATION_DATA_PATH}" || { echo "Missing calibration data: ${CALIBRATION_DATA_PATH}" >&2; exit 2; }

module purge
module load anaconda/conda3

export TMPDIR="${SLURM_TMPDIR:-/tmp}"
ANALYSIS_SCRATCH="${TMPDIR}/kvtrajectory_exp1_analysis_${SLURM_JOB_ID:-manual}"
export HF_HOME="${ANALYSIS_SCRATCH}/hf_home"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PATH="${PYTHON_ENV}/bin:${PATH}"
export TRITON_CACHE_DIR="${ANALYSIS_SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${ANALYSIS_SCRATCH}/torchinductor"
export HF_DATASETS_CACHE="${ANALYSIS_SCRATCH}/hf_datasets"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
mkdir -p \
  "${HF_HOME}" \
  "${HF_DATASETS_CACHE}" \
  "${TRITON_CACHE_DIR}" \
  "${TORCHINDUCTOR_CACHE_DIR}" \
  "${ANALYSIS_SCRATCH}/models" \
  "${ANALYSIS_SCRATCH}/tokenizers" \
  "${ANALYSIS_SCRATCH}/data" \
  "${RUN_ROOT}/metadata"

PERSISTENT_SMALL_MODEL="${QWEN_SMALL_MODEL:-Qwen/Qwen3-0.6B}"
PERSISTENT_LARGE_MODEL="${QWEN_LARGE_MODEL:-Qwen/Qwen3-14B}"
test -d "${PERSISTENT_SMALL_MODEL}" || {
  echo "Analysis requires a local QWEN_SMALL_MODEL directory" >&2
  exit 4
}
test -d "${PERSISTENT_LARGE_MODEL}" || {
  echo "Analysis requires a local QWEN_LARGE_MODEL directory" >&2
  exit 4
}
command -v rsync >/dev/null 2>&1 || { echo "rsync is required" >&2; exit 4; }
command -v timeout >/dev/null 2>&1 || { echo "GNU timeout is required" >&2; exit 4; }

LOCAL_SMALL_MODEL="${ANALYSIS_SCRATCH}/models/Qwen3-0.6B"
LOCAL_LARGE_TOKENIZER="${ANALYSIS_SCRATCH}/tokenizers/Qwen3-14B"
LOCAL_CALIBRATION_DATA="${ANALYSIS_SCRATCH}/data/$(basename "${CALIBRATION_DATA_PATH}")"
mkdir -p "${LOCAL_SMALL_MODEL}" "${LOCAL_LARGE_TOKENIZER}"

echo "[progress] staging analysis calibration data and tokenizer assets"
timeout --signal=TERM --kill-after=60s "${STAGING_TIMEOUT_SECONDS}" \
  rsync -a --whole-file "${CALIBRATION_DATA_PATH}" "${LOCAL_CALIBRATION_DATA}"
timeout --signal=TERM --kill-after=60s "${STAGING_TIMEOUT_SECONDS}" \
  rsync -a --whole-file --info=progress2 \
  "${PERSISTENT_SMALL_MODEL}/" "${LOCAL_SMALL_MODEL}/"
timeout --signal=TERM --kill-after=60s "${STAGING_TIMEOUT_SECONDS}" \
  rsync -a --whole-file \
  --exclude='*.safetensors' \
  --exclude='model.safetensors.index.json' \
  "${PERSISTENT_LARGE_MODEL}/" "${LOCAL_LARGE_TOKENIZER}/"

export CALIBRATION_DATA_PATH="${LOCAL_CALIBRATION_DATA}"
export SMALL_BASE_MODEL_OVERRIDE="${LOCAL_SMALL_MODEL}"
export LARGE_BASE_MODEL_OVERRIDE="${PERSISTENT_LARGE_MODEL}"
export SMALL_TOKENIZER_SOURCE="${LOCAL_SMALL_MODEL}"
export LARGE_TOKENIZER_SOURCE="${LOCAL_LARGE_TOKENIZER}"
export EXTRACTION_TIMEOUT_SECONDS="${EXTRACTION_TIMEOUT_SECONDS:-21600}"
echo "[progress] analysis staging complete scratch=${ANALYSIS_SCRATCH}"

SMALL_ROOT="${RUN_ROOT}/sft/qwen3-0.6b"
LARGE_ROOT="${RUN_ROOT}/sft/qwen3-14b"
test -f "${SMALL_ROOT}/final/adapter_config.json" || { echo "Missing small final adapter" >&2; exit 2; }
test -f "${LARGE_ROOT}/final/adapter_config.json" || { echo "Missing large final adapter" >&2; exit 2; }

small_checkpoints=("${PERSISTENT_SMALL_MODEL}")
large_checkpoints=("${PERSISTENT_LARGE_MODEL}")
labels=("base")

mapfile -t SMALL_STEPS < <(
  find "${SMALL_ROOT}" -mindepth 1 -maxdepth 1 -type d -name 'checkpoint-*' -printf '%f\n' \
    | sed 's/^checkpoint-//' \
    | sort -n
)
for step in "${SMALL_STEPS[@]}"; do
  if [[ -f "${LARGE_ROOT}/checkpoint-${step}/adapter_config.json" ]]; then
    small_checkpoints+=("${SMALL_ROOT}/checkpoint-${step}")
    large_checkpoints+=("${LARGE_ROOT}/checkpoint-${step}")
    labels+=("step_${step}")
  fi
done
small_checkpoints+=("${SMALL_ROOT}/final")
large_checkpoints+=("${LARGE_ROOT}/final")
labels+=("final")

PAIRS_FILE="${RUN_ROOT}/checkpoint_pairs.tsv"
printf 'label\tsmall_checkpoint\tlarge_checkpoint\n' > "${PAIRS_FILE}"
for index in "${!labels[@]}"; do
  printf '%s\t%s\t%s\n' "${labels[$index]}" "${small_checkpoints[$index]}" "${large_checkpoints[$index]}" >> "${PAIRS_FILE}"
done

export SMALL_CHECKPOINTS
SMALL_CHECKPOINTS=$(IFS=:; echo "${small_checkpoints[*]}")
export LARGE_CHECKPOINTS
LARGE_CHECKPOINTS=$(IFS=:; echo "${large_checkpoints[*]}")
export CHECKPOINT_LABELS
CHECKPOINT_LABELS=$(IFS=:; echo "${labels[*]}")
export CALIBRATION_DATA_PATH
export EXP1_OUTPUT_ROOT="${RUN_ROOT}/exp1"
export EXTRACT_CONFIG="configs/wolffe/exp1_extract_kv.yaml"
export MAPPER_CONFIG="configs/wolffe/exp1_fit_mapper.yaml"

echo "[progress] stage=extract_map_analyze pairs=${#labels[@]} host=$(hostname) job=${SLURM_JOB_ID:-manual}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
bash scripts/run_exp1.sh
echo "[progress] complete stage=extract_map_analyze output=${EXP1_OUTPUT_ROOT}"

