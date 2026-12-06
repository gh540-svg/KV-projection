#!/usr/bin/env bash
set -euo pipefail

test "${USER}" = "22173342" || { echo "Unexpected user: ${USER}" >&2; exit 2; }
: "${PROJECT_DIR:?PROJECT_DIR is required}"
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${EXP2_SPLIT_DIR:?EXP2_SPLIT_DIR is required}"
: "${EXP2_FULL_HISTORY_OUTPUT:?EXP2_FULL_HISTORY_OUTPUT is required}"
: "${QWEN_SMALL_MODEL:?QWEN_SMALL_MODEL is required}"
: "${QWEN_LARGE_MODEL:?QWEN_LARGE_MODEL is required}"

PYTHON_ENV="${PYTHON_ENV:-$HOME/conda-envs/esdgrpo310}"
cd "${PROJECT_DIR}"
module purge
module load anaconda/conda3
export PATH="${PYTHON_ENV}/bin:${PATH}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export HF_HOME="${TMPDIR}/kvtrajectory_exp2_full_history_${SLURM_JOB_ID:-manual}/hf"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

test -f "${EXP2_SPLIT_DIR}/manifest.json"
test -f "${RUN_ROOT}/sft/qwen3-0.6b/checkpoint-470/adapter_config.json"
test -f "${QWEN_LARGE_MODEL}/config.json"
mkdir -p "${HF_HOME}" "${EXP2_FULL_HISTORY_OUTPUT}"

echo "[exp2-base-full-history] job=${SLURM_JOB_ID:-manual}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
"${PYTHON_ENV}/bin/python" -m kvtrajectory.cli.run_weight_edit \
  --config configs/wolffe/exp2_base_full_history.yaml
test -f "${EXP2_FULL_HISTORY_OUTPUT}/results.json"
test -f "${EXP2_FULL_HISTORY_OUTPUT}/controller_attempts.json"
echo "[exp2-base-full-history] complete output=${EXP2_FULL_HISTORY_OUTPUT}"
