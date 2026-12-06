#!/usr/bin/env bash
set -euo pipefail

test "${USER}" = "22173342" || { echo "Unexpected user: ${USER}" >&2; exit 2; }
: "${PROJECT_DIR:?PROJECT_DIR is required}"
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${EXP2_ROOT:?EXP2_ROOT is required}"
: "${EXP2_SPLIT_DIR:?EXP2_SPLIT_DIR is required}"
: "${QWEN_SMALL_MODEL:?QWEN_SMALL_MODEL is required}"
: "${QWEN_LARGE_MODEL:?QWEN_LARGE_MODEL is required}"
: "${SLURM_ARRAY_TASK_ID:?This worker must run as a Slurm array task}"

PYTHON_ENV="${PYTHON_ENV:-$HOME/conda-envs/esdgrpo310}"
EXP2_CONFIG_PATH="${EXP2_CONFIG_PATH:-configs/wolffe/exp2_trajectory_one_step.yaml}"
steps=(50 100 150 200 250 300 350 400 450 470)
index="${SLURM_ARRAY_TASK_ID}"
if (( index < 0 || index >= ${#steps[@]} )); then
  echo "Invalid transition index: ${index}" >&2
  exit 2
fi

current_step="${steps[$index]}"
if (( index == 0 )); then
  previous_label="base"
  SMALL_SOURCE_CHECKPOINT_0="${QWEN_SMALL_MODEL}"
  LARGE_TARGET_CHECKPOINT="${QWEN_LARGE_MODEL}"
else
  previous_step="${steps[$((index - 1))]}"
  previous_label="step_${previous_step}"
  SMALL_SOURCE_CHECKPOINT_0="${RUN_ROOT}/sft/qwen3-0.6b/checkpoint-${previous_step}"
  LARGE_TARGET_CHECKPOINT="${RUN_ROOT}/sft/qwen3-14b/checkpoint-${previous_step}"
fi
current_label="step_${current_step}"
SMALL_SOURCE_CHECKPOINT_1="${RUN_ROOT}/sft/qwen3-0.6b/checkpoint-${current_step}"
LARGE_TEACHER_CHECKPOINT="${RUN_ROOT}/sft/qwen3-14b/checkpoint-${current_step}"
EXP2_STEP_OUTPUT="${EXP2_ROOT}/one_step/${previous_label}_to_${current_label}"

export SMALL_SOURCE_CHECKPOINT_0 SMALL_SOURCE_CHECKPOINT_1
export LARGE_TARGET_CHECKPOINT LARGE_TEACHER_CHECKPOINT EXP2_STEP_OUTPUT

for path in \
  "${SMALL_SOURCE_CHECKPOINT_0}" "${SMALL_SOURCE_CHECKPOINT_1}" \
  "${LARGE_TARGET_CHECKPOINT}" "${LARGE_TEACHER_CHECKPOINT}" \
  "${EXP2_SPLIT_DIR}/manifest.json"; do
  test -e "${path}" || { echo "Missing required input: ${path}" >&2; exit 2; }
done
test -f "${PROJECT_DIR}/${EXP2_CONFIG_PATH}"

cd "${PROJECT_DIR}"
module purge
module load anaconda/conda3
export PATH="${PYTHON_ENV}/bin:${PATH}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export HF_HOME="${TMPDIR}/kvtrajectory_exp2_${SLURM_JOB_ID}_${index}/hf"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "${HF_HOME}" "${EXP2_STEP_OUTPUT}"

echo "[exp2-one-step] transition=${previous_label}->${current_label} job=${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [[ -f "${EXP2_STEP_OUTPUT}/results.json" ]]; then
  echo "[exp2-one-step] completed result already exists; skipping"
  exit 0
fi

"${PYTHON_ENV}/bin/python" -m kvtrajectory.cli.run_weight_edit \
  --config "${EXP2_CONFIG_PATH}"

test -f "${EXP2_STEP_OUTPUT}/controller_proposal.json"
test -f "${EXP2_STEP_OUTPUT}/results.json"
echo "[exp2-one-step] complete transition=${previous_label}->${current_label}"
