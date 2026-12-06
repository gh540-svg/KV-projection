#!/usr/bin/env bash
set -euo pipefail

test "${USER}" = "22173342" || { echo "Unexpected user: ${USER}" >&2; exit 2; }
: "${PROJECT_DIR:?PROJECT_DIR is required}"
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${EXP2_ROOT:?EXP2_ROOT is required}"
: "${EXP2_SPLIT_DIR:?EXP2_SPLIT_DIR is required}"
: "${QWEN_SMALL_MODEL:?QWEN_SMALL_MODEL is required}"
: "${QWEN_LARGE_MODEL:?QWEN_LARGE_MODEL is required}"
PYTHON_ENV="${PYTHON_ENV:-$HOME/conda-envs/esdgrpo310}"
candidate_args=(
  --candidate-layers 19 39
  --candidate-modules
  self_attn.q_proj self_attn.k_proj self_attn.v_proj self_attn.o_proj
)
if [[ "${EXP2_AUTONOMOUS:-0}" == "1" ]]; then
  candidate_args=(
    --candidate-layers all
    --candidate-modules
    self_attn.q_proj self_attn.k_proj self_attn.v_proj self_attn.o_proj
    mlp.gate_proj mlp.up_proj mlp.down_proj
  )
fi

labels=(step_50 step_100 step_150 step_200 step_250 step_300 step_350 step_400 step_450 step_470)
previous=(base step_50 step_100 step_150 step_200 step_250 step_300 step_350 step_400 step_450)
small_previous_checkpoints=()
small_current_checkpoints=()
teacher_result_dirs=()
for index in "${!labels[@]}"; do
  directory="${EXP2_ROOT}/one_step/${previous[$index]}_to_${labels[$index]}"
  test -f "${directory}/results.json" || {
    echo "Missing one-step result: ${directory}" >&2
    exit 2
  }
  teacher_result_dirs+=("${directory}")
  if (( index == 0 )); then
    small_previous_checkpoints+=("${QWEN_SMALL_MODEL}")
  else
    previous_step="${labels[$((index - 1))]#step_}"
    small_previous_checkpoints+=("${RUN_ROOT}/sft/qwen3-0.6b/checkpoint-${previous_step}")
  fi
  current_step="${labels[$index]#step_}"
  small_current_checkpoints+=("${RUN_ROOT}/sft/qwen3-0.6b/checkpoint-${current_step}")
done

cd "${PROJECT_DIR}"
module purge
module load anaconda/conda3
export PATH="${PYTHON_ENV}/bin:${PATH}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
export HF_HOME="${TMPDIR}/kvtrajectory_exp2_rollout_${SLURM_JOB_ID:-manual}/hf"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "${HF_HOME}" "${EXP2_ROOT}/rollout"

echo "[exp2-rollout] steps=${#labels[@]} job=${SLURM_JOB_ID:-manual}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

"${PYTHON_ENV}/bin/python" -m kvtrajectory.cli.run_trajectory_rollout \
  --base-model "${QWEN_LARGE_MODEL}" \
  --small-base-model "${QWEN_SMALL_MODEL}" \
  --small-previous-checkpoints "${small_previous_checkpoints[@]}" \
  --small-current-checkpoints "${small_current_checkpoints[@]}" \
  --teacher-result-dirs "${teacher_result_dirs[@]}" \
  --labels "${labels[@]}" \
  --split-dir "${EXP2_SPLIT_DIR}" \
  --output-dir "${EXP2_ROOT}/rollout" \
  --max-length 1024 \
  --max-development-samples 32 \
  --max-test-samples 32 \
  --controls no_op random_matched row_permuted sign_flipped \
  --max-operations 8 \
  --max-rows-per-operation 8192 \
  --max-abs-coefficient 0.05 \
  --max-relative-delta-norm 0.02 \
  --controller-enable-thinking \
  --controller-do-sample \
  --controller-temperature 0.6 \
  --controller-top-p 0.95 \
  --controller-top-k 20 \
  --controller-min-p 0.0 \
  --controller-max-new-tokens 4096 \
  --controller-full-dense-inspection \
  --controller-max-inspection-rounds 4 \
  --controller-max-queries-per-round 8 \
  --dense-inspection-dtype float32 \
  "${candidate_args[@]}" \
  --seed 42

test -f "${EXP2_ROOT}/rollout/results.json"
echo "[exp2-rollout] complete output=${EXP2_ROOT}/rollout"
