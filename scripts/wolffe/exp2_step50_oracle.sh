#!/usr/bin/env bash
#SBATCH --job-name=e2_oracle50
#SBATCH --partition=hopper96
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=01:00:00
set -euo pipefail

: "${PROJECT_DIR:?export PROJECT_DIR before submitting}"
: "${RUN_ROOT:?export RUN_ROOT before submitting}"
cd "$PROJECT_DIR"
module purge
module load anaconda/conda3
export PYTHONPATH="$PROJECT_DIR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

"${PYTHON_ENV:-$HOME/conda-envs/esdgrpo310}/bin/python" -u scripts/wolffe/exp2_step50_oracle.py \
  --base "$PROJECT_DIR/models/Qwen3-14B" \
  --adapter "$RUN_ROOT/sft/qwen3-14b/checkpoint-50" \
  --splits "$RUN_ROOT/exp2_trajectory_v1/eval_splits" \
  --output "$RUN_ROOT/exp2_oracle_step50/$SLURM_JOB_ID/results.json"
