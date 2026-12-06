#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_DIR:?PROJECT_DIR is required}"
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${EXP2_ROOT:?EXP2_ROOT is required}"
: "${EXP2_SPLIT_DIR:?EXP2_SPLIT_DIR is required}"
: "${QWEN_SMALL_MODEL:?QWEN_SMALL_MODEL is required}"
: "${QWEN_LARGE_MODEL:?QWEN_LARGE_MODEL is required}"

EXP2_FULL_HISTORY_OUTPUT="${EXP2_ROOT}/base_full_history"
export EXP2_FULL_HISTORY_OUTPUT
if [[ -e "${EXP2_FULL_HISTORY_OUTPUT}/results.json" ]]; then
  echo "Refusing to overwrite a completed result: ${EXP2_FULL_HISTORY_OUTPUT}" >&2
  exit 2
fi
mkdir -p "${EXP2_ROOT}/logs"

job_name="e2_basehist_$(date +%m%d%H%M%S)"
job=$(sbatch --parsable \
  --partition="${EXP2_PARTITION:-ampere80}" \
  --job-name="${job_name}" \
  --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=8 --mem=30G \
  --time=2-00:00:00 \
  --output="${EXP2_ROOT}/logs/${job_name}_%j.out" \
  --error="${EXP2_ROOT}/logs/${job_name}_%j.err" \
  --export=ALL \
  "${PROJECT_DIR}/scripts/wolffe/exp2_base_full_history.sh")

receipt="${EXP2_ROOT}/submitted_base_full_history.tsv"
printf 'stage\tjobid\tpartition\toutput\n' > "${receipt}"
printf 'base_full_history\t%s\t%s\t%s\n' \
  "${job}" "${EXP2_PARTITION:-ampere80}" "${EXP2_FULL_HISTORY_OUTPUT}" >> "${receipt}"
echo "Original-14B full-history job: ${job}"
echo "Receipt: ${receipt}"
echo "Monitor: squeue -j ${job} -o '%.18i %.16P %.34j %.2t %.12M %.12l %.15N %R'"
