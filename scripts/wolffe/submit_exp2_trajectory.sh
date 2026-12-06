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
EXP2_ARRAY_PARALLELISM="${EXP2_ARRAY_PARALLELISM:-1}"

cd "${PROJECT_DIR}"
test -x "${PYTHON_ENV}/bin/python"
test -f "${EXP2_SPLIT_DIR}/manifest.json"
for script in scripts/wolffe/exp2_one_step.sh scripts/wolffe/exp2_rollout.sh; do
  sed -i 's/\r$//' "${script}"
  chmod u+x "${script}"
  bash -n "${script}"
done
"${PYTHON_ENV}/bin/python" -m compileall -q kvtrajectory

mkdir -p "${EXP2_ROOT}/logs"
suffix=$(date +%m%d%H%M%S)
array_name="e2o_${suffix}"
rollout_name="e2r_${suffix}"

array_job=$(sbatch --parsable \
  --partition=hopper96 \
  --job-name="${array_name}" \
  --array="0-9%${EXP2_ARRAY_PARALLELISM}" \
  --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=8 --mem=30G \
  --time=2-00:00:00 \
  --output="${EXP2_ROOT}/logs/${array_name}_%A_%a.out" \
  --error="${EXP2_ROOT}/logs/${array_name}_%A_%a.err" \
  --export=ALL \
  scripts/wolffe/exp2_one_step.sh)

rollout_job=$(sbatch --parsable \
  --partition=hopper96 \
  --job-name="${rollout_name}" \
  --dependency="afterok:${array_job}" \
  --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=8 --mem=30G \
  --time=2-00:00:00 \
  --output="${EXP2_ROOT}/logs/${rollout_name}_%j.out" \
  --error="${EXP2_ROOT}/logs/${rollout_name}_%j.err" \
  --export=ALL \
  scripts/wolffe/exp2_rollout.sh)

receipt="${EXP2_ROOT}/submitted_${suffix}.tsv"
printf 'stage\tjobid\tdependency\toutput\n' > "${receipt}"
printf 'one_step_array\t%s\tnone\t%s\n' "${array_job}" "${EXP2_ROOT}/one_step" >> "${receipt}"
printf 'rollout\t%s\tafterok:%s\t%s\n' "${rollout_job}" "${array_job}" "${EXP2_ROOT}/rollout" >> "${receipt}"

echo "One-step array job: ${array_job} (${array_name})"
echo "Autoregressive rollout job: ${rollout_job} (${rollout_name}; afterok array)"
echo "Receipt: ${receipt}"
echo "Monitor: squeue -j ${array_job},${rollout_job} -o '%.18i %.16P %.34j %.2t %.12M %.12l %.15N %R'"
