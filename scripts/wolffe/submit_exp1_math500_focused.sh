#!/usr/bin/env bash
set -euo pipefail

test "${USER}" = "22173342" || { echo "Unexpected user: ${USER}" >&2; exit 2; }
: "${PROJECT_DIR:?PROJECT_DIR is required}"
: "${RUN_ROOT:?RUN_ROOT must point to the completed two-model SFT run}"
: "${CALIBRATION_DATA_PATH:?CALIBRATION_DATA_PATH must be the 500-row MATH prompt file}"
PYTHON_ENV="${PYTHON_ENV:-$HOME/conda-envs/esdgrpo310}"

cd "${PROJECT_DIR}"
test -f "${CALIBRATION_DATA_PATH}" || { echo "Missing calibration file" >&2; exit 2; }
test "$(wc -l < "${CALIBRATION_DATA_PATH}")" -eq 500 || {
  echo "Expected exactly 500 calibration rows" >&2
  exit 2
}
for script in \
  scripts/run_focused_exp1.sh \
  scripts/wolffe/exp1_math500_focused.sh; do
  sed -i 's/\r$//' "${script}"
  chmod u+x "${script}"
  bash -n "${script}"
done
"${PYTHON_ENV}/bin/python" -m compileall -q kvtrajectory

suffix=$(date +%m%d%H%M%S)
name="e1f_${suffix}"
mkdir -p "${RUN_ROOT}/logs"
job=$(sbatch --parsable \
  --partition=hopper96 \
  --job-name="${name}" \
  --nodes=1 --ntasks=1 --gres=gpu:1 \
  --cpus-per-task=8 --mem=30G \
  --time=4-00:00:00 \
  --output="${RUN_ROOT}/logs/${name}_%j.out" \
  --error="${RUN_ROOT}/logs/${name}_%j.err" \
  --export=ALL \
  scripts/wolffe/exp1_math500_focused.sh)

echo "Focused projection job: ${job} (${name})"
echo "Direction: Qwen3-0.6B -> Qwen3-14B"
echo "Calibration: ${CALIBRATION_DATA_PATH}"
echo "Monitor: squeue -j ${job} -o '%.18i %.16P %.34j %.2t %.12M %.12l %.15N %R'"
