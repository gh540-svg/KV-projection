#!/usr/bin/env bash
set -euo pipefail

test "${USER}" = "22173342" || { echo "Refusing to submit as ${USER}; expected 22173342" >&2; exit 2; }

PROJECT_DIR="${PROJECT_DIR:-$HOME/experiments/EvoStrategy/qwen3_continual_baselines/kv_learning}"
PYTHON_ENV="${PYTHON_ENV:-$HOME/conda-envs/esdgrpo310}"
EXP1_MODE="${EXP1_MODE:-full}"
RUN_TAG="${RUN_TAG:-exp1_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-${PROJECT_DIR}/outputs/${RUN_TAG}}"
QWEN_SMALL_MODEL="${QWEN_SMALL_MODEL:-Qwen/Qwen3-0.6B}"
QWEN_LARGE_MODEL="${QWEN_LARGE_MODEL:-Qwen/Qwen3-14B}"

cd "${PROJECT_DIR}" || exit 1
module purge
module load anaconda/conda3
export HF_HOME="$HOME/experiments/EvoStrategy/ES DGRPO/.hf"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export QWEN_SMALL_MODEL QWEN_LARGE_MODEL

case "${EXP1_MODE}" in
  smoke)
    SFT_DATA_PATH="${SFT_DATA_PATH:-${PROJECT_DIR}/data/examples/sft_train.jsonl}"
    CALIBRATION_DATA_PATH="${CALIBRATION_DATA_PATH:-${PROJECT_DIR}/data/examples/calibration.jsonl}"
    ;;
  full)
    : "${SFT_DATA_PATH:?Set SFT_DATA_PATH to the real remote SFT dataset}"
    : "${CALIBRATION_DATA_PATH:?Set CALIBRATION_DATA_PATH to a distinct real calibration dataset}"
    case "${SFT_DATA_PATH}:${CALIBRATION_DATA_PATH}" in
      *"/data/examples/"*)
        echo "Refusing full mode with bundled example data; use EXP1_MODE=smoke or provide real data" >&2
        exit 2
        ;;
    esac
    ;;
  *)
    echo "EXP1_MODE must be smoke or full" >&2
    exit 2
    ;;
esac

test -f "${SFT_DATA_PATH}" || { echo "Missing SFT data: ${SFT_DATA_PATH}" >&2; exit 2; }
test -f "${CALIBRATION_DATA_PATH}" || { echo "Missing calibration data: ${CALIBRATION_DATA_PATH}" >&2; exit 2; }
test "$(readlink -f "${SFT_DATA_PATH}")" != "$(readlink -f "${CALIBRATION_DATA_PATH}")" || {
  echo "SFT and calibration data must be different files" >&2
  exit 2
}
test ! -e "${RUN_ROOT}" || { echo "Run root already exists; choose a fresh RUN_TAG: ${RUN_ROOT}" >&2; exit 2; }
mkdir -p "${RUN_ROOT}/logs" "${RUN_ROOT}/metadata"

echo "=== GPU NODES ==="
sinfo -N -h -p ampere24,ampere40,ampere80,hopper96,hopper140 -o "%P %N %T %G"
echo "=== MY GPU JOBS ==="
squeue -u "${USER}" -p ampere24,ampere40,ampere80,hopper96,hopper140 \
  -o "%.18i %.10u %.18P %.32j %.2t %.12M %.15N %R"

find scripts -type f -name '*.sh' -exec sed -i 's/\r$//' {} +
find scripts -type f -name '*.sh' -exec chmod u+x {} +
bash -n scripts/run_exp1.sh
bash -n scripts/wolffe/exp1_train.sh
bash -n scripts/wolffe/exp1_analyze.sh
"${PYTHON_ENV}/bin/python" -m compileall -q kvtrajectory
"${PYTHON_ENV}/bin/python" -c "import accelerate, bitsandbytes, datasets, peft, safetensors, torch, transformers, yaml; print('dependency preflight OK')"
"${PYTHON_ENV}/bin/python" -c "import os; from pathlib import Path; models=(os.environ['QWEN_SMALL_MODEL'],os.environ['QWEN_LARGE_MODEL']); missing=[m for m in models if Path(m).is_dir() and not list(Path(m).glob('*.safetensors'))]; assert not missing, f'local model directories contain no safetensors: {missing}'; print('local model weight files OK')"
"${PYTHON_ENV}/bin/python" -c "import os; from transformers import AutoConfig, AutoTokenizer; models=(os.environ['QWEN_SMALL_MODEL'],os.environ['QWEN_LARGE_MODEL']); [AutoConfig.from_pretrained(m, local_files_only=True) for m in models]; [AutoTokenizer.from_pretrained(m, local_files_only=True) for m in models]; print('offline model assets OK:', models)"

SUFFIX=$(date +%m%d%H%M%S)
SMALL_NAME="e1s_${SUFFIX}"
LARGE_NAME="e1l_${SUFFIX}"
ANALYZE_NAME="e1a_${SUFFIX}"
RECEIPT="${RUN_ROOT}/submitted_${RUN_TAG}.tsv"
printf 'experiment\tstage\tmodel\tseed\tpartition\tjobid\trun_root\n' > "${RECEIPT}"

export PROJECT_DIR RUN_ROOT SFT_DATA_PATH CALIBRATION_DATA_PATH PYTHON_ENV

SMALL_JOB=$(sbatch --parsable \
  --partition=ampere80 \
  --job-name="${SMALL_NAME}" \
  --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=30G \
  --time=2-00:00:00 \
  --output="${RUN_ROOT}/logs/${SMALL_NAME}_%j.out" \
  --error="${RUN_ROOT}/logs/${SMALL_NAME}_%j.err" \
  --export=ALL \
  scripts/wolffe/exp1_train.sh small)

LARGE_JOB=$(sbatch --parsable \
  --partition=hopper140 \
  --job-name="${LARGE_NAME}" \
  --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=30G \
  --time=4-00:00:00 \
  --output="${RUN_ROOT}/logs/${LARGE_NAME}_%j.out" \
  --error="${RUN_ROOT}/logs/${LARGE_NAME}_%j.err" \
  --export=ALL \
  scripts/wolffe/exp1_train.sh large)

ANALYZE_JOB=$(sbatch --parsable \
  --dependency="afterok:${SMALL_JOB}:${LARGE_JOB}" \
  --partition=hopper140 \
  --job-name="${ANALYZE_NAME}" \
  --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=30G \
  --time=3-00:00:00 \
  --output="${RUN_ROOT}/logs/${ANALYZE_NAME}_%j.out" \
  --error="${RUN_ROOT}/logs/${ANALYZE_NAME}_%j.err" \
  --export=ALL \
  scripts/wolffe/exp1_analyze.sh)

printf 'exp1\ttrain\tQwen3-0.6B\t42\tampere80\t%s\t%s\n' "${SMALL_JOB}" "${RUN_ROOT}" >> "${RECEIPT}"
printf 'exp1\ttrain\tQwen3-14B\t42\thopper140\t%s\t%s\n' "${LARGE_JOB}" "${RUN_ROOT}" >> "${RECEIPT}"
printf 'exp1\textract-map-analyze\t0.6B-to-14B\t42\thopper140\t%s\t%s\n' "${ANALYZE_JOB}" "${RUN_ROOT}" >> "${RECEIPT}"

printf 'Run tag: %s\nReceipt: %s\nSmall SFT: %s (%s)\nLarge SFT: %s (%s)\nAnalysis: %s (%s; afterok both training jobs)\n' \
  "${RUN_TAG}" "${RECEIPT}" "${SMALL_JOB}" "${SMALL_NAME}" "${LARGE_JOB}" "${LARGE_NAME}" "${ANALYZE_JOB}" "${ANALYZE_NAME}"
echo "Monitor: squeue -u ${USER} -o '%.18i %.16P %.34j %.2t %.12M %.12l %.15N %R'"
echo "Accounting: sacct -X -j ${SMALL_JOB},${LARGE_JOB},${ANALYZE_JOB} --format=JobID,JobName%30,Partition,State,Elapsed,ExitCode,NodeList"

