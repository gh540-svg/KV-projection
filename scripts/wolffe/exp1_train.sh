#!/usr/bin/env bash
set -euo pipefail

MODEL_SIZE="${1:?usage: exp1_train.sh small|large}"
test "${USER}" = "22173342" || { echo "Refusing to run as ${USER}; expected 22173342" >&2; exit 2; }

PROJECT_DIR="${PROJECT_DIR:-$HOME/experiments/EvoStrategy/qwen3_continual_baselines/kv_learning}"
RUN_ROOT="${RUN_ROOT:?RUN_ROOT must identify this unique experiment run}"
SFT_DATA_PATH="${SFT_DATA_PATH:?SFT_DATA_PATH must point to the real remote JSON/JSONL/Parquet data}"
PYTHON_ENV="${PYTHON_ENV:-$HOME/conda-envs/esdgrpo310}"
STAGE_INPUTS_TO_SCRATCH="${STAGE_INPUTS_TO_SCRATCH:-1}"
STAGING_TIMEOUT_SECONDS="${STAGING_TIMEOUT_SECONDS:-3600}"

cd "${PROJECT_DIR}" || exit 1
test -f "${SFT_DATA_PATH}" || { echo "Missing SFT data: ${SFT_DATA_PATH}" >&2; exit 2; }
test -x "${PYTHON_ENV}/bin/python" || { echo "Missing Python environment: ${PYTHON_ENV}" >&2; exit 2; }

module purge
module load anaconda/conda3

export PATH="${PYTHON_ENV}/bin:${PATH}"
export PYTHONPATH="${PROJECT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export TMPDIR="${SLURM_TMPDIR:-/tmp}"
JOB_SCRATCH="${TMPDIR}/kvtrajectory_exp1_${SLURM_JOB_ID:-manual}_${MODEL_SIZE}"

# Keep all runtime caches node-local. Shared Hugging Face and compiler caches can
# block indefinitely during a network-filesystem interruption.
export HF_HOME="${JOB_SCRATCH}/hf_home"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="${JOB_SCRATCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_SCRATCH}/torchinductor"
export HF_DATASETS_CACHE="${JOB_SCRATCH}/hf_datasets"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p \
  "${HF_HOME}" \
  "${HF_DATASETS_CACHE}" \
  "${TRITON_CACHE_DIR}" \
  "${TORCHINDUCTOR_CACHE_DIR}" \
  "${RUN_ROOT}/metadata"

case "${MODEL_SIZE}" in
  small)
    MODEL_ID="${QWEN_SMALL_MODEL:-Qwen/Qwen3-0.6B}"
    CONFIG="configs/wolffe/exp1_sft_small.yaml"
    OUTPUT_DIR="${RUN_ROOT}/sft/qwen3-0.6b"
    export SFT_SMALL_OUTPUT="${OUTPUT_DIR}"
    ;;
  large)
    MODEL_ID="${QWEN_LARGE_MODEL:-Qwen/Qwen3-14B}"
    CONFIG="configs/wolffe/exp1_sft_large.yaml"
    OUTPUT_DIR="${RUN_ROOT}/sft/qwen3-14b"
    export SFT_LARGE_OUTPUT="${OUTPUT_DIR}"
    ;;
  *)
    echo "MODEL_SIZE must be small or large, got: ${MODEL_SIZE}" >&2
    exit 2
    ;;
esac
PERSISTENT_MODEL_ID="${MODEL_ID}"

echo "[progress] stage=train_${MODEL_SIZE} run_root=${RUN_ROOT} host=$(hostname) job=${SLURM_JOB_ID:-manual}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python -c "import accelerate, datasets, peft, safetensors, torch, transformers, yaml; print('torch', torch.__version__, 'transformers', transformers.__version__)"
if [[ "${MODEL_SIZE}" == "large" ]]; then
  python -c "import bitsandbytes; print('bitsandbytes', bitsandbytes.__version__)"
fi

if [[ "${STAGE_INPUTS_TO_SCRATCH}" == "1" ]]; then
  test -d "${MODEL_ID}" || {
    echo "Scratch staging requires MODEL_ID to be a local directory, got: ${MODEL_ID}" >&2
    exit 4
  }

  LOCAL_MODEL_DIR="${JOB_SCRATCH}/models/$(basename "${MODEL_ID}")"
  LOCAL_DATA_DIR="${JOB_SCRATCH}/data"
  LOCAL_DATA_PATH="${LOCAL_DATA_DIR}/$(basename "${SFT_DATA_PATH}")"
  mkdir -p "${LOCAL_MODEL_DIR}" "${LOCAL_DATA_DIR}"

  command -v rsync >/dev/null 2>&1 || {
    echo "rsync is required for reliable scratch staging" >&2
    exit 4
  }
  command -v timeout >/dev/null 2>&1 || {
    echo "GNU timeout is required for bounded scratch staging" >&2
    exit 4
  }
  MODEL_BYTES=$(timeout --signal=TERM --kill-after=60s "${STAGING_TIMEOUT_SECONDS}" \
    du -sb "${MODEL_ID}" | awk '{print $1}') || {
      echo "Could not inspect model size before the staging timeout" >&2
      exit 4
    }
  DATA_BYTES=$(timeout --signal=TERM --kill-after=60s "${STAGING_TIMEOUT_SECONDS}" \
    stat -c '%s' "${SFT_DATA_PATH}") || {
      echo "Could not inspect dataset size before the staging timeout" >&2
      exit 4
    }
  AVAILABLE_BYTES=$(df --output=avail -B1 "${JOB_SCRATCH}" | tail -1 | tr -d ' ')
  REQUIRED_BYTES=$((MODEL_BYTES + DATA_BYTES + 2147483648))
  echo "[progress] scratch=${JOB_SCRATCH} available_bytes=${AVAILABLE_BYTES} required_bytes=${REQUIRED_BYTES}"
  if (( AVAILABLE_BYTES < REQUIRED_BYTES )); then
    echo "Insufficient node-local scratch for staged model and data" >&2
    exit 4
  fi

  echo "[progress] staging model to node-local scratch"
  timeout --signal=TERM --kill-after=60s "${STAGING_TIMEOUT_SECONDS}" \
    rsync -a --whole-file --info=progress2 "${MODEL_ID}/" "${LOCAL_MODEL_DIR}/" || {
      status=$?
      echo "Model scratch staging failed or timed out (exit ${status})" >&2
      exit 4
    }
  echo "[progress] staging dataset to node-local scratch"
  timeout --signal=TERM --kill-after=60s "${STAGING_TIMEOUT_SECONDS}" \
    rsync -a --whole-file "${SFT_DATA_PATH}" "${LOCAL_DATA_PATH}" || {
      status=$?
      echo "Dataset scratch staging failed or timed out (exit ${status})" >&2
      exit 4
    }

  MODEL_ID="${LOCAL_MODEL_DIR}"
  SFT_DATA_PATH="${LOCAL_DATA_PATH}"
  export SFT_DATA_PATH
  if [[ "${MODEL_SIZE}" == "small" ]]; then
    export QWEN_SMALL_MODEL="${MODEL_ID}"
  else
    export QWEN_LARGE_MODEL="${MODEL_ID}"
  fi
  echo "[progress] scratch staging complete"
fi

python -c "from transformers import AutoConfig, AutoTokenizer; m='${MODEL_ID}'; AutoConfig.from_pretrained(m, local_files_only=True); AutoTokenizer.from_pretrained(m, local_files_only=True); print('offline assets OK:', m)"
python -m pip freeze > "${RUN_ROOT}/metadata/pip_freeze_${MODEL_SIZE}.txt"
nvidia-smi -q > "${RUN_ROOT}/metadata/nvidia_smi_${MODEL_SIZE}.txt"

python -m kvtrajectory.cli.train_sft --config "${CONFIG}"

# PEFT records model.name_or_path in each adapter_config.json. When training
# used a scratch-staged base, replace that ephemeral path with the durable model
# directory so every saved checkpoint remains independently loadable later.
if [[ "${STAGE_INPUTS_TO_SCRATCH}" == "1" ]]; then
  export OUTPUT_DIR PERSISTENT_MODEL_ID
  python - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ["OUTPUT_DIR"])
durable_base = os.environ["PERSISTENT_MODEL_ID"]
paths = sorted(root.glob("checkpoint-*/adapter_config.json"))
final_config = root / "final" / "adapter_config.json"
if final_config.exists():
    paths.append(final_config)
for path in paths:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["base_model_name_or_path"] = durable_base
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
print(f"[progress] normalized adapter base path in {len(paths)} files: {durable_base}", flush=True)
PY
fi

test -f "${OUTPUT_DIR}/final/adapter_config.json" || {
  echo "Final adapter was not written" >&2
  exit 3
}
echo "[progress] complete stage=train_${MODEL_SIZE}"

