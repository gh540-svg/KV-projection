#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=$(cd -- "${SCRIPT_DIR}/.." && pwd)
REMOTE_HOST="${REMOTE_HOST:-22173342@wolffe.cdms.westernsydney.edu.au}"
REMOTE_PARENT="${REMOTE_PARENT:-/bigdata/users/22173342/experiments/EvoStrategy/qwen3_continual_baselines}"
REMOTE_NAME="${1:-kv_learning_math_exp1_$(date +%Y%m%d_%H%M%S)}"

if [[ ! "${REMOTE_NAME}" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "Remote folder name may contain only letters, digits, dot, underscore, and hyphen" >&2
  exit 2
fi

MATH_FILE="${PROJECT_DIR}/data/exp1/math_train_sft.jsonl"
CALIBRATION_FILE="${PROJECT_DIR}/data/exp1/fineweb_edu_calibration.jsonl"
MANIFEST_FILE="${PROJECT_DIR}/data/exp1/manifest.json"
test -f "${MATH_FILE}" || { echo "Missing ${MATH_FILE}; prepare the data first" >&2; exit 2; }
test -f "${CALIBRATION_FILE}" || { echo "Missing ${CALIBRATION_FILE}; prepare the data first" >&2; exit 2; }
test -f "${MANIFEST_FILE}" || { echo "Missing ${MANIFEST_FILE}; prepare the data first" >&2; exit 2; }
test "$(wc -l < "${MATH_FILE}" | tr -d ' ')" = "7500" || {
  echo "MATH file must contain exactly 7,500 lines" >&2
  exit 2
}

REMOTE_DIR="${REMOTE_PARENT}/${REMOTE_NAME}"
TEMP_DIR=$(mktemp -d)
test -n "${TEMP_DIR}" && test -d "${TEMP_DIR}"
trap 'rm -rf -- "${TEMP_DIR}"' EXIT
ARCHIVE="${TEMP_DIR}/${REMOTE_NAME}.tar.gz"

tar \
  --exclude='./outputs' \
  --exclude='./tests/_runtime' \
  --exclude='./.pytest_cache' \
  --exclude='./.pytest_tmp' \
  --exclude='./qwen_kv_trajectory.egg-info' \
  --exclude='*/__pycache__' \
  --exclude='*.pyc' \
  -C "${PROJECT_DIR}" \
  -czf "${ARCHIVE}" .

LOCAL_SHA=$(sha256sum "${ARCHIVE}" | awk '{print $1}')
ssh "${REMOTE_HOST}" "test ! -e '${REMOTE_DIR}' && mkdir -p '${REMOTE_DIR}'"
scp "${ARCHIVE}" "${REMOTE_HOST}:${REMOTE_DIR}/project.tar.gz"
ssh "${REMOTE_HOST}" "set -euo pipefail; \
  test \"\$(sha256sum '${REMOTE_DIR}/project.tar.gz' | awk '{print \$1}')\" = '${LOCAL_SHA}'; \
  tar -xzf '${REMOTE_DIR}/project.tar.gz' -C '${REMOTE_DIR}'; \
  test \"\$(wc -l < '${REMOTE_DIR}/data/exp1/math_train_sft.jsonl')\" -eq 7500; \
  rm -f '${REMOTE_DIR}/project.tar.gz'; \
  printf 'Upload verified: %s\\n' '${REMOTE_DIR}'"

printf '\nOpen this folder in VS Code Remote-SSH:\n%s\n\n' "${REMOTE_DIR}"
printf 'Then submit from the remote Bash terminal with:\n'
printf 'cd %q\n' "${REMOTE_DIR}"
printf 'export PROJECT_DIR="$PWD"\n'
printf 'export EXP1_MODE=full\n'
printf 'export SFT_DATA_PATH="$PWD/data/exp1/math_train_sft.jsonl"\n'
printf 'export CALIBRATION_DATA_PATH="$PWD/data/exp1/fineweb_edu_calibration.jsonl"\n'
printf 'export RUN_TAG="exp1_math_$(date +%%Y%%m%%d_%%H%%M%%S)"\n'
printf 'bash scripts/wolffe/submit_exp1.sh\n'
