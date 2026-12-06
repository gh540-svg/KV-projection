#!/usr/bin/env bash
set -euo pipefail

: "${PROJECT_DIR:?PROJECT_DIR is required}"
: "${RUN_ROOT:?RUN_ROOT is required}"
: "${EXP2_ROOT:?EXP2_ROOT is required}"

export EXP2_AUTONOMOUS=1
export EXP2_CONFIG_PATH="configs/wolffe/exp2_trajectory_autonomous.yaml"

test -f "${PROJECT_DIR}/${EXP2_CONFIG_PATH}"
if [[ -e "${EXP2_ROOT}/one_step" || -e "${EXP2_ROOT}/rollout" ]]; then
  echo "Refusing to reuse an Experiment-2 result directory: ${EXP2_ROOT}" >&2
  exit 2
fi

exec bash "${PROJECT_DIR}/scripts/wolffe/submit_exp2_trajectory.sh"
