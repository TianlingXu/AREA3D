#!/usr/bin/env bash
# Replay Habitat trajectories into NeRF-format initial datasets.
# Usage (from repo root): bash scripts/dataset/replay_initial.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC_DIR="${ROOT_DIR}/src"
cd "${SRC_DIR}"

INITIAL="${INITIAL:-15}"
SCENES=("office_0" "office_2" "office_4" "room_0")

for SCENE in "${SCENES[@]}"; do
  CONFIG_PATH="configs/scenario/scene/${SCENE}.yaml"
  TEST_POSE="../active_benchmark/initial_${INITIAL}/${SCENE}_seq1/test/traj_w_c.txt"
  TRAIN_POSE="../active_benchmark/initial_${INITIAL}/${SCENE}_seq1/train/traj_w_c.txt"
  TEST_OUT="../active_benchmark/initial_518_${INITIAL}/${SCENE}_seq1/nerf_dataset/test"
  TRAIN_OUT="../active_benchmark/initial_518_${INITIAL}/${SCENE}_seq1/nerf_dataset/train"

  echo "[SCENE] ${SCENE}"
  python envs/replay.py --config "${CONFIG_PATH}" --pose-file "${TEST_POSE}" --out-dir "${TEST_OUT}"
  python envs/replay.py --config "${CONFIG_PATH}" --pose-file "${TRAIN_POSE}" --out-dir "${TRAIN_OUT}"
done
