#!/usr/bin/env bash
# Split Semantic-NeRF / Replica trajectories into train/test poses (FPS init set).
# Usage (from repo root):
#   bash scripts/dataset/split_train_test.sh
#   POSE_ROOT=/path/to/Replica_Dataset INITIAL=15 bash scripts/dataset/split_train_test.sh
#
# Expects per-scene trajectories at:
#   ${POSE_ROOT}/<scene>/Sequence_<SEQ>/traj_w_c.txt
# Writes:
#   active_benchmark/initial_${INITIAL}/<scene>_seq${SEQ}/{train,test}/traj_w_c.txt

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

POSE_ROOT="${POSE_ROOT:-Replica-Dataset/Replica_Dataset}"
INITIAL="${INITIAL:-10}"
SEQ="${SEQ:-1}"
if [[ -z "${SCENES:-}" ]]; then
  SCENES=(room_0)
else
  # shellcheck disable=SC2206
  SCENES=(${SCENES})
fi

SPLIT_PY="${ROOT_DIR}/scripts/dataset/split_replica_index.py"

for SCENE in "${SCENES[@]}"; do
  SEQ_DIR="${POSE_ROOT}/${SCENE}/Sequence_${SEQ}"
  OUT_DIR="active_benchmark/initial_${INITIAL}/${SCENE}_seq${SEQ}"
  if [[ ! -f "${SEQ_DIR}/traj_w_c.txt" ]]; then
    echo "[ERROR] missing trajectory: ${SEQ_DIR}/traj_w_c.txt"
    echo "        Download Semantic-NeRF poses and set POSE_ROOT (see DATASET_GENERATION.md)."
    exit 1
  fi
  echo "[SPLIT] ${SCENE} -> ${OUT_DIR}"
  python "${SPLIT_PY}" \
    --seq-dir "${SEQ_DIR}" \
    --out-dir "${OUT_DIR}" \
    --test-strategy stride --test-stride 200 \
    --init-k "${INITIAL}"
done

echo "[INFO] done. Next: bash scripts/dataset/replay_initial.sh"
