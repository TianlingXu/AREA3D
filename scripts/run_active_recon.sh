#!/usr/bin/env bash
# Scene-level active reconstruction (VGGT-Omega + VLM).
# Usage (from repo root):
#   bash scripts/run_active_recon.sh [SCENE] [key=value overrides...]
# Examples:
#   bash scripts/run_active_recon.sh room_0
#   bash scripts/run_active_recon.sh office_0 top_k_views=60

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${ROOT_DIR}/src"
SCENE="${1:-room_0}"
if [[ $# -gt 0 ]]; then shift; fi

export VGGT_OMEGA_CHECKPOINT="${VGGT_OMEGA_CHECKPOINT:-}"
INITIAL_VIEW="${INITIAL_VIEW:-518_15}"
INITIAL_DATASET="${INITIAL_DATASET:-${ROOT_DIR}/active_benchmark/initial_${INITIAL_VIEW}/${SCENE}_seq1/nerf_dataset/train}"
OUT_DIR="${OUT_DIR:-${SRC_DIR}/outputs/hybrid_vggt_vlm_${SCENE}}"
RUN_CFG="configs/runs/${SCENE}.yaml"

# Optional env-based overrides (same keys as configs/runs/*.yaml)
OVERRIDES=()
OVERRIDES+=("out_dir=${OUT_DIR}")
OVERRIDES+=("initial_dataset=${INITIAL_DATASET}")
[[ -n "${VLM_MODEL_NAME:-}" ]] && OVERRIDES+=("vlm_model_name=${VLM_MODEL_NAME}")
[[ -n "${FUSION_METHOD:-}" ]] && OVERRIDES+=("fusion_method=${FUSION_METHOD}")
[[ -n "${VGGT_WEIGHT:-}" ]] && OVERRIDES+=("vggt_weight=${VGGT_WEIGHT}")
[[ -n "${VLM_WEIGHT:-}" ]] && OVERRIDES+=("vlm_weight=${VLM_WEIGHT}")
[[ -n "${UNCERTAINTY_DECAY:-}" ]] && OVERRIDES+=("uncertainty_decay=${UNCERTAINTY_DECAY}")
[[ -n "${INITIAL_WEIGHT_VALUE:-}" ]] && OVERRIDES+=("initial_weight_value=${INITIAL_WEIGHT_VALUE}")
[[ -n "${EXPLORATION_BONUS_SCALE:-}" ]] && OVERRIDES+=("exploration_bonus_scale=${EXPLORATION_BONUS_SCALE}")
[[ -n "${DIVERSITY_WEIGHT:-}" ]] && OVERRIDES+=("diversity_weight=${DIVERSITY_WEIGHT}")
[[ -n "${NUM_CENTERS:-}" ]] && OVERRIDES+=("num_centers=${NUM_CENTERS}")
[[ -n "${VOXEL_SIZE:-}" ]] && OVERRIDES+=("voxel_size=${VOXEL_SIZE}")
[[ -n "${ANGLE_STEP:-}" ]] && OVERRIDES+=("angle_step=${ANGLE_STEP}")
[[ -n "${TOP_K_VIEWS:-}" ]] && OVERRIDES+=("top_k_views=${TOP_K_VIEWS}")
[[ -n "${FOV_OVERLAP_THRESHOLD:-}" ]] && OVERRIDES+=("fov_overlap_threshold=${FOV_OVERLAP_THRESHOLD}")
[[ -n "${FOV_MC_SAMPLES:-}" ]] && OVERRIDES+=("fov_mc_samples=${FOV_MC_SAMPLES}")

if [[ ! -d "${INITIAL_DATASET}" ]]; then
  echo "[ERROR] Initial dataset not found: ${INITIAL_DATASET}"
  exit 1
fi
if [[ ! -f "${SRC_DIR}/${RUN_CFG}" ]]; then
  echo "[ERROR] Run config not found: ${SRC_DIR}/${RUN_CFG}"
  exit 1
fi

echo "[INFO] scene=${SCENE} config=${RUN_CFG}"
echo "[INFO] out=${OUT_DIR}"
echo "[INFO] initial=${INITIAL_DATASET}"

cd "${SRC_DIR}"

python active_recon.py \
  --config "${RUN_CFG}" \
  "${OVERRIDES[@]}" \
  "$@"
