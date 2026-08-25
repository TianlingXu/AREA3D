#!/usr/bin/env bash
# Merge initial + collected images into a NeRF-style dataset (prefix naming).
# Usage:
#   bash scripts/dataset/merge_nerf_dataset.sh [COLLECTED_DATA_DIR] [SCENE] [SEQ] [INITIAL_VIEW]

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SRC_DIR="${ROOT_DIR}/src"

SCENE="${2:-office_4}"
SEQ="${3:-1}"
INITIAL_VIEW="${4:-15}"

COLLECTED_DATA_DIR="${1:-${SRC_DIR}/outputs/vggt_${SCENE}_fov/images}"
MERGED_DATASET="${ROOT_DIR}/active_benchmark/vggt_${SCENE}_fov/${SCENE}_seq${SEQ}/nerf_dataset"
INITIAL_DATASET="${ROOT_DIR}/active_benchmark/initial_800_${INITIAL_VIEW}/${SCENE}_seq${SEQ}/nerf_dataset"

TRAIN_DIR="${MERGED_DATASET}/train/images"
TEST_DIR="${MERGED_DATASET}/test/images"

rm -rf "$MERGED_DATASET"
mkdir -p "$TRAIN_DIR" "$TEST_DIR"

echo "Initial:   $INITIAL_DATASET"
echo "Collected: $COLLECTED_DATA_DIR"
echo "Merged:    $MERGED_DATASET"

copy_with_prefix () {
  local src_dir="$1"; local dst_dir="$2"; local prefix="$3"
  if [ -d "$src_dir" ]; then
    shopt -s nullglob
    for f in "$src_dir"/*.{png,PNG,jpg,JPG,jpeg,JPEG}; do
      cp -n "$f" "${dst_dir}/${prefix}$(basename "$f")"
    done
    shopt -u nullglob
  fi
}

copy_with_prefix "${INITIAL_DATASET}/train/images" "$TRAIN_DIR" "tr_"
copy_with_prefix "$COLLECTED_DATA_DIR" "$TRAIN_DIR" "col_"
mkdir -p "${MERGED_DATASET}/train/sparse/0" "${MERGED_DATASET}/test/sparse/0"

N_TRAIN=$(find "$TRAIN_DIR" -maxdepth 1 -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) | wc -l | tr -d ' ')
N_TEST=$(find "$TEST_DIR"  -maxdepth 1 -type f \( -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' \) | wc -l | tr -d ' ')
echo "Done. train=${N_TRAIN} test=${N_TEST} -> ${MERGED_DATASET}"
