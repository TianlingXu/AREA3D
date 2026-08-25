#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Split traj_w_c.txt into train/test without any coordinate or format change.

Input:
  SEQ_DIR/
    traj_w_c.txt   # each line: 16 floats (row-major 4x4), C2W in your current convention

Output (under OUT_DIR):
  train/traj_w_c.txt   # only selected train frames, original order preserved
  test/traj_w_c.txt    # only selected test frames, original order preserved
  indices_train.txt    # original indices included in train (one per line)
  indices_test.txt     # original indices included in test
  indices_pool.txt     # leftover indices (neither train nor test)

Notes:
  - No OpenCV/OpenGL conversion, no reformatting. Lines are copied verbatim.
  - Train selection uses FPS on camera centers (Twc[:3,3]) unless --init-k <= 0,
    in which case ALL remaining frames after test are used as train.
"""




import argparse, math
from pathlib import Path
from typing import List
import numpy as np

# ------------------------- utils -------------------------

def read_traj_lines(traj_path: Path) -> List[str]:
    lines = [ln.rstrip("\n") for ln in traj_path.read_text().splitlines() if ln.strip()]
    if not lines:
        raise RuntimeError(f"Empty traj file: {traj_path}")
    # sanity: each line should have 16 floats
    for i, ln in enumerate(lines[:5]):  # spot-check first few
        parts = ln.replace(",", " ").split()
        if len(parts) != 16:
            raise ValueError(f"[line {i}] not 16 elems: {ln[:80]} ...")
    return lines

def parse_Twc_from_line(ln: str) -> np.ndarray:
    vals = list(map(float, ln.replace(",", " ").split()))
    M = np.array(vals, dtype=np.float64).reshape(4,4)
    return M

def farthest_point_sampling(points: np.ndarray, k: int, seed_idx: int = None) -> List[int]:
    """Simple FPS on Euclidean distances. points: [N,3] -> indices (len=min(k,N))"""
    N = points.shape[0]
    if N == 0 or k <= 0: return []
    k = min(k, N)
    if seed_idx is None:
        center = points.mean(axis=0, keepdims=True)
        d0 = np.linalg.norm(points - center, axis=1)
        seed_idx = int(np.argmax(d0))
    selected = [seed_idx]
    min_d = np.linalg.norm(points - points[seed_idx], axis=1)
    for _ in range(1, k):
        nxt = int(np.argmax(min_d))
        selected.append(nxt)
        d_new = np.linalg.norm(points - points[nxt], axis=1)
        min_d = np.minimum(min_d, d_new)
    return sorted(selected)

def build_test_indices(n: int, strategy: str, stride: int, indices: List[int]) -> List[int]:
    if strategy == "stride":
        s = max(1, int(stride))
        return list(range(0, n, s))
    elif strategy == "indices":
        return sorted([i for i in indices if 0 <= i < n])
    else:
        raise ValueError("TEST_STRATEGY must be 'stride' or 'indices'.")

def write_lines(path: Path, lines: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")

# ------------------------- main -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-dir", required=True, type=Path, help="Path to Sequence_x folder containing traj_w_c.txt")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output base dir (will create train/ and test/)")
    ap.add_argument("--test-strategy", default="stride", choices=["stride","indices"])
    ap.add_argument("--test-stride", type=int, default=50)
    ap.add_argument("--test-indices", type=str, default="", help="Comma-separated indices for TEST when strategy=indices")
    ap.add_argument("--init-k", type=int, default=120, help="Train size via FPS on remaining; <=0 means use ALL remaining")
    args = ap.parse_args()

    traj_path = args.seq_dir / "traj_w_c.txt"
    lines = read_traj_lines(traj_path)
    n = len(lines)

    test_idxs = build_test_indices(
        n=n,
        strategy=args.test_strategy,
        stride=args.test_stride,
        indices=[int(x) for x in args.test_indices.split(",") if x.strip().isdigit()]
    )
    test_set = set(test_idxs)

    # Remaining frames (candidates for train)
    remain_idxs = np.array([i for i in range(n) if i not in test_set], dtype=int)
    if remain_idxs.size == 0:
        raise RuntimeError("No frames left for train after removing test.")

    # Decide train indices
    if args.init_k is None or args.init_k <= 0 or args.init_k >= remain_idxs.size:
        train_idxs = sorted(remain_idxs.tolist())
    else:
        # FPS on camera centers from Twc (parsed from text)
        centers_remain = []
        for i in remain_idxs:
            T = parse_Twc_from_line(lines[i])
            centers_remain.append(T[:3, 3])
        centers_remain = np.asarray(centers_remain, dtype=np.float64)
        center_mean = centers_remain.mean(axis=0, keepdims=True)
        seed_local = int(np.argmax(np.linalg.norm(centers_remain - center_mean, axis=1)))
        sel_local = farthest_point_sampling(centers_remain, args.init_k, seed_idx=seed_local)
        train_idxs = sorted(remain_idxs[sel_local].tolist())

    # Pool (leftovers)
    train_set = set(train_idxs)
    pool_idxs = [i for i in range(n) if (i not in test_set) and (i not in train_set)]

    # Write split traj files (preserve original order in each)
    out_train = args.out_dir / "train" / "traj_w_c.txt"
    out_test  = args.out_dir / "test"  / "traj_w_c.txt"
    write_lines(out_train, [lines[i] for i in train_idxs])
    write_lines(out_test,  [lines[i] for i in test_idxs])

    # Write indices mapping for traceability
    write_lines(args.out_dir / "indices_train.txt", [str(i) for i in train_idxs])
    write_lines(args.out_dir / "indices_test.txt",  [str(i) for i in test_idxs])
    write_lines(args.out_dir / "indices_pool.txt",  [str(i) for i in pool_idxs])

    # Sanity
    assert set(train_idxs).isdisjoint(test_idxs), "train ∩ test should be empty."

    print("=== DONE ===")
    print(f"Total frames : {n}")
    print(f"Test frames  : {len(test_idxs)}  (strategy={args.test_strategy}, stride={args.test_stride}, indices={args.test_indices or '-'})")
    print(f"Train frames : {len(train_idxs)}  (init_k={args.init_k} {'(ALL remain)' if args.init_k<=0 or args.init_k>=remain_idxs.size else '(FPS)'} )")
    print(f"Pool frames  : {len(pool_idxs)}")
    print(f"Wrote: {out_train}")
    print(f"Wrote: {out_test}")
    print(f"Also: indices_train.txt / indices_test.txt / indices_pool.txt under {args.out_dir}")

if __name__ == "__main__":
    main()
