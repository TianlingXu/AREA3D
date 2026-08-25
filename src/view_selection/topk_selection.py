import math
import heapq
import numpy as np

from utils.coord_transformation import make_Twc_gl_from_lookat
from uncertainty_quantification.uncertainty import compute_viewpoint_gain_3d
from view_selection.view_scoring import compute_max_fov_overlap_with_history
from view_selection.voxel_utils import get_elevation_angle


def select_topk_views_from_centers(
    selected_centers,
    uncertainty_3d,
    voxel_positions,
    cfg,
    fov_mask_cache,
    timer,
    memory_profiler,
):
    """Stage-2/3: expand centers to views and select final top-k with FOV filtering."""
    angle_step_deg = cfg.angle_step
    angles_deg = np.arange(0, 360, angle_step_deg, dtype=np.float32)

    print(f"\n[Iterative] === Stage 2: generate all orientations for {len(selected_centers)} centers ===")
    timer.start("Stage2_Generate All Orientations")

    all_candidate_Twcs = []
    all_candidate_metadata = []
    for ci, center_pos in enumerate(selected_centers):
        elevation_deg = get_elevation_angle(center_pos[2], verbose=False)
        elevation_rad = elevation_deg * math.pi / 180.0
        for angle_deg in angles_deg:
            angle_rad = angle_deg * math.pi / 180.0
            horizontal_dist = cfg.radius * math.cos(elevation_rad)
            dx = horizontal_dist * math.cos(angle_rad)
            dy = horizontal_dist * math.sin(angle_rad)
            dz = cfg.radius * math.sin(elevation_rad)
            tgt = center_pos + np.array([dx, dy, dz], dtype=np.float32)
            Twc = make_Twc_gl_from_lookat(center_pos, tgt)
            all_candidate_Twcs.append(Twc)
            all_candidate_metadata.append(
                {
                    "center_idx": ci,
                    "center_pos": center_pos.copy(),
                    "angle_deg": angle_deg,
                    "elevation_deg": elevation_deg,
                }
            )

    timer.end("Stage2_Generate All Orientations")
    memory_profiler.snapshot("Stage2_Generate All Orientations")
    print(
        f"[Iterative] generated {len(all_candidate_Twcs)} candidate views "
        f"({len(selected_centers)} centers x {len(angles_deg)} angles)"
    )

    print("[Iterative] computing uncertainty gain for all candidates...")
    timer.start("Stage2_Compute All Candidate Gains")
    all_gains = []
    for Twc in all_candidate_Twcs:
        gain = compute_viewpoint_gain_3d(
            Twc, uncertainty_3d, voxel_positions, fov_deg=cfg.fov_deg, max_depth=cfg.max_depth_3d
        )
        all_gains.append(gain)
    all_gains = np.array(all_gains)
    timer.end("Stage2_Compute All Candidate Gains")
    memory_profiler.snapshot("Stage2_Compute All Candidate Gains")

    print(f"\n[Iterative] === Stage 3: priority queue + FOV filter top-{cfg.top_k_views} views ===")
    timer.start("Stage3_Priority Queue FOV Filtering")
    priority_queue = [(-gain, idx) for idx, gain in enumerate(all_gains)]
    heapq.heapify(priority_queue)

    final_selected_Twcs = []
    final_selected_metadata = []
    filtered_candidates = []
    num_filtered_by_fov = 0
    fov_threshold_for_final = cfg.fov_overlap_threshold if not cfg.disable_fov_filter else 1.0
    initial_fov_threshold_for_final = fov_threshold_for_final

    while priority_queue:
        if cfg.top_k_views > 0 and len(final_selected_Twcs) >= cfg.top_k_views:
            break
        neg_gain, idx = heapq.heappop(priority_queue)
        candidate_Twc = all_candidate_Twcs[idx]
        candidate_meta = all_candidate_metadata[idx]
        gain = -neg_gain

        if len(final_selected_Twcs) > 0 and not cfg.disable_fov_filter:
            fov_overlap = compute_max_fov_overlap_with_history(
                candidate_Twc,
                final_selected_Twcs,
                fov_deg=cfg.fov_deg,
                num_samples=cfg.fov_mc_samples,
                max_depth=cfg.max_depth_3d,
                fov_mask_cache=fov_mask_cache,
                use_cache=cfg.enable_fov_cache,
            )
            if fov_overlap > fov_threshold_for_final:
                filtered_candidates.append((gain, idx, candidate_Twc, candidate_meta))
                num_filtered_by_fov += 1
                continue

        final_selected_Twcs.append(candidate_Twc)
        final_selected_metadata.append(candidate_meta)

    timer.end("Stage3_Priority Queue FOV Filtering")
    memory_profiler.snapshot("Stage3_Priority Queue FOV Filtering")
    print(
        f"[Iterative] priority queue done: candidates={len(all_candidate_Twcs)}, "
        f"FOV filtered={num_filtered_by_fov}, final={len(final_selected_Twcs)}/{cfg.top_k_views}"
    )

    timer.start("Stage3_Fallback Mechanism")
    if cfg.top_k_views > 0 and len(final_selected_Twcs) < cfg.top_k_views and not cfg.disable_fov_filter:
        shortfall = cfg.top_k_views - len(final_selected_Twcs)
        print(f"[Iterative] insufficient views ({shortfall} short); enabling fallback mechanism")

        max_retries = cfg.fov_fallback_max_retries
        threshold_step = cfg.fov_fallback_threshold_step
        for retry in range(max_retries):
            fov_threshold_for_final = min(fov_threshold_for_final + threshold_step, 1.0)
            filtered_queue = [(-gain, idx) for gain, idx, _, _ in filtered_candidates]
            heapq.heapify(filtered_queue)
            temp_twcs = final_selected_Twcs.copy()
            temp_meta = final_selected_metadata.copy()

            while filtered_queue and len(temp_twcs) < cfg.top_k_views:
                _, idx = heapq.heappop(filtered_queue)
                matched = [(g, i, t, m) for g, i, t, m in filtered_candidates if i == idx]
                if not matched:
                    continue
                _, _, candidate_Twc, candidate_meta = matched[0]
                if len(temp_twcs) > 0:
                    fov_overlap = compute_max_fov_overlap_with_history(
                        candidate_Twc,
                        temp_twcs,
                        fov_deg=cfg.fov_deg,
                        num_samples=cfg.fov_mc_samples,
                        max_depth=cfg.max_depth_3d,
                        fov_mask_cache=fov_mask_cache,
                        use_cache=cfg.enable_fov_cache,
                    )
                    if fov_overlap > fov_threshold_for_final:
                        continue
                temp_twcs.append(candidate_Twc)
                temp_meta.append(candidate_meta)

            final_selected_Twcs = temp_twcs
            final_selected_metadata = temp_meta
            print(
                f"  retry {retry+1}: threshold {fov_threshold_for_final:.2f} -> "
                f"selected {len(final_selected_Twcs)} views"
            )
            if len(final_selected_Twcs) >= cfg.top_k_views or fov_threshold_for_final >= 1.0:
                break

    timer.end("Stage3_Fallback Mechanism")

    if cfg.top_k_views > 0 and len(final_selected_Twcs) < cfg.top_k_views:
        remaining_needed = cfg.top_k_views - len(final_selected_Twcs)
        print(f"[Iterative] force-fill mode: adding {remaining_needed} more views")
        selected_indices = set()
        for selected_meta in final_selected_metadata:
            for idx, cand_meta in enumerate(all_candidate_metadata):
                if (
                    cand_meta["center_idx"] == selected_meta["center_idx"]
                    and abs(cand_meta["angle_deg"] - selected_meta["angle_deg"]) < 0.1
                ):
                    selected_indices.add(idx)
                    break

        remaining = [
            (all_gains[idx], idx, twc, meta)
            for idx, (twc, meta) in enumerate(zip(all_candidate_Twcs, all_candidate_metadata))
            if idx not in selected_indices
        ]
        remaining.sort(key=lambda x: x[0], reverse=True)
        for i in range(min(remaining_needed, len(remaining))):
            _, _, twc, meta = remaining[i]
            final_selected_Twcs.append(twc)
            final_selected_metadata.append(meta)

    if cfg.top_k_views > 0 and len(final_selected_Twcs) > cfg.top_k_views:
        final_gains = [
            compute_viewpoint_gain_3d(
                twc, uncertainty_3d, voxel_positions, fov_deg=cfg.fov_deg, max_depth=cfg.max_depth_3d
            )
            for twc in final_selected_Twcs
        ]
        sorted_indices = sorted(range(len(final_gains)), key=lambda i: final_gains[i], reverse=True)
        final_selected_Twcs = [final_selected_Twcs[i] for i in sorted_indices[: cfg.top_k_views]]
        final_selected_metadata = [final_selected_metadata[i] for i in sorted_indices[: cfg.top_k_views]]

    Twc_list = final_selected_Twcs
    print(f"[Iterative] final selection: {len(Twc_list)} views")
    if not cfg.disable_fov_filter:
        print(
            f"[Iterative] FOV threshold: {initial_fov_threshold_for_final:.2f} -> "
            f"{fov_threshold_for_final:.2f}"
        )

    center_angle_counts = {}
    for meta in final_selected_metadata:
        ci = meta["center_idx"]
        center_angle_counts[ci] = center_angle_counts.get(ci, 0) + 1
    angles_per_center = list(center_angle_counts.values())
    if angles_per_center:
        print(
            f"[Iterative] angles per center: min={min(angles_per_center)}, "
            f"max={max(angles_per_center)}, avg={np.mean(angles_per_center):.1f}"
        )
        print(f"[Iterative] centers used: {len(center_angle_counts)}/{len(selected_centers)}")

    return Twc_list
