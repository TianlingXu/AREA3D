import math
import numpy as np

from utils.coord_transformation import make_Twc_gl_from_lookat
from uncertainty_quantification.uncertainty import compute_viewpoint_gain_3d
from view_selection.view_scoring import compute_max_fov_overlap_with_history
from view_selection.voxel_utils import get_elevation_angle, simulate_view_frustum_uncertainty_decay

try:
    from joblib import Parallel, delayed
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False


def compute_pose_diversity_bonus(candidate_Twc, selected_Twcs, diversity_weight=1.0):
    """Compute pose diversity bonus w.r.t. selected views."""
    if len(selected_Twcs) == 0:
        return 0.0

    candidate_pos = candidate_Twc[:3, 3]
    candidate_rot = candidate_Twc[:3, :3]
    position_diffs = []
    rotation_diffs = []

    for selected_Twc in selected_Twcs:
        selected_pos = selected_Twc[:3, 3]
        selected_rot = selected_Twc[:3, :3]
        position_diffs.append(np.linalg.norm(candidate_pos - selected_pos))

        candidate_fwd = -candidate_rot[:, 2]
        selected_fwd = -selected_rot[:, 2]
        cos_angle = np.dot(candidate_fwd, selected_fwd)
        rotation_diffs.append(np.arccos(np.clip(cos_angle, -1, 1)))

    min_pos_diff = np.min(position_diffs)
    min_rot_diff = np.min(rotation_diffs)
    pos_bonus = np.sqrt(min_pos_diff / 0.3)
    rot_bonus = (min_rot_diff / (np.pi / 4)) ** 0.7
    raw_diversity = 0.3 * pos_bonus + 0.7 * rot_bonus
    return diversity_weight * raw_diversity


def _evaluate_single_center(
    center_pos,
    angles_deg,
    uncertainty_3d,
    voxel_positions,
    selected_Twcs,
    cfg,
    current_fov_threshold,
    fov_mask_cache,
):
    """Evaluate all orientations for a single center."""
    elevation_deg = get_elevation_angle(center_pos[2], verbose=False)
    elevation_rad = elevation_deg * math.pi / 180.0

    Twc_candidates = []
    angle_list = []
    for angle_deg in angles_deg:
        angle_rad = angle_deg * math.pi / 180.0
        horizontal_dist = cfg.radius * math.cos(elevation_rad)
        dx = horizontal_dist * math.cos(angle_rad)
        dy = horizontal_dist * math.sin(angle_rad)
        dz = cfg.radius * math.sin(elevation_rad)
        tgt = center_pos + np.array([dx, dy, dz], dtype=np.float32)
        Twc = make_Twc_gl_from_lookat(center_pos, tgt)
        Twc_candidates.append(Twc)
        angle_list.append(angle_deg)

    gains_at_center = []
    uncertainty_gains_at_center = []
    diversity_bonuses_at_center = []

    for Twc in Twc_candidates:
        if len(selected_Twcs) > 0 and not cfg.disable_fov_filter:
            fov_overlap = compute_max_fov_overlap_with_history(
                Twc,
                selected_Twcs,
                fov_deg=cfg.fov_deg,
                num_samples=cfg.fov_mc_samples,
                max_depth=cfg.max_depth_3d,
                fov_mask_cache=fov_mask_cache,
                use_cache=cfg.enable_fov_cache,
            )
            if fov_overlap > current_fov_threshold:
                gains_at_center.append(-float("inf"))
                uncertainty_gains_at_center.append(0.0)
                diversity_bonuses_at_center.append(0.0)
                continue

        uncertainty_gain = compute_viewpoint_gain_3d(
            Twc,
            uncertainty_3d,
            voxel_positions,
            fov_deg=cfg.fov_deg,
            max_depth=cfg.max_depth_3d,
        )
        diversity_bonus = compute_pose_diversity_bonus(Twc, selected_Twcs, cfg.diversity_weight)
        total_gain = uncertainty_gain + diversity_bonus
        gains_at_center.append(total_gain)
        uncertainty_gains_at_center.append(uncertainty_gain)
        diversity_bonuses_at_center.append(diversity_bonus)

    gains_at_center = np.array(gains_at_center)
    best_idx_at_center = np.argmax(gains_at_center)
    return {
        "max_gain": gains_at_center[best_idx_at_center],
        "best_Twc": Twc_candidates[best_idx_at_center],
        "best_angle": angle_list[best_idx_at_center],
        "best_uncertainty": uncertainty_gains_at_center[best_idx_at_center],
        "best_diversity": diversity_bonuses_at_center[best_idx_at_center],
        "candidate_info": {
            "Twc_list": Twc_candidates,
            "angle_list": angle_list,
            "gains": gains_at_center,
            "uncertainty_gains": np.array(uncertainty_gains_at_center),
            "diversity_bonuses": np.array(diversity_bonuses_at_center),
        },
    }


def _emergency_select_without_fov(
    candidate_positions, selected_centers, angles_deg, uncertainty_3d, voxel_positions, cfg
):
    """Fallback: ignore FOV filtering, pick highest uncertainty-gain view."""
    emergency_best_gain = -1.0
    emergency_best_Twc = None
    emergency_best_center = None
    emergency_best_angle = 0.0
    emergency_best_uncertainty = 0.0

    for center_pos in candidate_positions:
        if any(np.allclose(center_pos, sc) for sc in selected_centers):
            continue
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

            uncertainty_gain = compute_viewpoint_gain_3d(
                Twc, uncertainty_3d, voxel_positions, fov_deg=cfg.fov_deg, max_depth=cfg.max_depth_3d
            )
            if uncertainty_gain > emergency_best_gain:
                emergency_best_gain = uncertainty_gain
                emergency_best_Twc = Twc
                emergency_best_center = center_pos
                emergency_best_angle = angle_deg
                emergency_best_uncertainty = uncertainty_gain

    return (
        emergency_best_Twc,
        emergency_best_center,
        emergency_best_gain,
        emergency_best_uncertainty,
        emergency_best_angle,
    )


def run_iterative_center_selection(
    candidate_positions,
    uncertainty_3d,
    voxel_positions,
    cfg,
    fov_mask_cache,
    initial_weight_tracker,
    voxel_projector,
    timer,
    memory_profiler,
):
    """Stage-1 iterative greedy center selection with uncertainty decay."""
    angle_step_deg = cfg.angle_step
    angles_deg = np.arange(0, 360, angle_step_deg, dtype=np.float32)

    selected_Twcs = []
    selected_centers = []
    current_fov_threshold = cfg.fov_overlap_threshold
    initial_fov_threshold = current_fov_threshold
    fov_threshold_increment = cfg.fov_threshold_increment
    max_fov_threshold = cfg.fov_threshold_max
    num_threshold_increases = 0
    max_threshold_increases = cfg.fov_threshold_max_increases

    print("[Iterative] FOV fallback configuration:")
    print(f"  - initial FOV threshold: {initial_fov_threshold:.2f}")
    print(f"  - increment per retry: {fov_threshold_increment:.2f}")
    print(f"  - max threshold: {max_fov_threshold:.2f}")
    print(f"  - max retries: {max_threshold_increases}")
    print("  - strategy: raise threshold immediately when all candidates are filtered")

    timer.start("Iterative Viewpoint Selection Total")
    for iter_i in range(cfg.num_centers):
        iter_timer_name = f"Iteration_{iter_i+1}"
        timer.start(iter_timer_name)
        print(f"\n[Iterative] === Iteration {iter_i+1}/{cfg.num_centers} ===")

        if num_threshold_increases > 0:
            print(
                f"  [INFO] current FOV threshold: {current_fov_threshold:.3f} "
                f"(raised {num_threshold_increases} time(s))"
            )

        if uncertainty_3d.mean() < 0.01:
            print(
                f"[Iterative] uncertainty is very low ({uncertainty_3d.mean():.4f}); stopping early"
            )
            timer.end(iter_timer_name)
            break

        best_gain = -1.0
        best_Twc = None
        best_center = None
        best_uncertainty_gain = 0.0
        best_diversity_bonus = 0.0
        best_angle = 0.0
        best_center_candidates = None

        timer.start(f"{iter_timer_name}_Center Evaluation")
        available_centers = [
            ci
            for ci, center_pos in enumerate(candidate_positions)
            if not any(np.allclose(center_pos, sc) for sc in selected_centers)
        ]

        if len(available_centers) == 0:
            print("[Iterative] all candidate centers have already been selected")
            print(f"  selected: {len(selected_centers)}/{cfg.num_centers}")
            print(f"  candidate pool: {len(candidate_positions)} centers")
            print("  reason: candidate pool is too small")
            print("  hint: decrease --voxel-size or widen --x/--y/--z range")
            break

        if iter_i == 0 or (iter_i + 1) % 5 == 0:
            print(
                f"  [INFO] available centers: {len(available_centers)}/{len(candidate_positions)}"
            )

        n_jobs = cfg.n_jobs
        use_parallel = JOBLIB_AVAILABLE and n_jobs > 1 and len(available_centers) > 10
        if use_parallel:
            print(f"  [INFO] parallel center evaluation (n_jobs={n_jobs})")
            results = Parallel(n_jobs=n_jobs, backend="threading")(
                delayed(_evaluate_single_center)(
                    candidate_positions[ci],
                    angles_deg,
                    uncertainty_3d,
                    voxel_positions,
                    selected_Twcs,
                    cfg,
                    current_fov_threshold,
                    fov_mask_cache,
                )
                for ci in available_centers
            )
            best_result = max(results, key=lambda x: x["max_gain"])
            best_gain = best_result["max_gain"]
            best_Twc = best_result["best_Twc"]
            best_uncertainty_gain = best_result["best_uncertainty"]
            best_diversity_bonus = best_result["best_diversity"]
            best_angle = best_result["best_angle"]
            best_center_candidates = best_result["candidate_info"]
            best_center = candidate_positions[available_centers[np.argmax([r["max_gain"] for r in results])]]
        else:
            for ci in available_centers:
                center_pos = candidate_positions[ci]
                result = _evaluate_single_center(
                    center_pos,
                    angles_deg,
                    uncertainty_3d,
                    voxel_positions,
                    selected_Twcs,
                    cfg,
                    current_fov_threshold,
                    fov_mask_cache,
                )
                if result["max_gain"] > best_gain:
                    best_gain = result["max_gain"]
                    best_Twc = result["best_Twc"]
                    best_center = center_pos
                    best_uncertainty_gain = result["best_uncertainty"]
                    best_diversity_bonus = result["best_diversity"]
                    best_angle = result["best_angle"]
                    best_center_candidates = result["candidate_info"]

        timer.end(f"{iter_timer_name}_Center Evaluation")

        if best_Twc is None or best_gain <= -1.0 or np.isinf(best_gain):
            print("[Iterative] all candidate views were filtered by FOV this round")
            print(f"  selected so far: {len(selected_centers)}/{cfg.num_centers}")
            print(f"  current FOV threshold: {current_fov_threshold:.3f}")

            if num_threshold_increases < max_threshold_increases:
                old_threshold = current_fov_threshold
                current_fov_threshold = min(current_fov_threshold + fov_threshold_increment, max_fov_threshold)
                num_threshold_increases += 1
                print(
                    f"  [FOV retry {num_threshold_increases}/{max_threshold_increases}] "
                    f"{old_threshold:.3f} -> {current_fov_threshold:.3f}"
                )
                timer.end(iter_timer_name)
                continue

            emergency = _emergency_select_without_fov(
                candidate_positions, selected_centers, angles_deg, uncertainty_3d, voxel_positions, cfg
            )
            best_Twc, best_center, best_gain, best_uncertainty_gain, best_angle = emergency
            best_diversity_bonus = 0.0
            best_center_candidates = None
            if best_Twc is None or best_gain <= 0:
                print("[Iterative] cannot continue: no valid view even without FOV filtering")
                break

        if best_gain < 0.01 and uncertainty_3d.mean() < 0.05:
            print(
                f"[Iterative] scene appears sufficiently observed "
                f"(gain={best_gain:.4f}, mean_unc={uncertainty_3d.mean():.4f})"
            )
            break

        num_filtered_angles = np.sum(np.isinf(best_center_candidates["gains"])) if best_center_candidates else 0
        total_angles = len(best_center_candidates["gains"]) if best_center_candidates else 0
        print(
            f"[Iterative] selected center {iter_i}: "
            f"[{best_center[0]:.2f}, {best_center[1]:.2f}, {best_center[2]:.2f}]"
        )
        print(
            f"            best angle: {best_angle:.1f} deg, "
            f"uncertainty={best_uncertainty_gain:.2f}, "
            f"diversity={best_diversity_bonus:.2f}, total={best_gain:.2f}"
        )
        if not cfg.disable_fov_filter and total_angles > 0:
            filter_rate = 100 * num_filtered_angles / total_angles
            print(f"            FOV filtered: {num_filtered_angles}/{total_angles} ({filter_rate:.1f}%)")

        selected_centers.append(best_center)
        selected_Twcs.append(best_Twc)

        timer.start(f"{iter_timer_name}_Uncertainty Decay")
        uncertainty_3d, num_affected = simulate_view_frustum_uncertainty_decay(
            best_Twc,
            uncertainty_3d,
            voxel_positions,
            decay_factor=cfg.uncertainty_decay,
            fov_deg=cfg.fov_deg,
            max_depth=cfg.max_depth_3d,
        )
        timer.end(f"{iter_timer_name}_Uncertainty Decay")

        timer.start(f"{iter_timer_name}_Initial Weight Update")
        initial_weight_tracker.update_after_selection(
            best_Twc,
            voxel_projector,
            fov_deg=cfg.fov_deg,
            max_depth=cfg.max_depth_3d,
            decay_factor=cfg.uncertainty_decay,
        )
        timer.end(f"{iter_timer_name}_Initial Weight Update")

        print(
            f"[Iterative] uncertainty update: affected {num_affected} voxels, "
            f"mean={uncertainty_3d.mean():.3f}, max={uncertainty_3d.max():.3f}"
        )
        timer.end(iter_timer_name)
        if (iter_i + 1) % 5 == 0 or iter_i == 0:
            memory_profiler.snapshot(f"Iteration_{iter_i+1}_Complete")

    timer.end("Iterative Viewpoint Selection Total")
    memory_profiler.snapshot("Iterative Viewpoint Selection Complete")
    if not cfg.disable_fov_filter:
        print(
            f"[Iterative] FOV threshold: {initial_fov_threshold:.3f} -> "
            f"{current_fov_threshold:.3f} (raised {num_threshold_increases} time(s))"
        )
    return selected_centers, selected_Twcs, uncertainty_3d
