import numpy as np


def compute_fov_overlap_monte_carlo(
    Twc1,
    Twc2,
    fov_deg=90.0,
    num_samples=200,
    max_depth=5.0,
    fov_mask_cache=None,
    use_cache=True,
):
    """Estimate frustum overlap between two cameras via Monte Carlo sampling.

    Strategy:
    1. Sample 3D points inside camera1's frustum
    2. Count how many are also visible in camera2's frustum
    3. overlap_ratio = visible_in_both / total_samples

    Args:
        Twc1, Twc2: camera poses (4, 4)
        fov_deg: field of view in degrees
        num_samples: number of Monte Carlo samples
        max_depth: maximum depth in meters (minimum fixed at 0.5 m)
        fov_mask_cache: optional FOVMaskCache instance
        use_cache: whether to reuse cached samples

    Returns:
        overlap_ratio in [0, 1]; higher means more similar views
    """
    aspect_ratio = 1.0
    depth_min = 0.5

    if use_cache and fov_mask_cache is not None:
        points_3d_cam1 = fov_mask_cache.get_or_compute_mask(Twc1, use_cache=True)
    else:
        cam1_pos = Twc1[:3, 3]
        cam1_fwd = -Twc1[:3, 2]
        cam1_right = Twc1[:3, 0]
        cam1_up = Twc1[:3, 1]

        fov_rad = fov_deg * np.pi / 180.0
        half_fov_h = fov_rad / 2.0
        half_fov_v = np.arctan(np.tan(half_fov_h) / aspect_ratio)

        np.random.seed(None)
        depths = np.random.uniform(depth_min, max_depth, num_samples)
        angles_h = np.random.uniform(-half_fov_h, half_fov_h, num_samples)
        angles_v = np.random.uniform(-half_fov_v, half_fov_v, num_samples)

        directions = np.zeros((num_samples, 3), dtype=np.float32)
        for i in range(num_samples):
            dir_vec = cam1_fwd + np.tan(angles_h[i]) * cam1_right + np.tan(angles_v[i]) * cam1_up
            dir_vec = dir_vec / (np.linalg.norm(dir_vec) + 1e-8)
            directions[i] = dir_vec

        points_3d_cam1 = cam1_pos + directions * depths[:, None]

    cam2_pos = Twc2[:3, 3]
    cam2_fwd = -Twc2[:3, 2]

    rel_pos = points_3d_cam1 - cam2_pos
    distances = np.linalg.norm(rel_pos, axis=1)
    depths_cam2 = np.dot(rel_pos, cam2_fwd)

    fov_rad = fov_deg * np.pi / 180.0
    cos_half_fov = np.cos(fov_rad / 2.0)
    directions_cam2 = rel_pos / (distances[:, None] + 1e-8)
    cos_angles = np.dot(directions_cam2, cam2_fwd)

    in_frustum_cam2 = (
        (depths_cam2 > 0.1) & (depths_cam2 < max_depth * 1.5) & (cos_angles > cos_half_fov)
    )

    overlap_ratio = np.sum(in_frustum_cam2) / len(points_3d_cam1)
    return overlap_ratio


def compute_max_fov_overlap_with_history(
    candidate_Twc,
    selected_Twcs,
    fov_deg=90.0,
    num_samples=200,
    max_depth=5.0,
    fov_mask_cache=None,
    use_cache=True,
):
    """Max similarity between a candidate view and all previously selected views.

    Combines position distance, viewing direction, and spatial frustum overlap.

    Returns:
        max_overlap in [0, 1]
    """
    if len(selected_Twcs) == 0:
        return 0.0

    cand_pos = candidate_Twc[:3, 3]
    cand_fwd = -candidate_Twc[:3, 2]

    overlaps = []
    for hist_Twc in selected_Twcs:
        hist_pos = hist_Twc[:3, 3]
        hist_fwd = -hist_Twc[:3, 2]

        pos_dist = np.linalg.norm(cand_pos - hist_pos)
        pos_similarity = np.exp(-pos_dist / 1.0)

        direction_similarity = np.dot(cand_fwd, hist_fwd)
        direction_similarity = (direction_similarity + 1.0) / 2.0

        spatial_overlap = compute_fov_overlap_monte_carlo(
            candidate_Twc,
            hist_Twc,
            fov_deg=fov_deg,
            num_samples=num_samples,
            max_depth=max_depth,
            fov_mask_cache=fov_mask_cache,
            use_cache=use_cache,
        )

        weights = [0.2, 0.4, 0.4]  # position, direction, spatial overlap
        combined_similarity = (
            weights[0] * pos_similarity
            + weights[1] * direction_similarity
            + weights[2] * spatial_overlap
        )
        overlaps.append(combined_similarity)

    return np.max(overlaps) if overlaps else 0.0
