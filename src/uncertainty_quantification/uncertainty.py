import numpy as np


def compute_viewpoint_gain_3d(Twc_gl, uncertainty_vol_3d, voxel_positions, fov_deg=90.0, max_depth=5.0):
    """Compute information gain from voxel uncertainty inside the camera frustum."""
    cam_pos = Twc_gl[:3, 3]
    cam_fwd = -Twc_gl[:3, 2]

    rel_pos = voxel_positions - cam_pos
    distances = np.linalg.norm(rel_pos, axis=1)
    depths = np.dot(rel_pos, cam_fwd)

    fov_rad = fov_deg * np.pi / 180.0
    cos_half_fov = np.cos(fov_rad / 2.0)
    directions = rel_pos / (distances[:, None] + 1e-8)
    cos_angles = np.dot(directions, cam_fwd)

    in_frustum = (depths > 0.1) & (depths < max_depth) & (cos_angles > cos_half_fov)

    if not np.any(in_frustum):
        return 0.0

    distance_weights = np.ones_like(distances)
    distance_weights[in_frustum] = 1.0 / (distances[in_frustum] + 0.5)

    gain = np.sum(uncertainty_vol_3d[in_frustum] * distance_weights[in_frustum])
    return float(gain)


def fuse_uncertainty_3d(
    uncertainty_vggt,
    uncertainty_vlm,
    voxel_positions_vggt,
    voxel_positions_vlm,
    method="weighted",
    vggt_weight=0.5,
    vlm_weight=0.5,
    initial_weight_tracker=None,
    exploration_bonus_scale=1.0,
    voxel_projector=None,
    apply_spatial_pruning=True,
):
    """Fuse VGGT and VLM 3D uncertainty maps, optionally adding exploration bonus."""
    print("\n[Fusion] fusing VGGT and VLM 3D uncertainty...")
    print(f"[Fusion] VGGT voxels: {len(uncertainty_vggt)}, VLM voxels: {len(uncertainty_vlm)}")
    print(f"[Fusion] method: {method}")
    assert len(uncertainty_vggt) == len(uncertainty_vlm)

    if len(uncertainty_vggt) == len(uncertainty_vlm):
        print("[Fusion] aligned voxel grids; fusing directly...")

        if method == "weighted":
            uncertainty_fused = vggt_weight * uncertainty_vggt + vlm_weight * uncertainty_vlm
            print(f"[Fusion] weighted: {vggt_weight:.2f} * VGGT + {vlm_weight:.2f} * VLM")

        elif method == "adaptive":
            geometric_mean = np.sqrt(uncertainty_vggt * uncertainty_vlm)
            arithmetic_mean = vggt_weight * uncertainty_vggt + vlm_weight * uncertainty_vlm
            adaptive_alpha = (uncertainty_vggt + uncertainty_vlm) / 2.0
            uncertainty_fused = adaptive_alpha * arithmetic_mean + (1 - adaptive_alpha) * geometric_mean
            print("[Fusion] adaptive: alpha * arithmetic + (1-alpha) * geometric")

        else:
            raise ValueError(f"Unknown fusion method: {method}. Supported: weighted, adaptive")

        voxel_positions = voxel_positions_vggt

    if uncertainty_fused.max() > uncertainty_fused.min():
        uncertainty_fused = (uncertainty_fused - uncertainty_fused.min()) / (
            uncertainty_fused.max() - uncertainty_fused.min()
        )

    print("[Fusion] fused uncertainty stats:")
    print(
        f"  - min={uncertainty_fused.min():.3f}, max={uncertainty_fused.max():.3f}, "
        f"mean={uncertainty_fused.mean():.3f}"
    )
    print(
        f"  - VGGT raw: min={uncertainty_vggt.min():.3f}, mean={uncertainty_vggt.mean():.3f}, "
        f"max={uncertainty_vggt.max():.3f}"
    )
    print(
        f"  - VLM raw: min={uncertainty_vlm.min():.3f}, mean={uncertainty_vlm.mean():.3f}, "
        f"max={uncertainty_vlm.max():.3f}"
    )

    if initial_weight_tracker is not None and voxel_projector is not None:
        print("\n[Fusion] adding exploration bonus for unobserved regions:")
        print("  strategy: rebuild full grid -> add bonus -> optional prune")

        voxel_shape = initial_weight_tracker.voxel_shape
        Nx, Ny, Nz = voxel_shape
        uncertainty_full = np.zeros(Nx * Ny * Nz, dtype=np.float32)

        voxel_indices = voxel_projector.world_to_voxel(voxel_positions)
        voxel_indices = np.round(voxel_indices).astype(np.int32)
        voxel_indices[:, 0] = np.clip(voxel_indices[:, 0], 0, Nx - 1)
        voxel_indices[:, 1] = np.clip(voxel_indices[:, 1], 0, Ny - 1)
        voxel_indices[:, 2] = np.clip(voxel_indices[:, 2], 0, Nz - 1)

        flat_indices = voxel_indices[:, 0] * (Ny * Nz) + voxel_indices[:, 1] * Nz + voxel_indices[:, 2]
        uncertainty_full[flat_indices] = uncertainty_fused

        print(f"  - pruned voxels: {len(uncertainty_fused)} -> full grid: {len(uncertainty_full)}")

        exploration_bonus_full = initial_weight_tracker.get_exploration_bonus()

        print(
            f"  - bonus stats: min={exploration_bonus_full.min():.3f}, "
            f"max={exploration_bonus_full.max():.3f}, mean={exploration_bonus_full.mean():.3f}"
        )
        print(f"  - scale: {exploration_bonus_scale}")

        uncertainty_full = uncertainty_full + exploration_bonus_scale * exploration_bonus_full

        if uncertainty_full.max() > uncertainty_full.min():
            uncertainty_full = (uncertainty_full - uncertainty_full.min()) / (
                uncertainty_full.max() - uncertainty_full.min()
            )

        print(
            f"  - after bonus: min={uncertainty_full.min():.3f}, "
            f"max={uncertainty_full.max():.3f}, mean={uncertainty_full.mean():.3f}"
        )

        if apply_spatial_pruning:
            pruning_threshold = exploration_bonus_scale * 0.01
            nonzero_mask = uncertainty_full > pruning_threshold
            nonzero_count = int(nonzero_mask.sum())

            print(
                f"  - spatial prune: threshold={pruning_threshold:.4f}, kept "
                f"{nonzero_count}/{len(uncertainty_full)} "
                f"({100*nonzero_count/len(uncertainty_full):.1f}%) voxels"
            )

            i_indices, j_indices, k_indices = np.meshgrid(
                np.arange(Nx), np.arange(Ny), np.arange(Nz), indexing="ij"
            )
            voxel_indices_full = np.stack(
                [i_indices.flatten(), j_indices.flatten(), k_indices.flatten()], axis=1
            ).astype(np.float32)
            voxel_positions_full = voxel_projector.voxel_to_world(voxel_indices_full)

            uncertainty_fused = uncertainty_full[nonzero_mask]
            voxel_positions = voxel_positions_full[nonzero_mask]

            print(f"  - final voxel count: {len(uncertainty_fused)}")
        else:
            print(f"  - spatial pruning disabled; returning full grid ({len(uncertainty_full)} voxels)")
            uncertainty_fused = uncertainty_full

            i_indices, j_indices, k_indices = np.meshgrid(
                np.arange(Nx), np.arange(Ny), np.arange(Nz), indexing="ij"
            )
            voxel_indices_full = np.stack(
                [i_indices.flatten(), j_indices.flatten(), k_indices.flatten()], axis=1
            ).astype(np.float32)
            voxel_positions = voxel_projector.voxel_to_world(voxel_indices_full)

        print("[Fusion] exploration bonus effect:")
        print(f"  - observed voxels before bonus: {len(uncertainty_fused)}")
        print(f"  - voxels after bonus (incl. unobserved): {len(uncertainty_fused)}")

    elif initial_weight_tracker is not None and voxel_projector is None:
        print(
            "\n[Fusion] warning: initial_weight_tracker set but voxel_projector is None; "
            "skipping exploration bonus"
        )

    return uncertainty_fused, voxel_positions
