import json
import os

import numpy as np


class FOVMaskCache:
    """Cache Monte Carlo frustum sample points per camera pose."""

    def __init__(self, fov_deg=90.0, aspect_ratio=1.0, num_samples=200, depth_range=(0.5, 5.0)):
        """
        Args:
            fov_deg: field of view in degrees
            aspect_ratio: image aspect ratio
            num_samples: number of Monte Carlo samples
            depth_range: depth range (min, max) in meters
        """
        self.fov_deg = fov_deg
        self.aspect_ratio = aspect_ratio
        self.num_samples = num_samples
        self.depth_range = depth_range

        self.mask_cache = {}
        self.cache_hits = 0
        self.cache_misses = 0

        self.fov_rad = fov_deg * np.pi / 180.0
        self.half_fov_h = self.fov_rad / 2.0
        self.half_fov_v = np.arctan(np.tan(self.half_fov_h) / aspect_ratio)

    def _get_Twc_hash(self, Twc):
        """Hash a pose for cache lookup."""
        pos = Twc[:3, 3]
        rot_col0 = Twc[:3, 0]
        rot_col1 = Twc[:3, 1]
        rot_col2 = Twc[:3, 2]

        return (
            f"{pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}|"
            f"{rot_col0[0]:.3f},{rot_col0[1]:.3f},{rot_col0[2]:.3f}|"
            f"{rot_col1[0]:.3f},{rot_col1[1]:.3f},{rot_col1[2]:.3f}|"
            f"{rot_col2[0]:.3f},{rot_col2[1]:.3f},{rot_col2[2]:.3f}"
        )

    def get_or_compute_mask(self, Twc, use_cache=True):
        """Return cached or newly computed frustum sample points."""
        if not use_cache:
            return self._compute_mask(Twc)

        twc_hash = self._get_Twc_hash(Twc)

        if twc_hash in self.mask_cache:
            self.cache_hits += 1
            return self.mask_cache[twc_hash]

        self.cache_misses += 1
        points_3d = self._compute_mask(Twc)
        self.mask_cache[twc_hash] = points_3d
        return points_3d

    def _compute_mask(self, Twc):
        """Sample 3D points inside the camera frustum."""
        cam_pos = Twc[:3, 3]
        cam_fwd = -Twc[:3, 2]
        cam_right = Twc[:3, 0]
        cam_up = Twc[:3, 1]

        depth_min, depth_max = self.depth_range

        twc_hash = self._get_Twc_hash(Twc)
        seed = hash(twc_hash) % (2**31)
        np.random.seed(seed)

        depths = np.random.uniform(depth_min, depth_max, self.num_samples)
        angles_h = np.random.uniform(-self.half_fov_h, self.half_fov_h, self.num_samples)
        angles_v = np.random.uniform(-self.half_fov_v, self.half_fov_v, self.num_samples)

        directions = np.zeros((self.num_samples, 3), dtype=np.float32)
        for i in range(self.num_samples):
            dir_vec = cam_fwd + np.tan(angles_h[i]) * cam_right + np.tan(angles_v[i]) * cam_up
            dir_vec = dir_vec / (np.linalg.norm(dir_vec) + 1e-8)
            directions[i] = dir_vec

        return cam_pos + directions * depths[:, None]

    def clear_cache(self):
        self.mask_cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0

    def get_stats(self):
        total = self.cache_hits + self.cache_misses
        hit_rate = self.cache_hits / total if total > 0 else 0.0
        return {
            "cache_size": len(self.mask_cache),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "hit_rate": hit_rate,
        }


class VoxelInitialWeightTracker:
    """Track per-voxel initial weights for exploration bonus on unobserved regions."""

    def __init__(self, voxel_shape, initial_value=0.5):
        """
        Args:
            voxel_shape: (Nx, Ny, Nz) grid shape
            initial_value: prior weight for fully unobserved voxels
        """
        self.initial_weights = np.ones(voxel_shape, dtype=np.float32) * initial_value
        self.observation_count = np.zeros(voxel_shape, dtype=np.int32)
        self.voxel_shape = voxel_shape

        print("[InitialWeight] initialized voxel tracker:")
        print(f"  - grid shape: {voxel_shape}")
        print(f"  - total voxels: {np.prod(voxel_shape)}")
        print(f"  - initial weight: {initial_value}")

    def update_from_initial_dataset(
        self,
        initial_dataset_dir,
        voxel_projector,
        fov_deg=90.0,
        max_depth=5.0,
        decay_factor=0.8,
    ):
        """Mark voxels observed in the initial dataset and decay their weights."""
        print("[InitialWeight] updating weights from initial dataset...")
        print(f"  - decay factor: {decay_factor} (retain {100*(1-decay_factor):.0f}% after observation)")

        train_dir = os.path.join(initial_dataset_dir, "train")
        if not os.path.exists(train_dir):
            train_dir = initial_dataset_dir

        transforms_json = os.path.join(train_dir, "transforms.json")
        if not os.path.exists(transforms_json):
            transforms_json = os.path.join(initial_dataset_dir, "transforms.json")

        assert os.path.exists(transforms_json), f"transforms.json not found: {transforms_json}"

        with open(transforms_json, "r") as f:
            meta = json.load(f)

        frames = meta.get("frames", [])
        print(f"[InitialWeight] processing {len(frames)} initial views...")

        for idx, frame in enumerate(frames):
            Twc_gl = np.array(frame["transform_matrix"], dtype=np.float32)
            self._mark_frustum_observed(
                Twc_gl,
                voxel_projector,
                fov_deg=fov_deg,
                max_depth=max_depth,
                decay_factor=decay_factor,
            )

            if (idx + 1) % 5 == 0:
                print(f"  progress: {idx+1}/{len(frames)}")

        observed_mask = self.observation_count > 0
        observed_ratio = np.sum(observed_mask) / np.prod(self.voxel_shape)
        mean_weight_all = self.initial_weights.mean()
        mean_weight_observed = self.initial_weights[observed_mask].mean() if np.any(observed_mask) else 0.0
        mean_weight_unobserved = self.initial_weights[~observed_mask].mean() if np.any(~observed_mask) else 0.0

        print("[InitialWeight] initial dataset analysis complete:")
        print(f"  - observed voxels: {100*observed_ratio:.1f}% ({np.sum(observed_mask)}/{np.prod(self.voxel_shape)})")
        print(f"  - unobserved: {100*(1-observed_ratio):.1f}%")
        print(f"  - mean weight: {mean_weight_all:.3f}")
        print(f"  - observed mean weight: {mean_weight_observed:.3f}")
        print(f"  - unobserved mean weight: {mean_weight_unobserved:.3f}")

    def _mark_frustum_observed(self, Twc_gl, voxel_projector, fov_deg=90.0, max_depth=5.0, decay_factor=0.8):
        """Decay initial weights for voxels inside the frustum."""
        Nx, Ny, Nz = self.voxel_shape
        i_indices, j_indices, k_indices = np.meshgrid(
            np.arange(Nx), np.arange(Ny), np.arange(Nz), indexing="ij"
        )
        voxel_indices = np.stack(
            [i_indices.flatten(), j_indices.flatten(), k_indices.flatten()], axis=1
        ).astype(np.float32)

        voxel_positions = voxel_projector.voxel_to_world(voxel_indices)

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

        in_frustum_3d = in_frustum.reshape(self.voxel_shape)
        self.initial_weights[in_frustum_3d] *= (1.0 - decay_factor)
        self.observation_count[in_frustum_3d] += 1

    def get_exploration_bonus(self):
        """Return flattened initial weights as exploration bonus."""
        return self.initial_weights.flatten()

    def get_exploration_bonus_for_positions(self, voxel_positions, voxel_projector):
        """Return exploration bonus for arbitrary voxel world positions."""
        voxel_indices = voxel_projector.world_to_voxel(voxel_positions)
        voxel_indices = np.round(voxel_indices).astype(np.int32)

        Nx, Ny, Nz = self.voxel_shape
        voxel_indices[:, 0] = np.clip(voxel_indices[:, 0], 0, Nx - 1)
        voxel_indices[:, 1] = np.clip(voxel_indices[:, 1], 0, Ny - 1)
        voxel_indices[:, 2] = np.clip(voxel_indices[:, 2], 0, Nz - 1)

        return self.initial_weights[
            voxel_indices[:, 0],
            voxel_indices[:, 1],
            voxel_indices[:, 2],
        ]

    def update_after_selection(self, selected_Twc, voxel_projector, fov_deg=90.0, max_depth=5.0, decay_factor=0.8):
        """Update weights after a new view is selected."""
        self._mark_frustum_observed(
            selected_Twc,
            voxel_projector,
            fov_deg=fov_deg,
            max_depth=max_depth,
            decay_factor=decay_factor,
        )
