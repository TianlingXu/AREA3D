#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Simple 3D voxel projection for VGGT / VLM uncertainty maps."""

import os
import json
import numpy as np
from pathlib import Path


class SimpleVoxelProjector:
    """Project 2D confidence / uncertainty maps into a 3D voxel grid."""

    def __init__(self, workspace_bounds_min, workspace_bounds_max, grid_dims):
        """
        Args:
            workspace_bounds_min: (3,) workspace min bounds [x_min, y_min, z_min]
            workspace_bounds_max: (3,) workspace max bounds [x_max, y_max, z_max]
            grid_dims: (3,) voxel grid dimensions [Nx, Ny, Nz]
        """
        self.bmin = np.asarray(workspace_bounds_min, dtype=np.float32).reshape(3)
        self.bmax = np.asarray(workspace_bounds_max, dtype=np.float32).reshape(3)
        self.dims = np.asarray(grid_dims, dtype=np.int32).reshape(3)
        
        self.extent = self.bmax - self.bmin
        self.voxel_size = self.extent / self.dims
        
        print("[VoxelProjector] initialized:")
        print(f"  - workspace: {self.bmin} -> {self.bmax}")
        print(f"  - grid dims: {self.dims}")
        print(f"  - voxel size: {self.voxel_size}")
    
    def world_to_voxel(self, world_xyz):
        """Convert world coordinates to voxel indices."""
        world_xyz = np.asarray(world_xyz, dtype=np.float32)
        if world_xyz.ndim == 1:
            world_xyz = world_xyz.reshape(1, 3)
        
        # Normalize to [0, dims]
        normalized = (world_xyz - self.bmin[None, :]) / self.extent[None, :]
        voxel_xyz = normalized * self.dims[None, :]
        return voxel_xyz.astype(np.int32)
    
    def voxel_to_world(self, voxel_xyz):
        """Convert voxel indices to world coordinates (voxel centers)."""
        voxel_xyz = np.asarray(voxel_xyz, dtype=np.float32)
        original_shape = voxel_xyz.shape
        
        if voxel_xyz.ndim == 1:
            voxel_xyz = voxel_xyz.reshape(1, 3)
        
        # Voxel center
        normalized = (voxel_xyz + 0.5) / self.dims[None, :]
        world_xyz = self.bmin[None, :] + normalized * self.extent[None, :]
        
        if len(original_shape) == 1:
            return world_xyz.reshape(3)
        return world_xyz
    
    def conf_maps_to_voxel_from_json(
        self,
        conf_maps_by_cam: dict,      # {"frame_name.png": conf_map(H,W)}
        transforms_json_path: str,
        r_min_m: float = 0.3,
        r_max_m: float = 5.0,
        conf_thr: float = 0.05,
        fuse: str = "max",           # "max" | "sum"
        clip01: bool = True,
        debug_probe: bool = False,
    ):
        """Project 2D confidence maps into the voxel grid using transforms.json."""
        Nx, Ny, Nz = self.dims.tolist()
        vox = np.zeros((Nx, Ny, Nz), np.float32)
        
        # Load transforms.json
        with open(transforms_json_path, "r") as f:
            meta = json.load(f)
        
        W = int(meta["w"])
        H = int(meta["h"])
        cx = float(meta.get("cx", W/2.0))
        cy = float(meta.get("cy", H/2.0))
        
        if "fl_x" in meta:
            fx = float(meta["fl_x"])
            fy = float(meta.get("fl_y", fx))
        else:
            ax = float(meta.get("camera_angle_x", np.deg2rad(90.0)))
            ay = float(meta.get("camera_angle_y", ax))
            fx = 0.5 * W / np.tan(0.5 * ax)
            fy = 0.5 * H / np.tan(0.5 * ay)
        
        # Index frames by filename
        frames_index = {}
        for fr in meta.get("frames", []):
            p = Path(fr["file_path"])
            frames_index[p.name] = fr
            frames_index[p.stem] = fr
        
        print(f"[VoxelProjector] processing {len(conf_maps_by_cam)} confidence maps...")
        
        processed = 0
        for frame_name, conf_map in conf_maps_by_cam.items():
            # Look up frame metadata
            stem = Path(frame_name).stem
            fr_entry = frames_index.get(frame_name) or frames_index.get(stem)
            if fr_entry is None:
                print(f"[VoxelProjector] warning: frame not found: {frame_name}")
                continue
            
            # Load depth
            try:
                depth_m = self._load_depth(fr_entry, transforms_json_path)
            except Exception as e:
                print(f"[VoxelProjector] skip {frame_name}: {e}")
                continue
            
            # Camera pose (OpenGL c2w)
            T_wc = np.array(fr_entry["transform_matrix"], dtype=np.float32)
            
            # Ensure conf_map matches image size
            conf_map = np.asarray(conf_map, np.float32)
            if conf_map.shape != (H, W):
                print(f"[VoxelProjector] resize conf_map: {conf_map.shape} -> ({H}, {W})")
                import cv2
                conf_map = cv2.resize(conf_map, (W, H), interpolation=cv2.INTER_LINEAR)
            
            # Project to 3D voxels
            self._project_conf_to_voxel(
                vox, conf_map, depth_m, T_wc, 
                fx, fy, cx, cy, H, W,
                r_min_m, r_max_m, conf_thr, fuse
            )
            
            processed += 1
            if processed % 5 == 0:
                print(f"[VoxelProjector] processed {processed}/{len(conf_maps_by_cam)} frames")
        
        if clip01:
            vox = np.clip(vox, 0.0, 1.0)
        
        print(f"[VoxelProjector] done: nonzero voxels {int((vox > 0).sum())}/{vox.size}")
        
        return vox
    
    def _load_depth(self, fr_entry, transforms_json_path):
        """Load depth map in meters."""
        dep_rel = fr_entry.get("depth_file_path", None)
        if not dep_rel:
            raise ValueError("Frame missing depth_file_path")
        
        dep_path = os.path.join(os.path.dirname(transforms_json_path), dep_rel)
        if not os.path.exists(dep_path):
            raise FileNotFoundError(f"Depth file not found: {dep_path}")
        
        ext = dep_path.lower()
        if ext.endswith(".npy"):
            depth_m = np.load(dep_path).astype(np.float32)
        elif ext.endswith(".png"):
            import cv2
            dep_raw = cv2.imread(dep_path, cv2.IMREAD_UNCHANGED)
            if dep_raw is None:
                raise ValueError(f"Failed to read depth PNG: {dep_path}")
            # Assume 16-bit depth PNG in millimeters
            depth_m = (dep_raw.astype(np.float32) / 1000.0) if dep_raw.dtype == np.uint16 else dep_raw.astype(np.float32)
        elif ext.endswith(".exr"):
            import cv2
            depth_m = cv2.imread(dep_path, cv2.IMREAD_UNCHANGED)
            if depth_m is None:
                raise ValueError(f"Failed to read EXR depth: {dep_path}")
            if depth_m.ndim == 3:
                depth_m = depth_m[..., 0]
            depth_m = depth_m.astype(np.float32)
        else:
            raise ValueError(f"Unsupported depth file format: {dep_path}")
        
        # Ensure 2D array
        if depth_m.ndim == 3:
            depth_m = depth_m.squeeze()
        
        return depth_m
    
    def _project_conf_to_voxel(
        self, vox, conf_map, depth_m, T_wc, 
        fx, fy, cx, cy, H, W,
        r_min_m, r_max_m, conf_thr, fuse
    ):
        """Project one confidence map into the voxel grid (vectorized)."""
        # Camera position and rotation
        cam_pos = T_wc[:3, 3]
        R_wc = T_wc[:3, :3]
        
        # 1. Build pixel grid (vectorized)
        v_coords, u_coords = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        v_coords = v_coords.flatten()  # (H*W,)
        u_coords = u_coords.flatten()  # (H*W,)
        
        # 2. Flatten depth and confidence
        depth_flat = depth_m.flatten()  # (H*W,)
        conf_flat = conf_map.flatten()  # (H*W,)
        
        # 3. Filter valid pixels (vectorized)
        valid_mask = (depth_flat > r_min_m) & (depth_flat < r_max_m) & (conf_flat > conf_thr)
        
        if not np.any(valid_mask):
            return  # No valid pixels
        
        # Keep valid pixels only
        u_valid = u_coords[valid_mask]
        v_valid = v_coords[valid_mask]
        d_valid = depth_flat[valid_mask]
        c_valid = conf_flat[valid_mask]
        
        # 4. Batch back-project to 3D (vectorized)
        # Camera frame (OpenGL: +X right, +Y up, -Z forward)
        x_cam = (u_valid - cx) * d_valid / fx
        y_cam = (v_valid - cy) * d_valid / fy
        z_cam = -d_valid  # OpenGL convention
        
        p_cam = np.stack([x_cam, y_cam, z_cam], axis=1)  # (N, 3)
        
        # 5. Transform to world coordinates (vectorized)
        p_world = cam_pos[None, :] + (R_wc @ p_cam.T).T  # (N, 3)
        
        # 6. Convert to voxel indices (vectorized)
        voxel_indices = self.world_to_voxel(p_world)  # (N, 3)
        
        # 7. Drop out-of-bounds voxels
        valid_voxel_mask = (
            (voxel_indices[:, 0] >= 0) & (voxel_indices[:, 0] < self.dims[0]) &
            (voxel_indices[:, 1] >= 0) & (voxel_indices[:, 1] < self.dims[1]) &
            (voxel_indices[:, 2] >= 0) & (voxel_indices[:, 2] < self.dims[2])
        )
        
        voxel_indices = voxel_indices[valid_voxel_mask]
        c_valid = c_valid[valid_voxel_mask]
        
        # 8. Update voxels in batch
        i_coords = voxel_indices[:, 0]
        j_coords = voxel_indices[:, 1]
        k_coords = voxel_indices[:, 2]
        
        if fuse == "max":
            # Max fusion requires a loop (still fast: only valid voxels)
            for idx in range(len(i_coords)):
                i, j, k = i_coords[idx], j_coords[idx], k_coords[idx]
                vox[i, j, k] = max(vox[i, j, k], c_valid[idx])
        elif fuse == "sum":
            # Sum fusion via np.add.at (fully vectorized)
            np.add.at(vox, (i_coords, j_coords, k_coords), c_valid)
        else:
            # Direct assignment
            vox[i_coords, j_coords, k_coords] = c_valid


def _project_conf_maps_to_voxels(conf_by_frame, transforms_json, voxel_projector,
                                 r_min_m, r_max_m, label="Projection"):
    """Project 2D uncertainty maps to 3D voxels (shared by VGGT and VLM)."""
    print(f"[{label}] project 2D uncertainty to 3D voxels...")
    raw = voxel_projector.conf_maps_to_voxel_from_json(
        conf_maps_by_cam=conf_by_frame,
        transforms_json_path=transforms_json,
        r_min_m=r_min_m,
        r_max_m=r_max_m,
        conf_thr=0.05,
        fuse='max',
        clip01=True,
        debug_probe=False,
    )

    vol = np.asarray(raw.volume if hasattr(raw, 'volume') else raw, np.float32)
    Nx, Ny, Nz = vol.shape

    i_idx, j_idx, k_idx = np.meshgrid(
        np.arange(Nx), np.arange(Ny), np.arange(Nz), indexing='ij'
    )
    voxel_indices = np.stack(
        [i_idx.flatten(), j_idx.flatten(), k_idx.flatten()], axis=1
    ).astype(np.float32)
    voxel_positions = voxel_projector.voxel_to_world(voxel_indices)

    vol_flat = vol.flatten()
    nonzero_mask = vol_flat > 1e-6
    nonzero_count = int(nonzero_mask.sum())

    print(
        f"[{label}] 3D voxel stats: shape={vol.shape}, "
        f"min={vol.min():.3f}, max={vol.max():.3f}, mean={vol.mean():.3f}"
    )
    print(
        f"[{label}] nonzero voxels: {nonzero_count}/{len(vol_flat)} "
        f"({100 * nonzero_count / len(vol_flat):.1f}%)"
    )
    print(f"[{label}] returning full grid (pruning deferred to fusion stage)")
    return vol_flat, voxel_positions



def create_voxel_projector_from_env(env):
    """Create a voxel projector from a Habitat environment."""
    return SimpleVoxelProjector(
        workspace_bounds_min=env.workspace_bounds_min,
        workspace_bounds_max=env.workspace_bounds_max,
        grid_dims=env._grid_dims
    )


