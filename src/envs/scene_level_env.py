#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Habitat scene-level env for AREA3D (RGB/Depth/Semantic, NeRF export)."""

import os, json, math
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import habitat_sim as hs
import quaternion  # numpy-quaternion
import quaternion as _np_quat
import numpy as _np
import habitat_sim as hs

def set_agent_position(sim, pose):
    # Move the agent
    R = pose[:3, :3]
    orientation_quat = quaternion.from_rotation_matrix(R)
    t = pose[:3, 3]
    position = t

    orientation = [orientation_quat.x, orientation_quat.y, orientation_quat.z, orientation_quat.w]
    agent = sim.get_agent(0)
    agent_state = hs.agent.AgentState(position, orientation)
    # agent.set_state(agent_state, reset_sensors=False)
    agent.set_state(agent_state)
    

class HabitatAREA3DEnv:
    def __init__(self, config: Dict):
        import habitat_sim as hs
        from .settings import make_cfg as _make_cfg, default_sim_settings as _default_sim_settings
        import numpy as np, math

        # defaults then user overrides
        self.cfg = dict(_default_sim_settings)
        self.cfg.update(dict(config))

        # alias keys
        if "hfov_deg" not in self.cfg and "hfov" in self.cfg:
            self.cfg["hfov_deg"] = self.cfg["hfov"]
        if "scene_file" not in self.cfg:
            if "scene_mesh" in self.cfg:
                self.cfg["scene_file"] = self.cfg["scene_mesh"]
            elif "scene_id" in self.cfg:
                self.cfg["scene_file"] = self.cfg["scene_id"]

        self.W, self.H = int(self.cfg.get("width", 640)), int(self.cfg.get("height", 480))
        self.enable_rgb   = bool(self.cfg.get("color_sensor",   True))
        self.enable_depth = bool(self.cfg.get("depth_sensor",   True))
        self.enable_sem   = bool(self.cfg.get("semantic_sensor",False))
        self.sensor_hfov  = float(self.cfg.get("hfov_deg", 90.0))
        self.sensor_height= float(self.cfg.get("sensor_height", 0.0))
        self._agent_id    = int(self.cfg.get("default_agent", 0))
        self._initial     = int(self.cfg.get("initial", self.cfg.get("inital", 15)))
        self._scene_name  = str(self.cfg.get("scene_name"))
        self._seq         = str(self.cfg.get("seq"))

        # optional simulator
        self._sim = None
        if bool(self.cfg.get("mirror_render_init", True)):
            _cfg = _make_cfg(self.cfg)
            self._sim = hs.Simulator(_cfg)
            try:
                self._sim.initialize_agent(self._agent_id)
            except Exception:
                pass
            try:
                self._sim.get_renderer().set_light_setup("default")
            except Exception:
                pass
        
        # intrinsics / state
        self.K = self._build_K(self.W, self.H, hfov_deg=self.sensor_hfov)
        self._last_obs   = None
        self._clamp_step = float(self.cfg.get("clamp_step", 0.35))
        self._clamp_yaw  = math.radians(float(self.cfg.get("clamp_yaw_deg", 20.0)))

        # optional semantic map
        self._inst2sem = None
        if self.enable_sem and self.cfg.get("instance2class_mapping"):
            import json, os
            p = self.cfg["instance2class_mapping"]
            if os.path.exists(p):
                with open(p, "r") as f:
                    self._inst2sem = np.array(json.load(f)["id_to_label"], dtype=np.int32)

        # voxel grid sizing
        voxel_size_m = float(self.cfg.get("voxel_size_m", 0.06))
        max_axis_voxels = int(self.cfg.get("max_axis_voxels", 0))  # 0 = disabled

        # workspace AABB
        self.workspace_bounds_min, self.workspace_bounds_max = self._compute_minimal_bounds()
        self.workspace_bounds_min = np.asarray(self.workspace_bounds_min, dtype=np.float32).reshape(3)
        self.workspace_bounds_max = np.asarray(self.workspace_bounds_max, dtype=np.float32).reshape(3)
        eps = 1e-5
        self.workspace_bounds_max = np.maximum(self.workspace_bounds_max, self.workspace_bounds_min + eps)
        extent = (self.workspace_bounds_max - self.workspace_bounds_min).astype(np.float32)

        # per-axis voxel counts and sizes (m)
        if max_axis_voxels > 0:
            # scale dims so longest axis ~= max_axis_voxels
            ratio = extent / float(extent.max())  # [rx,ry,rz] in (0,1]
            dims = np.maximum(2, np.round(ratio * max_axis_voxels)).astype(np.int32)  # min 2
        else:
            # from target voxel edge length (m)
            dims = np.maximum(2, np.ceil(extent / voxel_size_m)).astype(np.int32)

        self._grid_dims = dims                    # (Nx, Ny, Nz)
        denom = np.maximum(dims - 1, 1).astype(np.float32)  # center-sampled: dims-1
        self._voxel_size = extent / denom         # [vx, vy, vz] meters
        self._resolution = self._voxel_size

        # legacy scalar map size (max axis)
        self._map_size = int(self._grid_dims.max())

        self._aabb_min, self._aabb_max = self.workspace_bounds_min, self.workspace_bounds_max
        self._has_gripper = bool(self.cfg.get("has_gripper", False))
        self._last_gripper_action = float(self.cfg.get("default_gripper_action", 1.0))
        self._accumulate_scene = bool(self.cfg.get("accumulate_scene_obs", True))
        self._accum_voxel = float(self.cfg.get("accum_voxel_size", float(self._voxel_size.min())))
        self._accum_points_world = None
        self._accum_labels       = None
    
    def _ensure_navmesh_loaded(self) -> bool:
        """Load navmesh if given, else (optionally) rebuild. Returns True if loaded."""
        if self._sim is None:
            return False
        
        # 1) try load from file
        navmesh_path = str(self.cfg.get("navmesh_path", "") or "")
        if navmesh_path:
            try:
                pf = getattr(self._sim, "pathfinder", None)
                if pf is not None and pf.load_nav_mesh(navmesh_path) and pf.is_loaded:
                    return True
            except Exception:
                pass  # keep going to rebuild
        
        return False



    def _compute_minimal_bounds(self):
        import numpy as np
        # prefer cfg workspace_bounds
        ws = self.cfg.get("workspace_bounds")
        if isinstance(ws, dict) and ("min" in ws) and ("max" in ws):
            mn = np.array(ws["min"], np.float32)
            mx = np.array(ws["max"], np.float32)
        else:
            # navmesh AABB, else fallback
            self._ensure_navmesh_loaded()
            pf = getattr(self._sim, "pathfinder", None) if self._sim is not None else None
            if pf is not None and getattr(pf, "is_loaded", False):
                bmin, bmax = pf.get_bounds()
                mn = np.array([bmin[0], bmin[1], bmin[2]], dtype=np.float32)
                mx = np.array([bmax[0], bmax[1], bmax[2]], dtype=np.float32)
            else:
                mn = np.array([-5.0, 0.0, -5.0], np.float32)
                mx = np.array([ 5.0, 2.5, 5.0], np.float32)

        # optional margins
        xy_margin = float(self.cfg.get("bounds_xy_margin", 0.0))
        y_margin  = float(self.cfg.get("bounds_y_margin", 0.0))
        mn[[0,2]] -= xy_margin; mx[[0,2]] += xy_margin
        mn[1]     -= y_margin;  mx[1]     += y_margin
        mn, mx = np.minimum(mn, mx), np.maximum(mn, mx)
        return mn, mx

    def _build_K(self, W, H, hfov_deg=90.0):
        import numpy as np, math
        fx = fy = (W/2.0) / math.tan(math.radians(hfov_deg)/2.0)
        cx, cy = (W-1)/2.0, (H-1)/2.0
        return np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=np.float32)

        # robot_radius = float(self.cfg.get("robot_radius_m", 0.15))
        # self._collision_dilate_vox = int(self.cfg.get(
        #     "collision_dilate_vox",
        #     max(1, int(_np.ceil(robot_radius / max(res_min, 1e-6))))
        # ))

    
    
    @staticmethod
    def _build_K(width, height, hfov_deg=90.0):
        import math, numpy as np
        hf = math.radians(float(hfov_deg))
        fx = (width * 0.5) / math.tan(hf * 0.5)
        # fy from aspect ratio
        vf = 2.0 * math.atan((height/width) * math.tan(hf*0.5))
        fy = (height * 0.5) / math.tan(vf * 0.5)
        cx, cy = (width - 1) * 0.5, (height - 1) * 0.5
        return np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=np.float32)
    
    def get_ee_pos(self):
        """EE = camera center; prefer color_sensor; float32[3]"""
        import numpy as np, quaternion
        st = self._sim.get_agent(self._agent_id).state
        ss = getattr(st, "sensor_states", None)

        # use sensor pose from sensor_states
        if isinstance(ss, dict) and ss:
            if "color_sensor" in ss:
                pos = ss["color_sensor"].position
                print('color_sensor for getting ee pos')
            else:
                pos = next(iter(ss.values())).position  # any sensor
            return np.asarray(pos, dtype=np.float32).reshape(3)
    
    
    def get_ee_quat(self):
        """
        Camera/EE yaw (radians).
        Scalar yaw for rotation_map voxel fill.
        """
        import numpy as np, quaternion, math

        st = self._sim.get_agent(self._agent_id).state
        # prefer color_sensor rotation, else any sensor, else agent
        q = None
        ss = getattr(st, "sensor_states", None)
        if isinstance(ss, dict) and ss:
            if "color_sensor" in ss:
                q = ss["color_sensor"].rotation
                print('color_sensor for getting ee quat')
            else:
                q = next(iter(ss.values())).rotation
        if q is None:
            q = st.rotation  # numpy-quaternion

        # forward from rotation (Habitat cam -Z)
        R = quaternion.as_rotation_matrix(q).astype(np.float32)
        fwd = R @ np.array([0.0, 0.0, -1.0], dtype=np.float32)

        # yaw = atan2(fx, -fz) (Y-up)
        yaw = math.atan2(float(fwd[0]), -float(fwd[2]))
        return np.float32(yaw)

    def get_last_gripper_action(self):
        """Fixed gripper scalar (default 1.0) when no arm."""
        return float(getattr(self, "_last_gripper_action", 1.0))

    def set_last_gripper_action(self, val):
        """Update gripper if arm present; ignore when camera-only."""
        import numpy as np
        if getattr(self, "_has_gripper", False):
            try:
                self._last_gripper_action = float(np.clip(float(val), 0.0, 1.0))
            except Exception:
                pass


    # align / reset

    
    
    def export_nerf_dataset(
        self,
        out_dir: str,
        frames: list,
        K: np.ndarray = None,
        width: int = None,
        height: int = None,
        extra_meta: dict = None,
    ) -> str:
        """
        Write frames as NeRF/3DGS dataset under out_dir/
        (images/, optional depth/, transforms.json with OpenGL c2w).
        """
        import os, json, numpy as np

        os.makedirs(out_dir, exist_ok=True)
        if K is None:     K = self.K
        if width is None: width = self.W
        if height is None: height = self.H

        fl_x, fl_y = float(K[0,0]), float(K[1,1])
        cx, cy     = float(K[0,2]), float(K[1,2])

        meta = {
            "fl_x": fl_x, "fl_y": fl_y,
            "cx": cx, "cy": cy,
            "w": int(width), "h": int(height),
            "camera_angle_x": float(2.0 * np.arctan(width / (2.0 * fl_x))),
            "frames": []
        }
        if extra_meta: meta.update(extra_meta)

        for fr in frames:
            entry = {
                "file_path": fr["file_path"],
                "transform_matrix": np.asarray(fr["transform_matrix"], dtype=np.float32).tolist()
            }
            if "depth_file_path" in fr:
                entry["depth_file_path"] = fr["depth_file_path"]
            meta["frames"].append(entry)

        json_path = os.path.join(out_dir, "transforms.json")
        with open(json_path, "w") as f:
            json.dump(meta, f, indent=2)
        return json_path
    
        # helper
    def _get_sensor_Twc_gl(self, sensor_name: str = "color_sensor") -> np.ndarray:
        """
        Sensor C2W in OpenGL world (Y-up, -Z forward); 4x4 float32 Twc.
        """
        import numpy as np
        try:
            agent = self._sim.agents[self._agent_id]
        except Exception:
            agent = self._sim.agents[0]
        st = agent.get_state()
        sst = st.sensor_states[sensor_name]  # Habitat sensor world pose
        # sst.rotation via as_rotation_matrix
        import quaternion as nq
        R = nq.as_rotation_matrix(sst.rotation).astype(np.float32)  # sensor->world R
        t = np.array(sst.position, dtype=np.float32)                # world position (m)

        Twc = np.eye(4, dtype=np.float32)
        Twc[:3, :3] = R
        Twc[:3, 3]  = t
        return Twc

    
    def replay_posefile(
        self,
        pose_file: str = None,
        out_dir: str = "nerf_dataset",
        stride: int = 1,
        start: int = 0,
        end: int = None,
        save_depth: bool = True,
        depth_to_16bit_png: bool = False,
    ) -> str:
        """Replay pose_file frames and export NeRF/3DGS data (same Twc->Thc path as reset)."""
        import os, cv2, numpy as np
        from envs import transformation

        # load Twc (OpenCV: +Z fwd, +Y down)
        if pose_file is None:
            pose_file = str(self.cfg.get("pose_file", "")).strip()
        if not pose_file or not os.path.exists(pose_file):
            raise FileNotFoundError(f"[replay_posefile] pose_file not found: {pose_file}")

        Twcs = np.loadtxt(pose_file).reshape(-1, 4, 4).astype(np.float32)
        N = Twcs.shape[0]
        if end is None or end > N: end = N
        idxs = np.arange(start, end, stride, dtype=int)
        if idxs.size == 0:
            raise ValueError(f"[replay_posefile] empty index range with start={start}, end={end}, stride={stride}")

        # output dirs
        img_dir = os.path.join(out_dir, "images")
        os.makedirs(img_dir, exist_ok=True)
        # import pdb;pdb.set_trace()
        if save_depth:
            dep_dir = os.path.join(out_dir, "depth")
            os.makedirs(dep_dir, exist_ok=True)

        frames = []

        # optional scene reset
        self._sim.reset()

        for i, k in enumerate(idxs):
            Twc_cv = Twcs[k]

            # move to pose (same as reset)
            # Twc -> Thc, set_agent_position
            Thc = transformation.Twc_to_Thc(Twc_cv)
            set_agent_position(self._sim, Thc)  # 

            # render and save
            obs = self._sim.get_sensor_observations()
            rgba = obs["color_sensor"]
            rgb  = rgba[..., :3]
            if rgb.dtype == np.float32:
                rgb = (rgb * 255.0).astype(np.uint8)

            img_name = f"{i:06d}.png"
            img_rel  = os.path.join("images", img_name)
            img_path = os.path.join(out_dir, img_rel)
            cv2.imwrite(img_path, rgb[..., ::-1])  # RGB→BGR

            Twc_gl_actual = self._get_sensor_Twc_gl("color_sensor")

            fr = {"file_path": img_rel, "transform_matrix": Twc_gl_actual.tolist()}
            # optional depth
            if save_depth and "depth_sensor" in obs:
                depth = obs["depth_sensor"].astype(np.float32).squeeze()  # m
                if depth_to_16bit_png:
                    depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
                    dep_name = f"{i:06d}.png"
                    dep_rel  = os.path.join("depth", dep_name)
                    dep_path = os.path.join(out_dir, dep_rel)
                    cv2.imwrite(dep_path, depth_mm)
                    fr["depth_file_path"] = dep_rel
                else:
                    dep_name = f"{i:06d}.npy"
                    dep_rel  = os.path.join("depth", dep_name)
                    dep_path = os.path.join(out_dir, dep_rel)
                    np.save(dep_path, depth)
                    fr["depth_file_path"] = dep_rel

            frames.append(fr)

        # write transforms.json
        json_path = self.export_nerf_dataset(out_dir, frames, K=self.K, width=self.W, height=self.H)
        print(f"[INFO] NeRF dataset exported to: {out_dir} ({len(frames)} frames)")
        return json_path



    def reset(self):
        """
        Load first Twc from pose_file, align into Habitat (handles Rx+/-90).
        """
        self._sim.reset()    
        pose_path = str(self.cfg.get("pose_file","")).strip()
        T_wc = None
        if pose_path and os.path.exists(pose_path):
            T_wc = np.loadtxt(pose_path).reshape(-1, 4, 4)
            Ts_cam2world = T_wc
        else:
            print(f"[WARN] pose_file missing: {pose_path}")
        if T_wc is not None:
            from envs import transformation
            Thc = transformation.Twc_to_Thc(Ts_cam2world[0])
            set_agent_position(self._sim,Thc )

        # grab one obs; optional debug RGB
        self._last_obs = self._sim.get_sensor_observations()
        if "color_sensor" in self._last_obs:
            rgba = self._last_obs["color_sensor"]
            rgb = rgba[..., :3]
            rgb = (rgb * 255).astype(np.uint8) if rgb.dtype == np.float32 else rgb
            import cv2
            cv2.imwrite("reset_rgb.png", rgb[..., ::-1])  # RGB->BGR
            print("[INFO] Saved reset RGB to 'reset_rgb.png'")

        return self._default_descriptions(), self._format_obs(self._last_obs)

    

    # observations

    def _format_obs(self, raw):
        out = {}
        if self.enable_rgb and "color_sensor" in raw:
            out["rgb"] = raw["color_sensor"][..., :3].copy()
        if self.enable_depth and "depth_sensor" in raw:
            out["depth"] = raw["depth_sensor"].astype(np.float32).squeeze().copy()
        if self.enable_sem and "semantic_sensor" in raw:
            sem_inst = raw["semantic_sensor"].astype(np.int32).squeeze()
            sem_cls = self._inst2sem[sem_inst.clip(min=0)] if self._inst2sem is not None else sem_inst
            out["semantic"] = sem_cls.copy()

        # camera vs agent extrinsics
        st = self._sim.get_agent(0).get_state()
        R_agent = quaternion.as_rotation_matrix(st.rotation).astype(np.float32)
        t_agent = np.array(st.position, dtype=np.float32)

        # sensor mount pose (default translation offset)
        offset = np.zeros(3, dtype=np.float32)
        try:
            for spec in self._sim.agents[0].agent_config.sensor_specifications:
                if getattr(spec, "uuid", "") == "color_sensor":
                    offset = np.asarray(spec.position, dtype=np.float32)
                    break
        except Exception:
            pass

        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R_agent
        T[:3,  3] = t_agent
        T_cam_agent = np.eye(4, dtype=np.float32)
        T_cam_agent[:3, 3] = offset

        out["T_cam_world"] = (T @ T_cam_agent).astype(np.float32)
        out["K"] = self.K.copy()
        return out


    def get_object_names(self) -> list:
        import re

        names = []
        try:
            sem = getattr(self._sim, "semantic_scene", None)
            if sem and getattr(sem, "objects", None):
                for obj in sem.objects:
                    cat = getattr(obj, "category", None)
                    cname = None
                    if cat is not None and hasattr(cat, "name"):
                        n = cat.name
                        # name may be method or str
                        cname = n() if callable(n) else n
                    if not cname:
                        oid = getattr(obj, "id", None)
                        cname = f"obj__{oid}" if oid is not None else "obj_unknown"
                    # normalize label tokens
                    cname = str(cname).strip()
                    cname = re.sub(r"\s+", "_", cname)
                    names.append(cname)
        except Exception:
            pass

        # fallback object names from cfg
        if not names:
            cfg_objs = self.cfg.get("objects", [])
            names = [str(x) for x in cfg_objs if str(x).strip()]

        # dedupe keep order
        names = list(dict.fromkeys(names))
        return names or ["scene"]
    
    def get_scene_3d_obs(self, ignore_robot: bool = True, max_points: int = 200_000):
        """Return (points_world [N,3], labels [N] or None); optional anisotropic accumulate."""
        import numpy as np, quaternion

        obs = self._sim.get_sensor_observations()
        depth = obs.get("depth_sensor", None)
        if depth is None:
            if getattr(self, "_accumulate_scene", False) and getattr(self, "_accum_points_world", None) is not None:
                return self._accum_points_world, self._accum_labels
            return np.empty((0, 3), np.float32), None

        depth = np.squeeze(depth).astype(np.float32)
        H, W = depth.shape

        # unnormalize depth if in [0,1]
        if float(np.nanmedian(depth)) < 1e-2 and float(depth.max()) <= 1.0:
            depth *= float(self.cfg.get("depth_max", 50.0))

        # pixel center grid cache
        if not hasattr(self, "_pix_grid") or getattr(self, "_pix_grid_hw", None) != (H, W):
            u = np.arange(W, dtype=np.float32) + 0.5
            v = np.arange(H, dtype=np.float32) + 0.5
            self._pix_grid = np.meshgrid(u, v)  # (uu, vv)
            self._pix_grid_hw = (H, W)
        uu, vv = self._pix_grid

        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])
        cx, cy = float(self.K[0, 2]), float(self.K[1, 2])

        dmax = float(self.cfg.get("depth_max", 50.0))
        m = np.isfinite(depth) & (depth > 0.0) & (depth < dmax)
        if not np.any(m):
            if getattr(self, "_accumulate_scene", False) and getattr(self, "_accum_points_world", None) is not None:
                return self._accum_points_world, self._accum_labels
            return np.empty((0, 3), np.float32), None

        # unproject to cam coords
        if bool(self.cfg.get("depth_along_ray", True)):
            dirs = np.stack([(uu - cx) / fx, -(vv - cy) / fy, -np.ones_like(uu)], axis=-1)  # (H,W,3)
            dirs = dirs[m]
            dirs /= (np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-8)
            pts_cam = (dirs * depth[m, None]).astype(np.float32)
        else:
            d = depth[m]
            x = (uu[m] - cx) / fx * d
            y = -(vv[m] - cy) / fy * d
            z = -d
            pts_cam = np.stack([x, y, z], axis=1).astype(np.float32)

        # extrinsics (prefer depth_sensor)
        st = self._sim.get_agent(self._agent_id).state
        ss = getattr(st, "sensor_states", {})
        if "depth_sensor" in ss:
            R = quaternion.as_rotation_matrix(ss["depth_sensor"].rotation).astype(np.float32)
            t = np.asarray(ss["depth_sensor"].position, np.float32)
        else:
            R = quaternion.as_rotation_matrix(st.rotation).astype(np.float32)
            t = np.asarray(st.position, np.float32)

        pts_world = (R @ pts_cam.T).T + t  # [N,3]

        # optional semantics
        labels = None
        if getattr(self, "enable_sem", False):
            sem = obs.get("semantic_sensor", None)
            if sem is not None:
                sem = np.squeeze(sem)
                labels = sem[m].astype(np.int32)
                if getattr(self, "_inst2sem", None) is not None and bool(self.cfg.get("return_class_labels", False)):
                    lut = self._inst2sem
                    labels = lut[np.clip(labels, 0, len(lut) - 1)]

        # accumulate + anisotropic voxel dedupe
        if getattr(self, "_accumulate_scene", False):
            if getattr(self, "_accum_points_world", None) is None:
                self._accum_points_world = pts_world
                self._accum_labels = labels
            else:
                self._accum_points_world = np.concatenate([self._accum_points_world, pts_world], axis=0)
                if labels is not None:
                    if self._accum_labels is None:
                        self._accum_labels = labels
                    else:
                        self._accum_labels = np.concatenate([self._accum_labels, labels], axis=0)

            # one point per anisotropic voxel
            vox = self._world_to_voxel(self._accum_points_world)          # (N,3) anisotropic indices
            vox = np.clip(vox, 0, self._grid_dims - 1)
            uniq, keep = np.unique(vox, axis=0, return_index=True)
            self._accum_points_world = self._accum_points_world[keep]
            if self._accum_labels is not None:
                self._accum_labels = self._accum_labels[keep]

            pts_world, labels = self._accum_points_world, self._accum_labels

        # cap point count
        if pts_world.shape[0] > max_points:
            sel = np.random.choice(pts_world.shape[0], max_points, replace=False)
            pts_world = pts_world[sel]
            if labels is not None:
                labels = labels[sel]

        return pts_world.astype(np.float32), (labels if labels is not None else None)
    
    def _world_to_voxel(self,world_xyz):
        def pc2voxel_aniso(pc, vmin, vmax, dims):
            """World points -> anisotropic voxel indices (center-sampled)."""
            import numpy as np
            pc   = np.asarray(pc,   np.float32)
            vmin = np.asarray(vmin, np.float32); vmax = np.asarray(vmax, np.float32)
            dims = np.asarray(dims, np.int32)
            scale = vmax - vmin
            # avoid div0 on zero-extent axes
            safe = np.where(scale == 0, 1.0, scale).astype(np.float32)
            denom = np.maximum(dims - 1, 1).astype(np.float32)

            pc = np.clip(pc, vmin, vmax)
            v  = (pc - vmin) / safe * denom           # [..,3]
            v  = np.rint(v).astype(np.int32)
            v  = np.clip(v, 0, dims - 1)
            return v
        return pc2voxel_aniso(world_xyz,
                            self.workspace_bounds_min,
                            self.workspace_bounds_max,
                            self._grid_dims)
    
    def get_occupancy_map(self):
        """
        Build occupancy grid aligned to uncertainty voxels.
        
        Returns:
            occupancy_grid: (Nx,Ny,Nz) bool, True=occupied
        """
        import numpy as np
        import trimesh
        
        # get scene mesh
        mesh = self._get_scene_mesh()
        if mesh is None or len(mesh.vertices) == 0:
            print("[WARN] no scene mesh; empty occupancy")
            return np.zeros(self._grid_dims, dtype=bool)
        
        # voxelize mesh
        occupancy_grid = self._voxelize_mesh(mesh)
        
        print(f"[INFO] occupancy:")
        print(f"  - shape: {occupancy_grid.shape}")
        print(f"  - occupied: {occupancy_grid.sum()}/{occupancy_grid.size}")
        print(f"  - ratio: {100.0 * occupancy_grid.sum() / occupancy_grid.size:.2f}%")
        
        return occupancy_grid
    
    def _get_scene_mesh(self):
        """Extract scene mesh from Habitat / file."""
        import numpy as np
        import trimesh
        import os
        
        try:
            # try load scene file
            # try several cfg keys
            scene_filepath = str(self.cfg.get("scene_mesh", "")).strip()
            if not scene_filepath:
                scene_filepath = str(self.cfg.get("scene_file", "")).strip()  # scene_file
            if not scene_filepath:
                scene_filepath = str(self.cfg.get("scene_id", "")).strip()
            
            # try alternate mesh paths
            if scene_filepath and not os.path.exists(scene_filepath):
                base_path = scene_filepath
                possible_paths = [
                    base_path.replace('.glb', '.ply'),  # swap ext
                    base_path.replace('mesh_semantic.ply', 'mesh.ply'),  # non-semantic mesh
                    os.path.join(os.path.dirname(base_path), "mesh.ply"),  # parent dir
                    os.path.join(os.path.dirname(os.path.dirname(base_path)), "mesh.ply"),  # grandparent (mesh.ply）
                ]
                for p in possible_paths:
                    if os.path.exists(p):
                        scene_filepath = p
                        print(f"[INFO] fallback scene: {scene_filepath}")
                        break
            
            # load file
            if scene_filepath and os.path.exists(scene_filepath):
                print(f"[INFO] load mesh: {scene_filepath}")
                mesh = trimesh.load(scene_filepath, force='mesh')
                
                # merge Scene meshes if needed
                if isinstance(mesh, trimesh.Scene):
                    print(f"[INFO] merging meshes...")
                    mesh = trimesh.util.concatenate([
                        geom for geom in mesh.geometry.values() 
                        if isinstance(geom, trimesh.Trimesh)
                    ])
                
                print(f"[INFO] mesh ok: {len(mesh.vertices)} verts, {len(mesh.faces)} faces")
                return mesh
            
            # semantic scene OBB approx
            if hasattr(self._sim, 'semantic_scene') and self._sim.semantic_scene is not None:
                print("[INFO] mesh from semantic OBBs...")
                vertices_list = []
                faces_list = []
                vertex_offset = 0
                
                for obj in self._sim.semantic_scene.objects:
                    if hasattr(obj, 'obb') and obj.obb is not None:
                        obb = obj.obb
                        
                        # OBB transform
                        # OBB center/rotation/half_extents
                        try:
                            import quaternion as nq
                            
                            # OBB attrs
                            center = np.array(obb.center)
                            rotation_quat = obb.rotation  # quaternion
                            half_extents = np.array(obb.half_extents)
                            
                            # build T
                            R = nq.as_rotation_matrix(rotation_quat)
                            T = np.eye(4)
                            T[:3, :3] = R
                            T[:3, 3] = center
                            
                            # box mesh from full extents
                            box_mesh = trimesh.creation.box(
                                extents=half_extents * 2.0,
                                transform=T
                            )
                            
                            vertices_list.append(box_mesh.vertices)
                            faces_list.append(box_mesh.faces + vertex_offset)
                            vertex_offset += len(box_mesh.vertices)
                            
                        except Exception as e_obb:
                            print(f"[WARN] OBB failed: {e_obb}")
                            continue
                
                if vertices_list:
                    vertices = np.vstack(vertices_list)
                    faces = np.vstack(faces_list)
                    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
                    print(f"[INFO] semantic mesh: {len(vertices)} verts, {len(faces)} faces (OBB approx)")
                    return mesh
            
            # navmesh fallback
            if hasattr(self._sim, 'pathfinder') and self._sim.pathfinder.is_loaded:
                print("[INFO] occupancy from navmesh...")
                return self._get_mesh_from_navmesh()
            
            print("[WARN] no scene mesh")
            return None
            
        except Exception as e:
            print(f"[ERROR] mesh extract failed: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _get_mesh_from_navmesh(self):
        """Coarse mesh from navmesh samples."""
        import numpy as np
        import trimesh
        
        try:
            pf = self._sim.pathfinder
            if not pf.is_loaded:
                return None
            
            # coarse occupancy from workspace
            # navmesh interior = free
            # outside = occupied
            
            # rough estimate
            # sample points on navmesh
            print("[INFO] sampling navmesh...")
            
            # sample grid
            x_samples = np.linspace(self.workspace_bounds_min[0], 
                                   self.workspace_bounds_max[0], 50)
            y_samples = np.linspace(self.workspace_bounds_min[1], 
                                   self.workspace_bounds_max[1], 20)
            z_samples = np.linspace(self.workspace_bounds_min[2], 
                                   self.workspace_bounds_max[2], 50)
            
            # collect navigable points
            navigable_points = []
            for x in x_samples:
                for z in z_samples:
                    # navmesh height at (x,z)
                    test_point = np.array([x, self.workspace_bounds_min[1], z])
                    if pf.is_navigable(test_point):
                        # query height
                        snap_point = pf.snap_point(test_point)
                        navigable_points.append(snap_point)
            
            if navigable_points:
                navigable_points = np.array(navigable_points)
                # convex hull (coarse)
                hull = trimesh.convex.convex_hull(navigable_points)
                print(f"[INFO] hull from {len(navigable_points)} navigable pts")
                return hull
            
            return None
            
        except Exception as e:
            print(f"[ERROR] navmesh mesh failed: {e}")
            return None
    
    def _voxelize_mesh(self, mesh):
        """
        Voxelize mesh onto anisotropic scene grid.
        
        Args:
            mesh: trimesh.Trimesh
            
        Returns:
            occupancy_grid: (Nx,Ny,Nz) bool
        """
        import numpy as np
        import trimesh
        
        # trimesh voxelize
        # pitch = min voxel size
        voxel_pitch = float(self._voxel_size.min())
        
        print(f"[INFO] voxelize pitch={voxel_pitch:.4f}m")
        
        try:
            # isotropic trimesh voxelize
            voxelized = mesh.voxelized(pitch=voxel_pitch)
            
            # voxel centers (world)
            voxel_centers = voxelized.points  # (N, 3)
            
            # to anisotropic indices
            voxel_indices = self._world_to_voxel(voxel_centers)
            
            # alloc occupancy
            occupancy_grid = np.zeros(self._grid_dims, dtype=bool)
            
            # fill occupied
            valid_mask = (
                (voxel_indices[:, 0] >= 0) & (voxel_indices[:, 0] < self._grid_dims[0]) &
                (voxel_indices[:, 1] >= 0) & (voxel_indices[:, 1] < self._grid_dims[1]) &
                (voxel_indices[:, 2] >= 0) & (voxel_indices[:, 2] < self._grid_dims[2])
            )
            
            valid_indices = voxel_indices[valid_mask]
            occupancy_grid[valid_indices[:, 0], valid_indices[:, 1], valid_indices[:, 2]] = True
            
            print(f"[INFO] voxelized: {valid_mask.sum()}/{len(voxel_centers)}  voxels in-bounds")
            
            return occupancy_grid
            
        except Exception as e:
            print(f"[ERROR] voxelize failed: {e}")
            import traceback
            traceback.print_exc()
            
            # fallback: per-voxel mesh tests
            print("[INFO] per-voxel fallback...")
            return self._voxelize_mesh_bruteforce(mesh)
    
    def _voxelize_mesh_bruteforce(self, mesh):
        """
        Per-voxel mesh occupancy (slower).
        
        Args:
            mesh: trimesh.Trimesh
            
        Returns:
            occupancy_grid: (Nx,Ny,Nz) bool
        """
        import numpy as np
        
        print(f"[INFO] brute voxelize grid {self._grid_dims}")
        
        # all voxel centers
        Nx, Ny, Nz = self._grid_dims
        
        # index grid
        i_range = np.arange(Nx)
        j_range = np.arange(Ny)
        k_range = np.arange(Nz)
        
        ii, jj, kk = np.meshgrid(i_range, j_range, k_range, indexing='ij')
        voxel_indices = np.stack([ii.flatten(), jj.flatten(), kk.flatten()], axis=1)
        
        # to world
        voxel_centers = self._voxel_to_world(voxel_indices)
        
        # test centers in/near mesh
        print(f"[INFO] check {len(voxel_centers)}  voxels...")
        
        # trimesh.contains
        try:
            # inside mesh
            is_inside = mesh.contains(voxel_centers)
            
            # near-surface within half voxel
            distances = np.abs(mesh.nearest.signed_distance(voxel_centers))
            threshold = float(self._voxel_size.max()) * 0.5  # half voxel
            is_near_surface = distances < threshold
            
            is_occupied = is_inside | is_near_surface
            
        except Exception as e:
            print(f"[WARN] contains/distance failed: {e}; nearest-point fallback")
            # nearest distance
            _, distances, _ = mesh.nearest.on_surface(voxel_centers)
            threshold = float(self._voxel_size.max()) * 0.5
            is_occupied = distances < threshold
        
        # reshape 3D
        occupancy_grid = is_occupied.reshape(Nx, Ny, Nz)
        
        print(f"[INFO] brute done: {is_occupied.sum()}/{len(is_occupied)}  occupied")
        
        return occupancy_grid
    
    def _voxel_to_world(self, voxel_indices):
        """
        Voxel indices -> world centers.
        
        Args:
            voxel_indices: (N,3) int
            
        Returns:
            world_coords: (N,3) meters
        """
        import numpy as np
        
        voxel_indices = np.asarray(voxel_indices, np.float32)
        
        # normalize with dims-1
        denom = np.maximum(self._grid_dims - 1, 1).astype(np.float32)
        normalized = voxel_indices / denom
        
        # map to world AABB
        extent = self.workspace_bounds_max - self.workspace_bounds_min
        world_coords = self.workspace_bounds_min + normalized * extent
        
        return world_coords.astype(np.float32)


    def get_camera_intrinsics(self) -> Dict[str, float]:
        return dict(width=float(self.W), height=float(self.H), hfov=float(self.sensor_hfov))

    def get_camera_pose_world(self) -> Tuple[np.ndarray, np.ndarray]:
        st = self._sim.get_agent(0).get_state()
        R = quaternion.as_rotation_matrix(st.rotation).astype(np.float32)
        t = np.array(st.position, dtype=np.float32)
        return R, t

    def close(self):
        if hasattr(self, "_sim") and self._sim is not None:
            self._sim.close(); self._sim = None

    @staticmethod
    def _default_descriptions() -> List[str]:
        return [
            "reconstruct the 3D geometry of the scene.",
            "reconstruct the room with high completeness",
            "scan the scene with best view selection",
        ]
    
    def apply_action(self, action):
        """
        Apply 8D target [xyz, qx qy qz qw, gripper] as a clamped step; return [obs].
        """
        import numpy as np, math
        try:
            import quaternion as nq   # numpy-quaternion
        except Exception:
            nq = None

        a = np.asarray(action, dtype=np.float32).reshape(-1)

        # clamp step/yaw
        s = float(getattr(self, "_clamp_step", 0.35))                  # max step (m)
        r = float(getattr(self, "_clamp_yaw",  math.radians(20.0)))    # max yaw (rad)

        # delta form [dx,dy,dz,dyaw,gripper]
        if a.size >= 5 and a.size < 8:
            dx, dy, dz, dyaw = a[:4]
            g = float(a[4])
            if hasattr(self, "set_last_gripper_action"):
                try: self.set_last_gripper_action(g)
                except: pass

            ax = np.array([dx, dy, dz, dyaw], dtype=np.float32)
            ax[0:3] = np.clip(ax[0:3], -s, s)
            ax[3]   = float(np.clip(ax[3], -r, r))
            obs = self.step(ax)
            return [obs]

        # 8D target pose + gripper
        if a.size >= 8:
            tx, ty, tz = a[0:3]
            qx, qy, qz, qw = a[3:7]   # xyzw
            g = float(a[7])

            # gripper
            if hasattr(self, "set_last_gripper_action"):
                try: self.set_last_gripper_action(g)
                except: pass

            # current EE
            try:
                pos_cur = self.get_ee_pos().astype(np.float32)               # [3]
            except Exception:
                pos_cur = np.asarray(self._sim.get_agent(self._agent_id).state.position, np.float32)

            # target translation -> delta
            dpos = np.array([tx, ty, tz], dtype=np.float32) - pos_cur
            # per-axis and optional L2 clamp
            dpos = np.clip(dpos, -s, s)
            n = float(np.linalg.norm(dpos))
            if n > s and n > 1e-9:
                dpos *= (s / n)

            # target rot -> yaw delta about +Y
            dyaw = 0.0
            if nq is not None:
                try:
                    # quats (wxyz)
                    if hasattr(self, "get_ee_quat"):
                        q_cur_xyzw = np.asarray(self.get_ee_quat(), np.float32).reshape(4)
                        q_cur = nq.from_float_array(np.array([q_cur_xyzw[3], q_cur_xyzw[0], q_cur_xyzw[1], q_cur_xyzw[2]], np.float32))
                    else:
                        # fallback agent orient
                        st = self._sim.get_agent(self._agent_id).state
                        q_cur = nq.as_quat_array(st.rotation)

                    q_tgt = nq.from_float_array(np.array([qw, qx, qy, qz], np.float32))  # xyzw -> wxyz
                    # relative rot
                    q_rel = q_tgt * q_cur.conjugate()
                    R = nq.as_rotation_matrix(q_rel)

                    # forward on XZ for yaw (-Z cam)
                    fwd_cur = np.array([0, 0, -1], np.float32)
                    fwd_tgt = (R @ fwd_cur).astype(np.float32)

                    v1 = np.array([0.0, 0.0, -1.0], np.float32)   # ref forward
                    v2 = fwd_tgt.copy()
                    v1_2d = np.array([v1[0], v1[2]], np.float32)
                    v2_2d = np.array([v2[0], v2[2]], np.float32)
                    dot = float(np.dot(v1_2d, v2_2d))
                    det = float(v1_2d[0]*v2_2d[1] - v1_2d[1]*v2_2d[0])  # 2D cross z
                    dyaw = math.atan2(det, dot)   # yaw about +Y (rad)

                except Exception:
                    dyaw = 0.0

            dyaw = float(np.clip(dyaw, -r, r))

            ax = np.array([dpos[0], dpos[1], dpos[2], dyaw], dtype=np.float32)
            obs = self.step(ax)
            return [obs]

        # other lengths as [dx,dy,dz,dyaw]
        ax = np.zeros(4, dtype=np.float32)
        ax[:min(4, a.size)] = a[:min(4, a.size)]
        ax[0:3] = np.clip(ax[0:3], -s, s)
        ax[3]   = float(np.clip(ax[3], -r, r))
        obs = self.step(ax)
        return [obs]
    
    # step

    def step(self, action: np.ndarray) -> Dict[str, np.ndarray]:
        import numpy as np, math
        import habitat_sim as hs
        import quaternion  # numpy-quaternion

        a = np.asarray(action, dtype=np.float32).reshape(4)
        dx, dy, dz, dyaw = a

        # clamp translation/yaw
        s = float(getattr(self, "_clamp_step", 0.35))
        r = float(getattr(self, "_clamp_yaw",  math.radians(20.0)))
        mag = float(np.linalg.norm([dx, dy, dz]))
        if mag > s and mag > 1e-9:
            scale = s / mag
            dx, dy, dz = dx*scale, dy*scale, dz*scale
        dyaw = float(np.clip(dyaw, -r, r))

        agent = self._sim.get_agent(getattr(self, "_agent_id", 0))
        st = agent.get_state()

        # apply [dx,dy,dz] in world
        new_pos = np.asarray(st.position, dtype=np.float32) + np.array([dx, dy, dz], dtype=np.float32)

        # yaw about world +Y
        yaw_q = hs.utils.common.quat_from_angle_axis(dyaw, np.array([0, 1, 0], dtype=np.float32))
        new_rot = (yaw_q * st.rotation).normalized()

        st2 = hs.agent.AgentState()
        st2.position = new_pos
        st2.rotation = new_rot
        agent.set_state(st2)

        self._last_obs = self._sim.get_sensor_observations()
        return self._format_obs(self._last_obs)
