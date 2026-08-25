#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Scene-level active reconstruction (VGGT-Omega + VLM).

Usage:
  python active_recon.py --config configs/runs/room_0.yaml
"""

import os
import math
import argparse
import heapq

import numpy as np
import cv2
from omegaconf import OmegaConf
from pathlib import Path
from envs.scene_level_env import HabitatAREA3DEnv

from envs import transformation

from utils.voxel_projector import SimpleVoxelProjector

from utils.timer import Timer
from utils.memory import MemoryProfiler
from utils.coord_transformation import apply_Thc_to_agent, make_Twc_gl_from_lookat
from utils.report import save_performance_report

from view_selection.voxel import VoxelInitialWeightTracker
from view_selection.voxel import FOVMaskCache
from view_selection.voxel_utils import voxelize_space
from view_selection.view_scoring import compute_max_fov_overlap_with_history
from view_selection.iterative_selection import run_iterative_center_selection
from view_selection.topk_selection import select_topk_views_from_centers

from uncertainty_quantification.uncertainty import fuse_uncertainty_3d

from vlm.internvl_evaluator import InternVLEvaluator

try:
    from joblib import Parallel, delayed
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    print("[WARNING] joblib not available; parallel processing disabled")


def _resolve_cfg_path(base_dir: Path, cfg_path: str) -> Path:
    p = Path(str(cfg_path))
    if p.is_absolute():
        return p
    return (base_dir / p).resolve()


def _get_runtime_mode(cfg) -> tuple:
    env_level = str(cfg.get("env_level", "scene-level")).strip().lower()
    env_backend = str(cfg.get("env_backend", "habitat")).strip().lower()
    return env_level, env_backend


def run(cfg, vlm_evaluator: "InternVLEvaluator", vggt_runner):
    os.makedirs(cfg.out_dir, exist_ok=True)
    env_level, env_backend = _get_runtime_mode(cfg)

    timer = Timer()
    timer.start_total()
    memory_profiler = MemoryProfiler()
    memory_profiler.snapshot("start")

    timer.start("env_init")
    if env_level == "scene-level" and env_backend == "habitat":
        from utils.path_utils import resolve_cfg_paths
        scene_cfg = OmegaConf.load(cfg.scene_cfg)
        scene_cfg = resolve_cfg_paths(scene_cfg, cfg_file=cfg.scene_cfg)
        env = HabitatAREA3DEnv(scene_cfg)
    else:
        raise ValueError(
            f"Unsupported runtime mode: env_level={env_level}, env_backend={env_backend}"
        )
    timer.end("env_init")
    memory_profiler.snapshot("env_init")

    voxel_projector = SimpleVoxelProjector(
        workspace_bounds_min=env.workspace_bounds_min,
        workspace_bounds_max=env.workspace_bounds_max,
        grid_dims=env._grid_dims,
    )
    fov_mask_cache = FOVMaskCache(
        fov_deg=cfg.fov_deg,
        max_depth=cfg.max_depth_3d,
        num_samples=cfg.fov_mc_samples,
        aspect_ratio=cfg.fov_aspect_ratio,
    ) if cfg.enable_fov_cache else None

    timer.start("initial_weight")
    initial_weight_tracker = VoxelInitialWeightTracker(
        voxel_shape=env._grid_dims,
        initial_value=cfg.initial_weight_value,
    )
    initial_weight_tracker.update_from_initial_dataset(
        cfg.initial_dataset,
        voxel_projector,
        fov_deg=cfg.fov_deg,
        max_depth=cfg.max_depth_3d,
        decay_factor=cfg.uncertainty_decay,
    )
    timer.end("initial_weight")
    memory_profiler.snapshot("initial_weight")

    timer.start("vggt_uncertainty")
    uncertainty_vggt_3d, voxel_positions_vggt = vggt_runner.compute_uncertainty_3d(
        cfg.initial_dataset,
        voxel_projector,
        r_min_m=cfg.min_depth_3d,
        r_max_m=cfg.max_depth_3d,
    )
    timer.end("vggt_uncertainty")
    memory_profiler.snapshot("vggt_uncertainty")

    timer.start("vlm_uncertainty")
    uncertainty_vlm_3d, voxel_positions_vlm = vlm_evaluator.compute_uncertainty_3d(
        cfg.initial_dataset,
        voxel_projector,
        use_vlm_chat=cfg.use_vlm_chat,
        max_images=cfg.vlm_max_images,
        r_min_m=cfg.min_depth_3d,
        r_max_m=cfg.max_depth_3d,
    )
    timer.end("vlm_uncertainty")
    memory_profiler.snapshot("vlm_uncertainty")

    if uncertainty_vggt_3d is None or uncertainty_vlm_3d is None:
        raise RuntimeError("VGGT or VLM uncertainty computation failed")
    if voxel_positions_vggt is None or voxel_positions_vlm is None:
        raise RuntimeError("VGGT or VLM voxel positions are empty")
    if len(voxel_positions_vggt) != len(voxel_positions_vlm):
        raise RuntimeError(
            f"Voxel position length mismatch: VGGT={len(voxel_positions_vggt)}, "
            f"VLM={len(voxel_positions_vlm)}"
        )

    uncertainty_vol_3d, voxel_positions = fuse_uncertainty_3d(
        uncertainty_vggt=uncertainty_vggt_3d,
        uncertainty_vlm=uncertainty_vlm_3d,
        voxel_positions_vggt=voxel_positions_vggt,
        voxel_positions_vlm=voxel_positions_vlm,
        method=cfg.fusion_method,
        vggt_weight=cfg.vggt_weight,
        vlm_weight=cfg.vlm_weight,
        initial_weight_tracker=initial_weight_tracker,
        exploration_bonus_scale=cfg.exploration_bonus_scale,
        voxel_projector=voxel_projector,
        apply_spatial_pruning=True,
    )

    timer.start("candidate_positions")
    candidate_positions = voxelize_space(
        x_range=cfg.x_range,
        y_range=cfg.y_range,
        z_range=cfg.z_range,
        voxel_size=cfg.voxel_size,
    )
    timer.end("candidate_positions")
    memory_profiler.snapshot("candidate_positions")

    selected_centers, selected_Twcs, uncertainty_3d = run_iterative_center_selection(
        candidate_positions=candidate_positions,
        uncertainty_3d=uncertainty_vol_3d.copy(),
        voxel_positions=voxel_positions,
        cfg=cfg,
        fov_mask_cache=fov_mask_cache,
        initial_weight_tracker=initial_weight_tracker,
        voxel_projector=voxel_projector,
        timer=timer,
        memory_profiler=memory_profiler,
    )

    Twc_list = select_topk_views_from_centers(
        selected_centers=selected_centers,
        uncertainty_3d=uncertainty_3d,
        voxel_positions=voxel_positions,
        cfg=cfg,
        fov_mask_cache=fov_mask_cache,
        timer=timer,
        memory_profiler=memory_profiler,
    )

    timer.start("render_and_save")
    img_dir = os.path.join(cfg.out_dir, "images")
    dep_dir = os.path.join(cfg.out_dir, "depth")
    os.makedirs(img_dir, exist_ok=True)
    if cfg.save_depth:
        os.makedirs(dep_dir, exist_ok=True)

    frames = []
    for i, Twc_gl in enumerate(Twc_list):
        if env_level == "scene-level" and env_backend == "habitat":
            Thc = transformation.Twc_to_Thc(Twc_gl)
            apply_Thc_to_agent(env._sim, Thc)
            obs = env._sim.get_sensor_observations()
        else:
            env.set_camera_pose_from_Twc_gl(Twc_gl)
            obs = env.get_sensor_observations()
        rgba = obs["color_sensor"]
        rgb = rgba[..., :3]
        if rgb.dtype == np.float32:
            rgb = (rgb * 255.0).astype(np.uint8)
        img_name = f"{i:06d}.png"
        img_rel = os.path.join("images", img_name)
        cv2.imwrite(os.path.join(cfg.out_dir, img_rel), rgb[..., ::-1])

        Twc_gl_actual = env._get_sensor_Twc_gl("color_sensor")
        frame = {"file_path": img_rel, "transform_matrix": Twc_gl_actual.tolist()}
        if cfg.save_depth and "depth_sensor" in obs:
            depth = obs["depth_sensor"].astype(np.float32).squeeze()
            if cfg.depth_16bit:
                depth_mm = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16)
                dep_rel = os.path.join("depth", img_name)
                cv2.imwrite(os.path.join(cfg.out_dir, dep_rel), depth_mm)
                frame["depth_file_path"] = dep_rel
            else:
                dep_rel = os.path.join("depth", f"{i:06d}.npy")
                np.save(os.path.join(cfg.out_dir, dep_rel), depth)
                frame["depth_file_path"] = dep_rel
        frames.append(frame)

    timer.start("save_transforms")
    env.export_nerf_dataset(cfg.out_dir, frames, K=env.K, width=env.W, height=env.H)
    timer.end("save_transforms")
    timer.end("render_and_save")
    memory_profiler.snapshot("render_and_save")
    print(f"[DONE] Exported {len(frames)} frames to: {cfg.out_dir}")

    timer.end_total()
    memory_profiler.snapshot("end")
    timer.print_summary()
    memory_profiler.print_summary()
    save_performance_report(cfg.out_dir, timer, memory_profiler)


def _create_geometry_runner():
    """Load VGGT-Omega when available; fall back to VGGT-1B for local smoke tests."""
    import os
    from pathlib import Path

    omega_ckpt = os.environ.get("VGGT_OMEGA_CHECKPOINT", "").strip()
    if omega_ckpt and os.path.isfile(omega_ckpt):
        from vggt_omega_runner import VGGTOmega_runner
        print(f"[INFO] Using VGGT-Omega checkpoint: {omega_ckpt}")
        return VGGTOmega_runner(use_point_map=True, checkpoint=omega_ckpt)

    vggt_path = os.environ.get("VGGT_MODEL_PATH", "").strip()
    if vggt_path and (os.path.isdir(vggt_path) or os.path.isfile(vggt_path)):
        import sys

        vggt_root = Path(__file__).parent / "vggt"
        if str(vggt_root) not in sys.path:
            sys.path.insert(0, str(vggt_root))
        from vggt_runner import VGGT_runner

        print(f"[INFO] VGGT-Omega checkpoint not set; using VGGT-1B: {vggt_path}")
        return VGGT_runner(use_point_map=True, model_path=vggt_path)

    from vggt_omega_runner import VGGTOmega_runner
    return VGGTOmega_runner(use_point_map=True)


def main():
    _script_dir = Path(__file__).parent

    parser = argparse.ArgumentParser(description="Scene-level active reconstruction")
    parser.add_argument(
        "--config",
        default=str(_script_dir / "configs/runs/office_0.yaml"),
        help="Run config path (configs/runs/*.yaml)",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        metavar="KEY=VALUE",
        help="Optional config overrides (OmegaConf dotlist, e.g. out_dir=outputs/foo)",
    )
    cli = parser.parse_args()

    run_cfg_path = _resolve_cfg_path(_script_dir, cli.config)
    run_cfg = OmegaConf.load(run_cfg_path)

    merge_parts = [
        OmegaConf.load(_script_dir / "configs/policy/view_selection.yaml"),
        OmegaConf.load(_script_dir / "configs/policy/perception.yaml"),
    ]

    env_profile = run_cfg.get("env_profile", None)
    if env_profile:
        env_profile_path = _resolve_cfg_path(_script_dir, env_profile)
        merge_parts.append(OmegaConf.load(env_profile_path))

    scene_cfg_from_run = run_cfg.get("scene_cfg", None)
    if scene_cfg_from_run:
        scene_cfg_path = _resolve_cfg_path(_script_dir, scene_cfg_from_run)
        merge_parts.append(OmegaConf.load(scene_cfg_path))

    object_scenario_cfg = run_cfg.get("object_scenario_cfg", None)
    if object_scenario_cfg:
        raise ValueError(
            "object-level configs are not included in this release. "
            "Use a scene-level run config under configs/runs/ (e.g. room_0.yaml)."
        )

    merge_parts.append(run_cfg)
    cfg = OmegaConf.merge(*merge_parts)

    if cli.overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(cli.overrides))

    env_level, env_backend = _get_runtime_mode(cfg)
    if cfg.get("scene_cfg"):
        cfg.scene_cfg = str(_resolve_cfg_path(_script_dir, cfg.scene_cfg))
    if cfg.get("object_cfg") or env_level == "object-level":
        raise ValueError(
            "object-level mode is not included in this release. "
            "Set env_level=scene-level and env_backend=habitat."
        )

    missing = [k for k in ("out_dir", "initial_dataset") if not cfg.get(k)]
    if env_level == "scene-level" and env_backend == "habitat":
        if not cfg.get("scene_cfg"):
            missing.append("scene_cfg")
    else:
        raise ValueError(
            f"Unsupported runtime mode: env_level={env_level}, env_backend={env_backend}"
        )
    if missing:
        raise ValueError(f"Missing required keys in {run_cfg_path}: {missing}")

    if cfg.fusion_method == "weighted":
        total_weight = cfg.vggt_weight + cfg.vlm_weight
        if abs(total_weight - 1.0) > 0.01:
            print(f"[WARNING] normalizing vggt/vlm weights (sum={total_weight:.3f})")
            cfg.vggt_weight /= total_weight
            cfg.vlm_weight /= total_weight

    print(f"[INFO] Config: {run_cfg_path}")

    vlm_evaluator = InternVLEvaluator(cfg.vlm_model_name)

    try:
        vggt_runner = _create_geometry_runner()
    except (ImportError, FileNotFoundError) as e:
        raise RuntimeError(
            "Failed to load geometry backend. Set VGGT_OMEGA_CHECKPOINT or VGGT_MODEL_PATH."
        ) from e

    run(cfg, vlm_evaluator, vggt_runner)


if __name__ == "__main__":
    main()
