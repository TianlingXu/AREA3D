#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
import yaml
from pathlib import Path

from scene_level_env import HabitatAREA3DEnv


def _load_yaml(path):
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _merge_dicts(*dicts):
    merged = {}
    for d in dicts:
        if d:
            merged.update(d)
    return merged


def main():
    p = argparse.ArgumentParser(
        description="Load config YAML, replay poses, and export a NeRF/3DGS dataset."
    )
    p.add_argument(
        "--config",
        default="src/configs/scenario/scene/room_0.yaml",
        help="Path to scene config YAML",
    )
    p.add_argument(
        "--agent-config",
        default=None,
        help="Optional agent config YAML (default: src/configs/agent/default.yaml)",
    )
    p.add_argument(
        "--env-config",
        default=None,
        help="Optional env config YAML (default: src/configs/env/scene_level_habitat.yaml)",
    )
    p.add_argument(
        "--pose-file",
        default=None,
        help="Optional pose file override (N×16 Twc rows); overrides YAML pose_file",
    )
    p.add_argument("--out-dir", default="nerf_dataset", help="Output directory")
    p.add_argument("--stride", type=int, default=1, help="Export every k-th frame")
    args = p.parse_args()

    src_root = Path(__file__).resolve().parents[1]
    default_agent_cfg = src_root / "configs" / "agent" / "default.yaml"
    default_env_cfg = src_root / "configs" / "env" / "scene_level_habitat.yaml"

    agent_cfg_path = Path(args.agent_config) if args.agent_config else default_agent_cfg
    env_cfg_path = Path(args.env_config) if args.env_config else default_env_cfg
    scene_cfg_path = Path(args.config)

    agent_cfg = _load_yaml(agent_cfg_path)
    env_cfg = _load_yaml(env_cfg_path)
    scene_cfg = _load_yaml(scene_cfg_path)
    cfg = _merge_dicts(agent_cfg, env_cfg, scene_cfg)

    cfg.setdefault("color_sensor", True)
    cfg.setdefault("depth_sensor", True)
    cfg.setdefault("semantic_sensor", False)
    cfg.setdefault("default_agent", 0)
    cfg.setdefault("mirror_render_init", True)

    if args.pose_file is not None:
        cfg["pose_file"] = args.pose_file
    pose_file = cfg.get("pose_file", None)
    if not pose_file:
        print(
            "[ERROR] Missing pose_file (set pose_file in YAML or pass --pose-file)",
            file=sys.stderr,
        )
        sys.exit(1)

    env = HabitatAREA3DEnv(cfg)
    try:
        json_path = env.replay_posefile(
            pose_file=pose_file,
            out_dir=args.out_dir,
            stride=args.stride,
        )
        print(f"[OK] Export complete: {json_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
