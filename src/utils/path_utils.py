#!/usr/bin/env python3
"""Path helpers for open-source / portable configs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional, Union

from omegaconf import DictConfig, OmegaConf

# AREA3D-dev/ (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = Path(__file__).resolve().parents[1]

# Keys in scene / env yamls that often hold filesystem paths
PATH_KEYS = (
    "scene_file",
    "scene_mesh",
    "scene_id",
    "navmesh_path",
    "instance2class_mapping",
    "pose_file",
    "transforms_json",
    "replica_root",
    "save_path",
)


def resolve_path(
    path: Union[str, Path, None],
    *,
    base: Optional[Path] = None,
    must_exist: bool = False,
) -> Optional[str]:
    """Resolve a path for portable configs.

    Relative paths are tried in an order that matches how AREA3D is usually run
    (from ``src/``) and how yamls are written (``../Replica-Dataset/...`` or
    ``Replica-Dataset/...`` under the repo root).
    """
    if path is None:
        return None
    raw = str(path).strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    if p.is_absolute():
        out = p
    else:
        candidates = []
        # Paths like ../Replica-Dataset are authored relative to src/
        if raw.startswith(".."):
            candidates.append((SRC_ROOT / p).resolve())
            candidates.append((Path.cwd() / p).resolve())
            candidates.append((PROJECT_ROOT / p).resolve())
        else:
            if base is not None:
                candidates.append((base / p).resolve())
            candidates.append((PROJECT_ROOT / p).resolve())
            candidates.append((SRC_ROOT / p).resolve())
            candidates.append((Path.cwd() / p).resolve())
        # de-dupe while preserving order
        seen = set()
        uniq = []
        for c in candidates:
            s = str(c)
            if s not in seen:
                seen.add(s)
                uniq.append(c)
        out = None
        for c in uniq:
            if c.exists():
                out = c
                break
        if out is None:
            # Prefer the first candidate for error messages
            out = uniq[0] if uniq else (PROJECT_ROOT / p).resolve()
    if must_exist and not out.exists():
        raise FileNotFoundError(
            f"Required path not found: {path!r} (resolved to {out}). "
            f"Set an absolute path or place data under {PROJECT_ROOT}."
        )
    return str(out)



def resolve_cfg_paths(
    cfg: Union[dict, DictConfig],
    *,
    cfg_file: Optional[Union[str, Path]] = None,
    keys: Iterable[str] = PATH_KEYS,
    must_exist_keys: Iterable[str] = ("scene_file",),
) -> DictConfig:
    """Return a copy of cfg with filesystem path keys resolved for portability."""
    conf = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    base = Path(cfg_file).resolve().parent if cfg_file else None
    must = set(must_exist_keys)
    for key in keys:
        if key not in conf or conf[key] is None:
            continue
        val = conf[key]
        if not isinstance(val, str) or not val.strip() or val.strip().startswith("${"):
            continue
        conf[key] = resolve_path(val, base=base, must_exist=(key in must))
    return conf
