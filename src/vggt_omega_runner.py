"""Thin re-export: `src/vggt-omega` is not a valid Python package name (hyphen)."""

import sys
from pathlib import Path

_OMEGA_ROOT = Path(__file__).resolve().parent / "vggt-omega"
_omega_root_str = str(_OMEGA_ROOT)
if _omega_root_str not in sys.path:
    sys.path.insert(0, _omega_root_str)

from vggt_runner import VGGTOmega_runner, unproject_depth_map_to_point_map  # noqa: E402
from vggt_utils import save_conf_pointcloud, crop_points  # noqa: E402

__all__ = [
    "VGGTOmega_runner",
    "unproject_depth_map_to_point_map",
    "save_conf_pointcloud",
    "crop_points",
]
