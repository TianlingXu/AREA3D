import numpy as np


def voxelize_space(
    x_range=None,
    y_range=None,
    z_range=None,
    voxel_size=0.2,
):
    """Voxelize space and return voxel centers as candidate camera positions.

    Args:
        x_range, y_range, z_range: sampling bounds (min, max)
        voxel_size: voxel edge length in meters

    Returns:
        positions: (N, 3) candidate positions
    """
    if x_range is None:
        x_range = (2.0, 6.0)
    if y_range is None:
        y_range = (0.0, 2.0)
    if z_range is None:
        z_range = (-0.9, 0.3)

    nx = int(np.ceil((x_range[1] - x_range[0]) / voxel_size))
    ny = int(np.ceil((y_range[1] - y_range[0]) / voxel_size))
    nz = int(np.ceil((z_range[1] - z_range[0]) / voxel_size))

    print(f"[Voxelize] grid: {nx} x {ny} x {nz} = {nx*ny*nz} voxels")

    x_coords = np.linspace(x_range[0] + voxel_size / 2, x_range[1] - voxel_size / 2, nx)
    y_coords = np.linspace(y_range[0] + voxel_size / 2, y_range[1] - voxel_size / 2, ny)
    z_coords = np.linspace(z_range[0] + voxel_size / 2, z_range[1] - voxel_size / 2, nz)

    positions = []
    for x in x_coords:
        for y in y_coords:
            for z in z_coords:
                positions.append([x, y, z])

    positions = np.array(positions, dtype=np.float32)
    print(f"[Voxelize] generated {len(positions)} candidate positions")

    return positions


def simulate_view_frustum_uncertainty_decay(
    Twc_gl,
    uncertainty_map_3d,
    voxel_positions,
    decay_factor=0.5,
    fov_deg=90.0,
    max_depth=5.0,
):
    """Decay uncertainty inside a camera frustum (used during iterative selection).

    Args:
        Twc_gl: camera pose (4, 4)
        uncertainty_map_3d: flattened 3D uncertainty (N,)
        voxel_positions: voxel centers in world coordinates (N, 3)
        decay_factor: multiply in-frustum uncertainty by (1 - decay_factor)
        fov_deg: field of view in degrees
        max_depth: maximum depth in meters

    Returns:
        updated_uncertainty: updated uncertainty map
        num_affected: number of voxels updated
    """
    cam_pos = Twc_gl[:3, 3]
    cam_fwd = -Twc_gl[:3, 2]  # OpenGL: -Z is forward

    rel_pos = voxel_positions - cam_pos
    distances = np.linalg.norm(rel_pos, axis=1)
    depths = np.dot(rel_pos, cam_fwd)

    fov_rad = fov_deg * np.pi / 180.0
    cos_half_fov = np.cos(fov_rad / 2.0)

    directions = rel_pos / (distances[:, None] + 1e-8)
    cos_angles = np.dot(directions, cam_fwd)

    in_frustum = (depths > 0.1) & (depths < max_depth) & (cos_angles > cos_half_fov)

    updated_uncertainty = uncertainty_map_3d.copy()
    updated_uncertainty[in_frustum] *= (1.0 - decay_factor)

    num_affected = np.sum(in_frustum)
    return updated_uncertainty, num_affected


def get_elevation_angle(z_height: float, verbose=False) -> float:
    """Return look elevation (degrees) from camera height.

    Positive values look upward; negative values look downward.

    Height bins (7 levels):
    - z < -0.8m:  very low, strong upward (-60 deg)
    - -0.8 <= z < -0.5m: low, moderate upward (-30 deg)
    - -0.5 <= z < -0.4m: low, slight upward (-20 deg)
    - -0.4 <= z < -0.2m: mid-low, level (0 deg)
    - -0.2 <= z < 0.0m: mid, slightly upward (+10 deg)
    - 0.0 <= z < 0.25m: mid-high, slight downward (+35 deg)
    - z >= 0.25m: high, strong downward (+60 deg)
    """
    if z_height < -0.8:
        if verbose:
            print(f"  z={z_height:.2f}m: very low, strong upward look (-60 deg)")
        return -60.0
    if z_height < -0.5:
        if verbose:
            print(f"  z={z_height:.2f}m: low, moderate upward look (-30 deg)")
        return -30.0
    if z_height < -0.4:
        if verbose:
            print(f"  z={z_height:.2f}m: low, slight upward look (-20 deg)")
        return -20.0
    if z_height < -0.2:
        if verbose:
            print(f"  z={z_height:.2f}m: mid-low, level view (0 deg)")
        return 0.0
    if z_height < 0.0:
        if verbose:
            print(f"  z={z_height:.2f}m: mid, slightly upward (+10 deg)")
        return 10.0
    if z_height < 0.25:
        if verbose:
            print(f"  z={z_height:.2f}m: mid-high, slight downward (+35 deg)")
        return 35.0
    if verbose:
        print(f"  z={z_height:.2f}m: high, strong downward (+60 deg)")
    return 60.0
