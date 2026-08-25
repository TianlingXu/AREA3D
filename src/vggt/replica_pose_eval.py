#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Replica Pose-Set Evaluator
Works with: apartment_*/mesh.ply   OR   apartment_*/habitat/mesh_semantic.ply

Inputs
- --mesh: path to mesh (.ply). If omitted, the script will try:
          <scene>/mesh.ply  then  <scene>/habitat/mesh_semantic.ply
          where <scene> is --scene_dir.
- --scene_dir: the scene folder (e.g., .../replica_v1/apartment_0) used only if --mesh is omitted.
- --poses_dir + --pose_glob: folder & glob for per-image pose json
  JSON schema:
    {"position":[x,y,z], "rotation_quat_xyzw":[qx,qy,qz,qw]}
- Camera intrinsics: --fx --fy --cx --cy --width --height
- Optional: --aabb "xmin,ymin,zmin,xmax,ymax,zmax" to restrict metrics to a region.

Metrics
- coverage ↑        : ratio of unique visible surface points
- avg_views ↑       : average #cameras that see a surface point
- triang_med_deg ↑  : median best-pair triangulation angle over points seen by ≥2 cameras
- iou_mean/med/p90 ↓: pairwise IoU of visible sets across cameras (redundancy proxy)
- traj_trans_m ↓, traj_rot_deg ↓, traj_cost ↓: trajectory cost along filename order (t + λ·r)

Backends
- Preferred: open3d.t.geometry.RaycastingScene (fast)
- Fallback: trimesh (with/without pyembree) (slower)

Usage
python replica_pose_eval.py \
  --scene_dir /path/to/replica_v1/apartment_0 \
  --poses_dir /path/to/trajectory_capture \
  --pose_glob "photo_after_target_*.pose.json" \
  --fx 600 --fy 600 --cx 320 --cy 240 --width 640 --height 480 \
  --near 0.1 --far 10.0 --num_samples 50000 \
  --out_csv pose_eval_results.csv
"""

import os, sys, glob, json, math, argparse
from typing import List, Dict, Tuple, Optional
import numpy as np

# ---------- I/O helpers ----------

def load_pose_json(path: str) -> Optional[np.ndarray]:
    try:
        with open(path, 'r') as f:
            data = json.load(f)
        t = np.array(data["position"], dtype=np.float64).reshape(3)
        qx, qy, qz, qw = data["rotation_quat_xyzw"]
        from scipy.spatial.transform import Rotation as R
        Rm = R.from_quat([qx,qy,qz,qw]).as_matrix()
        T = np.eye(4, dtype=np.float64)
        T[:3,:3] = Rm
        T[:3, 3] = t
        return T
    except Exception as e:
        print(f"[WARN] Failed to parse pose {path}: {e}")
        return None

def resolve_mesh_path(scene_dir: Optional[str], mesh_path: Optional[str]) -> str:
    if mesh_path is not None:
        if os.path.isfile(mesh_path):
            return mesh_path
        raise FileNotFoundError(f"--mesh not found: {mesh_path}")
    if scene_dir is None:
        raise ValueError("Provide either --mesh or --scene_dir")
    candidates = [
        os.path.join(scene_dir, "mesh.ply"),
        os.path.join(scene_dir, "habitat", "mesh_semantic.ply"),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"Could not find mesh.ply or habitat/mesh_semantic.ply under {scene_dir}")

def load_mesh_points(mesh_path: str, num_samples: int = 50000, seed: int = 0):
    try:
        import open3d as o3d
        mesh = o3d.io.read_triangle_mesh(mesh_path)
        if mesh.is_empty():
            raise RuntimeError("Empty mesh")
        mesh.compute_vertex_normals()
        pcd = mesh.sample_points_uniformly(number_of_points=num_samples, seed=seed)
        P = np.asarray(pcd.points, dtype=np.float64)
        N = np.asarray(pcd.normals, dtype=np.float64) if pcd.has_normals() else None
        return P, N, mesh
    except Exception as e:
        import trimesh
        m = trimesh.load(mesh_path, process=False)
        if not isinstance(m, trimesh.Trimesh):
            m = m.dump().sum()
        # area-weighted sampling
        np.random.seed(seed)
        idx_faces = np.random.choice(len(m.faces), size=num_samples, p=m.area_faces/m.area_faces.sum())
        tris = m.triangles[idx_faces]
        u = np.sqrt(np.random.rand(num_samples,1))
        v = np.random.rand(num_samples,1)
        P = ((1-u)*tris[:,0,:] + (u*(1-v))*tris[:,1,:] + (u*v)*tris[:,2,:]).astype(np.float64)
        N = None
        return P, N, m

# ---------- Frustum & projection ----------

def in_frustum(cam_T_world: np.ndarray, K: Dict[str,float], xyzh: np.ndarray,
               near: float, far: float, width: int, height: int) -> np.ndarray:
    world_T_cam = np.linalg.inv(cam_T_world)
    cam = (world_T_cam @ xyzh.T).T
    z = cam[:,2]
    u = (K['fx'] * (cam[:,0]/z)) + K['cx']
    v = (K['fy'] * (cam[:,1]/z)) + K['cy']
    m = (z > near) & (z < far) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return m, (u, v, z)

# ---------- Ray casting visibility ----------

class VisibilityEngine:
    def __init__(self, mesh):
        self.backend = None
        self.scene = None
        # Try Open3D tensor Raycasting
        try:
            import open3d as o3d
            self.o3d = o3d
            try:
                t = o3d.t
            except AttributeError:
                t = None
            if t is not None:
                if isinstance(mesh, o3d.geometry.TriangleMesh):
                    tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
                elif isinstance(mesh, o3d.t.geometry.TriangleMesh):
                    tmesh = mesh
                else:
                    raise RuntimeError("Provide legacy o3d mesh to enable o3d.t raycasting.")
                scene = o3d.t.geometry.RaycastingScene()
                _ = scene.add_triangles(tmesh)
                self.scene = scene
                self.backend = 'open3d'
                return
        except Exception:
            pass
        # Fallback: trimesh
        try:
            import trimesh
            if hasattr(mesh, 'faces') and hasattr(mesh, 'vertices'):
                self.trimesh = mesh if isinstance(mesh, trimesh.Trimesh) else None
                if self.trimesh is None:
                    raise RuntimeError("Trimesh not available for this mesh type.")
                try:
                    import trimesh.ray.ray_pyembree  # noqa
                    self.ray = trimesh.ray.ray_pyembree.RayMeshIntersector(self.trimesh)
                    self.backend = 'trimesh'
                    return
                except Exception:
                    self.ray = self.trimesh.ray
                    self.backend = 'trimesh'
                    return
        except Exception:
            pass
        raise RuntimeError("No visibility backend available (need open3d>=0.17 or trimesh).")

    def visible_mask(self, cam_center: np.ndarray, points: np.ndarray, eps: float = 1e-3) -> np.ndarray:
        dirs = points - cam_center[None, :]
        dists = np.linalg.norm(dirs, axis=1) + 1e-12
        rays_dir = dirs / dists[:, None]
        if self.backend == 'open3d':
            origins = np.repeat(cam_center[None, :], points.shape[0], axis=0).astype(np.float32)
            rays = np.concatenate([origins, rays_dir.astype(np.float32)], axis=1).astype(np.float32)
            ans = self.scene.cast_rays(self.o3d.core.Tensor(rays))
            t_hit = ans['t_hit'].numpy()
            vis = np.isfinite(t_hit) & (np.abs(t_hit - dists) < eps)
            return vis
        elif self.backend == 'trimesh':
            locations, index_ray, _ = self.ray.intersects_location(
                ray_origins=np.repeat(cam_center[None,:], points.shape[0], axis=0),
                ray_directions=rays_dir, multiple_hits=False
            )
            t = np.full(points.shape[0], np.inf, dtype=np.float64)
            if len(index_ray) > 0:
                dif = locations - np.repeat(cam_center[None,:], len(index_ray), axis=0)
                t[index_ray] = np.linalg.norm(dif, axis=1)
            vis = np.isfinite(t) & (np.abs(t - dists) < eps)
            return vis
        else:
            raise RuntimeError("Unknown backend")

# ---------- Metrics ----------

def pairwise_iou(masks: np.ndarray):
    M, N = masks.shape
    if M < 2:
        return float('nan'), float('nan'), float('nan')
    ious = []
    for i in range(M):
        mi = masks[i]
        for j in range(i+1, M):
            mj = masks[j]
            inter = np.count_nonzero(mi & mj)
            union = np.count_nonzero(mi | mj)
            if union == 0: 
                continue
            ious.append(inter/union)
    if not ious:
        return float('nan'), float('nan'), float('nan')
    arr = np.array(ious, dtype=np.float64)
    return float(arr.mean()), float(np.median(arr)), float(np.quantile(arr, 0.9))

def triangulation_angle_stats(points: np.ndarray, vis_masks: np.ndarray, cam_centers: np.ndarray) -> float:
    N = points.shape[0]
    angles = []
    for s in range(N):
        cams = np.where(vis_masks[:, s])[0]
        if cams.size < 2:
            continue
        vecs = cam_centers[cams] - points[s][None, :]
        vecs = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)
        max_ang = 0.0
        for i in range(len(cams)):
            v1 = vecs[i]
            dots = (vecs @ v1).clip(-1.0, 1.0)
            angs = np.degrees(np.arccos(np.abs(dots)))
            best = float(np.max(angs))
            if best > max_ang:
                max_ang = best
        angles.append(max_ang)
    if not angles:
        return float('nan')
    return float(np.median(np.array(angles, dtype=np.float64)))

def trajectory_cost(cam_T_world_list: List[np.ndarray], lambda_rot: float = 0.01):
    from scipy.spatial.transform import Rotation as R
    tot_t = 0.0
    tot_r = 0.0
    for i in range(1, len(cam_T_world_list)):
        T_prev = cam_T_world_list[i-1]
        T_cur  = cam_T_world_list[i]
        dp = np.linalg.norm(T_cur[:3,3] - T_prev[:3,3])
        R_rel = T_cur[:3,:3] @ T_prev[:3,:3].T
        ang = R.from_matrix(R_rel).magnitude()  # radians
        tot_t += dp
        tot_r += np.degrees(ang)
    return float(tot_t), float(tot_r), float(tot_t + lambda_rot * tot_r)

# ---------- AABB filter ----------

def parse_aabb(aabb_str: Optional[str]):
    if not aabb_str:
        return None
    vals = [float(x) for x in aabb_str.split(",")]
    assert len(vals) == 6, "AABB must be 6 comma-separated floats"
    lo = np.array(vals[:3], dtype=np.float64)
    hi = np.array(vals[3:], dtype=np.float64)
    return lo, hi

def apply_aabb(points: np.ndarray, aabb: Optional[Tuple[np.ndarray,np.ndarray]]):
    if aabb is None:
        return points, None
    lo, hi = aabb
    m = (points >= lo).all(1) & (points <= hi).all(1)
    return points[m], m

# ---------- Main ----------

def save_csv(path: str, header: List[str], rows: List[List]):
    with open(path, 'w') as f:
        f.write(','.join(header) + '\n')
        for r in rows:
            f.write(','.join(map(str, r)) + '\n')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene_dir', type=str, default=None, help='Replica scene dir (e.g., .../apartment_0)')
    ap.add_argument('--mesh', type=str, default=None, help='Explicit mesh path; otherwise resolved from --scene_dir')
    ap.add_argument('--poses_dir', type=str, required=True, help='Folder with per-image pose jsons')
    ap.add_argument('--pose_glob', type=str, default='*.pose.json', help='Glob for pose json files')
    ap.add_argument('--fx', type=float, required=True)
    ap.add_argument('--fy', type=float, required=True)
    ap.add_argument('--cx', type=float, required=True)
    ap.add_argument('--cy', type=float, required=True)
    ap.add_argument('--width', type=int, required=True)
    ap.add_argument('--height', type=int, required=True)
    ap.add_argument('--near', type=float, default=0.1)
    ap.add_argument('--far', type=float, default=10.0)
    ap.add_argument('--num_samples', type=int, default=50000)
    ap.add_argument('--lambda_rot', type=float, default=0.01)
    ap.add_argument('--aabb', type=str, default=None, help='Optional AABB: xmin,ymin,zmin,xmax,ymax,zmax')
    ap.add_argument('--out_csv', type=str, default='pose_eval_results.csv')
    args = ap.parse_args()

    mesh_path = resolve_mesh_path(args.scene_dir, args.mesh)
    print(f"[Mesh] {mesh_path}")

    P, N, mesh = load_mesh_points(mesh_path, num_samples=args.num_samples)
    if args.aabb:
        aabb = parse_aabb(args.aabb)
        P_masked, mask = apply_aabb(P, aabb)
        if P_masked.shape[0] < 100:
            print("[WARN] AABB filtered too many points; proceeding without AABB.")
        else:
            P = P_masked
    Npts = P.shape[0]
    P_h = np.concatenate([P, np.ones((Npts,1), dtype=np.float64)], axis=1)

    pose_files = sorted(glob.glob(os.path.join(args.poses_dir, args.pose_glob)))
    if len(pose_files) == 0:
        print(f"[ERR] No pose files matched: {args.poses_dir}/{args.pose_glob}")
        return

    T_list = []
    for p in pose_files:
        T = load_pose_json(p)
        if T is not None:
            T_list.append(T)
    if len(T_list) == 0:
        print("[ERR] Failed to load any poses.")
        return
    M = len(T_list)
    print(f"[Poses] {M} cameras")

    K = dict(fx=args.fx, fy=args.fy, cx=args.cx, cy=args.cy)

    engine = VisibilityEngine(mesh)

    vis_masks = np.zeros((M, Npts), dtype=bool)
    cam_centers = np.zeros((M,3), dtype=np.float64)
    for i, Tcw in enumerate(T_list):
        cam_centers[i] = Tcw[:3,3]
        m_frust, _ = in_frustum(cam_T_world=Tcw, K=K, xyzh=P_h,
                                near=args.near, far=args.far, width=args.width, height=args.height)
        idx = np.where(m_frust)[0]
        if idx.size == 0:
            continue
        vis_local = engine.visible_mask(cam_center=cam_centers[i], points=P[idx], eps=1e-3)
        vis_masks[i, idx] = vis_local
        if (i+1) % 5 == 0 or i+1 == M:
            print(f"[Vis] cam {i+1}/{M}: in_frustum={idx.size}, visible={int(vis_local.sum())}")

    covered = np.any(vis_masks, axis=0).sum()
    coverage = covered / float(Npts)
    views_per_point = vis_masks.sum(axis=0)
    avg_views = float(views_per_point.mean())

    tri_med_angle = triangulation_angle_stats(P, vis_masks, cam_centers)
    iou_mean, iou_median, iou_p90 = pairwise_iou(vis_masks)
    tot_t, tot_r, tot_cost = trajectory_cost(T_list, lambda_rot=args.lambda_rot)

    header = ["num_points","num_cams","coverage","avg_views","triang_med_deg","iou_mean","iou_median","iou_p90","traj_trans_m","traj_rot_deg","traj_cost"]
    rows = [[Npts, M, coverage, avg_views, tri_med_angle, iou_mean, iou_median, iou_p90, tot_t, tot_r, tot_cost]]
    with open(args.out_csv, 'w') as f:
        f.write(','.join(header) + '\n')
        f.write(','.join(map(str, rows[0])) + '\n')
    print(f"[Done] Saved: {args.out_csv}")
    print(f"Coverage={coverage:.4f}, AvgViews={avg_views:.3f}, TriangMed={tri_med_angle:.2f}°")
    print(f"IoU mean/med/p90={iou_mean:.3f}/{iou_median:.3f}/{iou_p90:.3f}; Traj t/r/c={tot_t:.2f}m/{tot_r:.1f}°/{tot_cost:.2f}")
if __name__ == "__main__":
    main()
