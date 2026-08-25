import numpy as np
import cv2
import torch
import datetime
import os

def save_conf_pointcloud(points_xyz, conf_flat, out_path='conf_colored.ply'):
    import numpy as np, matplotlib.pyplot as plt, open3d as o3d
    # Mask NaN/Inf
    m = np.isfinite(points_xyz).all(1) & np.isfinite(conf_flat)
    pts = points_xyz[m]
    cf  = conf_flat[m].astype(np.float32)

    # Normalize to [0, 1]
    cmin, cmax = float(cf.min()), float(cf.max())
    if not np.isfinite(cmin) or not np.isfinite(cmax) or cmax <= cmin:
        cf_n = np.zeros_like(cf)
    else:
        cf_n = (cf - cmin) / (cmax - cmin + 1e-8)

    # colormap → RGB
    cmap = plt.get_cmap('turbo')
    rgb = cmap(cf_n)[:, :3]  # Nx3 in [0,1]

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(rgb)
    o3d.io.write_point_cloud(out_path, pcd, write_ascii=False, compressed=True)


def get_image_names(path):
    img_names = [head_img_path,left_img_path,right_img_path,front_img_path]
    # img_names = [head_img_path]
    
    return img_names

try:
    import pytorch3d.ops as torch3d_ops
    def fps(points, num_points=1024, use_cuda=True):
        K = [num_points]
        if use_cuda:
            points = torch.from_numpy(points).cuda()
            sampled_points, indices = torch3d_ops.sample_farthest_points(points=points.unsqueeze(0), K=K)
            sampled_points = sampled_points.squeeze(0)
            sampled_points = sampled_points.cpu().numpy()
        else:
            points = torch.from_numpy(points)
            sampled_points, indices = torch3d_ops.sample_farthest_points(points=points.unsqueeze(0), K=K)
            sampled_points = sampled_points.squeeze(0)
            sampled_points = sampled_points.numpy()

        return sampled_points, indices
except:
    print('missing pytorch3d')
    def fps(points, num_points=1024, use_cuda=True):
        print('fps error: missing pytorch3d')
        exit()
        
def fps_pointcloud(points,colors,pcd_down_sample_num=4096):
    if pcd_down_sample_num > 0:
        points_np = points
        # points = torch.from_numpy(points_np).float().unsqueeze(0) 
        points,index = fps(points_np,pcd_down_sample_num)
        index = index.detach().cpu().numpy()[0]
    colors = colors[index]
    return points,colors

def remove_outliers(points, colors, nb_neighbors=20, std_ratio=1):
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()
    if isinstance(colors, torch.Tensor):
        colors = colors.cpu().numpy()
    
    assert points.shape[0] == colors.shape[0], "Points and colors must have the same length"
    assert points.shape[1] == 3, "Points must be (N, 3)"
    assert colors.shape[1] == 3, "Colors must be (N, 3)"

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors if colors.max() <= 1 else colors/255.0)

    cl, inlier_indices = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio
    )

    inlier_mask = np.zeros(points.shape[0], dtype=bool)
    inlier_mask[inlier_indices] = True

    filtered_points = points[inlier_mask]
    filtered_colors = colors[inlier_mask]

    return filtered_points, filtered_colors, inlier_mask

def save_o3d(points_np,colors_np,filename):
    assert points_np.shape[1] == 3, f"Points must be (N, 3), got {points_np.shape}"
    assert colors_np.shape[1] == 3, f"Colors must be (N, 3), got {colors_np.shape}"
    assert len(points_np) == len(colors_np), "Points and colors must have same length"
   
    if colors_np.max() > 1.0:
        colors_np = colors_np / 255.0
  
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_np)
    pcd.colors = o3d.utility.Vector3dVector(colors_np)
    o3d.io.write_point_cloud(filename, pcd)
    
BASE_ROOT = 'data'
ASSET_ROOT = 'data/assets/'

now = datetime.datetime.now()
ASSET_ROOT = os.path.join(ASSET_ROOT,str(now))
    
depth_interval = 0.025682
depth_min = 3.132204


def crop_points(points,colors):
    center = np.mean(points, axis=0) 
    r_max = 0.6  
    distances = np.linalg.norm(points - center, axis=1)
    mask = distances <= r_max

    cropped_points = points[mask]
    cropped_colors = colors[mask] 
    
    return cropped_points,cropped_colors
    

import re
import pickle