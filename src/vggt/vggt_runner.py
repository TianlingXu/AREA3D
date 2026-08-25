import torch,os
from vggt.vggt.models.vggt import VGGT
from vggt.vggt.utils.load_fn import load_and_preprocess_images
from vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.vggt.utils.geometry import unproject_depth_map_to_point_map,closed_form_inverse_se3
# from PriorDepthAnything.prior_depth_anything.plugin import PriorDARefiner
import argparse

import numpy as np
import glob,cv2
from typing import List,Optional
import time,threading

import torch
from torchvision import transforms as TF
from PIL import Image

from vggt.vggt_utils import save_conf_pointcloud, crop_points
from utils.voxel_projector import _project_conf_maps_to_voxels
# from tools.Grounded_Segment_Anything.Detect_and_Seg import GroundedSAM
   
class VGGT_runner():
    def __init__(self, use_point_map=True, model_path=None):
        # Single GPU: cuda:0; multi-GPU: cuda:1 to leave cuda:0 for VLM
        self.device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        if model_path is None:
            model_path = os.environ.get("VGGT_MODEL_PATH", "facebook/VGGT-1B")
        # Local directory must exist; otherwise HubMixin treats the string as a repo id.
        if os.path.sep in model_path or model_path.startswith("."):
            if not os.path.isdir(model_path):
                raise FileNotFoundError(
                    f"VGGT weights not found at {model_path!r}. "
                    "Download facebook/VGGT-1B to that folder or set VGGT_MODEL_PATH."
                )
        self.model = VGGT.from_pretrained(model_path).to(self.device)
        # bfloat16 is supported on Ampere GPUs (Compute Capability 8.0+)
        self.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        # self.refiner = PriorDARefiner(device=self.device)
        # self.args = parser.parse_args()
        self.use_point_map = use_point_map
        
    def reconstruct(self,image_names):
        images = load_and_preprocess_images(image_names).to(self.device)
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.dtype):
                pred_dict = self.model(images)
        pred_extrinsic, pred_intrinsic = pose_encoding_to_extri_intri(pred_dict["pose_enc"], images.shape[-2:])
        pred_dict["extrinsic"] = pred_extrinsic
        pred_dict["intrinsic"] = pred_intrinsic
        pred_extrinsic =  pred_extrinsic.squeeze()
        
        # print("Processing model outputs...")
        for key in pred_dict.keys():
            if isinstance(pred_dict[key], torch.Tensor):
                pred_dict[key] = pred_dict[key].cpu().numpy().squeeze(0)  # remove batch dimension and convert to numpy  
        # images_np        = pred_dict["images"]              # (S,3,H,W)
        world_points_map = pred_dict["world_points"]        # (S,H,W,3) model point map
        conf_map         = pred_dict["world_points_conf"]   # (S,H,W)

        depth_map        = pred_dict["depth"]               # (S,H,W,1)
        depth_conf       = pred_dict["depth_conf"]          # (S,H,W)

        extrinsics_cam   = pred_dict["extrinsic"]           # (S,3,4)
        intrinsics_cam   = pred_dict["intrinsic"]           # (S,3,3)

        # 5) World points and confidence from both paths
        #   A) Depth back-projection
        world_points_depth = unproject_depth_map_to_point_map(
            depth_map, extrinsics_cam, intrinsics_cam
        )  # (S,H,W,3)

        conf_depth = depth_conf  # (S,H,W)

        #   B) Model world_points_map output
        world_points_from_map = world_points_map           # (S,H,W,3)
        conf_from_map         = conf_map                   # (S,H,W)

        # 6) Optional debug point-cloud dumps
        try:
            points_depth_all = world_points_depth.reshape(-1, 3)
            conf_depth_all   = conf_depth.reshape(-1)
            save_conf_pointcloud(points_depth_all, conf_depth_all, out_path="conf_colored_depth.ply")

            points_map_all = world_points_from_map.reshape(-1, 3)
            conf_map_all   = conf_from_map.reshape(-1)
            save_conf_pointcloud(points_map_all, conf_map_all, out_path="conf_colored_pointmap.ply")
        except Exception as _:
            pass

        # 7) Return pred_dict plus both comparison paths
        result = dict(pred_dict)
        result.update({
            # pred_dict fields preserved; add explicit depth vs point-map outputs
            "world_points_depth": world_points_depth,   # (S,H,W,3)
            "conf_depth":         conf_depth,           # (S,H,W)

            "world_points_map":   world_points_from_map,# (S,H,W,3)
            "conf_map":           conf_from_map,        # (S,H,W)
        })
        # import pdb;pdb.set_trace()  # Check the size.
        return result

    def compute_uncertainty_3d(self, initial_dataset_dir, voxel_projector,
                               r_min_m=0.3, r_max_m=5.0):
        """
        Compute 3D voxel uncertainty from VGGT depth confidence.

        Returns:
            uncertainty_vol_3d: (N,) flattened voxel uncertainty
            voxel_positions: (N, 3) corresponding world coordinates
        """
        img_dir = os.path.join(initial_dataset_dir, "train", "images")
        if not os.path.exists(img_dir):
            img_dir = os.path.join(initial_dataset_dir, "images")

        image_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        assert len(image_paths) > 0, f"No images found in: {img_dir}"

        print(f"[VGGT-3D] loading {len(image_paths)} initial images...")
        result = self.reconstruct(image_names=image_paths)

        conf_stack = np.asarray(result["conf_depth"], np.float32)  # (S, H, W)
        cmin, cmax = conf_stack.min(), conf_stack.max()
        if cmax > cmin:
            conf_stack = (conf_stack - cmin) / (cmax - cmin)
        uncertainty_stack = 1.0 - conf_stack

        print(
            f"[VGGT-3D] 2D uncertainty: min={uncertainty_stack.min():.3f}, "
            f"max={uncertainty_stack.max():.3f}, mean={uncertainty_stack.mean():.3f}"
        )

        conf_by_frame = {
            os.path.basename(p): uncertainty_stack[i]
            for i, p in enumerate(image_paths)
        }

        train_dir = os.path.dirname(img_dir)
        transforms_json = os.path.join(train_dir, "transforms.json")
        if not os.path.exists(transforms_json):
            transforms_json = os.path.join(initial_dataset_dir, "transforms.json")
        assert os.path.exists(transforms_json), f"transforms.json not found: {transforms_json}"
        print(f"[VGGT-3D] using transforms.json: {transforms_json}")

        return _project_conf_maps_to_voxels(
            conf_by_frame, transforms_json, voxel_projector, r_min_m, r_max_m,
            label="VGGT-3D"
        )
        
    

    def inference(self,image_names):
        images = load_and_preprocess_images(image_names).to(self.device)
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=self.dtype):
                pred_dict = self.model(images)
       
        
        pred_extrinsic, pred_intrinsic = pose_encoding_to_extri_intri(pred_dict["pose_enc"], images.shape[-2:])
        pred_dict["extrinsic"] = pred_extrinsic
        pred_dict["intrinsic"] = pred_intrinsic
        pred_extrinsic =  pred_extrinsic.squeeze()
        
       
        # print("Processing model outputs...")
        for key in pred_dict.keys():
            if isinstance(pred_dict[key], torch.Tensor):
                pred_dict[key] = pred_dict[key].cpu().numpy().squeeze(0)  # remove batch dimension and convert to numpy
           

        images = pred_dict["images"]  # (S, 3, H, W)
        world_points_map = pred_dict["world_points"]  # (S, H, W, 3)
        conf_map = pred_dict["world_points_conf"]  # (S, H, W)
        
        depth_map = pred_dict["depth"]  # (S, H, W, 1)  
        depth_conf = pred_dict["depth_conf"]  # (S, H, W)

        extrinsics_cam = pred_dict["extrinsic"]  # (S, 3, 4)
        intrinsics_cam = pred_dict["intrinsic"]  # (S, 3, 3)
                      
              
        if not self.args.use_point_map:
            world_points = unproject_depth_map_to_point_map(depth_map, extrinsics_cam, intrinsics_cam)
            world_points = world_points
            conf = depth_conf
        else:
            world_points = world_points_map
            conf = conf_map
            
        # Save visualizations of conf map 
        points_all = world_points.reshape(-1, 3)
        conf_all   = conf.reshape(-1)
        save_conf_pointcloud(points_all, conf_all, out_path='conf_colored.ply')

      
        colors = images.transpose(0, 2, 3, 1)  # now (S, H, W, 3)
        S, H, W, _ = world_points.shape

        # Adjust to gt camera params
        K_pred = intrinsics_cam[0] 
        R_pred = extrinsics_cam[0, :, :3] 
        t_pred = extrinsics_cam[0, :, 3]  
       
        # Flatten
        points = world_points.reshape(-1, 3)
        point_cloud_pred = points  
        
        colors_flat = (colors.reshape(-1, 3) * 255).astype(np.uint8)
        conf_flat = conf.reshape(-1)
        
        points_centered = points    
                                         
                    
        conf_flat = conf.reshape(-1)     
        pcd_crop_bbox=[[-0.6, -0.35, 0.74], [0.6, 1.80, 2]]
        # pcd_crop_bbox=[[-0.6, -0.35, 1], [0.6, 0.35, 2]]
        min_bound = torch.tensor(pcd_crop_bbox[0], dtype=torch.float32).to('cuda')
        max_bound = torch.tensor(pcd_crop_bbox[1], dtype=torch.float32).to('cuda')
        points_centered = torch.tensor(points_centered,dtype=torch.float32).to('cuda')
        conf_flat = conf.reshape(-1)  
                              
        init_conf_threshold = 0.5
        init_threshold_val = np.percentile(conf_flat, init_conf_threshold)
        init_conf_mask = (conf_flat >= init_threshold_val) & (conf_flat > 0.1)
        
        points=points_centered[init_conf_mask]
        colors=colors_flat[init_conf_mask]
        # if len(points)>0 and len(colors) > 0:
        #     points,colors,_ = remove_outliers(points,colors)      
          # save_o3d(points,colors,'vggt_try.pcd')
        # if len(points) > 0 and len(colors) > 0:
        #     points,colors = fps_pointcloud(points,colors,pcd_down_sample_num=8192)
        if len(points) == 0 or len(colors) == 0:
            points = np.zeros((1024, 3), dtype=np.float32)  # shape (N, 3)
            colors = np.full((1024, 3), 128, dtype=np.uint8)  # shape (N, 3)
        
        # points,colors = crop_points(points,colors)
        
        return points,colors




#   0:head  1:left  2:right  3:front           

if __name__ == "__main__":
    # save_pose_to_txt()
    VGGT_runner = VGGT_runner()
    VGGT_runner.reconstruct()
    index = 9
    # path = ['/baige/algo/projects/VGGT-Manipulation/G3FlowDP/video/rgb/Assault009_x264/frame_000000.png']
    image_names =  ['src/vggt/examples/kitchen/images/00.png','/src/vggt/examples/kitchen/images/01.png','src/vggt/examples/kitchen/images/02.png']
    result = VGGT_runner.reconstruct(image_names)
#     points,colors = VGGT_wrapper.inference(path)
#     filename = f'crime_pcd2/Assault00{index}_x264.pcd'
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(points.cpu().numpy())
#     pcd.colors = o3d.utility.Vector3dVector(colors/255.)
#     o3d.io.write_point_cloud(filename, pcd)
    
    
    
    
    
    
    
            
            
            
            