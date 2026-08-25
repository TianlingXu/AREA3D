import glob
import os

import numpy as np
import torch

from vggt_omega.models import VGGTOmega
from vggt_omega.utils.load_fn import load_and_preprocess_images
from vggt_omega.utils.pose_enc import encoding_to_camera

from vggt_utils import save_conf_pointcloud, crop_points
from utils.voxel_projector import _project_conf_maps_to_voxels

# Override with env VGGT_OMEGA_CHECKPOINT or pass checkpoint=...
DEFAULT_CHECKPOINT = os.environ.get(
    "VGGT_OMEGA_CHECKPOINT",
    os.path.join(os.path.expanduser("~"), "checkpoints", "vggt_omega_1b_512.pt"),
)


def unproject_depth_map_to_point_map(
    depth_map: np.ndarray, extrinsic: np.ndarray, intrinsic: np.ndarray
) -> np.ndarray:
    """Depth unprojection matching upstream demo_gradio.py."""
    depth = depth_map[..., 0]
    num_frames, height, width = depth.shape

    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x = np.broadcast_to(x[None], (num_frames, height, width))
    y = np.broadcast_to(y[None], (num_frames, height, width))

    fx = intrinsic[:, 0, 0][:, None, None]
    fy = intrinsic[:, 1, 1][:, None, None]
    cx = intrinsic[:, 0, 2][:, None, None]
    cy = intrinsic[:, 1, 2][:, None, None]

    camera_points = np.stack(
        [
            (x - cx) / fx * depth,
            (y - cy) / fy * depth,
            depth,
        ],
        axis=-1,
    )

    rotation = extrinsic[:, :3, :3]
    translation = extrinsic[:, :3, 3]
    return np.einsum(
        "sij,shwj->shwi",
        np.transpose(rotation, (0, 2, 1)),
        camera_points - translation[:, None, None, :],
    )


class VGGTOmega_runner:
    def __init__(self, checkpoint=None, image_resolution=512, use_point_map=False):
        # Single GPU: cuda:0; multi-GPU: cuda:1 to leave cuda:0 for VLM
        self.device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
        self.image_resolution = image_resolution
        # Omega has no world point map; kept for call-site compatibility
        self.use_point_map = use_point_map

        if checkpoint is None:
            checkpoint = os.environ.get("VGGT_OMEGA_CHECKPOINT", DEFAULT_CHECKPOINT)
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(
                f"VGGT-Omega checkpoint not found: {checkpoint}. "
                "Download from https://huggingface.co/facebook/VGGT-Omega "
                "or set VGGT_OMEGA_CHECKPOINT."
            )

        self.model = VGGTOmega().to(self.device).eval()
        state_dict = torch.load(checkpoint, map_location="cpu")
        self.model.load_state_dict(state_dict)
        self.dtype = (
            torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        )

    def reconstruct(self, image_names):
        images = load_and_preprocess_images(
            image_names, image_resolution=self.image_resolution
        ).to(self.device)

        with torch.inference_mode():
            with torch.cuda.amp.autocast(dtype=self.dtype):
                pred_dict = self.model(images)

        pred_extrinsic, pred_intrinsic = encoding_to_camera(
            pred_dict["pose_enc"],
            pred_dict["images"].shape[-2:],
        )
        pred_dict["extrinsic"] = pred_extrinsic
        pred_dict["intrinsic"] = pred_intrinsic

        for key in list(pred_dict.keys()):
            if isinstance(pred_dict[key], torch.Tensor):
                pred_dict[key] = pred_dict[key].detach().float().cpu().numpy()
                if pred_dict[key].shape[0] == 1:
                    pred_dict[key] = pred_dict[key].squeeze(0)

        depth_map = pred_dict["depth"]  # (S, H, W, 1)
        depth_conf = pred_dict["depth_conf"]  # (S, H, W)
        extrinsics_cam = pred_dict["extrinsic"]  # (S, 3, 4)
        intrinsics_cam = pred_dict["intrinsic"]  # (S, 3, 3)

        world_points_depth = unproject_depth_map_to_point_map(
            depth_map, extrinsics_cam, intrinsics_cam
        )
        conf_depth = depth_conf

        # Omega has no point-map head; mirror depth path for API compatibility
        world_points_from_map = world_points_depth
        conf_from_map = conf_depth

        try:
            save_conf_pointcloud(
                world_points_depth.reshape(-1, 3),
                conf_depth.reshape(-1),
                out_path="conf_colored_depth.ply",
            )
            save_conf_pointcloud(
                world_points_from_map.reshape(-1, 3),
                conf_from_map.reshape(-1),
                out_path="conf_colored_pointmap.ply",
            )
        except Exception:
            pass

        result = dict(pred_dict)
        result.update(
            {
                "world_points_depth": world_points_depth,
                "conf_depth": conf_depth,
                "world_points_map": world_points_from_map,
                "conf_map": conf_from_map,
            }
        )
        return result

    def compute_uncertainty_3d(
        self, initial_dataset_dir, voxel_projector, r_min_m=0.3, r_max_m=5.0
    ):
        """
        Compute 3D voxel uncertainty from VGGT-Omega depth confidence.

        Returns:
            uncertainty_vol_3d: (N,) flattened voxel uncertainty
            voxel_positions: (N, 3) corresponding world coordinates
        """
        img_dir = os.path.join(initial_dataset_dir, "train", "images")
        if not os.path.exists(img_dir):
            img_dir = os.path.join(initial_dataset_dir, "images")

        image_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        assert len(image_paths) > 0, f"No images found in: {img_dir}"

        print(f"[VGGT-Omega-3D] loading {len(image_paths)} initial images...")
        result = self.reconstruct(image_names=image_paths)

        conf_stack = np.asarray(result["conf_depth"], np.float32)  # (S, H, W)
        cmin, cmax = conf_stack.min(), conf_stack.max()
        if cmax > cmin:
            conf_stack = (conf_stack - cmin) / (cmax - cmin)
        uncertainty_stack = 1.0 - conf_stack

        print(
            f"[VGGT-Omega-3D] 2D uncertainty: min={uncertainty_stack.min():.3f}, "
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
        print(f"[VGGT-Omega-3D] using transforms.json: {transforms_json}")

        return _project_conf_maps_to_voxels(
            conf_by_frame,
            transforms_json,
            voxel_projector,
            r_min_m,
            r_max_m,
            label="VGGT-Omega-3D",
        )

    def inference(self, image_names):
        result = self.reconstruct(image_names)
        images = result["images"]  # (S, 3, H, W)
        world_points = result["world_points_depth"]
        conf = result["conf_depth"]

        try:
            save_conf_pointcloud(
                world_points.reshape(-1, 3),
                conf.reshape(-1),
                out_path="conf_colored.ply",
            )
        except Exception:
            pass

        colors = images.transpose(0, 2, 3, 1)  # (S, H, W, 3)
        points = world_points.reshape(-1, 3)
        colors_flat = (colors.reshape(-1, 3) * 255).astype(np.uint8)
        conf_flat = conf.reshape(-1)

        init_conf_threshold = 0.5
        init_threshold_val = np.percentile(conf_flat, init_conf_threshold)
        init_conf_mask = (conf_flat >= init_threshold_val) & (conf_flat > 0.1)

        points = points[init_conf_mask]
        colors = colors_flat[init_conf_mask]

        if len(points) == 0 or len(colors) == 0:
            points = np.zeros((1024, 3), dtype=np.float32)
            colors = np.full((1024, 3), 128, dtype=np.uint8)

        return points, colors


if __name__ == "__main__":
    runner = VGGTOmega_runner()
    image_names = [
        "src/vggt-omega/examples/kitchen/images/00.png",
    ]
    # Requires a valid local checkpoint and example images.
    result = runner.reconstruct(image_names)
    print("keys:", sorted(result.keys()))
