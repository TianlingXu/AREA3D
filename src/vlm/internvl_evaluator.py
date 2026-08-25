import os
import re
import glob
import json
from pathlib import Path

import numpy as np
import torch
import cv2
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from PIL import Image
from transformers import AutoTokenizer, AutoModel

from vlm.vlm_utils import _var_to_uncertainty_map
from utils.voxel_projector import _project_conf_maps_to_voxels




class InternVLEvaluator:
    """InternVL2.5 wrapper for semantic uncertainty estimation."""

    def __init__(self, model_name: str = "OpenGVLab/InternVL2_5-8B"):
        print(f"[VLM] loading InternVL2.5: {model_name}...")
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, use_fast=False
        )
        self.model = AutoModel.from_pretrained(
            model_name, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True
        ).eval()
        if torch.cuda.is_available():
            self.model = self.model.cuda()

        self._dtype = next(self.model.parameters()).dtype
        self.preprocess_image = self._build_preprocess()

        prompt_file = os.path.join(os.path.dirname(__file__), "vlm_prompts", "hybrid_uncertainty.txt")
        assert os.path.exists(prompt_file), f"prompt_file not found: {prompt_file}"
        self._prompt = open(prompt_file).read().strip()

        print(f"[VLM] loaded, dtype={self._dtype}, device={self.device}")

    def compute_uncertainty(
        self,
        initial_dataset_dir: str,
        use_vlm_chat: bool = True,
        max_images: int = None,
    ) -> np.ndarray:
        """Compute hybrid VLM uncertainty: vision feature variance x (1 + chat spatial weights).

        Returns:
            (H, W) float32 mean uncertainty map
        """
        img_dir = os.path.join(initial_dataset_dir, "train", "images")
        if not os.path.exists(img_dir):
            img_dir = os.path.join(initial_dataset_dir, "images")
        image_paths = sorted(glob.glob(os.path.join(img_dir, "*.png")))
        assert image_paths, f"No images found in: {img_dir}"
        if max_images:
            image_paths = image_paths[:max_images]
        print(f"[VLM] {len(image_paths)} images | vlm_chat={use_vlm_chat}")

        images = [Image.open(p).convert("RGB") for p in image_paths]
        pixel_values = [self.preprocess_image(img).to(self.device) for img in images]

        print("[VLM] pre-extracting vision features...")
        features = [self._extract_features(pv) for pv in pixel_values]

        uncertainty_maps = []
        for idx, (img_path, image, pv, feat) in enumerate(
                zip(image_paths, images, pixel_values, features)):
            W, H = image.size
            print(f"[VLM] {idx + 1}/{len(image_paths)}: {os.path.basename(img_path)}")

            spatial_weights = np.zeros((H, W), dtype=np.float32)
            if use_vlm_chat:
                try:
                    response = self.model.chat(
                        self.tokenizer, pv, f"<image>\n{self._prompt}",
                        dict(max_new_tokens=600, do_sample=False, temperature=0.0),
                    )
                    regions = self._parse_regions(response)
                    spatial_weights = self._make_spatial_weight_map(regions, (H, W))
                except Exception as e:
                    print(f"[VLM] chat failed: {e}; using uniform spatial weights")

            var_1d = torch.var(feat.to(self.device), dim=-1).mean(dim=0).flatten()
            feature_uncertainty = _var_to_uncertainty_map(var_1d, (H, W))

            fused = feature_uncertainty * (1.0 + spatial_weights)
            fmax, fmin = fused.max(), fused.min()
            if fmax > fmin:
                fused = (fused - fmin) / (fmax - fmin)
            uncertainty_maps.append(fused)

        result = np.mean(uncertainty_maps, axis=0).astype(np.float32)
        print(
            f"[VLM] mean uncertainty: min={result.min():.3f} "
            f"max={result.max():.3f} mean={result.mean():.3f}"
        )
        return result

    def compute_uncertainty_3d(self, initial_dataset_dir: str, voxel_projector,
                               use_vlm_chat: bool = True, max_images: int = None,
                               r_min_m: float = 0.3, r_max_m: float = 5.0):
        """Project VLM 2D uncertainty to 3D voxels in one step.

        Returns:
            uncertainty_vol_3d: flattened voxel uncertainty (N,)
            voxel_positions: corresponding world coordinates (N, 3)
        """
        uncertainty_map_2d = self.compute_uncertainty(
            initial_dataset_dir,
            use_vlm_chat=use_vlm_chat,
            max_images=max_images,
        )

        img_dir = os.path.join(initial_dataset_dir, "train", "images")
        if not os.path.exists(img_dir):
            img_dir = os.path.join(initial_dataset_dir, "images")
        transforms_json = self._find_transforms_json(initial_dataset_dir, img_dir)
        print(f"[VLM-3D] using transforms.json: {transforms_json}")

        with open(transforms_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        H, W = int(meta["h"]), int(meta["w"])

        if uncertainty_map_2d.shape != (H, W):
            print(f"[VLM-3D] resize uncertainty map: {uncertainty_map_2d.shape} -> ({H}, {W})")
            uncertainty_map_2d = cv2.resize(uncertainty_map_2d, (W, H), interpolation=cv2.INTER_LINEAR)

        # Scene-level average map: broadcast the same map to every frame
        conf_by_frame = {
            Path(fr["file_path"]).name: uncertainty_map_2d
            for fr in meta.get("frames", [])
        }
        print(f"[VLM-3D] broadcasting uncertainty map to {len(conf_by_frame)} frames")

        return _project_conf_maps_to_voxels(
            conf_by_frame, transforms_json, voxel_projector, r_min_m, r_max_m,
            label="VLM-3D"
        )

    def _build_preprocess(self):
        """Return preprocess_image(image, input_size, max_num) closure."""
        dtype = self._dtype

        def build_transform(input_size):
            MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
            return T.Compose([
                T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
                T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
                T.ToTensor(),
                T.Normalize(mean=MEAN, std=STD),
            ])

        def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
            best_diff, best_ratio = float("inf"), (1, 1)
            area = width * height
            for ratio in target_ratios:
                diff = abs(aspect_ratio - ratio[0] / ratio[1])
                if diff < best_diff:
                    best_diff, best_ratio = diff, ratio
                elif diff == best_diff and area > 0.5 * image_size ** 2 * ratio[0] * ratio[1]:
                    best_ratio = ratio
            return best_ratio

        def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
            W, H = image.size
            target_ratios = sorted(
                {(i, j) for n in range(min_num, max_num + 1)
                 for i in range(1, n + 1) for j in range(1, n + 1)
                 if min_num <= i * j <= max_num},
                key=lambda x: x[0] * x[1],
            )
            r = find_closest_aspect_ratio(W / H, target_ratios, W, H, image_size)
            tw, th = image_size * r[0], image_size * r[1]
            resized = image.resize((tw, th))
            tiles = []
            for i in range(r[0] * r[1]):
                col, row = i % r[0], i // r[0]
                box = (col * image_size, row * image_size,
                       (col + 1) * image_size, (row + 1) * image_size)
                tiles.append(resized.crop(box))
            if use_thumbnail and len(tiles) != 1:
                tiles.append(image.resize((image_size, image_size)))
            return tiles

        def preprocess_image(image, input_size=448, max_num=6):
            transform = build_transform(input_size)
            tiles = dynamic_preprocess(image, image_size=input_size,
                                       use_thumbnail=True, max_num=max_num)
            return torch.stack([transform(t) for t in tiles]).to(dtype=dtype)

        return preprocess_image

    def _extract_features(self, pixel_values):
        """Vision encoder forward pass; returns float32 CPU tensor (tiles, seq_len, dim)."""
        with torch.no_grad():
            out = self.model.vision_model(pixel_values)
            feat = (out.last_hidden_state if hasattr(out, "last_hidden_state")
                    else out[0] if isinstance(out, tuple) else out)
        return feat.float().cpu()

    def _find_transforms_json(self, initial_dataset_dir: str, img_dir: str) -> str:
        """Locate transforms.json under the dataset directory."""
        train_dir = os.path.dirname(img_dir)
        path = os.path.join(train_dir, "transforms.json")
        if not os.path.exists(path):
            path = os.path.join(initial_dataset_dir, "transforms.json")
        assert os.path.exists(path), f"transforms.json not found: {path}"
        return path

    def _parse_regions(self, response_text: str) -> list:
        """Parse structured VLM output into a list of region dicts."""
        full = re.findall(
            r"REGION:\s*([^\|]+)\|\s*TYPE:\s*([^\|]+)\|\s*PRIORITY:\s*(\w+)"
            r"\s*\|\s*SIZE:\s*([^\|]+)\|\s*REASON:\s*([^\n]+)",
            response_text, re.IGNORECASE,
        )
        if full:
            regions = [{"location": a.strip().lower(), "type": b.strip().lower(),
                        "priority": c.strip().lower(), "size": d.strip().lower(),
                        "reason": e.strip()} for a, b, c, d, e in full]
        else:
            regions = [{"location": a.strip().lower(), "type": b.strip().lower(),
                        "priority": c.strip().lower(), "size": "medium", "reason": ""}
                       for a, b, c in re.findall(
                           r"REGION:\s*([^\|]+)\|\s*TYPE:\s*([^\|]+)\|\s*PRIORITY:\s*(\w+)",
                           response_text, re.IGNORECASE)]
        print(f"[VLM] parsed {len(regions)} uncertain regions")
        return regions

    def _make_spatial_weight_map(self, regions: list, size_hw: tuple) -> np.ndarray:
        """Convert region list to a normalized (H, W) spatial weight map."""
        H, W = size_hw
        weight_map = np.zeros((H, W), dtype=np.float32)

        hs = [0, int(H * 0.33), int(H * 0.67), H]
        ws = [0, int(W * 0.33), int(W * 0.5), int(W * 0.67), W]

        region_boxes = {
            "left-top":            (hs[0], ws[0], hs[1], ws[1]),
            "left-middle":         (hs[1], ws[0], hs[2], ws[1]),
            "left-bottom":         (hs[2], ws[0], hs[3], ws[1]),
            "center-left-top":     (hs[0], ws[1], hs[1], ws[2]),
            "center-left-middle":  (hs[1], ws[1], hs[2], ws[2]),
            "center-left-bottom":  (hs[2], ws[1], hs[3], ws[2]),
            "center-right-top":    (hs[0], ws[2], hs[1], ws[3]),
            "center-right-middle": (hs[1], ws[2], hs[2], ws[3]),
            "center-right-bottom": (hs[2], ws[2], hs[3], ws[3]),
            "right-top":           (hs[0], ws[3], hs[1], ws[4]),
            "right-middle":        (hs[1], ws[3], hs[2], ws[4]),
            "right-bottom":        (hs[2], ws[3], hs[3], ws[4]),
            "center-top":          (hs[0], ws[1], hs[1], ws[3]),
            "center-middle":       (hs[1], ws[1], hs[2], ws[3]),
            "center-bottom":       (hs[2], ws[1], hs[3], ws[3]),
            "left":                (0,     ws[0], H,     ws[1]),
            "center-left":         (0,     ws[1], H,     ws[2]),
            "center-right":        (0,     ws[2], H,     ws[3]),
            "right":               (0,     ws[3], H,     ws[4]),
            "top":                 (hs[0], 0,     hs[1], W),
            "middle":              (hs[1], 0,     hs[2], W),
            "bottom":              (hs[2], 0,     hs[3], W),
        }
        priority_weights = {"high": 3.0, "medium": 1.5, "low": 0.5}
        size_multipliers  = {"small": 0.8, "medium": 1.0, "large": 1.2}

        for region in regions:
            loc = region["location"].replace(" ", "-").strip()
            weight = (priority_weights.get(region.get("priority", "medium"), 1.0)
                      * size_multipliers.get(region.get("size", "medium"), 1.0))
            for box_name, (h1, w1, h2, w2) in region_boxes.items():
                if box_name == loc or (box_name in loc and len(box_name) > 3):
                    if region.get("size") == "large":
                        ph, pw = int((h2 - h1) * 0.1), int((w2 - w1) * 0.1)
                        weight_map[max(0, h1-ph):min(H, h2+ph),
                                   max(0, w1-pw):min(W, w2+pw)] += weight * 0.5
                    weight_map[h1:h2, w1:w2] += weight
                    break

        if weight_map.max() > 0:
            weight_map /= weight_map.max()
        return weight_map
