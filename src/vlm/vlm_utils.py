import numpy as np
import torch
import torch.nn.functional as F


def _var_to_uncertainty_map(var_1d, size_hw):
    """Map 1D feature variance to a normalized (H, W) uncertainty map (low variance = high uncertainty)."""
    H, W = size_hw
    n = var_1d.shape[0]
    h = max((i for i in range(1, int(np.sqrt(n)) + 1) if n % i == 0), default=1)
    w = n // h
    up = F.interpolate(
        var_1d.reshape(1, 1, h, w).float(),
        size=(H, W),
        mode="bilinear",
        align_corners=False,
    ).squeeze().cpu().numpy()
    vmin, vmax = up.min(), up.max()
    if vmax > vmin:
        up = (up - vmin) / (vmax - vmin)
    return 1.0 - up
