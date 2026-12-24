"""Shared camera view & human kinematic target helpers for `vision_bridge_bench`.

Used identically by BOTH offline extraction (`extract_ext_vision.py`) and online closed-loop
AlpaSim evaluation (`eval_alpasim_bridge.py`) so train/test preprocessing never diverges.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def make_two_views_chw(bgr: np.ndarray, wh: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Build normalized `[3, H, W]` float32 (wide, 2x center-horizon crop) from `camera_front_wide_120fov`.

    Uses ONLY `camera_front_wide_120fov` so it matches AlpaSim `g55.yaml` (`1900x1080` wide render)
    1:1 in closed-loop simulation without requiring multi-camera 3DGS rendering.
    """
    h, w = bgr.shape[:2]
    crop = bgr[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]

    out = []
    for img in (bgr, crop):
        rgb = cv2.cvtColor(cv2.resize(img, wh, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
        out.append(chw)
    return out[0], out[1]


def pool_tokens_4x8(feat_bchw: torch.Tensor) -> torch.Tensor:
    """Pool spatial feature map `[B, C, H, W]` to `[B, 32, C]` (4x8 spatial grid matching OpenPilot)."""
    pooled = torch.nn.functional.adaptive_avg_pool2d(feat_bchw.float(), (4, 8))
    return pooled.flatten(2).transpose(1, 2).contiguous()  # [B, 32, C]


def compute_nurec_gt_action(
    deltas_xyz: np.ndarray,
    dt: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact human expert `(gt_action_op [T, 2], gt_speed [T], gt_valid [T])` in Springbok units.

    Verified against 1,388 NuRec frames (`corr(act0, gt_lat)=-0.9620`, `corr(act1, gt_lon)=+0.9022`):
      - `gt_action_op[:, 0]` = lateral acceleration (`-v * yaw_rate`, right-positive in `m/s^2`, matching `action[0]`)
      - `gt_action_op[:, 1]` = longitudinal acceleration (`dv/dt`, forward-positive in `m/s^2`, matching `action[1]`)
    """
    dx = deltas_xyz[:, 0].astype(np.float64)
    dy = deltas_xyz[:, 1].astype(np.float64)
    dyaw = deltas_xyz[:, 2].astype(np.float64)
    speed = np.hypot(dx, dy) / dt
    yaw_rate = dyaw / dt

    T = len(speed)
    if T >= 3:
        lon_acc = np.gradient(speed, dt)
    elif T == 2:
        lon_acc = np.full(2, (speed[1] - speed[0]) / dt, dtype=np.float64)
    else:
        lon_acc = np.zeros(T, dtype=np.float64)

    # Springbok action[0] = -kappa * v^2 = -v * yaw_rate (right-positive!)
    lat_acc_op = -(speed * yaw_rate)

    # Clip physical outlier spikes from any missing/jumped frame and mark valid mask
    valid = np.ones(T, dtype=bool)
    if T >= 2:
        valid[0] = False
        valid[-1] = False
    valid &= (np.abs(lon_acc) < 8.0) & (np.abs(lat_acc_op) < 8.0) & np.isfinite(lon_acc) & np.isfinite(lat_acc_op)

    gt_action = np.stack(
        [np.clip(lat_acc_op, -6.0, 6.0), np.clip(lon_acc, -6.0, 6.0)],
        axis=-1,
    ).astype(np.float32)
    return gt_action, speed.astype(np.float32), valid
