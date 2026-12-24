"""Pure-rotation f-theta rig canonicalizer for foreign vision encoders.

Removes per-car camera mounting variation (wide yaw [-0.85, +1.38] deg, tele yaw [-3.88, +1.73] deg,
tele pitch [-8.21, +2.04] deg, principal-point offset, and the 208 px PAI-AV vs NuRec cy shift)
using each scene's own `available_camera` calibration — the exact same rig calibration that native
Springbok (`ModelView`) already uses before layer 0.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

# Canonical OpenCV camera (x right, y down, z forward) -> Rig (x forward, y left, z up)
R_RIG_FROM_CANON0 = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

# Measured calibration presets (verified against 898 PAI-AV clips & 40 AlpaSim dev_60_rem USDZs):
#   - "yaw":  Aligns (yaw, pitch, roll, cx) to PAI-AV mean (-0.398 deg, -0.341 deg, 0, 0.500),
#             preserving NuRec wide cy=0.696 (zero bottom border crop).
#   - "yaw0": Exact 0.0 deg rig yaw, -0.341 deg pitch, 0 roll, cx=0.500, preserving NuRec wide cy.
#   - "pai":  Full alignment to PAI-AV mean (including wide cy=0.5035, removing the 208 px horizon shift).
#   - "zero": Exact rig-aligned canonical frame (0 deg yaw, 0 deg pitch, 0 deg roll, cx=0.5, cy=0.5).
CANON_PRESETS: dict[str, dict[str, tuple[float, float, float, float | None]]] = {
    # mode -> {cam_kind: (yaw_deg, pitch_deg, cx_norm, cy_norm_or_None_keep_actual)}
    "yaw": {
        "wide": (-0.3983, -0.3409, 0.5000, None),
        "tele": (0.0000, -0.3409, 0.5000, 0.5000),
    },
    "yaw0": {
        "wide": (0.0000, -0.3409, 0.5000, None),
        "tele": (0.0000, -0.3409, 0.5000, 0.5000),
    },
    "pai": {
        "wide": (-0.3983, -0.3409, 0.5000, 0.5035),
        "tele": (0.0000, -0.3409, 0.5000, 0.5000),
    },
    "zero": {
        "wide": (0.0000, 0.0000, 0.5000, 0.5000),
        "tele": (0.0000, 0.0000, 0.5000, 0.5000),
    },
}


def rot_rig_target(yaw_deg: float, pitch_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Build `R_rig_from_canon` for a camera with optical axis at `(yaw_deg, pitch_deg, roll_deg)` in rig frame.

    Sign convention (ISO 8855 rig: +x fwd, +y left, +z up):
      - `+yaw_deg` turns optical axis LEFT (`atan2(fwd_y, fwd_x) == yaw_rad`)
      - `+pitch_deg` tilts optical axis UP (`asin(fwd_z) == pitch_rad`)
      - `+roll_deg` rotates clockwise looking forward
    """
    y = math.radians(yaw_deg)
    p = math.radians(pitch_deg)
    r = math.radians(roll_deg)
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return Rz @ Ry @ Rx @ R_RIG_FROM_CANON0


def build_ftheta_canon_maps(
    R_rig_from_cam: np.ndarray,
    poly_angle_to_px: np.ndarray,
    linear_2x2: np.ndarray,
    pp_actual: np.ndarray,
    max_angle: float,
    image_hw: tuple[int, int],
    *,
    target_yaw_deg: float,
    target_pitch_deg: float,
    target_cx_norm: float = 0.5,
    target_cy_norm: float | None = None,
    out_hw: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact pure-rotation f-theta remap tables `(map_x, map_y, inside_frac)`.

    When `(target_yaw, target_pitch, target_cx, target_cy)` equals the actual camera pose and
    principal point, this reduces to the exact identity remap (`max |map - grid| < 1e-4` px).
    """
    H_in, W_in = int(image_hw[0]), int(image_hw[1])
    H_out, W_out = (H_in, W_in) if out_hw is None else (int(out_hw[0]), int(out_hw[1]))

    # Scale output grid coordinates into the input image's pixel coordinate frame
    u_out = (np.arange(W_out, dtype=np.float64) + 0.5) * (W_in / float(W_out)) - 0.5
    v_out = (np.arange(H_out, dtype=np.float64) + 0.5) * (H_in / float(H_out)) - 0.5
    uu, vv = np.meshgrid(u_out, v_out)

    pp_tgt = np.array(
        [
            float(target_cx_norm) * W_in,
            float(pp_actual[1]) if target_cy_norm is None else float(target_cy_norm) * H_in,
        ],
        dtype=np.float64,
    )
    # Invert f-theta monotonic radius(theta) via dense 2048-pt LUT (accurate to < 1e-6 rad)
    theta_lut = np.linspace(0.0, float(max_angle), 2048, dtype=np.float64)
    r_lut = np.polynomial.polynomial.polyval(theta_lut, poly_angle_to_px)
    r_lut = np.maximum.accumulate(r_lut)

    inv_lin_T = np.linalg.inv(linear_2x2).T
    dpx = np.stack([uu - pp_tgt[0], vv - pp_tgt[1]], axis=-1) @ inv_lin_T
    r = np.linalg.norm(dpx, axis=-1)
    theta = np.interp(r, r_lut, theta_lut)
    sin_t = np.sin(theta)
    cos_t = np.cos(theta)
    unit_xy = np.divide(dpx, r[..., None], out=np.zeros_like(dpx), where=r[..., None] > 1e-12)
    rays_canon = np.concatenate([unit_xy * sin_t[..., None], cos_t[..., None]], axis=-1)  # [H, W, 3]

    R_rig_canon = rot_rig_target(target_yaw_deg, target_pitch_deg, 0.0)
    R_cam_from_canon = R_rig_from_cam.T @ R_rig_canon
    rays_cam = rays_canon @ R_cam_from_canon.T

    xy, z = rays_cam[..., :2], rays_cam[..., 2]
    rho = np.linalg.norm(xy, axis=-1)
    theta_c = np.arctan2(rho, z)
    rad_c = np.polynomial.polynomial.polyval(theta_c, poly_angle_to_px)
    sc = np.divide(rad_c, rho, out=np.zeros_like(rho), where=rho > 1e-12)
    px = (xy * sc[..., None]) @ linear_2x2.T + pp_actual
    valid = (z > 0.0) & (theta_c <= float(max_angle) + 1e-6)
    inside = valid & (px[..., 0] >= 0.0) & (px[..., 0] <= W_in - 1.0) & (px[..., 1] >= 0.0) & (px[..., 1] <= H_in - 1.0)
    px[~valid] = -1.0
    return px[..., 0].astype(np.float32), px[..., 1].astype(np.float32), float(inside.mean())


class RigFthetaCanonicalizer:
    """Cached per-camera pure-rotation f-theta canonicalizer for live AlpaSim cameras."""

    def __init__(self, available_camera: Any, image_hw: tuple[int, int], *, cam_kind: str, mode: str) -> None:
        from openpilot_driver.views import Ftheta, rig_from_camera

        assert mode in CANON_PRESETS, f"Unknown rig canon mode={mode!r}; valid={sorted(CANON_PRESETS)}"
        assert cam_kind in ("wide", "tele")
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.mode = mode
        self.cam_kind = cam_kind
        R_rig_cam, _ = rig_from_camera(available_camera)
        ft = Ftheta(available_camera.intrinsics, self.image_hw)
        yaw_t, pit_t, cx_t, cy_t = CANON_PRESETS[mode][cam_kind]
        self.map_x, self.map_y, self.real_frac = build_ftheta_canon_maps(
            R_rig_cam,
            ft.poly,
            ft.linear,
            ft.pp,
            ft.max_angle,
            self.image_hw,
            target_yaw_deg=yaw_t,
            target_pitch_deg=pit_t,
            target_cx_norm=cx_t,
            target_cy_norm=cy_t,
        )

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        return cv2.remap(bgr, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
