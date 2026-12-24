"""AlpaSim camera -> openpilot model views (`img`, `big_img`), as one remap per camera.

openpilot's model sees two 512x256 views of the road in its *calibrated frame* (x forward,
y right, z down, level with the road and pointed along the car): `img` through
`medmodel_intrinsics` (f 910 px, ~31 deg wide) and `big_img` through `sbigmodel_intrinsics`
(f 455 px, ~59 deg wide). On a comma device the warp is camera pixel <- model pixel for a
pinhole camera rotated by the mount calibration (op011.get_warp_matrix).

Here the source is an AlpaSim f-theta camera with a known pose in the rig (x forward, y left,
z up, on the ground). The calibrated frame is taken as the rig's axes at the camera's position,
so each model pixel becomes a ray: model pixel -> calibrated ray -> rig ray -> camera ray
(OpenCV axes: x right, y down, z forward) -> f-theta pixel. No translation is applied: the
view is rendered from the real camera position.

The f-theta projection and the intrinsics scaling to the delivered JPEG size follow
NVlabs/alpasim e2e_challenge/sample_submission_vavam/vavam_challenge/rectification.py
(Apache-2.0, Copyright (c) 2025-2026 NVIDIA Corporation).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

import op011 as op

MODEL_W, MODEL_H = op.MEDMODEL_INPUT_SIZE  # 512 x 256

# calibrated (fwd, right, down) -> rig (fwd, left, up)
RIG_FROM_CALIB = np.diag([1.0, -1.0, -1.0])


def quat_to_rot(w: float, x: float, y: float, z: float) -> np.ndarray:
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def rig_from_camera(available_camera) -> tuple[np.ndarray, np.ndarray]:
    """Rotation taking camera-frame (OpenCV) vectors into the rig, and the camera's position.

    The proto field is called rig_to_camera and documented as the camera's pose in the rig.
    A forward-looking camera's optical axis (+z) must land near rig +x; if it does not, the
    quaternion is the other direction and is inverted."""
    p = available_camera.rig_to_camera
    R = quat_to_rot(p.quat.w, p.quat.x, p.quat.y, p.quat.z)
    if (R @ [0.0, 0.0, 1.0])[0] < 0.5 and (R.T @ [0.0, 0.0, 1.0])[0] >= 0.5:
        R = R.T
    return R, np.array([p.vec.x, p.vec.y, p.vec.z])


class Ftheta:
    """f-theta projection (angle -> pixel-distance polynomial plus linear CDE), scaled to an image."""

    def __init__(self, spec, image_hw: tuple[int, int]):
        f = spec.ftheta_param
        sx = image_hw[1] / spec.resolution_w
        sy = image_hw[0] / spec.resolution_h
        self.poly = np.asarray(f.angle_to_pixeldist_poly, np.float64) * sy
        if f.HasField("linear_cde"):
            c, d, e = f.linear_cde.linear_c, f.linear_cde.linear_d, f.linear_cde.linear_e
        else:
            c, d, e = 1.0, 0.0, 0.0
        r = sx / sy
        self.linear = np.array([[c * r, d * r], [e, 1.0]])
        self.pp = np.array([f.principal_point_x * sx, f.principal_point_y * sy])
        self.max_angle = f.max_angle
        if self.poly.size == 0:
            raise ValueError("f-theta camera without an angle_to_pixeldist polynomial")

    def project(self, rays: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """rays (..., 3) in camera axes -> pixels (..., 2), valid mask."""
        xy, z = rays[..., :2], rays[..., 2]
        rho = np.linalg.norm(xy, axis=-1)
        theta = np.arctan2(rho, z)
        radius = np.polynomial.polynomial.polyval(theta, self.poly)
        scale = np.divide(radius, rho, out=np.zeros_like(rho), where=rho > 1e-12)
        px = (xy * scale[..., None]) @ self.linear.T + self.pp
        valid = (z > 0) & (theta <= self.max_angle + 1e-6)
        return px, valid


def camera_model(spec, image_hw):
    kind = spec.WhichOneof("camera_param")
    if kind == "ftheta_param":
        return Ftheta(spec, image_hw)
    if kind == "opencv_pinhole_param":
        return Pinhole(spec, image_hw)
    raise ValueError(f"unsupported camera model {kind}")


class Pinhole:
    """OpenCV pinhole (radial k1..k6 rational, tangential), for the nuPlan track's cameras."""

    def __init__(self, spec, image_hw):
        p = spec.opencv_pinhole_param
        sx = image_hw[1] / spec.resolution_w
        sy = image_hw[0] / spec.resolution_h
        self.K = np.array([[p.focal_length_x * sx, 0, p.principal_point_x * sx],
                           [0, p.focal_length_y * sy, p.principal_point_y * sy], [0, 0, 1.0]])
        dist = np.zeros(14)
        for i, v in enumerate(list(p.radial_coeffs)[:6]):
            dist[[0, 1, 4, 5, 6, 7][i]] = v
        for i, v in enumerate(list(p.tangential_coeffs)[:2]):
            dist[2 + i] = v
        for i, v in enumerate(list(p.thin_prism_coeffs)[:4]):
            dist[8 + i] = v
        self.dist = dist

    def project(self, rays):
        flat = rays.reshape(-1, 3)
        valid = flat[:, 2] > 1e-6
        pts = np.where(valid[:, None], flat, [0.0, 0.0, 1.0])
        px, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)
        return px.reshape(rays.shape[:-1] + (2,)), valid.reshape(rays.shape[:-1])


class ModelView:
    """Remap tables from one camera image to one openpilot model view (big or not)."""

    def __init__(self, available_camera, image_hw: tuple[int, int], big: bool,
                 pitch_down_deg: float = 0.0):
        R_rig_cam, self.cam_pos = rig_from_camera(available_camera)
        K_model = op.sbigmodel_intrinsics if big else op.medmodel_intrinsics
        calib_from_model = op._calib_from(K_model)
        # Optional extra calibration pitch (positive tilts the virtual camera down).
        calib_rot = op.rot_from_euler([0.0, math.radians(pitch_down_deg), 0.0]) if pitch_down_deg else np.eye(3)
        x, y = np.meshgrid(np.arange(MODEL_W, dtype=np.float64), np.arange(MODEL_H, dtype=np.float64))
        model_px = np.stack([x, y, np.ones_like(x)], -1)
        rays_calib = model_px @ (calib_rot @ calib_from_model).T
        rays_cam = rays_calib @ (R_rig_cam.T @ RIG_FROM_CALIB).T
        px, valid = camera_model(available_camera.intrinsics, image_hw).project(rays_cam)
        h, w = image_hw
        inside = valid & (px[..., 0] >= 0) & (px[..., 0] <= w - 1) & (px[..., 1] >= 0) & (px[..., 1] <= h - 1)
        self.real = float(inside.mean())
        px[~valid] = -1
        self.map_x = px[..., 0].astype(np.float32)
        self.map_y = px[..., 1].astype(np.float32)
        self.image_hw = image_hw

    def __call__(self, bgr: np.ndarray) -> np.ndarray:
        """BGR image -> (6, 128, 256) uint8, openpilot's packed YUV420 model input."""
        view = cv2.remap(bgr, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        yuv = cv2.cvtColor(view, cv2.COLOR_BGR2YUV_I420)
        Y = yuv[:MODEL_H]
        U = yuv[MODEL_H:MODEL_H + MODEL_H // 4].reshape(MODEL_H // 2, MODEL_W // 2)
        V = yuv[MODEL_H + MODEL_H // 4:].reshape(MODEL_H // 2, MODEL_W // 2)
        return np.stack([Y[0::2, 0::2], Y[1::2, 0::2], Y[0::2, 1::2], Y[1::2, 1::2], U, V])

    def preview(self, bgr: np.ndarray) -> np.ndarray:
        return cv2.remap(bgr, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
