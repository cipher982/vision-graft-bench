"""Zero-simulator counterfactual Yaw-Twins geometric camera projection for real PAI-AV video.

Generates physically exact pure-rotation (`ego_yaw_left_deg`) and optional road-plane lateral
translation (`ego_lat_left_m`) virtual ModelView projections directly from PAI-AV 120-deg wide
f-theta camera video, bit-identical to `openpilot_driver.views.ModelView` at `(0, 0)`:

  - Coordinate frames:
      * Calibrated (`calib`): x forward, y right, z down.
      * Rig (`rig`):          x forward, y left,  z up (`RIG_FROM_CALIB = diag(1, -1, -1)`).
      * Camera (`cam`):       OpenCV x right, y down, z forward.
  - Sign convention (ISO +left, matching `homotopy_driver.py::KickPulse`):
      * `ego_yaw_left_deg > 0`: virtual ego car nose is yawed LEFT of the real car by `psi`.
        A ray in virtual calib transforms into real calib via `rot_from_euler([0, 0, -psi])`.
        The road ahead shifts RIGHT in the virtual camera, so a lane-keeping policy must
        counter-steer RIGHT (`lat_accel_iso < 0`, OpenPilot raw `action[0] > 0`).
      * `ego_lat_left_m > 0`: virtual ego car is translated LEFT of the real car by `d_L`.
        On the road plane `z_calib = +cam_height_m`, `r_real_y = r_rot_y - (d_L / h) * max(r_rot_z, 0)`.
        Exact on the entire road plane (`r_rot_z > 0`), C^0 continuous across the horizon (`r_rot_z = 0`),
        and distortion-free above the horizon (`r_rot_z <= 0`).
      * Pure yaw (`ego_lat_left_m == 0.0`) is 100% exact at ALL 3D depths (zero flat-ground assumption).
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

try:
    import op011 as op
    from openpilot_driver.views import MODEL_H, MODEL_W, RIG_FROM_CALIB, quat_to_rot
except ImportError:
    from pathlib import Path
    import sys

    _compat = Path(__file__).resolve().parents[2] / "third_party" / "openpilot_compat"
    for _sub in (_compat / "openpilot_model", _compat):
        if str(_sub) not in sys.path:
            sys.path.insert(0, str(_sub))
    import op011 as op
    from openpilot_driver.views import MODEL_H, MODEL_W, RIG_FROM_CALIB, quat_to_rot


class PaiFthetaModelView:
    """Bit-exact PAI-AV f-theta ModelView with optional virtual ego yaw and road-plane lateral offset."""

    def __init__(
        self,
        intr: dict[str, Any],
        extr: dict[str, Any],
        *,
        big: bool,
        image_hw: tuple[int, int],
        ego_yaw_left_deg: float = 0.0,
        ego_lat_left_m: float = 0.0,
    ) -> None:
        R_rig_cam = quat_to_rot(float(extr["qw"]), float(extr["qx"]), float(extr["qy"]), float(extr["qz"]))
        if (R_rig_cam @ np.array([0.0, 0.0, 1.0]))[0] < 0.5 and (R_rig_cam.T @ np.array([0.0, 0.0, 1.0]))[0] >= 0.5:
            R_rig_cam = R_rig_cam.T
        if float((R_rig_cam @ np.array([0.0, 0.0, 1.0]))[0]) <= 0.85:
            raise RuntimeError(f"Wide camera optical axis not forward: {R_rig_cam @ np.array([0.0, 0.0, 1.0])}")

        self.big = bool(big)
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.R_rig_cam = R_rig_cam
        self.cam_height_m = max(float(extr.get("z", 1.5)), 0.5)
        self.intr = intr
        self._K_model = op.sbigmodel_intrinsics if big else op.medmodel_intrinsics
        self._calib_from_model = op._calib_from(self._K_model)
        self._cam_from_calib = R_rig_cam.T @ RIG_FROM_CALIB

        h, w = self.image_hw
        self._sx = w / float(intr["width"])
        self._sy = h / float(intr["height"])
        self._poly = np.asarray([float(intr[f"fw_poly_{i}"]) for i in range(5)], dtype=np.float64) * self._sy
        self._pp = np.array([float(intr["cx"]) * self._sx, float(intr["cy"]) * self._sy], dtype=np.float64)
        self._aspect_scale = np.array([self._sx / self._sy, 1.0], dtype=np.float64)

        x, y = np.meshgrid(np.arange(MODEL_W, dtype=np.float64), np.arange(MODEL_H, dtype=np.float64))
        model_px = np.stack([x, y, np.ones_like(x)], axis=-1)
        self._base_rays_calib = model_px @ self._calib_from_model.T  # [256, 512, 3]

        self.ego_yaw_left_deg = float(ego_yaw_left_deg)
        self.ego_lat_left_m = float(ego_lat_left_m)
        self.map_x, self.map_y, self.real = self.build_maps(self.ego_yaw_left_deg, self.ego_lat_left_m)

    def build_maps(
        self,
        ego_yaw_left_deg: float = 0.0,
        ego_lat_left_m: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Compute `(map_x, map_y, real_frac)` for virtual ego pose offset `(ego_yaw_left_deg, ego_lat_left_m)`."""
        rays_calib = self._base_rays_calib
        if ego_yaw_left_deg != 0.0:
            # +ego_yaw_left_deg turns virtual car left (calib -y), mapping virtual rays via Rz(-psi)
            R_real_from_virt = op.rot_from_euler([0.0, 0.0, -math.radians(float(ego_yaw_left_deg))])
            rays_calib = rays_calib @ R_real_from_virt.T
        if ego_lat_left_m != 0.0:
            # Shift virtual camera +d_L left (calib -y) on ground plane z_calib = +cam_height_m;
            # clamp r_z >= 0 so sky/above-horizon rays stay continuous and distortion-free.
            rays_calib = rays_calib.copy()
            rz_road = np.maximum(rays_calib[..., 2], 0.0)
            rays_calib[..., 1] = rays_calib[..., 1] - (float(ego_lat_left_m) / self.cam_height_m) * rz_road

        rays_cam = rays_calib @ self._cam_from_calib.T
        xy, z = rays_cam[..., :2], rays_cam[..., 2]
        rho = np.linalg.norm(xy, axis=-1)
        theta = np.arctan2(rho, z)
        radius = np.polynomial.polynomial.polyval(theta, self._poly)
        scale = np.divide(radius, rho, out=np.zeros_like(rho), where=rho > 1e-12)
        px = (xy * scale[..., None]) * self._aspect_scale + self._pp
        h, w = self.image_hw
        valid = (z > 0.0) & (theta <= math.radians(110.0))
        inside = valid & (px[..., 0] >= 0) & (px[..., 0] <= w - 1) & (px[..., 1] >= 0) & (px[..., 1] <= h - 1)
        real_frac = float(inside.mean())
        px[~valid] = -1.0
        return px[..., 0].astype(np.float32), px[..., 1].astype(np.float32), real_frac

    def preview(
        self,
        bgr: np.ndarray,
        *,
        ego_yaw_left_deg: float | None = None,
        ego_lat_left_m: float | None = None,
    ) -> tuple[np.ndarray, float]:
        if ego_yaw_left_deg is None and ego_lat_left_m is None:
            return (
                cv2.remap(bgr, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                self.real,
            )
        y_deg = self.ego_yaw_left_deg if ego_yaw_left_deg is None else float(ego_yaw_left_deg)
        l_m = self.ego_lat_left_m if ego_lat_left_m is None else float(ego_lat_left_m)
        if y_deg == self.ego_yaw_left_deg and l_m == self.ego_lat_left_m:
            return (
                cv2.remap(bgr, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE),
                self.real,
            )
        mx, my, real_frac = self.build_maps(y_deg, l_m)
        return cv2.remap(bgr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), real_frac

    @staticmethod
    def preview_to_yuv_input(view_bgr: np.ndarray) -> np.ndarray:
        yuv = cv2.cvtColor(view_bgr, cv2.COLOR_BGR2YUV_I420)
        Y = yuv[:MODEL_H]
        U = yuv[MODEL_H : MODEL_H + MODEL_H // 4].reshape(MODEL_H // 2, MODEL_W // 2)
        V = yuv[MODEL_H + MODEL_H // 4 :].reshape(MODEL_H // 2, MODEL_W // 2)
        return np.stack([Y[0::2, 0::2], Y[1::2, 0::2], Y[0::2, 1::2], Y[1::2, 1::2], U, V])

    def __call__(
        self,
        bgr: np.ndarray,
        *,
        ego_yaw_left_deg: float | None = None,
        ego_lat_left_m: float | None = None,
    ) -> np.ndarray:
        view, _ = self.preview(bgr, ego_yaw_left_deg=ego_yaw_left_deg, ego_lat_left_m=ego_lat_left_m)
        return self.preview_to_yuv_input(view)


def make_kick_like_profile_10hz(
    n_ticks_10hz: int,
    *,
    t0: int = 30,
    dur: int = 8,
    peak_yaw_deg: float = 3.0,
    peak_lat_m: float = 0.0,
    sign: float = 1.0,
    hold_ticks: int = 6,
    return_ticks: int = 18,
    shape: str = "ramp_hold_return",
) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth 10 Hz `(yaw_left_deg[T], lat_left_m[T])` counterfactual perturbation curves."""
    yaw = np.zeros(n_ticks_10hz, dtype=np.float64)
    lat = np.zeros(n_ticks_10hz, dtype=np.float64)
    s = 1.0 if float(sign) >= 0.0 else -1.0

    if shape == "ramp_hold_return":
        for t in range(n_ticks_10hz):
            if t < t0:
                u = 0.0
            elif t < t0 + dur:
                # Smooth cosine ease-in over kick duration [t0, t0+dur)
                p = (t - t0 + 1) / float(max(dur, 1))
                u = 0.5 * (1.0 - math.cos(math.pi * p))
            elif t < t0 + dur + hold_ticks:
                u = 1.0
            elif t < t0 + dur + hold_ticks + return_ticks:
                p = (t - (t0 + dur + hold_ticks) + 1) / float(max(return_ticks, 1))
                u = 0.5 * (1.0 + math.cos(math.pi * p))
            else:
                u = 0.0
            yaw[t] = s * peak_yaw_deg * u
            # Lateral displacement lags yaw slightly like a real vehicle integrating heading error
            lat[t] = s * peak_lat_m * (u ** 1.3)
    elif shape == "kinematic_pulse":
        # Exact integration of a lateral-acceleration pulse:
        # yaw_rate(t) rises during [t0, t0+dur), then integrates cleanly back to exact 0.0 yaw!
        yr = np.zeros(n_ticks_10hz, dtype=np.float64)
        for t in range(n_ticks_10hz):
            if t0 <= t < t0 + dur:
                yr[t] = 1.0
        pos_area = float(np.sum(yr))
        if pos_area > 0.0 and return_ticks > 0:
            ret_slice = np.zeros(n_ticks_10hz, dtype=np.float64)
            for t in range(t0 + dur, min(n_ticks_10hz, t0 + dur + return_ticks)):
                p = (t - (t0 + dur) + 0.5) / float(max(return_ticks, 1))
                ret_slice[t] = math.sin(math.pi * p)
            ret_area = float(np.sum(ret_slice))
            if ret_area > 0.0:
                yr -= ret_slice * (pos_area / ret_area)
        raw_yaw = np.cumsum(yr) * 0.1
        raw_yaw = np.where(np.abs(raw_yaw) < 1e-12, 0.0, raw_yaw)
        mx = float(np.max(np.abs(raw_yaw))) + 1e-8
        yaw = s * peak_yaw_deg * (raw_yaw / mx)
        raw_lat = np.cumsum(np.maximum(yaw * s, 0.0)) * 0.1
        ml = float(np.max(np.abs(raw_lat))) + 1e-8
        if peak_lat_m != 0.0:
            lat = s * peak_lat_m * (raw_lat / ml)
    elif shape == "half_sine":
        span = max(dur + hold_ticks + return_ticks, 4)
        for t in range(n_ticks_10hz):
            if t0 <= t < t0 + span:
                p = (t - t0 + 1) / float(span)
                u = math.sin(math.pi * p)
                yaw[t] = s * peak_yaw_deg * u
                lat[t] = s * peak_lat_m * (u ** 1.3)
    else:
        raise ValueError(f"Unknown profile shape={shape!r}")
    return yaw, lat


def sample_random_yaw_twin_profile_10hz(
    n_ticks_10hz: int,
    rng: np.random.Generator,
    *,
    max_yaw_deg: float = 5.5,
    max_lat_m: float = 0.0,
    n_events: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Sample randomized multi-event smooth Yaw-Twin trajectory across a 20 s (200-tick) real clip.

    Covers diverse onset times, durations (0.4-1.8 s), waveforms, signs, and magnitudes so the bridge
    learns general visual heading-error feedback rather than memorizing t0=30 or dur=8!
    """
    yaw = np.zeros(n_ticks_10hz, dtype=np.float64)
    lat = np.zeros(n_ticks_10hz, dtype=np.float64)
    events: list[dict[str, Any]] = []
    if n_ticks_10hz < 50:
        return yaw, lat, events

    # Place 1-2 well-separated perturbations inside [20 .. n_ticks-28]
    seg_len = (n_ticks_10hz - 44) // max(n_events, 1)
    shapes = ("ramp_hold_return", "kinematic_pulse", "half_sine")
    for ei in range(n_events):
        lo = 20 + ei * seg_len
        hi = min(n_ticks_10hz - 30, lo + max(seg_len - 26, 6))
        if hi <= lo:
            continue
        t0 = int(rng.integers(lo, hi + 1))
        dur = int(rng.integers(4, 17))  # 0.4s .. 1.6s
        hold = int(rng.integers(0, 11))  # 0.0s .. 1.0s
        ret = int(rng.integers(8, 22))   # 0.8s .. 2.1s
        peak_yaw = float(rng.uniform(0.7, max_yaw_deg))
        peak_lat = float(rng.uniform(0.0, max_lat_m)) if max_lat_m > 0.0 else 0.0
        sign = 1.0 if float(rng.random()) < 0.5 else -1.0
        shape = str(shapes[int(rng.integers(0, len(shapes)))])
        y_e, l_e = make_kick_like_profile_10hz(
            n_ticks_10hz,
            t0=t0,
            dur=dur,
            peak_yaw_deg=peak_yaw,
            peak_lat_m=peak_lat,
            sign=sign,
            hold_ticks=hold,
            return_ticks=ret,
            shape=shape,
        )
        yaw += y_e
        lat += l_e
        events.append(
            {
                "t0": t0,
                "dur": dur,
                "hold": hold,
                "ret": ret,
                "peak_yaw_deg": round(peak_yaw, 3),
                "peak_lat_m": round(peak_lat, 3),
                "sign": sign,
                "shape": shape,
            }
        )
    # Strictly enforce configured preregistered yaw and lateral bounds on the composite trajectory
    yaw = np.clip(yaw, -abs(float(max_yaw_deg)), abs(float(max_yaw_deg)))
    lat = np.clip(lat, -abs(float(max_lat_m)), abs(float(max_lat_m)))
    return yaw, lat, events
