#!/usr/bin/env python
"""AlpaSim egodriver service running openpilot's driving model on the front cameras only.

`img` (openpilot's narrow road view) comes from OP_NARROW_CAMERA (default the 30 deg tele) and
`big_img` (the wide view) from OP_WIDE_CAMERA (default the 120 deg wide); when the session has
only one of them, both views come from it (cube/g55.yaml renders only the wide camera, whose
centre sampling matches `img`). Every 0.1 s frame advances the model; each Drive call returns
openpilot's action (OP_OUTPUT=action, the default) or its plan (OP_OUTPUT=plan) as a path in the
rollout's local frame, sampled every 0.1 s for OP_HORIZON_S seconds.

When `OP_ROUTE_DESIRE=1` (default `0`, preserving bit-exact existing mapless behavior),
`submit_route` waypoints are filtered through `CoarseMapPerturber` (`COARSE_MAP_MODE`,
`COARSE_MAP_SEED`) using live local ego poses and mapped into openpilot's `desire[8]` input
via `RouteDesireMapper` (`OP_DESIRE_LATERAL_MODE=turns_only|turns_and_lanes`, default
`turns_only`).

Built on the structure of NVlabs/alpasim's VAVAM sample driver (Apache-2.0).
"""
from __future__ import annotations

from collections import deque
from concurrent import futures
from dataclasses import dataclass, field
import hashlib
import logging
import math
import os
import signal
import threading
import time
from typing import Any

for _k, _v in {"XDG_CACHE_HOME": "/tmp/.cache", "CUDA_CACHE_PATH": "/tmp/nv",
               "OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1"}.items():
    os.environ.setdefault(_k, _v)

import cv2
import numpy as np

try:
    import grpc
    from alpasim_grpc import API_VERSION_MESSAGE
    from alpasim_grpc.v0 import common_pb2, egodriver_pb2, egodriver_pb2_grpc
except ImportError:  # Allows importing driver helpers in lightweight CPU pytest envs.
    grpc = None  # type: ignore[assignment]
    API_VERSION_MESSAGE = None  # type: ignore[assignment]
    common_pb2 = None  # type: ignore[assignment]
    egodriver_pb2 = None  # type: ignore[assignment]
    egodriver_pb2_grpc = None  # type: ignore[assignment]

try:
    from open_drivers.coarse_map_noise import CoarseMapConfig, CoarseMapPerturber
except ImportError:
    from ..open_drivers.coarse_map_noise import CoarseMapConfig, CoarseMapPerturber

from .policy import (
    DESIRE_NAMES,
    OpenpilotState,
    OrtBackend,
    RouteDesireMapper,
    VALID_DESIRE_LATERAL_MODES,
    action_in_rig,
    action_step,
    plan_in_rig,
)
from .views import ModelView

cv2.setNumThreads(2)
LOGGER = logging.getLogger("openpilot_alpasim_driver")

NARROW = os.environ.get("OP_NARROW_CAMERA", "camera_front_tele_30fov")
WIDE = os.environ.get("OP_WIDE_CAMERA", "camera_front_wide_120fov")
REDUCED_FLAGS = {1: cv2.IMREAD_COLOR, 2: cv2.IMREAD_REDUCED_COLOR_2, 4: cv2.IMREAD_REDUCED_COLOR_4,
                 8: cv2.IMREAD_REDUCED_COLOR_8}
OUTPUT = os.environ.get("OP_OUTPUT", "action")        # action | plan (the plan path oscillates: README)
HORIZON_S = float(os.environ.get("OP_HORIZON_S", "5.0"))
PITCH_DEG = float(os.environ.get("OP_PITCH_DOWN_DEG", "0.0"))
MAX_DECEL = float(os.environ.get("OP_MAX_DECEL", "6.0"))   # m/s^2, keeps the MPC's reference feasible
TEST_CURVATURE = os.environ.get("OP_TEST_CURVATURE")       # 1/m: drive a fixed arc, model ignored (sign test)


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_from_yaw(yaw: float) -> common_pb2.Quat:
    return common_pb2.Quat(w=math.cos(0.5 * yaw), x=0.0, y=0.0, z=math.sin(0.5 * yaw))


@dataclass
class Session:
    scene_id: str = ""
    cameras: dict = field(default_factory=dict)
    views: dict = field(default_factory=dict)
    frames: dict = field(default_factory=dict)         # logical_id -> (frame_end_us, model input)
    last_tick_us: int = -1
    model: OpenpilotState | None = None
    outs: dict | None = None
    pose: Any = None
    pose_by_ts: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    pose_ts_order: deque[int] = field(default_factory=lambda: deque(maxlen=64))
    pending_route: tuple[int, np.ndarray] | None = None
    route_rig_xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    noise_injector: CoarseMapPerturber | None = None
    desire_mapper: RouteDesireMapper | None = None
    speed: float = 0.0
    accel: float = 0.0                                   # modeld's smoothed action
    curvature: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)
    model_ms: list = field(default_factory=list)


_BASE_SERVICER = egodriver_pb2_grpc.EgodriverServiceServicer if egodriver_pb2_grpc is not None else object


class OpenpilotDriver(_BASE_SERVICER):  # type: ignore[misc]
    def __init__(
        self,
        backend: OrtBackend,
        *,
        route_desire: bool | None = None,
        lateral_mode: str | None = None,
        noise_config: CoarseMapConfig | None = None,
    ):
        self.backend = backend
        self.route_desire = (os.environ.get("OP_ROUTE_DESIRE", "0") == "1") if route_desire is None else bool(route_desire)
        self.lateral_mode = (
            os.environ.get("OP_DESIRE_LATERAL_MODE", "turns_only").strip().lower()
            if lateral_mode is None
            else str(lateral_mode).strip().lower()
        )
        if self.lateral_mode not in VALID_DESIRE_LATERAL_MODES:
            raise ValueError(
                f"OP_DESIRE_LATERAL_MODE must be one of {VALID_DESIRE_LATERAL_MODES}, got {self.lateral_mode!r}"
            )
        self.noise_config = noise_config if noise_config is not None else CoarseMapConfig.from_env()
        self.sessions: dict[str, Session] = {}
        self.lock = threading.Lock()
        self.infer_lock = threading.Lock()
        self.server = None

    def _session(self, uuid, context) -> Session:
        with self.lock:
            s = self.sessions.get(uuid)
        if s is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"unknown session {uuid}")
        return s

    @staticmethod
    def _record_pose_locked(s: Session, ts_us: int, x: float, y: float, yaw: float) -> None:
        if ts_us not in s.pose_by_ts:
            if len(s.pose_ts_order) == s.pose_ts_order.maxlen:
                s.pose_by_ts.pop(s.pose_ts_order[0], None)
            s.pose_ts_order.append(ts_us)
        s.pose_by_ts[ts_us] = (x, y, yaw)

    @staticmethod
    def _flush_pending_route_locked(s: Session, *, force_latest: bool = False) -> None:
        if s.pending_route is None or s.noise_injector is None:
            return
        ts_us, raw_pts = s.pending_route
        ego_pose_3: tuple[float, float, float] | None = s.pose_by_ts.get(ts_us)
        if ego_pose_3 is None:
            latest_ts = s.pose_ts_order[-1] if s.pose_ts_order else -1
            if force_latest or (ts_us > 0 and latest_ts >= ts_us):
                if s.pose is not None:
                    ego_pose_3 = (
                        float(s.pose.pose.vec.x),
                        float(s.pose.pose.vec.y),
                        yaw_from_quat(s.pose.pose.quat),
                    )
            else:
                return
        s.route_rig_xy = s.noise_injector.perturb(ts_us, raw_pts, ego_pose_local=ego_pose_3)
        s.pending_route = None

    def start_session(self, request, context):
        scene_id = str(getattr(getattr(request, "debug_info", None), "scene_id", "") or request.session_uuid)
        s = Session(
            scene_id=scene_id,
            model=OpenpilotState(self.backend, int(os.environ.get("OP_RUNS_PER_TICK", "1"))),
            noise_injector=CoarseMapPerturber(scene_id, self.noise_config) if self.route_desire else None,
            desire_mapper=RouteDesireMapper(lateral_mode=self.lateral_mode) if self.route_desire else None,
        )
        for cam in request.rollout_spec.vehicle.available_cameras:
            s.cameras[cam.logical_id] = cam
        missing = [c for c in (NARROW, WIDE) if c not in s.cameras]
        if missing:
            LOGGER.warning("session %s lacks %s; available %s", request.session_uuid, missing, list(s.cameras))
        with self.lock:
            self.sessions[request.session_uuid] = s
        if self.route_desire:
            LOGGER.info(
                "started session %s (scene=%s, route_desire=1, lateral_mode=%s, coarse_map=%s, seed=%d)",
                request.session_uuid,
                scene_id,
                self.lateral_mode,
                self.noise_config.mode,
                self.noise_config.seed,
            )
        else:
            LOGGER.info("started session %s", request.session_uuid)
        return common_pb2.SessionRequestStatus() if common_pb2 is not None else None

    def close_session(self, request, context):
        with self.lock:
            s = self.sessions.pop(request.session_uuid, None)
        if s is not None:
            if s.model_ms:
                ms = np.array(s.model_ms)
                LOGGER.info("closed session %s: %d ticks, model ms mean %.1f p99 %.1f max %.1f", request.session_uuid,
                            len(ms), ms.mean(), np.percentile(ms, 99), ms.max())
            if s.desire_mapper is not None:
                stats = s.desire_mapper.stats_summary()
                LOGGER.info(
                    "session %s (%s) desire stats: ticks=%d pulses=%s active_ticks=%s lateral_mode=%s coarse_map=%s",
                    request.session_uuid,
                    s.scene_id,
                    stats["total_ticks"],
                    stats["pulses"],
                    stats["active_ticks"],
                    stats["lateral_mode"],
                    self.noise_config.mode,
                )
        return common_pb2.Empty() if common_pb2 is not None else None

    def _camera_for(self, s: Session, logical_id: str) -> list[str]:
        """Which views this camera feeds: 'narrow', 'wide' or both (one-camera mode)."""
        roles = []
        if logical_id == NARROW or (NARROW not in s.cameras and logical_id == WIDE):
            roles.append("narrow")
        if logical_id == WIDE or (WIDE not in s.cameras and logical_id == NARROW):
            roles.append("wide")
        return roles

    def submit_image_observation(self, request, context):
        image = request.camera_image
        s = self._session(request.session_uuid, context)
        roles = self._camera_for(s, image.logical_id)
        if not roles:
            return common_pb2.Empty()
        reduce = decode_reduction(s.cameras[image.logical_id], roles, jpeg_width(image.image_bytes))
        bgr = cv2.imdecode(np.frombuffer(image.image_bytes, np.uint8), REDUCED_FLAGS[reduce])
        with s.lock:
            for role in roles:
                view = s.views.get(role)
                if view is None or view.image_hw != bgr.shape[:2]:
                    view = ModelView(s.cameras[image.logical_id], bgr.shape[:2], big=(role == "wide"),
                                     pitch_down_deg=PITCH_DEG)
                    s.views[role] = view
                    LOGGER.info("%s view from %s at %sx%s: %.0f%% real pixels", role, image.logical_id,
                                bgr.shape[1], bgr.shape[0], 100 * view.real)
                s.frames[role] = (int(image.frame_end_us), view(bgr))
        return common_pb2.Empty()

    def submit_egomotion_observation(self, request, context):
        s = self._session(request.session_uuid, context)
        if request.trajectory.poses:
            with s.lock:
                poses = request.trajectory.poses
                s.pose = poses[-1]
                if len(request.dynamic_states) == len(poses):
                    v = request.dynamic_states[-1].linear_velocity
                    s.speed = math.hypot(v.x, v.y)
                if self.route_desire:
                    for p in poses:
                        self._record_pose_locked(
                            s,
                            int(p.timestamp_us),
                            float(p.pose.vec.x),
                            float(p.pose.vec.y),
                            yaw_from_quat(p.pose.quat),
                        )
                    self._flush_pending_route_locked(s)
        return common_pb2.Empty() if common_pb2 is not None else None

    def submit_route(self, request, context):
        if not self.route_desire:
            return common_pb2.Empty() if common_pb2 is not None else None
        s = self._session(request.session_uuid, context)
        pts = (
            np.array([[float(w.x), float(w.y)] for w in request.route.waypoints], dtype=np.float64)
            if request.route.waypoints
            else np.zeros((0, 2), dtype=np.float64)
        )
        ts_us = int(getattr(request.route, "timestamp_us", 0) or 0)
        with s.lock:
            if ts_us <= 0 and s.frames:
                ts_us = max(item[0] for item in s.frames.values())
            s.pending_route = (ts_us, pts)
            self._flush_pending_route_locked(s)
        return common_pb2.Empty() if common_pb2 is not None else None

    def submit_recording_ground_truth(self, request, context):
        return common_pb2.Empty() if common_pb2 is not None else None

    def _maybe_tick(self, s: Session):
        desire_vec: np.ndarray | None = None
        transition: tuple[int, int] | None = None
        turn_ema = 0.0
        y40_ema = 0.0
        with s.lock:
            if "narrow" not in s.frames or "wide" not in s.frames:
                return
            t_us = max(s.frames["narrow"][0], s.frames["wide"][0])
            if t_us <= s.last_tick_us:
                return
            img, big = s.frames["narrow"][1], s.frames["wide"][1]
            s.last_tick_us = t_us
            if self.route_desire and s.desire_mapper is not None:
                self._flush_pending_route_locked(s, force_latest=True)
                desire_vec = s.desire_mapper.update(t_us, s.route_rig_xy)
                transition = s.desire_mapper.last_transition
                turn_ema = s.desire_mapper.turn_ema_deg
                y40_ema = s.desire_mapper.y40_ema_m
        if transition is not None:
            LOGGER.info(
                "session %s route_desire %s -> %s (t=%.2fs, turn_ema=%.1f deg, y40_ema=%.2f m)",
                s.scene_id,
                DESIRE_NAMES[transition[0]],
                DESIRE_NAMES[transition[1]],
                t_us * 1e-6,
                turn_ema,
                y40_ema,
            )
        with self.infer_lock:
            t0 = time.perf_counter()
            outs = s.model.tick(img, big, desire=desire_vec)
            s.model_ms.append((time.perf_counter() - t0) * 1e3)
        if outs is not None:
            with s.lock:
                s.outs = outs
                s.accel, s.curvature = action_step(outs, s.accel, s.curvature, s.speed)

    def drive(self, request, context):
        s = self._session(request.session_uuid, context)
        self._maybe_tick(s)
        with s.lock:
            pose, speed, outs, accel, curvature = s.pose, s.speed, s.outs, s.accel, s.curvature
        now = int(request.time_now_us)
        if pose is None:
            pose = common_pb2.PoseAtTime(timestamp_us=now, pose=common_pb2.Pose(
                vec=common_pb2.Vec3(), quat=common_pb2.Quat(w=1.0)))
        if TEST_CURVATURE is not None:
            t, xy, yaw = action_in_rig(0.0, float(TEST_CURVATURE), speed, HORIZON_S)
        elif outs is None:
            t = np.arange(0, HORIZON_S + 1e-9, 0.1)
            xy = np.stack([speed * t, np.zeros_like(t)], -1)
            yaw = np.zeros_like(t)
        elif OUTPUT == "action":
            t, xy, yaw = action_in_rig(accel, curvature, speed, HORIZON_S)
        else:
            tp, xyp, yawp = plan_in_rig(outs)
            t = np.arange(0, HORIZON_S + 1e-9, 0.1)
            xy = np.stack([np.interp(t, tp, xyp[:, 0]), np.interp(t, tp, xyp[:, 1])], -1)
            yaw = np.interp(t, tp, yawp)
            xy = limit_decel(t, xy, speed, MAX_DECEL)
        return egodriver_pb2.DriveResponse(trajectory=to_local(pose, now, t, xy, yaw))

    def get_version(self, request, context):
        vid = "openpilot-lebowski-frontcam"
        if self.route_desire:
            vid = f"{vid}:route_desire-{self.lateral_mode}:{self.noise_config.mode}"
        return common_pb2.VersionId(version_id=vid, git_hash=os.environ.get("OP_GIT", "local"),
                                    grpc_api_version=API_VERSION_MESSAGE)

    def shut_down(self, request, context):
        if self.server is not None:
            threading.Thread(target=lambda: (time.sleep(0.05), self.server.stop(grace=0.0)), daemon=True).start()
        return common_pb2.Empty()


def jpeg_width(data: bytes) -> int:
    """Width from the JPEG's SOF header, without decoding."""
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xC0, 0xC1, 0xC2):
            return int.from_bytes(data[i + 7:i + 9], "big")
        i += 2 + int.from_bytes(data[i + 2:i + 4], "big")
    raise ValueError("no SOF marker in JPEG")


def decode_reduction(camera, roles, jpeg_w: int) -> int:
    """The coarsest JPEG decode (1, 2, 4, 8) that still gives the view its own sampling.

    `img` samples 910 px/rad at its centre (medmodel_intrinsics), `big_img` 455; the camera's
    centre sampling is its f-theta slope (or pinhole focal length), scaled from its native
    resolution to the delivered JPEG."""
    spec = camera.intrinsics
    if spec.WhichOneof("camera_param") == "ftheta_param":
        f = spec.ftheta_param.angle_to_pixeldist_poly[1]
    else:
        f = spec.opencv_pinhole_param.focal_length_x
    f *= jpeg_w / spec.resolution_w
    need = 910.0 if "narrow" in roles else 455.0
    reduce = 1
    while reduce < 8 and f / (2 * reduce) >= need:
        reduce *= 2
    return reduce


def limit_decel(t, xy, v0, max_decel):
    """Clip the plan's along-path distance so it never asks for more than `max_decel`.

    The official MPC zig-zags on physically impossible braking (CONTROLLER_TUNING.md)."""
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t_stop = v0 / max_decel
    s_min = np.where(t < t_stop, v0 * t - 0.5 * max_decel * t ** 2, v0 * t_stop - 0.5 * max_decel * t_stop ** 2)
    if np.all(s >= s_min - 1e-6) or s[-1] < 1e-3:
        return xy
    s_new = np.maximum.accumulate(np.maximum(s, s_min))
    end_dir = (xy[-1] - xy[-2]) / seg[-1] if seg[-1] > 1e-6 else np.array([1.0, 0.0])
    out = np.stack([np.interp(s_new, s, xy[:, 0]), np.interp(s_new, s, xy[:, 1])], -1)
    beyond = s_new > s[-1]
    out[beyond] = xy[-1] + np.outer(s_new[beyond] - s[-1], end_dir)
    return out


def to_local(pose: common_pb2.PoseAtTime, now_us: int, t, xy, yaw) -> common_pb2.Trajectory:
    yaw0 = yaw_from_quat(pose.pose.quat)
    c, s_ = math.cos(yaw0), math.sin(yaw0)
    x0, y0, z0 = pose.pose.vec.x, pose.pose.vec.y, pose.pose.vec.z
    traj = common_pb2.Trajectory()
    for ti, (dx, dy), yi in zip(t, xy, yaw):
        traj.poses.append(common_pb2.PoseAtTime(
            timestamp_us=now_us + int(round(float(ti) * 1e6)),
            pose=common_pb2.Pose(vec=common_pb2.Vec3(x=x0 + c * dx - s_ * dy, y=y0 + s_ * dx + c * dy, z=z0),
                                 quat=quat_from_yaw(yaw0 + float(yi)))))
    return traj


def main():
    if grpc is None or egodriver_pb2_grpc is None:
        raise RuntimeError("grpc and alpasim_grpc must be installed to run openpilot_driver.driver.main()")
    logging.basicConfig(level=os.environ.get("ALPASIM_DRIVER_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    host = os.environ.get("ALPASIM_DRIVER_HOST", "0.0.0.0")
    port = int(os.environ.get("ALPASIM_DRIVER_PORT", "6789"))
    onnx = os.environ.get("OP_ONNX", "/app/model/model.onnx")
    slices = os.environ.get("OP_SLICES", "/app/model/slices.json")
    t0 = time.time()
    backend = OrtBackend(onnx, slices)
    # lab.judge binds a run to the model it served by this sha256 (stock Fairy Tale is a parent by it).
    onnx_sha = hashlib.sha256()
    with open(onnx, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            onnx_sha.update(chunk)
    LOGGER.info("loaded %s sha256=%s in %.1f s, providers %s", onnx, onnx_sha.hexdigest(), time.time() - t0, backend.providers)
    # Warm up: the first CUDA runs pick kernels and allocate.
    warm = OpenpilotState(backend)
    z = np.zeros((6, 128, 256), np.uint8)
    for _ in range(5):
        warm.tick(z, z)
    LOGGER.info("warm-up tick %.1f ms", warm.last_ms)
    service = OpenpilotDriver(backend)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=int(os.environ.get("ALPASIM_DRIVER_GRPC_WORKERS", "8"))),
                         options=[("grpc.max_receive_message_length", 64 << 20)])
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(service, server)
    service.server = server
    if server.add_insecure_port(f"{host}:{port}") == 0:
        raise RuntimeError(f"failed to bind {host}:{port}")
    signal.signal(signal.SIGTERM, lambda *_: server.stop(grace=0.0))
    signal.signal(signal.SIGINT, lambda *_: server.stop(grace=0.0))
    server.start()
    LOGGER.info(
        "openpilot driver listening on %s:%d (route_desire=%d, lateral_mode=%s, coarse_map=%s)",
        host,
        port,
        int(service.route_desire),
        service.lateral_mode,
        service.noise_config.mode,
    )
    server.wait_for_termination()


if __name__ == "__main__":
    main()
