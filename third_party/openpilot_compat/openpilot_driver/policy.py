"""openpilot's driving model at AlpaSim's 10 Hz: backend, history queues, plan, route desire.

Two model contracts (software/openpilot_model/runner.py has the full story):
- host history (0.11.2's 877M "lebowski"): inputs `img`, `big_img` [1,12,128,256] u8 (frames
  t-4 and t of a 20 Hz queue), `desire_pulse` [1,25,8], `features_buffer` [1,24,512] (the
  model's own hidden state, 5 Hz), `traffic_convention`, `action_t`.
- history in graph (Cinque v2 / Fairy Tale and later): `new_img` [2,6,128,256], `desire` [8],
  and `state_*` fed back from `next_state_*`.

The model's clock is 20 Hz; AlpaSim gives a frame every 0.1 s. Each tick does two 20 Hz queue
shifts with the same frame. With `runs_per_tick=1` (default, host-history models only) the
model runs on the second shift and its hidden state fills both feature slots; with 2 it runs
on both, exactly as a 20 Hz device fed a duplicated frame would.
"""
from __future__ import annotations

import logging
import math
import os
import time

import numpy as np

import op011 as op

LOGGER = logging.getLogger(__name__)
ORT_TYPES = {"tensor(float16)": np.float16, "tensor(float)": np.float32, "tensor(uint8)": np.uint8}

# Exact comma cereal LateralPlan.Desire enum indices (length DESIRE_LEN = 8):
# 0=none, 1=turnLeft, 2=turnRight, 3=laneChangeLeft, 4=laneChangeRight,
# 5=keepLeft, 6=keepRight, 7=reserved/none.
DESIRE_NONE = 0
DESIRE_TURN_LEFT = 1
DESIRE_TURN_RIGHT = 2
DESIRE_LANE_CHANGE_LEFT = 3
DESIRE_LANE_CHANGE_RIGHT = 4
DESIRE_KEEP_LEFT = 5
DESIRE_KEEP_RIGHT = 6
DESIRE_RESERVED = 7
DESIRE_NAMES: tuple[str, ...] = (
    "none",
    "turnLeft",
    "turnRight",
    "laneChangeLeft",
    "laneChangeRight",
    "keepLeft",
    "keepRight",
    "reserved",
)
VALID_DESIRE_LATERAL_MODES: tuple[str, ...] = ("turns_only", "turns_and_lanes")


def one_hot_desire(slot: int) -> np.ndarray:
    """Return length-8 float32 one-hot desire state vector for `slot`."""
    idx = int(slot)
    if not (0 <= idx < op.DESIRE_LEN):
        raise ValueError(f"desire slot must be in [0, {op.DESIRE_LEN - 1}], got {idx}")
    vec = np.zeros(op.DESIRE_LEN, dtype=np.float32)
    vec[idx] = 1.0
    return vec


def route_maneuver_metrics(route_rig_xy: np.ndarray) -> tuple[float, float, float, bool]:
    """Compute `(turn_angle_deg, chord_heading_deg, y40_m, valid)` from a rig-frame route.

    Uses ISO 8855 rig axes (+x forward, +y left). Evaluates lookahead geometry in the
    40..70 m band (with graceful clamping for shorter routes >= 10 m):
    - `bearing_60_deg`: ego-to-point bearing at 60 m arc length.
    - `chord_heading_deg`: direction of the 40..65 m route segment relative to ego +x,
      catching turns that begin right at AlpaSim's 40 m route-start offset.
    - `turn_angle_deg`: whichever of `chord_heading_deg` and `bearing_60_deg` has larger
      magnitude (preserving sign: + left, - right).
    - `y40_m`: lateral offset at 40 m arc length (+ left).
    """
    raw = np.asarray(route_rig_xy, dtype=np.float64)
    if raw.size == 0:
        return 0.0, 0.0, 0.0, False
    pts = raw.reshape(-1, 2)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) == 0:
        return 0.0, 0.0, 0.0, False

    if len(pts) >= 2:
        starts = pts[:-1]
        segs = np.diff(pts, axis=0)
        denom = np.maximum(np.sum(segs * segs, axis=1), 1e-12)
        fracs = np.clip(-np.sum(starts * segs, axis=1) / denom, 0.0, 1.0)
        dists = np.linalg.norm(starts + fracs[:, None] * segs, axis=1)
        idx = int(np.argmin(dists))
        nearest = pts[idx] + fracs[idx] * (pts[idx + 1] - pts[idx])
        ahead = np.vstack([nearest[None, :], pts[idx + 1 :]])
    else:
        ahead = pts

    walk = np.vstack([np.zeros((1, 2), dtype=np.float64), ahead])
    steps = np.linalg.norm(np.diff(walk, axis=0), axis=1)
    keep = np.concatenate([[True], steps > 1e-6])
    walk = walk[keep]
    if len(walk) < 2:
        return 0.0, 0.0, 0.0, False

    arc_m = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(walk, axis=0), axis=1))])
    total_m = float(arc_m[-1])
    if total_m < 10.0:
        return 0.0, 0.0, 0.0, False

    def sample(s_m: float) -> tuple[float, float]:
        sq = min(max(0.0, s_m), total_m)
        return (
            float(np.interp(sq, arc_m, walk[:, 0])),
            float(np.interp(sq, arc_m, walk[:, 1])),
        )

    p40 = sample(40.0)
    p60 = sample(60.0)
    bearing_60_deg = math.degrees(math.atan2(p60[1], p60[0]))

    s_a = min(40.0, 0.5 * total_m)
    s_b = min(65.0, total_m)
    if s_b - s_a >= 5.0:
        pa = sample(s_a)
        pb = sample(s_b)
        dx, dy = pb[0] - pa[0], pb[1] - pa[1]
        chord_heading_deg = math.degrees(math.atan2(dy, dx)) if math.hypot(dx, dy) > 1.0 else bearing_60_deg
    else:
        chord_heading_deg = bearing_60_deg

    turn_angle_deg = chord_heading_deg if abs(chord_heading_deg) >= abs(bearing_60_deg) else bearing_60_deg
    return turn_angle_deg, chord_heading_deg, p40[1], True


class RouteDesireMapper:
    """Deterministic, smoothed, hysteresis-debounced coarse-map -> openpilot `desire[8]` mapper.

    Designed for noisy consumer SD maps (2 to 5 m lateral drift, heading jitter, lag):
    - `turns_only` (default): only fires `turnLeft` (1) / `turnRight` (2) on sustained turns
      >= 22 deg in the 40..70 m lookahead band; ignores pure lateral OSM drift so the policy
      never chases GPS drift into adjacent lanes or shoulders.
    - `turns_and_lanes`: additionally fires `laneChangeLeft` (3) / `laneChangeRight` (4) on
      confident, non-oscillating lateral lane shifts >= 2.2 m at 40 m with small heading < 15 deg.
    """

    def __init__(
        self,
        *,
        lateral_mode: str = "turns_only",
        turn_enter_deg: float = 22.0,
        turn_exit_deg: float = 14.0,
        lane_enter_y_m: float = 2.2,
        lane_exit_y_m: float = 1.2,
        lane_max_heading_deg: float = 15.0,
        ema_tau_s: float = 0.12,
        enter_ticks: int = 3,
        lane_enter_ticks: int = 5,
        exit_ticks: int = 3,
    ) -> None:
        mode = str(lateral_mode).strip().lower()
        if mode not in VALID_DESIRE_LATERAL_MODES:
            raise ValueError(f"OP_DESIRE_LATERAL_MODE must be one of {VALID_DESIRE_LATERAL_MODES}, got {lateral_mode!r}")
        self.lateral_mode = mode
        self.turn_enter_deg = float(turn_enter_deg)
        self.turn_exit_deg = float(turn_exit_deg)
        self.lane_enter_y_m = float(lane_enter_y_m)
        self.lane_exit_y_m = float(lane_exit_y_m)
        self.lane_max_heading_deg = float(lane_max_heading_deg)
        self.ema_tau_s = float(ema_tau_s)
        self.enter_ticks = int(enter_ticks)
        self.lane_enter_ticks = int(lane_enter_ticks)
        self.exit_ticks = int(exit_ticks)
        self.reset()

    def reset(self) -> None:
        self.active_desire: int = DESIRE_NONE
        self._pending_desire: int = DESIRE_NONE
        self._pending_ticks: int = 0
        self._last_ts_us: int | None = None
        self.turn_ema_deg: float = 0.0
        self.chord_ema_deg: float = 0.0
        self.y40_ema_m: float = 0.0
        self.last_transition: tuple[int, int] | None = None
        self.total_ticks: int = 0
        self.pulse_counts: dict[int, int] = {i: 0 for i in range(op.DESIRE_LEN)}
        self.active_counts: dict[int, int] = {i: 0 for i in range(op.DESIRE_LEN)}

    def update(self, timestamp_us: int, route_rig_xy: np.ndarray) -> np.ndarray:
        """Advance state for `timestamp_us` and return one-hot `desire[8]` float32 vector."""
        ts = int(timestamp_us)
        self.last_transition = None
        if self._last_ts_us is not None and ts <= self._last_ts_us:
            return one_hot_desire(self.active_desire)

        dt_s = 0.1 if self._last_ts_us is None else min(1.0, max(0.01, (ts - self._last_ts_us) * 1e-6))
        self._last_ts_us = ts

        turn_deg, chord_deg, y40_m, valid = route_maneuver_metrics(route_rig_xy)
        alpha = 1.0 - math.exp(-dt_s / self.ema_tau_s) if self.ema_tau_s > 0.0 else 1.0
        if valid:
            self.turn_ema_deg += alpha * (turn_deg - self.turn_ema_deg)
            self.chord_ema_deg += alpha * (chord_deg - self.chord_ema_deg)
            self.y40_ema_m += alpha * (y40_m - self.y40_ema_m)
        else:
            self.turn_ema_deg *= (1.0 - alpha)
            self.chord_ema_deg *= (1.0 - alpha)
            self.y40_ema_m *= (1.0 - alpha)

        candidate = self._classify_candidate(y40_m if valid else 0.0, valid)
        if candidate == self.active_desire:
            self._pending_desire = candidate
            self._pending_ticks = 0
        else:
            if candidate == self._pending_desire:
                self._pending_ticks += 1
            else:
                self._pending_desire = candidate
                self._pending_ticks = 1

            if candidate == DESIRE_NONE:
                need = self.exit_ticks
            elif candidate in (DESIRE_LANE_CHANGE_LEFT, DESIRE_LANE_CHANGE_RIGHT):
                need = self.lane_enter_ticks
            else:
                need = self.enter_ticks

            if self._pending_ticks >= need:
                prev = self.active_desire
                self.active_desire = candidate
                self._pending_ticks = 0
                self.last_transition = (prev, candidate)
                if candidate != DESIRE_NONE and candidate != prev:
                    self.pulse_counts[candidate] += 1

        self.active_counts[self.active_desire] += 1
        self.total_ticks += 1
        return one_hot_desire(self.active_desire)

    def _classify_candidate(self, raw_y40_m: float, valid: bool) -> int:
        if not valid:
            return DESIRE_NONE

        # Turns always take priority over lateral shifts.
        if self.active_desire == DESIRE_TURN_LEFT and self.turn_ema_deg >= self.turn_exit_deg:
            return DESIRE_TURN_LEFT
        if self.active_desire == DESIRE_TURN_RIGHT and self.turn_ema_deg <= -self.turn_exit_deg:
            return DESIRE_TURN_RIGHT
        if self.turn_ema_deg >= self.turn_enter_deg:
            return DESIRE_TURN_LEFT
        if self.turn_ema_deg <= -self.turn_enter_deg:
            return DESIRE_TURN_RIGHT

        if self.lateral_mode == "turns_and_lanes":
            if self.active_desire == DESIRE_LANE_CHANGE_LEFT:
                if self.y40_ema_m >= self.lane_exit_y_m and abs(self.chord_ema_deg) < (self.lane_max_heading_deg + 3.0):
                    return DESIRE_LANE_CHANGE_LEFT
            if self.active_desire == DESIRE_LANE_CHANGE_RIGHT:
                if self.y40_ema_m <= -self.lane_exit_y_m and abs(self.chord_ema_deg) < (self.lane_max_heading_deg + 3.0):
                    return DESIRE_LANE_CHANGE_RIGHT
            if abs(self.chord_ema_deg) < self.lane_max_heading_deg:
                if self.y40_ema_m >= self.lane_enter_y_m and raw_y40_m >= self.lane_enter_y_m:
                    return DESIRE_LANE_CHANGE_LEFT
                if self.y40_ema_m <= -self.lane_enter_y_m and raw_y40_m <= -self.lane_enter_y_m:
                    return DESIRE_LANE_CHANGE_RIGHT

        return DESIRE_NONE

    def stats_summary(self) -> dict[str, dict[str, int] | int | str]:
        """Return compact human-readable fire/active stats for session logging."""
        pulses = {DESIRE_NAMES[k]: v for k, v in self.pulse_counts.items() if k != DESIRE_NONE and v > 0}
        active = {DESIRE_NAMES[k]: v for k, v in self.active_counts.items() if v > 0}
        return {
            "lateral_mode": self.lateral_mode,
            "total_ticks": self.total_ticks,
            "pulses": pulses,
            "active_ticks": active,
        }


class OrtBackend:
    """ONNX Runtime CUDA on a prepared ONNX (tinygrad's Contiguous already rewritten)."""

    def __init__(self, onnx_path: str, slices_path: str):
        import json
        import onnxruntime as ort
        try:
            ort.preload_dlls()
        except Exception:  # older ORT, or libraries already on the path
            pass
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
        if os.environ.get("OP_ORT_CPU") == "1":
            providers = ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(onnx_path, opts, providers=providers)
        self.providers = self.session.get_providers()
        self.feeds = [(i.name, ORT_TYPES[i.type], tuple(i.shape)) for i in self.session.get_inputs()]
        self.input_shapes = {n: (s, np.dtype(t)) for n, t, s in self.feeds}
        self.output_names = tuple(o.name for o in self.session.get_outputs())
        self.slices = {k: slice(a, b) for k, (a, b) in json.load(open(slices_path)).items()}

    def __call__(self, inputs: dict) -> dict:
        res = self.session.run(list(self.output_names),
                               {n: np.ascontiguousarray(inputs[n], dtype=t) for n, t, _ in self.feeds})
        return dict(zip(self.output_names, res))


class OpenpilotState:
    """Per-rollout history for one model; `tick(img, big_img, desire=None)` once per 0.1 s frame."""

    def __init__(self, backend: OrtBackend, runs_per_tick: int = 1):
        self.b = backend
        shapes = backend.input_shapes
        self.graph_state = "new_img" in shapes
        self.runs_per_tick = 2 if self.graph_state else runs_per_tick
        self.state_names = [n for n in shapes if f"next_{n}" in backend.output_names] if self.graph_state else []
        self.zero_inputs = {n: np.zeros(s, d) for n, (s, d) in shapes.items() if self.graph_state
                            and n not in self.state_names and n not in ("new_img", "desire", "traffic_convention", "action_t")}
        k = op.FRAME_SKIP
        self.img_q = np.zeros((k + 1, 6, 128, 256), np.uint8)
        self.big_q = np.zeros_like(self.img_q)
        self.desire_q = np.zeros((k * 25, 1, op.DESIRE_LEN), np.float32)
        self.feat_q = np.zeros((k * 24, 1, 512), np.float32)
        self.prev_feat = np.zeros((1, 512), np.float32)
        self.prev_desire = np.zeros(op.DESIRE_LEN, np.float32)
        self.last_pulse = np.zeros(op.DESIRE_LEN, np.float32)
        self.state = {n: np.zeros(*shapes[n]) for n in self.state_names}
        self.traffic = np.array([[1.0, 0.0]], np.float32)   # right-hand traffic (left-hand drive)
        self.action_t = np.array([[0.275, 0.525]], np.float32)
        self.ticks = 0
        self.last_ms = 0.0

    @staticmethod
    def _shift(q, new):
        q[:-1] = q[1:]
        q[-1] = new

    def _run_host(self):
        k = op.FRAME_SKIP
        inputs = {
            "img": self.img_q[::k].reshape(1, 12, 128, 256),
            "big_img": self.big_q[::k].reshape(1, 12, 128, 256),
            "desire_pulse": self.desire_q.reshape(25, k, 1, op.DESIRE_LEN).max(1).reshape(1, 25, op.DESIRE_LEN),
            "traffic_convention": self.traffic,
            "action_t": self.action_t,
            "features_buffer": self.feat_q[::k].reshape(1, 24, 512),
        }
        out = self.b(inputs)
        raw = np.asarray(out[self.b.output_names[0]], np.float32).reshape(-1)
        if np.isfinite(raw).all():
            self.prev_feat[:] = raw[self.b.slices["hidden_state"]]
        return raw

    def _run_graph(self, img, big, desire_pulse: np.ndarray):
        inputs = {"new_img": np.stack([img, big]), "desire": desire_pulse.astype(np.float32),
                  "traffic_convention": self.traffic, "action_t": self.action_t, **self.state, **self.zero_inputs}
        out = self.b(inputs)
        raw = np.asarray(out["outputs"], np.float32).reshape(-1)
        if np.isfinite(raw).all():
            self.state = {n: out[f"next_{n}"] for n in self.state_names}
        return raw

    def tick(self, img: np.ndarray, big: np.ndarray, desire: np.ndarray | None = None):
        """Advance 0.1 s. Returns parsed outputs or None (non-finite).

        Follows openpilot's exact `modeld` rising-edge desire pulse contract (`runner.py:270-272`):
        slot 0 (`none`) is zeroed and a pulse fires once on a 0 -> 1 rising edge of slots 1..7.
        When `desire is None` (default, `OP_ROUTE_DESIRE=0`), behavior is bit-identical to zero desire.
        """
        t0 = time.perf_counter()
        if desire is None:
            d = np.zeros(op.DESIRE_LEN, np.float32)
        else:
            d = np.asarray(desire, np.float32).reshape(op.DESIRE_LEN).copy()
            d[0] = 0.0
        raw = None
        tick_pulse = np.zeros(op.DESIRE_LEN, np.float32)
        for sub in range(2):
            run = sub == 1 or self.runs_per_tick == 2
            pulse = np.where(d - self.prev_desire > 0.99, d, 0.0).astype(np.float32)
            self.prev_desire[:] = d
            tick_pulse = np.maximum(tick_pulse, pulse)
            if self.graph_state:
                if run:
                    raw = self._run_graph(img, big, pulse)
                continue
            self._shift(self.img_q, img)
            self._shift(self.big_q, big)
            self._shift(self.desire_q, pulse.reshape(1, -1))
            self._shift(self.feat_q, self.prev_feat)
            if run:
                raw = self._run_host()
        self.last_pulse = tick_pulse
        self.ticks += 1
        self.last_ms = (time.perf_counter() - t0) * 1e3
        if raw is None or not np.isfinite(raw).all():
            return None
        outs = op.parse_outputs({name: raw[np.newaxis, s] for name, s in self.b.slices.items()})
        return outs


def plan_in_rig(outs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """openpilot's best plan as rig-frame (x forward, y left) offsets from the car, with yaw.

    Returns times (s, op.T_IDXS), xy (33, 2), yaw (33,). The plan starts at the device; it is
    used as the rig's own path (no lever arm), so its first point is the car's position now."""
    plan = outs["plan"][0]                         # (33, 15) calibrated frame: fwd, right, down
    pos = plan[:, op.Plan.POSITION]
    yaw = -plan[:, op.Plan.T_FROM_CURRENT_EULER][:, 2]
    xy = np.stack([pos[:, 0] - pos[0, 0], -(pos[:, 1] - pos[0, 1])], -1)
    return op.T_IDXS.copy(), xy, yaw - yaw[0]


def action_step(outs, prev_accel: float, prev_curvature: float, v_ego: float, dt: float = 0.1):
    """openpilot modeld's get_action_from_model at our 10 Hz tick: the `action` head's
    acceleration (smoothed, tau LONG_SMOOTH_SECONDS) and curvature (lateral acceleration / v^2,
    rig + left, held below MIN_LAT_CONTROL_SPEED)."""
    accel = op.smooth_value(float(outs["action"][0, 1]), prev_accel, op.LONG_SMOOTH_SECONDS, dt)
    # Sign, checked 2026-10-28. openpilot's curvature is + RIGHT, not ISO 8855 + left: v0.11.1
    # controlsd sets `self.curvature = -VM.calc_curvature(steer_angle, ...)` (steering angle
    # + left) and feeds model_v2.action.desiredCurvature to the same actuators.curvature, and
    # modeld derives it from the plan's T_FROM_CURRENT_EULER yaw (device frame, z down, so
    # + right). The model's action term agrees: replayed on logged NuRec frames it correlates
    # -0.62 with the plan's rig (+ left) curvature, and on truck session 000048 -0.93 with the
    # CAN yaw rate (+ left; closed_loop.py). Our path (action_in_rig, to_local) is rig + left:
    # a fixed +0.002 1/m through this adapter turned AlpaSim's ego left (+1.75 deg, +0.27 m
    # after 3 s, scene 0b72d117) and -0.002 right (-1.87 deg, -0.30 m). Unnegated, lebowski left the road on 5/5 scenes; negated,
    # it passed 3/5.
    kappa = -float(outs["action"][0, 0]) / max(1.0, v_ego) ** 2
    if v_ego <= op.MIN_LAT_CONTROL_SPEED:
        kappa = prev_curvature
    elif op.LAT_SMOOTH_SECONDS > 0:
        kappa = op.smooth_value(kappa, prev_curvature, op.LAT_SMOOTH_SECONDS, dt)
    return accel, kappa


def action_in_rig(a: float, kappa: float, v_ego: float, horizon_s: float = 6.0, dt: float = 0.1):
    """The model's action (desired acceleration, curvature at action_t) as a constant-curvature,
    constant-acceleration path from the car: what openpilot's controls would hold."""
    n = int(round(horizon_s / dt)) + 1
    t = np.arange(n) * dt
    v = np.maximum(0.0, v_ego + a * t)
    s = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * dt)])
    psi = kappa * s                                # left-positive (ISO), as openpilot's curvature
    x = np.concatenate([[0.0], np.cumsum(np.cos(0.5 * (psi[1:] + psi[:-1])) * np.diff(s))])
    y = np.concatenate([[0.0], np.cumsum(np.sin(0.5 * (psi[1:] + psi[:-1])) * np.diff(s))])
    return t, np.stack([x, y], -1), psi
