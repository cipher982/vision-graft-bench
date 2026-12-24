#!/usr/bin/env python3
"""Clean, non-circular AlpaSim gRPC driver for Vision-to-Policy Homotopy (Gates 0C -> 4).

Fixes ALL Astra, Fable, and DeepSeek catches:
  1. `stock_onnx`: returns `OpenpilotState.tick()`'s EXACT ONNX outputs directly (ZERO circular
     PyTorch recompute!) and matches `openpilot_driver/driver.py` decel handling (`action_in_rig`
     with NO extra `-MAX_DECEL` clamp!).
  2. Interface-level controls requiring ZERO bridge checkpoint:
       - `iface_zero`:       feeds all-zero `[9, 32, 512]` into frozen `Springbok.on_policy`.
       - `iface_deranged`:   feeds another scene's recorded `z_native` directly into `on_policy`.
       - `iface_identity_z`: injects exact dumped `z_native` through the replacement path at `alpha=1.0`
                             (native ONNX tripwired off!) to prove bit-exact replacement parity.
       - `iface_time_replay`:replays recorded `z_native[t]` from a nominal rollout (memorization control).
       - `iface_self_blend`: blends live `z_native` with time-shifted / cross-scene / norm-scaled `z_native`.
  3. Bridge eval & homotopy modes (`bridge_eval`, `bridge_collect`, `branch_k_lora`):
       - Explicit `eval` vs `collect` mode separation: when `mode == "bridge_eval"` and `alpha >= 1.0`,
         `ort_backend` is NEVER loaded (`TripwireNativeProvider`), native inputs are poisoned, and
         touching native vision raises `RuntimeError`.
       - Supports `blend_mode in {lerp, norm_lerp, slerp, token_swap, frame_swap, action_blend}`
         and `ext_mode in {matched, deranged, zeroed}` at EVERY `alpha`!
       - Uses the EXACT same `CanonicalForeignEncoder` + `Streaming10HzTo5HzBuffer` as offline code!
  4. Fail-closed camera timestamp sync: when `use_tele=True`, asserts `|ts_wide - ts_tele| <= 20ms`.
  5. Deterministic `KickInjector`: injects controlled lateral curvature (`dk`) / acceleration (`da`)
     pulses over `[t0, t0 + dur)` in `drive()` and records realized `(x, y, yaw, speed)` at every tick!
  6. Full rollout dumper (`HOMOTOPY_DUMP_DIR`): saves exact live 10 Hz frames, timestamps, `z_native`,
     ONNX + PyTorch actions/plans/leads, ego poses, and kick metadata for Gate 0C parity & Gate 0D tubes.
"""
from __future__ import annotations

from collections import deque
from concurrent import futures
from dataclasses import dataclass, field
import glob
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any

_EXTRA_SITE = "/scratch/fairy_tale_coarse_map/.venv/lib/python3.12/site-packages"
if os.path.isdir(_EXTRA_SITE) and _EXTRA_SITE not in sys.path:
    sys.path.append(_EXTRA_SITE)

for _k, _v in {
    "XDG_CACHE_HOME": "/tmp/.cache",
    "CUDA_CACHE_PATH": "/tmp/nv",
    "OMP_NUM_THREADS": "2",
    "OPENBLAS_NUM_THREADS": "1",
}.items():
    os.environ.setdefault(_k, _v)

import cv2
import numpy as np
import torch

try:
    import grpc
    from alpasim_grpc import API_VERSION_MESSAGE
    from alpasim_grpc.v0 import common_pb2, egodriver_pb2, egodriver_pb2_grpc
except ImportError:  # Lightweight CPU pytest imports
    grpc = None  # type: ignore[assignment]
    API_VERSION_MESSAGE = None  # type: ignore[assignment]
    common_pb2 = None  # type: ignore[assignment]
    egodriver_pb2 = None  # type: ignore[assignment]
    egodriver_pb2_grpc = None  # type: ignore[assignment]

from experiments.spatial_world_ft.ft_policy_torch import N_FRAMES, N_TOKENS, D_MODEL, load_fairy_tale_policy_torch
from experiments.vision_bridge_bench.canonical_encoders import (
    CanonicalForeignEncoder,
    Streaming10HzTo5HzBuffer,
    VJEPA2_ENCODER_DTYPE,
    VJEPA2_HF_REVISION,
    VJEPA2_WEIGHTS_SHA256,
)
from experiments.vision_bridge_bench.homotopy_bridge import (
    FlowManifoldBridge,
    PolicyLoRAAdapterBridge,
    TripwireNativeProvider,
    blend_latent,
    build_homotopy_bridge,
)

try:
    import op011 as _op011_mod
    import openpilot_driver.driver as _op_driver_mod
    import openpilot_driver.policy as _op_policy_mod
    import openpilot_driver.views as _op_views_mod
    from openpilot_driver.driver import HORIZON_S, PITCH_DEG, WIDE, quat_from_yaw, yaw_from_quat
    from openpilot_driver.policy import OpenpilotState, OrtBackend, action_in_rig, action_step
    from openpilot_driver.views import ModelView
except ImportError:  # CPU pytest without alpasim path
    _op011_mod = _op_driver_mod = _op_policy_mod = _op_views_mod = None
    HORIZON_S, PITCH_DEG, WIDE = 5.0, 0.0, "camera_front_wide_120fov"
    quat_from_yaw = yaw_from_quat = OpenpilotState = OrtBackend = action_in_rig = action_step = ModelView = None  # type: ignore[assignment]


def _compute_experiments_code_sha256() -> str:
    """Hash the exact experiments/**/*.{py,sh} tree containing this loaded driver module."""
    exp_root = Path(__file__).resolve().parents[1]
    if exp_root.name != "experiments" or not exp_root.is_dir():
        raise RuntimeError(f"Cannot compute code_sha256: unexpected experiments dir {exp_root}")
    h = hashlib.sha256()
    for fp in sorted(list(exp_root.rglob("*.py")) + list(exp_root.rglob("*.sh"))):
        if "__pycache__" in fp.parts:
            continue
        h.update(fp.relative_to(exp_root).as_posix().encode("utf-8"))
        h.update(fp.read_bytes())
    return h.hexdigest()


def _compute_openpilot_code_sha256() -> str:
    """Hash the exact resolved external OpenPilot modules loaded into this process (driver, policy, views, op011)."""
    mods = [
        ("openpilot_driver/driver.py", _op_driver_mod),
        ("openpilot_driver/policy.py", _op_policy_mod),
        ("openpilot_driver/views.py", _op_views_mod),
        ("openpilot_model/op011.py", _op011_mod),
    ]
    h = hashlib.sha256()
    for label, mod in mods:
        fpath = getattr(mod, "__file__", None) if mod is not None else None
        if not fpath:
            raise RuntimeError(f"Cannot compute openpilot_code_sha256: module for {label} is not loaded")
        rp = Path(fpath).resolve()
        if not rp.is_file():
            raise RuntimeError(f"Cannot compute openpilot_code_sha256: missing resolved file {rp}")
        h.update(label.encode("utf-8"))
        h.update(rp.read_bytes())
    return h.hexdigest()

TELE = "camera_front_tele_30fov"
CAM_SYNC_TOL_US = 20_000  # 20 ms fail-closed wide/tele sync tolerance
PINNED_POLICY_PT_SHA256 = "169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8"
PINNED_ONNX_SHA256 = "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"
PINNED_SLICES_SHA256 = "9ef1c9ddf8eb143c05b91973a0f13dc157a24987640928d57ac5c870efa61d52"
cv2.setNumThreads(2)
LOGGER = logging.getLogger("homotopy_alpasim_driver")


@dataclass(frozen=True)
class KickPulse:
    """Deterministic driver-side trajectory disturbance pulse on 10 Hz tick indices."""

    t0: int = -1  # start 10 Hz tick index (< 0 disables)
    dur: int = 0  # duration in 10 Hz ticks
    dk: float = 0.0  # additive curvature kick (1/m, ISO +left)
    dlat: float = 0.0  # speed-scaled lateral accel kick (m/s^2, ISO +left -> dk = dlat / max(v, 4)^2)
    da: float = 0.0  # additive longitudinal accel kick (m/s^2)
    alt_sign: int = 0  # if 1, deterministically alternate +/- lateral sign by SHA-256(scene_id)
    shape: str = "rect"  # waveform: "rect" (boxcar, default) or "half_sine" (smooth sinusoidal pulse)

    @classmethod
    def parse(cls, spec: str) -> "KickPulse":
        s = str(spec or "").strip()
        if not s or s.lower() in ("none", "off", "0"):
            return cls()
        kv: dict[str, str] = {}
        for part in s.split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k.strip().lower()] = v.strip()
        shape = kv.get("shape", "rect").strip().lower()
        if shape not in ("rect", "half_sine"):
            raise ValueError(f"Unsupported KickPulse shape={shape!r} (expected 'rect' or 'half_sine')")
        return cls(
            t0=int(kv.get("t0", "-1")),
            dur=int(kv.get("dur", "0")),
            dk=float(kv.get("dk", "0.0")),
            dlat=float(kv.get("dlat", "0.0")),
            da=float(kv.get("da", "0.0")),
            alt_sign=int(kv.get("alt_sign", "0")),
            shape=shape,
        )

    def sign_for_scene(self, scene_id: str) -> float:
        if not self.alt_sign or not scene_id:
            return 1.0
        h = int(hashlib.sha256(scene_id.encode("utf-8")).hexdigest()[:8], 16)
        return 1.0 if (h % 2 == 0) else -1.0

    def active_at(self, tick_idx: int) -> bool:
        return self.t0 >= 0 and self.dur > 0 and self.t0 <= tick_idx < (self.t0 + self.dur)

    def envelope_at(self, tick_idx: int) -> float:
        if not self.active_at(tick_idx):
            return 0.0
        if self.shape == "rect":
            return 1.0
        if self.shape == "half_sine":
            p = (float(tick_idx - self.t0) + 0.5) / float(max(self.dur, 1))
            return float(math.sin(math.pi * p))
        raise ValueError(f"Unsupported KickPulse shape={self.shape!r}")

    def apply(
        self,
        tick_idx: int,
        accel: float,
        curvature: float,
        speed: float = 10.0,
        scene_id: str = "",
    ) -> tuple[float, float, bool]:
        if self.active_at(tick_idx):
            env = self.envelope_at(tick_idx)
            sgn = self.sign_for_scene(scene_id)
            dk_eff = env * sgn * (self.dk + (self.dlat / (max(float(speed), 4.0) ** 2) if self.dlat != 0.0 else 0.0))
            return accel + env * self.da, curvature + dk_eff, True
        return accel, curvature, False


def check_camera_timestamp_sync(wide_ts_us: int, tele_ts_us: int, tol_us: int = CAM_SYNC_TOL_US) -> None:
    """Fail closed if wide and tele timestamps diverge beyond `tol_us`."""
    diff = abs(int(wide_ts_us) - int(tele_ts_us))
    if diff > int(tol_us):
        raise RuntimeError(
            f"CAMERA SYNC VIOLATION: |wide_ts({wide_ts_us}) - tele_ts({tele_ts_us})| = {diff} us > {tol_us} us"
        )


def canonical_scene_uuid(scene_id: str) -> str:
    """Return canonical physical scene UUID stripped of clipgt-/pai- prefixes (fail closed on empty)."""
    s = str(scene_id or "").strip()
    if not s:
        raise ValueError("Empty scene_id in canonical_scene_uuid")
    for pref in ("clipgt-", "pai-"):
        if s.startswith(pref):
            s = s[len(pref) :]
    if not s:
        raise ValueError(f"Invalid scene_id after prefix strip: {scene_id!r}")
    return s


def select_disjoint_donor(scene_id: str, bank: list[tuple[str, Any]]) -> tuple[str, Any]:
    """Deterministically select a deranged donor strictly disjoint by canonical UUID."""
    target_uuid = canonical_scene_uuid(scene_id)
    seen_uuids: set[str] = set()
    for sid, _ in bank:
        u = canonical_scene_uuid(sid)
        if u in seen_uuids:
            raise RuntimeError(f"Duplicate canonical donor UUID in deranged bank: {sid!r} (uuid={u!r})")
        seen_uuids.add(u)
    cands = [(sid, arr) for sid, arr in bank if canonical_scene_uuid(sid) != target_uuid]
    if not cands:
        raise RuntimeError(f"No disjoint donor for scene={scene_id!r} (uuid={target_uuid!r})")
    h = int(hashlib.sha256(target_uuid.encode("utf-8")).hexdigest()[:8], 16)
    return cands[h % len(cands)]


def select_disjoint_donor_stream(
    scene_id: str,
    bank: list[tuple[str, np.ndarray]],
    *,
    min_len: int = 210,
) -> tuple[str, np.ndarray]:
    """Deterministically build a disjoint 10 Hz deranged feature stream with zero repeated/frozen frames.

    Selects primary disjoint donor `d1` identically to `select_disjoint_donor`; if `len(d1) < min_len` and
    additional distinct disjoint donors exist in `bank`, deterministically appends disjoint donor clip(s)
    until `len >= min_len` (or all disjoint donors are exhausted). Never repeats a donor or clamps frames.
    """
    target_uuid = canonical_scene_uuid(scene_id)
    seen_uuids: set[str] = set()
    for sid, _ in bank:
        u = canonical_scene_uuid(sid)
        if u in seen_uuids:
            raise RuntimeError(f"Duplicate canonical donor UUID in deranged bank: {sid!r} (uuid={u!r})")
        seen_uuids.add(u)
    cands = [(sid, arr) for sid, arr in bank if canonical_scene_uuid(sid) != target_uuid]
    if not cands:
        raise RuntimeError(f"No disjoint donor for scene={scene_id!r} (uuid={target_uuid!r})")
    h = int(hashlib.sha256(target_uuid.encode("utf-8")).hexdigest()[:8], 16)
    start_idx = h % len(cands)
    chosen_ids: list[str] = []
    chosen_arrs: list[np.ndarray] = []
    total_len = 0
    for off in range(len(cands)):
        sid, arr = cands[(start_idx + off) % len(cands)]
        chosen_ids.append(sid)
        chosen_arrs.append(arr)
        total_len += int(len(arr))
        if total_len >= int(min_len):
            break
    if len(chosen_arrs) == 1:
        return chosen_ids[0], chosen_arrs[0]
    return "+".join(chosen_ids), np.concatenate(chosen_arrs, axis=0)


def _file_sha256(p: Path | str) -> str:
    ps = str(p or "").strip()
    if not ps:
        return ""
    fp = Path(ps)
    if not fp.is_file():
        return ""
    h = hashlib.sha256()
    with fp.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _assert_unkicked_dump(rd: dict[str, Any], path: Path) -> tuple[int, np.ndarray]:
    """Validate nominal un-kicked metadata, mask, exact int counts, zero overrun, and strictly increasing 10 Hz integer timestamps."""
    kick = rd.get("kick")
    if not isinstance(kick, dict):
        raise RuntimeError(f"Replay source {path} missing required `kick` metadata dict")
    if "t0" not in kick or "dur" not in kick:
        raise RuntimeError(f"Replay source {path} `kick` metadata missing t0/dur: {kick}")
    if int(kick["t0"]) >= 0 and int(kick["dur"]) > 0:
        raise RuntimeError(f"Replay source {path} was recorded WITH an active KickPulse: {kick}")
    if "kick_active" not in rd or rd["kick_active"] is None:
        raise RuntimeError(f"Replay source {path} missing required `kick_active` mask")
    ka = np.asarray(rd["kick_active"], dtype=bool)
    if ka.ndim != 1 or len(ka) == 0 or bool(np.any(ka)):
        raise RuntimeError(f"Replay source {path} has invalid or active `kick_active` mask (not nominal)")
    if "n_ticks" not in rd or not _is_exact_int(rd["n_ticks"]) or int(rd["n_ticks"]) != len(ka):
        raise RuntimeError(f"Replay source {path} n_ticks={rd.get('n_ticks')!r} != len(kick_active)={len(ka)}")
    if "replay_overrun_ticks" not in rd or not _is_exact_int(rd["replay_overrun_ticks"]) or int(rd["replay_overrun_ticks"]) != 0:
        raise RuntimeError(f"Replay source {path} must have exact integer replay_overrun_ticks=0, got {rd.get('replay_overrun_ticks')!r}")
    if "ts_wide_us" not in rd or rd["ts_wide_us"] is None:
        raise RuntimeError(f"Replay source {path} missing required `ts_wide_us` timestamps")
    ts_raw = np.asarray(rd["ts_wide_us"])
    if ts_raw.ndim != 1 or len(ts_raw) != len(ka) or not np.issubdtype(ts_raw.dtype, np.integer):
        raise RuntimeError(f"Replay source {path} `ts_wide_us` must be 1D integer array of len {len(ka)}, got shape={ts_raw.shape} dtype={ts_raw.dtype}")
    ts = ts_raw.astype(np.int64, copy=False)
    if len(ts) >= 2:
        dt = np.diff(ts)
        if not np.all((dt >= 99_000) & (dt <= 101_000)):
            raise RuntimeError(f"Replay source {path} `ts_wide_us` violates 10 Hz cadence (100ms ± 1ms): min_dt={int(dt.min())} max_dt={int(dt.max())}")
    if "cmd_curvature" in rd and "policy_curvature" in rd:
        cc = np.asarray(rd["cmd_curvature"], dtype=np.float64)
        pc = np.asarray(rd["policy_curvature"], dtype=np.float64)
        if cc.shape != (len(ka),) or pc.shape != (len(ka),) or not (np.all(np.isfinite(cc)) and np.all(np.isfinite(pc))):
            raise RuntimeError(f"Replay source {path} has invalid cmd_curvature/policy_curvature")
        if float(np.max(np.abs(cc - pc))) > 1e-6:
            raise RuntimeError(f"Replay source {path} has contaminated nominal cmd_curvature != policy_curvature")
    if "cmd_accel" in rd and "policy_accel" in rd:
        ca = np.asarray(rd["cmd_accel"], dtype=np.float64)
        pa = np.asarray(rd["policy_accel"], dtype=np.float64)
        if ca.shape != (len(ka),) or pa.shape != (len(ka),) or not (np.all(np.isfinite(ca)) and np.all(np.isfinite(pa))):
            raise RuntimeError(f"Replay source {path} has invalid cmd_accel/policy_accel")
        if float(np.max(np.abs(ca - pa))) > 1e-6:
            raise RuntimeError(f"Replay source {path} has contaminated nominal cmd_accel != policy_accel")
    return len(ka), ts


def load_replay_z_nat(
    replay_dir: Path,
    scene_id: str,
    *,
    want_policy_sha: str | None = None,
    want_rig_canon: str | None = None,
    want_use_tele: bool | None = None,
    want_cadence: str | None = None,
    want_dtype: str | None = None,
    want_warmup_mode: str = "zero",
) -> np.ndarray:
    """Load nominal 10 Hz `z_native_10hz` dump with fail-closed provenance, cadence, shape, finiteness, and un-kicked checks."""
    rp = replay_dir / f"{scene_id}.pt"
    if not rp.is_file():
        raise FileNotFoundError(f"Missing replay dump {rp}")
    rd = torch.load(rp, map_location="cpu", weights_only=False)
    dump_sid = str(rd.get("scene_id", "")).strip()
    if canonical_scene_uuid(dump_sid) != canonical_scene_uuid(scene_id):
        raise RuntimeError(f"Replay dump scene_id mismatch: file={rp} has {dump_sid!r} != {scene_id!r}")
    n_ticks, _ = _assert_unkicked_dump(rd, rp)
    src_mode = str(rd.get("mode", "")).strip().lower()
    if src_mode != "stock_torch_fp32":
        raise RuntimeError(
            f"Replay z_native source {rp} must come from stock_torch_fp32 (exact PyTorch policy parity), got mode={src_mode!r}"
        )
    if "alpha" not in rd or isinstance(rd["alpha"], bool) or not math.isfinite(float(rd["alpha"])) or abs(float(rd["alpha"])) > 1e-6:
        raise RuntimeError(f"Replay z_native source {rp} must have alpha=0.0, got {rd.get('alpha')!r}")
    src_ext_mode = str(rd.get("ext_mode", "")).strip().lower()
    if src_ext_mode != "matched":
        raise RuntimeError(f"Replay z_native source {rp} must have ext_mode='matched', got {src_ext_mode!r}")
    if "ckpt_sha256" not in rd or str(rd["ckpt_sha256"]).strip() != "":
        raise RuntimeError(f"Replay z_native source {rp} must have empty ckpt_sha256, got {rd.get('ckpt_sha256')!r}")
    if "extra_ckpts_sha256" not in rd or list(rd["extra_ckpts_sha256"]) != []:
        raise RuntimeError(f"Replay z_native source {rp} must have empty extra_ckpts_sha256, got {rd.get('extra_ckpts_sha256')!r}")
    if "rig_canon" not in rd or not str(rd["rig_canon"]).strip():
        raise RuntimeError(f"Replay z_native source {rp} missing required rig_canon")
    if want_rig_canon and str(rd["rig_canon"]) != str(want_rig_canon):
        raise RuntimeError(f"Replay z_native rig_canon mismatch in {rp}: got {rd['rig_canon']!r}, expected {want_rig_canon!r}")
    if "use_tele" not in rd or not isinstance(rd["use_tele"], bool):
        raise RuntimeError(f"Replay z_native source {rp} missing boolean use_tele")
    if want_use_tele is not None and rd["use_tele"] != bool(want_use_tele):
        raise RuntimeError(f"Replay z_native use_tele mismatch in {rp}: got {rd['use_tele']!r}, expected {want_use_tele!r}")
    if "cadence" not in rd or not str(rd["cadence"]).strip():
        raise RuntimeError(f"Replay z_native source {rp} missing required cadence")
    if want_cadence and str(rd["cadence"]) != str(want_cadence):
        raise RuntimeError(f"Replay z_native cadence mismatch in {rp}: got {rd['cadence']!r}, expected {want_cadence!r}")
    if "dtype" not in rd or not str(rd["dtype"]).strip():
        raise RuntimeError(f"Replay z_native source {rp} missing required dtype")
    if want_dtype and str(rd["dtype"]) != str(want_dtype):
        raise RuntimeError(f"Replay z_native dtype mismatch in {rp}: got {rd['dtype']!r}, expected {want_dtype!r}")
    got_wm = str(rd.get("warmup_mode", "")).strip().lower()
    if got_wm not in ("zero", "repeat"):
        raise RuntimeError(f"Replay z_native source {rp} missing valid warmup_mode, got {rd.get('warmup_mode')!r}")
    if got_wm != str(want_warmup_mode).strip().lower():
        raise RuntimeError(f"Replay z_native warmup_mode mismatch in {rp}: got {got_wm!r}, expected {want_warmup_mode!r}")
    if want_policy_sha:
        got_psha = str(rd.get("policy_pt_sha256", "")).strip()
        if not got_psha or got_psha != want_policy_sha:
            raise RuntimeError(f"Replay z_native policy_pt_sha256 mismatch in {rp}: got {got_psha!r}, expected {want_policy_sha!r}")
    if "z_native_10hz" not in rd:
        raise RuntimeError(f"Replay dump {rp} missing z_native_10hz")
    arr = rd["z_native_10hz"].float().numpy()
    if arr.ndim != 3 or arr.shape[1] != N_TOKENS or arr.shape[2] != D_MODEL:
        raise RuntimeError(f"Replay z_native_10hz bad shape in {rp}: got {arr.shape}, expected (T, {N_TOKENS}, {D_MODEL})")
    if arr.shape[0] != n_ticks:
        raise RuntimeError(f"Replay z_native_10hz cadence length mismatch in {rp}: T={arr.shape[0]} != n_ticks={n_ticks}")
    if arr.shape[0] < N_FRAMES:
        raise RuntimeError(f"Replay z_native_10hz too short in {rp}: T={arr.shape[0]} < {N_FRAMES}")
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Replay z_native_10hz contains non-finite values in {rp}")
    return arr


def load_replay_ext(
    replay_dir: Path,
    scene_id: str,
    *,
    want_tokens: int | None = None,
    want_dim: int | None = None,
    want_mode: str = "bridge_eval",
    want_rig_canon: str | None = None,
    want_use_tele: bool | None = None,
    want_cadence: str = "dual_phase",
    want_dtype: str | None = None,
    want_encoder_spec: str | None = None,
    want_ckpt_sha: str | None = None,
    want_extra_ckpts_sha: list[str] | None = None,
    want_policy_sha: str | None = None,
    want_encoder_weights_sha: str | None = None,
    want_encoder_dtype: str | None = None,
    want_warmup_mode: str = "zero",
) -> np.ndarray:
    """Load nominal external features (`ext_10hz_live` for dual_phase, `ext_5hz_live`/`ext_feat` for single_phase)."""
    want_cad = str(want_cadence).strip().lower()
    if want_cad not in ("dual_phase", "single_phase"):
        raise RuntimeError(f"Unsupported replay cadence {want_cadence!r} (expected 'dual_phase' or 'single_phase')")
    rp = replay_dir / f"{scene_id}.pt"
    if not rp.is_file():
        raise FileNotFoundError(f"Missing replay dump {rp}")
    rd = torch.load(rp, map_location="cpu", weights_only=False)
    dump_sid = str(rd.get("scene_id", "")).strip()
    if canonical_scene_uuid(dump_sid) != canonical_scene_uuid(scene_id):
        raise RuntimeError(f"Replay ext dump scene_id mismatch: file={rp} has {dump_sid!r} != {scene_id!r}")
    n_ticks, _ = _assert_unkicked_dump(rd, rp)
    src_mode = str(rd.get("mode", "")).strip().lower()
    if src_mode != str(want_mode).strip().lower():
        raise RuntimeError(f"Replay ext capture mode mismatch in {rp}: got mode={src_mode!r}, expected {want_mode!r}")
    src_ext_mode = str(rd.get("ext_mode", "")).strip().lower()
    if src_ext_mode != "matched":
        raise RuntimeError(f"Replay ext capture ext_mode must be 'matched' in {rp}, got {src_ext_mode!r}")
    if "alpha" not in rd or isinstance(rd["alpha"], bool) or not math.isfinite(float(rd["alpha"])) or float(rd["alpha"]) < 1.0:
        raise RuntimeError(f"Replay ext capture alpha must be >= 1.0 (fully replaced) in {rp}, got {rd.get('alpha')!r}")
    got_cad = str(rd.get("cadence", "")).strip().lower()
    if got_cad != want_cad:
        raise RuntimeError(f"Replay ext cadence mismatch in {rp}: got {got_cad!r}, expected {want_cad!r}")
    if "dtype" not in rd or not str(rd["dtype"]).strip():
        raise RuntimeError(f"Replay ext source {rp} missing required dtype")
    if want_dtype and str(rd["dtype"]) != str(want_dtype):
        raise RuntimeError(f"Replay ext dtype mismatch in {rp}: got {rd['dtype']!r}, expected {want_dtype!r}")
    got_wm = str(rd.get("warmup_mode", "")).strip().lower()
    if got_wm not in ("zero", "repeat"):
        raise RuntimeError(f"Replay ext source {rp} missing valid warmup_mode, got {rd.get('warmup_mode')!r}")
    if got_wm != str(want_warmup_mode).strip().lower():
        raise RuntimeError(f"Replay ext warmup_mode mismatch in {rp}: got {got_wm!r}, expected {want_warmup_mode!r}")
    if "extra_ckpts_sha256" not in rd or not isinstance(rd["extra_ckpts_sha256"], list):
        raise RuntimeError(f"Replay ext source {rp} missing required extra_ckpts_sha256 list")
    want_extra = [] if want_extra_ckpts_sha is None else list(want_extra_ckpts_sha)
    if list(rd["extra_ckpts_sha256"]) != want_extra:
        raise RuntimeError(
            f"Replay ext extra_ckpts_sha256 mismatch in {rp}: got {rd['extra_ckpts_sha256']!r}, expected {want_extra!r}"
        )
    if want_encoder_spec:
        got_es = str(rd.get("encoder_spec", "")).strip()
        if not got_es or got_es != str(want_encoder_spec):
            raise RuntimeError(f"Replay ext encoder_spec mismatch in {rp}: got {got_es!r}, expected {want_encoder_spec!r}")
    if want_encoder_weights_sha:
        got_ew = str(rd.get("encoder_weights_sha256", "")).strip().lower()
        if not got_ew or got_ew != str(want_encoder_weights_sha).strip().lower():
            raise RuntimeError(
                f"Replay ext encoder_weights_sha256 mismatch in {rp}: got {got_ew!r}, expected {want_encoder_weights_sha!r}"
            )
    if want_encoder_dtype:
        got_ed = str(rd.get("encoder_dtype", "")).strip().lower()
        if not got_ed or got_ed != str(want_encoder_dtype).strip().lower():
            raise RuntimeError(
                f"Replay ext encoder_dtype mismatch in {rp}: got {got_ed!r}, expected {want_encoder_dtype!r}"
            )
    if want_rig_canon:
        got_rc = str(rd.get("rig_canon", "")).strip()
        if not got_rc or got_rc != str(want_rig_canon):
            raise RuntimeError(f"Replay ext rig_canon mismatch in {rp}: got {got_rc!r}, expected {want_rig_canon!r}")
    if want_use_tele is not None:
        if "use_tele" not in rd or not isinstance(rd["use_tele"], bool) or rd["use_tele"] != bool(want_use_tele):
            raise RuntimeError(f"Replay ext use_tele mismatch in {rp}: got {rd.get('use_tele')!r}, expected {want_use_tele!r}")
    if want_policy_sha:
        got_psha = str(rd.get("policy_pt_sha256", "")).strip()
        if not got_psha or got_psha != want_policy_sha:
            raise RuntimeError(f"Replay ext policy_pt_sha256 mismatch in {rp}: got {got_psha!r}, expected {want_policy_sha!r}")
    if want_ckpt_sha:
        got_csha = str(rd.get("ckpt_sha256", "")).strip()
        if not got_csha or got_csha != want_ckpt_sha:
            raise RuntimeError(f"Replay ext ckpt_sha256 mismatch in {rp}: got {got_csha!r}, expected {want_ckpt_sha!r}")
    if want_cad == "dual_phase":
        arr_t = rd.get("ext_10hz_live")
        if arr_t is None:
            raise RuntimeError(f"Replay dump {rp} missing required ext_10hz_live for dual_phase (10 Hz) replay")
        want_len = n_ticks
    else:
        arr_t = rd.get("ext_5hz_live")
        if arr_t is None:
            arr_t = rd.get("ext_feat")
        if arr_t is None:
            raise RuntimeError(f"Replay dump {rp} missing ext_5hz_live/ext_feat")
        want_len = (n_ticks + 1) // 2
    arr = arr_t.float().numpy()
    if arr.ndim != 3:
        raise RuntimeError(f"Replay ext must be 3D (T, N_tok, D), got {arr.shape} in {rp}")
    if arr.shape[0] != want_len:
        raise RuntimeError(
            f"Replay ext {want_cad} cadence length mismatch in {rp}: T={arr.shape[0]} != expected {want_len} (n_ticks={n_ticks})"
        )
    if arr.shape[0] < N_FRAMES:
        raise RuntimeError(f"Replay ext too short in {rp}: T={arr.shape[0]} < {N_FRAMES}")
    if want_tokens is not None and arr.shape[1] != int(want_tokens):
        raise RuntimeError(f"Replay ext n_tokens mismatch in {rp}: got {arr.shape[1]}, expected {want_tokens}")
    if want_dim is not None and arr.shape[2] != int(want_dim):
        raise RuntimeError(f"Replay ext dim mismatch in {rp}: got {arr.shape[2]}, expected {want_dim}")
    if not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Replay ext contains non-finite values in {rp}")
    return arr


def sample_5hz_window_from_10hz(
    buf: list[np.ndarray] | deque[np.ndarray],
    n_frames: int = N_FRAMES,
    *,
    warmup_mode: str = "zero",
) -> np.ndarray:
    """Sample exact 5 Hz (stride-2) 9-frame history from 10 Hz native features.

    Note on stock ONNX warmup parity (checked against `OpenpilotState._run_graph`):
    Stock ONNX initializes `state_feat_q` with ZEROS (`warmup_mode="zero"`), NOT repeating frame 0!
    """
    arr = list(buf)
    L = len(arr)
    if L < 1:
        raise RuntimeError("sample_5hz_window_from_10hz requires non-empty buffer")
    zero = np.zeros_like(arr[0])
    out = []
    for k in range(n_frames - 1, -1, -1):
        idx = L - 1 - 2 * k
        if idx < 0:
            out.append(zero if warmup_mode == "zero" else arr[0])
        else:
            out.append(arr[idx])
    return np.stack(out, axis=0)


def sample_delayed_5hz_window_from_10hz(
    buf: list[np.ndarray] | deque[np.ndarray],
    n_frames: int = N_FRAMES,
    *,
    delay_ticks: int = 0,
    warmup_mode: str = "zero",
) -> np.ndarray:
    """Build causal `[n_frames, ...]` 5 Hz window from 10 Hz history delayed by `delay_ticks` 10 Hz steps.

    - `delay_ticks == 0`: identical to `sample_5hz_window_from_10hz`.
    - `delay_ticks > 0`: at tick `t` (len `L = t + 1`), truncates history to `arr[:max(1, L - delay_ticks)]`
      so ticks `0..delay_ticks` see frame `0` (left-padded per `warmup_mode`) and every tick `t >= delay_ticks`
      receives the exact causal window ending at `t - delay_ticks` (`-0.1 * delay_ticks` s).
    """
    d = int(delay_ticks)
    if d < 0 or d > 15:
        raise ValueError(f"delay_ticks must be in [0, 15], got {delay_ticks!r}")
    if d == 0:
        return sample_5hz_window_from_10hz(buf, n_frames=n_frames, warmup_mode=warmup_mode)
    arr = list(buf)
    L = len(arr)
    if L < 1:
        raise RuntimeError("sample_delayed_5hz_window_from_10hz requires non-empty buffer")
    eff_len = max(1, L - d)
    return sample_5hz_window_from_10hz(arr[:eff_len], n_frames=n_frames, warmup_mode=warmup_mode)


def sample_5hz_window_from_5hz(
    buf: list[np.ndarray] | deque[np.ndarray],
    n_frames: int = N_FRAMES,
    *,
    warmup_mode: str = "zero",
) -> np.ndarray:
    """Build `[n_frames, ...]` window from a single-phase 5 Hz feature queue (zero-padded warmup)."""
    arr = list(buf)
    L = len(arr)
    if L < 1:
        raise RuntimeError("sample_5hz_window_from_5hz requires non-empty buffer")
    zero = np.zeros_like(arr[0])
    if L >= n_frames:
        return np.stack(arr[-n_frames:], axis=0)
    pad = n_frames - L
    p = zero if warmup_mode == "zero" else arr[0]
    return np.stack([p] * pad + arr, axis=0)


@dataclass
class HomotopySession:
    scene_id: str = ""
    cameras: dict[str, Any] = field(default_factory=dict)
    views: dict[str, Any] = field(default_factory=dict)
    latest_wide: tuple[int, np.ndarray, bytes] | None = None
    latest_tele: tuple[int, np.ndarray, bytes] | None = None
    last_tick_us: int = -1
    op_state: Any = None
    ext_buf: Streaming10HzTo5HzBuffer | None = None
    native_hist_10hz: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=32))
    native_hist_5hz: deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=16))
    tick_idx: int = 0
    deranged_z_nat: np.ndarray | None = None
    deranged_z_donor: str = ""
    deranged_ext: np.ndarray | None = None
    deranged_ext_donor: str = ""
    replay_z_nat: np.ndarray | None = None
    replay_ext: np.ndarray | None = None
    replay_source_len: int = 0
    replay_overrun_ticks: int = 0
    pose: Any = None
    speed: float = 0.0
    ego_ts_us: int = -1
    accel: float = 0.0
    curvature: float = 0.0
    last_tick_pose: Any = None
    last_tick_speed: float = 0.0
    last_cmd_accel: float = 0.0
    last_cmd_curvature: float = 0.0
    last_kick_on: bool = False
    drive_calls: int = 0
    duplicate_frame_drive_calls: int = 0
    drive_kicked_calls: int = 0
    drive_time_now_us: list[int] = field(default_factory=list)
    has_action: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)
    model_ms: list[float] = field(default_factory=list)
    dump_records: list[dict[str, Any]] = field(default_factory=list)


_BASE_SERVICER = egodriver_pb2_grpc.EgodriverServiceServicer if egodriver_pb2_grpc is not None else object


class HomotopyAlpaSimDriver(_BASE_SERVICER):  # type: ignore[misc]
    VALID_MODES = (
        "stock_onnx",
        "stock_torch_fp32",
        "iface_zero",
        "iface_deranged",
        "iface_identity_z",
        "iface_time_replay",
        "iface_self_blend",
        "bridge_eval",
        "bridge_collect",
        "branch_k_lora",
    )

    def __init__(self) -> None:
        self.device = "cuda"
        self.mode = os.environ.get("HOMOTOPY_MODE", "stock_onnx").strip().lower()
        if self.mode not in self.VALID_MODES:
            raise RuntimeError(f"Unknown HOMOTOPY_MODE={self.mode!r}")
        self.alpha = float(os.environ.get("HOMOTOPY_ALPHA", "1.0"))
        if not math.isfinite(self.alpha) or self.alpha < 0.0 or self.alpha > 1.0:
            raise RuntimeError(f"Invalid HOMOTOPY_ALPHA={self.alpha!r} (must be finite in [0.0, 1.0])")
        self.blend_mode = os.environ.get("HOMOTOPY_BLEND_MODE", "slerp").strip().lower()
        if self.blend_mode not in ("lerp", "norm_lerp", "slerp", "token_swap", "frame_swap", "action_blend"):
            raise RuntimeError(f"Unknown HOMOTOPY_BLEND_MODE={self.blend_mode!r}")
        self.ext_mode = os.environ.get("HOMOTOPY_EXT_MODE", "matched").strip().lower()
        if self.ext_mode not in ("matched", "deranged", "replay", "zeroed"):
            raise RuntimeError(f"Unknown HOMOTOPY_EXT_MODE={self.ext_mode!r}")
        self.dtype_str = os.environ.get("HOMOTOPY_DTYPE", "fp32").strip().lower()
        if self.dtype_str not in ("fp32", "bf16"):
            raise RuntimeError(f"Unknown HOMOTOPY_DTYPE={self.dtype_str!r}")
        self.use_tele = os.environ.get("HOMOTOPY_USE_TELE", "0") == "1"
        self.warmup_mode = os.environ.get("HOMOTOPY_WARMUP", "zero").strip().lower()
        if self.warmup_mode not in ("zero", "repeat"):
            raise RuntimeError(f"Unknown HOMOTOPY_WARMUP={self.warmup_mode!r}")
        self.kick = KickPulse.parse(os.environ.get("HOMOTOPY_KICK_SPEC", ""))
        self.self_blend_kind = os.environ.get("HOMOTOPY_SELF_BLEND_KIND", "norm_scale").strip().lower()
        self.self_blend_scale = float(os.environ.get("HOMOTOPY_SELF_BLEND_SCALE", "0.71"))
        self.dump_dir = Path(os.environ["HOMOTOPY_DUMP_DIR"]) if os.environ.get("HOMOTOPY_DUMP_DIR") else None
        self.sealed_exam = bool(os.environ.get("HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT", "").strip()) or (
            os.environ.get("HOMOTOPY_SEALED_DUMP_EXCLUSIVE", "0") == "1"
        )
        if self.sealed_exam:
            if self.mode == "stock_torch_fp32" and self.alpha != 0.0:
                raise RuntimeError(f"Sealed exam stock_torch_fp32 requires exact alpha=0.0, got {self.alpha!r}")
            if self.mode in ("bridge_eval", "iface_time_replay") and self.alpha != 1.0:
                raise RuntimeError(f"Sealed exam {self.mode} requires exact alpha=1.0 (zero native blend), got {self.alpha!r}")
        self.dump_images = os.environ.get("HOMOTOPY_DUMP_IMAGES", "1") == "1"
        self.dump_ext = os.environ.get("HOMOTOPY_DUMP_EXT", "0") == "1"
        self.dump_ext_spec = os.environ.get("HOMOTOPY_DUMP_EXT_SPEC", "").strip()
        self.replay_dir = Path(os.environ["HOMOTOPY_REPLAY_DIR"]) if os.environ.get("HOMOTOPY_REPLAY_DIR") else None
        self.deranged_cache_dir = Path(os.environ["HOMOTOPY_DERANGED_DIR"]) if os.environ.get("HOMOTOPY_DERANGED_DIR") else None
        self.ckpt_path = os.environ.get("HOMOTOPY_CKPT", "").strip()
        self.extra_ckpts = [x.strip() for x in os.environ.get("HOMOTOPY_EXTRA_CKPTS", "").split(",") if x.strip()]
        self.cadence = os.environ.get("HOMOTOPY_CADENCE", "dual_phase").strip().lower()
        if self.cadence not in ("single_phase", "dual_phase"):
            raise RuntimeError(f"Unknown HOMOTOPY_CADENCE={self.cadence!r} (expected 'dual_phase' or 'single_phase')")
        self.native_delay_ticks = int(os.environ.get("HOMOTOPY_NATIVE_DELAY_TICKS", "0"))
        if self.native_delay_ticks < 0 or self.native_delay_ticks > 15:
            raise RuntimeError(f"Invalid HOMOTOPY_NATIVE_DELAY_TICKS={self.native_delay_ticks!r} (must be in [0, 15])")
        if self.native_delay_ticks > 0:
            if self.sealed_exam:
                raise RuntimeError("REFUSED: HOMOTOPY_NATIVE_DELAY_TICKS > 0 is forbidden during sealed exam runs")
            if self.mode != "stock_torch_fp32" or self.cadence != "dual_phase":
                raise RuntimeError(
                    f"REFUSED: HOMOTOPY_NATIVE_DELAY_TICKS={self.native_delay_ticks} requires "
                    f"mode='stock_torch_fp32' and cadence='dual_phase', got mode={self.mode!r} cadence={self.cadence!r}"
                )
        self.flow_steps = int(os.environ.get("HOMOTOPY_FLOW_STEPS", "4"))
        self.flow_sigma = float(os.environ.get("HOMOTOPY_FLOW_SIGMA", "0.0"))
        self.flow_k = int(os.environ.get("HOMOTOPY_FLOW_K", "1"))
        self.rig_canon = os.environ.get("HOMOTOPY_RIG_CANON", "none").strip().lower()
        if self.rig_canon not in ("none", "yaw", "yaw0", "pai", "zero", "modelview"):
            raise RuntimeError(f"Unknown HOMOTOPY_RIG_CANON={self.rig_canon!r}")

        self.onnx_path = Path(os.environ.get("OP_ONNX", "/data/springbok/model.onnx"))
        self.slices_path = Path(os.environ.get("OP_SLICES", "/data/springbok/slices.json"))
        self.policy_pt = Path(os.environ.get("POLICY_PT", "/data/springbok/model.swft_policy_torch.pt"))
        self.code_sha256 = _compute_experiments_code_sha256()
        self.openpilot_code_sha256 = _compute_openpilot_code_sha256()
        _hex_lo = frozenset("0123456789abcdef")
        exp_code_sha = os.environ.get("HOMOTOPY_EXPECTED_CODE_SHA256", "").strip()
        if self.sealed_exam and (len(exp_code_sha) != 64 or any(c not in _hex_lo for c in exp_code_sha)):
            raise RuntimeError(
                f"Sealed exam requires exact 64-hex HOMOTOPY_EXPECTED_CODE_SHA256 at driver load, got {exp_code_sha!r}"
            )
        if exp_code_sha and self.code_sha256 != exp_code_sha:
            raise RuntimeError(
                f"Loaded code_sha256 mismatch at driver load: got {self.code_sha256!r} != expected {exp_code_sha!r}"
            )
        exp_op_sha = os.environ.get("HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256", "").strip()
        if self.sealed_exam and (len(exp_op_sha) != 64 or any(c not in _hex_lo for c in exp_op_sha)):
            raise RuntimeError(
                f"Sealed exam requires exact 64-hex HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256 at driver load, got {exp_op_sha!r}"
            )
        if exp_op_sha and self.openpilot_code_sha256 != exp_op_sha:
            raise RuntimeError(
                f"Loaded openpilot_code_sha256 mismatch at driver load: got {self.openpilot_code_sha256!r} != expected {exp_op_sha!r}"
            )
        self.policy_pt_sha256 = _file_sha256(self.policy_pt)
        if self.policy_pt_sha256 != PINNED_POLICY_PT_SHA256:
            raise RuntimeError(
                f"Frozen policy SHA-256 mismatch at driver load ({self.policy_pt}): "
                f"got {self.policy_pt_sha256!r} != pinned {PINNED_POLICY_PT_SHA256!r}"
            )
        self.ckpt_sha256 = _file_sha256(self.ckpt_path) if self.ckpt_path else ""
        exp_ckpt_sha = os.environ.get("HOMOTOPY_EXPECTED_CKPT_SHA256", "").strip().lower()
        if exp_ckpt_sha and self.ckpt_sha256 != exp_ckpt_sha:
            raise RuntimeError(
                f"Checkpoint SHA-256 mismatch at driver load ({self.ckpt_path}): "
                f"got {self.ckpt_sha256!r} != expected {exp_ckpt_sha!r}"
            )
        self.extra_ckpts_sha256 = [_file_sha256(p) for p in self.extra_ckpts]
        self.onnx_sha256 = ""
        self.slices_sha256 = ""

        # Load full PyTorch policy (on_policy + off_policy) when needed for parity/eval/bridge
        self.policy_torch = load_fairy_tale_policy_torch(self.policy_pt, device=self.device).eval()
        for p in self.policy_torch.parameters():
            p.requires_grad = False

        # Determine strictly whether native ONNX is permitted!
        # In `bridge_eval` or `branch_k_lora` at `alpha >= 1.0`, or `iface_zero`/`iface_deranged`/`iface_identity_z`/`iface_time_replay`:
        # native ONNX MUST NOT EVEN BE LOADED (replaced by TripwireNativeProvider)!
        native_forbidden = (
            self.mode in ("iface_zero", "iface_deranged", "iface_identity_z", "iface_time_replay", "branch_k_lora")
            or (self.mode == "bridge_eval" and self.alpha >= 1.0)
        )
        if native_forbidden:
            self.ort_backend: Any = TripwireNativeProvider()
            self.need_native = False
        else:
            self.onnx_sha256 = _file_sha256(self.onnx_path)
            self.slices_sha256 = _file_sha256(self.slices_path)
            if self.onnx_sha256 != PINNED_ONNX_SHA256:
                raise RuntimeError(
                    f"Native ONNX SHA-256 mismatch at driver load ({self.onnx_path}): "
                    f"got {self.onnx_sha256!r} != pinned {PINNED_ONNX_SHA256!r}"
                )
            if self.slices_sha256 != PINNED_SLICES_SHA256:
                raise RuntimeError(
                    f"Native slices.json SHA-256 mismatch at driver load ({self.slices_path}): "
                    f"got {self.slices_sha256!r} != pinned {PINNED_SLICES_SHA256!r}"
                )
            self.ort_backend = OrtBackend(str(self.onnx_path), str(self.slices_path))
            self.need_native = True

        # Optional bridge (+ optional extra ensemble bridges) + unified canonical foreign encoder
        self.bridge: torch.nn.Module | None = None
        self.extra_bridges: list[torch.nn.Module] = []
        self.encoder: CanonicalForeignEncoder | None = None
        self.encoder_spec_name = ""
        self.encoder_revision = ""
        self.encoder_weights_sha256 = ""
        self.encoder_dtype = ""
        if self.mode in ("bridge_eval", "bridge_collect", "branch_k_lora"):
            if not (self.ckpt_path and Path(self.ckpt_path).is_file()):
                raise RuntimeError(f"Missing HOMOTOPY_CKPT={self.ckpt_path!r}")
            ckpt = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
            if ckpt.get("replaces_native", False) is not True:
                raise RuntimeError("Checkpoint MUST declare replaces_native=True")
            self.encoder_spec_name = str(ckpt["encoder_spec"])
            arch = str(ckpt["arch"])
            ray_coords = ckpt["ray_coords"]
            ext_dim = int(ckpt["ext_dim"])
            if self.mode == "branch_k_lora":
                in_bridge = build_homotopy_bridge(arch, ext_dim, ray_coords)
                self.bridge = PolicyLoRAAdapterBridge(
                    self.policy_torch.on_policy, in_bridge, rank=int(ckpt.get("lora_rank", 16))
                ).to(self.device).eval()
                missing, unexpected = self.bridge.load_state_dict(ckpt["trainable_state_dict"], strict=False)
                if unexpected:
                    raise RuntimeError(f"Unexpected keys in LoRA checkpoint: {unexpected}")
                if not all(k.startswith("base_on_policy.") for k in missing):
                    raise RuntimeError(f"Missing non-base keys in LoRA checkpoint: {missing}")
            else:
                self.bridge = build_homotopy_bridge(arch, ext_dim, ray_coords).to(self.device).eval()
                self.bridge.load_state_dict(ckpt["bridge_state_dict"], strict=True)
                for ecp in self.extra_ckpts:
                    if not Path(ecp).is_file():
                        raise RuntimeError(f"Missing extra ensemble ckpt {ecp}")
                    eck = torch.load(ecp, map_location="cpu", weights_only=False)
                    if str(eck["encoder_spec"]) != self.encoder_spec_name:
                        raise RuntimeError(f"Extra ckpt encoder_spec mismatch: {eck['encoder_spec']!r} != {self.encoder_spec_name!r}")
                    if not np.allclose(np.asarray(eck["ray_coords"], dtype=np.float32), np.asarray(ray_coords, dtype=np.float32), atol=1e-5):
                        raise RuntimeError(f"Extra ckpt ray_coords mismatch in {ecp}")
                    eb = build_homotopy_bridge(str(eck["arch"]), int(eck["ext_dim"]), eck["ray_coords"]).to(self.device).eval()
                    eb.load_state_dict(eck["bridge_state_dict"], strict=True)
                    self.extra_bridges.append(eb)
            if self.ext_mode == "matched":
                self.encoder = CanonicalForeignEncoder(self.encoder_spec_name, device=self.device)
                self.encoder_revision = self.encoder.encoder_revision
                self.encoder_weights_sha256 = self.encoder.encoder_weights_sha256
                self.encoder_dtype = self.encoder.encoder_dtype
                if int(ckpt["n_ext_tokens"]) != self.encoder.spec.n_ext_tokens:
                    raise RuntimeError(
                        f"Ckpt n_ext_tokens={ckpt['n_ext_tokens']} != encoder {self.encoder.spec.n_ext_tokens}"
                    )
                if not np.allclose(np.asarray(ray_coords, dtype=np.float32), self.encoder.ray_coords, atol=1e-5):
                    raise RuntimeError("Checkpoint ray_coords do not match canonical encoder ray_coords!")
                if self.encoder.spec.use_tele and self.rig_canon != "modelview":
                    self.use_tele = True
            else:
                from experiments.vision_bridge_bench.canonical_encoders import ENCODER_SPECS

                spec = ENCODER_SPECS[self.encoder_spec_name]
                if spec.backbone == "vjepa2":
                    self.encoder_revision = VJEPA2_HF_REVISION
                    self.encoder_weights_sha256 = VJEPA2_WEIGHTS_SHA256
                    self.encoder_dtype = VJEPA2_ENCODER_DTYPE
                if int(ckpt["n_ext_tokens"]) != spec.n_ext_tokens:
                    raise RuntimeError(f"Ckpt n_ext_tokens={ckpt['n_ext_tokens']} != spec {spec.n_ext_tokens}")
                if int(ckpt["ext_dim"]) != spec.ext_dim:
                    raise RuntimeError(f"Ckpt ext_dim={ckpt['ext_dim']} != spec {spec.ext_dim}")
                if spec.use_tele and self.rig_canon != "modelview":
                    self.use_tele = True
        elif self.dump_ext_spec:
            # Optional live canonical encoder during `stock_onnx` capture (zero JPEG re-encode, 2x faster DAgger!)
            self.encoder_spec_name = self.dump_ext_spec
            self.encoder = CanonicalForeignEncoder(self.encoder_spec_name, device=self.device)
            self.encoder_revision = self.encoder.encoder_revision
            self.encoder_weights_sha256 = self.encoder.encoder_weights_sha256
            self.encoder_dtype = self.encoder.encoder_dtype
            self.dump_ext = True
            if self.encoder.spec.use_tele and self.rig_canon != "modelview":
                self.use_tele = True

        # Load deranged donor bank if needed
        self.deranged_z_bank: list[tuple[str, np.ndarray]] = []
        if self.mode == "iface_deranged" or (self.mode == "iface_self_blend" and self.self_blend_kind == "cross_scene"):
            ddir = self.deranged_cache_dir or Path("/data/world_bottleneck/stage1_20261215/cache")
            for p in sorted(glob.glob(str(ddir / "val_*.pt"))):
                d = torch.load(p, map_location="cpu", weights_only=False)
                sid = str(d.get("scene_id", "")).strip()
                if not sid:
                    raise RuntimeError(f"Deranged z donor missing required scene_id metadata: {p}")
                canonical_scene_uuid(sid)
                self.deranged_z_bank.append((sid, d["feat"].float().numpy()))
            if not self.deranged_z_bank:
                raise RuntimeError(f"No val_*.pt z_native donors in {ddir}")

        self.deranged_ext_bank: list[tuple[str, np.ndarray]] = []
        if self.mode in ("bridge_eval", "branch_k_lora") and self.ext_mode == "deranged":
            import stat as _stat_der
            if not (self.deranged_cache_dir and self.deranged_cache_dir.is_dir()):
                raise RuntimeError("Need HOMOTOPY_DERANGED_DIR for ext_mode=deranged")
            if self.sealed_exam:
                if self.deranged_cache_dir.is_symlink() or os.path.realpath(str(self.deranged_cache_dir)) != os.path.abspath(str(self.deranged_cache_dir)):
                    raise RuntimeError(f"Sealed deranged bank must not resolve through a symlink: {self.deranged_cache_dir}")
                st_bd = os.lstat(self.deranged_cache_dir)
                if not _stat_der.S_ISDIR(st_bd.st_mode) or (st_bd.st_mode & (_stat_der.S_IWUSR | _stat_der.S_IWGRP | _stat_der.S_IWOTH)):
                    raise RuntimeError(f"Sealed deranged bank directory is not frozen read-only: {self.deranged_cache_dir} ({oct(st_bd.st_mode)})")
            allowed_dev60_uuids: set[str] | None = None
            if self.cadence == "dual_phase" and self.sealed_exam:
                from experiments.vision_bridge_bench.split_guard import load_protected_splits

                prot_sp = load_protected_splits()
                allowed_dev60_uuids = {
                    canonical_scene_uuid(x) for x in (set(prot_sp["dev_60_rem"]) | set(prot_sp["m0_20"]))
                }
            seen_bank_uuids: set[str] = set()
            for p in sorted(glob.glob(str(self.deranged_cache_dir / "*.pt"))):
                p_obj = Path(p)
                if self.sealed_exam:
                    if p_obj.is_symlink() or os.path.realpath(str(p_obj)) != os.path.abspath(str(p_obj)):
                        raise RuntimeError(f"Sealed deranged donor must not resolve through a symlink: {p}")
                    st_dp = os.lstat(p_obj)
                    if not _stat_der.S_ISREG(st_dp.st_mode) or (st_dp.st_mode & (_stat_der.S_IWUSR | _stat_der.S_IWGRP | _stat_der.S_IWOTH)):
                        raise RuntimeError(f"Sealed deranged donor is not a read-only regular file: {p} ({oct(st_dp.st_mode)})")
                d = torch.load(p, map_location="cpu", weights_only=False)
                sid = str(d.get("scene_id", "")).strip()
                if not sid:
                    raise RuntimeError(f"Deranged ext donor missing required scene_id metadata: {p}")
                donor_uuid = canonical_scene_uuid(sid)
                if donor_uuid in seen_bank_uuids:
                    raise RuntimeError(f"Duplicate canonical donor UUID {donor_uuid!r} in deranged bank {self.deranged_cache_dir}")
                seen_bank_uuids.add(donor_uuid)
                if allowed_dev60_uuids is not None and donor_uuid not in allowed_dev60_uuids:
                    raise RuntimeError(
                        f"Deranged 10 Hz donor {p} (scene_id={sid!r}) is outside allowed dev-60 donor population"
                    )
                if self.cadence == "dual_phase":
                    donor_cad = str(d.get("cadence", "")).strip().lower()
                    if "ext_10hz_live" in d and d["ext_10hz_live"] is not None:
                        if donor_cad and donor_cad != "dual_phase":
                            raise RuntimeError(f"Deranged 10 Hz donor {p} has conflicting cadence={donor_cad!r}")
                        arr = d["ext_10hz_live"].float().numpy()
                    elif "ext_feat" in d and donor_cad == "dual_phase":
                        arr = d["ext_feat"].float().numpy()
                    else:
                        raise RuntimeError(
                            f"Deranged donor {p} is incompatible with dual_phase (10 Hz) mode: "
                            f"requires ext_10hz_live or ext_feat with cadence='dual_phase' (got cadence={donor_cad!r})"
                        )
                else:
                    donor_cad = str(d.get("cadence", "")).strip().lower()
                    if donor_cad == "dual_phase":
                        raise RuntimeError(f"Deranged 10 Hz donor {p} cannot be used in single_phase (5 Hz) mode")
                    arr = d["ext_feat"].float().numpy()
                if arr.ndim != 3 or arr.shape[0] < N_FRAMES or not np.all(np.isfinite(arr)):
                    raise RuntimeError(f"Deranged ext donor {p} has invalid shape/values: {arr.shape}")
                if self.cadence == "dual_phase" and self.sealed_exam and arr.shape[0] < 190:
                    raise RuntimeError(
                        f"Deranged 10 Hz donor {p} too short for sealed exam: len={arr.shape[0]} < 190"
                    )
                self.deranged_ext_bank.append((sid, arr))
            if not self.deranged_ext_bank:
                raise RuntimeError(f"No ext donors in {self.deranged_cache_dir}")

        self.sessions: dict[str, HomotopySession] = {}
        self.lock = threading.Lock()
        self.infer_lock = threading.Lock()
        self.server = None
        LOGGER.info(
            "HomotopyDriver ready: mode=%s alpha=%.3f blend=%s ext_mode=%s dtype=%s use_tele=%s need_native=%s kick=%s",
            self.mode, self.alpha, self.blend_mode, self.ext_mode, self.dtype_str, self.use_tele, self.need_native, self.kick,
        )

    def _session(self, uuid: str, context) -> HomotopySession:
        with self.lock:
            s = self.sessions.get(uuid)
        if s is None:
            context.abort(grpc.StatusCode.NOT_FOUND, f"unknown session {uuid}")
        return s

    def get_version(self, request, context):
        return API_VERSION_MESSAGE

    def shut_down(self, request, context):
        if self.server is not None:
            threading.Thread(target=lambda: self.server.stop(0.2), daemon=True).start()
        return common_pb2.Empty()

    def start_session(self, request, context):
        debug_scene_id = str(getattr(getattr(request, "debug_info", None), "scene_id", "") or "").strip()
        kick_enabled = self.kick.t0 >= 0 and self.kick.dur > 0
        needs_scene_id = (
            bool(self.deranged_z_bank or self.deranged_ext_bank)
            or self.mode in ("iface_identity_z", "iface_time_replay")
            or (self.mode in ("bridge_eval", "branch_k_lora") and self.ext_mode == "replay")
            or kick_enabled
            or (self.dump_dir is not None)
        )
        if needs_scene_id and not debug_scene_id:
            raise RuntimeError(
                "Deranged, replay, KickPulse, and dump modes require explicit request.debug_info.scene_id "
                "(refusing session_uuid fallback)"
            )
        scene_id = debug_scene_id or str(request.session_uuid)
        op_state = OpenpilotState(self.ort_backend, 1) if self.need_native else None
        ext_buf = Streaming10HzTo5HzBuffer(self.encoder, cadence=self.cadence, n_frames=N_FRAMES) if self.encoder is not None else None

        der_z, der_z_donor = None, ""
        if self.deranged_z_bank:
            der_z_donor, der_z = select_disjoint_donor(scene_id, self.deranged_z_bank)

        der_e, der_e_donor = None, ""
        if self.deranged_ext_bank:
            if self.cadence == "dual_phase":
                der_e_donor, der_e = select_disjoint_donor_stream(scene_id, self.deranged_ext_bank, min_len=210)
            else:
                der_e_donor, der_e = select_disjoint_donor(scene_id, self.deranged_ext_bank)

        rep_z = None
        rep_src_len = 0
        if self.mode in ("iface_identity_z", "iface_time_replay"):
            if self.replay_dir is None:
                raise RuntimeError(f"mode={self.mode} requires HOMOTOPY_REPLAY_DIR")
            rep_z = load_replay_z_nat(
                self.replay_dir,
                scene_id,
                want_policy_sha=self.policy_pt_sha256 or None,
                want_rig_canon=self.rig_canon,
                want_use_tele=self.use_tele,
                want_cadence=self.cadence,
                want_dtype=self.dtype_str,
                want_warmup_mode=self.warmup_mode,
            )
            rep_src_len = int(len(rep_z))

        rep_e = None
        if self.mode in ("bridge_eval", "branch_k_lora") and self.ext_mode == "replay":
            if self.replay_dir is None:
                raise RuntimeError("ext_mode=replay requires HOMOTOPY_REPLAY_DIR")
            want_tok = (
                int(getattr(self.bridge, "n_ext_tokens", getattr(getattr(self.bridge, "input_bridge", None), "n_ext_tokens", 0)))
                if self.bridge is not None
                else None
            )
            want_dim = (
                int(getattr(self.bridge, "ext_dim", getattr(getattr(self.bridge, "input_bridge", None), "ext_dim", 0)))
                if self.bridge is not None
                else None
            )
            rep_e = load_replay_ext(
                self.replay_dir,
                scene_id,
                want_tokens=want_tok or None,
                want_dim=want_dim or None,
                want_mode=self.mode,
                want_rig_canon=self.rig_canon,
                want_use_tele=self.use_tele,
                want_cadence=self.cadence,
                want_dtype=self.dtype_str,
                want_encoder_spec=self.encoder_spec_name or None,
                want_ckpt_sha=self.ckpt_sha256 or None,
                want_extra_ckpts_sha=list(self.extra_ckpts_sha256),
                want_policy_sha=self.policy_pt_sha256 or None,
                want_encoder_weights_sha=self.encoder_weights_sha256 or None,
                want_encoder_dtype=self.encoder_dtype or None,
                want_warmup_mode=self.warmup_mode,
            )
            rep_src_len = int(len(rep_e))

        s = HomotopySession(
            scene_id=scene_id,
            op_state=op_state,
            ext_buf=ext_buf,
            deranged_z_nat=der_z,
            deranged_z_donor=der_z_donor,
            deranged_ext=der_e,
            deranged_ext_donor=der_e_donor,
            replay_z_nat=rep_z,
            replay_ext=rep_e,
            replay_source_len=rep_src_len,
        )
        for cam in request.rollout_spec.vehicle.available_cameras:
            s.cameras[cam.logical_id] = cam
        if self.use_tele and TELE not in s.cameras:
            raise RuntimeError(
                f"TELE CAMERA MISSING in AlpaSim rollout_spec for scene={scene_id}! "
                f"Available={sorted(s.cameras)}. Launch with HOMOTOPY_USE_TELE=1."
            )
        with self.lock:
            self.sessions[request.session_uuid] = s
        LOGGER.info("started session %s scene=%s mode=%s", request.session_uuid, scene_id, self.mode)
        return common_pb2.SessionRequestStatus()

    def close_session(self, request, context):
        with self.lock:
            s = self.sessions.pop(request.session_uuid, None)
        if s is not None:
            if self.dump_dir is not None and s.dump_records:
                self._flush_dump(s)
            if s.model_ms:
                ms = np.array(s.model_ms)
                LOGGER.info("closed %s: %d ticks mean=%.1fms p99=%.1fms", s.scene_id, len(ms), ms.mean(), np.percentile(ms, 99))
        return common_pb2.Empty()

    def _flush_dump(self, s: HomotopySession) -> None:
        if self.dump_dir is None:
            raise RuntimeError("_flush_dump called without dump_dir")
        self.dump_dir.mkdir(parents=True, exist_ok=True)
        recs = s.dump_records
        payload: dict[str, Any] = {
            "scene_id": s.scene_id,
            "mode": self.mode,
            "ext_mode": self.ext_mode,
            "cadence": self.cadence,
            "rig_canon": self.rig_canon,
            "use_tele": bool(self.use_tele),
            "ckpt_sha256": self.ckpt_sha256,
            "extra_ckpts_sha256": list(self.extra_ckpts_sha256),
            "policy_pt_sha256": self.policy_pt_sha256,
            "onnx_sha256": self.onnx_sha256,
            "slices_sha256": self.slices_sha256,
            "code_sha256": self.code_sha256,
            "openpilot_code_sha256": self.openpilot_code_sha256,
            "alpha": self.alpha,
            "blend_mode": self.blend_mode,
            "dtype": self.dtype_str,
            "warmup_mode": self.warmup_mode,
            "native_delay_ticks": int(getattr(self, "native_delay_ticks", 0)),
            "encoder_spec": self.encoder_spec_name,
            "encoder_revision": self.encoder_revision,
            "encoder_weights_sha256": self.encoder_weights_sha256,
            "encoder_dtype": self.encoder_dtype,
            "ext_encode_calls": int(s.ext_buf.encode_calls) if s.ext_buf is not None else 0,
            "donor_z_scene": s.deranged_z_donor,
            "donor_ext_scene": s.deranged_ext_donor,
            "replay_source_len": int(s.replay_source_len),
            "replay_overrun_ticks": int(s.replay_overrun_ticks),
            "kick": {
                "t0": self.kick.t0,
                "dur": self.kick.dur,
                "dk": self.kick.dk,
                "dlat": self.kick.dlat,
                "da": self.kick.da,
                "alt_sign": self.kick.alt_sign,
                "shape": self.kick.shape,
                "sign_applied": self.kick.sign_for_scene(s.scene_id),
            },
            "n_ticks": len(recs),
            "drive_calls": int(s.drive_calls),
            "duplicate_frame_drive_calls": int(s.duplicate_frame_drive_calls),
            "drive_kicked_calls": int(s.drive_kicked_calls),
            "drive_time_now_us": np.array(s.drive_time_now_us, dtype=np.int64),
            "ts_ego_us": np.array([r["ts_ego_us"] for r in recs], dtype=np.int64),
            "ts_wide_us": np.array([r["ts_wide_us"] for r in recs], dtype=np.int64),
            "ts_tele_us": np.array([r["ts_tele_us"] for r in recs], dtype=np.int64),
            "ego_pose_xyyaw": np.array([r["ego_pose_xyyaw"] for r in recs], dtype=np.float64),
            "ego_speed": np.array([r["ego_speed"] for r in recs], dtype=np.float64),
            "policy_lat_accel": np.array([r["policy_lat_accel"] for r in recs], dtype=np.float32),
            "policy_accel": np.array([r["policy_accel"] for r in recs], dtype=np.float64),
            "policy_curvature": np.array([r["policy_curvature"] for r in recs], dtype=np.float64),
            "cmd_accel": np.array([r["cmd_accel"] for r in recs], dtype=np.float64),
            "cmd_curvature": np.array([r["cmd_curvature"] for r in recs], dtype=np.float64),
            "kick_active": np.array([r["kick_active"] for r in recs], dtype=bool),
            "action_used": np.array([r["action_used"] for r in recs], dtype=np.float32),
        }
        if recs[0].get("z_native") is not None:
            payload["z_native_10hz"] = torch.from_numpy(np.stack([r["z_native"] for r in recs], axis=0)).to(torch.float32)
        if recs[0].get("onnx_action") is not None:
            payload["onnx_action"] = torch.from_numpy(np.stack([r["onnx_action"] for r in recs], axis=0))
        if recs[0].get("onnx_plan_raw") is not None:
            payload["onnx_plan_raw"] = torch.from_numpy(np.stack([r["onnx_plan_raw"] for r in recs], axis=0))
        if recs[0].get("onnx_lead_raw") is not None:
            payload["onnx_lead_raw"] = torch.from_numpy(np.stack([r["onnx_lead_raw"] for r in recs], axis=0))
        if recs[0].get("onnx_lead_prob_raw") is not None:
            payload["onnx_lead_prob_raw"] = torch.from_numpy(np.stack([r["onnx_lead_prob_raw"] for r in recs], axis=0))
        if recs[0].get("torch_action") is not None:
            payload["torch_action"] = torch.from_numpy(np.stack([r["torch_action"] for r in recs], axis=0))
        if self.dump_ext:
            if self.encoder is None:
                raise RuntimeError("dump_ext=True requires an active canonical encoder")
            if self.cadence == "dual_phase":
                ext_all = [r["ext_cur_10hz"] for r in recs if r.get("ext_cur_10hz") is not None]
                if len(ext_all) != len(recs):
                    raise RuntimeError(
                        f"dual_phase dump_ext completeness violation on {s.scene_id}: got {len(ext_all)} != n_ticks={len(recs)}"
                    )
                payload["ext_10hz_live"] = torch.from_numpy(np.stack(ext_all, axis=0)).to(torch.float32)
                payload["ext_dim"] = int(self.encoder.spec.ext_dim)
                payload["n_ext_tokens"] = int(self.encoder.spec.n_ext_tokens)
                payload["ray_coords"] = self.encoder.ray_coords.copy()
            else:
                ext_even = [r["ext_cur_5hz"] for r in recs if r.get("ext_cur_5hz") is not None]
                if ext_even:
                    payload["ext_5hz_live"] = torch.from_numpy(np.stack(ext_even, axis=0)).to(torch.float32)
                    payload["ext_dim"] = int(self.encoder.spec.ext_dim)
                    payload["n_ext_tokens"] = int(self.encoder.spec.n_ext_tokens)
                    payload["ray_coords"] = self.encoder.ray_coords.copy()
        if self.dump_images and recs[0].get("wide_jpg") is not None:
            payload["wide_jpg"] = [r["wide_jpg"] for r in recs]
        if self.dump_images and recs[0].get("tele_jpg") is not None:
            payload["tele_jpg"] = [r["tele_jpg"] for r in recs]
        out_p = self.dump_dir / f"{s.scene_id}.pt"
        if getattr(self, "sealed_exam", False):
            import secrets as _sec_dump

            tmp_p = out_p.with_name(f".{out_p.name}.tmp.{os.getpid()}.{_sec_dump.token_hex(6)}")
            try:
                torch.save(payload, tmp_p)
                os.chmod(tmp_p, 0o444)
                try:
                    os.link(tmp_p, out_p)
                except FileExistsError as exc:
                    raise RuntimeError(
                        f"REFUSED: sealed exam dump already exists for {s.scene_id} at {out_p} (refusing overwrite)"
                    ) from exc
            finally:
                if tmp_p.exists():
                    tmp_p.unlink()
        else:
            torch.save(payload, out_p)
        LOGGER.info("Dumped %d ticks to %s", len(recs), out_p)

    def submit_image_observation(self, request, context):
        image = request.camera_image
        if image.logical_id not in (WIDE, TELE):
            return common_pb2.Empty()
        s = self._session(request.session_uuid, context)
        raw_bytes = bytes(image.image_bytes)
        bgr = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
        with s.lock:
            if image.logical_id == WIDE:
                s.latest_wide = (int(image.frame_end_us), bgr, raw_bytes)
            elif image.logical_id == TELE:
                s.latest_tele = (int(image.frame_end_us), bgr, raw_bytes)
        return common_pb2.Empty()

    def submit_egomotion_observation(self, request, context):
        s = self._session(request.session_uuid, context)
        poses = request.trajectory.poses
        dyn = request.dynamic_states
        if not poses:
            raise RuntimeError(f"Empty egomotion poses for scene={s.scene_id}")
        if len(dyn) != len(poses):
            raise RuntimeError(
                f"Synchronized egomotion violation on scene={s.scene_id}: len(dynamic_states)={len(dyn)} != len(poses)={len(poses)}"
            )
        last_pose = poses[-1]
        v = dyn[-1].linear_velocity
        spd = math.hypot(v.x, v.y)
        if not math.isfinite(spd):
            raise RuntimeError(f"Non-finite egomotion speed on scene={s.scene_id}")
        with s.lock:
            s.pose = last_pose
            s.speed = float(spd)
            s.ego_ts_us = int(last_pose.timestamp_us)
        return common_pb2.Empty()

    def submit_route(self, request, context):
        return common_pb2.Empty()

    def submit_recording_ground_truth(self, request, context):
        return common_pb2.Empty()

    def _run_on_policy(self, z_in: torch.Tensor) -> np.ndarray:
        if self.dtype_str == "bf16":
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                return self.policy_torch.on_policy(z_in)["action"][0].float().cpu().numpy()
        with torch.inference_mode():
            return self.policy_torch.on_policy(z_in.float())["action"][0].float().cpu().numpy()

    def _maybe_tick(self, s: HomotopySession, *, drive_now_us: int | None = None) -> bool:
        with s.lock:
            if s.latest_wide is None:
                return False
            ts_wide, bgr_wide, raw_wide = s.latest_wide
            if self.use_tele:
                if s.latest_tele is None:
                    return False
                ts_tele, bgr_tele, raw_tele = s.latest_tele
                check_camera_timestamp_sync(ts_wide, ts_tele)
            else:
                ts_tele, bgr_tele, raw_tele = (s.latest_tele[0], s.latest_tele[1], s.latest_tele[2]) if s.latest_tele is not None else (-1, None, None)

            if ts_wide <= s.last_tick_us:
                return False
            if drive_now_us is not None:
                lag_us = int(drive_now_us) - int(ts_wide)
                if lag_us < 0 or lag_us > 100_000:
                    raise RuntimeError(
                        f"Camera-to-drive timestamp alignment violation on scene={s.scene_id}: "
                        f"drive_now_us={drive_now_us} ts_wide_us={ts_wide} lag_us={lag_us} (expected [0, 100000])"
                    )
            s.last_tick_us = ts_wide

            cam_spec = s.cameras.get(WIDE)
            if (self.need_native or self.rig_canon == "modelview") and cam_spec is not None and ("narrow" not in s.views or s.views["narrow"].image_hw != bgr_wide.shape[:2]):
                # Both views come from WIDE (`g55.yaml` standard: 1900px wide matches narrow angular density 100%!)
                s.views["narrow"] = ModelView(cam_spec, bgr_wide.shape[:2], big=False, pitch_down_deg=PITCH_DEG)
                s.views["wide"] = ModelView(cam_spec, bgr_wide.shape[:2], big=True, pitch_down_deg=PITCH_DEG)
            v_narrow = s.views.get("narrow")
            v_wide = s.views.get("wide")
            if self.rig_canon not in ("none", "modelview"):
                from experiments.vision_bridge_bench.rig_canon import RigFthetaCanonicalizer

                if cam_spec is not None and ("canon_wide" not in s.views or s.views["canon_wide"].image_hw != bgr_wide.shape[:2]):
                    s.views["canon_wide"] = RigFthetaCanonicalizer(cam_spec, bgr_wide.shape[:2], cam_kind="wide", mode=self.rig_canon)
                tele_spec = s.cameras.get(TELE)
                if self.use_tele and bgr_tele is not None and tele_spec is not None and (
                    "canon_tele" not in s.views or s.views["canon_tele"].image_hw != bgr_tele.shape[:2]
                ):
                    s.views["canon_tele"] = RigFthetaCanonicalizer(tele_spec, bgr_tele.shape[:2], cam_kind="tele", mode=self.rig_canon)
            c_wide = s.views.get("canon_wide")
            c_tele = s.views.get("canon_tele")
            pose_snap = s.pose
            speed_snap = float(s.speed)
            ego_ts_snap = int(s.ego_ts_us)
            if drive_now_us is not None:
                if pose_snap is None or ego_ts_snap < 0:
                    raise RuntimeError(
                        f"Missing synchronized egomotion observation before drive() on scene={s.scene_id} (drive_now_us={drive_now_us})"
                    )
                ego_lag_us = int(drive_now_us) - ego_ts_snap
                if ego_lag_us < 0 or ego_lag_us > 100_000:
                    raise RuntimeError(
                        f"Egomotion-to-drive timestamp alignment violation on scene={s.scene_id}: "
                        f"drive_now_us={drive_now_us} ego_ts_us={ego_ts_snap} lag_us={ego_lag_us} (expected [0, 100000])"
                    )

        t0 = time.perf_counter()
        onnx_action = None
        onnx_plan_raw = None
        onnx_lead_raw = None
        onnx_lead_prob_raw = None
        torch_action = None
        cur_native: np.ndarray | None = None
        ext_cur_5hz: np.ndarray | None = None
        ext_cur_10hz: np.ndarray | None = None
        cur_tick_even = (s.tick_idx % 2 == 0)

        with self.infer_lock:
            # 1. Native ONNX path (ONLY when permitted — TripwireNativeProvider prevents access otherwise!)
            if self.need_native:
                if s.op_state is None or v_narrow is None or v_wide is None:
                    raise RuntimeError("Native ONNX path missing op_state or ModelView views")
                img_n = v_narrow(bgr_wide)
                img_b = v_wide(bgr_wide)
                outs = s.op_state.tick(img_n, img_b)
                if outs is None:
                    raise RuntimeError("Native ONNX returned non-finite output!")
                cur_native = s.op_state.state["state_feat_q"][-1, 0].reshape(N_TOKENS, D_MODEL).astype(np.float32)
                s.native_hist_10hz.append(cur_native)
                if cur_tick_even:
                    s.native_hist_5hz.append(cur_native)
                onnx_action = np.asarray(outs["action"][0], dtype=np.float32)
                if "plan" in outs:
                    onnx_plan_raw = np.asarray(outs["plan"][0], dtype=np.float32)
                if "lead" in outs:
                    onnx_lead_raw = np.asarray(outs["lead"][0], dtype=np.float32)
                if "lead_prob" in outs:
                    onnx_lead_prob_raw = np.asarray(outs["lead_prob"][0], dtype=np.float32)

            # 2. Compute action strictly according to `self.mode` and `self.cadence`
            if self.mode == "stock_onnx":
                if onnx_action is None:
                    raise RuntimeError("stock_onnx missing onnx_action")
                nat_9 = torch.from_numpy(sample_5hz_window_from_10hz(s.native_hist_10hz, N_FRAMES, warmup_mode=self.warmup_mode)[None]).to(self.device)
                torch_action = self._run_on_policy(nat_9)
                if self.dump_ext and s.ext_buf is not None:
                    if self.rig_canon == "modelview":
                        if v_wide is None or v_narrow is None:
                            raise RuntimeError("modelview dump_ext missing wide/narrow views")
                        ext_np = s.ext_buf.push_10hz(v_wide.preview(bgr_wide), v_narrow.preview(bgr_wide))
                    else:
                        ext_np = s.ext_buf.push_10hz(bgr_wide, bgr_tele if self.use_tele else None)
                    if self.cadence == "dual_phase":
                        ext_cur_10hz = ext_np[-1].copy()
                    elif cur_tick_even:
                        ext_cur_5hz = ext_np[-1].copy()
                act = onnx_action
            elif self.mode == "stock_torch_fp32":
                if self.cadence == "dual_phase":
                    nat_win = sample_delayed_5hz_window_from_10hz(
                        s.native_hist_10hz,
                        N_FRAMES,
                        delay_ticks=self.native_delay_ticks,
                        warmup_mode=self.warmup_mode,
                    )
                else:
                    nat_win = sample_5hz_window_from_5hz(s.native_hist_5hz, N_FRAMES, warmup_mode=self.warmup_mode)
                nat_9 = torch.from_numpy(nat_win[None]).to(self.device)
                act = self._run_on_policy(nat_9)
                torch_action = act
                if self.dump_ext and s.ext_buf is not None:
                    if self.rig_canon == "modelview":
                        if v_wide is None or v_narrow is None:
                            raise RuntimeError("modelview dump_ext missing wide/narrow views")
                        ext_np = s.ext_buf.push_10hz(v_wide.preview(bgr_wide), v_narrow.preview(bgr_wide))
                    else:
                        ext_np = s.ext_buf.push_10hz(bgr_wide, bgr_tele if self.use_tele else None)
                    if self.cadence == "dual_phase":
                        ext_cur_10hz = ext_np[-1].copy()
                    elif cur_tick_even:
                        ext_cur_5hz = ext_np[-1].copy()
            elif self.mode == "iface_zero":
                z_zero = torch.zeros(1, N_FRAMES, N_TOKENS, D_MODEL, device=self.device, dtype=torch.float32)
                act = self._run_on_policy(z_zero)
            elif self.mode == "iface_deranged":
                if s.deranged_z_nat is None:
                    raise RuntimeError("iface_deranged missing deranged_z_nat")
                k5 = min(s.tick_idx // 2, len(s.deranged_z_nat) - 1)
                if k5 < N_FRAMES - 1 and self.warmup_mode == "zero":
                    pad = N_FRAMES - 1 - k5
                    z_pad = np.zeros((pad,) + s.deranged_z_nat.shape[1:], dtype=np.float32)
                    z_win = np.concatenate([z_pad, s.deranged_z_nat[: k5 + 1]], axis=0)
                else:
                    idx = [max(0, k5 - (N_FRAMES - 1 - j)) for j in range(N_FRAMES)]
                    z_win = s.deranged_z_nat[idx]
                z_der = torch.from_numpy(z_win[None]).to(self.device)
                act = self._run_on_policy(z_der)
            elif self.mode in ("iface_identity_z", "iface_time_replay"):
                if s.replay_z_nat is None:
                    raise RuntimeError(f"mode={self.mode} missing replay_z_nat")
                if s.tick_idx >= len(s.replay_z_nat):
                    s.replay_overrun_ticks += 1
                    raise RuntimeError(
                        f"REPLAY OVERRUN on scene={s.scene_id}: tick={s.tick_idx} >= replay_z_nat len={len(s.replay_z_nat)} "
                        "(refusing silent final-frame repetition)"
                    )
                s.native_hist_10hz.append(s.replay_z_nat[s.tick_idx])
                if cur_tick_even:
                    s.native_hist_5hz.append(s.replay_z_nat[s.tick_idx])
                if self.cadence == "dual_phase":
                    rep_win = sample_5hz_window_from_10hz(s.native_hist_10hz, N_FRAMES, warmup_mode=self.warmup_mode)
                else:
                    rep_win = sample_5hz_window_from_5hz(s.native_hist_5hz, N_FRAMES, warmup_mode=self.warmup_mode)
                z_rep = torch.from_numpy(rep_win[None]).to(self.device)
                act = self._run_on_policy(z_rep)
            elif self.mode == "iface_self_blend":
                nat_9 = torch.from_numpy(sample_5hz_window_from_10hz(s.native_hist_10hz, N_FRAMES, warmup_mode=self.warmup_mode)[None]).to(self.device)
                if self.self_blend_kind == "norm_scale":
                    z_in = nat_9 * self.self_blend_scale
                elif self.self_blend_kind == "time_shift":
                    z_alt = torch.roll(nat_9, shifts=2, dims=1)
                    z_in = blend_latent(nat_9, z_alt, self.alpha, mode=self.blend_mode)
                elif self.self_blend_kind == "cross_scene":
                    if s.deranged_z_nat is None:
                        raise RuntimeError("iface_self_blend cross_scene missing deranged_z_nat")
                    k5 = min(s.tick_idx // 2, len(s.deranged_z_nat) - 1)
                    idx = [max(0, k5 - (N_FRAMES - 1 - j)) for j in range(N_FRAMES)]
                    z_alt = torch.from_numpy(s.deranged_z_nat[idx][None]).to(self.device)
                    z_in = blend_latent(nat_9, z_alt, self.alpha, mode=self.blend_mode)
                else:
                    raise ValueError(f"Unknown self_blend_kind={self.self_blend_kind!r}")
                act = self._run_on_policy(z_in)
            else:
                # bridge_eval | bridge_collect | branch_k_lora
                if self.bridge is None:
                    raise RuntimeError(f"mode={self.mode} requires initialized bridge")
                if self.ext_mode == "matched":
                    if s.ext_buf is None:
                        raise RuntimeError("ext_mode=matched requires initialized ext_buf")
                    if self.rig_canon == "modelview":
                        if v_wide is None or v_narrow is None:
                            raise RuntimeError("modelview ext_mode=matched missing wide/narrow views")
                        ext_w = v_wide.preview(bgr_wide)
                        ext_t = v_narrow.preview(bgr_wide)
                    else:
                        ext_w = c_wide(bgr_wide) if c_wide is not None else bgr_wide
                        ext_t = (c_tele(bgr_tele) if (c_tele is not None and bgr_tele is not None) else bgr_tele) if self.use_tele else None
                    ext_np = s.ext_buf.push_10hz(ext_w, ext_t)
                    if self.dump_ext:
                        if self.cadence == "dual_phase":
                            ext_cur_10hz = ext_np[-1].copy()
                        elif cur_tick_even:
                            ext_cur_5hz = ext_np[-1].copy()
                    ext_9 = torch.from_numpy(ext_np[None]).to(self.device)
                elif self.ext_mode == "deranged":
                    if s.deranged_ext is None:
                        raise RuntimeError("ext_mode=deranged missing deranged_ext")
                    if self.cadence == "dual_phase":
                        if s.tick_idx >= len(s.deranged_ext):
                            raise RuntimeError(
                                f"DERANGED DONOR OVERRUN on scene={s.scene_id}: tick={s.tick_idx} >= "
                                f"donor len={len(s.deranged_ext)} (donor={s.deranged_ext_donor}); "
                                "refusing silent final-frame repetition"
                            )
                        win = sample_5hz_window_from_10hz(
                            s.deranged_ext[: s.tick_idx + 1], N_FRAMES, warmup_mode=self.warmup_mode
                        )
                    else:
                        k5 = min(s.tick_idx // 2, len(s.deranged_ext) - 1)
                        if k5 < N_FRAMES - 1:
                            pad = N_FRAMES - 1 - k5
                            z_pad = np.zeros((pad,) + s.deranged_ext.shape[1:], dtype=np.float32)
                            win = np.concatenate([z_pad, s.deranged_ext[: k5 + 1]], axis=0)
                        else:
                            win = s.deranged_ext[k5 - N_FRAMES + 1 : k5 + 1]
                    ext_9 = torch.from_numpy(win[None]).to(self.device)
                elif self.ext_mode == "replay":
                    if s.replay_ext is None:
                        raise RuntimeError("ext_mode=replay missing replay_ext")
                    if self.cadence == "dual_phase":
                        if s.tick_idx >= len(s.replay_ext):
                            s.replay_overrun_ticks += 1
                            raise RuntimeError(
                                f"REPLAY OVERRUN on scene={s.scene_id}: tick={s.tick_idx} >= replay_ext len={len(s.replay_ext)} "
                                "(refusing silent final-frame repetition)"
                            )
                        win = sample_5hz_window_from_10hz(
                            s.replay_ext[: s.tick_idx + 1], N_FRAMES, warmup_mode=self.warmup_mode
                        )
                    else:
                        k5 = s.tick_idx // 2
                        if k5 >= len(s.replay_ext):
                            s.replay_overrun_ticks += 1
                            raise RuntimeError(
                                f"REPLAY OVERRUN on scene={s.scene_id}: k5={k5} >= replay_ext len={len(s.replay_ext)} "
                                "(refusing silent final-frame repetition)"
                            )
                        if k5 < N_FRAMES - 1:
                            pad = N_FRAMES - 1 - k5
                            z_pad = np.zeros((pad,) + s.replay_ext.shape[1:], dtype=np.float32)
                            win = np.concatenate([z_pad, s.replay_ext[: k5 + 1]], axis=0)
                        else:
                            win = s.replay_ext[k5 - N_FRAMES + 1 : k5 + 1]
                    ext_9 = torch.from_numpy(win[None]).to(self.device)
                else:
                    # zeroed
                    n_tok = int(getattr(self.bridge, "n_ext_tokens", getattr(getattr(self.bridge, "input_bridge", None), "n_ext_tokens", 512)))
                    d_ext = int(getattr(self.bridge, "ext_dim", getattr(getattr(self.bridge, "input_bridge", None), "ext_dim", 1024)))
                    ext_9 = torch.zeros(1, N_FRAMES, n_tok, d_ext, device=self.device, dtype=torch.float32)

                with torch.inference_mode():
                    if self.mode == "branch_k_lora":
                        if not isinstance(self.bridge, PolicyLoRAAdapterBridge):
                            raise RuntimeError("branch_k_lora requires PolicyLoRAAdapterBridge")
                        act = self.bridge(ext_9)["action"][0].float().cpu().numpy()
                    else:
                        if isinstance(self.bridge, FlowManifoldBridge):
                            if self.flow_k > 1 and self.flow_sigma > 0.0:
                                ex_k = ext_9.expand(self.flow_k, -1, -1, -1)
                                z_k = self.bridge.map_features(ex_k, n_steps=self.flow_steps, sigma=self.flow_sigma)
                                # On-shell K-sample medoid in action space (prevents off-shell collapse!)
                                acts_k = self.policy_torch.on_policy(z_k.float())["action"][:, :2]
                                dists = torch.cdist(acts_k, acts_k).sum(dim=-1)
                                z_pred = z_k[int(torch.argmin(dists).item()) : int(torch.argmin(dists).item()) + 1]
                            else:
                                z_pred = self.bridge.map_features(ext_9, n_steps=self.flow_steps, sigma=self.flow_sigma)
                        else:
                            z_pred = self.bridge.map_features(ext_9)
                        if self.extra_bridges:
                            zs = [z_pred] + [eb.map_features(ext_9) for eb in self.extra_bridges]
                            z_pred = torch.stack(zs, dim=0).mean(dim=0)
                        if self.alpha >= 1.0:
                            act = self._run_on_policy(z_pred)
                        else:
                            # Exact cadence-matched parity with `s.ext_buf` (10 Hz dual_phase or 5 Hz single_phase)
                            if self.cadence == "dual_phase":
                                nat_win = sample_5hz_window_from_10hz(s.native_hist_10hz, N_FRAMES, warmup_mode=self.warmup_mode)
                            else:
                                nat_win = sample_5hz_window_from_5hz(s.native_hist_5hz, N_FRAMES, warmup_mode=self.warmup_mode)
                            nat_9 = torch.from_numpy(nat_win[None]).to(self.device)
                            if self.blend_mode == "action_blend":
                                a_nat = self._run_on_policy(nat_9)
                                a_ext = self._run_on_policy(z_pred)
                                act = (1.0 - self.alpha) * a_nat + self.alpha * a_ext
                            else:
                                z_in = blend_latent(nat_9, z_pred, self.alpha, mode=self.blend_mode)
                                act = self._run_on_policy(z_in)

        s.model_ms.append((time.perf_counter() - t0) * 1e3)
        outs_act = {"action": act[None, :]}
        with s.lock:
            # Use ONE immutable `(pose_snap, speed_snap)` across action_step, kick.apply, dump record, and drive()!
            s.accel, s.curvature = action_step(outs_act, s.accel, s.curvature, speed_snap)
            pol_a, pol_k = float(s.accel), float(s.curvature)
            cmd_a, cmd_k, kick_on = self.kick.apply(s.tick_idx, s.accel, s.curvature, speed_snap, scene_id=s.scene_id)
            s.last_tick_pose = pose_snap
            s.last_tick_speed = float(speed_snap)
            s.last_cmd_accel = float(cmd_a)
            s.last_cmd_curvature = float(cmd_k)
            s.last_kick_on = bool(kick_on)
            s.has_action = True
            cur_tick = s.tick_idx
            s.tick_idx += 1

        if self.dump_dir is not None:
            if pose_snap is not None:
                px, py, pyaw = float(pose_snap.pose.vec.x), float(pose_snap.pose.vec.y), float(yaw_from_quat(pose_snap.pose.quat))
            else:
                px, py, pyaw = 0.0, 0.0, 0.0
            rec: dict[str, Any] = {
                "tick": cur_tick,
                "ts_ego_us": ego_ts_snap,
                "ts_wide_us": ts_wide,
                "ts_tele_us": ts_tele,
                "ego_pose_xyyaw": [px, py, pyaw],
                "ego_speed": float(speed_snap),
                "policy_lat_accel": float(-act[0]),
                "policy_accel": pol_a,
                "policy_curvature": pol_k,
                "cmd_accel": float(cmd_a),
                "cmd_curvature": float(cmd_k),
                "kick_active": bool(kick_on),
                "action_used": act.astype(np.float32),
                "z_native": cur_native,
                "ext_cur_5hz": ext_cur_5hz,
                "ext_cur_10hz": ext_cur_10hz,
                "onnx_action": onnx_action,
                "onnx_plan_raw": onnx_plan_raw,
                "onnx_lead_raw": onnx_lead_raw,
                "onnx_lead_prob_raw": onnx_lead_prob_raw,
                "torch_action": torch_action,
            }
            if self.dump_images:
                # Store original gRPC camera bytes directly (zero re-encode JPEG loss! Fixes QA-1 Catch #10!)
                rec["wide_jpg"] = raw_wide
                if raw_tele is not None:
                    rec["tele_jpg"] = raw_tele
            s.dump_records.append(rec)
        return True

    def drive(self, request, context):
        s = self._session(request.session_uuid, context)
        now = int(request.time_now_us)
        advanced = self._maybe_tick(s, drive_now_us=now)
        if getattr(self, "sealed_exam", False) and not advanced:
            raise RuntimeError(
                f"SEALED EXAM NON-ADVANCING DRIVE CALL on scene={s.scene_id} at time_now_us={now} "
                "(missing or stale camera frame; refusing action reuse or straight-line fallback)"
            )
        with s.lock:
            s.drive_calls += 1
            s.drive_time_now_us.append(now)
            accel, curvature, has_action = s.accel, s.curvature, s.has_action
            if advanced:
                pose, speed = s.last_tick_pose, s.last_tick_speed
                cmd_a, cmd_k, kick_delivered = s.last_cmd_accel, s.last_cmd_curvature, s.last_kick_on
            else:
                pose, speed = s.pose, s.speed
                if has_action:
                    s.duplicate_frame_drive_calls += 1
                # Never re-deliver a kick on a duplicate/stale camera frame!
                cmd_a, cmd_k, kick_delivered = accel, curvature, False
            if kick_delivered:
                s.drive_kicked_calls += 1
        if pose is None:
            pose = common_pb2.PoseAtTime(
                timestamp_us=now,
                pose=common_pb2.Pose(vec=common_pb2.Vec3(), quat=common_pb2.Quat(w=1.0)),
            )
        if not has_action:
            t = np.arange(0, HORIZON_S + 1e-9, 0.1)
            xy = np.stack([speed * t, np.zeros_like(t)], -1)
            yaw = np.zeros_like(t)
        else:
            # Matches stock `openpilot_driver/driver.py:351` EXACTLY (no extra -MAX_DECEL clamp on action path!)
            t, xy, yaw = action_in_rig(cmd_a, cmd_k, speed, HORIZON_S)

        x0, y0, yaw0 = pose.pose.vec.x, pose.pose.vec.y, yaw_from_quat(pose.pose.quat)
        c, sn = math.cos(yaw0), math.sin(yaw0)
        poses = []
        for dt_s, (xr, yr), dyaw in zip(t, xy, yaw):
            poses.append(
                common_pb2.PoseAtTime(
                    timestamp_us=now + int(round(float(dt_s) * 1e6)),
                    pose=common_pb2.Pose(
                        vec=common_pb2.Vec3(x=x0 + c * xr - sn * yr, y=y0 + sn * xr + c * yr, z=pose.pose.vec.z),
                        quat=quat_from_yaw(yaw0 + float(dyaw)),
                    ),
                )
            )
        return egodriver_pb2.DriveResponse(trajectory=common_pb2.Trajectory(poses=poses))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    port = int(os.environ.get("ALPASIM_DRIVER_PORT", "50051"))
    driver = HomotopyAlpaSimDriver()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    driver.server = server
    egodriver_pb2_grpc.add_EgodriverServiceServicer_to_server(driver, server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    LOGGER.info("homotopy_alpasim_driver listening on %d", port)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    while not stop.is_set():
        stop.wait(0.5)
    server.stop(1.0)


if __name__ == "__main__":
    main()
