#!/usr/bin/env python3
"""Analyze closed-loop KickPulse perturbation recovery from raw AlpaSim summaries and per-tick dumps.

Strictly fail-closed Milestone 2.5 adjudication:
  - Locks speed-invariant `mean_counter_lat_accel_3s` (`-sgn * (policy_lat_accel_kicked - policy_lat_accel_nom)`)
    over `[t0+1, t0+31)` (0.1s to 3.0s post-kick onset) as the single primary counter-steering endpoint,
    using raw pre-kick ISO `+left` policy lateral acceleration (`-action_used[:, 0]`, before live `1/v^2`
    division, low-speed hold, or EMA smoothing). Retains curvature response as a secondary diagnostic.
  - Requires 100% scene completeness, exact equal full-trajectory lengths, strictly increasing identical
    10 Hz `ts_wide_us` arrays, `replay_overrun_ticks == 0`, strict pre-kick parity on all arms, and
    strict full-trajectory `[0, T)` policy action parity (`<= 1e-4 m/s^2`) on all open-loop replay arms.
  - Cryptographically binds BOTH `results-summary.json` (`results_summary_sha256`) AND realized dumps
    (`dump_dir_sha256`, plus `replay_dir_sha256` for replay arms) to `run_meta.json`.
  - Requires exact PyTorch policy parity across all 4 arms (`stock_torch_fp32` for Native live/nominal,
    `iface_time_replay` for Native replay, `bridge_eval` for Graft live/replay), locks conditioning to
    the archived 48-scene Native manifest, and gates live counter-steering against BOTH zero AND replay.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.vision_bridge_bench.canonical_encoders import VJEPA2_ENCODER_DTYPE, VJEPA2_WEIGHTS_SHA256
from experiments.vision_bridge_bench.homotopy_driver import KickPulse, canonical_scene_uuid
from experiments.vision_bridge_bench.split_guard import load_protected_splits, scene_list_sha256
from scripts.aggregate_results import (
    _extract_bool_passed,
    compare_arms,
    load_arm_rollouts,
    paired_bootstrap_ci,
    summarize_rollouts,
)

REGISTERED_KICK_SPEC = "t0=30,dur=8,dlat=1.5,alt_sign=1"
REGISTERED_GRAFT_CKPT_SHA256 = "7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409"  # MV962 s7
REGISTERED_GRAFT_SEED_SHA256S = {
    "s42": "6a820ab3f10eeaa4c530b21757d6996e7b52d25e4da79bf77405e8ff88021eae",
    "s7": "7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409",
    "s1337": "e1068a7a02f6d330145b0ed1027ac3143ccc94b32eab6582286c7a0895efbcf5",
}
REGISTERED_POLICY_PT_SHA256 = "169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8"  # Frozen Springbok.on_policy
REGISTERED_ONNX_SHA256 = "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"       # Frozen Springbok model.onnx
REGISTERED_SLICES_SHA256 = "9ef1c9ddf8eb143c05b91973a0f13dc157a24987640928d57ac5c870efa61d52"     # Frozen Springbok slices.json
REGISTERED_ENCODER_REVISION = "4aa02df83918538fc21cfaf576382fa20e489a80"
REGISTERED_ENCODER_WEIGHTS_SHA256 = VJEPA2_WEIGHTS_SHA256  # Pinned V-JEPA 2-ViT-L rev 4aa02df8...
REGISTERED_ENCODER_DTYPE = VJEPA2_ENCODER_DTYPE            # Frozen V-JEPA 2 runs fp16 (matches offline training cache); bridge + policy run fp32
PINNED_MANIFEST_SHA256 = {
    "mv962_train_scenes.txt": "1c7b6a71c0f8e02087cb95001cac904f1f6b4ee678141ff379f86fc6d4050806",
    "native_dev60_pass48_scenes.txt": "77646e2ade40359f1d9aa169a057d06c17d31749a19d72e8753d6daa74f78d24",
    "nurec_curated_train_decision_v2.json": "c8b071fff68bac248349699632ab6351f097258d89fff0cad794fc1b9e2d30ed",
    "nurec_splits_v1.json": "5bab344f0438dfa4a8ac642741217e358600f64cda3278950a6cd69b0b62f8d6",
}
REGISTERED_MANIFESTS_SHA256 = "241a1d62eb48d1e77c08e91537d17f373fbf41293281765663ed5a595b3938f8"
REGISTERED_NATIVE_PASS48_MANIFEST = ROOT / "manifests" / "native_dev60_pass48_scenes.txt"
REGISTERED_NATIVE_PASS48_SHA256 = "c3c5057bee301c3eb838ea4947d5510c5950c4a1758cf08ef66991f646625316"


def _verify_local_manifests_sha256(manifests_dir: Path = ROOT / "manifests") -> str:
    """Recompute and enforce all 4 pinned local manifests and their combined digest before deriving any split population."""
    h = hashlib.sha256()
    for fname, want in sorted(PINNED_MANIFEST_SHA256.items()):
        fp = manifests_dir / fname
        if not fp.is_file():
            raise RuntimeError(f"Missing pinned local manifest {fp}")
        raw = fp.read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            raise RuntimeError(f"Pinned local manifest SHA-256 mismatch for {fp}: got {got} != {want}")
        h.update(fname.encode("utf-8"))
        h.update(raw)
    digest = h.hexdigest()
    if digest != REGISTERED_MANIFESTS_SHA256:
        raise RuntimeError(f"Combined local manifests_sha256 mismatch: got {digest} != {REGISTERED_MANIFESTS_SHA256}")
    return digest


def _compute_local_snapshot_sha256(root: Path = ROOT) -> tuple[str, str, str]:
    """Compute (code_sha256, manifests_sha256, snapshot_sha256) over experiments + 4 pinned manifests + scripts."""
    exp_root = root / "experiments"
    if not exp_root.is_dir():
        raise RuntimeError(f"Missing experiments directory under {root}")
    hc = hashlib.sha256()
    for fp in sorted(list(exp_root.rglob("*.py")) + list(exp_root.rglob("*.sh"))):
        if "__pycache__" in fp.parts:
            continue
        hc.update(fp.relative_to(exp_root).as_posix().encode("utf-8"))
        hc.update(fp.read_bytes())
    code_sha = hc.hexdigest()
    man_sha = _verify_local_manifests_sha256(root / "manifests")
    sc_root = root / "scripts"
    if not sc_root.is_dir():
        raise RuntimeError(f"Missing scripts directory under {root}")
    hs = hashlib.sha256()
    hs.update(b"code:")
    hs.update(code_sha.encode("utf-8"))
    hs.update(b"manifests:")
    hs.update(man_sha.encode("utf-8"))
    for fp in sorted(list(sc_root.rglob("*.py")) + list(sc_root.rglob("*.sh"))):
        if "__pycache__" in fp.parts:
            continue
        hs.update(fp.relative_to(sc_root).as_posix().encode("utf-8"))
        hs.update(fp.read_bytes())
    return code_sha, man_sha, hs.hexdigest()


def _extract_expected_gate2_tests(root: Path = ROOT) -> set[str]:
    test_file = root / "experiments" / "vision_bridge_bench" / "tests" / "test_homotopy_invariants.py"
    if not test_file.is_file():
        raise RuntimeError(f"Missing Gate 2 test file: {test_file}")
    tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
    names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
    }
    if not names:
        raise RuntimeError(f"No top-level test_* functions found in {test_file}")
    return names


def _load_gate2_approved_snapshot(root: Path = ROOT) -> tuple[str, str, str]:
    """Fail closed unless live local (code, manifests, scripts) AND full-suite test set match Gate-2-approved results/gate2_cpu_invariants.json."""
    code_sha, man_sha, snap_sha = _compute_local_snapshot_sha256(root)
    g2_p = root / "results" / "gate2_cpu_invariants.json"
    if not g2_p.is_file():
        raise RuntimeError(f"Missing Gate 2 approval artifact {g2_p}; run scripts/run_gate2_cpu_invariants.py first")
    g2 = json.loads(g2_p.read_text(encoding="utf-8"))
    rc = g2.get("pytest_returncode")
    if type(rc) is not int or rc != 0:
        raise RuntimeError(f"Gate 2 artifact {g2_p} did not pass (pytest_returncode={rc!r})")
    hex_lower = frozenset("0123456789abcdef")
    for k, want in (("code_sha256", code_sha), ("manifests_sha256", man_sha), ("snapshot_sha256", snap_sha)):
        got = g2.get(k)
        if not isinstance(got, str) or len(got) != 64 or any(c not in hex_lower for c in got) or got != want:
            raise RuntimeError(
                f"Live local repo {k} ({want[:16]}) != Gate-2-approved {g2_p.name} ({got!r}); re-run scripts/run_gate2_cpu_invariants.py"
            )
    expected_tests = _extract_expected_gate2_tests(root)
    raw_names = g2.get("pytest_test_names")
    raw_count = g2.get("pytest_tests_executed")
    if (
        not isinstance(raw_names, list)
        or not all(isinstance(x, str) and x for x in raw_names)
        or len(raw_names) != len(set(raw_names))
        or set(raw_names) != expected_tests
    ):
        raise RuntimeError(
            f"Gate 2 artifact {g2_p.name} missing full-suite pytest_test_names evidence "
            f"(expected {len(expected_tests)} tests, got {raw_names!r})"
        )
    if type(raw_count) is not int or raw_count != len(expected_tests):
        raise RuntimeError(
            f"Gate 2 artifact {g2_p.name} pytest_tests_executed={raw_count!r} != expected {len(expected_tests)}"
        )
    g2_op = g2.get("openpilot_code_sha256")
    if not isinstance(g2_op, str) or len(g2_op) != 64 or any(c not in hex_lower for c in g2_op):
        raise RuntimeError(
            f"Gate 2 artifact {g2_p.name} missing valid 64-hex openpilot_code_sha256 ({g2_op!r}); re-run scripts/run_gate2_cpu_invariants.py"
        )
    return code_sha, man_sha, snap_sha


def _load_gate2_approved_openpilot_sha(root: Path = ROOT) -> str:
    """Return Gate-2-approved 64-hex openpilot_code_sha256 after validating full Gate 2 snapshot agreement."""
    _load_gate2_approved_snapshot(root)
    g2 = json.loads((root / "results" / "gate2_cpu_invariants.json").read_text(encoding="utf-8"))
    return str(g2["openpilot_code_sha256"])


def _load_registered_native_pass48(manifest_path: Path = REGISTERED_NATIVE_PASS48_MANIFEST) -> list[str]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing locked Native 48-scene manifest: {manifest_path}")
    raw = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scenes = sorted(set(raw))
    if len(raw) != 48 or len(scenes) != 48:
        raise RuntimeError(f"Locked Native manifest {manifest_path} must have 48 unique scenes, got raw={len(raw)} unique={len(scenes)}")
    got_sha = scene_list_sha256(scenes)
    if got_sha != REGISTERED_NATIVE_PASS48_SHA256:
        raise RuntimeError(
            f"Locked Native 48-scene manifest SHA mismatch: {got_sha} != {REGISTERED_NATIVE_PASS48_SHA256}"
        )
    return scenes


def _validate_registered_conditioning(
    *,
    condition_on_nominal: str,
    native_arm: str,
    dump_spec_map: dict[str, tuple[Path, str]],
    fresh_native_pass_scenes: list[str],
    expected_pass48: list[str] | None = None,
    max_sym_diff: int = 2,
) -> tuple[list[str], dict[str, Any]]:
    """Lock conditioning to the archived 48-scene Native manifest and cross-check fresh stock_torch_fp32 passes."""
    native_nom = dump_spec_map[native_arm][1]
    if condition_on_nominal != native_nom:
        raise RuntimeError(
            f"REFUSED: --condition-on-nominal ({condition_on_nominal!r}) must be the Native nominal arm "
            f"({native_nom!r}), never graft or another arm"
        )
    want = sorted(expected_pass48) if expected_pass48 is not None else _load_registered_native_pass48()
    fresh = sorted(set(fresh_native_pass_scenes))
    dropped = sorted(set(want) - set(fresh))
    added = sorted(set(fresh) - set(want))
    sym_diff = len(dropped) + len(added)
    if sym_diff > max_sym_diff:
        raise RuntimeError(
            f"REFUSED: Fresh Native nominal-pass membership diverges excessively from locked 48-scene manifest "
            f"(sym_diff={sym_diff} > {max_sym_diff}; fresh={len(fresh)} locked={len(want)}; "
            f"dropped={dropped[:5]} added={added[:5]})"
        )
    audit = {
        "locked_manifest_count": len(want),
        "locked_manifest_sha256": scene_list_sha256(want),
        "fresh_native_pass_count": len(fresh),
        "fresh_native_pass_sha256": scene_list_sha256(fresh),
        "sym_diff_count": sym_diff,
        "dropped_vs_locked48": dropped,
        "added_vs_locked48": added,
    }
    return want, audit


_HEX_CHARS = frozenset("0123456789abcdef")


def _require_sha256_hex(val: Any, label: str) -> str:
    """Validate that `val` is a canonical 64-character lowercase hexadecimal SHA-256 string (no normalization)."""
    if not isinstance(val, str) or len(val) != 64 or any(c not in _HEX_CHARS for c in val):
        raise RuntimeError(f"Invalid SHA-256 digest (noncanonical) for {label}: {val!r} (expected exact 64-char lowercase hex)")
    return val


def _is_exact_int(val: Any) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, bool)


def _require_strict_bool(val: Any, label: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{label} must be strict bool, got {val!r} ({type(val).__name__})")
    return val


def _signed_lateral_err_m(
    pose_kicked: np.ndarray,
    pose_nom: np.ndarray,
    sgn: float,
) -> np.ndarray:
    """Progress-invariant signed cross-track distance (m) from each kicked pose to the nominal polyline.

    Projects every kicked `(x, y)` onto every segment `[Q_j, Q_{j+1}]` of `pose_nom[:, :2]` (clamped to `[0, 1]`),
    takes the globally closest point `Q*` on the nominal trajectory, and signs the Euclidean cross-track distance
    by the nominal left normal times `sgn`. Prevents longitudinal braking lag on curves from masquerading as
    lateral recovery!
    """
    pts = np.asarray(pose_kicked[:, :2], dtype=np.float64)  # (T, 2)
    raw_xy = np.asarray(pose_nom[:, :2], dtype=np.float64)  # (M, 2)
    raw_yaw = np.asarray(pose_nom[:, 2], dtype=np.float64)  # (M,)
    # Deduplicate consecutive stationary poses (start, middle, or terminal stops) so every polyline segment
    # has strictly positive length and terminal-stop poses map cleanly to the true polyline endpoint!
    keep = [0]
    for i in range(1, len(raw_xy)):
        if float(np.hypot(raw_xy[i, 0] - raw_xy[keep[-1], 0], raw_xy[i, 1] - raw_xy[keep[-1], 1])) > 1e-6:
            keep.append(i)
    nom_xy = raw_xy[keep]
    nom_yaw = raw_yaw[keep]
    if len(nom_xy) < 2:
        dx = pts[:, 0] - nom_xy[0, 0]
        dy = pts[:, 1] - nom_xy[0, 1]
        return sgn * (-np.sin(nom_yaw[0]) * dx + np.cos(nom_yaw[0]) * dy)

    a = nom_xy[:-1]  # (S, 2)
    b = nom_xy[1:]   # (S, 2)
    ab = b - a       # (S, 2)
    ab_len2 = np.sum(ab * ab, axis=1)  # (S,)
    safe_len2 = np.where(ab_len2 > 1e-12, ab_len2, 1.0)

    # Vectorized point-to-segment projections: (T, S, 2)
    ap = pts[:, None, :] - a[None, :, :]
    t_proj = np.sum(ap * ab[None, :, :], axis=2) / safe_len2[None, :]
    t_proj = np.where(ab_len2[None, :] > 1e-12, np.clip(t_proj, 0.0, 1.0), 0.0)
    closest = a[None, :, :] + t_proj[:, :, None] * ab[None, :, :]
    diff = pts[:, None, :] - closest
    dist2 = np.sum(diff * diff, axis=2)  # (T, S)
    best_seg = np.argmin(dist2, axis=1)  # (T,)
    idx_t = np.arange(len(pts))
    best_t = t_proj[idx_t, best_seg]     # (T,)
    best_diff = diff[idx_t, best_seg]    # (T, 2)
    best_dist = np.sqrt(np.maximum(dist2[idx_t, best_seg], 0.0))

    # Left normal at closest segment (use segment tangent when non-degenerate, else nominal pose yaw)
    seg_ab = ab[best_seg]
    seg_len = np.sqrt(np.maximum(ab_len2[best_seg], 0.0))
    tx = np.where(seg_len > 1e-6, seg_ab[:, 0] / np.where(seg_len > 1e-6, seg_len, 1.0), np.cos(nom_yaw[best_seg]))
    ty = np.where(seg_len > 1e-6, seg_ab[:, 1] / np.where(seg_len > 1e-6, seg_len, 1.0), np.sin(nom_yaw[best_seg]))
    lat_proj = -ty * best_diff[:, 0] + tx * best_diff[:, 1]
    side_sign = np.where(lat_proj < 0.0, -1.0, 1.0)
    # At polyline endpoints, project purely onto the local endpoint normal so longitudinal overshoot never inflates lateral error!
    at_endpoint = ((best_seg == 0) & (best_t <= 1e-12)) | ((best_seg == (len(a) - 1)) & (best_t >= 1.0 - 1e-12))
    signed_err = np.where(at_endpoint, lat_proj, side_sign * best_dist)
    return sgn * signed_err


def _require_1d_finite(d: dict[str, Any], key: str, path: Path) -> np.ndarray:
    if key not in d or d[key] is None:
        raise RuntimeError(f"Dump {path} missing required `{key}` array")
    arr = np.asarray(d[key], dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0 or not np.all(np.isfinite(arr)):
        raise RuntimeError(f"Dump {path} has invalid `{key}` array: shape={arr.shape}")
    return arr


def _validate_nominal_dump(nd: dict[str, Any], path: Path, expected_scene_id: str) -> int:
    nsid = str(nd.get("scene_id", "")).strip()
    if canonical_scene_uuid(nsid) != canonical_scene_uuid(expected_scene_id):
        raise RuntimeError(f"Nominal dump UUID mismatch in {path}: {nsid!r} != {expected_scene_id!r}")
    nk = nd.get("kick")
    if not isinstance(nk, dict) or "t0" not in nk or "dur" not in nk:
        raise RuntimeError(f"Nominal dump {path} missing required `kick` metadata dict")
    if int(nk["t0"]) >= 0 and int(nk["dur"]) > 0:
        raise RuntimeError(f"Nominal dump {path} has active kick metadata: {nk}")
    if "kick_active" not in nd or nd["kick_active"] is None:
        raise RuntimeError(f"Nominal dump {path} missing required `kick_active` array")
    ka = np.asarray(nd["kick_active"], dtype=bool)
    if ka.ndim != 1 or len(ka) == 0 or bool(np.any(ka)):
        raise RuntimeError(f"Nominal dump {path} has invalid or active `kick_active` ticks")
    if "n_ticks" not in nd or not _is_exact_int(nd["n_ticks"]) or int(nd["n_ticks"]) != len(ka):
        raise RuntimeError(f"Nominal dump {path} n_ticks={nd.get('n_ticks')!r} != len(kick_active)={len(ka)}")
    if "replay_overrun_ticks" not in nd:
        raise RuntimeError(f"Nominal dump {path} missing required `replay_overrun_ticks` metadata")
    raw_nov = nd["replay_overrun_ticks"]
    if not _is_exact_int(raw_nov) or int(raw_nov) != 0:
        raise RuntimeError(f"Nominal dump {path} invalid replay_overrun_ticks={raw_nov!r} (expected exact 0)")
    # Verify un-kicked nominal command purity (prevents contaminated nominal controls with hidden kick injection!)
    ncmd_k = _require_1d_finite(nd, "cmd_curvature", path)
    npol_k = _require_1d_finite(nd, "policy_curvature", path)
    ncmd_a = _require_1d_finite(nd, "cmd_accel", path)
    npol_a = _require_1d_finite(nd, "policy_accel", path)
    if not (len(ncmd_k) == len(npol_k) == len(ncmd_a) == len(npol_a) == len(ka)):
        raise RuntimeError(f"Nominal dump {path} command/policy array length mismatch vs n_ticks={len(ka)}")
    max_nom_dk = float(np.max(np.abs(ncmd_k - npol_k)))
    max_nom_da = float(np.max(np.abs(ncmd_a - npol_a)))
    if max_nom_dk > 1e-6 or max_nom_da > 1e-6:
        raise RuntimeError(
            f"Contaminated nominal dump {path}: cmd != policy (max_dk={max_nom_dk:.6g}, max_da={max_nom_da:.6g})"
        )
    # Verify exact 1:1 drive()-to-tick cadence with zero duplicate-frame or kicked drive() calls
    for dkey, want_val in (("drive_calls", len(ka)), ("duplicate_frame_drive_calls", 0), ("drive_kicked_calls", 0)):
        if dkey not in nd or not _is_exact_int(nd[dkey]) or int(nd[dkey]) != want_val:
            raise RuntimeError(f"Nominal dump {path} invalid {dkey}={nd.get(dkey)!r} (expected exact {want_val})")
    if "drive_time_now_us" not in nd or nd["drive_time_now_us"] is None:
        raise RuntimeError(f"Nominal dump {path} missing required `drive_time_now_us` array")
    dts_n = np.asarray(nd["drive_time_now_us"])
    if dts_n.ndim != 1 or len(dts_n) != len(ka) or not np.issubdtype(dts_n.dtype, np.integer):
        raise RuntimeError(f"Nominal dump {path} invalid `drive_time_now_us`: shape={dts_n.shape} dtype={dts_n.dtype}")
    if len(dts_n) >= 2:
        ddt = np.diff(dts_n.astype(np.int64, copy=False))
        if not np.all((ddt >= 99_000) & (ddt <= 101_000)):
            raise RuntimeError(f"Nominal dump {path} `drive_time_now_us` violates 10 Hz cadence: min={int(ddt.min())} max={int(ddt.max())}")
    if "ts_wide_us" in nd and nd["ts_wide_us"] is not None:
        ts_n_chk = np.asarray(nd["ts_wide_us"])
        if ts_n_chk.ndim == 1 and len(ts_n_chk) == len(ka) and np.issubdtype(ts_n_chk.dtype, np.integer):
            lag_n = dts_n.astype(np.int64, copy=False) - ts_n_chk.astype(np.int64, copy=False)
            if not np.all((lag_n >= 0) & (lag_n <= 100_000)):
                raise RuntimeError(
                    f"Nominal dump {path} camera-to-drive alignment violation: lag_us in [{int(lag_n.min())}, {int(lag_n.max())}] (expected [0, 100000])"
                )
    if "ts_ego_us" not in nd or nd["ts_ego_us"] is None:
        raise RuntimeError(f"Nominal dump {path} missing required `ts_ego_us` array")
    ets_n = np.asarray(nd["ts_ego_us"])
    if ets_n.ndim != 1 or len(ets_n) != len(ka) or not np.issubdtype(ets_n.dtype, np.integer):
        raise RuntimeError(f"Nominal dump {path} invalid `ts_ego_us`: shape={ets_n.shape} dtype={ets_n.dtype}")
    if len(ets_n) >= 2:
        edt = np.diff(ets_n.astype(np.int64, copy=False))
        if not np.all((edt >= 99_000) & (edt <= 101_000)):
            raise RuntimeError(f"Nominal dump {path} `ts_ego_us` violates 10 Hz cadence: min={int(edt.min())} max={int(edt.max())}")
    elag_n = dts_n.astype(np.int64, copy=False) - ets_n.astype(np.int64, copy=False)
    if not np.all((elag_n >= 0) & (elag_n <= 100_000)):
        raise RuntimeError(
            f"Nominal dump {path} egomotion-to-drive alignment violation: lag_us in [{int(elag_n.min())}, {int(elag_n.max())}] (expected [0, 100000])"
        )
    return len(ka)


def _kick_sig_from_pulse(kp: KickPulse) -> tuple[Any, ...]:
    return (int(kp.t0), int(kp.dur), round(float(kp.dk), 8), round(float(kp.dlat), 8), round(float(kp.da), 8), int(kp.alt_sign))


def _dir_sha256_from_file_digests(file_shas: dict[str, str], scenes: list[str]) -> str:
    """Compute exact directory digest matching `_dir_scenes_sha256` strictly from already-consumed file SHA-256 digests."""
    dh = hashlib.sha256()
    for sid in sorted(scenes):
        if sid not in file_shas:
            raise RuntimeError(f"Missing consumed dump digest for scene {sid}")
        fsha = _require_sha256_hex(file_shas[sid], f"consumed dump {sid}.pt sha256")
        dh.update(f"{sid}.pt".encode("utf-8"))
        dh.update(fsha.encode("utf-8"))
    return dh.hexdigest()


def _verify_consumed_dump_digests(
    ps: dict[str, dict[str, Any]],
    *,
    kicked_metas: list[dict[str, Any]],
    nom_metas: list[dict[str, Any]],
    arm_name: str,
) -> None:
    """Authenticate that the exact dump bytes consumed during scoring match run_meta dump_dir_sha256 & replay_dir_sha256."""
    k_shas = {sid: str(row.get("kicked_file_sha256", "")) for sid, row in ps.items()}
    n_shas = {sid: str(row.get("nom_file_sha256", "")) for sid, row in ps.items()}
    for km in kicked_metas:
        m_scenes = sorted(str(x) for x in km.get("scenes", []))
        if not m_scenes:
            raise RuntimeError(f"Kicked shard run_meta for {arm_name!r} missing scenes list")
        want_k = _require_sha256_hex(km.get("dump_dir_sha256"), f"{arm_name} dump_dir_sha256")
        got_k = _dir_sha256_from_file_digests(k_shas, m_scenes)
        if got_k != want_k:
            raise RuntimeError(
                f"Consumed kicked dump bytes for {arm_name!r} diverged from run_meta dump_dir_sha256: "
                f"consumed={got_k[:16]} != meta={want_k[:16]}"
            )
        is_replay_arm = (
            str(km.get("mode", "")).strip().lower() in ("iface_time_replay", "iface_identity_z")
            or str(km.get("ext_mode", "")).strip().lower() == "replay"
        )
        if is_replay_arm:
            want_rep = _require_sha256_hex(km.get("replay_dir_sha256"), f"{arm_name} replay_dir_sha256")
            got_rep = _dir_sha256_from_file_digests(n_shas, m_scenes)
            if got_rep != want_rep:
                raise RuntimeError(
                    f"Consumed nominal replay dump bytes for {arm_name!r} diverged from run_meta replay_dir_sha256: "
                    f"consumed={got_rep[:16]} != meta={want_rep[:16]}"
                )
    for nm in nom_metas:
        n_scenes = sorted(str(x) for x in nm.get("scenes", []))
        if not n_scenes:
            raise RuntimeError(f"Nominal shard run_meta paired with {arm_name!r} missing scenes list")
        want_n = _require_sha256_hex(nm.get("dump_dir_sha256"), f"{arm_name} nominal dump_dir_sha256")
        got_n = _dir_sha256_from_file_digests(n_shas, n_scenes)
        if got_n != want_n:
            raise RuntimeError(
                f"Consumed nominal dump bytes paired with {arm_name!r} diverged from nominal run_meta dump_dir_sha256: "
                f"consumed={got_n[:16]} != meta={want_n[:16]}"
            )


def _assert_no_symlink_ancestors(p: Path, label: str) -> None:
    if p.is_symlink() or os.path.realpath(str(p)) != os.path.abspath(str(p)):
        raise RuntimeError(f"Refusing symlinked path (or symlinked ancestor) for {label}: {p}")


def _dir_scenes_sha256(dump_dir: Path, scenes: list[str]) -> str:
    _assert_no_symlink_ancestors(dump_dir, f"dump directory {dump_dir}")
    dh = hashlib.sha256()
    for sid in sorted(scenes):
        fp = dump_dir / f"{sid}.pt"
        if fp.is_symlink():
            raise RuntimeError(f"Refusing symlinked dump file {fp} during provenance binding")
        if not fp.is_file():
            raise FileNotFoundError(f"Missing dump file {fp} during provenance binding")
        dh.update(fp.name.encode("utf-8"))
        ch = hashlib.sha256()
        with fp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                ch.update(chunk)
        dh.update(ch.hexdigest().encode("utf-8"))
    return dh.hexdigest()


def _bind_arm_run_meta(
    run_dirs: list[Path],
    *,
    expected_kick_spec: str,
    dump_dir: Path,
    nominal_dump_dir: Path | None = None,
    nominal_run_metas: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Cryptographically bind rollout run_meta.json to results-summary.json, kick_spec, dump bytes, and replay path/bytes."""
    _assert_no_symlink_ancestors(dump_dir, f"dump_dir {dump_dir}")
    if nominal_dump_dir is not None:
        _assert_no_symlink_ancestors(nominal_dump_dir, f"nominal_dump_dir {nominal_dump_dir}")
    want_kick = _kick_sig_from_pulse(KickPulse.parse(expected_kick_spec))
    nom_dump_dirs_meta: set[str] | None = None
    if nominal_run_metas is not None:
        nom_dump_dirs_meta = set()
        for nm in nominal_run_metas:
            nd_val = nm.get("dump_dir")
            if not isinstance(nd_val, str) or not nd_val or nd_val != nd_val.strip():
                raise RuntimeError(f"Nominal shard run_meta has invalid/noncanonical dump_dir={nd_val!r}")
            nom_dump_dirs_meta.add(nd_val)
        if len(nom_dump_dirs_meta) != 1:
            raise RuntimeError(f"Nominal shards disagree on dump_dir: {sorted(nom_dump_dirs_meta)}")
    metas: list[dict[str, Any]] = []
    for d in run_dirs:
        _assert_no_symlink_ancestors(d, f"shard directory {d}")
        mp = d / "run_meta.json"
        if mp.is_symlink():
            raise RuntimeError(f"Refusing symlinked run_meta.json {mp} during provenance binding")
        if not mp.is_file():
            raise FileNotFoundError(f"Missing run_meta.json in {d} (cannot bind provenance)")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        sim_d = d / "sim"
        agg_d = sim_d / "aggregate"
        if sim_d.is_symlink() or agg_d.is_symlink():
            raise RuntimeError(f"Refusing symlinked sim/aggregate path under {d}")
        res_p = agg_d / "results-summary.json"
        if res_p.is_symlink():
            raise RuntimeError(f"Refusing symlinked results-summary.json {res_p}")
        if not res_p.is_file():
            res_p = d / "results-summary.json"
            if res_p.is_symlink():
                raise RuntimeError(f"Refusing symlinked results-summary.json {res_p}")
        if not res_p.is_file():
            raise FileNotFoundError(f"Missing results-summary.json in {d} (cannot bind score provenance)")
        got_res_sha = _require_sha256_hex(meta.get("results_summary_sha256"), f"{d} results_summary_sha256")
        actual_res_sha = hashlib.sha256(res_p.read_bytes()).hexdigest()
        if actual_res_sha != got_res_sha:
            raise RuntimeError(
                f"run_meta results_summary_sha256 mismatch in {d}: meta={got_res_sha[:16]} != actual={actual_res_sha[:16]}"
            )
        got_kick_raw = meta.get("kick_spec", "")
        if not isinstance(got_kick_raw, str) or got_kick_raw != got_kick_raw.strip():
            raise RuntimeError(f"run_meta noncanonical kick_spec in {d}: {got_kick_raw!r}")
        got_kick = _kick_sig_from_pulse(KickPulse.parse(got_kick_raw))
        if got_kick != want_kick:
            raise RuntimeError(f"run_meta kick_spec mismatch in {d}: {got_kick_raw!r} != {expected_kick_spec!r}")
        got_dump = meta.get("dump_dir")
        if not isinstance(got_dump, str) or not got_dump or got_dump != got_dump.strip():
            raise RuntimeError(f"run_meta in {d} missing or noncanonical dump_dir={got_dump!r}")
        got_dump_sha = _require_sha256_hex(meta.get("dump_dir_sha256"), f"{d} dump_dir_sha256")
        meta_scenes = sorted(str(x) for x in meta.get("scenes", []))
        if not meta_scenes:
            raise RuntimeError(f"run_meta in {d} missing scenes list")
        actual_sha = _dir_scenes_sha256(dump_dir, meta_scenes)
        if actual_sha != got_dump_sha:
            raise RuntimeError(
                f"run_meta dump_dir_sha256 mismatch in {d}: meta={got_dump_sha[:16]} != actual={actual_sha[:16]}"
            )
        raw_mode = meta.get("mode")
        raw_ext = meta.get("ext_mode")
        if not isinstance(raw_mode, str) or raw_mode != raw_mode.strip():
            raise RuntimeError(f"run_meta in {d} noncanonical mode={raw_mode!r}")
        if not isinstance(raw_ext, str) or raw_ext != raw_ext.strip():
            raise RuntimeError(f"run_meta in {d} noncanonical ext_mode={raw_ext!r}")
        is_replay_arm = raw_mode in ("iface_time_replay", "iface_identity_z") or raw_ext == "replay"
        if is_replay_arm:
            if nominal_dump_dir is None:
                raise RuntimeError(f"Replay arm {d} requires nominal_dump_dir for replay_dir_sha256 binding")
            got_rep_dir = meta.get("replay_dir")
            if not isinstance(got_rep_dir, str) or not got_rep_dir or got_rep_dir != got_rep_dir.strip():
                raise RuntimeError(f"Replay arm {d} missing or noncanonical replay_dir={got_rep_dir!r}")
            if nom_dump_dirs_meta is not None:
                want_nom_dir = next(iter(nom_dump_dirs_meta))
                if got_rep_dir != want_nom_dir:
                    raise RuntimeError(
                        f"Replay arm {d} replay_dir={got_rep_dir!r} != paired nominal dump_dir={want_nom_dir!r}"
                    )
            got_rep_sha = _require_sha256_hex(meta.get("replay_dir_sha256"), f"{d} replay_dir_sha256")
            actual_rep_sha = _dir_scenes_sha256(nominal_dump_dir, meta_scenes)
            if actual_rep_sha != got_rep_sha:
                raise RuntimeError(
                    f"Replay arm replay_dir_sha256 mismatch in {d}: meta={got_rep_sha[:16]} != nominal={actual_rep_sha[:16]}"
                )
        else:
            if meta.get("replay_dir", "") != "" or meta.get("replay_dir_sha256", "") != "":
                raise RuntimeError(f"Non-replay arm {d} unexpectedly recorded replay_dir metadata")
        metas.append(meta)
    return metas


def _assert_paired_capture_identity(kd: dict[str, Any], nd: dict[str, Any], k_path: Path, n_path: Path) -> None:
    """Verify kicked and nominal dumps come from the exact same policy, checkpoint, dtype, cadence, warmup, experiment & OpenPilot code, and capture config."""
    for req_key in ("policy_pt_sha256", "code_sha256", "openpilot_code_sha256", "ckpt_sha256", "extra_ckpts_sha256", "rig_canon", "use_tele", "cadence", "dtype", "warmup_mode", "mode", "ext_mode", "alpha"):
        if req_key not in kd or req_key not in nd:
            raise RuntimeError(f"Missing provenance key `{req_key}` in {k_path} or {n_path}")
    k_pol_sha = _require_sha256_hex(kd["policy_pt_sha256"], f"{k_path} policy_pt_sha256")
    n_pol_sha = _require_sha256_hex(nd["policy_pt_sha256"], f"{n_path} policy_pt_sha256")
    if k_pol_sha != REGISTERED_POLICY_PT_SHA256 or n_pol_sha != REGISTERED_POLICY_PT_SHA256:
        raise RuntimeError(
            f"Paired dump policy_pt_sha256 mismatch vs pinned Springbok policy: k={k_pol_sha!r} n={n_pol_sha!r} want={REGISTERED_POLICY_PT_SHA256!r}"
        )
    k_code_sha = _require_sha256_hex(kd["code_sha256"], f"{k_path} code_sha256")
    n_code_sha = _require_sha256_hex(nd["code_sha256"], f"{n_path} code_sha256")
    if k_code_sha != n_code_sha:
        raise RuntimeError(f"Paired dump code_sha256 mismatch: {k_code_sha!r} != {n_code_sha!r}")
    k_op_sha = _require_sha256_hex(kd["openpilot_code_sha256"], f"{k_path} openpilot_code_sha256")
    n_op_sha = _require_sha256_hex(nd["openpilot_code_sha256"], f"{n_path} openpilot_code_sha256")
    if k_op_sha != n_op_sha:
        raise RuntimeError(f"Paired dump openpilot_code_sha256 mismatch: {k_op_sha!r} != {n_op_sha!r}")
    if str(kd["ckpt_sha256"]) != str(nd["ckpt_sha256"]):
        raise RuntimeError(f"Paired dump ckpt_sha256 mismatch: {kd['ckpt_sha256']!r} != {nd['ckpt_sha256']!r}")
    if not isinstance(kd["extra_ckpts_sha256"], list) or not isinstance(nd["extra_ckpts_sha256"], list) or kd["extra_ckpts_sha256"] != nd["extra_ckpts_sha256"]:
        raise RuntimeError(f"Paired dump extra_ckpts_sha256 mismatch: {kd['extra_ckpts_sha256']!r} != {nd['extra_ckpts_sha256']!r}")
    if str(kd["rig_canon"]) != str(nd["rig_canon"]):
        raise RuntimeError(f"Paired dump rig_canon mismatch: {kd['rig_canon']!r} != {nd['rig_canon']!r}")
    if not isinstance(kd["use_tele"], bool) or not isinstance(nd["use_tele"], bool) or kd["use_tele"] != nd["use_tele"]:
        raise RuntimeError(f"Paired dump use_tele mismatch: {kd['use_tele']!r} != {nd['use_tele']!r}")
    if str(kd["cadence"]) != str(nd["cadence"]) or not str(kd["cadence"]).strip():
        raise RuntimeError(f"Paired dump cadence mismatch: {kd['cadence']!r} != {nd['cadence']!r}")
    if str(kd["dtype"]) != str(nd["dtype"]) or not str(kd["dtype"]).strip():
        raise RuntimeError(f"Paired dump dtype mismatch: {kd['dtype']!r} != {nd['dtype']!r}")
    k_wm = str(kd["warmup_mode"]).strip().lower()
    n_wm = str(nd["warmup_mode"]).strip().lower()
    if k_wm != "zero" or n_wm != "zero":
        raise RuntimeError(f"Paired dump warmup_mode must be 'zero' on both kicked and nominal dumps: k={k_wm!r} n={n_wm!r}")

    k_mode = str(kd["mode"]).strip().lower()
    n_mode = str(nd["mode"]).strip().lower()
    k_ext = str(kd["ext_mode"]).strip().lower()
    n_ext = str(nd["ext_mode"]).strip().lower()
    k_alpha = float(kd["alpha"])
    n_alpha = float(nd["alpha"])
    if isinstance(kd["alpha"], bool) or isinstance(nd["alpha"], bool) or not (math.isfinite(k_alpha) and math.isfinite(n_alpha)):
        raise RuntimeError(f"Invalid alpha in {k_path} or {n_path}: {kd['alpha']!r}, {nd['alpha']!r}")

    if k_mode == "iface_time_replay":
        if n_mode != "stock_torch_fp32" or str(kd["ckpt_sha256"]) != "":
            raise RuntimeError(
                f"Native replay dump {k_path} must pair with nominal stock_torch_fp32 (exact PyTorch policy parity), got {n_mode!r}"
            )
        if k_alpha < 1.0:
            raise RuntimeError(f"Native replay dump {k_path} must have alpha >= 1.0, got {k_alpha}")
        n_onnx = _require_sha256_hex(nd.get("onnx_sha256"), f"{n_path} onnx_sha256")
        n_sl = _require_sha256_hex(nd.get("slices_sha256"), f"{n_path} slices_sha256")
        if n_onnx != REGISTERED_ONNX_SHA256 or n_sl != REGISTERED_SLICES_SHA256:
            raise RuntimeError(f"Native nominal dump onnx/slices mismatch vs pinned Springbok: onnx={n_onnx!r} slices={n_sl!r}")
    elif k_mode == "stock_torch_fp32":
        if n_mode != "stock_torch_fp32" or str(kd["ckpt_sha256"]) != "" or abs(k_alpha) > 1e-6 or abs(n_alpha) > 1e-6:
            raise RuntimeError(f"Native live pair mismatch: modes=({k_mode},{n_mode}) alphas=({k_alpha},{n_alpha})")
        for tag_p, blob_p in ((k_path, kd), (n_path, nd)):
            b_onnx = _require_sha256_hex(blob_p.get("onnx_sha256"), f"{tag_p} onnx_sha256")
            b_sl = _require_sha256_hex(blob_p.get("slices_sha256"), f"{tag_p} slices_sha256")
            if b_onnx != REGISTERED_ONNX_SHA256 or b_sl != REGISTERED_SLICES_SHA256:
                raise RuntimeError(f"Native dump onnx/slices mismatch vs pinned Springbok in {tag_p}: onnx={b_onnx!r} slices={b_sl!r}")
    elif k_mode in ("bridge_eval", "branch_k_lora"):
        if n_mode != k_mode or n_ext != "matched" or k_ext not in ("matched", "replay"):
            raise RuntimeError(f"Bridge pair mode/ext_mode invalid: k=({k_mode},{k_ext}) n=({n_mode},{n_ext})")
        if k_alpha < 1.0 or n_alpha < 1.0:
            raise RuntimeError(f"Bridge pair must be fully replaced (alpha >= 1.0): k={k_alpha}, n={n_alpha}")
        k_ck_sha = _require_sha256_hex(kd["ckpt_sha256"], f"{k_path} ckpt_sha256")
        n_ck_sha = _require_sha256_hex(nd["ckpt_sha256"], f"{n_path} ckpt_sha256")
        if k_ck_sha != n_ck_sha:
            raise RuntimeError(f"Paired bridge dump ckpt_sha256 mismatch: {k_ck_sha!r} != {n_ck_sha!r}")
        if str(kd.get("encoder_spec", "")) != str(nd.get("encoder_spec", "")) or not str(kd.get("encoder_spec", "")).strip():
            raise RuntimeError(
                f"Paired bridge dump encoder_spec mismatch: {kd.get('encoder_spec')!r} != {nd.get('encoder_spec')!r}"
            )
        k_ew_sha = _require_sha256_hex(kd.get("encoder_weights_sha256"), f"{k_path} encoder_weights_sha256")
        n_ew_sha = _require_sha256_hex(nd.get("encoder_weights_sha256"), f"{n_path} encoder_weights_sha256")
        if k_ew_sha != n_ew_sha:
            raise RuntimeError(f"Paired bridge dump encoder_weights_sha256 mismatch: {k_ew_sha!r} != {n_ew_sha!r}")
        if str(kd["cadence"]).strip().lower() == "dual_phase":
            k_ed = str(kd.get("encoder_dtype", "")).strip().lower()
            n_ed = str(nd.get("encoder_dtype", "")).strip().lower()
            if k_ed != REGISTERED_ENCODER_DTYPE or n_ed != REGISTERED_ENCODER_DTYPE:
                raise RuntimeError(
                    f"Paired dual_phase bridge dump encoder_dtype must be {REGISTERED_ENCODER_DTYPE!r}: k={k_ed!r} n={n_ed!r}"
                )
        elif "encoder_dtype" in kd or "encoder_dtype" in nd:
            if str(kd.get("encoder_dtype", "")) != str(nd.get("encoder_dtype", "")):
                raise RuntimeError(f"Paired bridge dump encoder_dtype mismatch: {kd.get('encoder_dtype')!r} != {nd.get('encoder_dtype')!r}")
    else:
        raise RuntimeError(f"Unsupported kicked mode {k_mode!r} in {k_path}")


def _validate_registered_role_metas(
    *,
    arm_metas: dict[str, list[dict[str, Any]]],
    dump_spec_map: dict[str, tuple[Path, str]],
    native_arm: str,
    native_replay_arm: str,
    graft_arm: str,
    graft_replay_arm: str,
    expected_graft_ckpt_sha: str = REGISTERED_GRAFT_CKPT_SHA256,
    expected_cadence: str = "dual_phase",
    nom_arm_metas: dict[str, list[dict[str, Any]]] | None = None,
    expected_code_sha: str | None = None,
    expected_snapshot_sha: str | None = None,
) -> None:
    """Enforce 4 distinct arms, exact role configurations, shared cadence/policy, and shared graft/native checkpoints & nominal sources."""
    want_cad = str(expected_cadence).strip().lower()
    if want_cad not in ("dual_phase", "single_phase"):
        raise RuntimeError(f"Unsupported expected_cadence={expected_cadence!r}")
    roles = [native_arm, native_replay_arm, graft_arm, graft_replay_arm]
    if len(set(roles)) != 4:
        raise RuntimeError(f"Registered adjudication requires 4 distinct arm names, got {roles}")

    def _uniform(arm_name: str, key: str) -> Any:
        vals = [m.get(key) for m in arm_metas[arm_name]]
        first = vals[0]
        if any(type(v) is not type(first) or v != first for v in vals[1:]):
            raise RuntimeError(f"Inconsistent run_meta[{key!r}] across shards of arm {arm_name!r}: {vals}")
        return first

    def _alpha_eq(arm_name: str, want: float) -> bool:
        raw = _uniform(arm_name, "alpha")
        if isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
            return False
        fv = float(raw)
        return math.isfinite(fv) and fv == want

    # Native live role (PyTorch policy runtime matching iface_time_replay and bridge_eval!)
    if (
        _uniform(native_arm, "mode") != "stock_torch_fp32"
        or not _alpha_eq(native_arm, 0.0)
        or _uniform(native_arm, "ckpt_sha256") != ""
        or list(_uniform(native_arm, "extra_ckpts_sha256") or []) != []
        or _uniform(native_arm, "rig_canon") != "modelview"
        or _uniform(native_arm, "use_tele") is not False
        or _uniform(native_arm, "cadence") != want_cad
    ):
        raise RuntimeError(
            f"native_arm {native_arm!r} must be stock_torch_fp32 (exact PyTorch policy parity) with alpha=0.0, modelview, use_tele=False, {want_cad}, empty ckpt"
        )
    # Native replay role
    if (
        _uniform(native_replay_arm, "mode") != "iface_time_replay"
        or not _alpha_eq(native_replay_arm, 1.0)
        or _uniform(native_replay_arm, "ckpt_sha256") != ""
        or list(_uniform(native_replay_arm, "extra_ckpts_sha256") or []) != []
        or _uniform(native_replay_arm, "rig_canon") != "modelview"
        or _uniform(native_replay_arm, "use_tele") is not False
        or _uniform(native_replay_arm, "cadence") != want_cad
    ):
        raise RuntimeError(
            f"native_replay_arm {native_replay_arm!r} must be iface_time_replay with exact alpha=1.0, modelview, use_tele=False, {want_cad}, empty ckpt"
        )
    # Graft live role (registered single-checkpoint ModelView pipeline)
    if (
        _uniform(graft_arm, "mode") != "bridge_eval"
        or _uniform(graft_arm, "ext_mode") != "matched"
        or not _alpha_eq(graft_arm, 1.0)
        or _uniform(graft_arm, "rig_canon") != "modelview"
        or _uniform(graft_arm, "use_tele") is not False
        or _uniform(graft_arm, "cadence") != want_cad
        or list(_uniform(graft_arm, "extra_ckpts_sha256") or []) != []
    ):
        raise RuntimeError(f"graft_arm {graft_arm!r} must be single-ckpt modelview {want_cad} bridge_eval ext_mode=matched exact alpha=1.0")
    graft_ckpt_sha = _require_sha256_hex(_uniform(graft_arm, "ckpt_sha256"), f"graft_arm {graft_arm!r} ckpt_sha256")
    # Graft replay role
    if (
        _uniform(graft_replay_arm, "mode") != "bridge_eval"
        or _uniform(graft_replay_arm, "ext_mode") != "replay"
        or not _alpha_eq(graft_replay_arm, 1.0)
        or _uniform(graft_replay_arm, "rig_canon") != "modelview"
        or _uniform(graft_replay_arm, "use_tele") is not False
        or _uniform(graft_replay_arm, "cadence") != want_cad
        or list(_uniform(graft_replay_arm, "extra_ckpts_sha256") or []) != []
    ):
        raise RuntimeError(f"graft_replay_arm {graft_replay_arm!r} must be single-ckpt modelview {want_cad} bridge_eval ext_mode=replay exact alpha=1.0")
    graft_rep_ckpt_sha = _require_sha256_hex(_uniform(graft_replay_arm, "ckpt_sha256"), f"graft_replay_arm {graft_replay_arm!r} ckpt_sha256")
    want_ckpt_sha = _require_sha256_hex(expected_graft_ckpt_sha, "expected_graft_ckpt_sha")
    if graft_ckpt_sha != want_ckpt_sha:
        raise RuntimeError(
            f"graft_arm ckpt_sha256 {graft_ckpt_sha!r} != expected {want_ckpt_sha!r}"
        )
    if graft_ckpt_sha != graft_rep_ckpt_sha:
        raise RuntimeError(
            f"graft_arm and graft_replay_arm mismatch on ckpt_sha256: {graft_ckpt_sha!r} != {graft_rep_ckpt_sha!r}"
        )
    graft_enc_sha = _require_sha256_hex(_uniform(graft_arm, "encoder_weights_sha256"), f"graft_arm {graft_arm!r} encoder_weights_sha256")
    graft_rep_enc_sha = _require_sha256_hex(_uniform(graft_replay_arm, "encoder_weights_sha256"), f"graft_replay_arm {graft_replay_arm!r} encoder_weights_sha256")
    if graft_enc_sha != REGISTERED_ENCODER_WEIGHTS_SHA256 or graft_rep_enc_sha != graft_enc_sha:
        raise RuntimeError(
            f"Graft arms encoder_weights_sha256 mismatch vs pinned V-JEPA 2: live={graft_enc_sha!r} rep={graft_rep_enc_sha!r} want={REGISTERED_ENCODER_WEIGHTS_SHA256!r}"
        )
    if want_cad == "dual_phase":
        for gr_r in (graft_arm, graft_replay_arm):
            got_er = _uniform(gr_r, "encoder_revision")
            if got_er != REGISTERED_ENCODER_REVISION:
                raise RuntimeError(
                    f"dual_phase arm {gr_r!r} encoder_revision must be {REGISTERED_ENCODER_REVISION!r}, got {got_er!r}"
                )
            got_ed = str(_uniform(gr_r, "encoder_dtype") or "").strip().lower()
            if got_ed != REGISTERED_ENCODER_DTYPE:
                raise RuntimeError(
                    f"dual_phase arm {gr_r!r} encoder_dtype must be {REGISTERED_ENCODER_DTYPE!r}, got {got_ed!r}"
                )
        for nat_r in (native_arm, native_replay_arm):
            got_er = _uniform(nat_r, "encoder_revision")
            if got_er != "":
                raise RuntimeError(f"Native arm {nat_r!r} encoder_revision must be empty '', got {got_er!r}")
            got_ed = str(_uniform(nat_r, "encoder_dtype") or "").strip().lower()
            if got_ed != "":
                raise RuntimeError(f"Native arm {nat_r!r} encoder_dtype must be empty '', got {got_ed!r}")
        for r in roles:
            got_msha = _require_sha256_hex(_uniform(r, "manifests_sha256"), f"{r} manifests_sha256")
            if got_msha != REGISTERED_MANIFESTS_SHA256:
                raise RuntimeError(
                    f"Arm {r!r} manifests_sha256 mismatch vs pinned manifests: got {got_msha!r} != {REGISTERED_MANIFESTS_SHA256!r}"
                )

    # Shared PINNED frozen Springbok policy, exact FP32 runtime, zero warmup, and identical real 64-hex code_sha256 & openpilot_code_sha256 across ALL 4 arms (plus nominal arms)
    pol_shas = {r: _require_sha256_hex(_uniform(r, "policy_pt_sha256"), f"{r} policy_pt_sha256") for r in roles}
    if any(v != REGISTERED_POLICY_PT_SHA256 for v in pol_shas.values()):
        raise RuntimeError(
            f"All 4 registered arms must match pinned Springbok policy_pt_sha256 {REGISTERED_POLICY_PT_SHA256!r}, got {pol_shas}"
        )
    nat_onnx_sha = _require_sha256_hex(_uniform(native_arm, "onnx_sha256"), f"native_arm {native_arm!r} onnx_sha256")
    nat_slices_sha = _require_sha256_hex(_uniform(native_arm, "slices_sha256"), f"native_arm {native_arm!r} slices_sha256")
    if nat_onnx_sha != REGISTERED_ONNX_SHA256 or nat_slices_sha != REGISTERED_SLICES_SHA256:
        raise RuntimeError(
            f"Native arm onnx/slices mismatch vs pinned Springbok: onnx={nat_onnx_sha!r} slices={nat_slices_sha!r}"
        )
    code_shas = {r: _require_sha256_hex(_uniform(r, "code_sha256"), f"{r} code_sha256") for r in roles}
    if len(set(code_shas.values())) != 1:
        raise RuntimeError(f"All 4 registered arms must share identical code_sha256, got {code_shas}")
    ref_code = next(iter(code_shas.values()))
    if expected_code_sha is not None:
        want_code_sha = _require_sha256_hex(expected_code_sha, "expected_code_sha")
        if ref_code != want_code_sha:
            raise RuntimeError(f"Registered arms code_sha256 ({ref_code!r}) != approved {want_code_sha!r}")
    ref_snap: str | None = None
    if want_cad == "dual_phase":
        snap_shas = {r: _require_sha256_hex(_uniform(r, "snapshot_sha256"), f"{r} snapshot_sha256") for r in roles}
        if len(set(snap_shas.values())) != 1:
            raise RuntimeError(f"All 4 dual_phase arms must share identical snapshot_sha256, got {snap_shas}")
        ref_snap = next(iter(snap_shas.values()))
        if expected_snapshot_sha is not None:
            want_snap_sha = _require_sha256_hex(expected_snapshot_sha, "expected_snapshot_sha")
            if ref_snap != want_snap_sha:
                raise RuntimeError(f"Registered arms snapshot_sha256 ({ref_snap!r}) != approved {want_snap_sha!r}")
    op_code_shas = {r: _require_sha256_hex(_uniform(r, "openpilot_code_sha256"), f"{r} openpilot_code_sha256") for r in roles}
    if len(set(op_code_shas.values())) != 1:
        raise RuntimeError(f"All 4 registered arms must share identical openpilot_code_sha256, got {op_code_shas}")

    # Graft live and graft replay MUST share exact checkpoint, extra_ckpts, rig_canon, use_tele, cadence, dtype, warmup, AND nominal source!
    for key in ("extra_ckpts_sha256", "rig_canon", "use_tele", "cadence", "dtype", "warmup"):
        if _uniform(graft_arm, key) != _uniform(graft_replay_arm, key):
            raise RuntimeError(
                f"graft_arm and graft_replay_arm mismatch on {key}: {_uniform(graft_arm, key)!r} != {_uniform(graft_replay_arm, key)!r}"
            )
    for key in ("dtype", "cadence", "rig_canon", "use_tele", "warmup"):
        if _uniform(native_arm, key) != _uniform(native_replay_arm, key):
            raise RuntimeError(
                f"native_arm and native_replay_arm mismatch on {key}: {_uniform(native_arm, key)!r} != {_uniform(native_replay_arm, key)!r}"
            )
    dtypes = {r: str(_uniform(r, "dtype")).strip().lower() for r in roles}
    if any(v != "fp32" for v in dtypes.values()):
        raise RuntimeError(f"All 4 registered arms must use dtype='fp32' for cross-arm runtime parity, got {dtypes}")
    warmups = {r: str(_uniform(r, "warmup")).strip().lower() for r in roles}
    if any(v != "zero" for v in warmups.values()):
        raise RuntimeError(f"All 4 registered arms must use warmup='zero' for cross-arm runtime parity, got {warmups}")
    if nom_arm_metas is not None:
        ref_pol = next(iter(pol_shas.values()))
        ref_code = next(iter(code_shas.values()))
        ref_op_code = next(iter(op_code_shas.values()))
        for nname, nmetas in sorted(nom_arm_metas.items()):
            for m in nmetas:
                if _require_sha256_hex(m.get("policy_pt_sha256"), f"nominal {nname!r} policy_pt_sha256") != ref_pol:
                    raise RuntimeError(f"Nominal arm {nname!r} policy_pt_sha256 != {ref_pol!r}")
                if _require_sha256_hex(m.get("code_sha256"), f"nominal {nname!r} code_sha256") != ref_code:
                    raise RuntimeError(f"Nominal arm {nname!r} code_sha256 != {ref_code!r}")
                if _require_sha256_hex(m.get("openpilot_code_sha256"), f"nominal {nname!r} openpilot_code_sha256") != ref_op_code:
                    raise RuntimeError(f"Nominal arm {nname!r} openpilot_code_sha256 != {ref_op_code!r}")
                if str(m.get("dtype", "")).strip().lower() != "fp32":
                    raise RuntimeError(f"Nominal arm {nname!r} dtype must be 'fp32', got {m.get('dtype')!r}")
                if str(m.get("cadence", "")).strip().lower() != want_cad:
                    raise RuntimeError(f"Nominal arm {nname!r} cadence must be {want_cad!r}, got {m.get('cadence')!r}")
                if want_cad == "dual_phase":
                    got_nm = _require_sha256_hex(m.get("manifests_sha256"), f"nominal {nname!r} manifests_sha256")
                    if got_nm != REGISTERED_MANIFESTS_SHA256:
                        raise RuntimeError(f"Nominal arm {nname!r} manifests_sha256 != {REGISTERED_MANIFESTS_SHA256!r}")
                    got_ns = _require_sha256_hex(m.get("snapshot_sha256"), f"nominal {nname!r} snapshot_sha256")
                    if ref_snap is not None and got_ns != ref_snap:
                        raise RuntimeError(f"Nominal arm {nname!r} snapshot_sha256 ({got_ns!r}) != {ref_snap!r}")
                if str(m.get("warmup", "")).strip().lower() != "zero":
                    raise RuntimeError(f"Nominal arm {nname!r} warmup must be 'zero', got {m.get('warmup')!r}")
        nat_nom_name = dump_spec_map[native_arm][1]
        for k_onnx in ("onnx_sha256", "slices_sha256"):
            want_o = _require_sha256_hex(_uniform(native_arm, k_onnx), f"native_arm {native_arm!r} {k_onnx}")
            if any(_require_sha256_hex(m.get(k_onnx), f"nominal {nat_nom_name!r} {k_onnx}") != want_o for m in nom_arm_metas[nat_nom_name]):
                raise RuntimeError(f"Native live and nominal arms must share identical {k_onnx}")
        for m in nom_arm_metas[nat_nom_name]:
            if want_cad == "dual_phase" and m.get("encoder_revision") != "":
                raise RuntimeError(f"Native nominal arm {nat_nom_name!r} encoder_revision must be empty '', got {m.get('encoder_revision')!r}")
        gr_nom_name = dump_spec_map[graft_arm][1]
        for m in nom_arm_metas[gr_nom_name]:
            if _require_sha256_hex(m.get("encoder_weights_sha256"), f"nominal {gr_nom_name!r} encoder_weights_sha256") != graft_enc_sha:
                raise RuntimeError(
                    f"Graft nominal arm {gr_nom_name!r} encoder_weights_sha256 != live/replay {graft_enc_sha!r}"
                )
            if want_cad == "dual_phase" and m.get("encoder_revision") != REGISTERED_ENCODER_REVISION:
                raise RuntimeError(
                    f"Graft nominal arm {gr_nom_name!r} encoder_revision must be {REGISTERED_ENCODER_REVISION!r}, got {m.get('encoder_revision')!r}"
                )
            if want_cad == "dual_phase" and str(m.get("encoder_dtype", "")).strip().lower() != REGISTERED_ENCODER_DTYPE:
                raise RuntimeError(
                    f"Graft nominal arm {gr_nom_name!r} encoder_dtype must be {REGISTERED_ENCODER_DTYPE!r}, got {m.get('encoder_dtype')!r}"
                )
    if dump_spec_map[graft_arm][1] != dump_spec_map[graft_replay_arm][1]:
        raise RuntimeError(
            f"graft_arm and graft_replay_arm must share identical nominal source: "
            f"{dump_spec_map[graft_arm][1]!r} != {dump_spec_map[graft_replay_arm][1]!r}"
        )
    if dump_spec_map[native_arm][1] != dump_spec_map[native_replay_arm][1]:
        raise RuntimeError(
            f"native_arm and native_replay_arm must share identical nominal source: "
            f"{dump_spec_map[native_arm][1]!r} != {dump_spec_map[native_replay_arm][1]!r}"
        )


def _reconstruct_action_step(act: np.ndarray, speed: np.ndarray, dt: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Exact OpenPilot `action_step` reconstruction from raw `(action_used, ego_speed)`."""
    alpha_long = 1.0 - math.exp(-dt / 0.3)  # op011.LONG_SMOOTH_SECONDS = 0.3, LAT_SMOOTH_SECONDS = 0.0
    min_lat_v = 0.3  # op011.MIN_LAT_CONTROL_SPEED = 0.3
    n = len(speed)
    rec_a = np.empty(n, dtype=np.float64)
    rec_k = np.empty(n, dtype=np.float64)
    pa, pk = 0.0, 0.0
    for t in range(n):
        pa = (1.0 - alpha_long) * pa + alpha_long * float(act[t, 1])
        v = float(speed[t])
        if v > min_lat_v:
            pk = -float(act[t, 0]) / (max(1.0, v) ** 2)
        rec_a[t] = pa
        rec_k[t] = pk
    return rec_a, rec_k


def _verify_action_step_consistency(
    act: np.ndarray,
    speed: np.ndarray,
    pol_a: np.ndarray,
    pol_k: np.ndarray,
    path: Path,
    tol: float = 1e-4,
) -> None:
    rec_a, rec_k = _reconstruct_action_step(act, speed)
    err_a = float(np.max(np.abs(pol_a - rec_a)))
    err_k = float(np.max(np.abs(pol_k - rec_k)))
    if not (math.isfinite(err_a) and math.isfinite(err_k)) or err_a > tol or err_k > tol:
        raise RuntimeError(
            f"action_step consistency violation in {path}: max |policy_accel - recon|={err_a:.6g}, "
            f"max |policy_curvature - recon|={err_k:.6g} (tol={tol})"
        )


def _reconcile_dump_with_meta(dump: dict[str, Any], meta: dict[str, Any], path: Path) -> None:
    """Verify individual dump provenance agrees with its rollout shard's run_meta.json (type-strict)."""
    for key in ("mode", "ext_mode", "rig_canon", "use_tele", "cadence", "dtype", "ckpt_sha256", "policy_pt_sha256", "code_sha256", "openpilot_code_sha256", "encoder_weights_sha256"):
        dv = dump.get(key)
        mv = meta.get(key)
        if type(dv) is not type(mv) or dv != mv:
            raise RuntimeError(f"Dump/run_meta mismatch on {key} in {path}: dump={dv!r} ({type(dv).__name__}) != meta={mv!r} ({type(mv).__name__})")
    if "encoder_dtype" in meta or "encoder_dtype" in dump:
        if type(dump.get("encoder_dtype")) is not str or type(meta.get("encoder_dtype")) is not str or dump.get("encoder_dtype") != meta.get("encoder_dtype"):
            raise RuntimeError(
                f"Dump/run_meta mismatch on encoder_dtype in {path}: dump={dump.get('encoder_dtype')!r} != meta={meta.get('encoder_dtype')!r}"
            )
    if "encoder_revision" in meta or "encoder_revision" in dump:
        if type(dump.get("encoder_revision")) is not str or type(meta.get("encoder_revision")) is not str or dump.get("encoder_revision") != meta.get("encoder_revision"):
            raise RuntimeError(
                f"Dump/run_meta mismatch on encoder_revision in {path}: dump={dump.get('encoder_revision')!r} != meta={meta.get('encoder_revision')!r}"
            )
    if dump.get("cadence") == "dual_phase":
        if dump.get("mode") == "bridge_eval":
            if dump.get("encoder_revision") != REGISTERED_ENCODER_REVISION or meta.get("encoder_revision") != REGISTERED_ENCODER_REVISION:
                raise RuntimeError(
                    f"Dual-phase bridge dump/meta encoder_revision must be {REGISTERED_ENCODER_REVISION!r} in {path}: "
                    f"dump={dump.get('encoder_revision')!r} meta={meta.get('encoder_revision')!r}"
                )
        else:
            if dump.get("encoder_revision") != "" or meta.get("encoder_revision") != "":
                raise RuntimeError(
                    f"Dual-phase non-bridge dump/meta encoder_revision must be '' in {path}: "
                    f"dump={dump.get('encoder_revision')!r} meta={meta.get('encoder_revision')!r}"
                )
    if str(dump.get("mode", "")).strip().lower() in ("stock_torch_fp32", "stock_onnx"):
        for nat_k in ("onnx_sha256", "slices_sha256"):
            if dump.get(nat_k) != meta.get(nat_k):
                raise RuntimeError(f"Dump/run_meta mismatch on {nat_k} in {path}: dump={dump.get(nat_k)!r} != meta={meta.get(nat_k)!r}")
    if str(dump.get("warmup_mode", "")).strip().lower() != str(meta.get("warmup", "")).strip().lower():
        raise RuntimeError(
            f"Dump/run_meta mismatch on warmup_mode vs warmup in {path}: dump={dump.get('warmup_mode')!r} != meta={meta.get('warmup')!r}"
        )
    da, ma = dump.get("alpha"), meta.get("alpha")
    if (
        isinstance(da, bool)
        or not isinstance(da, (int, float, np.integer, np.floating))
        or isinstance(ma, bool)
        or not isinstance(ma, (int, float, np.integer, np.floating))
        or not (math.isfinite(float(da)) and math.isfinite(float(ma)))
        or float(da) != float(ma)
    ):
        raise RuntimeError(f"Dump/run_meta mismatch on exact finite alpha in {path}: dump={da!r} != meta={ma!r}")
    if list(dump.get("extra_ckpts_sha256", [])) != list(meta.get("extra_ckpts_sha256", [])):
        raise RuntimeError(f"Dump/run_meta mismatch on extra_ckpts_sha256 in {path}")


def _analyze_dump_pair(
    kicked_pt: Path,
    nom_pt: Path,
    *,
    expected_scene_id: str,
    expected_kick: KickPulse,
    kicked_meta: dict[str, Any] | None = None,
    nom_meta: dict[str, Any] | None = None,
    counter_lat_thresh: float = 0.25,
    primary_post_ticks: int = 30,
    pre_kick_lat_max_tol: float = 0.05,
    pre_kick_lat_mean_tol: float = 0.01,
    pre_kick_lon_max_tol: float = 0.05,
    pre_kick_lon_mean_tol: float = 0.01,
    pre_kick_curv_max_tol: float = 0.002,
    pre_kick_speed_max_tol: float = 0.10,
    pre_kick_pos_max_tol: float = 0.10,
    pre_kick_yaw_max_tol: float = 0.02,
    replay_action_tol: float = 1e-4,
) -> dict[str, Any]:
    _assert_no_symlink_ancestors(kicked_pt, f"kicked dump {kicked_pt}")
    _assert_no_symlink_ancestors(nom_pt, f"nominal dump {nom_pt}")
    if not kicked_pt.is_file():
        raise FileNotFoundError(f"Missing kicked dump {kicked_pt}")
    if not nom_pt.is_file():
        raise FileNotFoundError(f"Missing nominal dump {nom_pt}")

    # Single-read byte authentication: hash AND deserialize from the exact same in-memory bytes!
    k_bytes = kicked_pt.read_bytes()
    n_bytes = nom_pt.read_bytes()
    kicked_file_sha256 = hashlib.sha256(k_bytes).hexdigest()
    nom_file_sha256 = hashlib.sha256(n_bytes).hexdigest()
    kd = torch.load(io.BytesIO(k_bytes), map_location="cpu", weights_only=False)
    nd = torch.load(io.BytesIO(n_bytes), map_location="cpu", weights_only=False)

    ksid = str(kd.get("scene_id", "")).strip()
    if canonical_scene_uuid(ksid) != canonical_scene_uuid(expected_scene_id):
        raise RuntimeError(f"Kicked dump UUID mismatch in {kicked_pt}: {ksid!r} != {expected_scene_id!r}")
    n_nom_ticks = _validate_nominal_dump(nd, nom_pt, expected_scene_id)
    _assert_paired_capture_identity(kd, nd, kicked_pt, nom_pt)
    if kicked_meta is not None:
        _reconcile_dump_with_meta(kd, kicked_meta, kicked_pt)
    if nom_meta is not None:
        _reconcile_dump_with_meta(nd, nom_meta, nom_pt)

    if "n_ticks" not in kd or not _is_exact_int(kd["n_ticks"]):
        raise RuntimeError(f"Kicked dump {kicked_pt} missing exact integer `n_ticks`: {kd.get('n_ticks')!r}")
    if "replay_overrun_ticks" not in kd:
        raise RuntimeError(f"Kicked dump {kicked_pt} missing required `replay_overrun_ticks` metadata")
    raw_ov = kd["replay_overrun_ticks"]
    if not _is_exact_int(raw_ov):
        raise RuntimeError(f"Kicked dump {kicked_pt} `replay_overrun_ticks` must be exact int, got {raw_ov!r}")
    replay_overrun = int(raw_ov)
    if replay_overrun != 0:
        raise RuntimeError(f"Replay overrun ({replay_overrun} ticks) in {kicked_pt} (refusing contaminated inference)")

    kick = kd.get("kick")
    if not isinstance(kick, dict):
        raise RuntimeError(f"Kicked dump {kicked_pt} missing kick metadata")
    got_pulse = KickPulse(
        t0=int(kick["t0"]),
        dur=int(kick["dur"]),
        dk=float(kick["dk"]),
        dlat=float(kick["dlat"]),
        da=float(kick["da"]),
        alt_sign=int(kick["alt_sign"]),
    )
    if got_pulse.t0 < 0 or got_pulse.dur <= 0:
        raise RuntimeError(f"Kicked dump {kicked_pt} has disabled kick metadata: {kick}")
    if _kick_sig_from_pulse(got_pulse) != _kick_sig_from_pulse(expected_kick):
        raise RuntimeError(
            f"KickPulse spec mismatch in {kicked_pt}: got {_kick_sig_from_pulse(got_pulse)}, expected {_kick_sig_from_pulse(expected_kick)}"
        )
    sgn = float(kick["sign_applied"])
    want_sgn = expected_kick.sign_for_scene(expected_scene_id)
    if not math.isfinite(sgn) or sgn not in (-1.0, 1.0) or not (abs(sgn - want_sgn) <= 1e-6):
        raise RuntimeError(f"Kick sign invalid or mismatch in {kicked_pt}: recorded {sgn!r} != expected {want_sgn!r}")

    lat_k = _require_1d_finite(kd, "policy_lat_accel", kicked_pt)
    lat_n = _require_1d_finite(nd, "policy_lat_accel", nom_pt)
    curv_k = _require_1d_finite(kd, "policy_curvature", kicked_pt)
    cmd_k = _require_1d_finite(kd, "cmd_curvature", kicked_pt)
    accel_k = _require_1d_finite(kd, "policy_accel", kicked_pt)
    cmd_a_k = _require_1d_finite(kd, "cmd_accel", kicked_pt)
    speed_k = _require_1d_finite(kd, "ego_speed", kicked_pt)
    curv_n = _require_1d_finite(nd, "policy_curvature", nom_pt)
    accel_n = _require_1d_finite(nd, "policy_accel", nom_pt)
    speed_n = _require_1d_finite(nd, "ego_speed", nom_pt)

    act_k_raw = np.asarray(kd.get("action_used"))
    act_n_raw = np.asarray(nd.get("action_used"))
    act_k = np.asarray(act_k_raw, dtype=np.float64)
    act_n = np.asarray(act_n_raw, dtype=np.float64)
    if act_k.ndim != 2 or act_k.shape[0] != len(lat_k) or act_k.shape[1] < 2 or not np.all(np.isfinite(act_k)):
        raise RuntimeError(f"Invalid `action_used` array in {kicked_pt}: shape={act_k.shape}")
    if act_n.ndim != 2 or act_n.shape[0] != len(lat_n) or act_n.shape[1] < 2 or not np.all(np.isfinite(act_n)):
        raise RuntimeError(f"Invalid `action_used` array in {nom_pt}: shape={act_n.shape}")
    # Exact bit-level consistency between recorded policy_lat_accel and -action_used[:, 0] (zero tolerance gap!)
    if not np.array_equal(np.asarray(kd["policy_lat_accel"], dtype=np.float32), -act_k_raw[:, 0].astype(np.float32)):
        raise RuntimeError(f"`policy_lat_accel` disagrees with `-action_used[:, 0]` in {kicked_pt}")
    if not np.array_equal(np.asarray(nd["policy_lat_accel"], dtype=np.float32), -act_n_raw[:, 0].astype(np.float32)):
        raise RuntimeError(f"`policy_lat_accel` disagrees with `-action_used[:, 0]` in {nom_pt}")

    if "kick_active" not in kd or kd["kick_active"] is None:
        raise RuntimeError(f"Kicked dump {kicked_pt} missing required `kick_active` mask")
    ka = np.asarray(kd["kick_active"], dtype=bool)
    if ka.ndim != 1 or not (len(ka) == len(lat_k) == len(curv_k) == len(cmd_k) == len(accel_k) == len(cmd_a_k) == len(speed_k)):
        raise RuntimeError(
            f"Kicked array length mismatch in {kicked_pt}: ka={len(ka)} lat={len(lat_k)} curv={len(curv_k)} cmd={len(cmd_k)} accel={len(accel_k)} cmd_a={len(cmd_a_k)} speed={len(speed_k)}"
        )
    if not (len(lat_n) == len(curv_n) == len(accel_n) == len(speed_n)):
        raise RuntimeError(f"Nominal array length mismatch in {nom_pt}: lat={len(lat_n)} curv={len(curv_n)} accel={len(accel_n)} speed={len(speed_n)}")
    # Verify policy_accel and policy_curvature follow exact OpenPilot action_step(action_used, ego_speed) on BOTH dumps!
    _verify_action_step_consistency(act_k, speed_k, accel_k, curv_k, kicked_pt)
    _verify_action_step_consistency(act_n, speed_n, accel_n, curv_n, nom_pt)

    # Single-phase 5 Hz runs only update visual features on even ticks (0, 2, 4, ...),
    # so raw policy action_used[2k+1] MUST equal action_used[2k] on every even/odd pair!
    # Dual-phase 10 Hz runs update on every tick; measure per-tick active fraction across moving pairs AND verify
    # exact ext_encode_calls == n_ticks on live matched bridge dumps (zero hidden 5 Hz hold!).
    n_pairs_k = len(act_k) // 2
    n_pairs_n = len(act_n) // 2
    odd_even_diffs_k = np.max(np.abs(act_k[1 : 2 * n_pairs_k : 2, :2] - act_k[0 : 2 * n_pairs_k : 2, :2]), axis=1) if n_pairs_k > 0 else np.zeros(0)
    odd_even_diffs_n = np.max(np.abs(act_n[1 : 2 * n_pairs_n : 2, :2] - act_n[0 : 2 * n_pairs_n : 2, :2]), axis=1) if n_pairs_n > 0 else np.zeros(0)
    odd_even_max_k = float(np.max(odd_even_diffs_k)) if len(odd_even_diffs_k) else 0.0
    odd_even_max_n = float(np.max(odd_even_diffs_n)) if len(odd_even_diffs_n) else 0.0
    # Moving post-warmup even/odd pairs (`2k >= 16` and `min(v[2k], v[2k+1]) > 0.3 m/s`)
    pair_idx_k = np.arange(n_pairs_k) * 2
    mov_k = (pair_idx_k >= 16) & (np.minimum(speed_k[0 : 2 * n_pairs_k : 2], speed_k[1 : 2 * n_pairs_k : 2]) > 0.3)
    pair_idx_n = np.arange(n_pairs_n) * 2
    mov_n = (pair_idx_n >= 16) & (np.minimum(speed_n[0 : 2 * n_pairs_n : 2], speed_n[1 : 2 * n_pairs_n : 2]) > 0.3)
    n_mov_pairs_k = int(np.sum(mov_k))
    n_mov_pairs_n = int(np.sum(mov_n))
    odd_even_active_frac_k = float(np.mean(odd_even_diffs_k[mov_k] > 1e-4)) if n_mov_pairs_k > 0 else 0.0
    odd_even_active_frac_n = float(np.mean(odd_even_diffs_n[mov_n] > 1e-4)) if n_mov_pairs_n > 0 else 0.0
    k_mode_l = str(kd["mode"]).strip().lower()
    k_ext_l = str(kd["ext_mode"]).strip().lower()
    k_cad_l = str(kd["cadence"]).strip().lower()
    if k_mode_l in ("bridge_eval", "branch_k_lora") and k_cad_l == "single_phase":
        if odd_even_max_k > 1e-4:
            raise RuntimeError(
                f"Single-phase 5 Hz hold violation in {kicked_pt}: max |action[2k+1] - action[2k]| = {odd_even_max_k:.6g} > 1e-4"
            )
        if odd_even_max_n > 1e-4:
            raise RuntimeError(
                f"Single-phase 5 Hz hold violation in {nom_pt}: max |action[2k+1] - action[2k]| = {odd_even_max_n:.6g} > 1e-4"
            )
    if k_mode_l in ("bridge_eval", "branch_k_lora") and k_cad_l == "dual_phase":
        # Verify exact 1:1 per-tick V-JEPA 2 execution count on live matched bridge dumps (kicked live AND nominal)!
        if k_ext_l == "matched":
            raw_ec_k = kd.get("ext_encode_calls")
            if not _is_exact_int(raw_ec_k) or int(raw_ec_k) != int(kd["n_ticks"]):
                raise RuntimeError(
                    f"Dual-phase 10 Hz encode count violation in {kicked_pt}: ext_encode_calls={raw_ec_k!r} != n_ticks={kd['n_ticks']}"
                )
        raw_ec_n = nd.get("ext_encode_calls")
        if not _is_exact_int(raw_ec_n) or int(raw_ec_n) != n_nom_ticks:
            raise RuntimeError(
                f"Dual-phase 10 Hz encode count violation in {nom_pt}: ext_encode_calls={raw_ec_n!r} != n_ticks={n_nom_ticks}"
            )

    pose_k = np.asarray(kd["ego_pose_xyyaw"], dtype=np.float64)
    pose_n = np.asarray(nd["ego_pose_xyyaw"], dtype=np.float64)
    if pose_k.ndim != 2 or pose_k.shape != (len(curv_k), 3) or not np.all(np.isfinite(pose_k)):
        raise RuntimeError(f"Invalid pose array in {kicked_pt}: shape={pose_k.shape} vs n={len(curv_k)}")
    if pose_n.ndim != 2 or pose_n.shape != (len(curv_n), 3) or not np.all(np.isfinite(pose_n)):
        raise RuntimeError(f"Invalid pose array in {nom_pt}: shape={pose_n.shape} vs n={len(curv_n)}")

    if "ts_wide_us" not in kd or "ts_wide_us" not in nd:
        raise RuntimeError(f"Missing required `ts_wide_us` array in {kicked_pt} or {nom_pt}")
    ts_k_raw = np.asarray(kd["ts_wide_us"])
    ts_n_raw = np.asarray(nd["ts_wide_us"])
    if not np.issubdtype(ts_k_raw.dtype, np.integer) or not np.issubdtype(ts_n_raw.dtype, np.integer):
        raise RuntimeError(f"Non-integer `ts_wide_us` dtype in {kicked_pt} ({ts_k_raw.dtype}) or {nom_pt} ({ts_n_raw.dtype})")
    ts_k = ts_k_raw.astype(np.int64, copy=False)
    ts_n = ts_n_raw.astype(np.int64, copy=False)
    if ts_k.ndim != 1 or len(ts_k) != len(curv_k) or len(ts_k) != int(kd["n_ticks"]):
        raise RuntimeError(f"Kicked length mismatch in {kicked_pt}: ts={ts_k.shape} curv={len(curv_k)} n_ticks={kd['n_ticks']}")
    if ts_n.ndim != 1 or len(ts_n) != len(curv_n) or len(ts_n) != n_nom_ticks:
        raise RuntimeError(f"Nominal length mismatch in {nom_pt}: ts={ts_n.shape} curv={len(curv_n)} n_ticks={n_nom_ticks}")
    if len(ts_k) != len(ts_n):
        raise RuntimeError(f"Trajectory length mismatch (tail truncation) between {kicked_pt} ({len(ts_k)}) and {nom_pt} ({len(ts_n)})")
    if len(ts_k) >= 2:
        dt = np.diff(ts_k)
        if not np.all((dt >= 99_000) & (dt <= 101_000)):
            raise RuntimeError(f"Timestamp cadence violation (100ms ± 1ms 10 Hz required) in {kicked_pt}: min_dt={int(dt.min())} max_dt={int(dt.max())}")
    if not np.array_equal(ts_k, ts_n):
        raise RuntimeError(f"Timestamp mismatch between {kicked_pt} and {nom_pt}")

    t0, dur = got_pulse.t0, got_pulse.dur
    n_ticks = len(curv_k)
    settle_end_tick = t0 + 70  # 7.0s post-kick onset (3.0s sustained settle hold [t0+40, t0+70])
    min_needed = max(t0 + primary_post_ticks + 1, settle_end_tick + 1)
    if n_ticks < min_needed:
        raise RuntimeError(
            f"Truncated scene {expected_scene_id}: n_ticks={n_ticks} < required {min_needed} for locked 3.0s response & 4.0-7.0s settle hold windows"
        )
    win_span_us = int(ts_k[t0 + primary_post_ticks] - ts_k[t0])
    want_span_us = primary_post_ticks * 100_000
    if abs(win_span_us - want_span_us) > 10_000:
        raise RuntimeError(
            f"Timestamp cadence violation on primary response window in {kicked_pt}: span={win_span_us}us != {want_span_us}us ± 10000us"
        )

    want_ka = np.array([t0 <= i < t0 + dur for i in range(n_ticks)], dtype=bool)
    if not np.array_equal(ka, want_ka):
        raise RuntimeError(f"Kicked dump {kicked_pt} `kick_active` mask does not match [{t0}, {t0 + dur})")

    # Verify exact 1:1 drive()-to-tick delivery and exact drive() timestamp cadence (fixes duplicate-frame extra-kick bug!)
    for dkey, want_val in (("drive_calls", n_ticks), ("duplicate_frame_drive_calls", 0), ("drive_kicked_calls", dur)):
        if dkey not in kd or not _is_exact_int(kd[dkey]) or int(kd[dkey]) != want_val:
            raise RuntimeError(f"Kicked dump {kicked_pt} invalid {dkey}={kd.get(dkey)!r} (expected exact {want_val})")
    if "drive_time_now_us" not in kd or kd["drive_time_now_us"] is None:
        raise RuntimeError(f"Kicked dump {kicked_pt} missing required `drive_time_now_us` array")
    dts_k_raw = np.asarray(kd["drive_time_now_us"])
    dts_n_raw = np.asarray(nd["drive_time_now_us"])
    if dts_k_raw.ndim != 1 or len(dts_k_raw) != n_ticks or not np.issubdtype(dts_k_raw.dtype, np.integer):
        raise RuntimeError(f"Kicked dump {kicked_pt} invalid `drive_time_now_us`: shape={dts_k_raw.shape} dtype={dts_k_raw.dtype}")
    dts_k = dts_k_raw.astype(np.int64, copy=False)
    dts_n = dts_n_raw.astype(np.int64, copy=False)
    if len(dts_k) >= 2:
        ddt_k = np.diff(dts_k)
        if not np.all((ddt_k >= 99_000) & (ddt_k <= 101_000)):
            raise RuntimeError(f"Kicked dump {kicked_pt} `drive_time_now_us` violates 10 Hz cadence: min={int(ddt_k.min())} max={int(ddt_k.max())}")
    if not np.array_equal(dts_k, dts_n):
        raise RuntimeError(f"`drive_time_now_us` mismatch between {kicked_pt} and {nom_pt}")
    lag_k = dts_k - ts_k
    lag_n = dts_n - ts_n
    if not np.all((lag_k >= 0) & (lag_k <= 100_000)):
        raise RuntimeError(
            f"Camera-to-drive alignment violation in {kicked_pt}: lag_us in [{int(lag_k.min())}, {int(lag_k.max())}] (expected [0, 100000])"
        )
    if not np.array_equal(lag_k, lag_n):
        raise RuntimeError(f"Camera-to-drive lag mismatch between {kicked_pt} and {nom_pt}")
    if "ts_ego_us" not in kd or kd["ts_ego_us"] is None:
        raise RuntimeError(f"Kicked dump {kicked_pt} missing required `ts_ego_us` array")
    ets_k_raw = np.asarray(kd["ts_ego_us"])
    ets_n_raw = np.asarray(nd["ts_ego_us"])
    if ets_k_raw.ndim != 1 or len(ets_k_raw) != n_ticks or not np.issubdtype(ets_k_raw.dtype, np.integer):
        raise RuntimeError(f"Kicked dump {kicked_pt} invalid `ts_ego_us`: shape={ets_k_raw.shape} dtype={ets_k_raw.dtype}")
    ets_k = ets_k_raw.astype(np.int64, copy=False)
    ets_n = ets_n_raw.astype(np.int64, copy=False)
    if len(ets_k) >= 2:
        edt_k = np.diff(ets_k)
        if not np.all((edt_k >= 99_000) & (edt_k <= 101_000)):
            raise RuntimeError(f"Kicked dump {kicked_pt} `ts_ego_us` violates 10 Hz cadence: min={int(edt_k.min())} max={int(edt_k.max())}")
    elag_k = dts_k - ets_k
    if not np.all((elag_k >= 0) & (elag_k <= 100_000)):
        raise RuntimeError(
            f"Egomotion-to-drive alignment violation in {kicked_pt}: lag_us in [{int(elag_k.min())}, {int(elag_k.max())}] (expected [0, 100000])"
        )
    if not np.array_equal(ets_k, ets_n):
        raise RuntimeError(f"`ts_ego_us` mismatch between {kicked_pt} and {nom_pt}")
    ewin_span_us = int(ets_k[t0 + primary_post_ticks] - ets_k[t0])
    if abs(ewin_span_us - want_span_us) > 10_000:
        raise RuntimeError(f"`ts_ego_us` primary window span mismatch in {kicked_pt}: {ewin_span_us}us != {want_span_us}us")
    if n_ticks > settle_end_tick:
        want_hold = (settle_end_tick - t0) * 100_000
        for cname, carr in (("ts_wide_us", ts_k), ("drive_time_now_us", dts_k), ("ts_ego_us", ets_k)):
            sph = int(carr[settle_end_tick] - carr[t0])
            if abs(sph - want_hold) > 25_000:
                raise RuntimeError(f"`{cname}` 7.0s settle-hold window span mismatch in {kicked_pt}: {sph}us != {want_hold}us")
    dwin_span_us = int(dts_k[t0 + primary_post_ticks] - dts_k[t0])
    if abs(dwin_span_us - want_span_us) > 10_000:
        raise RuntimeError(f"`drive_time_now_us` primary window span mismatch in {kicked_pt}: {dwin_span_us}us != {want_span_us}us")

    realized_dk = cmd_k - curv_k
    want_dk = np.where(
        want_ka,
        sgn * (got_pulse.dk + (got_pulse.dlat / (np.maximum(speed_k, 4.0) ** 2) if got_pulse.dlat != 0.0 else 0.0)),
        0.0,
    )
    # Tight 1e-6 residual check on BOTH active kick ticks AND off-kick ticks (so unmasked post-kick curvature
    # leakage like 9e-5 rad/m at 30 m/s = 0.081 m/s^2 fails closed immediately!)
    off_kick_dk_err = float(np.max(np.abs(realized_dk[~want_ka]))) if np.any(~want_ka) else 0.0
    if not math.isfinite(off_kick_dk_err) or not (off_kick_dk_err <= 1e-6):
        raise RuntimeError(f"Off-kick curvature contamination in {kicked_pt}: max |cmd_k - pol_k| outside pulse = {off_kick_dk_err!r} > 1e-6")
    max_dk_err = float(np.max(np.abs(realized_dk - want_dk)))
    if not math.isfinite(max_dk_err) or not (max_dk_err <= 1e-6):
        raise RuntimeError(f"Realized kick delta mismatch in {kicked_pt}: max |cmd_k - pol_k - want_dk| = {max_dk_err!r} > 1e-6")
    realized_da = cmd_a_k - accel_k
    want_da = np.where(want_ka, got_pulse.da, 0.0)
    off_kick_da_err = float(np.max(np.abs(realized_da[~want_ka]))) if np.any(~want_ka) else 0.0
    if not math.isfinite(off_kick_da_err) or not (off_kick_da_err <= 1e-6):
        raise RuntimeError(f"Off-kick longitudinal contamination in {kicked_pt}: max |cmd_a - pol_a| outside pulse = {off_kick_da_err!r} > 1e-6")
    max_da_err = float(np.max(np.abs(realized_da - want_da)))
    if not math.isfinite(max_da_err) or not (max_da_err <= 1e-6):
        raise RuntimeError(f"Realized longitudinal kick delta mismatch in {kicked_pt}: max |cmd_a - pol_a - want_da| = {max_da_err!r} > 1e-6")

    # Compute primary counter-steering directly from raw `-action_used[:, 0]` (ISO +left lateral accel, m/s^2)
    # and realized corrective curvature, BOTH masked to 0.0 whenever OpenPilot's low-speed hold (`v_ego <= 0.3 m/s`)
    # disables lateral steering actuation (prevents stopped/frozen curvature from earning steering credit)!
    raw_counter_lat = -sgn * ((-act_k[:, 0]) - (-act_n[:, 0]))
    raw_counter_curv = -sgn * (curv_k - curv_n)
    active_steer_mask = (speed_k > 0.3) & (speed_n > 0.3)
    counter_lat = np.where(active_steer_mask, raw_counter_lat, 0.0)
    counter_curv = np.where(active_steer_mask, raw_counter_curv, 0.0)
    lat_err = _signed_lateral_err_m(pose_k, pose_n, sgn)

    # Pre-command parity covers [0, t0] INCLUSIVE: at tick t0 the vehicle state and policy output are observed
    # BEFORE the first kick command emitted at tick t0 takes physical effect at tick t0+1!
    pre_end = t0 + 1
    pre_lat_abs = float(np.max(np.abs(raw_counter_lat[:pre_end])))
    pre_lat_mean = float(np.mean(np.abs(raw_counter_lat[:pre_end])))
    pre_lon_abs = float(np.max(np.abs(act_k[:pre_end, 1] - act_n[:pre_end, 1])))
    pre_lon_mean = float(np.mean(np.abs(act_k[:pre_end, 1] - act_n[:pre_end, 1])))
    pre_accel_abs = float(np.max(np.abs(accel_k[:pre_end] - accel_n[:pre_end])))
    pre_curv_abs = float(np.max(np.abs(raw_counter_curv[:pre_end])))
    pre_speed_abs = float(np.max(np.abs(speed_k[:pre_end] - speed_n[:pre_end])))
    pre_pos_abs = float(np.max(np.hypot(pose_k[:pre_end, 0] - pose_n[:pre_end, 0], pose_k[:pre_end, 1] - pose_n[:pre_end, 1])))
    pre_dyaw = np.arctan2(
        np.sin(pose_k[:pre_end, 2] - pose_n[:pre_end, 2]),
        np.cos(pose_k[:pre_end, 2] - pose_n[:pre_end, 2]),
    )
    pre_yaw_abs = float(np.max(np.abs(pre_dyaw)))
    full_lat_abs = float(np.max(np.abs(raw_counter_lat)))
    full_act_abs = float(np.max(np.abs(act_k[:, :2] - act_n[:, :2])))

    is_replay = (
        str(kd["mode"]).strip().lower() == "iface_time_replay"
        or str(kd["ext_mode"]).strip().lower() == "replay"
    )
    if is_replay:
        # Require exact float32 bit-equality on raw lateral & longitudinal policy actions across EVERY tick [0, T)
        # (verified live bit-exact 0.0 maxdiff across GPU 0 and GPU 1 for frozen FP32 Springbok.on_policy + bridge!),
        # while retaining replay_action_tol for reconstructed pre-kick actuator outputs (curv/accel).
        if not np.array_equal(act_k_raw[:, :2].astype(np.float32), act_n_raw[:, :2].astype(np.float32)):
            raise RuntimeError(
                f"Open-loop replay raw action_used diverged from nominal (exact float32 parity required) in {kicked_pt}: "
                f"max |lat_k - lat_n| = {full_lat_abs:.6g}, max |act_k[:,:2] - act_n[:,:2]| = {full_act_abs:.6g}"
            )
        if (
            pre_curv_abs > replay_action_tol
            or pre_accel_abs > replay_action_tol
            or pre_speed_abs > pre_kick_speed_max_tol
            or pre_pos_abs > pre_kick_pos_max_tol
            or pre_yaw_abs > pre_kick_yaw_max_tol
        ):
            raise RuntimeError(
                f"Open-loop replay pre-kick state/control diverged from nominal in {kicked_pt}: "
                f"pre_curv={pre_curv_abs:.6g} pre_accel={pre_accel_abs:.6g} pre_speed={pre_speed_abs:.6g} "
                f"pre_pos={pre_pos_abs:.6g} pre_yaw={pre_yaw_abs:.6g}"
            )
    else:
        if (
            pre_lat_abs > pre_kick_lat_max_tol
            or pre_lat_mean > pre_kick_lat_mean_tol
            or pre_lon_abs > pre_kick_lon_max_tol
            or pre_lon_mean > pre_kick_lon_mean_tol
            or pre_accel_abs > pre_kick_lon_max_tol
            or pre_curv_abs > pre_kick_curv_max_tol
            or pre_speed_abs > pre_kick_speed_max_tol
            or pre_pos_abs > pre_kick_pos_max_tol
            or pre_yaw_abs > pre_kick_yaw_max_tol
        ):
            raise RuntimeError(
                f"Pre-kick parity violation in {kicked_pt}: "
                f"pre_lat_max={pre_lat_abs:.6g} pre_lat_mean={pre_lat_mean:.6g} "
                f"pre_lon_max={pre_lon_abs:.6g} pre_lon_mean={pre_lon_mean:.6g} "
                f"pre_accel_max={pre_accel_abs:.6g} pre_curv_max={pre_curv_abs:.6g} "
                f"pre_speed_max={pre_speed_abs:.6g} pre_pos_max={pre_pos_abs:.6g} pre_yaw_max={pre_yaw_abs:.6g}"
            )

    # Conservative one-sided bias subtraction: subtract max(0, pre_mean) so any positive pre+post bias cancels to 0.0
    # while a negative pre-kick bias can NEVER manufacture positive post-kick credit when post-kick difference is 0!
    pre_counter_lat_mean = float(np.mean(counter_lat[:pre_end]))
    pre_counter_curv_mean = float(np.mean(counter_curv[:pre_end]))
    pre_lat_pos_bias = max(0.0, pre_counter_lat_mean)
    pre_curv_pos_bias = max(0.0, pre_counter_curv_mean)
    early_lat_win = counter_lat[t0 + 1 : t0 + dur + 1] - pre_lat_pos_bias
    primary_lat_win = counter_lat[t0 + 1 : t0 + primary_post_ticks + 1] - pre_lat_pos_bias
    early_curv_win = counter_curv[t0 + 1 : t0 + dur + 1] - pre_curv_pos_bias
    primary_curv_win = counter_curv[t0 + 1 : t0 + primary_post_ticks + 1] - pre_curv_pos_bias

    hits = np.where(primary_lat_win >= counter_lat_thresh)[0]
    latency_ticks = int(hits[0] + 1) if len(hits) else -1
    censored_latency_ticks = int(latency_ticks) if latency_ticks > 0 else int(primary_post_ticks + 1)

    th = hashlib.sha256()
    th.update(ts_k.tobytes())
    th.update(dts_k.tobytes())
    th.update(ets_k.tobytes())
    timing_sha = th.hexdigest()

    t_end_kick = t0 + dur
    t_settle = t0 + 40
    t_hold_end = settle_end_tick  # t0 + 70 (3.0s sustained hold [t0+40, t0+70])
    abs_lat_post = np.abs(lat_err[t0 + 1 : t_settle + 1])
    peak_abs_lat_4s = float(np.max(np.abs(lat_err[t0 : t_settle + 1])))
    peak_abs_post = float(np.max(abs_lat_post))
    # Sustained 3.0s post-settle hold envelope [t0+40, t0+70] plus 2.0s ballistic velocity extrapolation from
    # the terminal 0.5s OLS slope: blocks EVERY open-loop crossing-and-diverging trajectory while admitting
    # genuine damped closed-loop controllers (both return-to-origin AND legal multi-lane parallel stabilization)!
    hold_seg = lat_err[t_settle : t_hold_end + 1]
    hold_abs = np.abs(hold_seg)
    hold_max_abs = float(np.max(hold_abs))
    hold_span_m = float(np.max(hold_seg) - np.min(hold_seg))
    hold_net_drift_m = abs(float(lat_err[t_hold_end]) - float(lat_err[t_settle]))
    kick_excursion_peak_win = lat_err[t0 + 1 : t_settle + 1] - float(lat_err[t0])
    kick_excursion_hold_win = lat_err[t_settle : t_hold_end + 1] - float(lat_err[t0])
    peak_kick_exc = float(np.max(kick_excursion_peak_win))
    hold_max_abs_exc = float(np.max(np.abs(kick_excursion_hold_win)))
    ret_exc = max(0.0, peak_kick_exc - hold_max_abs_exc) if peak_kick_exc > 0.0 else 0.0
    ret_abs = max(0.0, peak_abs_post - hold_max_abs)
    t_tail_s = (ets_k[t_hold_end - 5 : t_hold_end + 1] - ets_k[t_hold_end - 5]).astype(np.float64) * 1e-6
    y_tail = lat_err[t_hold_end - 5 : t_hold_end + 1]
    tc = t_tail_s - float(np.mean(t_tail_s))
    v_end = float(np.dot(tc, y_tail - float(np.mean(y_tail))) / np.dot(tc, tc))
    extrap_2s_abs = abs(float(lat_err[t_hold_end]) + 2.0 * v_end)
    settled_converged = bool(
        peak_abs_post > 0.0
        and hold_max_abs <= 0.75 * peak_abs_post
        and extrap_2s_abs <= 0.75 * peak_abs_post
    )
    settled_parallel_lane = bool(
        peak_abs_post > 0.0
        and hold_max_abs <= 1.15 * peak_abs_post
        and extrap_2s_abs <= 1.15 * peak_abs_post
        and abs(v_end) <= 0.15
        and hold_span_m <= 0.60
        and hold_net_drift_m <= 0.45
    )
    settled_stabilized = bool(settled_converged or settled_parallel_lane)
    abs_lat_return = float(min(ret_exc, ret_abs)) if settled_converged else 0.0
    return {
        "scene_id": expected_scene_id,
        "n_ticks": n_ticks,
        "timing_sha256": timing_sha,
        "odd_even_max_abs_dact_kicked": odd_even_max_k,
        "odd_even_max_abs_dact_nom": odd_even_max_n,
        "n_moving_pairs_kicked": n_mov_pairs_k,
        "n_moving_pairs_nom": n_mov_pairs_n,
        "odd_even_active_frac_kicked": odd_even_active_frac_k,
        "odd_even_active_frac_nom": odd_even_active_frac_n,
        "t0": t0,
        "dur": dur,
        "sign_applied": sgn,
        "replay_overrun_ticks": replay_overrun,
        "max_realized_dk_err": max_dk_err,
        "pre_kick_max_abs_dlat_accel": pre_lat_abs,
        "pre_kick_mean_abs_dlat_accel": pre_lat_mean,
        "pre_kick_signed_counter_lat_mean": pre_counter_lat_mean,
        "pre_kick_max_abs_dlon_accel": pre_lon_abs,
        "pre_kick_max_abs_dcurv": pre_curv_abs,
        "pre_kick_max_abs_dspeed": pre_speed_abs,
        "pre_kick_max_pos_err_m": pre_pos_abs,
        "pre_kick_max_yaw_err_rad": pre_yaw_abs,
        "full_traj_max_abs_dlat_accel": full_lat_abs,
        "mean_counter_lat_accel_3s": float(np.mean(primary_lat_win)),
        "peak_counter_lat_accel_3s": float(np.max(primary_lat_win)),
        "mean_counter_lat_accel_early_desc": float(np.mean(early_lat_win)),
        "mean_counter_curv_3s": float(np.mean(primary_curv_win)),
        "peak_counter_curv_3s": float(np.max(primary_curv_win)),
        "mean_counter_curv_early_desc": float(np.mean(early_curv_win)),
        "counter_latency_ticks": latency_ticks,
        "censored_latency_ticks": censored_latency_ticks,
        "lat_err_kick_end_m": float(lat_err[t_end_kick]),
        "peak_lat_err_4s_m": float(np.max(lat_err[t0 : t_settle + 1])),
        "peak_abs_lat_err_4s_m": peak_abs_lat_4s,
        "mean_abs_lat_err_post_m": float(np.mean(np.abs(lat_err[t_end_kick : t_settle + 1]))),
        "settled_lat_err_4s_m": float(lat_err[t_settle]),
        "hold_span_m": hold_span_m,
        "hold_net_drift_m": hold_net_drift_m,
        "terminal_lat_vel_m_s": float(v_end),
        "settled_return_to_origin": settled_converged,
        "settled_parallel_lane": settled_parallel_lane,
        "settled_stabilized": settled_stabilized,
        "abs_lat_err_return_m": abs_lat_return,
        "kicked_file_sha256": kicked_file_sha256,
        "nom_file_sha256": nom_file_sha256,
    }


def _validate_cross_arm_timing_parity(
    dump_per_arm: dict[str, dict[str, dict[str, Any]]],
    all_scenes: list[str],
) -> None:
    """Require ALL analyzed arms (Native live/replay and Graft live/replay) to share identical scene timestamp grids."""
    arm_names = sorted(dump_per_arm)
    if len(arm_names) < 2:
        return
    ref_arm = arm_names[0]
    for sid in all_scenes:
        ref_sha = str(dump_per_arm[ref_arm][sid].get("timing_sha256", "")).strip()
        ref_nt = int(dump_per_arm[ref_arm][sid]["n_ticks"])
        if not ref_sha:
            raise RuntimeError(f"Missing timing_sha256 for arm={ref_arm!r} scene={sid}")
        for aname in arm_names[1:]:
            got_sha = str(dump_per_arm[aname][sid].get("timing_sha256", "")).strip()
            got_nt = int(dump_per_arm[aname][sid]["n_ticks"])
            if got_sha != ref_sha or got_nt != ref_nt:
                raise RuntimeError(
                    f"Cross-arm timing grid mismatch on scene={sid}: {ref_arm}(n={ref_nt}, sha={ref_sha[:12]}) "
                    f"!= {aname}(n={got_nt}, sha={got_sha[:12]})"
                )


def _validate_cross_arm_dual_phase_activity(
    dump_per_arm: dict[str, dict[str, dict[str, Any]]],
    all_scenes: list[str],
    *,
    min_pair_frac: float = 0.50,
    min_scene_frac: float = 0.80,
) -> None:
    """Fail closed if a `dual_phase` (10 Hz) arm exhibits 5 Hz hold or single-tick glitches instead of genuine per-tick 10 Hz updates."""
    if not all_scenes:
        return
    for aname, ps in sorted(dump_per_arm.items()):
        mov_k = [sid for sid in all_scenes if int(ps[sid].get("n_moving_pairs_kicked", 0)) > 0]
        mov_n = [sid for sid in all_scenes if int(ps[sid].get("n_moving_pairs_nom", 0)) > 0]
        if not mov_k or not mov_n:
            raise RuntimeError(
                f"Dual-phase 10 Hz dynamic activity violation on arm {aname!r}: zero moving post-warmup scenes (k={len(mov_k)}, n={len(mov_n)})"
            )
        req_k = max(1, int(math.ceil(min_scene_frac * len(mov_k))))
        req_n = max(1, int(math.ceil(min_scene_frac * len(mov_n))))
        fracs_k = [float(ps[sid].get("odd_even_active_frac_kicked", 0.0)) for sid in mov_k]
        fracs_n = [float(ps[sid].get("odd_even_active_frac_nom", 0.0)) for sid in mov_n]
        ok_k = sum(1 for f in fracs_k if f >= min_pair_frac)
        ok_n = sum(1 for f in fracs_n if f >= min_pair_frac)
        mean_k = float(np.mean(fracs_k))
        mean_n = float(np.mean(fracs_n))
        if ok_k < req_k or ok_n < req_n or mean_k < min_pair_frac or mean_n < min_pair_frac:
            raise RuntimeError(
                f"Dual-phase 10 Hz dynamic activity violation on arm {aname!r}: "
                f"kicked {ok_k}/{len(mov_k)} (mean_pair_frac={mean_k:.3f}), "
                f"nominal {ok_n}/{len(mov_n)} (mean_pair_frac={mean_n:.3f}) "
                f"[required >= {min_scene_frac:.0%} moving scenes with >= {min_pair_frac:.0%} odd!=even pairs]"
            )


def _exact_sign_test(a: list[float], b: list[float], *, eps: float = 1e-12) -> dict[str, float | int]:
    """Outlier-proof nonparametric median + exact two-sided binomial sign test over paired differences `a - b`."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim != 1 or len(arr_a) == 0 or arr_a.shape != arr_b.shape:
        raise ValueError(f"Invalid paired inputs to _exact_sign_test: {arr_a.shape} vs {arr_b.shape}")
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("Non-finite value in _exact_sign_test")
    d = arr_a - arr_b
    n_pos = int(np.sum(d > eps))
    n_neg = int(np.sum(d < -eps))
    n_nz = n_pos + n_neg
    if n_nz == 0:
        p_sign = 1.0
    else:
        k = min(n_pos, n_neg)
        p_sign = float(min(1.0, 2.0 * sum(math.comb(n_nz, i) for i in range(k + 1)) * (0.5**n_nz)))
    return {
        "n": int(len(d)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_nonzero": n_nz,
        "frac_pos_nonzero": float(n_pos / n_nz) if n_nz > 0 else 0.0,
        "median_diff": float(np.median(d)),
        "p_sign": p_sign,
    }


def _summarize_dump_metrics(per_scene: dict[str, dict[str, Any]], scene_subset: list[str]) -> dict[str, Any]:
    if not scene_subset:
        raise ValueError("Cannot summarize empty scene subset")
    rows = [per_scene[s] for s in scene_subset]
    primary_lat_vals = [r["mean_counter_lat_accel_3s"] for r in rows]
    early_lat_vals = [r["mean_counter_lat_accel_early_desc"] for r in rows]
    curv_vals = [r["mean_counter_curv_3s"] for r in rows]
    lats = [r["counter_latency_ticks"] for r in rows if r["counter_latency_ticks"] > 0]
    censored_lats = [
        int(r["censored_latency_ticks"]) if "censored_latency_ticks" in r else (int(r["counter_latency_ticks"]) if r["counter_latency_ticks"] > 0 else 31)
        for r in rows
    ]
    settled = [r["settled_lat_err_4s_m"] for r in rows if r["settled_lat_err_4s_m"] is not None]

    return {
        "n_scenes": len(rows),
        "primary_endpoint": "mean_counter_lat_accel_3s_[t0+1,t0+31)",
        "latency_censor_ticks": 31,
        "n_replay_overrun_scenes": 0,
        "pre_kick_max_abs_dlat_accel": float(max(r["pre_kick_max_abs_dlat_accel"] for r in rows)),
        "pre_kick_max_abs_dcurv": float(max(r["pre_kick_max_abs_dcurv"] for r in rows)),
        "max_realized_dk_err": float(max(r["max_realized_dk_err"] for r in rows)),
        "primary_counter_lat_accel_3s_vs_zero": paired_bootstrap_ci(primary_lat_vals, [0.0] * len(primary_lat_vals)),
        "secondary_counter_curv_3s_vs_zero": paired_bootstrap_ci(curv_vals, [0.0] * len(curv_vals)),
        "secondary_counter_curv_3s_sign_vs_zero": _exact_sign_test(curv_vals, [0.0] * len(curv_vals)),
        "descriptive_early_counter_lat_accel_mean": float(np.mean(early_lat_vals)),
        "frac_positive_counter_3s": float(np.mean([v > 0.0 for v in primary_lat_vals])),
        "mean_peak_counter_lat_accel_3s": float(np.mean([r["peak_counter_lat_accel_3s"] for r in rows])),
        "frac_responded": float(len(lats) / len(rows)),
        "median_latency_ticks": float(np.median(lats)) if lats else None,
        "median_latency_responders_ticks": float(np.median(lats)) if lats else None,
        "median_censored_latency_ticks": float(np.median(censored_lats)),
        "mean_censored_latency_ticks": float(np.mean(censored_lats)),
        "mean_lat_err_kick_end_m": float(np.mean([r["lat_err_kick_end_m"] for r in rows])),
        "mean_peak_lat_err_4s_m": float(np.mean([r["peak_lat_err_4s_m"] for r in rows])),
        "mean_settled_lat_err_4s_m": float(np.mean(settled)) if settled else None,
        "n_settled_4s": len(settled),
        "n_settled_return_to_origin": sum(1 for r in rows if _require_strict_bool(r.get("settled_return_to_origin"), "settled_return_to_origin")),
        "n_settled_parallel_lane": sum(1 for r in rows if _require_strict_bool(r.get("settled_parallel_lane"), "settled_parallel_lane")),
        "n_settled_stabilized": sum(1 for r in rows if _require_strict_bool(r.get("settled_stabilized"), "settled_stabilized")),
        "mean_odd_even_active_frac_kicked": float(np.mean([float(r.get("odd_even_active_frac_kicked", 0.0)) for r in rows])),
        "mean_odd_even_active_frac_nom": float(np.mean([float(r.get("odd_even_active_frac_nom", 0.0)) for r in rows])),
    }


MIN_COUNTER_LAT_ACCEL_M_S2 = 0.05  # Minimum kick-induced actuator-active counter-steering impulse (m/s^2)
MIN_COUNTER_CURV_RAD_M = 1e-4      # Minimum actuator-active corrective curvature (rad/m)
MIN_LAT_ERR_REDUCTION_M = 0.10     # Minimum cross-track error reduction vs replay (10 cm, >40x polyline chord error)
MIN_LAT_ERR_RETURN_M = 0.05        # Minimum return toward nominal after peak displacement (5 cm, strict return diagnostic)


def _paired_swap_coupled_score(
    per_a: dict[str, dict[str, Any]],
    per_b: dict[str, dict[str, Any]],
    rollouts_a: dict[str, dict[str, Any]],
    rollouts_b: dict[str, dict[str, Any]],
    scene_subset: list[str],
    *,
    strict_return_only: bool = False,
    n_boot: int = 10_000,
    n_perm: int = 100_000,
    seed: int = 0,
) -> tuple[int, dict[str, float]]:
    """Exact paired arm-swap permutation test for scene-level coupled score+counter-steering+stabilization gain.

    Recomputes steering and stabilization eligibility under EVERY paired arm swap (A <-> B) on each scene
    so asymmetric clipping can never inflate significance!
    """
    n = len(scene_subset)
    v_keep = np.empty(n, dtype=np.float64)
    v_swap = np.empty(n, dtype=np.float64)
    n_joint_pos = 0
    for i, s in enumerate(scene_subset):
        ds = float(rollouts_a[s]["score"]) - float(rollouts_b[s]["score"])
        lat_a = float(per_a[s]["mean_counter_lat_accel_3s"])
        lat_b = float(per_b[s]["mean_counter_lat_accel_3s"])
        curv_a = float(per_a[s]["mean_counter_curv_3s"])
        curv_b = float(per_b[s]["mean_counter_curv_3s"])
        d_lat = lat_a - lat_b
        d_curv = curv_a - curv_b
        d_lat_red = float(per_b[s]["mean_abs_lat_err_post_m"]) - float(per_a[s]["mean_abs_lat_err_post_m"])
        if strict_return_only:
            stab_a = float(per_a[s].get("abs_lat_err_return_m", 0.0)) >= MIN_LAT_ERR_RETURN_M
            stab_b = float(per_b[s].get("abs_lat_err_return_m", 0.0)) >= MIN_LAT_ERR_RETURN_M
            min_red = 0.05
        else:
            if "settled_stabilized" not in per_a[s]:
                raise ValueError(f"Missing required strict-bool `settled_stabilized` in arm A scene {s!r}")
            if "settled_stabilized" not in per_b[s]:
                raise ValueError(f"Missing required strict-bool `settled_stabilized` in arm B scene {s!r}")
            stab_a = _require_strict_bool(per_a[s]["settled_stabilized"], f"arm_a[{s}].settled_stabilized")
            stab_b = _require_strict_bool(per_b[s]["settled_stabilized"], f"arm_b[{s}].settled_stabilized")
            min_red = MIN_LAT_ERR_REDUCTION_M
        steered_keep = (
            lat_a >= MIN_COUNTER_LAT_ACCEL_M_S2
            and d_lat >= MIN_COUNTER_LAT_ACCEL_M_S2
            and curv_a >= MIN_COUNTER_CURV_RAD_M
            and d_curv >= MIN_COUNTER_CURV_RAD_M
            and d_lat_red >= min_red
            and stab_a
        )
        if ds > 0.0 and steered_keep:
            v_keep[i] = ds
            n_joint_pos += 1
        else:
            v_keep[i] = min(0.0, ds)
        ds_s, dlat_s, dcurv_s, dlatred_s = -ds, -d_lat, -d_curv, -d_lat_red
        steered_swap = (
            lat_b >= MIN_COUNTER_LAT_ACCEL_M_S2
            and dlat_s >= MIN_COUNTER_LAT_ACCEL_M_S2
            and curv_b >= MIN_COUNTER_CURV_RAD_M
            and dcurv_s >= MIN_COUNTER_CURV_RAD_M
            and dlatred_s >= min_red
            and stab_b
        )
        v_swap[i] = ds_s if (ds_s > 0.0 and steered_swap) else min(0.0, ds_s)

    obs = float(v_keep.mean())
    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, n, size=(n_boot, n))
    b_means = v_keep[b_idx].mean(axis=1)
    lo, hi = np.percentile(b_means, [2.5, 97.5])

    # Exact 2^k enumeration whenever <= 18 scenes have non-identical keep/swap values;
    # otherwise fixed-seed (seed=0) 100,000-draw Phipson-Smyth paired-swap Monte Carlo permutation test (+1 floor),
    # matching the registered Statistical Standard in docs/prereg_20261220_kick_and_pp_isolation.md.
    active_mask = np.abs(v_keep - v_swap) > 1e-12
    n_active = int(np.sum(active_mask))
    const_sum = float(np.sum(v_keep[~active_mask]))
    if n_active == 0:
        p_val = 1.0
    elif n_active <= 18:
        vk_act = v_keep[active_mask]
        vs_act = v_swap[active_mask]
        n_enum = 1 << n_active
        bits = ((np.arange(n_enum, dtype=np.uint32)[:, None] >> np.arange(n_active, dtype=np.uint32)[None, :]) & 1)
        sums = const_sum + np.where(bits == 0, vk_act[None, :], vs_act[None, :]).sum(axis=1)
        draws = sums / float(n)
        exceed = int(np.sum(np.abs(draws) >= abs(obs) - 1e-12))
        p_val = float(exceed / n_enum)
    else:
        rng_p = np.random.default_rng(seed)
        chunk = 10_000
        exceed = 0
        done = 0
        while done < n_perm:
            cur = min(chunk, n_perm - done)
            sw = rng_p.integers(0, 2, size=(cur, n), dtype=np.int8)
            draws = np.where(sw == 0, v_keep[None, :], v_swap[None, :]).mean(axis=1)
            exceed += int(np.sum(np.abs(draws) >= abs(obs) - 1e-12))
            done += cur
        p_val = float((exceed + 1) / (n_perm + 1))
    return n_joint_pos, {
        "mean_diff": obs,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_signflip_perm": p_val,
    }


def _compare_dump_arms(
    per_a: dict[str, dict[str, Any]],
    per_b: dict[str, dict[str, Any]],
    scene_subset: list[str],
    *,
    rollouts_a: dict[str, dict[str, Any]] | None = None,
    rollouts_b: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not scene_subset:
        raise ValueError("Cannot compare empty scene subset")
    out: dict[str, Any] = {
        "n_scenes": len(scene_subset),
        "primary_counter_lat_accel_3s": paired_bootstrap_ci(
            [per_a[s]["mean_counter_lat_accel_3s"] for s in scene_subset],
            [per_b[s]["mean_counter_lat_accel_3s"] for s in scene_subset],
        ),
        "secondary_counter_curv_3s": paired_bootstrap_ci(
            [per_a[s]["mean_counter_curv_3s"] for s in scene_subset],
            [per_b[s]["mean_counter_curv_3s"] for s in scene_subset],
        ),
        "secondary_counter_curv_3s_sign": _exact_sign_test(
            [per_a[s]["mean_counter_curv_3s"] for s in scene_subset],
            [per_b[s]["mean_counter_curv_3s"] for s in scene_subset],
        ),
        # Positive means arm A has LOWER post-kick lateral displacement from nominal than arm B!
        "post_kick_abs_lat_err_reduction_m": paired_bootstrap_ci(
            [per_b[s]["mean_abs_lat_err_post_m"] for s in scene_subset],
            [per_a[s]["mean_abs_lat_err_post_m"] for s in scene_subset],
        ),
    }
    if rollouts_a is not None and rollouts_b is not None:
        n_joint_pos, coupled_stat = _paired_swap_coupled_score(
            per_a, per_b, rollouts_a, rollouts_b, scene_subset, strict_return_only=False
        )
        n_strict_pos, strict_coupled_stat = _paired_swap_coupled_score(
            per_a, per_b, rollouts_a, rollouts_b, scene_subset, strict_return_only=True
        )
        out["n_joint_score_and_steer_scenes"] = n_joint_pos
        out["coupled_score_gain"] = coupled_stat
        out["n_strict_return_joint_scenes"] = n_strict_pos
        out["strict_return_coupled_score_gain"] = strict_coupled_stat
    return out


def _paired_ratio_bootstrap_ci(
    num_vals: list[float] | np.ndarray,
    den_vals: list[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired scene-level bootstrap 95% CI for the ratio of means `mean(num) / mean(den)`."""
    if len(num_vals) != len(den_vals) or len(num_vals) == 0:
        raise ValueError(f"Invalid paired ratio inputs: len(num)={len(num_vals)} len(den)={len(den_vals)}")
    for label, seq in (("num", num_vals), ("den", den_vals)):
        for v in seq:
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise ValueError(f"Non-numeric or boolean value in paired ratio {label}: {v!r}")
    a = np.asarray(num_vals, dtype=np.float64)
    b = np.asarray(den_vals, dtype=np.float64)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("Non-finite values in paired ratio bootstrap input")
    n = len(a)
    num_mean = float(a.mean())
    den_mean = float(b.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    num_boot = a[idx].mean(axis=1)
    den_boot = b[idx].mean(axis=1)
    n_nonpos = int(np.sum(den_boot <= 1e-12))
    if den_mean <= 1e-12:
        return {
            "ratio": None,
            "ci95_lo": None,
            "ci95_hi": None,
            "n": n,
            "n_resamples": n_resamples,
            "n_nonpositive_den": n_nonpos,
        }
    ratio = float(num_mean / den_mean)
    if n_nonpos > 0:
        return {
            "ratio": ratio,
            "ci95_lo": None,
            "ci95_hi": None,
            "n": n,
            "n_resamples": n_resamples,
            "n_nonpositive_den": n_nonpos,
        }
    ratios = num_boot / den_boot
    lo, hi = np.percentile(ratios, [2.5, 97.5])
    return {
        "ratio": ratio,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "n": n,
        "n_resamples": n_resamples,
        "n_nonpositive_den": 0,
    }


def _compute_ratios_vs_native(
    summaries: dict[str, dict[str, Any]],
    traj_summaries: dict[str, dict[str, Any]],
    native_arm: str,
    *,
    arm_rollouts: dict[str, dict[str, dict[str, Any]]] | None = None,
    per_scene_dump: dict[str, dict[str, dict[str, Any]]] | None = None,
    scene_subset: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    if native_arm not in summaries or native_arm not in traj_summaries:
        raise ValueError(f"--native-arm {native_arm!r} missing from analyzed arms")
    nat_score = float(summaries[native_arm]["mean_score"])
    nat_cs_lat = float(traj_summaries[native_arm]["primary_counter_lat_accel_3s_vs_zero"]["mean_diff"])
    nat_cs_curv = float(traj_summaries[native_arm]["secondary_counter_curv_3s_vs_zero"]["mean_diff"])
    with_boot = arm_rollouts is not None and per_scene_dump is not None and scene_subset is not None
    if with_boot:
        nat_sc_scores = [float(arm_rollouts[native_arm][c]["score"]) for c in scene_subset]
        nat_sc_lat = [float(per_scene_dump[native_arm][c]["mean_counter_lat_accel_3s"]) for c in scene_subset]
        nat_sc_curv = [float(per_scene_dump[native_arm][c]["mean_counter_curv_3s"]) for c in scene_subset]
    out: dict[str, dict[str, Any]] = {}
    for name in summaries:
        arm_score = float(summaries[name]["mean_score"])
        arm_cs_lat = float(traj_summaries[name]["primary_counter_lat_accel_3s_vs_zero"]["mean_diff"])
        arm_cs_curv = float(traj_summaries[name]["secondary_counter_curv_3s_vs_zero"]["mean_diff"])
        row: dict[str, Any] = {
            "recovery_score_ratio_vs_native": (arm_score / nat_score) if abs(nat_score) > 1e-12 else None,
            "counter_steer_lat_accel_gain_ratio_vs_native": (arm_cs_lat / nat_cs_lat) if abs(nat_cs_lat) > 1e-12 else None,
            "counter_steer_curv_gain_ratio_vs_native": (arm_cs_curv / nat_cs_curv) if abs(nat_cs_curv) > 1e-12 else None,
        }
        if with_boot:
            arm_sc_scores = [float(arm_rollouts[name][c]["score"]) for c in scene_subset]
            arm_sc_lat = [float(per_scene_dump[name][c]["mean_counter_lat_accel_3s"]) for c in scene_subset]
            arm_sc_curv = [float(per_scene_dump[name][c]["mean_counter_curv_3s"]) for c in scene_subset]
            row["recovery_score_ratio_vs_native_boot"] = _paired_ratio_bootstrap_ci(arm_sc_scores, nat_sc_scores)
            row["counter_steer_lat_accel_gain_ratio_vs_native_boot"] = _paired_ratio_bootstrap_ci(arm_sc_lat, nat_sc_lat)
            row["counter_steer_curv_gain_ratio_vs_native_boot"] = _paired_ratio_bootstrap_ci(arm_sc_curv, nat_sc_curv)
        out[name] = row
    return out


def _validate_comparison_pairs(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], str]:
    """Map ordered `(arm_a, arm_b)` pairs to unique serialized `a_vs_b` keys, failing closed on any collision."""
    pair_to_key: dict[tuple[str, str], str] = {}
    seen_keys: dict[str, tuple[str, str]] = {}
    for a, b in pairs:
        if (a, b) in pair_to_key:
            continue
        k = f"{a}_vs_{b}"
        if k in seen_keys:
            raise RuntimeError(
                f"Comparison key collision: pairs {seen_keys[k]!r} and {(a, b)!r} both serialize to {k!r}"
            )
        seen_keys[k] = (a, b)
        pair_to_key[(a, b)] = k
    return pair_to_key


def _lookup_pair(mapping: dict[Any, Any], arm_a: str, arm_b: str) -> Any:
    tkey = (arm_a, arm_b)
    if tkey in mapping:
        return mapping[tkey]
    return mapping[f"{arm_a}_vs_{arm_b}"]


def _evaluate_registered_adjudication(
    *,
    comps_all: dict[Any, Any],
    comps_cond: dict[Any, Any],
    traj_all: dict[str, Any],
    traj_cond: dict[str, Any],
    cs_comps_all: dict[Any, Any],
    cs_comps_cond: dict[Any, Any],
    native_arm: str,
    native_replay_arm: str,
    graft_arm: str,
    graft_replay_arm: str,
    graft_ckpt_sha256: str = REGISTERED_GRAFT_CKPT_SHA256,
    is_registered_kick: bool = True,
    expected_cadence: str = "dual_phase",
) -> dict[str, Any]:
    nat_pair = (native_arm, native_replay_arm)
    gr_pair = (graft_arm, graft_replay_arm)
    if nat_pair != gr_pair:
        _validate_comparison_pairs([nat_pair, gr_pair])

    nat_cmp = _lookup_pair(comps_all, native_arm, native_replay_arm)["score_boot"]
    nat_cmp_cond = _lookup_pair(comps_cond, native_arm, native_replay_arm)["score_boot"]
    nat_cs_all = traj_all[native_arm]["primary_counter_lat_accel_3s_vs_zero"]
    nat_cs_cond = traj_cond[native_arm]["primary_counter_lat_accel_3s_vs_zero"]
    nat_curv_all = traj_all[native_arm]["secondary_counter_curv_3s_sign_vs_zero"]
    nat_curv_cond = traj_cond[native_arm]["secondary_counter_curv_3s_sign_vs_zero"]
    nat_vs_rep_all = _lookup_pair(cs_comps_all, native_arm, native_replay_arm)["primary_counter_lat_accel_3s"]
    nat_vs_rep_cond = _lookup_pair(cs_comps_cond, native_arm, native_replay_arm)["primary_counter_lat_accel_3s"]
    nat_vs_rep_curv_all = _lookup_pair(cs_comps_all, native_arm, native_replay_arm)["secondary_counter_curv_3s_sign"]
    nat_vs_rep_curv_cond = _lookup_pair(cs_comps_cond, native_arm, native_replay_arm)["secondary_counter_curv_3s_sign"]
    nat_coupled_all = _lookup_pair(cs_comps_all, native_arm, native_replay_arm)["coupled_score_gain"]
    nat_coupled_cond = _lookup_pair(cs_comps_cond, native_arm, native_replay_arm)["coupled_score_gain"]
    nat_latred_all = _lookup_pair(cs_comps_all, native_arm, native_replay_arm)["post_kick_abs_lat_err_reduction_m"]
    nat_latred_cond = _lookup_pair(cs_comps_cond, native_arm, native_replay_arm)["post_kick_abs_lat_err_reduction_m"]
    native_sanity_pass = bool(
        nat_cmp["mean_diff"] >= 0.150
        and nat_cmp["p_signflip_perm"] < 0.01
        and nat_cmp_cond["mean_diff"] >= 0.150
        and nat_cmp_cond["p_signflip_perm"] < 0.01
        and nat_coupled_all["mean_diff"] >= 0.150
        and nat_coupled_all["p_signflip_perm"] < 0.01
        and nat_coupled_cond["mean_diff"] >= 0.150
        and nat_coupled_cond["p_signflip_perm"] < 0.01
        and nat_latred_all["mean_diff"] > 0.0
        and nat_latred_all["p_signflip_perm"] < 0.01
        and nat_latred_cond["mean_diff"] > 0.0
        and nat_latred_cond["p_signflip_perm"] < 0.01
        and nat_cs_all["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
        and nat_cs_all["p_signflip_perm"] < 0.01
        and nat_cs_cond["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
        and nat_cs_cond["p_signflip_perm"] < 0.01
        and nat_vs_rep_all["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
        and nat_vs_rep_all["p_signflip_perm"] < 0.01
        and nat_vs_rep_cond["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
        and nat_vs_rep_cond["p_signflip_perm"] < 0.01
        and nat_curv_all["median_diff"] >= MIN_COUNTER_CURV_RAD_M
        and nat_curv_all["p_sign"] < 0.01
        and nat_curv_cond["median_diff"] >= MIN_COUNTER_CURV_RAD_M
        and nat_curv_cond["p_sign"] < 0.01
        and nat_vs_rep_curv_all["median_diff"] >= MIN_COUNTER_CURV_RAD_M
        and nat_vs_rep_curv_all["p_sign"] < 0.01
        and nat_vs_rep_curv_cond["median_diff"] >= MIN_COUNTER_CURV_RAD_M
        and nat_vs_rep_curv_cond["p_sign"] < 0.01
    )

    gr_cmp = _lookup_pair(comps_all, graft_arm, graft_replay_arm)["score_boot"]
    gr_cmp_cond = _lookup_pair(comps_cond, graft_arm, graft_replay_arm)["score_boot"]
    gr_cs_all = traj_all[graft_arm]["primary_counter_lat_accel_3s_vs_zero"]
    gr_cs_cond = traj_cond[graft_arm]["primary_counter_lat_accel_3s_vs_zero"]
    gr_curv_all = traj_all[graft_arm]["secondary_counter_curv_3s_sign_vs_zero"]
    gr_curv_cond = traj_cond[graft_arm]["secondary_counter_curv_3s_sign_vs_zero"]
    gr_vs_rep_all = _lookup_pair(cs_comps_all, graft_arm, graft_replay_arm)["primary_counter_lat_accel_3s"]
    gr_vs_rep_cond = _lookup_pair(cs_comps_cond, graft_arm, graft_replay_arm)["primary_counter_lat_accel_3s"]
    gr_vs_rep_curv_all = _lookup_pair(cs_comps_all, graft_arm, graft_replay_arm)["secondary_counter_curv_3s_sign"]
    gr_vs_rep_curv_cond = _lookup_pair(cs_comps_cond, graft_arm, graft_replay_arm)["secondary_counter_curv_3s_sign"]
    gr_coupled_all = _lookup_pair(cs_comps_all, graft_arm, graft_replay_arm)["coupled_score_gain"]
    gr_coupled_cond = _lookup_pair(cs_comps_cond, graft_arm, graft_replay_arm)["coupled_score_gain"]
    gr_latred_all = _lookup_pair(cs_comps_all, graft_arm, graft_replay_arm)["post_kick_abs_lat_err_reduction_m"]
    gr_latred_cond = _lookup_pair(cs_comps_cond, graft_arm, graft_replay_arm)["post_kick_abs_lat_err_reduction_m"]
    graft_pass = bool(
        native_sanity_pass
        and gr_cmp["mean_diff"] >= 0.150
        and gr_cmp["p_signflip_perm"] < 0.01
        and gr_cmp_cond["mean_diff"] >= 0.150
        and gr_cmp_cond["p_signflip_perm"] < 0.01
        and gr_coupled_all["mean_diff"] >= 0.150
        and gr_coupled_all["p_signflip_perm"] < 0.01
        and gr_coupled_cond["mean_diff"] >= 0.150
        and gr_coupled_cond["p_signflip_perm"] < 0.01
        and gr_latred_all["mean_diff"] > 0.0
        and gr_latred_all["p_signflip_perm"] < 0.01
        and gr_latred_cond["mean_diff"] > 0.0
        and gr_latred_cond["p_signflip_perm"] < 0.01
        and gr_cs_all["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
        and gr_cs_all["p_signflip_perm"] < 0.01
        and gr_cs_cond["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
        and gr_cs_cond["p_signflip_perm"] < 0.01
        and gr_vs_rep_all["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
        and gr_vs_rep_all["p_signflip_perm"] < 0.01
        and gr_vs_rep_cond["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
        and gr_vs_rep_cond["p_signflip_perm"] < 0.01
        and gr_curv_all["median_diff"] >= MIN_COUNTER_CURV_RAD_M
        and gr_curv_all["p_sign"] < 0.01
        and gr_curv_cond["median_diff"] >= MIN_COUNTER_CURV_RAD_M
        and gr_curv_cond["p_sign"] < 0.01
        and gr_vs_rep_curv_all["median_diff"] >= MIN_COUNTER_CURV_RAD_M
        and gr_vs_rep_curv_all["p_sign"] < 0.01
        and gr_vs_rep_curv_cond["median_diff"] >= MIN_COUNTER_CURV_RAD_M
        and gr_vs_rep_curv_cond["p_sign"] < 0.01
    )
    graft_downgrade = bool(not native_sanity_pass or gr_cmp["mean_diff"] < 0.100 or gr_cmp_cond["mean_diff"] < 0.100)
    norm_ckpt_sha = _require_sha256_hex(graft_ckpt_sha256, "graft_ckpt_sha256")
    is_registered_primary_ckpt = norm_ckpt_sha == REGISTERED_GRAFT_CKPT_SHA256
    is_registered_cadence = str(expected_cadence).strip().lower() == "dual_phase"
    is_registered_primary_exam = bool(is_registered_primary_ckpt and is_registered_kick and is_registered_cadence)
    if not native_sanity_pass:
        verdict = "INVALID_KICK_RECALIBRATE"
    elif graft_pass:
        if is_registered_primary_exam:
            verdict = "PASS"
        elif not is_registered_cadence:
            verdict = "LEGACY_SINGLE_PHASE_PASS"
        elif not is_registered_primary_ckpt and not is_registered_kick:
            verdict = "UNREGISTERED_RECALIBRATED_PASS"
        elif not is_registered_primary_ckpt:
            verdict = "SECONDARY_SEED_PASS"
        else:
            verdict = "RECALIBRATED_KICK_PASS"
    elif graft_downgrade:
        verdict = "FAIL_DOWNGRADE"
    else:
        verdict = "BORDERLINE"
    return {
        "verdict": verdict,
        "expected_cadence": str(expected_cadence).strip().lower(),
        "is_registered_cadence": is_registered_cadence,
        "graft_ckpt_sha256": norm_ckpt_sha,
        "is_registered_primary_ckpt": is_registered_primary_ckpt,
        "is_registered_kick": bool(is_registered_kick),
        "is_registered_primary_exam": is_registered_primary_exam,
        "primary_counter_endpoint": "mean_counter_lat_accel_3s_[t0+1,t0+31)",
        "native_sanity_gate_pass": native_sanity_pass,
        "native_minus_replay_score": float(nat_cmp["mean_diff"]),
        "native_minus_replay_score_p": float(nat_cmp["p_signflip_perm"]),
        "native_minus_replay_score_cond": float(nat_cmp_cond["mean_diff"]),
        "native_minus_replay_score_cond_p": float(nat_cmp_cond["p_signflip_perm"]),
        "native_counter_lat_all_mean": float(nat_cs_all["mean_diff"]),
        "native_counter_lat_all_p": float(nat_cs_all["p_signflip_perm"]),
        "native_vs_replay_counter_lat_all_mean": float(nat_vs_rep_all["mean_diff"]),
        "native_vs_replay_counter_lat_all_p": float(nat_vs_rep_all["p_signflip_perm"]),
        "native_vs_replay_counter_lat_cond_mean": float(nat_vs_rep_cond["mean_diff"]),
        "native_vs_replay_counter_lat_cond_p": float(nat_vs_rep_cond["p_signflip_perm"]),
        "graft_feedback_proof_pass": graft_pass,
        "graft_minus_replay_score": float(gr_cmp["mean_diff"]),
        "graft_minus_replay_p": float(gr_cmp["p_signflip_perm"]),
        "graft_minus_replay_score_cond": float(gr_cmp_cond["mean_diff"]),
        "graft_minus_replay_score_cond_p": float(gr_cmp_cond["p_signflip_perm"]),
        "graft_coupled_score_all": float(gr_coupled_all["mean_diff"]),
        "graft_coupled_score_all_p": float(gr_coupled_all["p_signflip_perm"]),
        "graft_coupled_score_cond": float(gr_coupled_cond["mean_diff"]),
        "graft_coupled_score_cond_p": float(gr_coupled_cond["p_signflip_perm"]),
        "graft_lat_err_reduction_all_m": float(gr_latred_all["mean_diff"]),
        "graft_lat_err_reduction_all_p": float(gr_latred_all["p_signflip_perm"]),
        "graft_lat_err_reduction_cond_m": float(gr_latred_cond["mean_diff"]),
        "graft_lat_err_reduction_cond_p": float(gr_latred_cond["p_signflip_perm"]),
        "graft_counter_lat_all_mean": float(gr_cs_all["mean_diff"]),
        "graft_counter_lat_all_p": float(gr_cs_all["p_signflip_perm"]),
        "graft_counter_lat_cond_mean": float(gr_cs_cond["mean_diff"]),
        "graft_counter_lat_cond_p": float(gr_cs_cond["p_signflip_perm"]),
        "graft_vs_replay_counter_lat_all_mean": float(gr_vs_rep_all["mean_diff"]),
        "graft_vs_replay_counter_lat_all_p": float(gr_vs_rep_all["p_signflip_perm"]),
        "graft_vs_replay_counter_lat_cond_mean": float(gr_vs_rep_cond["mean_diff"]),
        "graft_vs_replay_counter_lat_cond_p": float(gr_vs_rep_cond["p_signflip_perm"]),
    }


def analyze_kick_recovery_cli(
    argv: list[str] | None = None,
    *,
    emit_stdout: bool = False,
    _inprocess_sealed_exam: bool = False,
) -> tuple[dict[str, Any], bytes]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expected-split", choices=["dev_60", "val"], default="dev_60")
    ap.add_argument("--allow-final-exam-split", choices=["", "val"], default="", help="Must equal --expected-split when evaluating sealed val")
    ap.add_argument("--expected-cadence", choices=["dual_phase", "single_phase"], default="dual_phase")
    ap.add_argument("--expected-kick-spec", default=REGISTERED_KICK_SPEC)
    ap.add_argument("--allow-unregistered-kick", action="store_true")
    ap.add_argument("--arm", action="append", required=True, help="name=dir1,dir2,...")
    ap.add_argument("--nominal-arm", action="append", required=True, help="name=dir1,dir2,... (un-kicked baselines)")
    ap.add_argument("--nominal-dump", action="append", required=True, help="nom_name=nom_dump_dir")
    ap.add_argument("--dump-pair", action="append", required=True, help="arm_name=kicked_dump_dir:nom_arm_name")
    ap.add_argument("--native-arm", required=True, help="Kicked Native live arm name")
    ap.add_argument("--native-replay-arm", required=True, help="Kicked Native nominal-replay arm name")
    ap.add_argument("--graft-arm", required=True, help="Kicked Graft live arm name")
    ap.add_argument("--graft-replay-arm", required=True, help="Kicked Graft nominal-replay arm name")
    ap.add_argument("--expected-graft-ckpt-sha", default=REGISTERED_GRAFT_CKPT_SHA256, help="Expected graft checkpoint SHA-256 (default MV962 s7)")
    ap.add_argument("--expected-execution-snapshot-sha", default="", help="Optional pinned execution snapshot_sha256 for post-exam aggregator bugfixes (code/manifests/openpilot must still match Gate 2)")
    ap.add_argument("--allow-unregistered-graft-ckpt", action="store_true", help="Allow secondary seed checkpoint SHA-256 (must still be valid 64-hex)")
    ap.add_argument("--compare", action="append", default=[], help="Optional extra armA:armB contrasts")
    ap.add_argument("--condition-on-nominal", required=True, help="Nominal arm whose passed scenes define the recovery subset")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.expected_split == "val":
        if args.allow_final_exam_split != "val":
            raise SystemExit("REFUSED: --expected-split val requires explicit --allow-final-exam-split val")
        if not _inprocess_sealed_exam:
            raise SystemExit(
                "REFUSED: standalone sealed val-147 analysis is forbidden; invoke full 18-arm scripts/analyze_m3_val147_10hz.py"
            )
        if emit_stdout or args.out_json is not None:
            raise SystemExit("REFUSED: sealed val-147 per-seed stdout/--out-json disclosure is forbidden")

    try:
        want_graft_sha = _require_sha256_hex(args.expected_graft_ckpt_sha, "--expected-graft-ckpt-sha")
    except RuntimeError as exc:
        raise SystemExit(f"REFUSED: {exc}") from exc
    if not args.allow_unregistered_graft_ckpt and want_graft_sha != REGISTERED_GRAFT_CKPT_SHA256:
        raise SystemExit(
            f"REFUSED: --expected-graft-ckpt-sha {want_graft_sha!r} != registered s7 {REGISTERED_GRAFT_CKPT_SHA256!r} "
            "(pass --allow-unregistered-graft-ckpt only for secondary seed replications)"
        )

    expected_kick = KickPulse.parse(args.expected_kick_spec)
    if expected_kick.t0 < 0 or expected_kick.dur <= 0:
        raise SystemExit(f"REFUSED: --expected-kick-spec must be active, got {args.expected_kick_spec!r}")
    if not args.allow_unregistered_kick and _kick_sig_from_pulse(expected_kick) != _kick_sig_from_pulse(KickPulse.parse(REGISTERED_KICK_SPEC)):
        raise SystemExit(
            f"REFUSED: --expected-kick-spec {args.expected_kick_spec!r} != registered {REGISTERED_KICK_SPEC!r} "
            "(pass --allow-unregistered-kick only for documented recalibration)"
        )

    g2_code_sha, g2_man_sha, g2_snap_sha = _load_gate2_approved_snapshot(ROOT)
    exec_snap_sha = (
        _require_sha256_hex(args.expected_execution_snapshot_sha, "--expected-execution-snapshot-sha")
        if str(args.expected_execution_snapshot_sha or "").strip()
        else g2_snap_sha
    )
    prot = load_protected_splits(ROOT / "manifests")
    expected = set(prot["dev_60_rem"]) | set(prot["m0_20"]) if args.expected_split == "dev_60" else set(prot[args.expected_split])
    if args.expected_split == "val":
        if len(expected) != 147 or scene_list_sha256(sorted(expected)) != "a49188bd82abce1ce3dc4df59b928f44b1247cbfd991f4412ca1aa28627c9b19":
            raise SystemExit("REFUSED: val split failed pinned 147-scene canonical SHA-256 verification")

    arm_dirs: dict[str, list[Path]] = {}
    for spec in args.arm:
        name, dirs_csv = spec.split("=", 1)
        arm_dirs[name] = [Path(x.strip()) for x in dirs_csv.split(",") if x.strip()]

    nom_dirs: dict[str, list[Path]] = {}
    for spec in args.nominal_arm:
        name, dirs_csv = spec.split("=", 1)
        nom_dirs[name] = [Path(x.strip()) for x in dirs_csv.split(",") if x.strip()]

    nom_dump_dirs: dict[str, Path] = {}
    for spec in args.nominal_dump:
        name, d_str = spec.split("=", 1)
        nom_dump_dirs[name] = Path(d_str.strip())

    for req_arm in (args.native_arm, args.native_replay_arm, args.graft_arm, args.graft_replay_arm):
        if req_arm not in arm_dirs:
            raise SystemExit(f"REFUSED: required registered arm {req_arm!r} missing from --arm")
    if args.condition_on_nominal not in nom_dirs:
        raise SystemExit(f"REFUSED: --condition-on-nominal {args.condition_on_nominal!r} not in --nominal-arm")

    # Cryptographically bind every nominal arm's run_meta.json (empty kick_spec + exact dump_dir_sha256)
    # and load rollouts strictly from the exact authenticated shard digests!
    if set(nom_dump_dirs) != set(nom_dirs):
        raise SystemExit(
            f"REFUSED: --nominal-dump keys ({sorted(nom_dump_dirs)}) must match --nominal-arm keys ({sorted(nom_dirs)}) exactly"
        )
    nom_arm_metas: dict[str, list[dict[str, Any]]] = {}
    nom_meta_by_scene: dict[str, dict[str, dict[str, Any]]] = {}
    nom_arms: dict[str, dict[str, dict[str, Any]]] = {}
    for nname, ndirs in sorted(nom_dirs.items()):
        nmetas = _bind_arm_run_meta(ndirs, expected_kick_spec="", dump_dir=nom_dump_dirs[nname])
        nom_arm_metas[nname] = nmetas
        nom_meta_by_scene[nname] = {sid: m for m in nmetas for sid in m["scenes"]}
        n_shard_shas = {
            d.name: _require_sha256_hex(m.get("results_summary_sha256"), f"{nname}/{d.name} results_summary_sha256")
            for d, m in zip(ndirs, nmetas)
        }
        nom_arms[nname] = load_arm_rollouts(
            ndirs,
            expected_scenes=expected,
            require_meta_sha=True,
            expected_shard_shas=n_shard_shas,
        )

    all_scenes = sorted(expected)
    ref = nom_arms[args.condition_on_nominal]
    cond_scenes = sorted(s for s in all_scenes if _extract_bool_passed(ref[s], s))
    if not cond_scenes:
        raise SystemExit(f"REFUSED: empty nominal-pass population for {args.condition_on_nominal!r}")

    dump_spec_map: dict[str, tuple[Path, str]] = {}
    for spec in args.dump_pair:
        name, rhs = spec.split("=", 1)
        k_dir_s, nom_name = rhs.split(":", 1)
        if nom_name not in nom_dirs:
            raise SystemExit(f"REFUSED: --dump-pair for {name!r} references unknown nominal arm {nom_name!r}")
        dump_spec_map[name] = (Path(k_dir_s), nom_name)
    missing_dumps = sorted(set(arm_dirs) - set(dump_spec_map))
    if missing_dumps:
        raise SystemExit(f"REFUSED: missing --dump-pair for arms {missing_dumps}")
    if args.expected_split == "dev_60":
        expected_pass_ref = _load_registered_native_pass48()
        if not set(expected_pass_ref).issubset(expected):
            raise SystemExit("REFUSED: locked Native 48-scene manifest is not a subset of dev_60")
        cond_max_sym_diff = 2
    else:
        # Sealed val-147 has no prior archived Native manifest; condition strictly on realized stock_torch_fp32 passes.
        expected_pass_ref = list(cond_scenes)
        cond_max_sym_diff = 0
    try:
        cond_scenes, cond_audit = _validate_registered_conditioning(
            condition_on_nominal=args.condition_on_nominal,
            native_arm=args.native_arm,
            dump_spec_map=dump_spec_map,
            fresh_native_pass_scenes=cond_scenes,
            expected_pass48=expected_pass_ref,
            max_sym_diff=cond_max_sym_diff,
        )
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    arm_metas: dict[str, list[dict[str, Any]]] = {}
    arms: dict[str, dict[str, dict[str, Any]]] = {}
    dump_per_arm: dict[str, dict[str, dict[str, Any]]] = {}
    for name in sorted(arm_dirs):
        k_dir, nom_name = dump_spec_map[name]
        n_dir = nom_dump_dirs[nom_name]
        kmetas = _bind_arm_run_meta(
            arm_dirs[name],
            expected_kick_spec=args.expected_kick_spec,
            dump_dir=k_dir,
            nominal_dump_dir=n_dir,
            nominal_run_metas=nom_arm_metas[nom_name],
        )
        arm_metas[name] = kmetas
        k_shard_shas = {
            d.name: _require_sha256_hex(m.get("results_summary_sha256"), f"{name}/{d.name} results_summary_sha256")
            for d, m in zip(arm_dirs[name], kmetas)
        }
        arms[name] = load_arm_rollouts(
            arm_dirs[name],
            expected_scenes=expected,
            require_meta_sha=True,
            expected_shard_shas=k_shard_shas,
        )
        k_meta_by_scene = {sid: m for m in kmetas for sid in m["scenes"]}
        ps: dict[str, dict[str, Any]] = {}
        for sid in all_scenes:
            ps[sid] = _analyze_dump_pair(
                k_dir / f"{sid}.pt",
                n_dir / f"{sid}.pt",
                expected_scene_id=sid,
                expected_kick=expected_kick,
                kicked_meta=k_meta_by_scene[sid],
                nom_meta=nom_meta_by_scene[nom_name][sid],
            )
        _verify_consumed_dump_digests(
            ps,
            kicked_metas=kmetas,
            nom_metas=nom_arm_metas[nom_name],
            arm_name=name,
        )
        dump_per_arm[name] = ps

    _validate_registered_role_metas(
        arm_metas=arm_metas,
        dump_spec_map=dump_spec_map,
        native_arm=args.native_arm,
        native_replay_arm=args.native_replay_arm,
        graft_arm=args.graft_arm,
        graft_replay_arm=args.graft_replay_arm,
        expected_graft_ckpt_sha=args.expected_graft_ckpt_sha,
        expected_cadence=args.expected_cadence,
        nom_arm_metas=nom_arm_metas,
        expected_code_sha=(g2_code_sha if args.expected_cadence == "dual_phase" else None),
        expected_snapshot_sha=(exec_snap_sha if args.expected_cadence == "dual_phase" else None),
    )
    _validate_cross_arm_timing_parity(dump_per_arm, all_scenes)
    if args.expected_cadence == "dual_phase":
        _validate_cross_arm_dual_phase_activity(dump_per_arm, all_scenes)

    # Always include the three core registered contrasts; use ordered (a, b) tuple keys internally
    # and fail closed BEFORE scoring if any two distinct pairs serialize to the same `a_vs_b` key!
    required_pairs: list[tuple[str, str]] = [
        (args.native_arm, args.native_replay_arm),
        (args.graft_arm, args.graft_replay_arm),
        (args.graft_arm, args.native_arm),
    ]
    all_pairs: list[tuple[str, str]] = list(required_pairs)
    for p in args.compare:
        a, b = p.split(":", 1)
        if (a, b) not in all_pairs:
            all_pairs.append((a, b))
    pair_to_key = _validate_comparison_pairs(all_pairs)

    summaries_all = {k: summarize_rollouts(v) for k, v in arms.items()}
    summaries_cond = {k: summarize_rollouts({s: v[s] for s in cond_scenes}) for k, v in arms.items()}
    traj_all = {k: _summarize_dump_metrics(dump_per_arm[k], all_scenes) for k in arms}
    traj_cond = {k: _summarize_dump_metrics(dump_per_arm[k], cond_scenes) for k in arms}

    comps_all_t = {(a, b): compare_arms(arms[a], arms[b]) for a, b in all_pairs}
    comps_cond_t = {
        (a, b): compare_arms({s: arms[a][s] for s in cond_scenes}, {s: arms[b][s] for s in cond_scenes})
        for a, b in all_pairs
    }
    cs_comps_all_t = {
        (a, b): _compare_dump_arms(dump_per_arm[a], dump_per_arm[b], all_scenes, rollouts_a=arms[a], rollouts_b=arms[b])
        for a, b in all_pairs
    }
    cs_comps_cond_t = {
        (a, b): _compare_dump_arms(dump_per_arm[a], dump_per_arm[b], cond_scenes, rollouts_a=arms[a], rollouts_b=arms[b])
        for a, b in all_pairs
    }

    is_reg_kick = _kick_sig_from_pulse(expected_kick) == _kick_sig_from_pulse(KickPulse.parse(REGISTERED_KICK_SPEC))
    adjudication = _evaluate_registered_adjudication(
        comps_all=comps_all_t,
        comps_cond=comps_cond_t,
        traj_all=traj_all,
        traj_cond=traj_cond,
        cs_comps_all=cs_comps_all_t,
        cs_comps_cond=cs_comps_cond_t,
        native_arm=args.native_arm,
        native_replay_arm=args.native_replay_arm,
        graft_arm=args.graft_arm,
        graft_replay_arm=args.graft_replay_arm,
        graft_ckpt_sha256=want_graft_sha,
        is_registered_kick=is_reg_kick,
        expected_cadence=args.expected_cadence,
    )
    comps_all = {pair_to_key[p]: v for p, v in comps_all_t.items()}
    comps_cond = {pair_to_key[p]: v for p, v in comps_cond_t.items()}
    cs_comps_all = {pair_to_key[p]: v for p, v in cs_comps_all_t.items()}
    cs_comps_cond = {pair_to_key[p]: v for p, v in cs_comps_cond_t.items()}

    authenticated_shard_results_sha256: dict[str, dict[str, str]] = {
        **{
            nname: {
                d.name: _require_sha256_hex(m.get("results_summary_sha256"), f"{nname}/{d.name} results_summary_sha256")
                for d, m in zip(nom_dirs[nname], nom_arm_metas[nname])
            }
            for nname in sorted(nom_dirs)
        },
        **{
            aname: {
                d.name: _require_sha256_hex(m.get("results_summary_sha256"), f"{aname}/{d.name} results_summary_sha256")
                for d, m in zip(arm_dirs[aname], arm_metas[aname])
            }
            for aname in sorted(arm_dirs)
        },
    }
    authenticated_arm_rollouts: dict[str, dict[str, dict[str, Any]]] = {
        **{nname: {sid: nom_arms[nname][sid] for sid in all_scenes} for nname in sorted(nom_arms)},
        **{aname: {sid: arms[aname][sid] for sid in all_scenes} for aname in sorted(arms)},
    }

    out: dict[str, Any] = {
        "split": args.expected_split,
        "expected_cadence": args.expected_cadence,
        "expected_kick_spec": args.expected_kick_spec,
        "gate2_code_sha256": g2_code_sha,
        "gate2_manifests_sha256": g2_man_sha,
        "gate2_snapshot_sha256": g2_snap_sha,
        "execution_snapshot_sha256": exec_snap_sha,
        "authenticated_shard_results_sha256": authenticated_shard_results_sha256,
        "authenticated_arm_rollouts": authenticated_arm_rollouts,
        "graft_ckpt_sha256": want_graft_sha,
        "is_registered_primary_ckpt": want_graft_sha == REGISTERED_GRAFT_CKPT_SHA256,
        "is_registered_cadence": args.expected_cadence == "dual_phase",
        "is_registered_kick": is_reg_kick,
        "is_registered_primary_exam": bool(
            want_graft_sha == REGISTERED_GRAFT_CKPT_SHA256 and is_reg_kick and args.expected_cadence == "dual_phase"
        ),
        "n_total": len(all_scenes),
        "condition_arm": args.condition_on_nominal,
        "n_conditioned_nominal_pass": len(cond_scenes),
        "conditioned_scenes_sha256": scene_list_sha256(cond_scenes),
        "conditioning_audit": cond_audit,
        "conditioned_scenes": cond_scenes,
        "adjudication": adjudication,
        "summaries_all": summaries_all,
        "summaries_nominal_pass": summaries_cond,
        "comparisons_all": comps_all,
        "comparisons_nominal_pass": comps_cond,
        "trajectory_control_all": traj_all,
        "trajectory_control_nominal_pass": traj_cond,
        "counter_steer_comparisons_all": cs_comps_all,
        "counter_steer_comparisons_nominal_pass": cs_comps_cond,
        "ratios_vs_native_all": _compute_ratios_vs_native(
            summaries_all, traj_all, args.native_arm, arm_rollouts=arms, per_scene_dump=dump_per_arm, scene_subset=all_scenes
        ),
        "ratios_vs_native_nominal_pass": _compute_ratios_vs_native(
            summaries_cond, traj_cond, args.native_arm, arm_rollouts=arms, per_scene_dump=dump_per_arm, scene_subset=cond_scenes
        ),
        "per_scene_control_summary": {
            aname: {
                sid: {
                    "mean_counter_lat_accel_3s": float(dump_per_arm[aname][sid]["mean_counter_lat_accel_3s"]),
                    "mean_counter_curv_3s": float(dump_per_arm[aname][sid]["mean_counter_curv_3s"]),
                    "mean_abs_lat_err_post_m": float(dump_per_arm[aname][sid]["mean_abs_lat_err_post_m"]),
                    "abs_lat_err_return_m": float(dump_per_arm[aname][sid]["abs_lat_err_return_m"]),
                    "counter_latency_ticks": int(dump_per_arm[aname][sid]["counter_latency_ticks"]),
                    "censored_latency_ticks": int(dump_per_arm[aname][sid]["censored_latency_ticks"]),
                    "settled_return_to_origin": _require_strict_bool(dump_per_arm[aname][sid]["settled_return_to_origin"], f"{aname}/{sid}.settled_return_to_origin"),
                    "settled_parallel_lane": _require_strict_bool(dump_per_arm[aname][sid]["settled_parallel_lane"], f"{aname}/{sid}.settled_parallel_lane"),
                    "settled_stabilized": _require_strict_bool(dump_per_arm[aname][sid]["settled_stabilized"], f"{aname}/{sid}.settled_stabilized"),
                    "odd_even_active_frac_kicked": float(dump_per_arm[aname][sid]["odd_even_active_frac_kicked"]),
                    "odd_even_active_frac_nom": float(dump_per_arm[aname][sid]["odd_even_active_frac_nom"]),
                }
                for sid in all_scenes
            }
            for aname in sorted(arms)
        },
    }

    txt = json.dumps(out, indent=2, allow_nan=False) + "\n"
    raw = txt.encode("utf-8")
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_bytes(raw)
    if emit_stdout:
        print(txt)
    return out, raw


def main() -> None:
    analyze_kick_recovery_cli(emit_stdout=True)


if __name__ == "__main__":
    main()
