#!/usr/bin/env python3
"""Fail-closed Milestone 3 aggregator for the locked one-shot sealed val-147 (n=147) 10 Hz (dual_phase) final exam.

Authenticates all 18 preregistered val-147 arms (Block A: 10 nominal/deranged/Control-A arms; Block B: 8 KickPulse arms)
strictly against Gate-2-approved snapshot digests, pinned frozen weights, pinned 60-scene 10 Hz dev-60 deranged donor bank,
uniform openpilot_code_sha256 across all 18 arms, and producer-reconciled in-process analyze_kick_recovery_cli outputs.
Zero assert statements (python -O safe).
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.vision_bridge_bench.homotopy_driver import CAM_SYNC_TOL_US, canonical_scene_uuid
from experiments.vision_bridge_bench.split_guard import load_protected_splits, scene_list_sha256
from scripts.aggregate_results import (
    _extract_bool_passed,
    compare_arms,
    load_arm_rollouts,
    paired_bootstrap_ci,
    summarize_rollouts,
)
from scripts.analyze_kick_recovery import (
    REGISTERED_ENCODER_DTYPE,
    REGISTERED_ENCODER_REVISION,
    REGISTERED_ENCODER_WEIGHTS_SHA256,
    REGISTERED_GRAFT_SEED_SHA256S,
    REGISTERED_KICK_SPEC,
    REGISTERED_MANIFESTS_SHA256,
    REGISTERED_ONNX_SHA256,
    REGISTERED_POLICY_PT_SHA256,
    REGISTERED_SLICES_SHA256,
    _compare_dump_arms,
    _compute_ratios_vs_native,
    _evaluate_registered_adjudication,
    _exact_sign_test,
    _load_gate2_approved_openpilot_sha,
    _load_gate2_approved_snapshot,
    _reconcile_dump_with_meta,
    _require_sha256_hex,
    _validate_registered_conditioning,
    _verify_local_manifests_sha256,
    analyze_kick_recovery_cli,
)
from scripts.analyze_m26_10hz_3seed import (
    PRIMARY_COUNTER_ENDPOINT,
    REQUIRED_SHARED_NATIVE_SECTIONS,
    REQUIRED_SHARED_TOP_KEYS,
    SEEDS,
    _paired_ratio_bootstrap_ci,
    _parse_authenticated_per_seed_stdout,
    _require_exact_int,
    _require_finite_num,
    _require_strict_bool,
    _strict_equal,
    _validate_boot_block,
    _validate_rollout_summary_block,
    _validate_sign_block,
)

PINNED_VAL147_SHA256 = "a49188bd82abce1ce3dc4df59b928f44b1247cbfd991f4412ca1aa28627c9b19"
PINNED_M3_DERANGED_BANK_SHA256 = "8aeb004ba4c315a98d311ebe3b7cdf6da7543b9a7628a9572c3ca9375fd9de59"
# Pinned Gate-3 PASS execution snapshot (commit 79bdff8) under which all 36 sealed val-147 shards ran.
# Post-exam adjudication patch touches ONLY scripts/ (experiments/, manifests/, and openpilot_code_sha256 are unchanged).
LOCKED_VAL147_EXECUTION_SNAPSHOT_SHA256 = "1a02344ac67e37079ab4aa34ef4db78d1756edc80c3c765712ff970c6fe50764"
CANON_M3_DUMP_BASE = "/data/alpasim/vision_graft_bench/dumps"
CANON_M3_DERANGED_BANK = "/data/alpasim/vision_graft_bench/banks/mv_dev60_10hz_ext_bank"
CANON_M3_CKPT_DIR = "/data/vision_graft_bench/ckpts"
REGISTERED_RAW962_SEED_SHA256S = {
    "s7": "e7814e001523d3f06a4649471ef883bcb7670ce6f2011890c48221fa73f687ff",
    "s42": "c0d0b0c49661095c3385d0495c2b3dd06631f572225410c6bd38d091c25f94d2",
    "s1337": "6a22d456865c70839ce433ea80f5a362dc724de0f2626e74a4c2c6af865f2401",
}
REGISTERED_MV_CKPT_PATHS = {
    "s7": f"{CANON_M3_CKPT_DIR}/7290cda337d1f2d5_wild_mv962_6m_lswft_s7_16k_final.pt",
    "s42": f"{CANON_M3_CKPT_DIR}/6a820ab3f10eeaa4_wild_mv962_6m_lswft_s42_16k_final.pt",
    "s1337": f"{CANON_M3_CKPT_DIR}/e1068a7a02f6d330_vgb_mv962_6m_lswft_s1337_16k_final.pt",
}
REGISTERED_MV_GCS_CKPTS = {
    "s7": "homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt",
    "s42": "homotopy_20261218/wild_v2_out/wild_mv962_6m_lswft_s42_16k_final.pt",
    "s1337": "vision_graft_bench/wave_a_out/vgb_mv962_6m_lswft_s1337_16k_final.pt",
}
REGISTERED_RAW_CKPT_PATHS = {
    "s7": f"{CANON_M3_CKPT_DIR}/e7814e001523d3f0_vgb_raw962_6m_lswft_s7_16k_final.pt",
    "s42": f"{CANON_M3_CKPT_DIR}/c0d0b0c49661095c_vgb_raw962_6m_lswft_s42_16k_final.pt",
    "s1337": f"{CANON_M3_CKPT_DIR}/6a22d456865c7083_vgb_raw962_6m_lswft_s1337_16k_final.pt",
}
REGISTERED_RAW_GCS_CKPTS = {
    "s7": "vision_graft_bench/wave_b_out/vgb_raw962_6m_lswft_s7_16k_final.pt",
    "s42": "vision_graft_bench/wave_b_out/vgb_raw962_6m_lswft_s42_16k_final.pt",
    "s1337": "vision_graft_bench/wave_b_out/vgb_raw962_6m_lswft_s1337_16k_final.pt",
}
_HEX64_LOWER = frozenset("0123456789abcdef")


def _assert_no_symlink_ancestors(p: Path, label: str) -> None:
    if p.is_symlink() or os.path.realpath(str(p)) != os.path.abspath(str(p)):
        raise RuntimeError(f"Refusing symlinked path (or symlinked ancestor) for {label}: {p}")


def _require_exact_lower_sha256(val: Any, label: str) -> str:
    if not isinstance(val, str) or len(val) != 64 or any(c not in _HEX64_LOWER for c in val):
        raise RuntimeError(f"Noncanonical SHA-256 digest for {label}: {val!r} (expected exact 64-char lowercase hex)")
    return val


def _val147_dirs(runs_root: Path, prefix: str) -> list[Path]:
    return [
        runs_root / f"val_{prefix}_g0",
        runs_root / f"val_{prefix}_g1",
    ]


def _paired_ratio_diff_bootstrap_ci(
    nom_gr_vals: list[float] | np.ndarray,
    nom_nat_vals: list[float] | np.ndarray,
    kick_gr_vals: list[float] | np.ndarray,
    kick_nat_vals: list[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired scene-level bootstrap 95% CI for `(mean(nom_gr)/mean(nom_nat)) - (mean(kick_gr)/mean(kick_nat))`."""
    n = len(nom_gr_vals)
    if n == 0 or any(len(seq) != n for seq in (nom_nat_vals, kick_gr_vals, kick_nat_vals)):
        raise ValueError(
            f"Invalid paired ratio-diff lengths: nom_gr={len(nom_gr_vals)} nom_nat={len(nom_nat_vals)} "
            f"kick_gr={len(kick_gr_vals)} kick_nat={len(kick_nat_vals)}"
        )
    for label, seq in (
        ("nom_gr", nom_gr_vals),
        ("nom_nat", nom_nat_vals),
        ("kick_gr", kick_gr_vals),
        ("kick_nat", kick_nat_vals),
    ):
        for v in seq:
            if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
                raise ValueError(f"Non-numeric or boolean value in paired ratio-diff {label}: {v!r}")
    ng = np.asarray(nom_gr_vals, dtype=np.float64)
    nn = np.asarray(nom_nat_vals, dtype=np.float64)
    kg = np.asarray(kick_gr_vals, dtype=np.float64)
    kn = np.asarray(kick_nat_vals, dtype=np.float64)
    if not (np.all(np.isfinite(ng)) and np.all(np.isfinite(nn)) and np.all(np.isfinite(kg)) and np.all(np.isfinite(kn))):
        raise ValueError("Non-finite values in paired ratio-diff bootstrap input")
    nn_m = float(nn.mean())
    kn_m = float(kn.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    ng_b = ng[idx].mean(axis=1)
    nn_b = nn[idx].mean(axis=1)
    kg_b = kg[idx].mean(axis=1)
    kn_b = kn[idx].mean(axis=1)
    n_nonpos = int(np.sum((nn_b <= 1e-12) | (kn_b <= 1e-12)))
    if nn_m <= 1e-12 or kn_m <= 1e-12:
        return {
            "diff_ratio": None,
            "nom_ratio": (float(ng.mean() / nn_m) if nn_m > 1e-12 else None),
            "kick_ratio": (float(kg.mean() / kn_m) if kn_m > 1e-12 else None),
            "ci95_lo": None,
            "ci95_hi": None,
            "boot_frac_le_zero": None,
            "boot_frac_ge_zero": None,
            "n": n,
            "n_resamples": n_resamples,
            "n_nonpositive_den": n_nonpos,
        }
    nom_r = float(ng.mean() / nn_m)
    kick_r = float(kg.mean() / kn_m)
    diff_r = float(nom_r - kick_r)
    if n_nonpos > 0:
        return {
            "diff_ratio": diff_r,
            "nom_ratio": nom_r,
            "kick_ratio": kick_r,
            "ci95_lo": None,
            "ci95_hi": None,
            "boot_frac_le_zero": None,
            "boot_frac_ge_zero": None,
            "n": n,
            "n_resamples": n_resamples,
            "n_nonpositive_den": n_nonpos,
        }
    diffs = (ng_b / nn_b) - (kg_b / kn_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff_ratio": diff_r,
        "nom_ratio": nom_r,
        "kick_ratio": kick_r,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "boot_frac_le_zero": float((diffs <= 0.0).mean()),
        "boot_frac_ge_zero": float((diffs >= 0.0).mean()),
        "n": n,
        "n_resamples": n_resamples,
        "n_nonpositive_den": 0,
    }


def _load_authenticated_val147_arm(
    runs_root: Path,
    prefix: str,
    *,
    expected_mode: str,
    expected_ext_mode: str,
    expected_rig_canon: str,
    expected_use_tele: bool,
    expected_ckpt_sha: str,
    expected_ckpt_path: str = "",
    expected_gcs_ckpt: str = "",
    expected_dump_ext: bool = False,
    expected_deranged_sha: str,
    expected_code_sha: str,
    expected_snapshot_sha: str,
    expected_scenes: set[str],
) -> tuple[dict[str, dict[str, Any]], dict[str, str], set[str], list[dict[str, Any]]]:
    """Fail-closed authenticator for Block A val-147 10 Hz arms (nominal, 10 Hz deranged, and raw962 Control A)."""
    dirs = _val147_dirs(runs_root, prefix)
    val_sorted = sorted(expected_scenes)
    mid = (len(val_sorted) + 1) // 2
    want_by_shard = {f"val_{prefix}_g0": val_sorted[:mid], f"val_{prefix}_g1": val_sorted[mid:]}
    want_dump_dir = f"{CANON_M3_DUMP_BASE}/{prefix}"
    want_der_dir = CANON_M3_DERANGED_BANK if expected_deranged_sha else ""
    shard_shas: dict[str, str] = {}
    op_shas: set[str] = set()
    metas: list[dict[str, Any]] = []
    want_alpha = 0.0 if expected_mode == "stock_torch_fp32" else 1.0
    _assert_no_symlink_ancestors(runs_root, f"runs_root {runs_root}")
    for d in dirs:
        _assert_no_symlink_ancestors(d, f"val-147 shard directory {d}")
        sim_d = d / "sim"
        if sim_d.is_symlink() or (sim_d / "aggregate").is_symlink():
            raise RuntimeError(f"Refusing symlinked sim/aggregate path under {d}")
        nested_res = d / "sim" / "aggregate" / "results-summary.json"
        if nested_res.exists() or nested_res.is_symlink():
            raise RuntimeError(f"Refusing val-147 shard {d} with unexpected nested {nested_res}")
        mp = d / "run_meta.json"
        if mp.is_symlink():
            raise RuntimeError(f"Refusing symlinked run_meta.json in {d}")
        if not mp.is_file():
            raise FileNotFoundError(f"Missing required run_meta.json in {d}")
        res_root_p = d / "results-summary.json"
        if res_root_p.is_symlink():
            raise RuntimeError(f"Refusing symlinked results-summary.json in {d}")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        want_gpu = "0" if d.name.endswith("_g0") else "1"
        for mk, want_s in (
            ("run_name", d.name),
            ("gpu_id", want_gpu),
            ("mode", expected_mode),
            ("ext_mode", expected_ext_mode),
            ("cadence", "dual_phase"),
            ("rig_canon", expected_rig_canon),
            ("dtype", "fp32"),
            ("warmup", "zero"),
            ("kick_spec", ""),
            ("replay_dir", ""),
            ("replay_dir_sha256", ""),
            ("dump_dir", want_dump_dir),
            ("dump_ext_spec", ""),
            ("deranged_dir", want_der_dir),
        ):
            got_s = meta.get(mk)
            if not isinstance(got_s, str) or got_s != want_s:
                raise RuntimeError(f"Arm {d} noncanonical {mk}={got_s!r} != exact registered {want_s!r}")
        if _require_strict_bool(meta.get("use_tele"), f"{d.name}.use_tele") is not expected_use_tele:
            raise RuntimeError(f"Arm {d} use_tele={meta.get('use_tele')!r} != {expected_use_tele!r}")
        if _require_strict_bool(meta.get("dump_images"), f"{d.name}.dump_images") is not False:
            raise RuntimeError(f"Arm {d} dump_images={meta.get('dump_images')!r} != False")
        if _require_strict_bool(meta.get("dump_ext"), f"{d.name}.dump_ext") is not expected_dump_ext:
            raise RuntimeError(f"Arm {d} dump_ext={meta.get('dump_ext')!r} != {expected_dump_ext!r}")
        got_alpha = _require_finite_num(meta.get("alpha"), f"{d.name}.alpha")
        if not math.isfinite(got_alpha) or got_alpha != want_alpha:
            raise RuntimeError(f"Arm {d} alpha={got_alpha!r} != exact registered {want_alpha!r}")
        if _require_exact_lower_sha256(meta.get("policy_pt_sha256"), f"{d.name}.policy_pt_sha256") != REGISTERED_POLICY_PT_SHA256:
            raise RuntimeError(f"Arm {d} policy_pt_sha256 != pinned Springbok policy")
        if _require_exact_lower_sha256(meta.get("manifests_sha256"), f"{d.name}.manifests_sha256") != REGISTERED_MANIFESTS_SHA256:
            raise RuntimeError(f"Arm {d} manifests_sha256 != pinned manifests")
        if _require_exact_lower_sha256(meta.get("code_sha256"), f"{d.name}.code_sha256") != expected_code_sha:
            raise RuntimeError(f"Arm {d} code_sha256 != Gate-2-approved {expected_code_sha}")
        if _require_exact_lower_sha256(meta.get("snapshot_sha256"), f"{d.name}.snapshot_sha256") != expected_snapshot_sha:
            raise RuntimeError(f"Arm {d} snapshot_sha256 != Gate-2-approved {expected_snapshot_sha}")
        op_shas.add(_require_exact_lower_sha256(meta.get("openpilot_code_sha256"), f"{d.name}.openpilot_code_sha256"))
        extra = meta.get("extra_ckpts_sha256")
        if not isinstance(extra, list) or extra != []:
            raise RuntimeError(f"Arm {d} must have empty extra_ckpts_sha256=[], got {extra!r}")
        if expected_mode == "stock_torch_fp32":
            for ek in ("ckpt_path", "gcs_ckpt", "ckpt_sha256", "encoder_revision", "encoder_weights_sha256", "encoder_dtype"):
                if meta.get(ek) != "":
                    raise RuntimeError(f"Native arm {d} must have exact empty {ek}='', got {meta.get(ek)!r}")
            if _require_exact_lower_sha256(meta.get("onnx_sha256"), f"{d.name}.onnx_sha256") != REGISTERED_ONNX_SHA256:
                raise RuntimeError(f"Native arm {d} onnx_sha256 != pinned ONNX")
            if _require_exact_lower_sha256(meta.get("slices_sha256"), f"{d.name}.slices_sha256") != REGISTERED_SLICES_SHA256:
                raise RuntimeError(f"Native arm {d} slices_sha256 != pinned slices.json")
        else:
            got_ckpt = _require_exact_lower_sha256(meta.get("ckpt_sha256"), f"{d.name}.ckpt_sha256")
            if got_ckpt != expected_ckpt_sha:
                raise RuntimeError(f"Arm {d} ckpt_sha256={got_ckpt} != {expected_ckpt_sha}")
            if expected_ckpt_path and meta.get("ckpt_path") != expected_ckpt_path:
                raise RuntimeError(f"Arm {d} ckpt_path={meta.get('ckpt_path')!r} != exact registered {expected_ckpt_path!r}")
            if expected_gcs_ckpt and meta.get("gcs_ckpt") != expected_gcs_ckpt:
                raise RuntimeError(f"Arm {d} gcs_ckpt={meta.get('gcs_ckpt')!r} != exact registered {expected_gcs_ckpt!r}")
            if meta.get("encoder_revision") != REGISTERED_ENCODER_REVISION:
                raise RuntimeError(f"Arm {d} encoder_revision={meta.get('encoder_revision')!r} != exact {REGISTERED_ENCODER_REVISION!r}")
            got_enc = _require_exact_lower_sha256(meta.get("encoder_weights_sha256"), f"{d.name}.encoder_weights_sha256")
            if got_enc != REGISTERED_ENCODER_WEIGHTS_SHA256:
                raise RuntimeError(f"Arm {d} encoder_weights_sha256={got_enc} != pinned V-JEPA 2")
            if meta.get("encoder_dtype") != REGISTERED_ENCODER_DTYPE:
                raise RuntimeError(f"Arm {d} encoder_dtype={meta.get('encoder_dtype')!r} != exact {REGISTERED_ENCODER_DTYPE!r}")
        if expected_deranged_sha:
            got_der = _require_exact_lower_sha256(meta.get("deranged_dir_sha256"), f"{d.name}.deranged_dir_sha256")
            if got_der != expected_deranged_sha:
                raise RuntimeError(f"Deranged arm {d} deranged_dir_sha256={got_der} != pinned {expected_deranged_sha}")
        else:
            if meta.get("deranged_dir_sha256") != "":
                raise RuntimeError(f"Non-deranged arm {d} unexpectedly recorded deranged_dir_sha256={meta.get('deranged_dir_sha256')!r}")
        scenes = meta.get("scenes")
        if not isinstance(scenes, list) or not scenes or len(scenes) != len(set(scenes)):
            raise RuntimeError(f"Arm {d} invalid scenes list in run_meta.json")
        if sorted(str(x) for x in scenes) != want_by_shard[d.name]:
            raise RuntimeError(
                f"Arm {d} shard scenes do not match canonical {d.name} half assignment "
                f"(got {len(scenes)} scenes, expected {len(want_by_shard[d.name])})"
            )
        _require_exact_lower_sha256(meta.get("dump_dir_sha256"), f"{d.name}.dump_dir_sha256")
        shard_shas[d.name] = _require_exact_lower_sha256(meta.get("results_summary_sha256"), f"{d.name}.results_summary_sha256")
        metas.append(meta)
    if len(op_shas) != 1:
        raise RuntimeError(f"Arm {prefix!r} shards have mismatched openpilot_code_sha256: {sorted(op_shas)}")
    rolls = load_arm_rollouts(
        dirs,
        expected_scenes=expected_scenes,
        require_meta_sha=True,
        expected_shard_shas=shard_shas,
    )
    return rolls, shard_shas, op_shas, metas


def _verify_block_a_10hz_dumps(
    arm_name: str,
    dump_dir: Path,
    shard_metas: list[dict[str, Any]],
    expected_scenes: set[str],
    *,
    allowed_deranged_donor_uuids: set[str] | None = None,
    min_mean_odd_even_frac: float = 0.50,
) -> dict[str, Any]:
    """Single-read SHA-authenticated offline 10 Hz coverage & cadence verification for Block A deranged/raw962 arms."""
    _assert_no_symlink_ancestors(dump_dir, f"Block A dump directory {arm_name}")
    if not dump_dir.is_dir():
        raise FileNotFoundError(f"Missing Block A 10 Hz telemetry dump directory for {arm_name}: {dump_dir}")
    meta_by_scene: dict[str, dict[str, Any]] = {}
    for m in shard_metas:
        for sid in m["scenes"]:
            meta_by_scene[str(sid)] = m
    if set(meta_by_scene) != set(expected_scenes):
        raise RuntimeError(f"Block A dump audit {arm_name} meta scenes != expected split")
    target_uuids = {canonical_scene_uuid(s) for s in expected_scenes}

    file_shas: dict[str, str] = {}
    odd_even_fracs: list[float] = []
    n_ticks_list: list[int] = []
    for sid in sorted(expected_scenes):
        fp = dump_dir / f"{sid}.pt"
        if fp.is_symlink():
            raise RuntimeError(f"Refusing symlinked Block A telemetry dump {fp} for {arm_name}")
        if not fp.is_file():
            raise FileNotFoundError(f"Missing Block A telemetry dump {fp} for {arm_name}")
        raw_bytes = fp.read_bytes()
        file_shas[sid] = hashlib.sha256(raw_bytes).hexdigest()
        d = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
        meta = meta_by_scene[sid]
        if canonical_scene_uuid(str(d.get("scene_id", ""))) != canonical_scene_uuid(sid):
            raise RuntimeError(f"Block A dump {fp} scene_id mismatch: {d.get('scene_id')!r} != {sid!r}")
        _reconcile_dump_with_meta(d, meta, fp)
        n_ticks = _require_exact_int(d.get("n_ticks"), f"{arm_name}/{sid}.n_ticks")
        if n_ticks < 100:
            raise RuntimeError(f"Block A dump {fp} truncated: n_ticks={n_ticks} < 100")
        for key, want in (("drive_calls", n_ticks), ("duplicate_frame_drive_calls", 0), ("drive_kicked_calls", 0), ("replay_overrun_ticks", 0)):
            if _require_exact_int(d.get(key), f"{arm_name}/{sid}.{key}") != want:
                raise RuntimeError(f"Block A dump {fp} {key}={d.get(key)!r} != {want}")
        ka = np.asarray(d.get("kick_active"), dtype=bool)
        if ka.ndim != 1 or len(ka) != n_ticks or bool(np.any(ka)):
            raise RuntimeError(f"Block A dump {fp} invalid or active kick_active")
        ts_w = np.asarray(d.get("ts_wide_us"))
        ts_d = np.asarray(d.get("drive_time_now_us"))
        ts_e = np.asarray(d.get("ts_ego_us"))
        for tname, tarr in (("ts_wide_us", ts_w), ("drive_time_now_us", ts_d), ("ts_ego_us", ts_e)):
            if tarr.ndim != 1 or len(tarr) != n_ticks or not np.issubdtype(tarr.dtype, np.integer):
                raise RuntimeError(f"Block A dump {fp} invalid {tname}: shape={tarr.shape} dtype={tarr.dtype}")
            dt = np.diff(tarr.astype(np.int64, copy=False))
            if not np.all((dt >= 99_000) & (dt <= 101_000)):
                raise RuntimeError(f"Block A dump {fp} {tname} violates 10 Hz cadence: min={int(dt.min())} max={int(dt.max())}")
        cam_lag = ts_d.astype(np.int64) - ts_w.astype(np.int64)
        ego_lag = ts_d.astype(np.int64) - ts_e.astype(np.int64)
        if not np.all((cam_lag >= 0) & (cam_lag <= 100_000)):
            raise RuntimeError(f"Block A dump {fp} camera-to-drive lag out of [0, 100000] us")
        if not np.all((ego_lag >= 0) & (ego_lag <= 100_000)):
            raise RuntimeError(f"Block A dump {fp} ego-to-drive lag out of [0, 100000] us")
        if meta["use_tele"] is True:
            ts_t = np.asarray(d.get("ts_tele_us"))
            if ts_t.ndim != 1 or len(ts_t) != n_ticks or not np.issubdtype(ts_t.dtype, np.integer):
                raise RuntimeError(f"Block A dump {fp} invalid ts_tele_us")
            ts_t64 = ts_t.astype(np.int64, copy=False)
            dt_t = np.diff(ts_t64)
            if not np.all((dt_t >= 99_000) & (dt_t <= 101_000)):
                raise RuntimeError(
                    f"Block A dump {fp} ts_tele_us violates 10 Hz cadence (99-101ms): min={int(dt_t.min())} max={int(dt_t.max())}"
                )
            tele_lag = ts_d.astype(np.int64) - ts_t64
            if not np.all((tele_lag >= 0) & (tele_lag <= 100_000)):
                raise RuntimeError(f"Block A dump {fp} tele-to-drive lag out of [0, 100000] us")
            if int(np.max(np.abs(ts_w.astype(np.int64) - ts_t64))) > CAM_SYNC_TOL_US:
                raise RuntimeError(f"Block A dump {fp} wide/tele timestamp sync exceeded {CAM_SYNC_TOL_US} us")
        ext_mode_l = str(meta["ext_mode"]).strip().lower()
        if ext_mode_l == "matched":
            if _require_exact_int(d.get("ext_encode_calls"), f"{arm_name}/{sid}.ext_encode_calls") != n_ticks:
                raise RuntimeError(
                    f"Block A matched 10 Hz dump {fp} ext_encode_calls={d.get('ext_encode_calls')!r} != n_ticks={n_ticks}"
                )
        elif ext_mode_l == "deranged":
            donor_str = str(d.get("donor_ext_scene", "")).strip()
            donors = [x.strip() for x in donor_str.split("+") if x.strip()]
            if not donors:
                raise RuntimeError(f"Block A deranged dump {fp} missing donor_ext_scene")
            donor_uuids = [canonical_scene_uuid(ds) for ds in donors]
            if len(donor_uuids) != len(set(donor_uuids)):
                raise RuntimeError(f"Block A deranged dump {fp} contains duplicate donor UUIDs: {donors!r}")
            for ds, du in zip(donors, donor_uuids):
                if du in target_uuids:
                    raise RuntimeError(f"Block A deranged dump {fp} donor {ds!r} leaks target/exam split UUID")
                if allowed_deranged_donor_uuids is not None and du not in allowed_deranged_donor_uuids:
                    raise RuntimeError(f"Block A deranged dump {fp} donor {ds!r} is outside allowed dev-60 donor bank")
        act = np.asarray(d.get("action_used"), dtype=np.float64)
        spd = np.asarray(d.get("ego_speed"), dtype=np.float64)
        if act.ndim != 2 or act.shape[0] != n_ticks or act.shape[1] < 2 or not np.all(np.isfinite(act)):
            raise RuntimeError(f"Block A dump {fp} invalid action_used")
        if spd.ndim != 1 or len(spd) != n_ticks or not np.all(np.isfinite(spd)):
            raise RuntimeError(f"Block A dump {fp} invalid ego_speed")
        n_pairs = n_ticks // 2
        diffs = np.max(np.abs(act[1 : 2 * n_pairs : 2, :2] - act[0 : 2 * n_pairs : 2, :2]), axis=1)
        pidx = np.arange(n_pairs) * 2
        mov = (pidx >= 16) & (np.minimum(spd[0 : 2 * n_pairs : 2], spd[1 : 2 * n_pairs : 2]) > 0.3)
        oe_frac = float(np.mean(diffs[mov] > 1e-4)) if int(np.sum(mov)) > 0 else 0.0
        odd_even_fracs.append(oe_frac)
        n_ticks_list.append(n_ticks)

    # Recompute exact per-shard dump_dir_sha256 strictly from the exact single-read bytes verified above!
    for m in shard_metas:
        want_dsha = _require_sha256_hex(m.get("dump_dir_sha256"), f"{arm_name}.dump_dir_sha256")
        dh = hashlib.sha256()
        for sid in sorted(str(x) for x in m["scenes"]):
            dh.update(f"{sid}.pt".encode("utf-8"))
            dh.update(file_shas[sid].encode("utf-8"))
        got_dsha = dh.hexdigest()
        if got_dsha != want_dsha:
            raise RuntimeError(f"Block A dump {arm_name} consumed bytes SHA {got_dsha} != run_meta dump_dir_sha256 {want_dsha}")
    mean_oe = float(np.mean(odd_even_fracs))
    if mean_oe < min_mean_odd_even_frac:
        raise RuntimeError(
            f"Block A 10 Hz activity check failed for {arm_name}: mean_odd_even_active_frac={mean_oe:.4f} < {min_mean_odd_even_frac}"
        )
    return {
        "n_scenes_verified": len(expected_scenes),
        "min_n_ticks": int(min(n_ticks_list)),
        "max_n_ticks": int(max(n_ticks_list)),
        "mean_odd_even_active_frac": mean_oe,
        "all_drive_calls_exact_1to1": True,
        "zero_duplicate_frame_drive_calls": True,
    }


def _validate_val147_per_seed_summary(
    ss: dict[str, Any],
    *,
    seed: str,
    expected_code_sha: str,
    expected_snapshot_sha: str,
    val147_set: set[str],
) -> list[str]:
    """Complete producer-reconciled validation for a val-147 per-seed KickPulse summary; returns realized Native nominal-pass scenes."""
    if ss.get("split") != "val":
        raise RuntimeError(f"Per-seed summary {seed} split={ss.get('split')!r} != 'val'")
    if ss.get("expected_cadence") != "dual_phase":
        raise RuntimeError(f"Per-seed summary {seed} expected_cadence={ss.get('expected_cadence')!r} != 'dual_phase'")
    if ss.get("expected_kick_spec") != REGISTERED_KICK_SPEC:
        raise RuntimeError(f"Per-seed summary {seed} expected_kick_spec={ss.get('expected_kick_spec')!r} != {REGISTERED_KICK_SPEC!r}")
    if _require_sha256_hex(ss.get("gate2_code_sha256"), f"{seed}.gate2_code_sha256") != expected_code_sha:
        raise RuntimeError(f"Per-seed summary {seed} gate2_code_sha256={ss.get('gate2_code_sha256')!r} != {expected_code_sha!r}")
    if _require_sha256_hex(ss.get("gate2_manifests_sha256"), f"{seed}.gate2_manifests_sha256") != REGISTERED_MANIFESTS_SHA256:
        raise RuntimeError(
            f"Per-seed summary {seed} gate2_manifests_sha256={ss.get('gate2_manifests_sha256')!r} != {REGISTERED_MANIFESTS_SHA256!r}"
        )
    if ss.get("gate2_snapshot_sha256") != expected_snapshot_sha:
        raise RuntimeError(f"Per-seed summary {seed} gate2_snapshot_sha256={ss.get('gate2_snapshot_sha256')!r} != {expected_snapshot_sha!r}")
    want_ckpt = REGISTERED_GRAFT_SEED_SHA256S[seed]
    if ss.get("graft_ckpt_sha256") != want_ckpt:
        raise RuntimeError(f"Per-seed summary {seed} graft_ckpt_sha256={ss.get('graft_ckpt_sha256')!r} != {want_ckpt!r}")
    want_primary = seed == "s7"
    if _require_strict_bool(ss.get("is_registered_primary_ckpt"), f"{seed}.is_registered_primary_ckpt") is not want_primary:
        raise RuntimeError(f"Per-seed summary {seed} is_registered_primary_ckpt != {want_primary}")
    if _require_strict_bool(ss.get("is_registered_cadence"), f"{seed}.is_registered_cadence") is not True:
        raise RuntimeError(f"Per-seed summary {seed} is_registered_cadence must be True")
    if _require_strict_bool(ss.get("is_registered_kick"), f"{seed}.is_registered_kick") is not True:
        raise RuntimeError(f"Per-seed summary {seed} is_registered_kick must be True")
    if _require_strict_bool(ss.get("is_registered_primary_exam"), f"{seed}.is_registered_primary_exam") is not want_primary:
        raise RuntimeError(f"Per-seed summary {seed} is_registered_primary_exam != {want_primary}")
    if _require_exact_int(ss.get("n_total"), f"{seed}.n_total") != len(val147_set):
        raise RuntimeError(f"Per-seed summary {seed} n_total != {len(val147_set)}")
    if ss.get("condition_arm") != "nom_native":
        raise RuntimeError(f"Per-seed summary {seed} condition_arm != 'nom_native'")

    arm4 = ("kick_native_live", "kick_native_replay", "kick_graft_live", "kick_graft_replay")
    pair3 = (
        ("kick_native_live", "kick_native_replay"),
        ("kick_graft_live", "kick_graft_replay"),
        ("kick_graft_live", "kick_native_live"),
    )
    val147_sorted = sorted(val147_set)

    for sec in ("authenticated_shard_results_sha256", "authenticated_arm_rollouts"):
        blk = ss.get(sec)
        if not isinstance(blk, dict):
            raise RuntimeError(f"Per-seed summary {seed} missing required section {sec!r}")
        for an in ("nom_native", "nom_graft", *arm4):
            if an not in blk or not isinstance(blk[an], dict) or not blk[an]:
                raise RuntimeError(f"Per-seed summary {seed} missing or empty {sec}[{an!r}]")
    auth_rolls = ss["authenticated_arm_rollouts"]
    for an in ("nom_native", "nom_graft", *arm4):
        if set(auth_rolls[an]) != val147_set:
            raise RuntimeError(f"Per-seed summary {seed} authenticated_arm_rollouts[{an!r}] scene set != val-147")

    fresh_nat_pass = sorted(c for c in val147_sorted if _extract_bool_passed(auth_rolls["nom_native"][c], c))
    if not fresh_nat_pass:
        raise RuntimeError(f"Per-seed summary {seed} has zero realized Native nominal passes on val-147")
    recon_cond, recon_audit = _validate_registered_conditioning(
        condition_on_nominal="nom_native",
        native_arm="kick_native_live",
        dump_spec_map={"kick_native_live": (Path("."), "nom_native")},
        fresh_native_pass_scenes=fresh_nat_pass,
        expected_pass48=fresh_nat_pass,
        max_sym_diff=0,
    )
    if _require_exact_int(ss.get("n_conditioned_nominal_pass"), f"{seed}.n_conditioned_nominal_pass") != len(recon_cond):
        raise RuntimeError(f"Per-seed summary {seed} n_conditioned_nominal_pass != {len(recon_cond)}")
    cs = ss.get("conditioned_scenes")
    if not _strict_equal(cs, recon_cond):
        raise RuntimeError(f"Per-seed summary {seed} conditioned_scenes contradicts authenticated nom_native passes")
    got_csha = _require_sha256_hex(ss.get("conditioned_scenes_sha256"), f"{seed}.conditioned_scenes_sha256")
    want_csha = scene_list_sha256(recon_cond)
    if got_csha != want_csha:
        raise RuntimeError(f"Per-seed summary {seed} conditioned_scenes_sha256={got_csha} != {want_csha}")
    if not _strict_equal(ss.get("conditioning_audit"), recon_audit):
        raise RuntimeError(f"Per-seed summary {seed} conditioning_audit contradicts authenticated nom_native rollouts")

    pcs = ss.get("per_scene_control_summary")
    if not isinstance(pcs, dict):
        raise RuntimeError(f"Per-seed summary {seed} missing per_scene_control_summary")
    for an in arm4:
        if an not in pcs or not isinstance(pcs[an], dict) or set(pcs[an]) != val147_set:
            raise RuntimeError(f"Per-seed summary {seed} per_scene_control_summary[{an!r}] missing or incomplete scenes")
        for sid, row in pcs[an].items():
            if not isinstance(row, dict):
                raise RuntimeError(f"Per-seed summary {seed} per_scene_control_summary[{an!r}][{sid!r}] not a dict")
            for fk in (
                "mean_counter_lat_accel_3s",
                "mean_counter_curv_3s",
                "mean_abs_lat_err_post_m",
                "abs_lat_err_return_m",
                "odd_even_active_frac_kicked",
                "odd_even_active_frac_nom",
            ):
                if fk not in row:
                    raise RuntimeError(f"Per-seed summary {seed} {an}/{sid} missing {fk!r}")
                fv = _require_finite_num(row[fk], f"{seed}.{an}.{sid}.{fk}")
                if fk in ("mean_abs_lat_err_post_m", "abs_lat_err_return_m") and fv < 0.0:
                    raise RuntimeError(f"Per-seed summary {seed} {an}/{sid}.{fk}={fv} < 0.0")
                if fk.startswith("odd_even_") and (fv < 0.0 or fv > 1.0):
                    raise RuntimeError(f"Per-seed summary {seed} {an}/{sid}.{fk}={fv} out of [0, 1]")
            lat_t = _require_exact_int(row.get("counter_latency_ticks"), f"{seed}.{an}.{sid}.counter_latency_ticks")
            cens_t = _require_exact_int(row.get("censored_latency_ticks"), f"{seed}.{an}.{sid}.censored_latency_ticks")
            if not (lat_t == -1 or (1 <= lat_t <= 30)):
                raise RuntimeError(f"Per-seed summary {seed} {an}/{sid} invalid counter_latency_ticks={lat_t}")
            want_cens = 31 if lat_t == -1 else lat_t
            if cens_t != want_cens:
                raise RuntimeError(f"Per-seed summary {seed} {an}/{sid} censored_latency_ticks={cens_t} != expected {want_cens}")
            r_orig = _require_strict_bool(row.get("settled_return_to_origin"), f"{seed}.{an}.{sid}.settled_return_to_origin")
            r_par = _require_strict_bool(row.get("settled_parallel_lane"), f"{seed}.{an}.{sid}.settled_parallel_lane")
            r_stab = _require_strict_bool(row.get("settled_stabilized"), f"{seed}.{an}.{sid}.settled_stabilized")
            if r_stab is not (r_orig or r_par):
                raise RuntimeError(f"Per-seed summary {seed} {an}/{sid} settled_stabilized != (return_to_origin or parallel_lane)")

    for sec, subset in (("summaries_all", val147_sorted), ("summaries_nominal_pass", recon_cond)):
        blk = ss.get(sec)
        if not isinstance(blk, dict):
            raise RuntimeError(f"Per-seed summary {seed} missing required section {sec!r}")
        for an in arm4:
            if an not in blk:
                raise RuntimeError(f"Per-seed summary {seed} missing {sec}[{an!r}]")
            _validate_rollout_summary_block(blk[an], len(subset), f"{seed}.{sec}.{an}")
            recon_s = summarize_rollouts({c: auth_rolls[an][c] for c in subset})
            if not _strict_equal(blk[an], recon_s):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}] does not match authenticated_arm_rollouts")

    for sec, subset in (("comparisons_all", val147_sorted), ("comparisons_nominal_pass", recon_cond)):
        blk = ss.get(sec)
        if not isinstance(blk, dict):
            raise RuntimeError(f"Per-seed summary {seed} missing required section {sec!r}")
        for a, b in pair3:
            pk = f"{a}_vs_{b}"
            if pk not in blk or not isinstance(blk[pk], dict):
                raise RuntimeError(f"Per-seed summary {seed} missing {sec}[{pk!r}]")
            recon_c = compare_arms({c: auth_rolls[a][c] for c in subset}, {c: auth_rolls[b][c] for c in subset})
            if not _strict_equal(blk[pk], recon_c):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{pk!r}] does not match authenticated_arm_rollouts")

    for sec, subset in (("trajectory_control_all", val147_sorted), ("trajectory_control_nominal_pass", recon_cond)):
        blk = ss.get(sec)
        if not isinstance(blk, dict):
            raise RuntimeError(f"Per-seed summary {seed} missing required section {sec!r}")
        for an in arm4:
            if an not in blk or not isinstance(blk[an], dict):
                raise RuntimeError(f"Per-seed summary {seed} missing {sec}[{an!r}]")
            tb = blk[an]
            if _require_exact_int(tb.get("n_scenes"), f"{seed}.{sec}.{an}.n_scenes") != len(subset):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].n_scenes != {len(subset)}")
            if tb.get("primary_endpoint") != PRIMARY_COUNTER_ENDPOINT:
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].primary_endpoint != {PRIMARY_COUNTER_ENDPOINT!r}")
            if _require_exact_int(tb.get("latency_censor_ticks"), f"{seed}.{sec}.{an}.latency_censor_ticks") != 31:
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].latency_censor_ticks != 31")
            if _require_exact_int(tb.get("n_replay_overrun_scenes"), f"{seed}.{sec}.{an}.n_replay_overrun_scenes") != 0:
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].n_replay_overrun_scenes != 0")
            lat_vals = [float(pcs[an][c]["mean_counter_lat_accel_3s"]) for c in subset]
            curv_vals = [float(pcs[an][c]["mean_counter_curv_3s"]) for c in subset]
            resp_lats = [int(pcs[an][c]["counter_latency_ticks"]) for c in subset if int(pcs[an][c]["counter_latency_ticks"]) > 0]
            cens_lats = [int(pcs[an][c]["censored_latency_ticks"]) for c in subset]
            recon_lat_b = paired_bootstrap_ci(lat_vals, [0.0] * len(subset))
            recon_curv_b = paired_bootstrap_ci(curv_vals, [0.0] * len(subset))
            recon_curv_s = _exact_sign_test(curv_vals, [0.0] * len(subset))
            _validate_boot_block(tb.get("primary_counter_lat_accel_3s_vs_zero"), f"{seed}.{sec}.{an}.primary_counter_lat_accel_3s_vs_zero")
            _validate_boot_block(tb.get("secondary_counter_curv_3s_vs_zero"), f"{seed}.{sec}.{an}.secondary_counter_curv_3s_vs_zero")
            _validate_sign_block(tb.get("secondary_counter_curv_3s_sign_vs_zero"), len(subset), f"{seed}.{sec}.{an}.secondary_counter_curv_3s_sign_vs_zero")
            if not _strict_equal(tb["primary_counter_lat_accel_3s_vs_zero"], recon_lat_b):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].primary_counter_lat_accel_3s_vs_zero inconsistent")
            if not _strict_equal(tb["secondary_counter_curv_3s_vs_zero"], recon_curv_b):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].secondary_counter_curv_3s_vs_zero inconsistent")
            if not _strict_equal(tb["secondary_counter_curv_3s_sign_vs_zero"], recon_curv_s):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].secondary_counter_curv_3s_sign_vs_zero inconsistent")
            want_frac_resp = float(len(resp_lats) / len(subset))
            want_med_resp = float(np.median(resp_lats)) if resp_lats else None
            want_med_cens = float(np.median(cens_lats))
            want_mean_cens = float(np.mean(cens_lats))
            if not _strict_equal(tb.get("frac_responded"), want_frac_resp):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].frac_responded mismatch")
            if not _strict_equal(tb.get("median_latency_ticks"), want_med_resp) or not _strict_equal(tb.get("median_latency_responders_ticks"), want_med_resp):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}] responder median latency mismatch")
            if not _strict_equal(tb.get("median_censored_latency_ticks"), want_med_cens) or not _strict_equal(tb.get("mean_censored_latency_ticks"), want_mean_cens):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}] censored latency mismatch")
            for sk_cnt, pk_flag in (
                ("n_settled_return_to_origin", "settled_return_to_origin"),
                ("n_settled_parallel_lane", "settled_parallel_lane"),
                ("n_settled_stabilized", "settled_stabilized"),
            ):
                want_cnt = sum(1 for c in subset if pcs[an][c][pk_flag] is True)
                if _require_exact_int(tb.get(sk_cnt), f"{seed}.{sec}.{an}.{sk_cnt}") != want_cnt:
                    raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].{sk_cnt} != {want_cnt}")
            for mk_oe, pk_oe in (
                ("mean_odd_even_active_frac_kicked", "odd_even_active_frac_kicked"),
                ("mean_odd_even_active_frac_nom", "odd_even_active_frac_nom"),
            ):
                want_oe = float(np.mean([float(pcs[an][c][pk_oe]) for c in subset]))
                if not _strict_equal(tb.get(mk_oe), want_oe):
                    raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].{mk_oe} mismatch")
            want_frac_pos = float(np.mean([v > 0.0 for v in lat_vals]))
            if not _strict_equal(tb.get("frac_positive_counter_3s"), want_frac_pos):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].frac_positive_counter_3s mismatch")
            for dfk in (
                "pre_kick_max_abs_dlat_accel",
                "pre_kick_max_abs_dcurv",
                "max_realized_dk_err",
                "descriptive_early_counter_lat_accel_mean",
                "mean_peak_counter_lat_accel_3s",
                "mean_lat_err_kick_end_m",
                "mean_peak_lat_err_4s_m",
            ):
                if dfk not in tb:
                    raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}] missing {dfk!r}")
                _require_finite_num(tb[dfk], f"{seed}.{sec}.{an}.{dfk}")
            n_set4 = _require_exact_int(tb.get("n_settled_4s"), f"{seed}.{sec}.{an}.n_settled_4s")
            if n_set4 < 0 or n_set4 > len(subset):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].n_settled_4s={n_set4} out of [0, {len(subset)}]")
            if tb.get("mean_settled_lat_err_4s_m") is not None:
                _require_finite_num(tb["mean_settled_lat_err_4s_m"], f"{seed}.{sec}.{an}.mean_settled_lat_err_4s_m")

    for sec, subset in (("counter_steer_comparisons_all", val147_sorted), ("counter_steer_comparisons_nominal_pass", recon_cond)):
        blk = ss.get(sec)
        if not isinstance(blk, dict):
            raise RuntimeError(f"Per-seed summary {seed} missing required section {sec!r}")
        for a, b in pair3:
            pk = f"{a}_vs_{b}"
            if pk not in blk or not isinstance(blk[pk], dict):
                raise RuntimeError(f"Per-seed summary {seed} missing {sec}[{pk!r}]")
            recon_csc = _compare_dump_arms(
                pcs[a],
                pcs[b],
                subset,
                rollouts_a={c: auth_rolls[a][c] for c in subset},
                rollouts_b={c: auth_rolls[b][c] for c in subset},
            )
            if not _strict_equal(blk[pk], recon_csc):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{pk!r}] diverged from producer _compare_dump_arms")

    for rsec, ssec, tsec, subset in (
        ("ratios_vs_native_all", "summaries_all", "trajectory_control_all", val147_sorted),
        ("ratios_vs_native_nominal_pass", "summaries_nominal_pass", "trajectory_control_nominal_pass", recon_cond),
    ):
        blk = ss.get(rsec)
        if not isinstance(blk, dict):
            raise RuntimeError(f"Per-seed summary {seed} missing required section {rsec!r}")
        recon_rat = _compute_ratios_vs_native(
            ss[ssec],
            ss[tsec],
            "kick_native_live",
            arm_rollouts=auth_rolls,
            per_scene_dump=pcs,
            scene_subset=subset,
        )
        if not _strict_equal(blk, recon_rat):
            raise RuntimeError(f"Per-seed summary {seed} {rsec} does not match producer _compute_ratios_vs_native")

    adj = ss.get("adjudication")
    if not isinstance(adj, dict):
        raise RuntimeError(f"Per-seed summary {seed} missing adjudication dict")
    _require_strict_bool(adj.get("native_sanity_gate_pass"), f"{seed}.adjudication.native_sanity_gate_pass")
    _require_strict_bool(adj.get("graft_feedback_proof_pass"), f"{seed}.adjudication.graft_feedback_proof_pass")
    recon_adj = _evaluate_registered_adjudication(
        comps_all=ss["comparisons_all"],
        comps_cond=ss["comparisons_nominal_pass"],
        traj_all=ss["trajectory_control_all"],
        traj_cond=ss["trajectory_control_nominal_pass"],
        cs_comps_all=ss["counter_steer_comparisons_all"],
        cs_comps_cond=ss["counter_steer_comparisons_nominal_pass"],
        native_arm="kick_native_live",
        native_replay_arm="kick_native_replay",
        graft_arm="kick_graft_live",
        graft_replay_arm="kick_graft_replay",
        graft_ckpt_sha256=want_ckpt,
        is_registered_kick=True,
        expected_cadence="dual_phase",
    )
    if not _strict_equal(adj, recon_adj):
        raise RuntimeError(f"Per-seed summary {seed} adjudication diverged from producer _evaluate_registered_adjudication")
    return recon_cond


def _extract_authenticated_val147_block_b(
    per_seed_summaries: dict[str, dict[str, Any]],
    runs_root: Path,
    val147_set: set[str],
    *,
    expected_code_sha: str,
    expected_snapshot_sha: str,
    expected_execution_snapshot_sha: str | None = None,
    block_a_nom_nat_shas: dict[str, str],
    block_a_nom_nat_rolls: dict[str, dict[str, Any]],
    block_a_nom_mv_shas: dict[str, dict[str, str]],
    block_a_nom_mv_rolls: dict[str, dict[str, dict[str, Any]]],
) -> tuple[
    list[str],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, dict[str, Any]]],
    set[str],
]:
    """Validate all 3 per-seed KickPulse summaries, cross-check Block A nominal identity, and return Block B arms + openpilot SHAs."""
    exec_snap = expected_execution_snapshot_sha or expected_snapshot_sha
    cond_by_seed: dict[str, list[str]] = {}
    for s in SEEDS:
        if s not in per_seed_summaries or not isinstance(per_seed_summaries[s], dict):
            raise RuntimeError(f"Missing per-seed summary dict for {s!r}")
        cond_by_seed[s] = _validate_val147_per_seed_summary(
            per_seed_summaries[s],
            seed=s,
            expected_code_sha=expected_code_sha,
            expected_snapshot_sha=expected_snapshot_sha,
            val147_set=val147_set,
        )

    ref_s7 = per_seed_summaries["s7"]
    ref_nat_adj = {
        k: v
        for k, v in ref_s7["adjudication"].items()
        if k.startswith("native_") or k in ("expected_cadence", "is_registered_cadence", "is_registered_kick", "primary_counter_endpoint")
    }
    for s in SEEDS[1:]:
        ss = per_seed_summaries[s]
        for tk in REQUIRED_SHARED_TOP_KEYS:
            if not _strict_equal(ss[tk], ref_s7[tk]):
                raise RuntimeError(f"Shared top-level key {tk!r} diverged between s7 and {s}")
        s_nat_adj = {
            k: v
            for k, v in ss["adjudication"].items()
            if k.startswith("native_") or k in ("expected_cadence", "is_registered_cadence", "is_registered_kick", "primary_counter_endpoint")
        }
        if not _strict_equal(s_nat_adj, ref_nat_adj):
            raise RuntimeError(f"Shared Native sanity/adjudication fields diverged between s7 and {s}")
        for sec, req_keys in REQUIRED_SHARED_NATIVE_SECTIONS:
            for rk in req_keys:
                if not _strict_equal(ss[sec][rk], ref_s7[sec][rk]):
                    raise RuntimeError(f"Shared Native {sec}[{rk!r}] diverged between s7 and {s}")

    # Cross-block reconciliation: Block A nominal arms MUST match Block B authenticated nominal arms bit-for-bit!
    if not _strict_equal(ref_s7["authenticated_shard_results_sha256"]["nom_native"], block_a_nom_nat_shas):
        raise RuntimeError("Block A nom_native shard SHAs diverged from Block B authenticated nom_native")
    if not _strict_equal(ref_s7["authenticated_arm_rollouts"]["nom_native"], block_a_nom_nat_rolls):
        raise RuntimeError("Block A nom_native rollouts diverged from Block B authenticated nom_native")
    for s in SEEDS:
        if not _strict_equal(per_seed_summaries[s]["authenticated_shard_results_sha256"]["nom_graft"], block_a_nom_mv_shas[s]):
            raise RuntimeError(f"Block A nom_mv962_{s} shard SHAs diverged from Block B authenticated nom_graft")
        if not _strict_equal(per_seed_summaries[s]["authenticated_arm_rollouts"]["nom_graft"], block_a_nom_mv_rolls[s]):
            raise RuntimeError(f"Block A nom_mv962_{s} rollouts diverged from Block B authenticated nom_graft")

    op_shas: set[str] = set()
    val_sorted = sorted(val147_set)
    mid = (len(val_sorted) + 1) // 2

    def _load_checked(
        prefix: str,
        arm_key: str,
        seed_key: str,
        *,
        expected_mode: str,
        expected_ext_mode: str,
        expected_replay_dir: str,
        expected_ckpt_path: str,
        expected_gcs_ckpt: str,
    ) -> dict[str, dict[str, Any]]:
        dirs = _val147_dirs(runs_root, prefix)
        want_by_shard = {f"val_{prefix}_g0": val_sorted[:mid], f"val_{prefix}_g1": val_sorted[mid:]}
        want_dump_dir = f"{CANON_M3_DUMP_BASE}/{prefix}"
        want_alpha = 0.0 if expected_mode == "stock_torch_fp32" else 1.0
        want_shas = per_seed_summaries[seed_key]["authenticated_shard_results_sha256"][arm_key]
        want_rolls = per_seed_summaries[seed_key]["authenticated_arm_rollouts"][arm_key]
        _assert_no_symlink_ancestors(runs_root, f"runs_root {runs_root}")
        for d in dirs:
            _assert_no_symlink_ancestors(d, f"Block B shard directory {d}")
            sim_d = d / "sim"
            if sim_d.is_symlink() or (sim_d / "aggregate").is_symlink():
                raise RuntimeError(f"Refusing symlinked sim/aggregate path under {d}")
            mp = d / "run_meta.json"
            if mp.is_symlink():
                raise RuntimeError(f"Refusing symlinked run_meta.json in {d}")
            if not mp.is_file():
                raise FileNotFoundError(f"Missing required run_meta.json in {d}")
            if (d / "results-summary.json").is_symlink() or (sim_d / "aggregate" / "results-summary.json").is_symlink():
                raise RuntimeError(f"Refusing symlinked results-summary.json in {d}")
            meta = json.loads(mp.read_text(encoding="utf-8"))
            want_gpu = "0" if d.name.endswith("_g0") else "1"
            for mk, want_s in (
                ("run_name", d.name),
                ("gpu_id", want_gpu),
                ("mode", expected_mode),
                ("ext_mode", expected_ext_mode),
                ("cadence", "dual_phase"),
                ("rig_canon", "modelview"),
                ("dtype", "fp32"),
                ("warmup", "zero"),
                ("kick_spec", REGISTERED_KICK_SPEC),
                ("dump_dir", want_dump_dir),
                ("dump_ext_spec", ""),
                ("replay_dir", expected_replay_dir),
                ("ckpt_path", expected_ckpt_path),
                ("gcs_ckpt", expected_gcs_ckpt),
                ("deranged_dir", ""),
                ("deranged_dir_sha256", ""),
            ):
                got_s = meta.get(mk)
                if not isinstance(got_s, str) or got_s != want_s:
                    raise RuntimeError(f"Block B shard {d} noncanonical {mk}={got_s!r} != exact registered {want_s!r}")
            if _require_strict_bool(meta.get("use_tele"), f"{d.name}.use_tele") is not False:
                raise RuntimeError(f"Block B shard {d} use_tele={meta.get('use_tele')!r} != False")
            if _require_strict_bool(meta.get("dump_images"), f"{d.name}.dump_images") is not False:
                raise RuntimeError(f"Block B shard {d} dump_images={meta.get('dump_images')!r} != False")
            if _require_strict_bool(meta.get("dump_ext"), f"{d.name}.dump_ext") is not False:
                raise RuntimeError(f"Block B shard {d} dump_ext={meta.get('dump_ext')!r} != False")
            got_alpha = _require_finite_num(meta.get("alpha"), f"{d.name}.alpha")
            if not math.isfinite(got_alpha) or got_alpha != want_alpha:
                raise RuntimeError(f"Block B shard {d} alpha={got_alpha!r} != exact registered {want_alpha!r}")
            if sorted(str(x) for x in meta.get("scenes", [])) != want_by_shard[d.name]:
                raise RuntimeError(f"Block B shard {d} scenes do not match canonical {d.name} half assignment")
            for req_sha_k in ("policy_pt_sha256", "manifests_sha256", "code_sha256", "snapshot_sha256", "openpilot_code_sha256", "dump_dir_sha256", "results_summary_sha256"):
                _require_exact_lower_sha256(meta.get(req_sha_k), f"{d.name}.{req_sha_k}")
            if meta.get("snapshot_sha256") != exec_snap:
                raise RuntimeError(f"Block B shard {d} snapshot_sha256={meta.get('snapshot_sha256')!r} != execution snapshot {exec_snap!r}")
            if expected_replay_dir:
                _require_exact_lower_sha256(meta.get("replay_dir_sha256"), f"{d.name}.replay_dir_sha256")
            elif meta.get("replay_dir_sha256") != "":
                raise RuntimeError(f"Block B non-replay shard {d} has non-empty replay_dir_sha256={meta.get('replay_dir_sha256')!r}")
            if expected_mode == "stock_torch_fp32":
                _require_exact_lower_sha256(meta.get("onnx_sha256"), f"{d.name}.onnx_sha256")
                _require_exact_lower_sha256(meta.get("slices_sha256"), f"{d.name}.slices_sha256")
            if expected_mode == "bridge_eval":
                if meta.get("encoder_revision") != REGISTERED_ENCODER_REVISION:
                    raise RuntimeError(f"Block B shard {d} encoder_revision={meta.get('encoder_revision')!r} != exact {REGISTERED_ENCODER_REVISION!r}")
                _require_exact_lower_sha256(meta.get("ckpt_sha256"), f"{d.name}.ckpt_sha256")
                _require_exact_lower_sha256(meta.get("encoder_weights_sha256"), f"{d.name}.encoder_weights_sha256")
            else:
                if meta.get("encoder_revision") != "":
                    raise RuntimeError(f"Block B non-bridge shard {d} encoder_revision={meta.get('encoder_revision')!r} != ''")
            op_shas.add(_require_exact_lower_sha256(meta.get("openpilot_code_sha256"), f"{d.name}.openpilot_code_sha256"))
        disk_rolls = load_arm_rollouts(
            dirs,
            expected_scenes=val147_set,
            require_meta_sha=True,
            expected_shard_shas=want_shas,
        )
        if not _strict_equal(disk_rolls, want_rolls):
            raise RuntimeError(f"Authenticated rollouts for {prefix!r} diverged between per-seed summary and disk")
        return want_rolls

    kick_nat_live = _load_checked(
        "m3_10hz_val_kick_native_live",
        "kick_native_live",
        "s7",
        expected_mode="stock_torch_fp32",
        expected_ext_mode="matched",
        expected_replay_dir="",
        expected_ckpt_path="",
        expected_gcs_ckpt="",
    )
    kick_nat_rep = _load_checked(
        "m3_10hz_val_kick_native_replay",
        "kick_native_replay",
        "s7",
        expected_mode="iface_time_replay",
        expected_ext_mode="matched",
        expected_replay_dir=f"{CANON_M3_DUMP_BASE}/m3_10hz_val_nom_native",
        expected_ckpt_path="",
        expected_gcs_ckpt="",
    )
    kick_gr_live = {
        s: _load_checked(
            f"m3_10hz_val_kick_mv962_{s}_live",
            "kick_graft_live",
            s,
            expected_mode="bridge_eval",
            expected_ext_mode="matched",
            expected_replay_dir="",
            expected_ckpt_path=REGISTERED_MV_CKPT_PATHS[s],
            expected_gcs_ckpt=REGISTERED_MV_GCS_CKPTS[s],
        )
        for s in SEEDS
    }
    kick_gr_rep = {
        s: _load_checked(
            f"m3_10hz_val_kick_mv962_{s}_replay",
            "kick_graft_replay",
            s,
            expected_mode="bridge_eval",
            expected_ext_mode="replay",
            expected_replay_dir=f"{CANON_M3_DUMP_BASE}/m3_10hz_val_nom_mv962_{s}",
            expected_ckpt_path=REGISTERED_MV_CKPT_PATHS[s],
            expected_gcs_ckpt=REGISTERED_MV_GCS_CKPTS[s],
        )
        for s in SEEDS
    }
    return cond_by_seed["s7"], kick_nat_live, kick_nat_rep, kick_gr_live, kick_gr_rep, op_shas


def _classify_10hz_regime(
    *,
    native_sanity_all_pass: bool,
    nom_ratio: float | None,
    kick_ratio: float | None,
    nom_ratio_drop_ci95_gt_zero: bool,
) -> str:
    if not native_sanity_all_pass:
        return "NATIVE_SANITY_FAILED_INVALID_EXAM"
    if nom_ratio is not None and kick_ratio is not None and nom_ratio >= 0.75 and kick_ratio < 0.65:
        if nom_ratio_drop_ci95_gt_zero:
            return "CADENCE_MATCHED_10HZ_NOMINAL_VS_PERTURBATION_RECOVERY_GAP"
        return "CADENCE_MATCHED_10HZ_GAP_UNCONFIRMED_CI"
    if nom_ratio is not None and kick_ratio is not None and kick_ratio >= 0.65:
        return "CADENCE_MATCHED_10HZ_STRONG_RECOVERY"
    return "CADENCE_MATCHED_10HZ_LOW_NOMINAL_AND_RECOVERY"


def compute_val147_final_exam_summary(
    *,
    per_seed_summaries: dict[str, dict[str, Any]],
    nom_nat: dict[str, dict[str, Any]],
    nom_mv: dict[str, dict[str, dict[str, Any]]],
    der_mv: dict[str, dict[str, dict[str, Any]]],
    nom_raw: dict[str, dict[str, dict[str, Any]]],
    kick_nat_live: dict[str, dict[str, Any]],
    kick_nat_rep: dict[str, dict[str, Any]],
    kick_mv_live: dict[str, dict[str, dict[str, Any]]],
    kick_mv_rep: dict[str, dict[str, dict[str, Any]]],
    val147: list[str],
    cond_scenes: list[str],
) -> dict[str, Any]:
    """Pure Milestone 3 adjudication covering Claim 1 (10 Hz grafting/grounding), Claim 2 (Control A), and Claim 3 (10 Hz KickPulse)."""
    if len(val147) != 147 or len(set(val147)) != 147:
        raise ValueError(f"Expected 147 unique val scenes, got {len(val147)}")
    if not cond_scenes or len(cond_scenes) != len(set(cond_scenes)) or not set(cond_scenes).issubset(set(val147)):
        raise ValueError(f"Invalid cond_scenes inside val147: n={len(cond_scenes)}")
    for s in SEEDS:
        adj = per_seed_summaries[s].get("adjudication")
        if not isinstance(adj, dict):
            raise ValueError(f"Per-seed summary {s} missing adjudication dict")
        _require_strict_bool(adj.get("native_sanity_gate_pass"), f"{s}.adjudication.native_sanity_gate_pass")
        _require_strict_bool(adj.get("graft_feedback_proof_pass"), f"{s}.adjudication.graft_feedback_proof_pass")

    # === CLAIM 1: Double-Frozen 10 Hz Vision Transplantation & Live Visual Grounding (n=147, 3 seeds) ===
    nat_nom_s = [float(nom_nat[c]["score"]) for c in val147]
    mv_nom_per_seed_sum = {s: summarize_rollouts(nom_mv[s]) for s in SEEDS}
    mv_der_per_seed_sum = {s: summarize_rollouts(der_mv[s]) for s in SEEDS}
    mv_vs_der_per_seed = {s: compare_arms(nom_mv[s], der_mv[s]) for s in SEEDS}
    mv_nom_seed_means = {s: float(mv_nom_per_seed_sum[s]["mean_score"]) for s in SEEDS}
    mv_der_seed_means = {s: float(mv_der_per_seed_sum[s]["mean_score"]) for s in SEEDS}
    mv_nom_scene_mean = [float(np.mean([nom_mv[s][c]["score"] for s in SEEDS])) for c in val147]
    mv_der_scene_mean = [float(np.mean([der_mv[s][c]["score"] for s in SEEDS])) for c in val147]
    c1_match_vs_der_boot = paired_bootstrap_ci(mv_nom_scene_mean, mv_der_scene_mean)
    c1_nom_ratio_boot = _paired_ratio_bootstrap_ci(mv_nom_scene_mean, nat_nom_s)
    c1_mv_mean = float(np.mean(list(mv_nom_seed_means.values())))
    c1_der_mean = float(np.mean(list(mv_der_seed_means.values())))
    c1_nat_mean = float(np.mean(nat_nom_s))
    c1_ratio = (c1_mv_mean / c1_nat_mean) if abs(c1_nat_mean) > 1e-12 else None
    c1_pass = bool(
        c1_match_vs_der_boot["mean_diff"] >= 0.250
        and c1_match_vs_der_boot["p_signflip_perm"] < 0.001
        and c1_mv_mean >= 0.450
        and c1_ratio is not None
        and c1_ratio >= 0.60
    )
    # Explicit adversarial worst-case sensitivity bound for any AlpaSim simulator-error rollout:
    # impute score=1.0 on any deranged sim_error rollout and score=0.0 on any matched sim_error rollout.
    sim_err_records = []
    for arm_lbl, arm_sums in (("mv962_matched", mv_nom_per_seed_sum), ("mv962_deranged", mv_der_per_seed_sum)):
        for s in SEEDS:
            for rec in arm_sums[s].get("sim_error_scenes", []):
                sim_err_records.append({"arm": arm_lbl, "seed": s, **rec})
    der_err_by_seed = {s: {r["clipgt_id"] for r in mv_der_per_seed_sum[s].get("sim_error_scenes", [])} for s in SEEDS}
    nom_err_by_seed = {s: {r["clipgt_id"] for r in mv_nom_per_seed_sum[s].get("sim_error_scenes", [])} for s in SEEDS}
    adv_nom_scene_mean = [
        float(np.mean([0.0 if c in nom_err_by_seed[s] else nom_mv[s][c]["score"] for s in SEEDS])) for c in val147
    ]
    adv_der_scene_mean = [
        float(np.mean([1.0 if c in der_err_by_seed[s] else der_mv[s][c]["score"] for s in SEEDS])) for c in val147
    ]
    adv_c1_boot = paired_bootstrap_ci(adv_nom_scene_mean, adv_der_scene_mean)
    claim1 = {
        "n": len(val147),
        "native_10hz_summary": summarize_rollouts(nom_nat),
        "mv962_matched_summaries_by_seed": mv_nom_per_seed_sum,
        "mv962_deranged_summaries_by_seed": mv_der_per_seed_sum,
        "mv962_matched_vs_deranged_by_seed": mv_vs_der_per_seed,
        "mv962_matched_mean": c1_mv_mean,
        "mv962_matched_seed_sd": float(np.std(list(mv_nom_seed_means.values()), ddof=1)),
        "mv962_deranged_mean": c1_der_mean,
        "mv962_deranged_seed_sd": float(np.std(list(mv_der_seed_means.values()), ddof=1)),
        "matched_minus_deranged_3seed_boot": c1_match_vs_der_boot,
        "mv962_nom_ratio_vs_native": c1_ratio,
        "mv962_nom_ratio_vs_native_boot": c1_nom_ratio_boot,
        "sim_error_sensitivity_bound": {
            "n_sim_error_rollouts": len(sim_err_records),
            "sim_error_rollouts": sim_err_records,
            "adversarial_matched_mean": float(np.mean(adv_nom_scene_mean)),
            "adversarial_deranged_mean": float(np.mean(adv_der_scene_mean)),
            "adversarial_matched_minus_deranged_3seed_boot": adv_c1_boot,
            "verdict_unchanged_under_adversarial_imputation": bool(
                (
                    adv_c1_boot["mean_diff"] >= 0.250
                    and adv_c1_boot["p_signflip_perm"] < 0.001
                    and float(np.mean(adv_nom_scene_mean)) >= 0.450
                    and c1_ratio is not None
                    and (float(np.mean(adv_nom_scene_mean)) / c1_nat_mean) >= 0.60
                )
                == c1_pass
            ),
        },
        "thresholds": {
            "matched_minus_deranged_min": 0.250,
            "p_signflip_perm_max": 0.001,
            "matched_mean_min": 0.450,
            "ratio_vs_native_min": 0.60,
        },
        "verdict": ("CLAIM1_PASS" if c1_pass else "CLAIM1_FAIL"),
    }

    # === CLAIM 2: Camera Canonicalization (ModelView-962 vs raw962 at 10 Hz, n=147, 3 seeds) ===
    raw_nom_per_seed_sum = {s: summarize_rollouts(nom_raw[s]) for s in SEEDS}
    mv_vs_raw_per_seed = {s: compare_arms(nom_mv[s], nom_raw[s]) for s in SEEDS}
    raw_nom_seed_means = {s: float(raw_nom_per_seed_sum[s]["mean_score"]) for s in SEEDS}
    raw_nom_scene_mean = [float(np.mean([nom_raw[s][c]["score"] for s in SEEDS])) for c in val147]
    c2_mv_minus_raw_boot = paired_bootstrap_ci(mv_nom_scene_mean, raw_nom_scene_mean)
    c2_raw_mean = float(np.mean(list(raw_nom_seed_means.values())))
    mv_off = [int(mv_nom_per_seed_sum[s]["off_count"]) for s in SEEDS]
    raw_off = [int(raw_nom_per_seed_sum[s]["off_count"]) for s in SEEDS]
    mv_caf = [int(mv_nom_per_seed_sum[s]["caf_count"]) for s in SEEDS]
    raw_caf = [int(raw_nom_per_seed_sum[s]["caf_count"]) for s in SEEDS]
    c2_pass = bool(c2_mv_minus_raw_boot["mean_diff"] >= 0.050 and c2_mv_minus_raw_boot["p_signflip_perm"] < 0.05)
    claim2 = {
        "n": len(val147),
        "raw962_matched_summaries_by_seed": raw_nom_per_seed_sum,
        "mv962_vs_raw962_by_seed": mv_vs_raw_per_seed,
        "mv962_mean": c1_mv_mean,
        "mv962_seed_sd": float(np.std(list(mv_nom_seed_means.values()), ddof=1)),
        "raw962_mean": c2_raw_mean,
        "raw962_seed_sd": float(np.std(list(raw_nom_seed_means.values()), ddof=1)),
        "mv962_minus_raw962_3seed_boot": c2_mv_minus_raw_boot,
        "safety_breakdown_side_by_side": {
            "mv962_offroad_counts_by_seed": {s: mv_nom_per_seed_sum[s]["off_count"] for s in SEEDS},
            "mv962_offroad_mean": float(np.mean(mv_off)),
            "raw962_offroad_counts_by_seed": {s: raw_nom_per_seed_sum[s]["off_count"] for s in SEEDS},
            "raw962_offroad_mean": float(np.mean(raw_off)),
            "mv962_caf_counts_by_seed": {s: mv_nom_per_seed_sum[s]["caf_count"] for s in SEEDS},
            "mv962_caf_mean": float(np.mean(mv_caf)),
            "raw962_caf_counts_by_seed": {s: raw_nom_per_seed_sum[s]["caf_count"] for s in SEEDS},
            "raw962_caf_mean": float(np.mean(raw_caf)),
        },
        "thresholds": {"mean_diff_min": 0.050, "p_signflip_perm_max": 0.05},
        "verdict": ("CLAIM2_PASS" if c2_pass else "KILL_CLAIM2_CAMERA_CANON"),
    }

    # === CLAIM 3: Cadence-Matched 10 Hz Perturbation Recovery & Nominal-vs-Recovery Gap ===
    def _pool_kick(scenes: list[str]) -> dict[str, Any]:
        nat_nom_sc = [float(nom_nat[c]["score"]) for c in scenes]
        nat_kl_sc = [float(kick_nat_live[c]["score"]) for c in scenes]
        nat_kr_sc = [float(kick_nat_rep[c]["score"]) for c in scenes]
        gr_nom_per_seed = {s: float(np.mean([nom_mv[s][c]["score"] for c in scenes])) for s in SEEDS}
        gr_kl_per_seed = {s: float(np.mean([kick_mv_live[s][c]["score"] for c in scenes])) for s in SEEDS}
        gr_kr_per_seed = {s: float(np.mean([kick_mv_rep[s][c]["score"] for c in scenes])) for s in SEEDS}
        gr_nom_scene_mean = [float(np.mean([nom_mv[s][c]["score"] for s in SEEDS])) for c in scenes]
        gr_kl_scene_mean = [float(np.mean([kick_mv_live[s][c]["score"] for s in SEEDS])) for c in scenes]
        gr_kr_scene_mean = [float(np.mean([kick_mv_rep[s][c]["score"] for s in SEEDS])) for c in scenes]

        nat_pcs = per_seed_summaries["s7"]["per_scene_control_summary"]["kick_native_live"]
        nat_rep_pcs = per_seed_summaries["s7"]["per_scene_control_summary"]["kick_native_replay"]
        nat_lat_sc = [float(nat_pcs[c]["mean_counter_lat_accel_3s"]) for c in scenes]
        nat_curv_sc = [float(nat_pcs[c]["mean_counter_curv_3s"]) for c in scenes]
        nat_err_sc = [float(nat_pcs[c]["mean_abs_lat_err_post_m"]) for c in scenes]
        nat_rep_err_sc = [float(nat_rep_pcs[c]["mean_abs_lat_err_post_m"]) for c in scenes]
        nat_cens_sc = [float(nat_pcs[c]["censored_latency_ticks"]) for c in scenes]
        nat_resp = [int(nat_pcs[c]["counter_latency_ticks"]) for c in scenes if int(nat_pcs[c]["counter_latency_ticks"]) > 0]

        gr_lat_per_seed: dict[str, float] = {}
        gr_rep_lat_per_seed: dict[str, float] = {}
        gr_curv_per_seed: dict[str, float] = {}
        gr_rep_curv_per_seed: dict[str, float] = {}
        gr_err_per_seed: dict[str, float] = {}
        gr_rep_err_per_seed: dict[str, float] = {}
        gr_cens_med_per_seed: dict[str, float] = {}
        gr_cens_mean_per_seed: dict[str, float] = {}
        gr_resp_med_per_seed: dict[str, float | None] = {}
        gr_lat_by_seed: dict[str, list[float]] = {}
        gr_rep_lat_by_seed: dict[str, list[float]] = {}
        gr_curv_by_seed: dict[str, list[float]] = {}
        gr_rep_curv_by_seed: dict[str, list[float]] = {}
        gr_err_by_seed: dict[str, list[float]] = {}
        gr_rep_err_by_seed: dict[str, list[float]] = {}
        gr_cens_by_seed: dict[str, list[float]] = {}
        for s in SEEDS:
            gpcs = per_seed_summaries[s]["per_scene_control_summary"]["kick_graft_live"]
            grpcs = per_seed_summaries[s]["per_scene_control_summary"]["kick_graft_replay"]
            ls = [float(gpcs[c]["mean_counter_lat_accel_3s"]) for c in scenes]
            rls = [float(grpcs[c]["mean_counter_lat_accel_3s"]) for c in scenes]
            kvs = [float(gpcs[c]["mean_counter_curv_3s"]) for c in scenes]
            rkvs = [float(grpcs[c]["mean_counter_curv_3s"]) for c in scenes]
            ers = [float(gpcs[c]["mean_abs_lat_err_post_m"]) for c in scenes]
            rers = [float(grpcs[c]["mean_abs_lat_err_post_m"]) for c in scenes]
            cs = [float(gpcs[c]["censored_latency_ticks"]) for c in scenes]
            rs = [int(gpcs[c]["counter_latency_ticks"]) for c in scenes if int(gpcs[c]["counter_latency_ticks"]) > 0]
            gr_lat_by_seed[s] = ls
            gr_rep_lat_by_seed[s] = rls
            gr_curv_by_seed[s] = kvs
            gr_rep_curv_by_seed[s] = rkvs
            gr_err_by_seed[s] = ers
            gr_rep_err_by_seed[s] = rers
            gr_cens_by_seed[s] = cs
            gr_lat_per_seed[s] = float(np.mean(ls))
            gr_rep_lat_per_seed[s] = float(np.mean(rls))
            gr_curv_per_seed[s] = float(np.mean(kvs))
            gr_rep_curv_per_seed[s] = float(np.mean(rkvs))
            gr_err_per_seed[s] = float(np.mean(ers))
            gr_rep_err_per_seed[s] = float(np.mean(rers))
            gr_cens_med_per_seed[s] = float(np.median(cs))
            gr_cens_mean_per_seed[s] = float(np.mean(cs))
            gr_resp_med_per_seed[s] = float(np.median(rs)) if rs else None

        n_sc = len(scenes)
        zeros_sc = [0.0] * n_sc
        gr_lat_scene_mean = [float(np.mean([gr_lat_by_seed[s][i] for s in SEEDS])) for i in range(n_sc)]
        gr_rep_lat_scene_mean = [float(np.mean([gr_rep_lat_by_seed[s][i] for s in SEEDS])) for i in range(n_sc)]
        gr_curv_scene_mean = [float(np.mean([gr_curv_by_seed[s][i] for s in SEEDS])) for i in range(n_sc)]
        gr_rep_curv_scene_mean = [float(np.mean([gr_rep_curv_by_seed[s][i] for s in SEEDS])) for i in range(n_sc)]
        gr_err_scene_mean = [float(np.mean([gr_err_by_seed[s][i] for s in SEEDS])) for i in range(n_sc)]
        gr_rep_err_scene_mean = [float(np.mean([gr_rep_err_by_seed[s][i] for s in SEEDS])) for i in range(n_sc)]
        gr_cens_scene_mean = [float(np.mean([gr_cens_by_seed[s][i] for s in SEEDS])) for i in range(n_sc)]
        nat_nom_m = float(np.mean(nat_nom_sc))
        nat_kl_m = float(np.mean(nat_kl_sc))
        gr_nom_m = float(np.mean(list(gr_nom_per_seed.values())))
        gr_kl_m = float(np.mean(list(gr_kl_per_seed.values())))
        nat_lat_m = float(np.mean(nat_lat_sc))
        gr_lat_m = float(np.mean(list(gr_lat_per_seed.values())))
        ratio_drop_boot = _paired_ratio_diff_bootstrap_ci(gr_nom_scene_mean, nat_nom_sc, gr_kl_scene_mean, nat_kl_sc)
        return {
            "n": n_sc,
            "native_nom_mean": nat_nom_m,
            "native_kick_live_mean": nat_kl_m,
            "native_kick_replay_mean": float(np.mean(nat_kr_sc)),
            "native_kick_replay_ratio_vs_native": (float(np.mean(nat_kr_sc)) / nat_kl_m) if abs(nat_kl_m) > 1e-12 else None,
            "native_kick_replay_ratio_boot": _paired_ratio_bootstrap_ci(nat_kr_sc, nat_kl_sc),
            "graft_nom_seed_means": gr_nom_per_seed,
            "graft_nom_mean": gr_nom_m,
            "graft_nom_seed_sd": float(np.std(list(gr_nom_per_seed.values()), ddof=1)),
            "graft_nom_ratio_vs_native": (gr_nom_m / nat_nom_m) if abs(nat_nom_m) > 1e-12 else None,
            "graft_nom_ratio_boot": _paired_ratio_bootstrap_ci(gr_nom_scene_mean, nat_nom_sc),
            "graft_kick_live_seed_means": gr_kl_per_seed,
            "graft_kick_live_mean": gr_kl_m,
            "graft_kick_live_seed_sd": float(np.std(list(gr_kl_per_seed.values()), ddof=1)),
            "graft_kick_replay_seed_means": gr_kr_per_seed,
            "graft_kick_replay_mean": float(np.mean(list(gr_kr_per_seed.values()))),
            "graft_kick_replay_ratio_vs_native": (float(np.mean(list(gr_kr_per_seed.values()))) / nat_kl_m) if abs(nat_kl_m) > 1e-12 else None,
            "graft_kick_replay_ratio_boot": _paired_ratio_bootstrap_ci(gr_kr_scene_mean, nat_kl_sc),
            "graft_kick_recovery_ratio_vs_native": (gr_kl_m / nat_kl_m) if abs(nat_kl_m) > 1e-12 else None,
            "graft_kick_recovery_ratio_boot": _paired_ratio_bootstrap_ci(gr_kl_scene_mean, nat_kl_sc),
            "nom_ratio_minus_kick_ratio_boot": ratio_drop_boot,
            "graft_live_minus_replay_boot": paired_bootstrap_ci(gr_kl_scene_mean, gr_kr_scene_mean),
            "graft_live_minus_native_live_boot": paired_bootstrap_ci(gr_kl_scene_mean, nat_kl_sc),
            "native_counter_lat_accel_3s_mean": nat_lat_m,
            "native_counter_curv_3s_mean": float(np.mean(nat_curv_sc)),
            "native_mean_abs_lat_err_post_m": float(np.mean(nat_err_sc)),
            "native_live_minus_replay_lat_err_reduction_m_boot": paired_bootstrap_ci(nat_rep_err_sc, nat_err_sc),
            "graft_counter_lat_accel_3s_seed_means": gr_lat_per_seed,
            "graft_counter_lat_accel_3s_mean": gr_lat_m,
            "graft_counter_lat_accel_3s_seed_sd": float(np.std(list(gr_lat_per_seed.values()), ddof=1)),
            "graft_replay_counter_lat_accel_3s_seed_means": gr_rep_lat_per_seed,
            "graft_replay_counter_lat_accel_3s_mean": float(np.mean(list(gr_rep_lat_per_seed.values()))),
            "graft_live_counter_lat_vs_zero_boot": paired_bootstrap_ci(gr_lat_scene_mean, zeros_sc),
            "graft_live_minus_replay_counter_lat_boot": paired_bootstrap_ci(gr_lat_scene_mean, gr_rep_lat_scene_mean),
            "graft_counter_lat_gain_ratio_vs_native": (gr_lat_m / nat_lat_m) if abs(nat_lat_m) > 1e-12 else None,
            "graft_counter_lat_gain_ratio_boot": _paired_ratio_bootstrap_ci(gr_lat_scene_mean, nat_lat_sc),
            "graft_minus_native_counter_lat_boot": paired_bootstrap_ci(gr_lat_scene_mean, nat_lat_sc),
            "graft_counter_curv_3s_seed_means": gr_curv_per_seed,
            "graft_counter_curv_3s_mean": float(np.mean(list(gr_curv_per_seed.values()))),
            "graft_replay_counter_curv_3s_seed_means": gr_rep_curv_per_seed,
            "graft_replay_counter_curv_3s_mean": float(np.mean(list(gr_rep_curv_per_seed.values()))),
            "graft_live_counter_curv_vs_zero_boot": paired_bootstrap_ci(gr_curv_scene_mean, zeros_sc),
            "graft_live_counter_curv_sign_vs_zero": _exact_sign_test(gr_curv_scene_mean, zeros_sc),
            "graft_live_minus_replay_counter_curv_boot": paired_bootstrap_ci(gr_curv_scene_mean, gr_rep_curv_scene_mean),
            "graft_live_minus_replay_counter_curv_sign": _exact_sign_test(gr_curv_scene_mean, gr_rep_curv_scene_mean),
            "graft_live_mean_abs_lat_err_post_m_seed_means": gr_err_per_seed,
            "graft_live_mean_abs_lat_err_post_m_mean": float(np.mean(list(gr_err_per_seed.values()))),
            "graft_replay_mean_abs_lat_err_post_m_seed_means": gr_rep_err_per_seed,
            "graft_replay_mean_abs_lat_err_post_m_mean": float(np.mean(list(gr_rep_err_per_seed.values()))),
            "graft_live_minus_replay_lat_err_reduction_m_boot": paired_bootstrap_ci(gr_rep_err_scene_mean, gr_err_scene_mean),
            "latency_censor_rule": "right_censored_at_31_ticks_gt_3.0s_for_nonresponders",
            "native_median_latency_responders_ticks": float(np.median(nat_resp)) if nat_resp else None,
            "native_median_censored_latency_ticks": float(np.median(nat_cens_sc)),
            "native_mean_censored_latency_ticks": float(np.mean(nat_cens_sc)),
            "graft_median_latency_responders_by_seed": gr_resp_med_per_seed,
            "graft_median_censored_latency_by_seed": gr_cens_med_per_seed,
            "graft_mean_censored_latency_by_seed": gr_cens_mean_per_seed,
            "graft_pooled_median_censored_latency_ticks": float(np.median(gr_cens_scene_mean)),
            "graft_pooled_mean_censored_latency_ticks": float(np.mean(gr_cens_scene_mean)),
            "graft_minus_native_censored_latency_boot": paired_bootstrap_ci(gr_cens_scene_mean, nat_cens_sc),
        }

    pooled_all = _pool_kick(val147)
    pooled_cond = _pool_kick(cond_scenes)
    native_sanity_all_pass = all(
        _require_strict_bool(per_seed_summaries[s]["adjudication"]["native_sanity_gate_pass"], f"{s}.native_sanity_gate_pass")
        for s in SEEDS
    )
    n_seeds_graft_pass = sum(
        1
        for s in SEEDS
        if _require_strict_bool(per_seed_summaries[s]["adjudication"]["graft_feedback_proof_pass"], f"{s}.graft_feedback_proof_pass")
    )
    drop_all_lo = pooled_all["nom_ratio_minus_kick_ratio_boot"]["ci95_lo"]
    drop_cond_lo = pooled_cond["nom_ratio_minus_kick_ratio_boot"]["ci95_lo"]
    drop_all_gt0 = bool(drop_all_lo is not None and drop_all_lo > 0.0)
    drop_cond_gt0 = bool(drop_cond_lo is not None and drop_cond_lo > 0.0)
    regime_all = _classify_10hz_regime(
        native_sanity_all_pass=native_sanity_all_pass,
        nom_ratio=pooled_all["graft_nom_ratio_vs_native"],
        kick_ratio=pooled_all["graft_kick_recovery_ratio_vs_native"],
        nom_ratio_drop_ci95_gt_zero=drop_all_gt0,
    )
    regime_cond = _classify_10hz_regime(
        native_sanity_all_pass=native_sanity_all_pass,
        nom_ratio=pooled_cond["graft_nom_ratio_vs_native"],
        kick_ratio=pooled_cond["graft_kick_recovery_ratio_vs_native"],
        nom_ratio_drop_ci95_gt_zero=drop_cond_gt0,
    )

    def _per_seed_ratios(scenes: list[str]) -> dict[str, dict[str, Any]]:
        nat_nom_sc = [float(nom_nat[c]["score"]) for c in scenes]
        nat_kl_sc = [float(kick_nat_live[c]["score"]) for c in scenes]
        nat_pcs = per_seed_summaries["s7"]["per_scene_control_summary"]["kick_native_live"]
        nat_lat_sc = [float(nat_pcs[c]["mean_counter_lat_accel_3s"]) for c in scenes]
        nat_curv_sc = [float(nat_pcs[c]["mean_counter_curv_3s"]) for c in scenes]
        out_r: dict[str, dict[str, Any]] = {}
        for s in SEEDS:
            s_nom_sc = [float(nom_mv[s][c]["score"]) for c in scenes]
            s_kl_sc = [float(kick_mv_live[s][c]["score"]) for c in scenes]
            s_kr_sc = [float(kick_mv_rep[s][c]["score"]) for c in scenes]
            gpcs = per_seed_summaries[s]["per_scene_control_summary"]["kick_graft_live"]
            s_lat_sc = [float(gpcs[c]["mean_counter_lat_accel_3s"]) for c in scenes]
            s_curv_sc = [float(gpcs[c]["mean_counter_curv_3s"]) for c in scenes]
            nom_rb = _paired_ratio_bootstrap_ci(s_nom_sc, nat_nom_sc)
            kick_rb = _paired_ratio_bootstrap_ci(s_kl_sc, nat_kl_sc)
            rep_rb = _paired_ratio_bootstrap_ci(s_kr_sc, nat_kl_sc)
            lat_rb = _paired_ratio_bootstrap_ci(s_lat_sc, nat_lat_sc)
            curv_rb = _paired_ratio_bootstrap_ci(s_curv_sc, nat_curv_sc)
            out_r[s] = {
                "nom_score_ratio_vs_native": nom_rb["ratio"],
                "nom_score_ratio_boot": nom_rb,
                "recovery_score_ratio_vs_native": kick_rb["ratio"],
                "recovery_score_ratio_boot": kick_rb,
                "replay_recovery_score_ratio_vs_native": rep_rb["ratio"],
                "replay_recovery_score_ratio_boot": rep_rb,
                "nom_ratio_minus_kick_ratio_boot": _paired_ratio_diff_bootstrap_ci(s_nom_sc, nat_nom_sc, s_kl_sc, nat_kl_sc),
                "counter_lat_accel_ratio_vs_native": lat_rb["ratio"],
                "counter_lat_accel_ratio_boot": lat_rb,
                "counter_curv_ratio_vs_native": curv_rb["ratio"],
                "counter_curv_ratio_boot": curv_rb,
            }
        return out_r

    claim3 = {
        "native_sanity_all_seeds_pass": native_sanity_all_pass,
        "n_seeds_graft_feedback_pass": n_seeds_graft_pass,
        "per_seed_verdicts": {s: per_seed_summaries[s]["adjudication"]["verdict"] for s in SEEDS},
        "per_seed_adjudication": {s: per_seed_summaries[s]["adjudication"] for s in SEEDS},
        "per_seed_ratios_all": _per_seed_ratios(val147),
        "per_seed_ratios_nominal_pass": _per_seed_ratios(cond_scenes),
        "pooled_all": pooled_all,
        "pooled_nominal_pass": pooled_cond,
        "regime_thresholds": {"nominal_ratio_bar": 0.75, "kick_recovery_ratio_bar": 0.65},
        "nom_ratio_drop_ci95_gt_zero_all": drop_all_gt0,
        "nom_ratio_drop_ci95_gt_zero_nominal_pass": drop_cond_gt0,
        "descriptive_10hz_regime_all": regime_all,
        "descriptive_10hz_regime_nominal_pass": regime_cond,
    }

    return {
        "exam": "milestone3_sealed_val147_10hz_final_exam",
        "split": "val",
        "n_total": len(val147),
        "val_scenes_sha256": scene_list_sha256(val147),
        "n_conditioned_nominal_pass": len(cond_scenes),
        "conditioned_scenes_sha256": scene_list_sha256(cond_scenes),
        "cadence": "dual_phase",
        "component_precision": {"vjepa2_encoder": "fp16", "bridge_and_springbok_policy": "fp32", "native_onnx_vision": "fp32"},
        "pinned_deranged_bank_sha256": PINNED_M3_DERANGED_BANK_SHA256,
        "seeds": list(SEEDS),
        "claim1_10hz_graft_and_grounding": claim1,
        "claim2_10hz_camera_canonicalization": claim2,
        "claim3_10hz_perturbation_recovery": claim3,
        "headline_verdicts": {
            "claim1": claim1["verdict"],
            "claim2": claim2["verdict"],
            "claim3_regime_all": regime_all,
            "claim3_regime_nominal_pass": regime_cond,
            "claim3_nom_ratio_drop_ci95_gt_zero_all": claim3["nom_ratio_drop_ci95_gt_zero_all"],
        },
    }


def _fsync_dir(dir_path: Path) -> None:
    fd = os.open(str(dir_path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


_AT_FDCWD = -100
_RENAME_NOREPLACE = 1


def _rename_dir_noreplace(src: Path, dst: Path) -> None:
    """Atomically rename `src` -> `dst` with Linux `renameat2(RENAME_NOREPLACE)`, refusing even empty destination dirs."""
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    fn = getattr(libc, "renameat2", None)
    if fn is None:
        raise RuntimeError("Kernel renameat2(RENAME_NOREPLACE) is required for exclusive sealed bundle publication")
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    ctypes.set_errno(0)
    rc = fn(_AT_FDCWD, os.fsencode(src), _AT_FDCWD, os.fsencode(dst), _RENAME_NOREPLACE)
    if rc != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), str(src), None, str(dst))


def _publish_sealed_bundle_atomically(bundle_dir: Path, file_map: dict[str, bytes]) -> Path:
    """Publish all sealed adjudication files as ONE atomic POSIX directory transaction (all-or-nothing, zero overwrite).

    Stages every file plus a `bundle_sha256.json` manifest inside a unique sibling staging directory, fsyncs every file
    and the staging directory, and commits the entire bundle in a single `os.rename(stage, bundle_dir)` syscall.
    If `bundle_dir` already exists, verifies exact byte-for-byte identity across the complete file set (refusing on
    any missing, extra, or conflicting file without modifying existing evidence).
    """
    if not file_map:
        raise ValueError("Cannot publish empty sealed adjudication bundle")
    full_map: dict[str, bytes] = {}
    manifest: dict[str, str] = {}
    for rel_name, raw_bytes in sorted(file_map.items()):
        if "/" in rel_name or "\\" in rel_name or rel_name in ("", ".", "..", "bundle_sha256.json"):
            raise ValueError(f"Invalid bundle member name: {rel_name!r}")
        full_map[rel_name] = raw_bytes
        manifest[rel_name] = hashlib.sha256(raw_bytes).hexdigest()
    full_map["bundle_sha256.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    _assert_no_symlink_ancestors(bundle_dir.parent, f"sealed bundle parent {bundle_dir.parent}")
    if bundle_dir.is_symlink():
        raise RuntimeError(f"REFUSED: sealed bundle target {bundle_dir} is a symlink")

    def _verify_existing_bundle_identical() -> None:
        _assert_no_symlink_ancestors(bundle_dir, f"existing sealed bundle {bundle_dir}")
        if bundle_dir.is_symlink() or not bundle_dir.is_dir():
            raise RuntimeError(f"REFUSED: conflicting non-directory or symlinked path exists at sealed bundle target {bundle_dir}")
        existing_names = sorted(p.name for p in bundle_dir.iterdir())
        if existing_names != sorted(full_map):
            raise RuntimeError(
                f"REFUSED: conflicting prior sealed adjudication bundle at {bundle_dir}: "
                f"existing={existing_names} != expected={sorted(full_map)}"
            )
        for fname, want_bytes in full_map.items():
            fp = bundle_dir / fname
            if fp.is_symlink() or os.path.realpath(str(fp)) != os.path.abspath(str(fp)) or not fp.is_file() or fp.read_bytes() != want_bytes:
                raise RuntimeError(
                    f"REFUSED: conflicting prior sealed adjudication file (or symlink) {fp} (refusing overwrite)"
                )

    if bundle_dir.exists() or bundle_dir.is_symlink():
        _verify_existing_bundle_identical()
        return bundle_dir

    bundle_dir.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = bundle_dir.parent / f".{bundle_dir.name}.stage.{os.getpid()}.{secrets.token_hex(6)}"
    stage_dir.mkdir(mode=0o755, exist_ok=False)
    committed = False
    try:
        for fname, raw_bytes in sorted(full_map.items()):
            fp = stage_dir / fname
            fd = os.open(str(fp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "wb") as fh:
                fh.write(raw_bytes)
                fh.flush()
                os.fsync(fh.fileno())
        _fsync_dir(stage_dir)
        try:
            _rename_dir_noreplace(stage_dir, bundle_dir)
            committed = True
            _fsync_dir(bundle_dir.parent)
        except OSError as exc:
            if exc.errno in (errno.EEXIST, errno.ENOTEMPTY) or bundle_dir.exists():
                _verify_existing_bundle_identical()
                return bundle_dir
            raise
    finally:
        if not committed and stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)
    return bundle_dir


REGISTERED_ALL_18_VAL147_PREFIXES: tuple[str, ...] = (
    "m3_10hz_val_nom_native",
    "m3_10hz_val_nom_mv962_s7",
    "m3_10hz_val_nom_mv962_s42",
    "m3_10hz_val_nom_mv962_s1337",
    "m3_10hz_val_der_mv962_s7",
    "m3_10hz_val_der_mv962_s42",
    "m3_10hz_val_der_mv962_s1337",
    "m3_10hz_val_nom_raw962_s7",
    "m3_10hz_val_nom_raw962_s42",
    "m3_10hz_val_nom_raw962_s1337",
    "m3_10hz_val_kick_native_live",
    "m3_10hz_val_kick_native_replay",
    "m3_10hz_val_kick_mv962_s7_live",
    "m3_10hz_val_kick_mv962_s7_replay",
    "m3_10hz_val_kick_mv962_s42_live",
    "m3_10hz_val_kick_mv962_s42_replay",
    "m3_10hz_val_kick_mv962_s1337_live",
    "m3_10hz_val_kick_mv962_s1337_replay",
)


def _verify_all_18_val147_arms_complete_and_consistent(
    runs_root: Path,
    dumps_root: Path,
    expected_scenes: set[str],
    *,
    expected_code_sha: str,
    expected_snapshot_sha: str,
    expected_openpilot_code_sha: str | None = None,
) -> str:
    """Blinded completeness & provenance gate across ALL 18 arms (36 shards + 18 dump dirs) BEFORE touching any Block A or Block B score."""
    _assert_no_symlink_ancestors(runs_root, "Milestone 3 runs_root")
    _assert_no_symlink_ancestors(dumps_root, "Milestone 3 dumps_root")
    val_sorted = sorted(expected_scenes)
    mid = (len(val_sorted) + 1) // 2
    want_halves = {"g0": val_sorted[:mid], "g1": val_sorted[mid:]}
    op_shas: set[str] = set()
    verified_dump_shas: dict[tuple[str, str], str] = {}
    replay_pairs: list[tuple[str, str, str, str]] = []
    for prefix in REGISTERED_ALL_18_VAL147_PREFIXES:
        dd = dumps_root / prefix
        _assert_no_symlink_ancestors(dd, f"sealed dump dir {dd}")
        if not dd.is_dir():
            raise RuntimeError(f"Incomplete sealed exam: missing dump dir {dd} (refusing partial adjudication)")
        for tag in ("g0", "g1"):
            sd = runs_root / f"val_{prefix}_{tag}"
            _assert_no_symlink_ancestors(sd, f"sealed shard dir {sd}")
            mp = sd / "run_meta.json"
            rp = sd / "results-summary.json"
            _assert_no_symlink_ancestors(mp, f"sealed run_meta.json {mp}")
            _assert_no_symlink_ancestors(rp, f"sealed results-summary.json {rp}")
            if not mp.is_file() or not rp.is_file():
                raise RuntimeError(f"Incomplete sealed exam: missing {mp} or {rp} (refusing partial adjudication)")
            meta = json.loads(mp.read_text(encoding="utf-8"))
            if meta.get("run_name") != sd.name:
                raise RuntimeError(f"Sealed shard {sd.name} run_name={meta.get('run_name')!r} != {sd.name!r}")
            if _require_exact_lower_sha256(meta.get("code_sha256"), f"{sd.name}.code_sha256") != expected_code_sha:
                raise RuntimeError(f"Sealed shard {sd.name} code_sha256 != Gate 2 approved {expected_code_sha}")
            if _require_exact_lower_sha256(meta.get("manifests_sha256"), f"{sd.name}.manifests_sha256") != REGISTERED_MANIFESTS_SHA256:
                raise RuntimeError(f"Sealed shard {sd.name} manifests_sha256 != pinned manifests")
            if _require_exact_lower_sha256(meta.get("snapshot_sha256"), f"{sd.name}.snapshot_sha256") != expected_snapshot_sha:
                raise RuntimeError(f"Sealed shard {sd.name} snapshot_sha256 != Gate 2 approved {expected_snapshot_sha}")
            want_dsha = _require_exact_lower_sha256(meta.get("dump_dir_sha256"), f"{sd.name}.dump_dir_sha256")
            dh = hashlib.sha256()
            for sid in want_halves[tag]:
                fp = dd / f"{sid}.pt"
                if fp.is_symlink() or not fp.is_file():
                    raise RuntimeError(f"Incomplete sealed exam: missing or symlinked dump file {fp} (refusing partial adjudication)")
                dh.update(fp.name.encode("utf-8"))
                fh_h = hashlib.sha256()
                with fp.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(4 << 20), b""):
                        fh_h.update(chunk)
                dh.update(fh_h.hexdigest().encode("utf-8"))
            got_dsha = dh.hexdigest()
            if got_dsha != want_dsha:
                raise RuntimeError(
                    f"Sealed shard {sd.name} telemetry dump_dir_sha256 mismatch before adjudication: got {got_dsha} != {want_dsha}"
                )
            verified_dump_shas[(prefix, tag)] = got_dsha
            if meta.get("mode") == "iface_time_replay" or meta.get("ext_mode") == "replay":
                want_rdir_sha = _require_exact_lower_sha256(meta.get("replay_dir_sha256"), f"{sd.name}.replay_dir_sha256")
                nom_pref = (
                    "m3_10hz_val_nom_native"
                    if prefix == "m3_10hz_val_kick_native_replay"
                    else f"m3_10hz_val_nom_mv962_{prefix.rsplit('_', 2)[1]}"
                )
                replay_pairs.append((sd.name, nom_pref, tag, want_rdir_sha))
            want_rsha = _require_exact_lower_sha256(meta.get("results_summary_sha256"), f"{sd.name}.results_summary_sha256")
            if hashlib.sha256(rp.read_bytes()).hexdigest() != want_rsha:
                raise RuntimeError(f"Sealed shard {sd.name} results-summary.json SHA mismatch before adjudication")
            scenes = meta.get("scenes")
            if not isinstance(scenes, list) or sorted(str(x) for x in scenes) != want_halves[tag]:
                raise RuntimeError(f"Sealed shard {sd.name} scenes do not match canonical {tag} half")
            op_shas.add(_require_exact_lower_sha256(meta.get("openpilot_code_sha256"), f"{sd.name}.openpilot_code_sha256"))
    for sname, nom_pref, tag, want_rdir_sha in replay_pairs:
        got_nom_sha = verified_dump_shas.get((nom_pref, tag))
        if got_nom_sha != want_rdir_sha:
            raise RuntimeError(
                f"Sealed replay shard {sname} replay_dir_sha256 ({want_rdir_sha}) != authenticated nominal {nom_pref}_{tag} dump_dir_sha256 ({got_nom_sha!r})"
            )
    if len(op_shas) != 1:
        raise RuntimeError(f"openpilot_code_sha256 diverged across the 36 Milestone 3 shards: {sorted(op_shas)}")
    uniform_op = next(iter(op_shas))
    if expected_openpilot_code_sha is not None:
        want_op = _require_exact_lower_sha256(expected_openpilot_code_sha, "expected_openpilot_code_sha")
        if uniform_op != want_op:
            raise RuntimeError(
                f"Milestone 3 shards openpilot_code_sha256 ({uniform_op}) != Gate-2-approved {want_op}"
            )
    return uniform_op


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps-root", type=Path, required=True, help="Local directory holding m3_10hz_val_* dumps")
    ap.add_argument("--runs-root", type=Path, default=ROOT / "results" / "alpasim_runs")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    g2_code_sha, g2_man_sha, g2_snap_sha = _load_gate2_approved_snapshot(ROOT)
    g2_op_sha = _load_gate2_approved_openpilot_sha(ROOT)
    exec_snap_sha = _require_exact_lower_sha256(LOCKED_VAL147_EXECUTION_SNAPSHOT_SHA256, "LOCKED_VAL147_EXECUTION_SNAPSHOT_SHA256")
    _verify_local_manifests_sha256(ROOT / "manifests")
    prot = load_protected_splits(ROOT / "manifests")
    val147 = sorted(prot["val"])
    val147_set = set(val147)
    dev60_donor_uuids = {canonical_scene_uuid(x) for x in (set(prot["dev_60_rem"]) | set(prot["m0_20"]))}
    if len(val147) != 147 or scene_list_sha256(val147) != PINNED_VAL147_SHA256:
        raise RuntimeError(
            f"val-147 manifest mismatch: len={len(val147)} sha={scene_list_sha256(val147)} != {PINNED_VAL147_SHA256}"
        )

    # 0. Blinded 18-arm / 36-shard / 18-dump-dir completeness & uniform provenance gate BEFORE reading ANY score!
    pre_uniform_op_sha = _verify_all_18_val147_arms_complete_and_consistent(
        args.runs_root,
        args.dumps_root,
        val147_set,
        expected_code_sha=g2_code_sha,
        expected_snapshot_sha=exec_snap_sha,
        expected_openpilot_code_sha=g2_op_sha,
    )

    # 1. Authenticate all 10 Block A arms (nominal Native, 3x ModelView matched, 3x ModelView 10 Hz deranged, 3x raw962 Control A)
    all_op_shas: set[str] = {pre_uniform_op_sha}
    nom_nat, nom_nat_shas, op_nat, _ = _load_authenticated_val147_arm(
        args.runs_root,
        "m3_10hz_val_nom_native",
        expected_mode="stock_torch_fp32",
        expected_ext_mode="matched",
        expected_rig_canon="modelview",
        expected_use_tele=False,
        expected_ckpt_sha="",
        expected_deranged_sha="",
        expected_code_sha=g2_code_sha,
        expected_snapshot_sha=exec_snap_sha,
        expected_scenes=val147_set,
    )
    all_op_shas |= op_nat

    nom_mv: dict[str, dict[str, dict[str, Any]]] = {}
    nom_mv_shas: dict[str, dict[str, str]] = {}
    der_mv: dict[str, dict[str, dict[str, Any]]] = {}
    der_mv_shas: dict[str, dict[str, str]] = {}
    nom_raw: dict[str, dict[str, dict[str, Any]]] = {}
    nom_raw_shas: dict[str, dict[str, str]] = {}
    block_a_10hz_coverage: dict[str, dict[str, Any]] = {}
    for s in SEEDS:
        r_mv, sh_mv, op_mv, _ = _load_authenticated_val147_arm(
            args.runs_root,
            f"m3_10hz_val_nom_mv962_{s}",
            expected_mode="bridge_eval",
            expected_ext_mode="matched",
            expected_rig_canon="modelview",
            expected_use_tele=False,
            expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S[s],
            expected_ckpt_path=REGISTERED_MV_CKPT_PATHS[s],
            expected_gcs_ckpt=REGISTERED_MV_GCS_CKPTS[s],
            expected_dump_ext=True,
            expected_deranged_sha="",
            expected_code_sha=g2_code_sha,
            expected_snapshot_sha=exec_snap_sha,
            expected_scenes=val147_set,
        )
        nom_mv[s], nom_mv_shas[s] = r_mv, sh_mv
        all_op_shas |= op_mv

        r_der, sh_der, op_der, der_metas = _load_authenticated_val147_arm(
            args.runs_root,
            f"m3_10hz_val_der_mv962_{s}",
            expected_mode="bridge_eval",
            expected_ext_mode="deranged",
            expected_rig_canon="modelview",
            expected_use_tele=False,
            expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S[s],
            expected_ckpt_path=REGISTERED_MV_CKPT_PATHS[s],
            expected_gcs_ckpt=REGISTERED_MV_GCS_CKPTS[s],
            expected_dump_ext=False,
            expected_deranged_sha=PINNED_M3_DERANGED_BANK_SHA256,
            expected_code_sha=g2_code_sha,
            expected_snapshot_sha=exec_snap_sha,
            expected_scenes=val147_set,
        )
        der_mv[s], der_mv_shas[s] = r_der, sh_der
        all_op_shas |= op_der
        block_a_10hz_coverage[f"m3_10hz_val_der_mv962_{s}"] = _verify_block_a_10hz_dumps(
            f"m3_10hz_val_der_mv962_{s}",
            args.dumps_root / f"m3_10hz_val_der_mv962_{s}",
            der_metas,
            val147_set,
            allowed_deranged_donor_uuids=dev60_donor_uuids,
        )

        r_raw, sh_raw, op_raw, raw_metas = _load_authenticated_val147_arm(
            args.runs_root,
            f"m3_10hz_val_nom_raw962_{s}",
            expected_mode="bridge_eval",
            expected_ext_mode="matched",
            expected_rig_canon="none",
            expected_use_tele=True,
            expected_ckpt_sha=REGISTERED_RAW962_SEED_SHA256S[s],
            expected_ckpt_path=REGISTERED_RAW_CKPT_PATHS[s],
            expected_gcs_ckpt=REGISTERED_RAW_GCS_CKPTS[s],
            expected_dump_ext=False,
            expected_deranged_sha="",
            expected_code_sha=g2_code_sha,
            expected_snapshot_sha=exec_snap_sha,
            expected_scenes=val147_set,
        )
        nom_raw[s], nom_raw_shas[s] = r_raw, sh_raw
        all_op_shas |= op_raw
        block_a_10hz_coverage[f"m3_10hz_val_nom_raw962_{s}"] = _verify_block_a_10hz_dumps(
            f"m3_10hz_val_nom_raw962_{s}",
            args.dumps_root / f"m3_10hz_val_nom_raw962_{s}",
            raw_metas,
            val147_set,
        )

    # 2. Run fail-closed analyze_kick_recovery_cli IN-PROCESS for all 3 seeds on sealed val-147 at dual_phase 10 Hz.
    #    Keep ALL per-seed outputs strictly in memory until EVERY seed, cross-block check, uniform openpilot_code_sha256,
    #    and complete final exam adjudication succeed (zero premature partial disclosure!).
    per_seed_summaries: dict[str, dict[str, Any]] = {}
    per_seed_summary_sha256: dict[str, str] = {}
    per_seed_raw_bytes: dict[str, bytes] = {}
    for seed in SEEDS:
        sha = REGISTERED_GRAFT_SEED_SHA256S[seed]
        cli_argv = [
            "--expected-split", "val",
            "--allow-final-exam-split", "val",
            "--expected-cadence", "dual_phase",
            "--expected-graft-ckpt-sha", sha,
            "--expected-execution-snapshot-sha", exec_snap_sha,
            "--nominal-arm", f"nom_native={','.join(str(d) for d in _val147_dirs(args.runs_root, 'm3_10hz_val_nom_native'))}",
            "--nominal-arm", f"nom_graft={','.join(str(d) for d in _val147_dirs(args.runs_root, f'm3_10hz_val_nom_mv962_{seed}'))}",
            "--nominal-dump", f"nom_native={args.dumps_root / 'm3_10hz_val_nom_native'}",
            "--nominal-dump", f"nom_graft={args.dumps_root / f'm3_10hz_val_nom_mv962_{seed}'}",
            "--arm", f"kick_native_live={','.join(str(d) for d in _val147_dirs(args.runs_root, 'm3_10hz_val_kick_native_live'))}",
            "--arm", f"kick_native_replay={','.join(str(d) for d in _val147_dirs(args.runs_root, 'm3_10hz_val_kick_native_replay'))}",
            "--arm", f"kick_graft_live={','.join(str(d) for d in _val147_dirs(args.runs_root, f'm3_10hz_val_kick_mv962_{seed}_live'))}",
            "--arm", f"kick_graft_replay={','.join(str(d) for d in _val147_dirs(args.runs_root, f'm3_10hz_val_kick_mv962_{seed}_replay'))}",
            "--dump-pair", f"kick_native_live={args.dumps_root / 'm3_10hz_val_kick_native_live'}:nom_native",
            "--dump-pair", f"kick_native_replay={args.dumps_root / 'm3_10hz_val_kick_native_replay'}:nom_native",
            "--dump-pair", f"kick_graft_live={args.dumps_root / f'm3_10hz_val_kick_mv962_{seed}_live'}:nom_graft",
            "--dump-pair", f"kick_graft_replay={args.dumps_root / f'm3_10hz_val_kick_mv962_{seed}_replay'}:nom_graft",
            "--native-arm", "kick_native_live",
            "--native-replay-arm", "kick_native_replay",
            "--graft-arm", "kick_graft_live",
            "--graft-replay-arm", "kick_graft_replay",
            "--condition-on-nominal", "nom_native",
        ]
        if seed != "s7":
            cli_argv.append("--allow-unregistered-graft-ckpt")
        _, raw_out = analyze_kick_recovery_cli(cli_argv, emit_stdout=False, _inprocess_sealed_exam=True)
        seed_sum, out_sha = _parse_authenticated_per_seed_stdout(
            raw_out,
            expected_snapshot_sha=g2_snap_sha,
            seed=seed,
        )
        per_seed_summaries[seed] = seed_sum
        per_seed_summary_sha256[seed] = out_sha
        per_seed_raw_bytes[seed] = raw_out

    cond_scenes, kick_nat_live, kick_nat_rep, kick_mv_live, kick_mv_rep, op_block_b = _extract_authenticated_val147_block_b(
        per_seed_summaries,
        args.runs_root,
        val147_set,
        expected_code_sha=g2_code_sha,
        expected_snapshot_sha=g2_snap_sha,
        expected_execution_snapshot_sha=exec_snap_sha,
        block_a_nom_nat_shas=nom_nat_shas,
        block_a_nom_nat_rolls=nom_nat,
        block_a_nom_mv_shas=nom_mv_shas,
        block_a_nom_mv_rolls=nom_mv,
    )
    all_op_shas |= op_block_b
    if len(all_op_shas) != 1:
        raise RuntimeError(f"openpilot_code_sha256 diverged across Milestone 3 arms: {sorted(all_op_shas)}")
    uniform_op_sha = next(iter(all_op_shas))

    summary = compute_val147_final_exam_summary(
        per_seed_summaries=per_seed_summaries,
        nom_nat=nom_nat,
        nom_mv=nom_mv,
        der_mv=der_mv,
        nom_raw=nom_raw,
        kick_nat_live=kick_nat_live,
        kick_nat_rep=kick_nat_rep,
        kick_mv_live=kick_mv_live,
        kick_mv_rep=kick_mv_rep,
        val147=val147,
        cond_scenes=cond_scenes,
    )
    summary["gate2_code_sha256"] = g2_code_sha
    summary["gate2_manifests_sha256"] = g2_man_sha
    summary["gate2_snapshot_sha256"] = g2_snap_sha
    summary["execution_snapshot_sha256"] = exec_snap_sha
    summary["openpilot_code_sha256"] = uniform_op_sha
    summary["per_seed_summary_sha256"] = per_seed_summary_sha256
    summary["block_a_10hz_coverage_audit"] = block_a_10hz_coverage
    summary["block_a_authenticated_shard_results_sha256"] = {
        "m3_10hz_val_nom_native": nom_nat_shas,
        **{f"m3_10hz_val_nom_mv962_{s}": nom_mv_shas[s] for s in SEEDS},
        **{f"m3_10hz_val_der_mv962_{s}": der_mv_shas[s] for s in SEEDS},
        **{f"m3_10hz_val_nom_raw962_{s}": nom_raw_shas[s] for s in SEEDS},
    }
    out_txt = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    bundle_files: dict[str, bytes] = {
        f"summary_m3_val147_10hz_kick_{seed}.json": per_seed_raw_bytes[seed]
        for seed in SEEDS
    }
    bundle_files["summary_m3_val147_10hz.json"] = out_txt.encode("utf-8")
    _publish_sealed_bundle_atomically(args.out_dir / "m3_val147_10hz_adjudication", bundle_files)
    print(out_txt, end="")


if __name__ == "__main__":
    main()
