#!/usr/bin/env python3
"""Scaled multi-scene + optional light Policy-LoRA (`Branch K`) trainer for Vision-to-Policy Homotopy.

Addresses EVERY Gate 4 audit catch from the N=44 Wave 4 study:
  1. Scales training from 44 scenes (~39 moving) to 198 clean disjoint NuRec scenes (147 moving,
     16,940 5 Hz frames; optional +44 3DGS copies from pool49 on the exact same clean scenes).
  2. Strict `split_guard` enforcement: ZERO overlap with all 7 protected splits (`m0_20`,
     `dev_60_rem`, `dev_sel`, `decision_v2`, `val`, `vault`, `val_247`) and `INTERNAL_VAL_5`.
  3. Matched step budgets across all seeds/ablations; saves BOTH `best` and `final` checkpoints
     with full SHA-256 provenance, archive SHA-256, and scene-list SHA-256.
  4. Evaluates on BOTH untouched 36-scene `VAL_247` AND 5-scene 3DGS `INTERNAL_VAL_5`, alongside
     an explicit strictly-causal ego-kinematics Ridge baseline on `VAL_247`.
  5. Supports 100% frozen `Springbok.on_policy` (`--lora-rank 0`) AND light zero-init Policy LoRA
     (`--lora-rank 16|32`, `PolicyLoRAAdapterBridge`) saved in exact `homotopy_driver.py`
     `branch_k_lora` format for live closed-loop evaluation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

_STANDALONE_ROOT = Path(__file__).resolve().parents[2]
if str(_STANDALONE_ROOT) not in sys.path:
    sys.path.insert(0, str(_STANDALONE_ROOT))
_REPO = Path(__file__).resolve().parents[4]
for _p in (str(_REPO / "software" / "driving"), str(_REPO / "software" / "alpasim"), str(_REPO / "software" / "openpilot_model")):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.append(_p)

import numpy as np
import torch
import torch.nn.functional as F

from experiments.spatial_world_ft.ft_policy_torch import (
    N_FRAMES,
    load_fairy_tale_policy_torch,
    parse_lead_mu,
    parse_plan_vel,
    parse_plan_xy,
)
from experiments.vision_bridge_bench.homotopy_bridge import (
    FlowManifoldBridge,
    PolicyLoRAAdapterBridge,
    ResidualDynamicsBridge,
    assert_no_batchnorm,
    build_homotopy_bridge,
    extract_branch_with_intermediates,
)
from experiments.vision_bridge_bench.point_policy_torch import (
    SpringbokPointPolicyTorch,
    compute_point_policy_loss,
    load_springbok_point_policy_torch,
)
from experiments.vision_bridge_bench.split_guard import (
    INTERNAL_VAL_5_SCENES,
    VAL_247_SCENES,
    assert_clean_training_scenes,
    scene_list_sha256,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_code_sha256() -> str:
    h = hashlib.sha256()
    exp_root = Path(__file__).resolve().parents[1]
    for fp in sorted(exp_root.rglob("*.py")):
        if "__pycache__" in fp.parts:
            continue
        rel = fp.relative_to(exp_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(fp.read_bytes())
    return h.hexdigest()


def filter_records_by_scene_manifest(
    records: list[dict[str, Any]],
    manifest_path: Path,
    *,
    expected_sha256: str = "",
) -> tuple[list[dict[str, Any]], str]:
    """Filter scene records to an exact canonical scene list, failing closed on missing scenes or SHA mismatch."""
    if not manifest_path.is_file():
        raise RuntimeError(f"Missing filter scene manifest: {manifest_path}")
    want_list = sorted({x.strip() for x in manifest_path.read_text(encoding="utf-8").splitlines() if x.strip()})
    if not want_list:
        raise RuntimeError(f"Empty filter scene manifest: {manifest_path}")
    want_set = set(want_list)
    want_sha = scene_list_sha256(want_list)
    if expected_sha256 and want_sha != expected_sha256:
        raise RuntimeError(f"Filter manifest SHA mismatch: got {want_sha}, expected {expected_sha256}")
    filtered = [r for r in records if str(r["scene_id"]).strip() in want_set]
    got_set = {str(r["scene_id"]).strip() for r in filtered}
    missing = sorted(want_set - got_set)
    if missing:
        raise RuntimeError(
            f"Filter manifest missing {len(missing)}/{len(want_set)} scenes in loaded records: {missing[:5]}"
        )
    got_sha = scene_list_sha256(got_set)
    if expected_sha256 and got_sha != expected_sha256:
        raise RuntimeError(f"Filtered records SHA mismatch: got {got_sha}, expected {expected_sha256}")
    return filtered, got_sha


def _r2(pred: np.ndarray, tgt: np.ndarray) -> float:
    ss_res = float(np.sum((pred - tgt) ** 2))
    ss_tot = float(np.sum((tgt - tgt.mean()) ** 2)) + 1e-8
    return float(1.0 - ss_res / ss_tot)


def _maybe_fetch_gcs(gcs_prefix: str, local_dir: Path) -> None:
    if not gcs_prefix:
        return
    local_dir.mkdir(parents=True, exist_ok=True)
    sa = Path("/tmp/g55_gcs_sa.json")
    env = os.environ.copy()
    if sa.is_file():
        env["GOOGLE_APPLICATION_CREDENTIALS"] = str(sa)
    try:
        from google.cloud import storage

        client = storage.Client.from_service_account_json(str(sa)) if sa.is_file() else storage.Client()
        bucket_name, pref = gcs_prefix.removeprefix("gs://").split("/", 1)
        bucket = client.bucket(bucket_name)
        for blob in bucket.list_blobs(prefix=pref):
            if blob.name.endswith("/"):
                continue
            rel = blob.name[len(pref) :].lstrip("/")
            dst = local_dir / rel
            if dst.is_file() and dst.stat().st_size == blob.size:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(dst))
            print(f"[gcs] fetched {blob.name} -> {dst}", flush=True)
    except Exception as exc:
        print(f"[gcs] python storage client failed ({exc}), trying rclone...", flush=True)
        cmd = ["rclone", "copy", f":gcs:{gcs_prefix.removeprefix('gs://')}", str(local_dir)]
        if sa.is_file():
            cmd.extend(
                [
                    "--gcs-service-account-file",
                    str(sa),
                    "--gcs-project-number",
                    os.environ.get("GCS_PROJECT_NUMBER", ""),
                    "--gcs-bucket-policy-only",
                ]
            )
        subprocess.run(cmd, check=True, env=env)


def _validate_raw_val_records(
    val36_records: list[dict[str, Any]],
    val5_records: list[dict[str, Any]],
    train_sids: list[str] | None = None,
    *,
    allow_custom_val: bool,
) -> tuple[list[str], list[str]]:
    """Fail-closed validation of raw validation records BEFORE indexing or baseline computation.

    Uses explicit RuntimeError (never `assert`) so `python -O` cannot bypass protected-split isolation.
    """
    from experiments.vision_bridge_bench.split_guard import load_all_forbidden_training_ids

    iv5 = set(INTERNAL_VAL_5_SCENES)
    v247 = set(VAL_247_SCENES)
    raw_va36 = sorted({str(r["scene_id"]).strip() for r in val36_records})
    raw_va5 = sorted({str(r["scene_id"]).strip() for r in val5_records})
    if any(not s for s in raw_va36 + raw_va5):
        raise RuntimeError("Validation records contain empty scene_id")

    if allow_custom_val:
        va_u = {s.removeprefix("clipgt-").removeprefix("pai-") for s in (raw_va36 + raw_va5)}
        forb_eval_u = {s.removeprefix("clipgt-").removeprefix("pai-") for s in load_all_forbidden_training_ids()}
        overlap_prot = sorted(va_u & forb_eval_u)
        if overlap_prot:
            raise RuntimeError(f"Custom val overlapped protected eval split: {overlap_prot[:5]}")
        if train_sids is not None:
            tr_u = {s.removeprefix("clipgt-").removeprefix("pai-") for s in train_sids}
            overlap_tr = sorted(tr_u & va_u)
            if overlap_tr:
                raise RuntimeError(f"Custom val overlapped train: {overlap_tr[:5]}")
    else:
        if set(raw_va36) != v247:
            raise RuntimeError(f"val36_records mismatch vs VAL_247: got {len(raw_va36)} vs expected {len(v247)}")
        if set(raw_va5) != iv5:
            raise RuntimeError(f"val5_3dgs_records mismatch vs INTERNAL_VAL_5: got {len(raw_va5)} vs expected {len(iv5)}")
    return raw_va36, raw_va5


def _index_scene_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Store scene-level FP16 tensors + flat `(rec_idx, t5)` index for zero-copy, RAM-safe 9-frame sampling."""
    ordered = sorted(records, key=lambda r: (str(r["scene_id"]), str(r.get("tag", ""))))
    ext_list: list[torch.Tensor] = []
    nat_list: list[torch.Tensor] = []
    act_list: list[torch.Tensor] = []
    spd_list: list[torch.Tensor | None] = []
    gt_list: list[torch.Tensor | None] = []
    indices: list[tuple[int, int]] = []
    sids: list[str] = []

    for r in ordered:
        T5 = int(r["ext_5hz"].shape[0])
        if T5 < N_FRAMES + 1:
            continue
        ri = len(ext_list)
        ext_list.append(r["ext_5hz"].to(torch.float16).contiguous())
        nat_list.append(r["z_nat_5hz"].to(torch.float16).contiguous())
        act_list.append(r["onnx_act_5hz"].float().contiguous())
        spd_list.append(r["ego_speed_5hz"].float().contiguous() if "ego_speed_5hz" in r else None)
        gt_list.append(r["gt_action_5hz"].float().contiguous() if "gt_action_5hz" in r else None)
        sids.append(str(r["scene_id"]))
        for t in range(T5):
            indices.append((ri, t))

    return {
        "ext_list": ext_list,
        "nat_list": nat_list,
        "act_list": act_list,
        "spd_list": spd_list,
        "gt_list": gt_list,
        "indices": indices,
        "scene_ids": sids,
        "n_windows": len(indices),
    }


def _gather_batch(store: dict[str, Any], idx_list: list[int], device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather exact zero-padded-warmup + steady-state 9-frame FP32 windows on demand."""
    B = len(idx_list)
    ext0 = store["ext_list"][0]
    nat0 = store["nat_list"][0]
    ext_b = torch.zeros((B, N_FRAMES, ext0.shape[1], ext0.shape[2]), dtype=torch.float32)
    nat_b = torch.zeros((B, N_FRAMES, nat0.shape[1], nat0.shape[2]), dtype=torch.float32)
    act_b = torch.empty((B, 2), dtype=torch.float32)
    indices = store["indices"]
    ext_l, nat_l, act_l = store["ext_list"], store["nat_list"], store["act_list"]

    for bi, wi in enumerate(idx_list):
        ri, t = indices[wi]
        if t < N_FRAMES - 1:
            n_cur = t + 1
            ext_b[bi, N_FRAMES - n_cur :] = ext_l[ri][:n_cur].float()
            nat_b[bi, N_FRAMES - n_cur :] = nat_l[ri][:n_cur].float()
        else:
            ext_b[bi] = ext_l[ri][t - N_FRAMES + 1 : t + 1].float()
            nat_b[bi] = nat_l[ri][t - N_FRAMES + 1 : t + 1].float()
        act_b[bi] = act_l[ri][t]

    return (
        ext_b.to(device, non_blocking=True),
        nat_b.to(device, non_blocking=True),
        act_b,
    )


def _compute_ego_kinematics_baseline(tr_store: dict[str, Any], va_store: dict[str, Any]) -> dict[str, float]:
    """Strictly causal past-8-frame `[t-8..t-1]` ego kinematics Ridge baseline (fixes Fable Gate 4 catch #4)."""
    def _build_xy(st: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for ri in range(len(st["act_list"])):
            act = st["act_list"][ri].numpy()
            spd = st["spd_list"][ri].numpy() if st["spd_list"][ri] is not None else np.zeros(len(act), dtype=np.float32)
            gt = st["gt_list"][ri].numpy() if st["gt_list"][ri] is not None else np.zeros((len(act), 2), dtype=np.float32)
            T = len(act)
            for t in range(T):
                # Strictly past [t-8..t-1] ego speed & gt_action (ZERO current-frame target leakage!)
                feats = []
                for k in range(8, 0, -1):
                    j = t - k
                    if j < 0:
                        feats.extend([0.0, 0.0, 0.0])
                    else:
                        feats.extend([float(spd[j]), float(gt[j, 0]), float(gt[j, 1])])
                xs.append(feats)
                ys.append(act[t])
        return np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)

    X_tr, Y_tr = _build_xy(tr_store)
    X_va, Y_va = _build_xy(va_store)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    X_tr_n = np.concatenate([(X_tr - mu) / sd, np.ones((len(X_tr), 1))], axis=1)
    X_va_n = np.concatenate([(X_va - mu) / sd, np.ones((len(X_va), 1))], axis=1)
    I = np.eye(X_tr_n.shape[1])
    I[-1, -1] = 0.0
    W = np.linalg.solve(X_tr_n.T @ X_tr_n + 10.0 * I, X_tr_n.T @ Y_tr)
    pred = X_va_n @ W
    lat = _r2(pred[:, 0], Y_va[:, 0])
    lon = _r2(pred[:, 1], Y_va[:, 1])
    return {"lat_r2": lat, "lon_r2": lon, "mean_r2": 0.5 * (lat + lon)}


def _index_paired_twin_records(
    records: list[dict[str, Any]],
    *,
    max_t5: int | None = None,
) -> dict[str, Any]:
    """Index paired counterfactual `(clean, twin)` scene records for exact differential response supervision."""
    ordered = sorted(records, key=lambda r: (str(r["scene_id"]), str(r.get("tag", ""))))
    ext_c_l: list[torch.Tensor] = []
    nat_c_l: list[torch.Tensor] = []
    ext_t_l: list[torch.Tensor] = []
    nat_t_l: list[torch.Tensor] = []
    all_indices: list[tuple[int, int]] = []
    active_indices: list[tuple[int, int]] = []
    sids: list[str] = []

    for r in ordered:
        ec = r["ext_clean_5hz"]
        nc = r["z_nat_clean_5hz"]
        et = r["ext_twin_5hz"]
        nt = r["z_nat_twin_5hz"]
        T5 = min(int(ec.shape[0]), int(nc.shape[0]), int(et.shape[0]), int(nt.shape[0]))
        if max_t5 is not None:
            T5 = min(T5, int(max_t5))
        if T5 < N_FRAMES + 1:
            continue
        ri = len(ext_c_l)
        ext_c_l.append(ec[:T5].to(torch.float16).contiguous())
        nat_c_l.append(nc[:T5].to(torch.float16).contiguous())
        ext_t_l.append(et[:T5].to(torch.float16).contiguous())
        nat_t_l.append(nt[:T5].to(torch.float16).contiguous())
        sids.append(str(r["scene_id"]))

        yaw = r["yaw_5hz"][:T5].float().numpy() if "yaw_5hz" in r else np.zeros(T5, dtype=np.float32)
        lat = r["lat_5hz"][:T5].float().numpy() if "lat_5hz" in r else np.zeros(T5, dtype=np.float32)
        ac = r["onnx_act_clean_5hz"][:T5, 0].float().numpy() if "onnx_act_clean_5hz" in r else np.zeros(T5, dtype=np.float32)
        at = r["onnx_act_twin_5hz"][:T5, 0].float().numpy() if "onnx_act_twin_5hz" in r else np.zeros(T5, dtype=np.float32)
        da = np.abs(at - ac)
        for t in range(T5):
            all_indices.append((ri, t))
            if abs(float(yaw[t])) > 0.25 or abs(float(lat[t])) > 0.05 or float(da[t]) > 0.05:
                active_indices.append((ri, t))

    return {
        "ext_c_list": ext_c_l,
        "nat_c_list": nat_c_l,
        "ext_t_list": ext_t_l,
        "nat_t_list": nat_t_l,
        "all_indices": all_indices,
        "active_indices": active_indices,
        "scene_ids": sids,
        "n_windows": len(all_indices),
        "n_active_windows": len(active_indices),
    }


def _gather_paired_batch(
    store: dict[str, Any],
    idx_pairs: list[tuple[int, int]],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gather exact paired `(ext_clean, z_nat_clean, ext_twin, z_nat_twin)` 9-frame FP32 windows."""
    B = len(idx_pairs)
    e0 = store["ext_c_list"][0]
    n0 = store["nat_c_list"][0]
    ec_b = torch.zeros((B, N_FRAMES, e0.shape[1], e0.shape[2]), dtype=torch.float32)
    nc_b = torch.zeros((B, N_FRAMES, n0.shape[1], n0.shape[2]), dtype=torch.float32)
    et_b = torch.zeros((B, N_FRAMES, e0.shape[1], e0.shape[2]), dtype=torch.float32)
    nt_b = torch.zeros((B, N_FRAMES, n0.shape[1], n0.shape[2]), dtype=torch.float32)
    ecl, ncl = store["ext_c_list"], store["nat_c_list"]
    etl, ntl = store["ext_t_list"], store["nat_t_list"]

    for bi, (ri, t) in enumerate(idx_pairs):
        if t < N_FRAMES - 1:
            n_cur = t + 1
            ec_b[bi, N_FRAMES - n_cur :] = ecl[ri][:n_cur].float()
            nc_b[bi, N_FRAMES - n_cur :] = ncl[ri][:n_cur].float()
            et_b[bi, N_FRAMES - n_cur :] = etl[ri][:n_cur].float()
            nt_b[bi, N_FRAMES - n_cur :] = ntl[ri][:n_cur].float()
        else:
            s0, s1 = t - N_FRAMES + 1, t + 1
            ec_b[bi] = ecl[ri][s0:s1].float()
            nc_b[bi] = ncl[ri][s0:s1].float()
            et_b[bi] = etl[ri][s0:s1].float()
            nt_b[bi] = ntl[ri][s0:s1].float()

    return (
        ec_b.to(device, non_blocking=True),
        nc_b.to(device, non_blocking=True),
        et_b.to(device, non_blocking=True),
        nt_b.to(device, non_blocking=True),
    )


def _sample_paired_indices(
    store: dict[str, Any],
    n_pairs: int,
    active_frac: float,
    rng: torch.Generator,
) -> list[tuple[int, int]]:
    n_act_pool = store["n_active_windows"]
    n_all_pool = store["n_windows"]
    if n_act_pool > 0 and active_frac > 0.0:
        n_act = min(n_pairs, max(1, int(round(n_pairs * float(active_frac)))))
    else:
        n_act = 0
    n_any = n_pairs - n_act
    out: list[tuple[int, int]] = []
    if n_act > 0:
        ids = torch.randint(0, n_act_pool, (n_act,), generator=rng).tolist()
        out.extend(store["active_indices"][i] for i in ids)
    if n_any > 0:
        ids = torch.randint(0, n_all_pool, (n_any,), generator=rng).tolist()
        out.extend(store["all_indices"][i] for i in ids)
    return out


_FRAME_IMPORTANCE_W = (0.25, 0.25, 0.25, 0.35, 0.50, 0.75, 1.00, 1.50, 3.00)


def _frame_weights(device: torch.device) -> torch.Tensor:
    w = torch.tensor(_FRAME_IMPORTANCE_W, device=device, dtype=torch.float32)
    return (w / w.mean()).view(1, N_FRAMES, 1, 1)


def _compute_paired_diff_loss(
    pol,
    zp_c: torch.Tensor,
    zn_c: torch.Tensor,
    zp_t: torch.Tensor,
    zn_t: torch.Tensor,
    *,
    diff_act_w: float = 4.0,
    diff_z_w: float = 1.0,
    diff_mid_w: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact counterfactual differential response distillation: cancels road curvature & aligns dz_pred with policy Jacobian."""
    dev = zp_c.device
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        znc = zn_c.float()
        znt = zn_t.float()
        tch_c = extract_branch_with_intermediates(pol.on_policy, znc)
        tch_t = extract_branch_with_intermediates(pol.on_policy, znt)
        da_n = (tch_t["action"][:, :2] - tch_c["action"][:, :2]).float()
        dz_n = znt - znc
        dh_n = [ht.float() - hc.float() for hc, ht in zip(tch_c["layer_outs"], tch_t["layer_outs"])]

    with torch.amp.autocast("cuda", enabled=False):
        zpc = zp_c.float()
        zpt = zp_t.float()
        st_c = extract_branch_with_intermediates(pol.on_policy, zpc)
        st_t = extract_branch_with_intermediates(pol.on_policy, zpt)
        da_g = st_t["action"][:, :2] - st_c["action"][:, :2]
        l_diff_act = 4.0 * F.smooth_l1_loss(da_g[:, 0], da_n[:, 0], beta=0.1) + 1.5 * F.smooth_l1_loss(da_g[:, 1], da_n[:, 1], beta=0.1)

        dz_p = zpt - zpc
        wf = _frame_weights(dev)  # [1, 9, 1, 1]
        l_dz_l1 = (F.smooth_l1_loss(dz_p, dz_n, reduction="none") * wf).mean()
        # Directional cosine loss strictly on non-trivial perturbation frames (zero frames stay anchored by l_dz_l1!)
        dz_n_norm = dz_n.norm(dim=-1)  # [B, 9, 32]
        active_tok = (dz_n_norm > 0.25).float() * wf.squeeze(-1)
        if active_tok.sum() > 0.0:
            cos_err = 1.0 - F.cosine_similarity(dz_p, dz_n, dim=-1, eps=1e-6)
            l_dz_cos = (cos_err * active_tok).sum() / active_tok.sum().clamp(min=1.0)
        else:
            l_dz_cos = torch.zeros((), device=dev, dtype=torch.float32)
        l_diff_z = l_dz_l1 + 0.75 * l_dz_cos

        l_diff_mid = sum(
            F.mse_loss(ht - hc, dhn)
            for hc, ht, dhn in zip(st_c["layer_outs"], st_t["layer_outs"], dh_n)
        ) / float(len(dh_n))

        loss = float(diff_act_w) * l_diff_act + float(diff_z_w) * l_diff_z + float(diff_mid_w) * l_diff_mid
        return loss, {
            "l_diff_act": float(l_diff_act.item()),
            "l_diff_z": float(l_diff_z.item()),
            "l_diff_mid": float(l_diff_mid.item()),
        }


def _compute_loss(
    loss_mode: str,
    pol,
    z_pred: torch.Tensor,
    z_nat: torch.Tensor,
    *,
    lora_act: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        zn_f = z_nat.float()
        tch_on = extract_branch_with_intermediates(pol.on_policy, zn_f)
        tch_act = tch_on["action"][:, :2].float()
        tch_off = pol.off_policy(zn_f)
        tch_pxy = parse_plan_xy(tch_off["plan"])[:, :15].float()
        tch_pvel = parse_plan_vel(tch_off["plan"])[:, :10, 0].clamp(-5.0, 45.0).float()
        tch_lead = parse_lead_mu(tch_off["lead"])[:, 0, :4, :3].clamp(-50.0, 120.0).float()
        tch_lp = torch.sigmoid(tch_off["lead_prob"]).float()
        has_lead = (tch_lp[:, 0] >= 0.5).float()

    with torch.amp.autocast("cuda", enabled=False):
        zp_f = z_pred.float()
        l_mse = F.mse_loss(zp_f, zn_f)
        l_cos = (1.0 - F.cosine_similarity(zp_f, zn_f, dim=-1)).mean()
        l_dt = F.smooth_l1_loss(zp_f[:, 1:] - zp_f[:, :-1], zn_f[:, 1:] - zn_f[:, :-1])
        l_std = F.smooth_l1_loss(zp_f.std(dim=(0, 1, 2)), zn_f.std(dim=(0, 1, 2)))
        l_tok = l_mse + 0.5 * l_cos + 1.0 * l_dt + 0.2 * l_std

        st_off = pol.off_policy(zp_f)
        st_pxy = parse_plan_xy(st_off["plan"])[:, :15]
        st_pvel = parse_plan_vel(st_off["plan"])[:, :10, 0].clamp(-5.0, 45.0)
        st_lead = parse_lead_mu(st_off["lead"])[:, 0, :4, :3].clamp(-50.0, 120.0)
        l_plan = F.smooth_l1_loss(st_pxy, tch_pxy) / 5.0
        l_ego_v = F.smooth_l1_loss(st_pvel, tch_pvel) / 3.0
        rel_v_err = F.smooth_l1_loss(st_lead[:, 0, 2] - st_pvel[:, 0], tch_lead[:, 0, 2] - tch_pvel[:, 0], reduction="none") / 3.0
        l_rel_v = (rel_v_err * has_lead).sum() / has_lead.sum().clamp(min=1.0)
        lead_reg = (F.smooth_l1_loss(st_lead, tch_lead, reduction="none").mean(dim=(1, 2)) / 10.0 * has_lead).sum() / has_lead.sum().clamp(min=1.0)
        l_lead = lead_reg + 0.5 * F.binary_cross_entropy_with_logits(st_off["lead_prob"], tch_lp)

        if lora_act is not None:
            # Jointly supervise LoRA-adapted action AND keep z_pred anchored to the Springbok manifold!
            la = lora_act[:, :2].float()
            l_act = 2.0 * F.smooth_l1_loss(la[:, 0], tch_act[:, 0]) + 3.0 * F.smooth_l1_loss(la[:, 1], tch_act[:, 1])
            loss = 0.75 * l_tok + 1.5 * l_act + 0.75 * l_plan + 1.0 * (l_ego_v + l_rel_v) + 1.0 * l_lead
            return loss, {"l_tok": float(l_tok.item()), "l_act": float(l_act.item()), "l_plan": float(l_plan.item())}

        if loss_mode == "L_manifold_tube":
            # Policy-Jacobian + Dynamics-Spectrum (dt_ratio -> 1.0) + Hypersphere-Norm (norm_ratio -> 1.0)
            dz_p = zp_f[:, 1:] - zp_f[:, :-1]
            dz_n = zn_f[:, 1:] - zn_f[:, :-1]
            l_dyn_cos = (1.0 - F.cosine_similarity(dz_p, dz_n, dim=-1)).mean()
            l_dyn_mag = F.smooth_l1_loss(dz_p.norm(dim=-1), dz_n.norm(dim=-1)) / 10.0
            l_sphere_mag = F.smooth_l1_loss(zp_f.norm(dim=-1), zn_f.norm(dim=-1)) / 10.0
            st_on = extract_branch_with_intermediates(pol.on_policy, zp_f)
            st_act = st_on["action"][:, :2]
            l_act = 2.0 * F.smooth_l1_loss(st_act[:, 0], tch_act[:, 0]) + 3.0 * F.smooth_l1_loss(st_act[:, 1], tch_act[:, 1])
            l_mid = sum(F.mse_loss(hs, ht) for hs, ht in zip(st_on["layer_outs"], tch_on["layer_outs"])) / float(len(st_on["layer_outs"]))
            loss = (
                0.35 * l_mse
                + 0.75 * l_cos
                + 0.75 * l_sphere_mag
                + 1.0 * l_dt
                + 0.75 * l_dyn_cos
                + 1.0 * l_dyn_mag
                + 2.0 * l_act
                + 1.0 * l_plan
                + 1.0 * (l_ego_v + l_rel_v)
                + 1.0 * l_lead
                + 0.5 * l_mid
            )
            return loss, {
                "l_tok": float(l_tok.item()),
                "l_act": float(l_act.item()),
                "l_dyn_mag": float(l_dyn_mag.item()),
                "l_sphere_mag": float(l_sphere_mag.item()),
            }

        if loss_mode == "L_swft_v2":
            # Newest-frame weighted latent/dynamics alignment + sharp beta=0.1 action loss + intermediate alignment
            wf = _frame_weights(zp_f.device)
            wdf = wf[:, 1:]
            l_mse_w = ((zp_f - zn_f).pow(2) * wf).mean()
            l_cos_w = ((1.0 - F.cosine_similarity(zp_f, zn_f, dim=-1)) * wf.squeeze(-1)).mean()
            dz_p = zp_f[:, 1:] - zp_f[:, :-1]
            dz_n = zn_f[:, 1:] - zn_f[:, :-1]
            l_dt_w = (F.smooth_l1_loss(dz_p, dz_n, reduction="none") * wdf).mean()
            l_dt_cos = ((1.0 - F.cosine_similarity(dz_p, dz_n, dim=-1, eps=1e-6)) * wdf.squeeze(-1)).mean()
            l_dt_mag = (F.smooth_l1_loss(dz_p.norm(dim=-1), dz_n.norm(dim=-1), reduction="none") * wdf.squeeze(-1)).mean() / 10.0
            l_tok_v2 = l_mse_w + 0.5 * l_cos_w + 1.0 * l_dt_w + 0.5 * l_dt_cos + 0.5 * l_dt_mag + 0.2 * l_std
            st_on = extract_branch_with_intermediates(pol.on_policy, zp_f)
            st_act = st_on["action"][:, :2]
            l_act = 4.0 * F.smooth_l1_loss(st_act[:, 0], tch_act[:, 0], beta=0.1) + 2.5 * F.smooth_l1_loss(st_act[:, 1], tch_act[:, 1], beta=0.1)
            l_mid = sum(F.mse_loss(hs, ht) for hs, ht in zip(st_on["layer_outs"], tch_on["layer_outs"])) / float(len(st_on["layer_outs"]))
            loss = 1.0 * l_tok_v2 + 1.5 * l_act + 0.75 * l_plan + 1.0 * (l_ego_v + l_rel_v) + 1.0 * l_lead + 0.5 * l_mid
            return loss, {
                "l_tok": float(l_tok_v2.item()),
                "l_act": float(l_act.item()),
                "l_dt_cos": float(l_dt_cos.item()),
                "l_mid": float(l_mid.item()),
            }

        st_on = extract_branch_with_intermediates(pol.on_policy, zp_f)
        st_act = st_on["action"][:, :2]
        l_act = 2.0 * F.smooth_l1_loss(st_act[:, 0], tch_act[:, 0]) + 3.0 * F.smooth_l1_loss(st_act[:, 1], tch_act[:, 1])
        loss = 1.0 * l_tok + l_act + 0.75 * l_plan + 1.0 * (l_ego_v + l_rel_v) + 1.0 * l_lead
        stats = {"l_tok": float(l_tok.item()), "l_act": float(l_act.item()), "l_plan": float(l_plan.item())}
        if loss_mode == "L_swft_mid":
            l_mid = sum(F.mse_loss(hs, ht) for hs, ht in zip(st_on["layer_outs"], tch_on["layer_outs"])) / float(len(st_on["layer_outs"]))
            loss = loss + 0.5 * l_mid
            stats["l_mid"] = float(l_mid.item())
        return loss, stats


def _compute_flow_manifold_loss(
    pol,
    bridge: FlowManifoldBridge,
    ext_seq: torch.Tensor,
    z_nat: torch.Tensor,
    *,
    freeze_base: bool = False,
    sigma_flow: float = 0.35,
    point_pol=None,
    point_pol_w: float = 0.0,
    point_pol_loss_mode: str = "full",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Bridge-Anchored Conditional Rectified Flow + 1-Step Policy-Consistency + Dynamics/Sphere Loss."""
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        zn_f = z_nat.float()
        tch_on = extract_branch_with_intermediates(pol.on_policy, zn_f)
        tch_act = tch_on["action"][:, :2].float()
        tch_off = pol.off_policy(zn_f)
        tch_pxy = parse_plan_xy(tch_off["plan"])[:, :15].float()
        tch_pvel = parse_plan_vel(tch_off["plan"])[:, :10, 0].clamp(-5.0, 45.0).float()
        tch_lead = parse_lead_mu(tch_off["lead"])[:, 0, :4, :3].clamp(-50.0, 120.0).float()
        tch_lp = torch.sigmoid(tch_off["lead_prob"]).float()
        has_lead = (tch_lp[:, 0] >= 0.5).float()
        zn_std = zn_f.std(dim=(0, 1, 2), keepdim=True).clamp(min=0.1)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        if freeze_base:
            with torch.no_grad():
                z_base, h_cond = bridge.base.map_features_with_cond(ext_seq)
        else:
            z_base, h_cond = bridge.base.map_features_with_cond(ext_seq)

    B = ext_seq.shape[0]
    zb_f = z_base.float()
    # Logit-normal flow time weighting (SD3/Flux): focus capacity in [0.1, 0.9]
    t_flow = torch.sigmoid(torch.randn((B,), device=ext_seq.device)) * 0.96 + 0.02
    # 25% exact deterministic z_0 = z_base so deterministic ODE at test time is strictly in-distribution!
    stoch_mask = (torch.rand((B, 1, 1, 1), device=ext_seq.device) >= 0.25).float()
    z_0 = zb_f + stoch_mask * float(sigma_flow) * zn_std * torch.randn_like(zb_f)
    t4 = t_flow.view(B, 1, 1, 1)
    z_t = (1.0 - t4) * z_0 + t4 * zn_f
    u_target = zn_f - z_0

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        v_pred = bridge.predict_velocity(z_t.to(dtype=torch.bfloat16), t_flow, h_cond)

    with torch.amp.autocast("cuda", enabled=False):
        vp_f = v_pred.float()
        l_vel = F.mse_loss(vp_f, u_target)
        l_vdt = F.smooth_l1_loss(vp_f[:, 1:] - vp_f[:, :-1], u_target[:, 1:] - u_target[:, :-1])

        # 1-step denoised manifold estimate z_1_hat = z_t + (1 - t) * v_pred -> frozen Springbok policy loss!
        z_1_hat = z_t + (1.0 - t4) * vp_f
        st_on = extract_branch_with_intermediates(pol.on_policy, z_1_hat)
        st_act = st_on["action"][:, :2]
        st_off = pol.off_policy(z_1_hat)
        st_pxy = parse_plan_xy(st_off["plan"])[:, :15]
        st_pvel = parse_plan_vel(st_off["plan"])[:, :10, 0].clamp(-5.0, 45.0)
        st_lead = parse_lead_mu(st_off["lead"])[:, 0, :4, :3].clamp(-50.0, 120.0)

        # Weight policy supervision by t_flow (clean gradients on manifold-forming & low-noise steps)
        w_t = t_flow
        l_act_b = 2.0 * F.smooth_l1_loss(st_act[:, 0], tch_act[:, 0], reduction="none") + 3.0 * F.smooth_l1_loss(st_act[:, 1], tch_act[:, 1], reduction="none")
        l_act = (l_act_b * w_t).mean()
        l_plan = (F.smooth_l1_loss(st_pxy, tch_pxy, reduction="none").mean(dim=(1, 2)) / 5.0 * w_t).mean()
        l_ego_v = (F.smooth_l1_loss(st_pvel, tch_pvel, reduction="none").mean(dim=1) / 3.0 * w_t).mean()
        lead_reg = (F.smooth_l1_loss(st_lead, tch_lead, reduction="none").mean(dim=(1, 2)) / 10.0 * has_lead * w_t).sum() / has_lead.sum().clamp(min=1.0)
        l_lead = lead_reg + 0.5 * F.binary_cross_entropy_with_logits(st_off["lead_prob"], tch_lp)

        # Explicit sphere & temporal-delta preservation on z_1_hat
        dz_p = z_1_hat[:, 1:] - z_1_hat[:, :-1]
        dz_n = zn_f[:, 1:] - zn_f[:, :-1]
        l_dyn_mag = F.smooth_l1_loss(dz_p.norm(dim=-1), dz_n.norm(dim=-1)) / 10.0
        l_sphere_mag = F.smooth_l1_loss(z_1_hat.norm(dim=-1), zn_f.norm(dim=-1)) / 10.0

        loss = 1.0 * l_vel + 0.75 * l_vdt + 1.5 * l_act + 0.75 * l_plan + 0.75 * l_ego_v + 0.75 * l_lead + 0.5 * l_dyn_mag + 0.5 * l_sphere_mag
        if point_pol is not None and point_pol_w > 0.0:
            with torch.no_grad():
                pp_t = point_pol(zn_f)
            pp_p = point_pol(z_1_hat)
            loss = loss + float(point_pol_w) * compute_point_policy_loss(pp_p, pp_t, mode=point_pol_loss_mode)
        if not freeze_base:
            loss = loss + 0.35 * F.mse_loss(zb_f, zn_f)
        return loss, {
            "l_vel": float(l_vel.item()),
            "l_act": float(l_act.item()),
            "l_dyn_mag": float(l_dyn_mag.item()),
            "l_sphere_mag": float(l_sphere_mag.item()),
        }


_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def _verify_expected_file_sha256(path: Path, expected_sha: str, label: str) -> str:
    """Hash `path` and fail closed with RuntimeError (never `assert`) if it disagrees with `expected_sha`."""
    if not path.is_file():
        raise RuntimeError(f"Missing required {label}: {path}")
    got = _sha256_file(path)
    want = str(expected_sha or "").strip().lower()
    if want:
        if len(want) != 64 or any(c not in _HEX_CHARS for c in want):
            raise RuntimeError(f"Invalid expected SHA-256 for {label}: {expected_sha!r}")
        if got != want:
            raise RuntimeError(f"SHA-256 mismatch for {label} ({path}): got {got} != expected {want}")
    return got


def _load_expected_input_shas(spec: str) -> dict[str, str] | None:
    """Return None if `--expected-input-shas-json` was omitted; otherwise return validated non-empty `{filename: sha256}`."""
    s = str(spec or "").strip()
    if not s:
        return None
    raw = json.loads(s) if s.startswith("{") else json.loads(Path(s).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not raw:
        raise RuntimeError(f"Expected non-empty dict for --expected-input-shas-json, got {raw!r}")
    out: dict[str, str] = {}
    for k, v in raw.items():
        sv = str(v or "").strip().lower()
        if len(sv) != 64 or any(c not in _HEX_CHARS for c in sv):
            raise RuntimeError(f"Invalid SHA-256 in expected-input-shas-json for {k!r}: {v!r}")
        out[str(k)] = sv
    return out


def _resolve_expected_input_sha(
    expected_map: dict[str, str] | None,
    filename: str,
    explicit_sha: str = "",
) -> str:
    """Resolve required expected SHA-256; fails closed if `expected_map` was supplied but omits `filename`."""
    exp = str(explicit_sha or "").strip().lower()
    if expected_map is not None:
        if filename not in expected_map:
            raise RuntimeError(f"Missing required SHA-256 entry for {filename!r} in --expected-input-shas-json")
        mapped = expected_map[filename]
        if exp and exp != mapped:
            raise RuntimeError(f"Conflicting expected SHA-256 for {filename!r}: explicit={exp} != map={mapped}")
        return mapped
    return exp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--gcs-in-prefix", type=str, default="")
    ap.add_argument("--train-cache", type=str, default="scale198_train_vjepa2_wt_4x8_4f.pt")
    ap.add_argument("--extra-train-chunks", type=str, default="", help="Comma-separated chunk .pt files inside --data-dir to pool into training (e.g. PAI-AV scale1000 chunks)")
    ap.add_argument("--filter-train-scenes-file", type=str, default="", help="Optional newline-delimited exact scene_id manifest; filters train_records and fails closed if any scene is missing")
    ap.add_argument("--expected-train-scenes-sha256", type=str, default="", help="Optional fail-closed SHA-256 assertion on canonical sorted training scene list")
    ap.add_argument("--expected-input-shas-json", type=str, default="", help="Optional JSON file/dict pinning exact SHA-256 per filename (chunks, val bundle, policies, init ckpt)")
    ap.add_argument("--expected-policy-sha256", type=str, default="", help="Optional fail-closed SHA-256 for frozen base policy_pt")
    ap.add_argument("--expected-point-policy-sha256", type=str, default="", help="Optional fail-closed SHA-256 for frozen point_policy_pt")
    ap.add_argument("--expected-init-ckpt-sha256", type=str, default="", help="Optional fail-closed SHA-256 for --init-bridge-ckpt")
    ap.add_argument("--no-nvme-policy-fallback", action="store_true", help="Forbid falling back to /data/springbok when policy files are absent from --data-dir")
    ap.add_argument("--extra-dagger-chunks", type=str, default="", help="Optional comma-separated DAgger recovery chunk .pt files")
    ap.add_argument("--dagger-upsample", type=int, default=4, help="Sampling multiplier for DAgger recovery windows")
    ap.add_argument("--paired-twin-chunks", type=str, default="", help="Optional comma-separated paired Yaw-Twins .pt chunks for differential response supervision")
    ap.add_argument("--paired-sim-pair", type=str, default="", help="Optional kicked.pt:unkicked.pt pair (sliced t<42) for apples-to-apples simulator paired-diff comparator")
    ap.add_argument("--expected-paired-sim-scenes-sha256", type=str, default="", help="Optional fail-closed SHA-256 on canonical sorted paired-sim scene list")
    ap.add_argument("--twin-batch-frac", type=float, default=0.5, help="Fraction of forward windows per step allocated to paired counterfactual windows (exact matched compute)")
    ap.add_argument("--twin-active-oversample", type=float, default=0.75, help="Fraction of paired windows drawn from active perturbation frames")
    ap.add_argument("--diff-act-weight", type=float, default=4.0, help="Weight on paired differential steering response loss (0 disables diff loss for data-only control)")
    ap.add_argument("--diff-z-weight", type=float, default=1.0, help="Weight on paired differential latent alignment loss")
    ap.add_argument("--diff-mid-weight", type=float, default=0.5, help="Weight on paired differential policy-intermediate alignment loss")
    ap.add_argument("--val-bundle", type=str, default="scale198_val_and_3dgs_vjepa2_wt_4x8_4f.pt")
    ap.add_argument("--allow-custom-val", action="store_true", help="Allow disjoint custom val36 (e.g. PAI-AV ModelView) instead of exact VAL_247")
    ap.add_argument("--include-3dgs", action="store_true", help="Also pool the 44 3DGS rollouts (same clean scenes) alongside 198 MP4 rollouts")
    ap.add_argument("--policy-pt", type=str, default="model.swft_policy_torch.pt")
    ap.add_argument("--point-policy-pt", type=str, default="model.springbok_point_policy_torch.pt")
    ap.add_argument("--point-policy-weight", type=float, default=0.0, help="Frozen Springbok point_policy (lane_lines/road_edges/pose/road_transform) loss weight")
    ap.add_argument(
        "--point-policy-mode",
        type=str,
        choices=["full", "geo_only", "summary_only", "random_head"],
        default="full",
        help="Causal isolation mode for point_policy supervision: full (geo+0.3*summary), geo_only (no summary MSE), summary_only (summary MSE only), or random_head (randomly initialized frozen head, geo_only).",
    )
    ap.add_argument("--init-bridge-ckpt", type=str, default="", help="Optional frozen-bridge ckpt to warm-start input_bridge (or .base/.anchor)")
    ap.add_argument("--freeze-base", action="store_true", help="Freeze .base inside FlowManifoldBridge when warm-starting")
    ap.add_argument("--tube-noise-std", type=float, default=0.0, help="Temporally correlated input perturbation std for L_manifold_tube robustness")
    ap.add_argument("--arch", type=str, default="ray_xattn_6m")
    ap.add_argument("--loss-mode", choices=["L_swft", "L_swft_mid", "L_swft_v2", "L_manifold_tube", "L_flow_manifold"], default="L_swft")
    ap.add_argument("--lora-rank", type=int, default=0, help="0 = 100% frozen Springbok; >0 = PolicyLoRAAdapterBridge rank-r")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--run-name", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    set_seed(args.seed)
    device = "cuda"

    if args.gcs_in_prefix:
        _maybe_fetch_gcs(args.gcs_in_prefix, args.data_dir)

    expected_input_shas = _load_expected_input_shas(args.expected_input_shas_json)
    train_p = args.data_dir / args.train_cache
    val_p = args.data_dir / args.val_bundle
    train_sha = _verify_expected_file_sha256(
        train_p, _resolve_expected_input_sha(expected_input_shas, Path(args.train_cache).name), f"train_cache {args.train_cache}"
    )
    val_sha = _verify_expected_file_sha256(
        val_p, _resolve_expected_input_sha(expected_input_shas, Path(args.val_bundle).name), f"val_bundle {args.val_bundle}"
    )

    tr_blob = torch.load(train_p, map_location="cpu", weights_only=False)
    va_blob = torch.load(val_p, map_location="cpu", weights_only=False)
    enc_spec = str(tr_blob["encoder_spec"])
    ext_dim = int(tr_blob["ext_dim"])
    n_ext_tokens = int(tr_blob["n_ext_tokens"])
    ray_coords = tr_blob["ray_coords"]
    n_moving_tr = int(tr_blob.get("n_moving_train_scenes", -1))
    if enc_spec != str(va_blob["encoder_spec"]):
        raise RuntimeError(f"Val encoder_spec mismatch: {va_blob['encoder_spec']!r} != {enc_spec!r}")
    if not np.allclose(np.asarray(ray_coords, dtype=np.float32), np.asarray(va_blob["ray_coords"], dtype=np.float32), atol=1e-5):
        raise RuntimeError("Val ray_coords mismatch vs train cache")

    raw_va36_records = list(va_blob["val36_records"])
    raw_va5_records = list(va_blob["val5_3dgs_records"])
    raw_va36_sids, raw_va5_sids = _validate_raw_val_records(
        raw_va36_records,
        raw_va5_records,
        train_sids=None,
        allow_custom_val=bool(args.allow_custom_val),
    )
    va36_store = _index_scene_records(raw_va36_records)
    va5_store = _index_scene_records(raw_va5_records)
    dropped_va36 = sorted(set(raw_va36_sids) - set(va36_store["scene_ids"]))
    if dropped_va36:
        raise RuntimeError(f"Validation val36 records dropped for T5 < {N_FRAMES + 1}: {len(dropped_va36)} ({dropped_va36[:5]})")
    dropped_va5 = sorted(set(raw_va5_sids) - set(va5_store["scene_ids"]))
    if dropped_va5:
        raise RuntimeError(f"Validation val5 records dropped for T5 < {N_FRAMES + 1}: {len(dropped_va5)} ({dropped_va5[:5]})")

    train_records = list(tr_blob["records"])
    if args.include_3dgs:
        train_records.extend(va_blob["train44_3dgs_records"])
    del tr_blob, va_blob, raw_va36_records, raw_va5_records
    gc.collect()

    extra_chunk_shas: dict[str, str] = {}
    if args.extra_train_chunks:
        n_moving_tr = -1  # PAI chunks do not store ego_speed; do not carry stale 198-scene count!
        for cname in [x.strip() for x in args.extra_train_chunks.split(",") if x.strip()]:
            cp = args.data_dir / cname
            csha = _verify_expected_file_sha256(
                cp, _resolve_expected_input_sha(expected_input_shas, Path(cname).name), f"extra_train_chunk {cname}"
            )
            cb = torch.load(cp, map_location="cpu", weights_only=False)
            if str(cb["encoder_spec"]) != enc_spec:
                raise RuntimeError(f"Encoder mismatch in {cname}: {cb['encoder_spec']!r} != {enc_spec!r}")
            if not np.allclose(np.asarray(cb["ray_coords"], dtype=np.float32), np.asarray(ray_coords, dtype=np.float32), atol=1e-5):
                raise RuntimeError(f"ray_coords mismatch in {cname}")
            extra_chunk_shas[cname] = csha
            train_records.extend(cb["records"])
            del cb

    filter_manifest_sha = ""
    if args.filter_train_scenes_file:
        fmp = Path(args.filter_train_scenes_file)
        if not fmp.is_file():
            fmp = args.data_dir / args.filter_train_scenes_file
        train_records, _ = filter_records_by_scene_manifest(
            train_records,
            fmp,
            expected_sha256=args.expected_train_scenes_sha256.strip(),
        )
        filter_manifest_sha = _sha256_file(fmp)
        n_moving_tr = -1

    dagger_records: list[dict[str, Any]] = []
    if args.extra_dagger_chunks:
        for cname in [x.strip() for x in args.extra_dagger_chunks.split(",") if x.strip()]:
            cp = args.data_dir / cname
            if not cp.is_file():
                raise RuntimeError(f"Missing extra DAgger chunk: {cp}")
            cb = torch.load(cp, map_location="cpu", weights_only=False)
            if str(cb["encoder_spec"]) != enc_spec:
                raise RuntimeError(f"Encoder mismatch in {cname}: {cb['encoder_spec']!r} != {enc_spec!r}")
            if not np.allclose(np.asarray(cb["ray_coords"], dtype=np.float32), np.asarray(ray_coords, dtype=np.float32), atol=1e-5):
                raise RuntimeError(f"ray_coords mismatch in {cname}")
            extra_chunk_shas[cname] = _sha256_file(cp)
            dagger_records.extend(cb["records"])
            del cb

    paired_records: list[dict[str, Any]] = []
    paired_max_t5: int | None = None
    paired_twin_chunk_meta: dict[str, dict[str, Any]] = {}
    paired_sim_scenes_sha = ""
    if args.paired_twin_chunks and args.paired_sim_pair:
        raise RuntimeError("--paired-twin-chunks and --paired-sim-pair are mutually exclusive")
    if args.paired_twin_chunks:
        import re as _re_tw

        twin_names = [x.strip() for x in args.paired_twin_chunks.split(",") if x.strip()]
        if not twin_names:
            raise RuntimeError("--paired-twin-chunks was supplied but resolved to empty list")
        nom_sids_set = {str(r["scene_id"]).strip() for r in train_records}
        seen_chunk_ids: set[int] = set()
        seen_twin_uuids: set[str] = set()
        _PINNED_MV962_SCENE_SHA = "d0bdf152477a302a92a5abeee6cf92e1400787d13582baf6c71ff64e714b1a18"
        _PINNED_MV962_FILE_SHA = "1c7b6a71c0f8e02087cb95001cac904f1f6b4ee678141ff379f86fc6d4050806"
        for cname in twin_names:
            cp = args.data_dir / cname
            csha = _verify_expected_file_sha256(
                cp, _resolve_expected_input_sha(expected_input_shas, Path(cname).name), f"paired_twin_chunk {cname}"
            )
            cb = torch.load(cp, map_location="cpu", weights_only=False)
            if cb.get("schema") != "vision_graft_bench.pai_yaw_twins_chunk.v1":
                raise RuntimeError(f"Unexpected paired twin chunk schema in {cname}: {cb.get('schema')!r}")
            if "chunk_id" not in cb or isinstance(cb.get("chunk_id"), bool):
                raise RuntimeError(f"Paired twin chunk {cname} missing integer chunk_id")
            cid_val = int(cb["chunk_id"])
            m_cid = _re_tw.fullmatch(r"pai_yaw_twins_c(\d{4})\.pt", Path(cname).name)
            if m_cid and cid_val != int(m_cid.group(1)):
                raise RuntimeError(f"Paired twin chunk {cname} chunk_id={cid_val} disagrees with filename chunk {int(m_cid.group(1))}")
            if cid_val in seen_chunk_ids:
                raise RuntimeError(f"Duplicate paired twin chunk_id={cid_val} encountered at {cname}")
            seen_chunk_ids.add(cid_val)
            if str(cb["encoder_spec"]) != enc_spec:
                raise RuntimeError(f"Encoder mismatch in paired chunk {cname}: {cb['encoder_spec']!r} != {enc_spec!r}")
            if not np.allclose(np.asarray(cb["ray_coords"], dtype=np.float32), np.asarray(ray_coords, dtype=np.float32), atol=1e-5):
                raise RuntimeError(f"ray_coords mismatch in paired chunk {cname}")
            max_lat_c = float(cb.get("max_lat_m", -1.0))
            max_yaw_c = float(cb.get("max_yaw_deg", 999.0))
            if abs(max_lat_c) > 1e-6:
                raise RuntimeError(f"Paired twin chunk {cname} has non-zero max_lat_m={max_lat_c} (pure-yaw requires 0.0)")
            if max_yaw_c <= 0.0 or max_yaw_c > 5.0 + 1e-6:
                raise RuntimeError(f"Paired twin chunk {cname} has out-of-bound max_yaw_deg={max_yaw_c} (expected in (0, 5.0])")
            n_ev_c = int(cb.get("n_events", -1))
            if n_ev_c != 2:
                raise RuntimeError(f"Paired twin chunk {cname} has unexpected n_events={n_ev_c} (expected 2)")
            if "seed" not in cb or isinstance(cb.get("seed"), bool) or int(cb["seed"]) != 20261222:
                raise RuntimeError(f"Paired twin chunk {cname} has unexpected extraction seed={cb.get('seed')!r} (expected 20261222)")
            if "min_speed_mps" in cb and float(cb["min_speed_mps"]) < 3.0 - 1e-6:
                raise RuntimeError(f"Paired twin chunk {cname} has min_speed_mps={cb['min_speed_mps']} < 3.0")
            if args.expected_train_scenes_sha256.strip() == _PINNED_MV962_SCENE_SHA:
                if str(cb.get("filter_scenes_sha256", "")) != _PINNED_MV962_FILE_SHA:
                    raise RuntimeError(
                        f"Paired twin chunk {cname} filter_scenes_sha256={cb.get('filter_scenes_sha256')!r} != {_PINNED_MV962_FILE_SHA!r}"
                    )
            recs_c = list(cb.get("records", []))
            if not recs_c:
                raise RuntimeError(f"Paired twin chunk {cname} contains zero records")
            sids_c = [str(r["scene_id"]).strip() for r in recs_c]
            if len(set(sids_c)) != len(sids_c):
                raise RuntimeError(f"Paired twin chunk {cname} contains duplicate scene_ids")
            got_c_sha = scene_list_sha256(sids_c)
            if str(cb.get("scenes_sha256", "")) != got_c_sha:
                raise RuntimeError(f"Paired twin chunk {cname} scenes_sha256 mismatch: {cb.get('scenes_sha256')!r} != {got_c_sha!r}")
            chunk_active_frames = 0
            for rec in recs_c:
                ruuid = str(rec["scene_id"]).strip().removeprefix("pai-").removeprefix("clipgt-")
                if ruuid in seen_twin_uuids:
                    raise RuntimeError(f"Cross-chunk duplicate twin UUID {ruuid!r} in {cname}")
                seen_twin_uuids.add(ruuid)
                if "yaw_5hz" not in rec or "lat_5hz" not in rec or "ego_v_mean" not in rec:
                    raise RuntimeError(f"Twin record {rec.get('scene_id')} in {cname} missing required yaw_5hz/lat_5hz/ego_v_mean")
                yv = rec["yaw_5hz"].float()
                lv = rec["lat_5hz"].float()
                if not (torch.isfinite(yv).all() and torch.isfinite(lv).all()):
                    raise RuntimeError(f"Twin record {rec['scene_id']} in {cname} has non-finite yaw_5hz or lat_5hz")
                y_max = float(yv.abs().max().item())
                l_max = float(lv.abs().max().item())
                if y_max > max_yaw_c + 1e-4:
                    raise RuntimeError(f"Twin record {rec['scene_id']} in {cname} exceeds max_yaw_deg={max_yaw_c}: {y_max:.4f}")
                if l_max > 1e-5:
                    raise RuntimeError(f"Twin record {rec['scene_id']} in {cname} has non-zero lat_5hz={l_max:.6f}")
                ego_v = float(rec["ego_v_mean"])
                if not np.isfinite(ego_v) or ego_v < 3.0 - 1e-6:
                    raise RuntimeError(f"Twin record {rec['scene_id']} in {cname} violates min_speed>=3.0: ego_v_mean={ego_v}")
                chunk_active_frames += int((yv.abs() > 0.25).sum().item())
            if chunk_active_frames <= 0:
                raise RuntimeError(f"Paired twin chunk {cname} contains zero active perturbation frames (|yaw|>0.25 deg)")
            if args.expected_train_scenes_sha256.strip():
                extra_sids = sorted(set(sids_c) - nom_sids_set)
                if extra_sids:
                    raise RuntimeError(
                        f"Paired twin chunk {cname} introduces {len(extra_sids)} scene(s) outside nominal training set: {extra_sids[:5]}"
                    )
            extra_chunk_shas[cname] = csha
            paired_twin_chunk_meta[cname] = {
                "chunk_id": cid_val,
                "n_scenes": len(recs_c),
                "scenes_sha256": got_c_sha,
                "max_yaw_deg": max_yaw_c,
                "max_lat_m": max_lat_c,
                "n_events": n_ev_c,
                "seed": int(cb["seed"]),
                "active_frames": chunk_active_frames,
            }
            paired_records.extend(recs_c)
            del cb
    if args.paired_sim_pair:
        if ":" not in args.paired_sim_pair:
            raise RuntimeError(f"--paired-sim-pair expects kicked.pt:unkicked.pt, got {args.paired_sim_pair!r}")
        k_fn, u_fn = [x.strip() for x in args.paired_sim_pair.split(":", 1)]
        kp, up = args.data_dir / k_fn, args.data_dir / u_fn
        extra_chunk_shas[k_fn] = _verify_expected_file_sha256(
            kp, _resolve_expected_input_sha(expected_input_shas, Path(k_fn).name), f"paired_sim_kicked {k_fn}"
        )
        extra_chunk_shas[u_fn] = _verify_expected_file_sha256(
            up, _resolve_expected_input_sha(expected_input_shas, Path(u_fn).name), f"paired_sim_unkicked {u_fn}"
        )
        kb = torch.load(kp, map_location="cpu", weights_only=False)
        ub = torch.load(up, map_location="cpu", weights_only=False)
        if str(kb["encoder_spec"]) != enc_spec or str(ub["encoder_spec"]) != enc_spec:
            raise RuntimeError("Encoder mismatch in --paired-sim-pair")
        by_k = {str(r["scene_id"]): r for r in kb["records"]}
        by_u = {str(r["scene_id"]): r for r in ub["records"]}
        if len(by_k) != len(kb["records"]) or len(by_u) != len(ub["records"]):
            raise RuntimeError("Duplicate scene_ids in --paired-sim-pair")
        if set(by_k.keys()) != set(by_u.keys()):
            raise RuntimeError(
                f"Mismatched scene sets in --paired-sim-pair (silent intersection forbidden): "
                f"only_k={sorted(set(by_k) - set(by_u))[:5]} only_u={sorted(set(by_u) - set(by_k))[:5]}"
            )
        common_sim = sorted(by_k.keys())
        if not common_sim:
            raise RuntimeError("No scenes in --paired-sim-pair")
        paired_sim_scenes_sha = scene_list_sha256(common_sim)
        want_sim_sha = args.expected_paired_sim_scenes_sha256.strip()
        if not want_sim_sha and ("mv_dagger44_" in Path(k_fn).name or "mv_dagger44_" in Path(u_fn).name):
            want_sim_sha = "2407eea888f77a07b2947fa01a7f277747588f100da3cf7680a678f70a4ceceb"
        if want_sim_sha and paired_sim_scenes_sha != want_sim_sha:
            raise RuntimeError(
                f"Paired sim pair canonical scene-list SHA mismatch: got {paired_sim_scenes_sha} (n={len(common_sim)}) != expected {want_sim_sha}"
            )
        paired_max_t5 = 42  # Strictly before kick2's second disturbance at 5 Hz tick 43!
        for sid in common_sim:
            rk, ru = by_k[sid], by_u[sid]
            paired_records.append(
                {
                    "scene_id": sid,
                    "tag": "paired_sim_kicked",
                    "ext_clean_5hz": ru["ext_5hz"][:42],
                    "z_nat_clean_5hz": ru["z_nat_5hz"][:42],
                    "onnx_act_clean_5hz": ru["onnx_act_5hz"][:42],
                    "ext_twin_5hz": rk["ext_5hz"][:42],
                    "z_nat_twin_5hz": rk["z_nat_5hz"][:42],
                    "onnx_act_twin_5hz": rk["onnx_act_5hz"][:42],
                }
            )
        del kb, ub

    # Fail-closed split-guard checks on EVERY training, DAgger, and paired record (explicit RuntimeError, never `assert`!)
    all_recs_for_guard = train_records + dagger_records + paired_records
    raw_sids = [str(r["scene_id"]) for r in all_recs_for_guard]
    tr_sids = assert_clean_training_scenes(raw_sids, label=f"scaled_{args.run_name}")
    if args.expected_train_scenes_sha256.strip():
        got_tr_sha = scene_list_sha256(tr_sids)
        if got_tr_sha != args.expected_train_scenes_sha256.strip():
            raise RuntimeError(
                f"Training scenes SHA mismatch: got {got_tr_sha}, expected {args.expected_train_scenes_sha256.strip()}"
            )
    from experiments.vision_bridge_bench.split_guard import load_all_forbidden_training_ids
    iv5 = set(INTERNAL_VAL_5_SCENES)
    v247 = set(VAL_247_SCENES)
    forb_uuids = {s.removeprefix("clipgt-") for s in (set(load_all_forbidden_training_ids()) | iv5 | v247)}
    tr_uuids = {s.removeprefix("clipgt-").removeprefix("pai-") for s in tr_sids}
    if not tr_uuids.isdisjoint(forb_uuids):
        raise RuntimeError(f"UUID-level split guard violation: {sorted(tr_uuids & forb_uuids)[:5]}")
    if not set(tr_sids).isdisjoint(iv5):
        raise RuntimeError("Training overlapped INTERNAL_VAL_5!")
    if not set(tr_sids).isdisjoint(v247):
        raise RuntimeError("Training overlapped VAL_247!")
    if not args.include_3dgs and not dagger_records:
        raw_uuids = [str(r["scene_id"]).removeprefix("clipgt-").removeprefix("pai-") for r in train_records]
        if len(set(raw_uuids)) != len(raw_uuids):
            raise RuntimeError(
                f"Duplicate physical UUID across clipgt-/pai- training prefixes: {len(raw_uuids) - len(set(raw_uuids))}"
            )

    # Also verify train-vs-val disjointness BEFORE computing any baseline or indexing
    _validate_raw_val_records(
        [{"scene_id": s} for s in raw_va36_sids],
        [{"scene_id": s} for s in raw_va5_sids],
        train_sids=tr_sids,
        allow_custom_val=bool(args.allow_custom_val),
    )

    tr_store = _index_scene_records(train_records)
    dg_store = _index_scene_records(dagger_records) if dagger_records else None
    pair_store = _index_paired_twin_records(paired_records, max_t5=paired_max_t5) if paired_records else None

    # Fail closed if _index_scene_records silently dropped any short training/DAgger scene (Blocker 1)
    raw_train_sids = sorted({str(r["scene_id"]).strip() for r in train_records})
    indexed_train_sids = sorted(set(tr_store["scene_ids"]))
    dropped_train = sorted(set(raw_train_sids) - set(indexed_train_sids))
    if dropped_train:
        raise RuntimeError(
            f"Training records dropped for T5 < {N_FRAMES + 1}: {len(dropped_train)} scenes ({dropped_train[:5]})"
        )
    if dg_store is not None:
        raw_dg_sids = sorted({str(r["scene_id"]).strip() for r in dagger_records})
        indexed_dg_sids = sorted(set(dg_store["scene_ids"]))
        dropped_dg = sorted(set(raw_dg_sids) - set(indexed_dg_sids))
        if dropped_dg:
            raise RuntimeError(
                f"DAgger records dropped for T5 < {N_FRAMES + 1}: {len(dropped_dg)} scenes ({dropped_dg[:5]})"
            )
        tr_sids = sorted(set(indexed_train_sids) | set(indexed_dg_sids))
    else:
        tr_sids = indexed_train_sids
    if pair_store is not None:
        raw_pr_sids = sorted({str(r["scene_id"]).strip() for r in paired_records})
        idx_pr_sids = sorted(set(pair_store["scene_ids"]))
        dropped_pr = sorted(set(raw_pr_sids) - set(idx_pr_sids))
        if dropped_pr:
            raise RuntimeError(f"Paired records dropped for T5 < {N_FRAMES + 1}: {len(dropped_pr)} ({dropped_pr[:5]})")
        tr_sids = sorted(set(tr_sids) | set(idx_pr_sids))

    if args.expected_train_scenes_sha256.strip():
        got_indexed_sha = scene_list_sha256(tr_sids)
        if got_indexed_sha != args.expected_train_scenes_sha256.strip():
            raise RuntimeError(
                f"Indexed training scenes SHA mismatch: got {got_indexed_sha}, expected {args.expected_train_scenes_sha256.strip()}"
            )
    has_tr_spd = any(s is not None for s in tr_store["spd_list"])
    has_va_spd = any(s is not None for s in va36_store["spd_list"])
    ego_kin_val36 = _compute_ego_kinematics_baseline(tr_store, va36_store)
    ego_kin_val36["has_train_ego_speed"] = bool(has_tr_spd)
    ego_kin_val36["has_val_ego_speed"] = bool(has_va_spd)
    del train_records, dagger_records, paired_records, all_recs_for_guard
    gc.collect()

    dg_msg = f" + {dg_store['n_windows']} dagger x{args.dagger_upsample}" if dg_store else ""
    pr_msg = f" + {pair_store['n_windows']} paired ({pair_store['n_active_windows']} active)" if pair_store else ""
    print(
        f"[{args.run_name}] enc={enc_spec} arch={args.arch} loss={args.loss_mode} lora={args.lora_rank} "
        f"3dgs={args.include_3dgs} train_scenes={len(tr_sids)} ({tr_store['n_windows']} wins{dg_msg}{pr_msg}) "
        f"val36={va36_store['n_windows']} val5_3dgs={va5_store['n_windows']} | "
        f"ego_kin_val36 lat={ego_kin_val36['lat_r2']:+.4f} lon={ego_kin_val36['lon_r2']:+.4f}",
        flush=True,
    )

    want_pol_sha = _resolve_expected_input_sha(expected_input_shas, Path(args.policy_pt).name, args.expected_policy_sha256)
    pol_p = args.data_dir / args.policy_pt
    if not pol_p.is_file():
        if args.no_nvme_policy_fallback or want_pol_sha:
            raise RuntimeError(f"Missing verified policy_pt in --data-dir (fallback disabled): {pol_p}")
        pol_p = Path("/data/springbok/model.swft_policy_torch.pt")
    pol_sha = _verify_expected_file_sha256(pol_p, want_pol_sha, f"policy_pt {pol_p.name}")
    pol = load_fairy_tale_policy_torch(pol_p, device=device).eval()
    for p in pol.parameters():
        p.requires_grad = False

    point_pol = None
    ppp: Path | None = None
    pp_sha = ""
    pp_loss_mode = "geo_only" if args.point_policy_mode == "random_head" else args.point_policy_mode
    if args.point_policy_weight > 0.0:
        if args.point_policy_mode == "random_head":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(9999)
                point_pol = SpringbokPointPolicyTorch().to(device).eval()
            for p in point_pol.parameters():
                p.requires_grad = False
            print(f"[{args.run_name}] Initialized random frozen SpringbokPointPolicyTorch (seed=9999, w={args.point_policy_weight:.2f}, mode=random_head)", flush=True)
        else:
            want_pp_sha = _resolve_expected_input_sha(expected_input_shas, Path(args.point_policy_pt).name, args.expected_point_policy_sha256)
            ppp = args.data_dir / args.point_policy_pt
            if not ppp.is_file():
                if args.no_nvme_policy_fallback or want_pp_sha:
                    raise RuntimeError(f"Missing verified point_policy_pt in --data-dir (fallback disabled): {ppp}")
                ppp = Path("/data/springbok/model.springbok_point_policy_torch.pt")
            pp_sha = _verify_expected_file_sha256(ppp, want_pp_sha, f"point_policy_pt {ppp.name}")
            point_pol = load_springbok_point_policy_torch(ppp, device=device).eval()
            for p in point_pol.parameters():
                p.requires_grad = False
            print(f"[{args.run_name}] Loaded frozen SpringbokPointPolicyTorch (w={args.point_policy_weight:.2f}, mode={args.point_policy_mode}) from {ppp} sha256={pp_sha[:16]}", flush=True)

    input_bridge = build_homotopy_bridge(args.arch, ext_dim, ray_coords).to(device)
    assert_no_batchnorm(input_bridge)

    init_ckpt_sha = ""
    if args.init_bridge_ckpt:
        icp = Path(args.init_bridge_ckpt)
        if not icp.is_file():
            icp = args.data_dir / args.init_bridge_ckpt
        want_init_sha = _resolve_expected_input_sha(expected_input_shas, icp.name, args.expected_init_ckpt_sha256)
        init_ckpt_sha = _verify_expected_file_sha256(icp, want_init_sha, f"init_bridge_ckpt {icp.name}")
        ic = torch.load(icp, map_location="cpu", weights_only=False)
        if str(ic["encoder_spec"]) != enc_spec:
            raise RuntimeError(f"init_bridge_ckpt encoder_spec {ic['encoder_spec']!r} != {enc_spec!r}")
        if str(ic["arch"]) == args.arch:
            input_bridge.load_state_dict(ic["bridge_state_dict"], strict=True)
        elif isinstance(input_bridge, FlowManifoldBridge) and str(ic["arch"]) == "ray_xattn_6m":
            input_bridge.base.load_state_dict(ic["bridge_state_dict"], strict=True)
        elif isinstance(input_bridge, ResidualDynamicsBridge) and str(ic["arch"]) == "ray_xattn_6m":
            input_bridge.anchor.load_state_dict(ic["bridge_state_dict"], strict=True)
        else:
            raise RuntimeError(f"Incompatible init arch={ic['arch']!r} for target arch={args.arch!r}")
        print(f"[{args.run_name}] Warm-started from {icp} (init_arch={ic['arch']}) sha256={init_ckpt_sha[:16]}", flush=True)

    if args.freeze_base and isinstance(input_bridge, FlowManifoldBridge):
        for p in input_bridge.base.parameters():
            p.requires_grad = False
        print(f"[{args.run_name}] Frozen FlowManifoldBridge.base (training flow velocity field only)", flush=True)

    lora_model: PolicyLoRAAdapterBridge | None = None
    if args.lora_rank > 0:
        lora_model = PolicyLoRAAdapterBridge(pol.on_policy, input_bridge, rank=args.lora_rank).to(device)
        assert_no_batchnorm(lora_model)
        trainable_params = [p for p in lora_model.parameters() if p.requires_grad]
    else:
        trainable_params = [p for p in input_bridge.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    def _eval_store(st: dict[str, Any]) -> dict[str, float]:
        if lora_model is not None:
            lora_model.eval()
        else:
            input_bridge.eval()
        preds, tch_acts, onnx_acts, cos_l, nr_l, dtr_l = [], [], [], [], [], []
        N = st["n_windows"]
        with torch.inference_mode():
            for i in range(0, N, 64):
                idxs = list(range(i, min(N, i + 64)))
                ex, zn, oa = _gather_batch(st, idxs, device)
                if lora_model is not None:
                    out = lora_model(ex)
                    zp = out["mapped_feat"]
                    act_p = out["action"][:, :2]
                else:
                    zp = input_bridge.map_features(ex)
                    act_p = pol.on_policy(zp)["action"][:, :2]
                act_t = pol.on_policy(zn)["action"][:, :2]
                preds.append(act_p.float().cpu().numpy())
                tch_acts.append(act_t.float().cpu().numpy())
                onnx_acts.append(oa.numpy())
                cos_l.append(float(F.cosine_similarity(zp, zn, dim=-1).mean().item()))
                nr_l.append(float((zp[:, -1].norm(dim=-1).mean() / zn[:, -1].norm(dim=-1).mean().clamp(min=1e-6)).item()))
                dtr_l.append(float(((zp[:, -1] - zp[:, -2]).norm(dim=-1).mean() / (zn[:, -1] - zn[:, -2]).norm(dim=-1).mean().clamp(min=1e-6)).item()))
        pr = np.concatenate(preds, axis=0)
        ta = np.concatenate(tch_acts, axis=0)
        oa_all = np.concatenate(onnx_acts, axis=0)
        lat_t, lon_t = _r2(pr[:, 0], ta[:, 0]), _r2(pr[:, 1], ta[:, 1])
        lat_o, lon_o = _r2(pr[:, 0], oa_all[:, 0]), _r2(pr[:, 1], oa_all[:, 1])
        return {
            "lat_r2": lat_t,
            "lon_r2": lon_t,
            "mean_r2": 0.5 * (lat_t + lon_t),
            "onnx_lat_r2": lat_o,
            "onnx_lon_r2": lon_o,
            "torch_vs_onnx_lat_mae": float(np.mean(np.abs(ta[:, 0] - oa_all[:, 0]))),
            "torch_vs_onnx_lon_mae": float(np.mean(np.abs(ta[:, 1] - oa_all[:, 1]))),
            "lat_mae": float(np.mean(np.abs(pr[:, 0] - ta[:, 0]))),
            "lon_mae": float(np.mean(np.abs(pr[:, 1] - ta[:, 1]))),
            "cos_mean": float(np.mean(cos_l)),
            "norm_ratio": float(np.mean(nr_l)),
            "dt_ratio": float(np.mean(dtr_l)),
        }

    def _pack_trainable_sd() -> dict[str, torch.Tensor]:
        if lora_model is not None:
            return {k: v.detach().cpu().clone() for k, v in lora_model.state_dict().items() if not k.startswith("base_on_policy.")}
        return {k: v.detach().cpu().clone() for k, v in input_bridge.state_dict().items()}

    N_tr = tr_store["n_windows"]
    N_dg = dg_store["n_windows"] if dg_store is not None else 0
    best_r2 = -1e9
    best_step = 0
    best_sd = None
    best_val36: dict[str, float] = {}
    best_val5: dict[str, float] = {}
    history = []

    # Dedicated CPU sampling generator + post-init reseed so optional auxiliary models
    # (e.g. frozen SpringbokPointPolicyTorch) NEVER shift training minibatch draws (Gate 3 Blocker 1).
    sample_rng = torch.Generator(device="cpu").manual_seed(int(args.seed))
    set_seed(args.seed)

    for step in range(1, args.steps + 1):
        if lora_model is not None:
            lora_model.train()
        else:
            input_bridge.train()
            if args.freeze_base and isinstance(input_bridge, FlowManifoldBridge):
                input_bridge.base.eval()
        if pair_store is not None and lora_model is None and args.loss_mode != "L_flow_manifold":
            # Exact compute-matched split: n_nom nominal + 2*n_pair (clean + twin) == batch_size bridge forwards!
            n_pair = max(1, min(args.batch_size // 2, int(round((args.batch_size * float(args.twin_batch_frac)) / 2.0))))
            n_nom = max(0, args.batch_size - 2 * n_pair)
            p_idxs = _sample_paired_indices(pair_store, n_pair, float(args.twin_active_oversample), sample_rng)
            ec, nc, et, nt = _gather_paired_batch(pair_store, p_idxs, device)
            if n_nom > 0:
                nom_idxs = torch.randint(0, N_tr, (n_nom,), generator=sample_rng).tolist()
                ex_nom, zn_nom, _ = _gather_batch(tr_store, nom_idxs, device)
                ex_cat = torch.cat([ex_nom, ec, et], dim=0)
                zn_cat = torch.cat([zn_nom, nc, nt], dim=0)
            else:
                ex_cat = torch.cat([ec, et], dim=0)
                zn_cat = torch.cat([nc, nt], dim=0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                zp_cat = input_bridge.map_features(ex_cat)
            loss_base, stats = _compute_loss(args.loss_mode, pol, zp_cat, zn_cat)
            loss = loss_base
            if args.diff_act_weight > 0.0 or args.diff_z_weight > 0.0 or args.diff_mid_weight > 0.0:
                zp_c = zp_cat[n_nom : n_nom + n_pair]
                zp_t = zp_cat[n_nom + n_pair :]
                loss_diff, dstats = _compute_paired_diff_loss(
                    pol,
                    zp_c,
                    nc,
                    zp_t,
                    nt,
                    diff_act_w=float(args.diff_act_weight),
                    diff_z_w=float(args.diff_z_weight),
                    diff_mid_w=float(args.diff_mid_weight),
                )
                loss = loss + loss_diff
                stats.update(dstats)
            if point_pol is not None:
                with torch.amp.autocast("cuda", enabled=False):
                    with torch.no_grad():
                        pp_t = point_pol(zn_cat.float())
                    pp_p = point_pol(zp_cat.float())
                    loss = loss + float(args.point_policy_weight) * compute_point_policy_loss(pp_p, pp_t, mode=pp_loss_mode)
        else:
            if dg_store is not None and N_dg > 0:
                # Explicit DAgger fraction: upsample DAgger windows smoothly into every batch
                p_dg = min(0.45, (N_dg * max(1, args.dagger_upsample)) / float(N_tr + N_dg * max(1, args.dagger_upsample)))
                n_dg_b = max(1, int(round(args.batch_size * p_dg)))
                n_tr_b = args.batch_size - n_dg_b
                ex1, zn1, _ = _gather_batch(tr_store, torch.randint(0, N_tr, (n_tr_b,), generator=sample_rng).tolist(), device)
                ex2, zn2, _ = _gather_batch(dg_store, torch.randint(0, N_dg, (n_dg_b,), generator=sample_rng).tolist(), device)
                ex = torch.cat([ex1, ex2], dim=0)
                zn = torch.cat([zn1, zn2], dim=0)
            else:
                idxs = torch.randint(0, N_tr, (args.batch_size,), generator=sample_rng).tolist()
                ex, zn, _ = _gather_batch(tr_store, idxs, device)

            if args.loss_mode == "L_flow_manifold":
                if not isinstance(input_bridge, FlowManifoldBridge):
                    raise RuntimeError("L_flow_manifold requires arch=flow_manifold_6m")
                loss, stats = _compute_flow_manifold_loss(
                    pol,
                    input_bridge,
                    ex,
                    zn,
                    freeze_base=args.freeze_base,
                    point_pol=point_pol,
                    point_pol_w=args.point_policy_weight,
                    point_pol_loss_mode=pp_loss_mode,
                )
            elif lora_model is not None:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = lora_model(ex)
                loss, stats = _compute_loss(args.loss_mode, pol, out["mapped_feat"], zn, lora_act=out["action"])
                if point_pol is not None:
                    with torch.amp.autocast("cuda", enabled=False):
                        with torch.no_grad():
                            pp_t = point_pol(zn.float())
                        pp_p = point_pol(out["mapped_feat"].float())
                        loss = loss + float(args.point_policy_weight) * compute_point_policy_loss(pp_p, pp_t, mode=pp_loss_mode)
            else:
                ex_in = ex
                if args.tube_noise_std > 0.0 and (step % 2 == 0):
                    # Temporally correlated visual drift perturbation (simulating closed-loop shift!)
                    eps_seq = torch.randn((ex.shape[0], 1, ex.shape[2], ex.shape[3]), device=ex.device)
                    ramp = torch.linspace(0.4, 1.0, N_FRAMES, device=ex.device).view(1, N_FRAMES, 1, 1)
                    ex_in = ex + float(args.tube_noise_std) * ex.std(dim=(0, 1, 2), keepdim=True).clamp(min=0.1) * eps_seq * ramp
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    zp = input_bridge.map_features(ex_in)
                loss, stats = _compute_loss(args.loss_mode, pol, zp, zn)
                if point_pol is not None:
                    with torch.amp.autocast("cuda", enabled=False):
                        with torch.no_grad():
                            pp_t = point_pol(zn.float())
                        pp_p = point_pol(zp.float())
                        loss = loss + float(args.point_policy_weight) * compute_point_policy_loss(pp_p, pp_t, mode=pp_loss_mode)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
        opt.step()
        sched.step()

        if step % 1000 == 0 or step == args.steps:
            ev36 = _eval_store(va36_store)
            ev5 = _eval_store(va5_store)
            history.append({"step": step, "loss": float(loss.item()), "val36": ev36, "val5_3dgs": ev5})
            print(
                f"  step={step:4d}/{args.steps} loss={loss.item():.4f} | "
                f"val36 lat={ev36['lat_r2']:+.4f} lon={ev36['lon_r2']:+.4f} c={ev36['cos_mean']:.3f} nr={ev36['norm_ratio']:.2f} dt={ev36['dt_ratio']:.2f} | "
                f"val5 lat={ev5['lat_r2']:+.4f} lon={ev5['lon_r2']:+.4f} c={ev5['cos_mean']:.3f} dt={ev5['dt_ratio']:.2f}",
                flush=True,
            )
            if ev36["mean_r2"] > best_r2:
                best_r2 = ev36["mean_r2"]
                best_step = int(step)
                best_val36 = ev36
                best_val5 = ev5
                best_sd = _pack_trainable_sd()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.run_name}_scenes.txt").write_text("\n".join(tr_sids) + "\n")
    common = {
        "replaces_native": True,
        "run_name": args.run_name,
        "encoder_spec": enc_spec,
        "arch": args.arch,
        "loss_mode": args.loss_mode,
        "lora_rank": int(args.lora_rank),
        "include_3dgs": bool(args.include_3dgs),
        "ext_dim": ext_dim,
        "n_ext_tokens": n_ext_tokens,
        "ray_coords": ray_coords,
        "seed": int(args.seed),
        "steps": int(args.steps),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "n_train_scenes": len(tr_sids),
        "n_indexed_train_scenes": len(indexed_train_sids),
        "n_train_windows": N_tr,
        "train_scenes_sha256": scene_list_sha256(tr_sids),
        "train_cache_sha256": train_sha,
        "extra_train_chunks_sha256": extra_chunk_shas,
        "val_bundle_sha256": val_sha,
        "init_ckpt": args.init_bridge_ckpt,
        "init_ckpt_sha256": init_ckpt_sha,
        "policy_pt": str(args.policy_pt),
        "policy_pt_sha256": pol_sha,
        "point_policy_weight": float(args.point_policy_weight),
        "point_policy_mode": str(args.point_policy_mode) if point_pol is not None else "none",
        "point_policy_pt": str(args.point_policy_pt) if ppp is not None else ("random_head_seed9999" if point_pol is not None else ""),
        "point_policy_sha256": pp_sha,
        "freeze_base": bool(args.freeze_base),
        "tube_noise_std": float(args.tube_noise_std),
        "dagger_upsample": int(args.dagger_upsample),
        "extra_dagger_chunks": args.extra_dagger_chunks,
        "paired_twin_chunks": args.paired_twin_chunks,
        "paired_twin_chunk_meta": paired_twin_chunk_meta,
        "paired_sim_pair": args.paired_sim_pair,
        "paired_sim_scenes_sha256": paired_sim_scenes_sha,
        "twin_batch_frac": float(args.twin_batch_frac) if pair_store is not None else 0.0,
        "twin_active_oversample": float(args.twin_active_oversample) if pair_store is not None else 0.0,
        "diff_act_weight": float(args.diff_act_weight) if pair_store is not None else 0.0,
        "diff_z_weight": float(args.diff_z_weight) if pair_store is not None else 0.0,
        "diff_mid_weight": float(args.diff_mid_weight) if pair_store is not None else 0.0,
        "allow_custom_val": bool(args.allow_custom_val),
        "filter_train_scenes_file": args.filter_train_scenes_file,
        "filter_train_scenes_sha256": filter_manifest_sha,
        "expected_train_scenes_sha256": args.expected_train_scenes_sha256.strip(),
        "code_sha256": _compute_code_sha256(),
    }
    sd_key = "trainable_state_dict" if lora_model is not None else "bridge_state_dict"

    ckpt_best = dict(common)
    ckpt_best["checkpoint_kind"] = "best"
    ckpt_best["saved_step"] = int(best_step if best_sd is not None else args.steps)
    ckpt_best[sd_key] = best_sd if best_sd is not None else _pack_trainable_sd()
    ckpt_best_p = args.out_dir / f"{args.run_name}_best.pt"
    torch.save(ckpt_best, ckpt_best_p)

    ckpt_final = dict(common)
    ckpt_final["checkpoint_kind"] = "final"
    ckpt_final["saved_step"] = int(args.steps)
    ckpt_final[sd_key] = _pack_trainable_sd()
    ckpt_final_p = args.out_dir / f"{args.run_name}_final.pt"
    torch.save(ckpt_final, ckpt_final_p)

    rep = {
        **{k: v for k, v in common.items() if k != "ray_coords"},
        "ray_coords_shape": list(np.asarray(common["ray_coords"]).shape),
        "n_trainable_params": int(n_trainable),
        "n_moving_train_scenes": n_moving_tr,
        "ego_kin_val36": ego_kin_val36,
        "best_val36": best_val36,
        "best_val5_3dgs": best_val5,
        "final_val36": history[-1]["val36"] if history else {},
        "final_val5_3dgs": history[-1]["val5_3dgs"] if history else {},
        "ckpt_best_sha256": _sha256_file(ckpt_best_p),
        "ckpt_final_sha256": _sha256_file(ckpt_final_p),
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
    }
    (args.out_dir / f"{args.run_name}.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[{args.run_name}] DONE in {time.time()-t0:.1f}s -> {ckpt_final_p}", flush=True)


if __name__ == "__main__":
    main()
