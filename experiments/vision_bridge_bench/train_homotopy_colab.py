#!/usr/bin/env python3
"""Colab + gpu-host unified multi-scene trainer for Wave 4 (Unseen Generalization & Matched-Budget DAgger).

Fixes ALL QA-1 catches (#1, #2, #6, #7, #8, #13, #14, #22, #23):
  - Imports canonical `FROZEN_TRAIN_49_SCENES`, `TRAIN_44_SCENES`, `INTERNAL_VAL_5_SCENES` directly
    from `split_guard.py` (zero overlap with `HARD_5_SCENES` or any protected eval split!).
  - Matched base/extra exposure (`--sample-policy pooled` default): samples uniformly from the pooled
    dataset `base_train + extra[:M]`, logging exact `n_base_draws` and `n_extra_draws`.
  - Strict positive `M` cap (`--max-extra-frames -1` = unlimited; `0` fails closed if extra present;
    fails closed if `N_ext_raw < M`), canonical record sorting, per-scene count & warmup-fraction logging.
  - Strict `--init-ckpt` metadata checks + SHA-256 provenance, and dual validation reporting against BOTH
    FP32 PyTorch teacher AND stored `onnx_act_5hz` (with ONNX-vs-PyTorch parity error).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

_REPO = Path(__file__).resolve().parents[4]
for _p in (str(_REPO / "software" / "driving"), str(_REPO / "software" / "alpasim"), str(_REPO / "software" / "openpilot_model")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
    assert_no_batchnorm,
    build_homotopy_bridge,
    extract_branch_with_intermediates,
)
from experiments.vision_bridge_bench.split_guard import (
    INTERNAL_VAL_5_SCENES,
    TRAIN_44_SCENES,
    assert_frozen_pool_49,
    assert_train_44_subset,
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


def _build_windows_from_records(
    records: list[dict[str, Any]],
    *,
    max_windows: int = -1,
    seed: int = 42,
) -> dict[str, Any]:
    """Build canonically-ordered zero-padded-warmup + steady-state 9-frame windows from 5 Hz records."""
    ordered = sorted(records, key=lambda r: (str(r["scene_id"]), str(r.get("tag", ""))))
    ext_l, nat_l, act_l, meta_l = [], [], [], []
    for r in ordered:
        T5 = int(r["ext_5hz"].shape[0])
        if T5 < N_FRAMES + 1:
            continue
        ext_f = r["ext_5hz"].float()
        nat_f = r["z_nat_5hz"].float()
        z_ext = torch.zeros_like(ext_f[0:1])
        z_nat = torch.zeros_like(nat_f[0:1])
        for t in range(0, T5):
            if t < N_FRAMES - 1:
                pad = N_FRAMES - 1 - t
                ew = torch.cat([z_ext.expand(pad, -1, -1), ext_f[: t + 1]], dim=0)
                nw = torch.cat([z_nat.expand(pad, -1, -1), nat_f[: t + 1]], dim=0)
                is_warmup = True
            else:
                ew = ext_f[t - N_FRAMES + 1 : t + 1]
                nw = nat_f[t - N_FRAMES + 1 : t + 1]
                is_warmup = False
            ext_l.append(ew)
            nat_l.append(nw)
            act_l.append(r["onnx_act_5hz"][t].float())
            meta_l.append({"scene_id": str(r["scene_id"]), "tag": str(r.get("tag", "base")), "t5": t, "is_warmup": is_warmup})

    N_raw = len(act_l)
    if max_windows == 0:
        raise RuntimeError("max_windows=0 is forbidden! Pass -1 for unlimited or a positive budget M.")
    if max_windows > 0:
        if N_raw < max_windows:
            raise RuntimeError(f"Insufficient windows ({N_raw}) to meet matched budget M={max_windows}!")
        if N_raw > max_windows:
            rng = np.random.default_rng(seed)
            sel = sorted(rng.choice(N_raw, size=max_windows, replace=False).tolist())
            ext_l = [ext_l[i] for i in sel]
            nat_l = [nat_l[i] for i in sel]
            act_l = [act_l[i] for i in sel]
            meta_l = [meta_l[i] for i in sel]

    per_scene: dict[str, int] = {}
    n_warmup = 0
    for m in meta_l:
        per_scene[m["scene_id"]] = per_scene.get(m["scene_id"], 0) + 1
        if m["is_warmup"]:
            n_warmup += 1

    return {
        "ext": torch.stack(ext_l, dim=0),
        "z_nat": torch.stack(nat_l, dim=0),
        "act": torch.stack(act_l, dim=0).float(),
        "meta": meta_l,
        "n_raw": N_raw,
        "n_used": len(act_l),
        "n_warmup": n_warmup,
        "warmup_frac": float(n_warmup / max(1, len(act_l))),
        "per_scene_counts": per_scene,
    }


def _compute_loss(loss_mode: str, pol, z_pred: torch.Tensor, z_nat: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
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
        st_on = extract_branch_with_intermediates(pol.on_policy, zp_f)
        st_act = st_on["action"][:, :2]
        l_act = 2.0 * F.smooth_l1_loss(st_act[:, 0], tch_act[:, 0]) + 3.0 * F.smooth_l1_loss(st_act[:, 1], tch_act[:, 1])
        if loss_mode == "L_act":
            return l_act, {"l_act": float(l_act.item())}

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

        loss = 1.0 * l_tok + l_act + 0.75 * l_plan + 1.0 * (l_ego_v + l_rel_v) + 1.0 * l_lead
        stats = {"l_tok": float(l_tok.item()), "l_act": float(l_act.item()), "l_plan": float(l_plan.item())}
        if loss_mode == "L_swft_mid":
            l_mid = sum(F.mse_loss(hs, ht) for hs, ht in zip(st_on["layer_outs"], tch_on["layer_outs"])) / float(len(st_on["layer_outs"]))
            loss = loss + 0.5 * l_mid
            stats["l_mid"] = float(l_mid.item())
        return loss, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--gcs-in-prefix", type=str, default="")
    ap.add_argument("--base-cache", type=str, required=True)
    ap.add_argument("--extra-caches", type=str, default="")
    ap.add_argument("--max-extra-frames", type=int, default=-1, help="-1 = unlimited; >0 = exact matched window cap M (0 forbidden when extra present)")
    ap.add_argument("--sample-policy", choices=["pooled", "fixed_prob"], default="pooled", help="pooled: uniform over base+extra[:M]; fixed_prob: fixed extra mix")
    ap.add_argument("--extra-sample-prob", type=float, default=0.5, help="Used ONLY when --sample-policy fixed_prob")
    ap.add_argument("--policy-pt", type=str, default="model.swft_policy_torch.pt")
    ap.add_argument("--init-ckpt", type=str, default="")
    ap.add_argument("--arch", type=str, default="ray_xattn_20m")
    ap.add_argument("--loss-mode", choices=["L_act", "L_swft", "L_swft_mid"], default="L_swft_mid")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=32)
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

    base_p = args.data_dir / args.base_cache
    assert base_p.is_file(), f"Missing base cache: {base_p}"
    base_blob = torch.load(base_p, map_location="cpu", weights_only=False)
    base_sids = {str(r["scene_id"]) for r in base_blob["records"]}
    assert_frozen_pool_49(base_sids, exact=True, label=f"wave4_base_{args.run_name}")

    val_sids = set(INTERNAL_VAL_5_SCENES)
    train44_sids = set(TRAIN_44_SCENES)
    assert val_sids.isdisjoint(train44_sids) and (val_sids | train44_sids) == base_sids

    extra_records: list[dict[str, Any]] = []
    seen_extra_pairs: set[tuple[str, str]] = set()
    extra_names = [x.strip() for x in args.extra_caches.split(",") if x.strip()]
    for ename in extra_names:
        ep = args.data_dir / ename
        assert ep.is_file(), f"Missing extra cache: {ep}"
        eb = torch.load(ep, map_location="cpu", weights_only=False)
        assert str(eb["encoder_spec"]) == str(base_blob["encoder_spec"]), "Encoder spec mismatch!"
        assert int(eb["ext_dim"]) == int(base_blob["ext_dim"]), "ext_dim mismatch!"
        assert int(eb["n_ext_tokens"]) == int(base_blob["n_ext_tokens"]), "n_ext_tokens mismatch!"
        assert np.allclose(np.asarray(eb["ray_coords"], dtype=np.float32), np.asarray(base_blob["ray_coords"], dtype=np.float32), atol=1e-5), "ray_coords mismatch!"
        e_sids = {str(r["scene_id"]) for r in eb["records"]}
        assert_train_44_subset(e_sids, exact=False, label=f"wave4_extra_{ename}")
        for r in eb["records"]:
            pair = (str(r["scene_id"]), str(r.get("tag", ename)))
            assert pair not in seen_extra_pairs, f"Duplicate extra record {pair}"
            seen_extra_pairs.add(pair)
            extra_records.append(r)

    tr_base_recs = [r for r in base_blob["records"] if str(r["scene_id"]) in train44_sids]
    va_recs = [r for r in base_blob["records"] if str(r["scene_id"]) in val_sids]
    assert len({str(r["scene_id"]) for r in tr_base_recs}) == 44
    assert len({str(r["scene_id"]) for r in va_recs}) == 5

    base_ds = _build_windows_from_records(tr_base_recs, max_windows=-1, seed=args.seed)
    va_ds = _build_windows_from_records(va_recs, max_windows=-1, seed=args.seed)
    extra_ds = _build_windows_from_records(extra_records, max_windows=args.max_extra_frames, seed=args.seed) if extra_records else None

    N_base = base_ds["n_used"]
    N_ext = extra_ds["n_used"] if extra_ds is not None else 0
    if extra_ds is not None and args.max_extra_frames > 0:
        assert N_ext == args.max_extra_frames, f"Expected N_ext={args.max_extra_frames}, got {N_ext}"

    # Build unified pooled tensors when sample_policy == "pooled"
    if extra_ds is not None:
        pool_ext = torch.cat([base_ds["ext"], extra_ds["ext"]], dim=0)
        pool_nat = torch.cat([base_ds["z_nat"], extra_ds["z_nat"]], dim=0)
    else:
        pool_ext = base_ds["ext"]
        pool_nat = base_ds["z_nat"]
    N_pool = len(pool_ext)

    print(
        f"[{args.run_name}] enc={base_blob['encoder_spec']} arch={args.arch} loss={args.loss_mode} "
        f"policy={args.sample_policy} base_wins={N_base} extra_wins={N_ext} (raw={extra_ds['n_raw'] if extra_ds else 0}) "
        f"val5_wins={va_ds['n_used']}",
        flush=True,
    )

    pol_p = args.data_dir / args.policy_pt
    if not pol_p.is_file():
        pol_p = Path("/data/springbok/model.swft_policy_torch.pt")
    pol = load_fairy_tale_policy_torch(pol_p, device=device).eval()
    for p in pol.parameters():
        p.requires_grad = False

    bridge = build_homotopy_bridge(args.arch, int(base_blob["ext_dim"]), base_blob["ray_coords"]).to(device)
    assert_no_batchnorm(bridge)
    init_ckpt_sha = ""
    if args.init_ckpt:
        icp = args.data_dir / args.init_ckpt
        assert icp.is_file(), f"Missing init ckpt: {icp}"
        ic = torch.load(icp, map_location="cpu", weights_only=False)
        assert str(ic["arch"]) == args.arch, f"init_ckpt arch={ic['arch']} != {args.arch}"
        assert str(ic["encoder_spec"]) == str(base_blob["encoder_spec"]), f"init_ckpt encoder_spec mismatch"
        assert int(ic["ext_dim"]) == int(base_blob["ext_dim"]), "init_ckpt ext_dim mismatch"
        assert int(ic["n_ext_tokens"]) == int(base_blob["n_ext_tokens"]), "init_ckpt n_ext_tokens mismatch"
        assert np.allclose(np.asarray(ic["ray_coords"], dtype=np.float32), np.asarray(base_blob["ray_coords"], dtype=np.float32), atol=1e-5), "init_ckpt ray_coords mismatch"
        bridge.load_state_dict(ic["bridge_state_dict"], strict=True)
        init_ckpt_sha = _sha256_file(icp)
        print(f"[{args.run_name}] Loaded init_ckpt={icp} sha256={init_ckpt_sha[:16]}", flush=True)

    opt = torch.optim.AdamW(bridge.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    def _eval_va() -> dict[str, float]:
        bridge.eval()
        preds, tch_acts, onnx_acts, cos_l = [], [], [], []
        N = va_ds["n_used"]
        with torch.inference_mode():
            for i in range(0, N, 32):
                ex = va_ds["ext"][i : i + 32].to(device, dtype=torch.float32)
                zn = va_ds["z_nat"][i : i + 32].to(device, dtype=torch.float32)
                zp = bridge.map_features(ex)
                act_p = pol.on_policy(zp)["action"][:, :2]
                act_t = pol.on_policy(zn)["action"][:, :2]
                preds.append(act_p.float().cpu().numpy())
                tch_acts.append(act_t.float().cpu().numpy())
                onnx_acts.append(va_ds["act"][i : i + 32].numpy())
                cos_l.append(float(F.cosine_similarity(zp, zn, dim=-1).mean().item()))
        pr = np.concatenate(preds, axis=0)
        ta = np.concatenate(tch_acts, axis=0)
        oa = np.concatenate(onnx_acts, axis=0)
        lat_t, lon_t = _r2(pr[:, 0], ta[:, 0]), _r2(pr[:, 1], ta[:, 1])
        lat_o, lon_o = _r2(pr[:, 0], oa[:, 0]), _r2(pr[:, 1], oa[:, 1])
        return {
            "lat_r2": lat_t,
            "lon_r2": lon_t,
            "mean_r2": 0.5 * (lat_t + lon_t),
            "onnx_lat_r2": lat_o,
            "onnx_lon_r2": lon_o,
            "torch_vs_onnx_lat_mae": float(np.mean(np.abs(ta[:, 0] - oa[:, 0]))),
            "torch_vs_onnx_lon_mae": float(np.mean(np.abs(ta[:, 1] - oa[:, 1]))),
            "lat_mae": float(np.mean(np.abs(pr[:, 0] - ta[:, 0]))),
            "lon_mae": float(np.mean(np.abs(pr[:, 1] - ta[:, 1]))),
            "cos_mean": float(np.mean(cos_l)),
        }

    best_r2 = -1e9
    best_sd = None
    best_metrics: dict[str, float] = {}
    history = []
    n_base_draws = 0
    n_extra_draws = 0

    for step in range(1, args.steps + 1):
        bridge.train()
        if extra_ds is not None and N_ext > 0 and args.sample_policy == "fixed_prob":
            n_e = int(round(args.batch_size * args.extra_sample_prob))
            n_b = args.batch_size - n_e
            ib = torch.randint(0, N_base, (n_b,))
            ie = torch.randint(0, N_ext, (n_e,))
            ex = torch.cat([base_ds["ext"][ib], extra_ds["ext"][ie]], dim=0).to(device, dtype=torch.float32)
            zn = torch.cat([base_ds["z_nat"][ib], extra_ds["z_nat"][ie]], dim=0).to(device, dtype=torch.float32)
            n_base_draws += n_b
            n_extra_draws += n_e
        else:
            ip = torch.randint(0, N_pool, (args.batch_size,))
            ex = pool_ext[ip].to(device, dtype=torch.float32)
            zn = pool_nat[ip].to(device, dtype=torch.float32)
            nb = int((ip < N_base).sum().item())
            n_base_draws += nb
            n_extra_draws += (args.batch_size - nb)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            zp = bridge.map_features(ex)
        loss, stats = _compute_loss(args.loss_mode, pol, zp, zn)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 400 == 0 or step == args.steps:
            ev = _eval_va()
            history.append({"step": step, "loss": float(loss.item()), **ev})
            print(
                f"  step={step:4d}/{args.steps} loss={loss.item():.4f} | "
                f"val5 lat={ev['lat_r2']:+.4f} lon={ev['lon_r2']:+.4f} (onnx {ev['onnx_lat_r2']:+.4f}/{ev['onnx_lon_r2']:+.4f}) "
                f"cos={ev['cos_mean']:+.4f}",
                flush=True,
            )
            if ev["mean_r2"] > best_r2:
                best_r2 = ev["mean_r2"]
                best_metrics = ev
                best_sd = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_blob = {
        "replaces_native": True,
        "run_name": args.run_name,
        "encoder_spec": str(base_blob["encoder_spec"]),
        "arch": args.arch,
        "loss_mode": args.loss_mode,
        "ext_dim": int(base_blob["ext_dim"]),
        "n_ext_tokens": int(base_blob["n_ext_tokens"]),
        "ray_coords": base_blob["ray_coords"],
        "dtype_policy": str(base_blob.get("dtype_policy", "fp32")),
        "seed": args.seed,
        "steps": args.steps,
        "n_base_windows": N_base,
        "n_extra_windows_used": N_ext,
        "init_ckpt": args.init_ckpt,
        "init_ckpt_sha256": init_ckpt_sha,
        "bridge_state_dict": best_sd if best_sd is not None else {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()},
    }
    ckpt_p = args.out_dir / f"{args.run_name}.pt"
    torch.save(ckpt_blob, ckpt_p)

    ckpt_final = dict(ckpt_blob)
    ckpt_final["bridge_state_dict"] = {k: v.detach().cpu().clone() for k, v in bridge.state_dict().items()}
    ckpt_final_p = args.out_dir / f"{args.run_name}_final.pt"
    torch.save(ckpt_final, ckpt_final_p)

    rep = {
        "run_name": args.run_name,
        "encoder_spec": str(base_blob["encoder_spec"]),
        "arch": args.arch,
        "loss_mode": args.loss_mode,
        "sample_policy": args.sample_policy,
        "extra_sample_prob": args.extra_sample_prob if args.sample_policy == "fixed_prob" else (N_ext / max(1, N_pool)),
        "seed": args.seed,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "n_base_windows": N_base,
        "n_extra_windows_raw": extra_ds["n_raw"] if extra_ds else 0,
        "n_extra_windows_used": N_ext,
        "max_extra_frames_cap": args.max_extra_frames,
        "n_base_draws": n_base_draws,
        "n_extra_draws": n_extra_draws,
        "base_warmup_frac": base_ds["warmup_frac"],
        "extra_warmup_frac": extra_ds["warmup_frac"] if extra_ds else 0.0,
        "extra_n_scenes": len(extra_ds["per_scene_counts"]) if extra_ds else 0,
        "extra_per_scene_counts": extra_ds["per_scene_counts"] if extra_ds else {},
        "n_train_scenes": 44,
        "n_internal_val_scenes": 5,
        "internal_val_sids": sorted(val_sids),
        "init_ckpt": args.init_ckpt,
        "init_ckpt_sha256": init_ckpt_sha,
        "ckpt_best_sha256": _sha256_file(ckpt_p),
        "ckpt_final_sha256": _sha256_file(ckpt_final_p),
        "best_val": best_metrics,
        "final_val": history[-1] if history else {},
        "elapsed_s": round(time.time() - t0, 1),
        "history": history,
    }
    (args.out_dir / f"{args.run_name}.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(f"[{args.run_name}] DONE in {time.time()-t0:.1f}s -> {ckpt_p} & {ckpt_final_p}", flush=True)


if __name__ == "__main__":
    main()
