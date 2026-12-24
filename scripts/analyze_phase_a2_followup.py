#!/usr/bin/env python3
"""Reproducible follow-up for Phase A2: Native 2x/3x amplification control + blind 5-fold CV rank-1 edit.

Fixes the empty `native_amp_control: {}` catch in results/mechanistic_probes/phase_a2_followup_amp_and_blind_r1.json
and makes both controls cleanly reproducible from committed checkpoints and unseen mv_dagger44 + val36 bundles.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.spatial_world_ft.ft_policy_torch import N_FRAMES, load_fairy_tale_policy_torch
from experiments.vision_bridge_bench.homotopy_bridge import build_homotopy_bridge

DEFAULT_DATA_DIR = Path(
    "/data/vision_graft_bench/scratch/phase_a2_probe_data"
)
DEFAULT_OUT_JSON = ROOT / "results" / "mechanistic_probes" / "phase_a2_followup_amp_and_blind_r1.json"

CKPTS = {
    "s7": ROOT / "results/ckpts/7290cda337d1f2d5_wild_mv962_6m_lswft_s7_16k_final.pt",
    "s42": ROOT / "results/ckpts/6a820ab3f10eeaa4_wild_mv962_6m_lswft_s42_16k_final.pt",
    "s1337": ROOT / "results/ckpts/e1068a7a02f6d330_vgb_mv962_6m_lswft_s1337_16k_final.pt",
}


def _build_windows(seq: torch.Tensor, ticks: list[int]) -> torch.Tensor:
    wins = []
    for t in ticks:
        if t < N_FRAMES - 1:
            raise ValueError(f"tick {t} < {N_FRAMES - 1}")
        wins.append(seq[t - N_FRAMES + 1 : t + 1])
    return torch.stack(wins, dim=0).float()


@torch.inference_mode()
def _run_pol(on_policy, z: torch.Tensor, bs: int = 64) -> np.ndarray:
    parts = []
    for i in range(0, len(z), bs):
        parts.append((-on_policy(z[i : i + bs])["action"][:, 0]).cpu().numpy())
    return np.concatenate(parts, axis=0)


@torch.inference_mode()
def _run_bridge(bridge, on_policy, ext: torch.Tensor, bs: int = 64) -> tuple[np.ndarray, torch.Tensor]:
    acts, zs = [], []
    for i in range(0, len(ext), bs):
        zb = bridge.map_features(ext[i : i + bs])
        acts.append((-on_policy(zb)["action"][:, 0]).cpu().numpy())
        zs.append(zb.cpu())
    return np.concatenate(acts, axis=0), torch.cat(zs, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pol = load_fairy_tale_policy_torch(args.data_dir / "model.swft_policy_torch.pt", device=device).eval()
    on_policy = pol.on_policy

    k1 = torch.load(args.data_dir / "mv_dagger44_kicked_vjepa2_wt_4x8_4f.pt", map_location="cpu", weights_only=False)
    k2 = torch.load(args.data_dir / "mv_dagger44_kick2_vjepa2_wt_4x8_4f.pt", map_location="cpu", weights_only=False)
    vb = torch.load(args.data_dir / "pai_mv_val_bundle.pt", map_location="cpu", weights_only=False)

    by1 = {str(r["scene_id"]): r for r in k1["records"]}
    by2 = {str(r["scene_id"]): r for r in k2["records"]}
    sids = sorted(set(by1) & set(by2))

    # Match exact moving-scene selection and early ticks dt=+1..+4 (5 Hz ticks 16..19 -> 0.2-0.8s)
    early_ticks = [16, 17, 18, 19]
    zn1_list, zn2_list, ex1_list, ex2_list, signs_list, moving_mask = [], [], [], [], [], []
    for sid in sids:
        r1, r2 = by1[sid], by2[sid]
        a1 = -r1["onnx_act_5hz"][16:26, 0].numpy()
        a2 = -r2["onnx_act_5hz"][16:26, 0].numpy()
        da = a1 - a2
        mean_abs = float(np.mean(np.abs(da)))
        is_mov = mean_abs >= 0.08
        sgn = 1.0 if float(np.mean(da[:6])) >= 0.0 else -1.0
        moving_mask.append(is_mov)
        if is_mov:
            zn1_list.append(_build_windows(r1["z_nat_5hz"], early_ticks))
            zn2_list.append(_build_windows(r2["z_nat_5hz"], early_ticks))
            ex1_list.append(_build_windows(r1["ext_5hz"], early_ticks))
            ex2_list.append(_build_windows(r2["ext_5hz"], early_ticks))
            signs_list.extend([sgn] * len(early_ticks))

    n_mov = int(sum(moving_mask))
    zn1 = torch.cat(zn1_list, dim=0)
    zn2 = torch.cat(zn2_list, dim=0)
    ex1 = torch.cat(ex1_list, dim=0)
    ex2 = torch.cat(ex2_list, dim=0)
    signs = np.asarray(signs_list, dtype=np.float64)
    groups = np.repeat(np.arange(n_mov), len(early_ticks))

    # 1. Native perturbation amplification positive control: z_amp = zn2 + c * (zn1 - zn2)
    a_nat_nom = _run_pol(on_policy, zn2.to(device))
    dz_nat = zn1 - zn2
    native_amp_control: dict[str, float] = {}
    for c in (0.5, 1.0, 1.5, 2.0, 3.0):
        a_c = _run_pol(on_policy, (zn2 + c * dz_nat).to(device))
        native_amp_control[f"{c:.1f}x"] = float(np.mean((a_c - a_nat_nom) * signs))
    print("Native amplification control:", native_amp_control, flush=True)

    # Prepare val36 nominal windows for nominal-MAE side-effect check
    v36_ex_l, v36_zn_l = [], []
    for r in vb["val36_records"]:
        T5 = int(r["ext_5hz"].shape[0])
        ticks = list(range(N_FRAMES - 1, T5, 4))
        v36_ex_l.append(_build_windows(r["ext_5hz"], ticks))
        v36_zn_l.append(_build_windows(r["z_nat_5hz"], ticks))
    v36_ex = torch.cat(v36_ex_l, dim=0)
    v36_zn = torch.cat(v36_zn_l, dim=0)
    v36_a_nat = _run_pol(on_policy, v36_zn.to(device))

    # 2. Blind 5-fold CV rank-1 causal edit (predicts scalar alpha purely from z_pred newest-3f diff along fold-train mean Jacobian)
    blind_cv: dict[str, Any] = {}
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_mov)
    fold_of_scene = {int(sc): int(i % 5) for i, sc in enumerate(perm)}
    fold_ids = np.array([fold_of_scene[int(g)] for g in groups], dtype=np.int64)

    for sname, ck_p in CKPTS.items():
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        br = build_homotopy_bridge(ck["arch"], ck["ext_dim"], ck["ray_coords"]).to(device).eval()
        br.load_state_dict(ck["bridge_state_dict"], strict=True)

        a_gr1, zp1 = _run_bridge(br, on_policy, ex1.to(device))
        a_gr2, zp2 = _run_bridge(br, on_policy, ex2.to(device))
        a_v36_base, zp_v36 = _run_bridge(br, on_policy, v36_ex.to(device))

        # Per-window Jacobian g = d(-act[0]) / dz at zp2 (nom)
        grads = []
        for i in range(0, len(zp2), 16):
            z_in = zp2[i : i + 16].to(device).clone().detach().requires_grad_(True)
            y = (-on_policy(z_in)["action"][:, 0]).sum()
            (g_b,) = torch.autograd.grad(y, z_in)
            grads.append(g_b.detach().cpu())
        G = torch.cat(grads, dim=0)  # [M, 9, 32, 512]
        # Only newest frame f=8 features for blind ridge predictor (3-frame temporal diff)
        X_k = torch.cat([(zp1[:, -1] - zp1[:, -2]).reshape(len(zp1), -1), (zp1[:, -2] - zp1[:, -3]).reshape(len(zp1), -1)], dim=1).numpy()
        X_v = torch.cat([(zp_v36[:, -1] - zp_v36[:, -2]).reshape(len(zp_v36), -1), (zp_v36[:, -2] - zp_v36[:, -3]).reshape(len(zp_v36), -1)], dim=1).numpy()

        # Oracle target scalar along mean Jacobian direction for each fold
        a_edited = np.zeros_like(a_gr1)
        v36_maes = []
        for f in range(5):
            tr = fold_ids != f
            te = fold_ids == f
            u_f = G[tr].mean(dim=0)
            u_f = u_f / (u_f.norm() + 1e-8)
            diff_tr = (zn1[tr] - zn2[tr]) - (zp1[tr] - zp2[tr])
            y_tr = (diff_tr.reshape(int(tr.sum()), -1) * u_f.reshape(1, -1)).sum(dim=-1).numpy()

            # Dual ridge regression on standardized X_k[tr]
            mu = X_k[tr].mean(axis=0, keepdims=True)
            sd = X_k[tr].std(axis=0, keepdims=True) + 1e-6
            Xtr = (X_k[tr] - mu) / sd
            Xte = (X_k[te] - mu) / sd
            Xv = (X_v - mu) / sd
            K_tr = Xtr @ Xtr.T
            alpha_dual = np.linalg.solve(K_tr + 1e4 * np.eye(len(Xtr)), y_tr - y_tr.mean())
            pred_te = (Xte @ Xtr.T) @ alpha_dual + y_tr.mean()
            pred_v = (Xv @ Xtr.T) @ alpha_dual + y_tr.mean()

            z_te_ed = zp1[te] + torch.from_numpy(pred_te.astype(np.float32)).view(-1, 1, 1, 1) * u_f.unsqueeze(0)
            a_edited[te] = _run_pol(on_policy, z_te_ed.to(device))

            z_v_ed = zp_v36 + torch.from_numpy(pred_v.astype(np.float32)).view(-1, 1, 1, 1) * u_f.unsqueeze(0)
            a_v_ed = _run_pol(on_policy, z_v_ed.to(device))
            v36_maes.append(float(np.mean(np.abs(a_v_ed - v36_a_nat))))

        nat_early = native_amp_control["1.0x"]
        base_early = float(np.mean((a_gr1 - a_gr2) * signs))
        ed_early = float(np.mean((a_edited - a_gr2) * signs))
        blind_cv[sname] = {
            "native_early_da": nat_early,
            "graft_base_early_da": base_early,
            "graft_blind_cv_rank1_early_da": ed_early,
            "boost_factor": ed_early / max(base_early, 1e-6),
            "frac_of_native_base": base_early / max(nat_early, 1e-6),
            "frac_of_native_edited": ed_early / max(nat_early, 1e-6),
            "nominal_mae_base": float(np.mean(np.abs(a_v36_base - v36_a_nat))),
            "nominal_mae_edited": float(np.mean(v36_maes)),
        }
        print(f"  [{sname}] blind_cv: {blind_cv[sname]}", flush=True)

    out = {
        "schema": "vision_graft_bench.phase_a2_followup.v2",
        "n_moving_scenes": n_mov,
        "native_amp_control": native_amp_control,
        "blind_cv_rank1_edit": blind_cv,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
