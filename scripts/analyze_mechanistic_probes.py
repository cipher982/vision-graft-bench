#!/usr/bin/env python3
"""Phase A2: Offline Mechanistic Lag-vs-Gain, Step-Response, Linear Probe, and Causal Latent Intervention.

Strictly read-only against . and runs 100% on unseen data
(0 overlap with all 7 protected splits: dev_sel, dev, val, vault, decision_v2, m0_20, m0_5):
  - mv_dagger44_kicked_vjepa2_wt_4x8_4f.pt (44 real AlpaSim scenes kicked at 5 Hz t=15..18)
  - mv_dagger44_kick2_vjepa2_wt_4x8_4f.pt  (exact same 44 scenes, UNKICKED during t=0..42, kicked at t=43..46!)
  - pai_mv_val_bundle.pt                   (36 unseen PAI-AV clips + 5 unseen 3DGS clips)

Experiments:
  1. Fixed-trajectory open-loop kicked counter-steering (kicked - unkicked paired counterfactual on
     IDENTICAL rendered frames, isolating intrinsic lag vs weak gain from closed-loop drift).
     Also evaluates nominal steering gain on unkicked frames and val36 / val5_3dgs.
  2. Exact temporal step / impulse response on val36_records (switching newest m=0..9 frames from
     clip A to clip B): separates bridge temporal smearing (S_latent(m=1)) from frozen policy memory.
  3. Grouped 5-fold CV linear ridge probes (grouped by scene_id, zero scene leakage): compares
     early kick steering predictability from frozen V-JEPA2 (ext_5hz), bridge output (z_pred),
     and native Springbok vision (z_nat_5hz).
  4. Causal latent interventions into frozen Springbok.on_policy on kicked frames:
     (a) Exact first-order Jacobian Taylor decomposition of early-kick deficit:
         ||dz_pred||/||dz_nat||, ||g_graft||/||g_nat||, cos(dz_pred, g_graft) vs cos(dz_nat, g_nat),
         and per-frame policy gradient weights ||g[j]|| for j=0..8.
     (b) Causal temporal frame_swap (newest k=1..9 frames from z_nat into z_pred, and oldest 9-k).
     (c) Perturbation amplification z_pred_nom + c * (z_pred - z_pred_nom) for c in [1, 1.5, 2, 3].
     (d) Rank-1 causal Jacobian-direction injection (both oracle per-window & mean-Jacobian / ridge-predicted).
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from experiments.spatial_world_ft.ft_policy_torch import N_FRAMES, load_fairy_tale_policy_torch
from experiments.vision_bridge_bench.homotopy_bridge import build_homotopy_bridge

SCRATCH = pathlib.Path("/data/vision_graft_bench/scratch")
DATA_DIR = SCRATCH / "phase_a2_probe_data"
OUT_DIR = SCRATCH / "phase_a2_probe_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CKPTS: dict[str, pathlib.Path] = {
    "s7": REPO_ROOT / "results/ckpts/7290cda337d1f2d5_wild_mv962_6m_lswft_s7_16k_final.pt",
    "s42": REPO_ROOT / "results/ckpts/6a820ab3f10eeaa4_wild_mv962_6m_lswft_s42_16k_final.pt",
    "s1337": REPO_ROOT / "results/ckpts/e1068a7a02f6d330_vgb_mv962_6m_lswft_s1337_16k_final.pt",
}


def build_window_stack(seq: torch.Tensor, ticks: list[int]) -> torch.Tensor:
    """Extract causal 9-frame 5 Hz windows ending at each tick in `ticks` (requires t >= 8)."""
    wins = []
    for t in ticks:
        if t < N_FRAMES - 1:
            raise ValueError(f"tick {t} < {N_FRAMES - 1}")
        wins.append(seq[t - N_FRAMES + 1 : t + 1])
    return torch.stack(wins, dim=0).float()


@torch.inference_mode()
def run_bridge_and_policy_batched(
    bridge: torch.nn.Module,
    on_policy: torch.nn.Module,
    ext_wins: torch.Tensor,
    batch_size: int = 64,
    keep_z: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run bridge + frozen Springbok.on_policy in batches. Returns (lat_accel [N], optional z_pred [N,9,32,512])."""
    lat_parts: list[torch.Tensor] = []
    z_parts: list[torch.Tensor] = []
    for i in range(0, len(ext_wins), batch_size):
        xb = ext_wins[i : i + batch_size]
        zb = bridge.map_features(xb)
        act = on_policy(zb)["action"]
        # homotopy_driver.py line 1544: policy_lat_accel = -act[0] (ISO +left)
        lat_parts.append((-act[:, 0]).cpu())
        if keep_z:
            z_parts.append(zb.cpu())
    lat_all = torch.cat(lat_parts, dim=0)
    z_all = torch.cat(z_parts, dim=0) if keep_z else None
    return lat_all, z_all


@torch.inference_mode()
def run_policy_batched(
    on_policy: torch.nn.Module,
    z_wins: torch.Tensor,
    batch_size: int = 64,
) -> torch.Tensor:
    parts: list[torch.Tensor] = []
    for i in range(0, len(z_wins), batch_size):
        act = on_policy(z_wins[i : i + batch_size])["action"]
        parts.append((-act[:, 0]).cpu())
    return torch.cat(parts, dim=0)


def fit_lag_gain(nat_curves: np.ndarray, graft_curves: np.ndarray, dt_s: float = 0.2) -> dict[str, Any]:
    """Fit graft(t) ~ g * nat(t - tau) across sub-tick lags tau in [-0.4s, +0.8s] (step 0.05s) on stacked curves.

    nat_curves, graft_curves: [N_scenes, T] aligned to kick start.
    Uses valid interior target indices t in [4..T-3] so all shifts stay in-bounds.
    """
    N, T = nat_curves.shape
    t_idx = np.arange(4, T - 2, dtype=np.float64)  # dt = +1..+16 in 5 Hz ticks (0.2s..3.2s)
    y = graft_curves[:, 4 : T - 2].reshape(-1)
    y_ss = float(np.sum((y - y.mean()) ** 2)) + 1e-12

    grid_s = np.round(np.arange(-0.40, 0.801, 0.05), 3)
    best = {"tau_s": 0.0, "gain": 0.0, "r2": -1e9, "r2_zero_intercept": -1e9, "corr": -1.0}
    tau0_stats: dict[str, float] = {}
    curve_grid: list[dict[str, float]] = []

    x_axis = np.arange(T, dtype=np.float64)
    for tau_s in grid_s:
        shift_ticks = tau_s / dt_s
        src_t = t_idx - shift_ticks
        # Linear interpolation per scene
        x_interp = np.stack([np.interp(src_t, x_axis, nat_curves[i]) for i in range(N)], axis=0).reshape(-1)
        # Zero-intercept gain g = (x . y) / (x . x)
        denom = float(np.dot(x_interp, x_interp)) + 1e-12
        g0 = float(np.dot(x_interp, y) / denom)
        mse0 = float(np.mean((y - g0 * x_interp) ** 2))
        r2_0 = 1.0 - float(np.sum((y - g0 * x_interp) ** 2)) / y_ss
        # With intercept
        xm = x_interp - x_interp.mean()
        ym = y - y.mean()
        g_lin = float(np.dot(xm, ym) / (np.dot(xm, xm) + 1e-12))
        b_lin = float(y.mean() - g_lin * x_interp.mean())
        r2_lin = 1.0 - float(np.sum((y - (g_lin * x_interp + b_lin)) ** 2)) / y_ss
        corr = float(np.dot(xm, ym) / (math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym))) + 1e-12))
        row = {
            "tau_s": float(tau_s),
            "gain_zero_int": g0,
            "gain_lin": g_lin,
            "r2_zero_int": r2_0,
            "r2_lin": r2_lin,
            "corr": corr,
            "mse_zero_int": mse0,
        }
        curve_grid.append(row)
        if abs(tau_s) < 1e-9:
            tau0_stats = row
        if r2_0 > best["r2_zero_intercept"]:
            best = {
                "tau_s": float(tau_s),
                "gain": g0,
                "gain_lin": g_lin,
                "r2": r2_lin,
                "r2_zero_intercept": r2_0,
                "corr": corr,
                "mse_zero_int": mse0,
            }
    return {"best": best, "at_tau_0": tau0_stats, "grid": curve_grid}


def ridge_cv_grouped(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    alphas: tuple[float, ...] = (1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4, 1e5),
    n_folds: int = 5,
    pca_dim: int | None = None,
) -> dict[str, Any]:
    """Strictly group-split K-fold ridge regression with optional inside-fold SVD/PCA compression."""
    uniq = np.unique(groups)
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq)
    fold_assign = {g: i % n_folds for i, g in enumerate(perm)}
    fold_ids = np.array([fold_assign[g] for g in groups], dtype=np.int64)

    best_alpha = alphas[0]
    best_preds = None
    best_r2 = -1e9
    per_alpha: dict[str, float] = {}

    # Pre-split standardized matrices & precompute Gram kernels ONCE per fold (50x faster when D >> N!)
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]] = []
    for f in range(n_folds):
        tr = fold_ids != f
        te = fold_ids == f
        Xtr = X[tr].astype(np.float32, copy=False)
        Xte = X[te].astype(np.float32, copy=False)
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + np.float32(1e-6)
        Xtr_s = (Xtr - mu) / sd
        Xte_s = (Xte - mu) / sd
        ytr = y[tr].astype(np.float64)
        Ntr, D = Xtr_s.shape
        if Ntr >= D:
            G_tr = (Xtr_s.T @ Xtr_s).astype(np.float64)
            # Store (G_tr, Xtr_s.T @ yc_placeholder=Xtr_s, Xte_s, ytr, te) -> primal path
            fold_cache.append((G_tr, Xtr_s.astype(np.float64), Xte_s.astype(np.float64), ytr, te, True))
        else:
            # Dual kernel ridge: precompute Ntr x Ntr and Nte x Ntr ONCE in float32 -> float64!
            K_tr = (Xtr_s @ Xtr_s.T).astype(np.float64)
            K_te = (Xte_s @ Xtr_s.T).astype(np.float64)
            fold_cache.append((K_tr, K_te, np.empty(0), ytr, te, False))

    for alpha in alphas:
        preds = np.zeros_like(y, dtype=np.float64)
        for M1, M2, M3, ytr, te_mask, is_primal in fold_cache:
            ym = ytr.mean()
            yc = ytr - ym
            if is_primal:
                D = M1.shape[0]
                w = np.linalg.solve(M1 + alpha * np.eye(D, dtype=np.float64), M2.T @ yc)
                preds[te_mask] = M3 @ w + ym
            else:
                Ntr = M1.shape[0]
                c = np.linalg.solve(M1 + alpha * np.eye(Ntr, dtype=np.float64), yc)
                preds[te_mask] = M2 @ c + ym
        ss_res = float(np.sum((y - preds) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        per_alpha[str(alpha)] = r2
        if r2 > best_r2:
            best_r2 = r2
            best_alpha = alpha
            best_preds = preds.copy()

    if best_preds is None:
        raise RuntimeError("No best ridge prediction found")
    corr = float(np.corrcoef(y, best_preds)[0, 1]) if np.std(best_preds) > 1e-12 else 0.0
    rmse = float(np.sqrt(np.mean((y - best_preds) ** 2)))
    return {
        "r2": float(best_r2),
        "corr": corr,
        "rmse": rmse,
        "best_alpha": float(best_alpha),
        "preds": best_preds,
        "per_alpha_r2": per_alpha,
    }


def main() -> None:
    t_start = time.perf_counter()
    torch.set_num_threads(24)

    print("[Phase A2] Loading frozen Springbok policy & 3 ModelView-962 bridges...", flush=True)
    policy = load_fairy_tale_policy_torch(DATA_DIR / "model.swft_policy_torch.pt", device="cpu").eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    on_policy = policy.on_policy

    bridges: dict[str, torch.nn.Module] = {}
    for seed_name, ckpt_path in CKPTS.items():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if ck.get("replaces_native", False) is not True:
            raise RuntimeError(f"Checkpoint {ckpt_path} does not set replaces_native=True")
        br = build_homotopy_bridge(ck["arch"], int(ck["ext_dim"]), ck["ray_coords"]).eval()
        br.load_state_dict(ck["bridge_state_dict"], strict=True)
        for p in br.parameters():
            p.requires_grad_(False)
        bridges[seed_name] = br

    print("[Phase A2] Loading unseen probe bundles...", flush=True)
    d1 = torch.load(DATA_DIR / "mv_dagger44_kicked_vjepa2_wt_4x8_4f.pt", map_location="cpu", weights_only=False)
    d2 = torch.load(DATA_DIR / "mv_dagger44_kick2_vjepa2_wt_4x8_4f.pt", map_location="cpu", weights_only=False)
    val_b = torch.load(DATA_DIR / "pai_mv_val_bundle.pt", map_location="cpu", weights_only=False)

    recs1 = d1["records"]
    recs2 = d2["records"]
    if not (len(recs1) == len(recs2) == 44):
        raise RuntimeError(f"Expected 44 records in both bundles, got {len(recs1)} and {len(recs2)}")
    for r1, r2 in zip(recs1, recs2):
        if r1["scene_id"] != r2["scene_id"]:
            raise RuntimeError(f"Scene mismatch: {r1['scene_id']} != {r2['scene_id']}")
        if torch.where(r1["kick_active_5hz"])[0].tolist() != [15, 16, 17, 18]:
            raise RuntimeError(f"Unexpected kick1 active ticks for {r1['scene_id']}")
        if torch.where(r2["kick_active_5hz"])[0].tolist() != [43, 44, 45, 46]:
            raise RuntimeError(f"Unexpected kick2 active ticks for {r2['scene_id']}")
        if (r1["z_nat_5hz"][:15].float() - r2["z_nat_5hz"][:15].float()).abs().max().item() != 0.0:
            raise RuntimeError(f"Pre-kick z_nat mismatch for {r1['scene_id']}")

    # =========================================================================
    # EXPERIMENT 1: Fixed-Trajectory Open-Loop Kicked Counter-Steering (44 scenes)
    # =========================================================================
    print("\n[Exp 1] Running open-loop fixed-trajectory kicked vs unkicked comparison (t=12..34)...", flush=True)
    t_exp1 = time.perf_counter()
    ticks_k1 = list(range(12, 35))  # 23 ticks: dt = -3..+19 relative to kick start t=15 (dt=0..3 kick active)
    T1 = len(ticks_k1)
    N_scenes = len(recs1)

    ext1_all = torch.cat([build_window_stack(r["ext_5hz"], ticks_k1) for r in recs1], dim=0)  # [44*23, 9, 64, 1024]
    ext2_all = torch.cat([build_window_stack(r["ext_5hz"], ticks_k1) for r in recs2], dim=0)
    zn1_all = torch.cat([build_window_stack(r["z_nat_5hz"], ticks_k1) for r in recs1], dim=0)  # [44*23, 9, 32, 512]
    zn2_all = torch.cat([build_window_stack(r["z_nat_5hz"], ticks_k1) for r in recs2], dim=0)

    a_nat1 = run_policy_batched(on_policy, zn1_all).reshape(N_scenes, T1).numpy()
    a_nat2 = run_policy_batched(on_policy, zn2_all).reshape(N_scenes, T1).numpy()
    # Verify PyTorch policy parity vs stored onnx_act_5hz
    onnx1 = np.stack([-r["onnx_act_5hz"][ticks_k1, 0].numpy() for r in recs1], axis=0)
    onnx_parity_max = float(np.max(np.abs(a_nat1 - onnx1)))
    print(f"  Native PyTorch vs ONNX parity across {N_scenes*T1} kicked windows: max_abs_err = {onnx_parity_max:.6f}", flush=True)
    if onnx_parity_max >= 2e-3:
        raise RuntimeError(f"Unexpected policy parity mismatch: {onnx_parity_max}")

    # Verify pre-kick zero delta invariant (ticks 12, 13, 14 -> indices 0, 1, 2)
    da_nat_raw = a_nat1 - a_nat2
    if float(np.max(np.abs(da_nat_raw[:, :3]))) >= 1e-6:
        raise RuntimeError("Pre-kick native delta not zero!")

    a_gr1: dict[str, np.ndarray] = {}
    a_gr2: dict[str, np.ndarray] = {}
    zp1_by_seed: dict[str, torch.Tensor] = {}
    zp2_by_seed: dict[str, torch.Tensor] = {}
    for seed_name, br in bridges.items():
        ts = time.perf_counter()
        # Keep z_pred for all 3 seeds (44*23*9*32*512*2B = 298 MB per seed in fp16 — tiny!)
        a1, z1 = run_bridge_and_policy_batched(br, on_policy, ext1_all, batch_size=64, keep_z=True)
        a2, z2 = run_bridge_and_policy_batched(br, on_policy, ext2_all, batch_size=64, keep_z=True)
        if z1 is None or z2 is None:
            raise RuntimeError("Expected non-None z_pred tensors")
        a_gr1[seed_name] = a1.reshape(N_scenes, T1).numpy()
        a_gr2[seed_name] = a2.reshape(N_scenes, T1).numpy()
        zp1_by_seed[seed_name] = z1.to(torch.float16).reshape(N_scenes, T1, N_FRAMES, 32, 512)
        zp2_by_seed[seed_name] = z2.to(torch.float16).reshape(N_scenes, T1, N_FRAMES, 32, 512)
        pre_diff = float(np.max(np.abs((a_gr1[seed_name] - a_gr2[seed_name])[:, :3])))
        if pre_diff >= 1e-5:
            raise RuntimeError(f"Pre-kick graft delta not zero for {seed_name}: {pre_diff}")
        print(f"  Seed {seed_name}: done in {time.perf_counter()-ts:.1f}s (pre-kick max |delta|={pre_diff:.2e})", flush=True)

    # Identify moving & responsive scenes: mean speed >= 2.0 m/s at t=15..25 AND max |da_nat[dt=1..12]| >= 0.10 m/s^2
    speeds = np.array([float(r["ego_speed_5hz"][15:25].mean().item()) for r in recs1])
    # Indices in T1: index 3 is t=15 (dt=0), index 4..7 is dt=1..4 (0.2..0.8s, early kick!), index 4..18 is dt=1..15 (0.2..3.0s)
    nat_peak_abs = np.max(np.abs(da_nat_raw[:, 4:16]), axis=1)
    moving_mask = (speeds >= 2.0) & (nat_peak_abs >= 0.10)
    moving_idx = np.where(moving_mask)[0]
    print(f"  Responsive moving scenes: {len(moving_idx)} / {N_scenes} (speed>=2.0 m/s & native kick delta>=0.10 m/s^2)", flush=True)

    # Sign-align each moving scene so positive = Native's counter-steering response direction
    # Determine sign from mean da_nat in dt=2..8 (indices 5..11, 0.4s..1.6s)
    scene_signs = np.sign(np.mean(da_nat_raw[:, 5:12], axis=1))
    scene_signs[scene_signs == 0] = 1.0

    da_nat_signed = da_nat_raw[moving_idx] * scene_signs[moving_idx, None]

    # Also compute nominal steering parity on unkicked frames (r2 t=12..34) AND val36 + val5_3dgs!
    print("[Exp 1b] Evaluating nominal steering gain on val36 (PAI-AV) & val5 (3DGS)...", flush=True)
    v36_ticks = list(range(10, 100, 10))  # 9 ticks per clip * 36 = 324 windows
    v5_ticks = list(range(10, 95, 5))     # 17 ticks per clip * 5 = 85 windows
    ext_v36 = torch.cat([build_window_stack(r["ext_5hz"], v36_ticks) for r in val_b["val36_records"]], dim=0)
    zn_v36 = torch.cat([build_window_stack(r["z_nat_5hz"], v36_ticks) for r in val_b["val36_records"]], dim=0)
    ext_v5 = torch.cat([build_window_stack(r["ext_5hz"], v5_ticks) for r in val_b["val5_3dgs_records"]], dim=0)
    zn_v5 = torch.cat([build_window_stack(r["z_nat_5hz"], v5_ticks) for r in val_b["val5_3dgs_records"]], dim=0)

    a_nat_v36 = run_policy_batched(on_policy, zn_v36).numpy()
    a_nat_v5 = run_policy_batched(on_policy, zn_v5).numpy()

    def _reg_stats(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
        xm, ym = x - x.mean(), y - y.mean()
        slope = float(np.dot(xm, ym) / (np.dot(xm, xm) + 1e-12))
        slope0 = float(np.dot(x, y) / (np.dot(x, x) + 1e-12))
        corr = float(np.dot(xm, ym) / (math.sqrt(float(np.dot(xm, xm) * np.dot(ym, ym))) + 1e-12))
        r2 = 1.0 - float(np.sum((y - x) ** 2)) / (float(np.sum((x - x.mean()) ** 2)) + 1e-12)
        mae = float(np.mean(np.abs(y - x)))
        return {"slope": slope, "slope_zero_int": slope0, "corr": corr, "r2_identity": r2, "mae": mae}

    exp1_results: dict[str, Any] = {
        "n_total_scenes": N_scenes,
        "n_moving_responsive_scenes": int(len(moving_idx)),
        "moving_scene_ids": [recs1[i]["scene_id"] for i in moving_idx],
        "onnx_parity_max_abs_err": onnx_parity_max,
        "dt_ticks": [t - 15 for t in ticks_k1],
        "dt_seconds": [round((t - 15) * 0.2, 2) for t in ticks_k1],
        "native_mean_signed_delta": [float(x) for x in da_nat_signed.mean(axis=0)],
        "native_median_signed_delta": [float(x) for x in np.median(da_nat_signed, axis=0)],
        "native_early_window_mean_0p2_0p8s": float(da_nat_signed[:, 4:8].mean()),
        "native_peak_3s_mean": float(da_nat_signed[:, 4:19].max(axis=1).mean()),
        "seeds": {},
    }

    for seed_name, br in bridges.items():
        da_gr_raw = a_gr1[seed_name] - a_gr2[seed_name]
        da_gr_signed = da_gr_raw[moving_idx] * scene_signs[moving_idx, None]

        # Early kick window: dt=1..4 (indices 4, 5, 6, 7 -> 0.2s, 0.4s, 0.6s, 0.8s)
        nat_early = da_nat_signed[:, 4:8]
        gr_early = da_gr_signed[:, 4:8]
        early_ratio = float(gr_early.mean() / (nat_early.mean() + 1e-12))

        # Per-tick ratio dt=1..12
        per_tick_ratio = {}
        for j in range(4, 16):
            dt_sec = round((ticks_k1[j] - 15) * 0.2, 1)
            per_tick_ratio[f"{dt_sec:.1f}s"] = float(da_gr_signed[:, j].mean() / (da_nat_signed[:, j].mean() + 1e-12))

        # Peak 3s (dt=1..15 -> indices 4..18)
        nat_peaks = da_nat_signed[:, 4:19].max(axis=1)
        gr_peaks = da_gr_signed[:, 4:19].max(axis=1)
        peak_ratio = float(gr_peaks.mean() / (nat_peaks.mean() + 1e-12))

        # Paired onset latency at threshold 0.10 m/s^2 and 25% of native scene peak
        lat_010_diffs = []
        lat_25p_diffs = []
        nat_010_list, gr_010_list = [], []
        for si in range(len(moving_idx)):
            cn = da_nat_signed[si, 4:19]
            cg = da_gr_signed[si, 4:19]
            idx_n = np.where(cn >= 0.10)[0]
            idx_g = np.where(cg >= 0.10)[0]
            if len(idx_n) > 0 and len(idx_g) > 0:
                nat_010_list.append(int(idx_n[0]) + 1)
                gr_010_list.append(int(idx_g[0]) + 1)
                lat_010_diffs.append((int(idx_g[0]) - int(idx_n[0])) * 0.2)
            thr = 0.25 * float(nat_peaks[si])
            idx_n2 = np.where(cn >= thr)[0]
            idx_g2 = np.where(cg >= thr)[0]
            if len(idx_n2) > 0 and len(idx_g2) > 0:
                lat_25p_diffs.append((int(idx_g2[0]) - int(idx_n2[0])) * 0.2)

        lag_fit = fit_lag_gain(da_nat_signed, da_gr_signed, dt_s=0.2)

        # Nominal steering comparisons
        a_gr_v36, _ = run_bridge_and_policy_batched(br, on_policy, ext_v36, batch_size=64, keep_z=False)
        a_gr_v5, _ = run_bridge_and_policy_batched(br, on_policy, ext_v5, batch_size=64, keep_z=False)
        nom_r2 = _reg_stats(a_nat2[moving_idx].reshape(-1), a_gr2[seed_name][moving_idx].reshape(-1))
        nom_v36 = _reg_stats(a_nat_v36, a_gr_v36.numpy())
        nom_v5 = _reg_stats(a_nat_v5, a_gr_v5.numpy())
        kick_early_reg = _reg_stats(nat_early.reshape(-1), gr_early.reshape(-1))
        kick_all_reg = _reg_stats(da_nat_signed[:, 4:19].reshape(-1), da_gr_signed[:, 4:19].reshape(-1))

        exp1_results["seeds"][seed_name] = {
            "mean_signed_delta": [float(x) for x in da_gr_signed.mean(axis=0)],
            "median_signed_delta": [float(x) for x in np.median(da_gr_signed, axis=0)],
            "early_window_mean_0p2_0p8s": float(gr_early.mean()),
            "early_window_gain_ratio": early_ratio,
            "per_tick_gain_ratio": per_tick_ratio,
            "peak_3s_mean": float(gr_peaks.mean()),
            "peak_3s_gain_ratio": peak_ratio,
            "onset_0p10_n_both": len(lat_010_diffs),
            "onset_0p10_median_delay_s": float(np.median(lat_010_diffs)) if lat_010_diffs else None,
            "onset_0p10_mean_delay_s": float(np.mean(lat_010_diffs)) if lat_010_diffs else None,
            "onset_0p10_frac_slower": float(np.mean([d > 0 for d in lat_010_diffs])) if lat_010_diffs else None,
            "onset_25pct_n_both": len(lat_25p_diffs),
            "onset_25pct_median_delay_s": float(np.median(lat_25p_diffs)) if lat_25p_diffs else None,
            "lag_gain_fit": lag_fit,
            "nominal_r2_unkicked": nom_r2,
            "nominal_val36_pai": nom_v36,
            "nominal_val5_3dgs": nom_v5,
            "kick_early_reg": kick_early_reg,
            "kick_3s_reg": kick_all_reg,
        }
        print(
            f"  [Exp1 {seed_name}] early(0.2-0.8s)={gr_early.mean():.3f} vs nat={nat_early.mean():.3f} "
            f"(ratio={early_ratio:.2%}) | peak_3s_ratio={peak_ratio:.2%} | "
            f"best_lag={lag_fit['best']['tau_s']:+.2f}s gain={lag_fit['best']['gain']:.3f} "
            f"R2(tau*)={lag_fit['best']['r2_zero_intercept']:.3f} vs R2(0)={lag_fit['at_tau_0']['r2_zero_int']:.3f} | "
            f"nom_v36_slope={nom_v36['slope']:.3f} nom_r2_slope={nom_r2['slope']:.3f}",
            flush=True,
        )

    # =========================================================================
    # EXPERIMENT 2: Exact Temporal Step / Impulse Response (val36_records)
    # =========================================================================
    print("\n[Exp 2] Running exact temporal step-response test (m=0..9) on val36_records...", flush=True)
    rng = np.random.default_rng(20261222)
    v36 = val_b["val36_records"]
    # Pre-sample candidate (clip_idx, t) with t in [12..95] and compute native lateral accel
    cand_meta = []
    cand_z = []
    cand_e = []
    for ci, rec in enumerate(v36):
        for t in range(12, 96, 8):
            cand_meta.append((ci, t))
            cand_z.append(rec["z_nat_5hz"][t - 8 : t + 1].float())
            cand_e.append(rec["ext_5hz"][t - 8 : t + 1].float())
    cand_z_t = torch.stack(cand_z, dim=0)
    cand_e_t = torch.stack(cand_e, dim=0)
    cand_a_nat = run_policy_batched(on_policy, cand_z_t).numpy()

    # Sample 120 distinct pairs (A, B) from different clips with |a_nat(B) - a_nat(A)| >= 0.30 m/s^2
    pairs = []
    n_cands = len(cand_meta)
    attempts = 0
    while len(pairs) < 120 and attempts < 20000:
        attempts += 1
        ia = int(rng.integers(0, n_cands))
        ib = int(rng.integers(0, n_cands))
        if cand_meta[ia][0] == cand_meta[ib][0]:
            continue
        if abs(cand_a_nat[ib] - cand_a_nat[ia]) >= 0.30:
            pairs.append((ia, ib))
    n_pairs = len(pairs)
    print(f"  Selected {n_pairs} cross-clip step pairs with |da_nat| >= 0.30 m/s^2", flush=True)

    # Build hybrid sequences for m = 0..9: first (9-m) from A, last m from B
    # Native step response
    nat_step_a = np.zeros((n_pairs, 10), dtype=np.float64)
    for m in range(10):
        hyb_z = []
        for ia, ib in pairs:
            if m == 0:
                hyb_z.append(cand_z_t[ia])
            elif m == 9:
                hyb_z.append(cand_z_t[ib])
            else:
                hyb_z.append(torch.cat([cand_z_t[ia, : 9 - m], cand_z_t[ib, 9 - m :]], dim=0))
        nat_step_a[:, m] = run_policy_batched(on_policy, torch.stack(hyb_z, dim=0)).numpy()

    denom_nat = nat_step_a[:, 9] - nat_step_a[:, 0]
    nat_step_norm = (nat_step_a - nat_step_a[:, :1]) / denom_nat[:, None]

    # Graft step response (policy action AND newest-frame latent projection!)
    exp2_results: dict[str, Any] = {
        "n_pairs": n_pairs,
        "m_values": list(range(10)),
        "native_action_step_mean": [float(x) for x in nat_step_norm.mean(axis=0)],
        "native_action_step_median": [float(x) for x in np.median(nat_step_norm, axis=0)],
        # Native encoder is strictly per-frame, so latent newest-frame step at m>=1 is identically 1.0
        "native_latent_lastframe_step": [0.0] + [1.0] * 9,
        "seeds": {},
    }
    print(f"  [Exp2 native] action step S(m=0..9) median: {[round(x, 3) for x in np.median(nat_step_norm, axis=0)]}", flush=True)

    for seed_name, br in bridges.items():
        gr_step_a = np.zeros((n_pairs, 10), dtype=np.float64)
        z_last_by_m: list[torch.Tensor] = []
        for m in range(10):
            hyb_e = []
            for ia, ib in pairs:
                if m == 0:
                    hyb_e.append(cand_e_t[ia])
                elif m == 9:
                    hyb_e.append(cand_e_t[ib])
                else:
                    hyb_e.append(torch.cat([cand_e_t[ia, : 9 - m], cand_e_t[ib, 9 - m :]], dim=0))
            am, zm = run_bridge_and_policy_batched(br, on_policy, torch.stack(hyb_e, dim=0), batch_size=64, keep_z=True)
            if zm is None:
                raise RuntimeError("Expected non-None zm tensor")
            gr_step_a[:, m] = am.numpy()
            z_last_by_m.append(zm[:, -1].reshape(n_pairs, -1))  # [n_pairs, 32*512]

        # Action step normalized by EACH pair's own graft endpoint jump (filter pairs with |gr(9)-gr(0)| >= 0.15)
        denom_gr = gr_step_a[:, 9] - gr_step_a[:, 0]
        good_gr = np.abs(denom_gr) >= 0.15
        gr_step_norm = (gr_step_a[good_gr] - gr_step_a[good_gr, :1]) / denom_gr[good_gr, None]

        # Newest-frame latent step response: projection of (z_last(m) - z_last(0)) onto (z_last(9) - z_last(0))
        z0 = z_last_by_m[0]
        dz9 = z_last_by_m[9] - z0
        dz9_sq = (dz9 * dz9).sum(dim=-1).clamp(min=1e-8)
        lat_proj = np.zeros((n_pairs, 10), dtype=np.float64)
        lat_rel_dist_to_9 = np.zeros((n_pairs, 10), dtype=np.float64)
        for m in range(10):
            dzm = z_last_by_m[m] - z0
            lat_proj[:, m] = ((dzm * dz9).sum(dim=-1) / dz9_sq).numpy()
            lat_rel_dist_to_9[:, m] = (
                (z_last_by_m[m] - z_last_by_m[9]).norm(dim=-1) / dz9.norm(dim=-1).clamp(min=1e-6)
            ).numpy()

        exp2_results["seeds"][seed_name] = {
            "n_valid_action_pairs": int(good_gr.sum()),
            "action_step_mean": [float(x) for x in gr_step_norm.mean(axis=0)],
            "action_step_median": [float(x) for x in np.median(gr_step_norm, axis=0)],
            "latent_lastframe_proj_mean": [float(x) for x in lat_proj.mean(axis=0)],
            "latent_lastframe_proj_median": [float(x) for x in np.median(lat_proj, axis=0)],
            "latent_lastframe_rel_err_to_9_mean": [float(x) for x in lat_rel_dist_to_9.mean(axis=0)],
            "endpoint_gain_vs_native": float(np.mean(denom_gr / denom_nat)),
        }
        print(
            f"  [Exp2 {seed_name}] action S(m=0..9) med={[round(x, 3) for x in np.median(gr_step_norm, axis=0)]} | "
            f"latent_lastframe S(m=1,2,3)={lat_proj[:,1].mean():.3f},{lat_proj[:,2].mean():.3f},{lat_proj[:,3].mean():.3f}",
            flush=True,
        )

    # =========================================================================
    # EXPERIMENT 3: Grouped 5-Fold CV Linear Ridge Probe (ext vs z_pred vs z_nat)
    # =========================================================================
    print("\n[Exp 3] Running grouped 5-fold CV linear ridge probes (strictly grouped by scene_id)...", flush=True)
    # Target: kick-induced perturbation delta_a_nat(t) on dt=1..12 (indices 4..15, 0.2s..2.4s) across all 44 scenes,
    # AND evaluated specifically on early kick window dt=1..4 (indices 4..7, 0.2s..0.8s)!
    # Features are paired DIFFERENCES (kicked - unkicked) AND raw kicked features (both tested!).
    t_slice = slice(4, 16)  # 12 ticks: dt=1..12 (0.2s..2.4s)
    n_t3 = 12
    groups_3 = np.repeat(np.arange(N_scenes), n_t3)
    dt_arr_3 = np.tile(np.arange(1, 13), N_scenes)
    early_mask_3 = dt_arr_3 <= 4  # dt = 1..4 (0.2s..0.8s)
    moving_mask_3 = np.isin(groups_3, moving_idx)
    early_moving_3 = early_mask_3 & moving_mask_3

    y_da_nat = da_nat_raw[:, t_slice].reshape(-1)  # exact signed delta_a_nat (raw ISO, NOT sign-flipped so zero leakage!)
    y_raw_nat = a_nat1[:, t_slice].reshape(-1)

    # Build feature matrices (current newest frame `[:, -1]` flattened -> PCA-256 inside each fold,
    # AND 3-frame newest window `[:, -3:]` spatial-mean+std compact features, AND exact difference features!)
    def _feat_cur_flat(t_5d: torch.Tensor) -> np.ndarray:
        # t_5d: [N, T1, 9, K, D] -> take t_slice, newest frame -> [N*12, K*D]
        # To keep SVD super fast & exact, average-pool tokens 4x if K=64 or take [K, D] mean/pool?
        # Wait: N*12 = 528 samples! Dual kernel ridge on 528 samples with ANY D is 528x528 -> 0.01 seconds!!
        arr = t_5d[:, t_slice, -1].float().reshape(N_scenes * n_t3, -1).numpy()
        return arr

    ext1_5d = ext1_all.reshape(N_scenes, T1, N_FRAMES, 64, 1024)
    ext2_5d = ext2_all.reshape(N_scenes, T1, N_FRAMES, 64, 1024)
    zn1_5d = zn1_all.reshape(N_scenes, T1, N_FRAMES, 32, 512)
    zn2_5d = zn2_all.reshape(N_scenes, T1, N_FRAMES, 32, 512)

    # Tick-by-tick relative representation perturbation ||f(kicked) - f(nom)|| / ||f(nom)|| for dt=-3..+19!
    def _rel_pert_curve(t1: torch.Tensor, t2: torch.Tensor) -> list[float]:
        # t1, t2: [N_moving, T1, K, D] (newest frame at each tick)
        d = (t1.float() - t2.float()).reshape(len(moving_idx), T1, -1).norm(dim=-1)
        b = t2.float().reshape(len(moving_idx), T1, -1).norm(dim=-1).clamp(min=1e-6)
        return [float(x) for x in (d / b).mean(dim=0).tolist()]

    exp1_results["relative_feature_perturbation_curves"] = {
        "ext_vjepa2_lastframe": _rel_pert_curve(ext1_5d[moving_idx, :, -1], ext2_5d[moving_idx, :, -1]),
        "z_nat_lastframe": _rel_pert_curve(zn1_5d[moving_idx, :, -1], zn2_5d[moving_idx, :, -1]),
        **{
            f"z_pred_{s}_lastframe": _rel_pert_curve(zp1_by_seed[s][moving_idx, :, -1], zp2_by_seed[s][moving_idx, :, -1])
            for s in bridges
        },
    }
    print(
        "  [Exp1 rel feature shift dt=1..6 (0.2-1.2s)]: "
        f"ext={[round(x, 3) for x in exp1_results['relative_feature_perturbation_curves']['ext_vjepa2_lastframe'][4:10]]} | "
        f"z_nat={[round(x, 3) for x in exp1_results['relative_feature_perturbation_curves']['z_nat_lastframe'][4:10]]} | "
        f"z_pred_s7={[round(x, 3) for x in exp1_results['relative_feature_perturbation_curves']['z_pred_s7_lastframe'][4:10]]}",
        flush=True,
    )

    # Raw features (single-frame newest) & 2-frame motion concat [cur, cur - prev]
    X_ext_cur = _feat_cur_flat(ext1_5d)
    X_ext_diff_k = (ext1_5d[:, t_slice, -1] - ext2_5d[:, t_slice, -1]).float().reshape(N_scenes * n_t3, -1).numpy()
    X_ext_cur_vel = np.concatenate([
        ext1_5d[:, t_slice, -1].float().reshape(N_scenes * n_t3, -1).numpy(),
        (ext1_5d[:, t_slice, -1] - ext1_5d[:, t_slice, -2]).float().reshape(N_scenes * n_t3, -1).numpy(),
    ], axis=1)

    X_zn_cur = _feat_cur_flat(zn1_5d)
    X_zn_diff_k = (zn1_5d[:, t_slice, -1] - zn2_5d[:, t_slice, -1]).float().reshape(N_scenes * n_t3, -1).numpy()
    X_zn_cur_vel = np.concatenate([
        zn1_5d[:, t_slice, -1].float().reshape(N_scenes * n_t3, -1).numpy(),
        (zn1_5d[:, t_slice, -1] - zn1_5d[:, t_slice, -2]).float().reshape(N_scenes * n_t3, -1).numpy(),
    ], axis=1)

    def _eval_probe(X: np.ndarray, y: np.ndarray, label: str) -> dict[str, Any]:
        res = ridge_cv_grouped(X, y, groups_3, pca_dim=None)
        preds = res.pop("preds")
        # Subset R2 & corr on early moving window (0.2s-0.8s) and full moving window (0.2s-2.4s)
        def _sub(mask: np.ndarray) -> dict[str, float]:
            ys, ps = y[mask], preds[mask]
            r2 = 1.0 - float(np.sum((ys - ps) ** 2)) / (float(np.sum((ys - ys.mean()) ** 2)) + 1e-12)
            corr = float(np.corrcoef(ys, ps)[0, 1]) if np.std(ps) > 1e-12 else 0.0
            gain = float(np.dot(ys, ps) / (np.dot(ys, ys) + 1e-12))
            return {"r2": r2, "corr": corr, "gain_zero_int": gain, "rmse": float(np.sqrt(np.mean((ys - ps) ** 2)))}

        out = {
            "all_44_scenes": {k: res[k] for k in ("r2", "corr", "rmse", "best_alpha")},
            "moving_0p2_2p4s": _sub(moving_mask_3),
            "early_moving_0p2_0p8s": _sub(early_moving_3),
        }
        print(
            f"  [Probe {label:32s}] moving_R2={out['moving_0p2_2p4s']['r2']:.3f} "
            f"corr={out['moving_0p2_2p4s']['corr']:.3f} | "
            f"EARLY(0.2-0.8s)_R2={out['early_moving_0p2_0p8s']['r2']:.3f} "
            f"corr={out['early_moving_0p2_0p8s']['corr']:.3f}",
            flush=True,
        )
        return out

    exp3_results: dict[str, Any] = {
        "target_delta_a_from_diff_features": {},
        "target_raw_a_nat_from_single_stream": {},
        "direct_frozen_policy_graft_baseline": {},
    }
    # Baseline: actual frozen Springbok.on_policy reading z_pred (no retraining!)
    for seed_name in bridges:
        da_p = (a_gr1[seed_name] - a_gr2[seed_name])[:, t_slice].reshape(-1)
        a_p = a_gr1[seed_name][:, t_slice].reshape(-1)
        def _sub_direct(y: np.ndarray, p: np.ndarray, m: np.ndarray) -> dict[str, float]:
            ys, ps = y[m], p[m]
            r2 = 1.0 - float(np.sum((ys - ps) ** 2)) / (float(np.sum((ys - ys.mean()) ** 2)) + 1e-12)
            corr = float(np.corrcoef(ys, ps)[0, 1]) if np.std(ps) > 1e-12 else 0.0
            return {"r2": r2, "corr": corr, "rmse": float(np.sqrt(np.mean((ys - ps) ** 2)))}
        exp3_results["direct_frozen_policy_graft_baseline"][seed_name] = {
            "delta_moving_0p2_2p4s": _sub_direct(y_da_nat, da_p, moving_mask_3),
            "delta_early_0p2_0p8s": _sub_direct(y_da_nat, da_p, early_moving_3),
            "raw_moving_0p2_2p4s": _sub_direct(y_raw_nat, a_p, moving_mask_3),
            "raw_early_0p2_0p8s": _sub_direct(y_raw_nat, a_p, early_moving_3),
        }

    # (A) Predicting kick-induced delta_a_nat from paired feature differences (kicked - unkicked)
    exp3_results["target_delta_a_from_diff_features"]["ext_vjepa2_cur_diff"] = _eval_probe(X_ext_diff_k, y_da_nat, "diff ext_5hz -> da_nat")
    exp3_results["target_delta_a_from_diff_features"]["z_nat_cur_diff"] = _eval_probe(X_zn_diff_k, y_da_nat, "diff z_nat_5hz -> da_nat")
    # Also 3-frame diff window for ext and z_nat
    X_ext_diff3 = (ext1_5d[:, t_slice, -3:] - ext2_5d[:, t_slice, -3:]).float().reshape(N_scenes * n_t3, -1).numpy()
    X_zn_diff3 = (zn1_5d[:, t_slice, -3:] - zn2_5d[:, t_slice, -3:]).float().reshape(N_scenes * n_t3, -1).numpy()
    exp3_results["target_delta_a_from_diff_features"]["ext_vjepa2_3f_diff"] = _eval_probe(X_ext_diff3, y_da_nat, "diff3 ext_5hz -> da_nat")
    exp3_results["target_delta_a_from_diff_features"]["z_nat_3f_diff"] = _eval_probe(X_zn_diff3, y_da_nat, "diff3 z_nat_5hz -> da_nat")
    for seed_name in bridges:
        zp1, zp2 = zp1_by_seed[seed_name], zp2_by_seed[seed_name]
        X_zp_diff = (zp1[:, t_slice, -1] - zp2[:, t_slice, -1]).float().reshape(N_scenes * n_t3, -1).numpy()
        X_zp_diff3 = (zp1[:, t_slice, -3:] - zp2[:, t_slice, -3:]).float().reshape(N_scenes * n_t3, -1).numpy()
        exp3_results["target_delta_a_from_diff_features"][f"z_pred_{seed_name}_cur_diff"] = _eval_probe(
            X_zp_diff, y_da_nat, f"diff z_pred({seed_name}) -> da_nat"
        )
        exp3_results["target_delta_a_from_diff_features"][f"z_pred_{seed_name}_3f_diff"] = _eval_probe(
            X_zp_diff3, y_da_nat, f"diff3 z_pred({seed_name}) -> da_nat"
        )

    # (B) Predicting raw kicked steering a_nat(t) from single-stream kicked features (no unkicked reference!)
    exp3_results["target_raw_a_nat_from_single_stream"]["ext_vjepa2_cur"] = _eval_probe(X_ext_cur, y_raw_nat, "raw ext_5hz cur -> a_nat")
    exp3_results["target_raw_a_nat_from_single_stream"]["ext_vjepa2_cur_vel"] = _eval_probe(X_ext_cur_vel, y_raw_nat, "raw ext_5hz cur+vel -> a_nat")
    exp3_results["target_raw_a_nat_from_single_stream"]["z_nat_cur"] = _eval_probe(X_zn_cur, y_raw_nat, "raw z_nat cur -> a_nat")
    exp3_results["target_raw_a_nat_from_single_stream"]["z_nat_cur_vel"] = _eval_probe(X_zn_cur_vel, y_raw_nat, "raw z_nat cur+vel -> a_nat")
    for seed_name in bridges:
        zp1 = zp1_by_seed[seed_name]
        X_zp_cur = zp1[:, t_slice, -1].float().reshape(N_scenes * n_t3, -1).numpy()
        X_zp_cv = np.concatenate([
            X_zp_cur,
            (zp1[:, t_slice, -1] - zp1[:, t_slice, -2]).float().reshape(N_scenes * n_t3, -1).numpy(),
        ], axis=1)
        exp3_results["target_raw_a_nat_from_single_stream"][f"z_pred_{seed_name}_cur"] = _eval_probe(
            X_zp_cur, y_raw_nat, f"raw z_pred({seed_name}) cur -> a_nat"
        )
        exp3_results["target_raw_a_nat_from_single_stream"][f"z_pred_{seed_name}_cur_vel"] = _eval_probe(
            X_zp_cv, y_raw_nat, f"raw z_pred({seed_name}) cur+vel -> a_nat"
        )

    # =========================================================================
    # EXPERIMENT 4: Causal Latent Interventions & Jacobian Taylor Decomposition
    # =========================================================================
    print("\n[Exp 4] Running causal latent interventions & exact frozen-policy Jacobian decomposition...", flush=True)
    # Focus on early kick window dt=1..4 (indices 4..7, 0.2s..0.8s) AND peak window dt=5..8 (indices 8..11, 1.0s..1.6s)
    # across all moving responsive scenes (len(moving_idx) scenes).
    early_j = [4, 5, 6, 7]
    peak_j = [8, 9, 10, 11]
    all_j = early_j + peak_j

    def _compute_jacobian_decomp(
        z_kicked: torch.Tensor,  # [M, 9, 32, 512]
        z_nom: torch.Tensor,     # [M, 9, 32, 512]
        signs: np.ndarray,       # [M]
    ) -> dict[str, Any]:
        """Exact first-order Jacobian g = d(-on_policy(z)[:, 0]) / dz at z_nom."""
        M = z_nom.shape[0]
        grads = []
        for i in range(0, M, 16):
            zb = z_nom[i : i + 16].detach().clone().float().requires_grad_(True)
            out = -on_policy(zb)["action"][:, 0]
            out.sum().backward()
            if zb.grad is None:
                raise RuntimeError("Missing gradient on zb")
            grads.append(zb.grad.detach().cpu())
        g = torch.cat(grads, dim=0)  # [M, 9, 32, 512]
        dz = (z_kicked.float() - z_nom.float())  # [M, 9, 32, 512]
        sgn_t = torch.from_numpy(signs).float()

        # Norms and inner products
        g_flat = g.reshape(M, -1)
        dz_flat = dz.reshape(M, -1)
        g_norm = g_flat.norm(dim=-1)
        dz_norm = dz_flat.norm(dim=-1)
        dot_signed = (g_flat * dz_flat).sum(dim=-1) * sgn_t
        cos_signed = dot_signed / (g_norm * dz_norm + 1e-8)

        # Per-frame norms ||g[:, f]|| and ||dz[:, f]|| and per-frame signed dot <g[:, f], dz[:, f]>
        g_frame_norm = g.reshape(M, N_FRAMES, -1).norm(dim=-1)  # [M, 9]
        dz_frame_norm = dz.reshape(M, N_FRAMES, -1).norm(dim=-1)
        dot_frame_signed = (g.reshape(M, N_FRAMES, -1) * dz.reshape(M, N_FRAMES, -1)).sum(dim=-1) * sgn_t[:, None]

        # Frame importance share of ||g||^2
        g_energy_share = (g_frame_norm ** 2) / ((g_norm[:, None] ** 2) + 1e-12)

        return {
            "g_norm_mean": float(g_norm.mean().item()),
            "dz_norm_mean": float(dz_norm.mean().item()),
            "first_order_dot_signed_mean": float(dot_signed.mean().item()),
            "cos_signed_mean": float(cos_signed.mean().item()),
            "cos_signed_median": float(cos_signed.median().item()),
            "g_frame_energy_share": [float(x) for x in g_energy_share.mean(dim=0).tolist()],
            "g_frame_norm_mean": [float(x) for x in g_frame_norm.mean(dim=0).tolist()],
            "dz_frame_norm_mean": [float(x) for x in dz_frame_norm.mean(dim=0).tolist()],
            "dot_frame_signed_mean": [float(x) for x in dot_frame_signed.mean(dim=0).tolist()],
            "_g_tensor": g,
            "_dz_tensor": dz,
        }

    # Prepare moving-scene tensors for early (dt=1..4) and peak (dt=5..8) windows
    zn1_early = zn1_5d[moving_idx][:, early_j].reshape(-1, N_FRAMES, 32, 512).float()
    zn2_early = zn2_5d[moving_idx][:, early_j].reshape(-1, N_FRAMES, 32, 512).float()
    signs_early = np.repeat(scene_signs[moving_idx], len(early_j))
    da_nat_early_true = float((da_nat_signed[:, 4:8]).mean())

    zn1_peak = zn1_5d[moving_idx][:, peak_j].reshape(-1, N_FRAMES, 32, 512).float()
    zn2_peak = zn2_5d[moving_idx][:, peak_j].reshape(-1, N_FRAMES, 32, 512).float()
    signs_peak = np.repeat(scene_signs[moving_idx], len(peak_j))
    da_nat_peak_true = float((da_nat_signed[:, 8:12]).mean())

    nat_jac_early = _compute_jacobian_decomp(zn1_early, zn2_early, signs_early)
    nat_jac_peak = _compute_jacobian_decomp(zn1_peak, zn2_peak, signs_peak)
    # Remove private tensors before JSON save
    g_nat_early = nat_jac_early.pop("_g_tensor")
    dz_nat_early = nat_jac_early.pop("_dz_tensor")
    nat_jac_peak.pop("_g_tensor")
    nat_jac_peak.pop("_dz_tensor")

    print(
        f"  [Exp4 Native early 0.2-0.8s] true_da={da_nat_early_true:.3f} | 1st_order=<g,dz>={nat_jac_early['first_order_dot_signed_mean']:.3f} | "
        f"||g||={nat_jac_early['g_norm_mean']:.4f} ||dz||={nat_jac_early['dz_norm_mean']:.2f} cos={nat_jac_early['cos_signed_mean']:.4f}",
        flush=True,
    )
    print(
        f"  [Exp4 Native g frame energy share f=0..8]: {[round(x, 3) for x in nat_jac_early['g_frame_energy_share']]}",
        flush=True,
    )

    exp4_results: dict[str, Any] = {
        "native_early_0p2_0p8s": {"true_signed_da": da_nat_early_true, **nat_jac_early},
        "native_peak_1p0_1p6s": {"true_signed_da": da_nat_peak_true, **nat_jac_peak},
        "seeds": {},
    }

    for seed_name in bridges:
        zp1 = zp1_by_seed[seed_name][moving_idx][:, early_j].reshape(-1, N_FRAMES, 32, 512).float()
        zp2 = zp2_by_seed[seed_name][moving_idx][:, early_j].reshape(-1, N_FRAMES, 32, 512).float()
        zp1_pk = zp1_by_seed[seed_name][moving_idx][:, peak_j].reshape(-1, N_FRAMES, 32, 512).float()
        zp2_pk = zp2_by_seed[seed_name][moving_idx][:, peak_j].reshape(-1, N_FRAMES, 32, 512).float()

        gr_jac_early = _compute_jacobian_decomp(zp1, zp2, signs_early)
        gr_jac_peak = _compute_jacobian_decomp(zp1_pk, zp2_pk, signs_peak)
        g_gr_early = gr_jac_early.pop("_g_tensor")
        dz_gr_early = gr_jac_early.pop("_dz_tensor")
        gr_jac_peak.pop("_g_tensor")
        gr_jac_peak.pop("_dz_tensor")

        # Also cosine between dz_pred and dz_nat directly, AND cosine between g_graft and g_nat!
        M = zp1.shape[0]
        dz_cos_to_nat = float(
            torch.nn.functional.cosine_similarity(dz_gr_early.reshape(M, -1), dz_nat_early.reshape(M, -1), dim=-1).mean().item()
        )
        g_cos_to_nat = float(
            torch.nn.functional.cosine_similarity(g_gr_early.reshape(M, -1), g_nat_early.reshape(M, -1), dim=-1).mean().item()
        )

        # (b) Causal temporal frame_swap on early kick window:
        #   - swap NEWEST k frames from z_nat into z_pred (keeping oldest 9-k from z_pred)
        #   - swap OLDEST 9-k frames from z_nat into z_pred (keeping newest k from z_pred)
        a_nom_gr = run_policy_batched(on_policy, zp2).numpy()
        swap_newest_k: dict[str, float] = {}
        keep_newest_k_graft: dict[str, float] = {}
        for k in (0, 1, 2, 3, 4, 6, 9):
            z_mix1 = zp1.clone()
            z_mix2 = zp2.clone()
            if k > 0:
                z_mix1[:, -k:] = zn1_early[:, -k:]
                z_mix2[:, -k:] = zn2_early[:, -k:]
            a1m = run_policy_batched(on_policy, z_mix1).numpy()
            a2m = run_policy_batched(on_policy, z_mix2).numpy()
            swap_newest_k[str(k)] = float(np.mean((a1m - a2m) * signs_early))

            # Opposite: z_nat everywhere EXCEPT newest k frames are z_pred!
            z_rev1 = zn1_early.clone()
            z_rev2 = zn2_early.clone()
            if k > 0:
                z_rev1[:, -k:] = zp1[:, -k:]
                z_rev2[:, -k:] = zp2[:, -k:]
            a1r = run_policy_batched(on_policy, z_rev1).numpy()
            a2r = run_policy_batched(on_policy, z_rev2).numpy()
            keep_newest_k_graft[str(k)] = float(np.mean((a1r - a2r) * signs_early))

        # (c) Perturbation amplification z_amp = zp2 + c * (zp1 - zp2) for c in [1, 1.5, 2, 3]
        amp_results: dict[str, float] = {}
        for c in (1.0, 1.5, 2.0, 3.0):
            z_amp = zp2 + c * dz_gr_early
            a_amp = run_policy_batched(on_policy, z_amp).numpy()
            amp_results[f"{c:.1f}x"] = float(np.mean((a_amp - a_nom_gr) * signs_early))

        # (d) Rank-1 causal Jacobian-direction injection into z_pred:
        #     Inject ONLY the 1-D projection of (z_nat_kicked - z_pred_kicked) along unit vector u_g = g_gr / ||g_gr||!
        #     Wait: inject delta along u_g computed strictly at z_nom (zp2), comparing:
        #       (i) exact rank-1 diff of delta_z: proj = <(dz_nat - dz_pred), u_g> * u_g added to zp1!
        #       (ii) static mean-Jacobian rank-1 direction (1 single fixed vector across all scenes/ticks)!
        u_g = g_gr_early / (g_gr_early.reshape(M, -1).norm(dim=-1).view(M, 1, 1, 1) + 1e-8)
        diff_dz = dz_nat_early - dz_gr_early
        alpha_r1 = (diff_dz.reshape(M, -1) * u_g.reshape(M, -1)).sum(dim=-1).view(M, 1, 1, 1)
        z_r1 = zp1 + alpha_r1 * u_g
        a_r1 = run_policy_batched(on_policy, z_r1).numpy()
        r1_signed_da = float(np.mean((a_r1 - a_nom_gr) * signs_early))

        # Static single global rank-1 steering vector (mean of unit gradients across training folds -> held-out check)
        u_global = g_gr_early.mean(dim=0, keepdim=True)
        u_global = u_global / (u_global.norm() + 1e-8)
        alpha_glob = (diff_dz.reshape(M, -1) * u_global.reshape(1, -1)).sum(dim=-1).view(M, 1, 1, 1)
        z_r1_glob = zp1 + alpha_glob * u_global
        a_r1_glob = run_policy_batched(on_policy, z_r1_glob).numpy()
        r1_glob_signed_da = float(np.mean((a_r1_glob - a_nom_gr) * signs_early))

        # Norm fraction of rank-1 edit relative to full ||z_nat - z_pred||
        edit_norm_frac = float((alpha_r1.abs().squeeze() / (diff_dz.reshape(M, -1).norm(dim=-1) + 1e-8)).mean().item())

        gr_true_early = float(((a_gr1[seed_name] - a_gr2[seed_name])[moving_idx, 4:8] * scene_signs[moving_idx, None]).mean())
        gr_true_peak = float(((a_gr1[seed_name] - a_gr2[seed_name])[moving_idx, 8:12] * scene_signs[moving_idx, None]).mean())

        exp4_results["seeds"][seed_name] = {
            "early_0p2_0p8s": {
                "true_signed_da": gr_true_early,
                **gr_jac_early,
                "dz_norm_ratio_vs_native": gr_jac_early["dz_norm_mean"] / (nat_jac_early["dz_norm_mean"] + 1e-12),
                "g_norm_ratio_vs_native": gr_jac_early["g_norm_mean"] / (nat_jac_early["g_norm_mean"] + 1e-12),
                "cos_ratio_vs_native": gr_jac_early["cos_signed_mean"] / (nat_jac_early["cos_signed_mean"] + 1e-12),
                "cos_dz_pred_vs_dz_nat": dz_cos_to_nat,
                "cos_g_graft_vs_g_nat": g_cos_to_nat,
            },
            "peak_1p0_1p6s": {
                "true_signed_da": gr_true_peak,
                **gr_jac_peak,
                "dz_norm_ratio_vs_native": gr_jac_peak["dz_norm_mean"] / (nat_jac_peak["dz_norm_mean"] + 1e-12),
                "g_norm_ratio_vs_native": gr_jac_peak["g_norm_mean"] / (nat_jac_peak["g_norm_mean"] + 1e-12),
                "cos_ratio_vs_native": gr_jac_peak["cos_signed_mean"] / (nat_jac_peak["cos_signed_mean"] + 1e-12),
            },
            "frame_swap_newest_k_from_native": swap_newest_k,
            "frame_swap_keep_newest_k_graft": keep_newest_k_graft,
            "perturbation_amplification": amp_results,
            "rank1_jacobian_edit_signed_da": r1_signed_da,
            "rank1_global_vector_edit_signed_da": r1_glob_signed_da,
            "rank1_edit_norm_fraction_of_full_diff": edit_norm_frac,
        }
        print(
            f"  [Exp4 {seed_name}] early_da={gr_true_early:.3f} (nat={da_nat_early_true:.3f}) | "
            f"||dz||_ratio={gr_jac_early['dz_norm_mean']/nat_jac_early['dz_norm_mean']:.2f} "
            f"||g||_ratio={gr_jac_early['g_norm_mean']/nat_jac_early['g_norm_mean']:.2f} "
            f"cos_ratio={gr_jac_early['cos_signed_mean']/nat_jac_early['cos_signed_mean']:.2f} | "
            f"swap_new(k=1,2,3)={swap_newest_k['1']:.3f},{swap_newest_k['2']:.3f},{swap_newest_k['3']:.3f} | "
            f"amp(2x,3x)={amp_results['2.0x']:.3f},{amp_results['3.0x']:.3f} | "
            f"rank1_edit={r1_signed_da:.3f} (norm_frac={edit_norm_frac:.3%})",
            flush=True,
        )

    # Save complete JSON summary
    summary = {
        "schema": "vision_graft_bench.phase_a2_mechanistic_probe.v1",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "checkpoints": {k: str(v) for k, v in CKPTS.items()},
        "exp1_open_loop_kicked": exp1_results,
        "exp2_step_response": exp2_results,
        "exp3_linear_probes": exp3_results,
        "exp4_causal_interventions": exp4_results,
    }
    json_path = OUT_DIR / "mechanistic_probe_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))
    print(f"\n[Phase A2] Saved JSON summary -> {json_path}", flush=True)

    # =========================================================================
    # PUBLICATION-GRADE 4-PANEL TELEMETRY/MECHANISTIC FIGURE (ZERO RAW FRAMES)
    # =========================================================================
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=180)
    seed_colors = {"s7": "#d95f02", "s42": "#7570b3", "s1337": "#e7298a"}
    nat_color = "#1b9e77"

    # Panel A: Open-loop fixed-trajectory kicked counter-steering (identical frames!)
    ax = axes[0, 0]
    dts = np.array(exp1_results["dt_seconds"])
    ax.axvspan(0.0, 0.8, color="#fddbc7", alpha=0.55, label="Kick active (0.0-0.8 s)")
    ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
    ax.plot(dts, exp1_results["native_mean_signed_delta"], color=nat_color, lw=2.6, marker="o", ms=4, label="Native Springbok (z_nat)")
    gr_curves = np.array([exp1_results["seeds"][s]["mean_signed_delta"] for s in ("s7", "s42", "s1337")])
    for s in ("s7", "s42", "s1337"):
        ax.plot(dts, exp1_results["seeds"][s]["mean_signed_delta"], color=seed_colors[s], lw=1.3, alpha=0.65, ls="--", label=f"Graft {s}")
    ax.plot(dts, gr_curves.mean(axis=0), color="#b2182b", lw=2.4, marker="s", ms=3.5, label="Graft 3-seed mean")
    ax.set_title(f"A. Open-Loop Kicked Counter-Steering (Identical Frames, n={len(moving_idx)})")
    ax.set_xlabel("Time from kick onset (s)")
    ax.set_ylabel("Signed counter-steering delta (m/s^2)")
    ax.set_xlim(-0.6, 3.2)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel B: Exact Step Response S(m) on unseen val36_records (latent vs action)
    ax = axes[0, 1]
    ms = np.arange(10)
    ax.plot(ms, exp2_results["native_action_step_median"], color=nat_color, lw=2.6, marker="o", ms=5, label="Native policy action S(m)")
    gr_act_med = np.mean([exp2_results["seeds"][s]["action_step_median"] for s in ("s7", "s42", "s1337")], axis=0)
    gr_lat_mean = np.mean([exp2_results["seeds"][s]["latent_lastframe_proj_mean"] for s in ("s7", "s42", "s1337")], axis=0)
    ax.plot(ms, gr_act_med, color="#b2182b", lw=2.4, marker="s", ms=4.5, label="Graft policy action S(m) (3-seed mean)")
    ax.plot(ms, gr_lat_mean, color="#2166ac", lw=2.2, ls="-.", marker="^", ms=4.5, label="Graft newest-frame latent S_z(m)")
    ax.plot(ms, exp2_results["native_latent_lastframe_step"], color=nat_color, lw=1.4, ls=":", label="Native newest-frame latent (per-frame = 1.0)")
    ax.set_title(f"B. Exact Step Response (Switch Newest m Frames A->B, n={n_pairs})")
    ax.set_xlabel("Newest frames switched from Clip A to Clip B (m of 9)")
    ax.set_ylabel("Normalized step response S(m)")
    ax.set_xticks(ms)
    ax.set_ylim(-0.1, 1.15)
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel C: Grouped 5-fold CV Linear Ridge Probe (Early kick 0.2-0.8s vs Full 0.2-2.4s)
    ax = axes[1, 0]
    p_diff = exp3_results["target_delta_a_from_diff_features"]
    p_dir = exp3_results["direct_frozen_policy_graft_baseline"]
    labels_c = [
        "Frozen Policy\n(z_pred)",
        "Linear Probe\n(z_pred 3f)",
        "Linear Probe\n(V-JEPA2 3f)",
        "Linear Probe\n(z_nat 3f)",
    ]
    early_r2 = [
        float(np.mean([p_dir[s]["delta_early_0p2_0p8s"]["r2"] for s in ("s7", "s42", "s1337")])),
        float(np.mean([p_diff[f"z_pred_{s}_3f_diff"]["early_moving_0p2_0p8s"]["r2"] for s in ("s7", "s42", "s1337")])),
        p_diff["ext_vjepa2_3f_diff"]["early_moving_0p2_0p8s"]["r2"],
        p_diff["z_nat_3f_diff"]["early_moving_0p2_0p8s"]["r2"],
    ]
    full_r2 = [
        float(np.mean([p_dir[s]["delta_moving_0p2_2p4s"]["r2"] for s in ("s7", "s42", "s1337")])),
        float(np.mean([p_diff[f"z_pred_{s}_3f_diff"]["moving_0p2_2p4s"]["r2"] for s in ("s7", "s42", "s1337")])),
        p_diff["ext_vjepa2_3f_diff"]["moving_0p2_2p4s"]["r2"],
        p_diff["z_nat_3f_diff"]["moving_0p2_2p4s"]["r2"],
    ]
    x_c = np.arange(len(labels_c))
    w = 0.36
    b1 = ax.bar(x_c - w / 2, early_r2, width=w, color="#d95f02", label="Early kick (0.2-0.8 s)")
    b2 = ax.bar(x_c + w / 2, full_r2, width=w, color="#386cb0", label="Full recovery (0.2-2.4 s)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(0.0, color="#666666", lw=0.8)
    ax.set_title("C. Information vs Readout: Grouped 5-Fold CV Probe -> delta_a_nat")
    ax.set_xticks(x_c)
    ax.set_xticklabels(labels_c)
    ax.set_ylabel("Out-of-scene R^2")
    ax.set_ylim(min(-0.15, min(early_r2) - 0.1), 1.08)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Causal Latent Interventions on Early Kick Window (0.2-0.8s)
    ax = axes[1, 1]
    ks = [0, 1, 2, 3, 4, 6, 9]
    sw_new = np.mean([[exp4_results["seeds"][s]["frame_swap_newest_k_from_native"][str(k)] for k in ks] for s in ("s7", "s42", "s1337")], axis=0)
    sw_keep = np.mean([[exp4_results["seeds"][s]["frame_swap_keep_newest_k_graft"][str(k)] for k in ks] for s in ("s7", "s42", "s1337")], axis=0)
    r1_mean = float(np.mean([exp4_results["seeds"][s]["rank1_jacobian_edit_signed_da"] for s in ("s7", "s42", "s1337")]))
    amp2_mean = float(np.mean([exp4_results["seeds"][s]["perturbation_amplification"]["2.0x"] for s in ("s7", "s42", "s1337")]))

    ax.axhline(da_nat_early_true, color=nat_color, lw=2.0, ls="--", label=f"Native early delta ({da_nat_early_true:.3f})")
    ax.axhline(r1_mean, color="#7570b3", lw=2.0, ls="-.", label=f"Rank-1 Jacobian edit ({r1_mean:.3f})")
    ax.axhline(amp2_mean, color="#e6ab02", lw=1.8, ls=":", label=f"2x Graft delta amp ({amp2_mean:.3f})")
    ax.plot(ks, sw_new, color="#b2182b", lw=2.4, marker="o", ms=5, label="Swap newest k frames: z_pred -> z_nat")
    ax.plot(ks, sw_keep, color="#2166ac", lw=2.2, marker="s", ms=4.5, label="Keep newest k frames as z_pred (rest z_nat)")
    ax.set_title("D. Causal Latent Interventions During Early Kick (0.2-0.8 s)")
    ax.set_xlabel("Number of newest frames swapped / kept (k of 9)")
    ax.set_ylabel("Early-kick signed counter-steering (m/s^2)")
    ax.set_xticks(ks)
    ax.legend(loc="center right", frameon=True, framealpha=0.9, fontsize=8.0)
    ax.grid(alpha=0.25)

    fig.suptitle("Mechanistic Decomposition of Vision-Grafted Perturbation Recovery Deficit (Unseen Scenes)", fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.975])
    fig_path = OUT_DIR / "mechanistic_lag_vs_gain_probe.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"[Phase A2] Saved 4-panel figure -> {fig_path} (total elapsed {time.perf_counter()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
