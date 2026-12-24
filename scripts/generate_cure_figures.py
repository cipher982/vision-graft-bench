#!/usr/bin/env python3
"""Generate public-safe (zero raw camera frames) Figures 6 and 7 for the zero-simulator cure and attribution.

Inputs (all committed JSONs under results/):
  - results/summary_step3_a2_3seed_dev60.json
  - results/summary_step3_ood_battery_6cond_s7_dev60.json
  - results/summary_step3_ood_small_3seed_dev60.json
  - results/summary_step3_ood_short_3seed_dev60.json
  - results/summary_step2_A0_s7_kick_dev60.json
  - results/summary_step2_B1_s7_dev60.json
  - results/summary_step0b_dagger88_dev60.json
  - results/step3_offline_assay_a2_3seed.json
  - results/step3b_offline_assay_a1_3seed.json
  - results/fig7_dev60_3scene_telemetry.json

Outputs:
  - docs/figures/fig6_dev60_zero_sim_cure_and_attribution.png
  - docs/figures/fig7_dev60_cure_synchronized_telemetry.png
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "docs" / "figures"
SEEDS = ("s7", "s42", "s1337")
SEED_MARKERS = {"s7": "o", "s42": "s", "s1337": "^"}


def _build_fig6() -> Path:
    s3 = json.loads((RESULTS / "summary_step3_a2_3seed_dev60.json").read_text(encoding="utf-8"))
    ood6 = json.loads((RESULTS / "summary_step3_ood_battery_6cond_s7_dev60.json").read_text(encoding="utf-8"))
    ood_small = json.loads((RESULTS / "summary_step3_ood_small_3seed_dev60.json").read_text(encoding="utf-8"))
    ood_short = json.loads((RESULTS / "summary_step3_ood_short_3seed_dev60.json").read_text(encoding="utf-8"))
    b1_d = json.loads((RESULTS / "summary_step2_B1_s7_dev60.json").read_text(encoding="utf-8"))
    dag_d = json.loads((RESULTS / "summary_step0b_dagger88_dev60.json").read_text(encoding="utf-8"))
    off_a2 = json.loads((RESULTS / "step3_offline_assay_a2_3seed.json").read_text(encoding="utf-8"))
    off_a1 = json.loads((RESULTS / "step3b_offline_assay_a1_3seed.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)
    fig.patch.set_facecolor("white")

    # ---- Panel A: 3-Seed Closed-Loop 10 Hz dev-60 Cure & Attribution Ladder ----
    p3 = s3["pooled_3seed_all60"]
    a1_attr = s3["step3b_a1_3seed_attribution"]
    nat_nom = p3["native_nom_mean"]
    nat_kick = p3["native_kick_live_mean"]

    labels_a = ["Base\n(3-seed)", "A1: Yaw-Twins\nData-Only\n(3-seed)", "A2: Yaw-Twins\n+ Diff Loss\n(3-seed)", "Native\nSpringbok\n(10 Hz)"]
    nom_vals = [p3["base_3seed_nom_mean"], a1_attr["A1_3seed_nom_mean"], p3["A2_3seed_nom_mean"], nat_nom]
    kick_vals = [p3["base_3seed_kick_live_mean"], a1_attr["A1_3seed_kick_live_mean"], p3["A2_3seed_kick_live_mean"], nat_kick]

    x = np.arange(len(labels_a))
    w = 0.35
    b_nom = ax1.bar(x - w / 2, nom_vals, w, color="#4C78A8", alpha=0.88, edgecolor="#222222", linewidth=0.8, label="Nominal (no kick)")
    b_kick = ax1.bar(x + w / 2, kick_vals, w, color="#E45756", alpha=0.90, edgecolor="#222222", linewidth=0.8, label="KickPulse Live")

    # Overlay individual seed dots for Base, A1, A2 and track per-bar peaks for non-overlapping labels
    nom_peaks = list(nom_vals)
    kick_peaks = list(kick_vals)
    for idx, arm_key in enumerate(("base", "A1", "A2")):
        for j, s in enumerate(SEEDS):
            off = (j - 1) * 0.055
            if arm_key == "base":
                vn = s3["base_per_seed_summary"][s]["nom"]["mean_score"]
                vk = s3["base_per_seed_summary"][s]["kick_live"]["mean_score"]
            elif arm_key == "A1":
                vn = a1_attr["per_seed"][s]["nom_all60"]["mean_score"]
                vk = a1_attr["per_seed"][s]["kick_live_all60"]["mean_score"]
            else:
                vn = s3["A2_per_seed"][s]["summary_all60"]["nom"]["mean_score"]
                vk = s3["A2_per_seed"][s]["summary_all60"]["kick_live"]["mean_score"]
            nom_peaks[idx] = max(nom_peaks[idx], vn)
            kick_peaks[idx] = max(kick_peaks[idx], vk)
            ax1.scatter(x[idx] - w / 2 + off, vn, marker=SEED_MARKERS[s], s=22, color="#111111", zorder=5)
            ax1.scatter(x[idx] + w / 2 + off, vk, marker=SEED_MARKERS[s], s=22, color="#111111", zorder=5)

    # Reference dashed lines for single-seed simulator-trained comparators
    dag_k = dag_d["summary_all60"]["dagger88_s42_kick"]["mean_score"]
    b1_k = b1_d["summary_all60"]["B1_s7_kick"]["mean_score"]
    ax1.axhline(dag_k, color="#72B7B2", linestyle="--", linewidth=1.2, label=f"Sim-DAgger s42 kick ({dag_k:.3f})")
    ax1.axhline(b1_k, color="#B279A2", linestyle=":", linewidth=1.3, label=f"B1 Sim-Paired s7 kick ({b1_k:.3f})")

    for rect, v, pk in zip(b_nom, nom_vals, nom_peaks):
        ax1.text(rect.get_x() + rect.get_width() / 2, pk + 0.022, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#2B4C7E")
    for rect, v, pk in zip(b_kick, kick_vals, kick_peaks):
        ax1.text(rect.get_x() + rect.get_width() / 2, pk + 0.022, f"{v:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9E2A2B")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, fontsize=8.5)
    ax1.set_ylim(0.0, 0.96)
    ax1.set_ylabel("Closed-loop AlpaSim score (dev-60, n=60)")
    ax1.set_title("A. Zero-Sim Cure & A1 Attribution (dev-60 10 Hz)")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)
    ax1.text(
        0.98, 0.03,
        "A2 vs Base kick: +0.188 (p=0.00015)\nA2 vs A1 kick: +0.044 (3/3 seeds, p=0.101)\nRatio drop (Nom-Kick): +34.6 -> +7.5 pp",
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor="#D6A954", linewidth=0.9),
    )

    # ---- Panel B: Mechanistic Bridge (Offline cos(dz,g) vs Closed-Loop Onset Latency) ----
    arms_b = ["Base\n(3-seed)", "A1\n(Data-Only)", "A2\n(+ Diff Loss)"]
    xb = np.arange(len(arms_b))

    base_cos = [off_a2["models"][f"base_{s}"]["moving_early_0p2_0p8s"]["cos_dz_g_signed"] for s in SEEDS]
    a1_cos = [off_a1["models"][f"A1_{s}"]["moving_early_0p2_0p8s"]["cos_dz_g_signed"] for s in SEEDS]
    a2_cos = [off_a2["models"][f"A2_{s}"]["moving_early_0p2_0p8s"]["cos_dz_g_signed"] for s in SEEDS]
    cos_means = [float(np.mean(base_cos)), float(np.mean(a1_cos)), float(np.mean(a2_cos))]

    nat_lat = s3["native_reference_all60"]["mean_censored_latency_ticks"]
    # Load Base per-seed censored latency from committed m26 summaries
    base_lats = []
    for s in SEEDS:
        m26 = json.loads((RESULTS / f"summary_m26_10hz_kick_{s}_dev60.json").read_text(encoding="utf-8"))
        base_lats.append(float(m26["trajectory_control_all"]["kick_graft_live"]["mean_censored_latency_ticks"]))
    a1_lats = [float(a1_attr["per_seed"][s]["telemetry_m26_all60"]["mean_censored_latency_ticks"]) for s in SEEDS]
    a2_lats = [float(s3["A2_per_seed"][s]["telemetry_m26_all60"]["kick_live"]["mean_censored_latency_ticks"]) for s in SEEDS]
    lat_excess_means = [float(np.mean(base_lats) - nat_lat), float(np.mean(a1_lats) - nat_lat), float(np.mean(a2_lats) - nat_lat)]

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)

    wb = 0.34
    bars_cos = ax2.bar(xb - wb / 2, cos_means, wb, color="#2A9D8F", alpha=0.88, edgecolor="#222222", linewidth=0.8, label="Offline early cos(dz, g)")
    bars_lat = ax2_r.bar(xb + wb / 2, lat_excess_means, wb, color="#F4A261", alpha=0.90, edgecolor="#222222", linewidth=0.8, label="Closed-loop onset delay vs Nat (ticks)")

    cos_peaks = list(cos_means)
    lat_peaks = list(lat_excess_means)
    for idx, (c_list, l_list) in enumerate(((base_cos, base_lats), (a1_cos, a1_lats), (a2_cos, a2_lats))):
        for j, s in enumerate(SEEDS):
            off = (j - 1) * 0.05
            ax2.scatter(xb[idx] - wb / 2 + off, c_list[j], marker=SEED_MARKERS[s], s=22, color="#111111", zorder=6)
            ax2_r.scatter(xb[idx] + wb / 2 + off, l_list[j] - nat_lat, marker=SEED_MARKERS[s], s=22, color="#111111", zorder=6)
            cos_peaks[idx] = max(cos_peaks[idx], c_list[j])
            lat_peaks[idx] = max(lat_peaks[idx], l_list[j] - nat_lat)

    ax2.axhline(0.024, color="#2A9D8F", linestyle="--", linewidth=1.1, alpha=0.85, label="Native offline cos(dz, g) (~0.024)")
    ax2_r.axhline(2.0, color="#C85A17", linestyle=":", linewidth=1.3, label="Target <= +2.0 ticks (A1: 0/3, A2: 3/3)")

    for rect, v, pk in zip(bars_cos, cos_means, cos_peaks):
        y_txt = max(pk, 0.0) + 0.0020
        ax2.text(rect.get_x() + rect.get_width() / 2, y_txt, f"{v:+.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1D6F65")
    for rect, v, pk in zip(bars_lat, lat_excess_means, lat_peaks):
        ax2_r.text(rect.get_x() + rect.get_width() / 2, pk + 0.22, f"+{v:.2f}t", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#A34912")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(arms_b, fontsize=8.5)
    ax2.set_ylim(-0.006, 0.064)
    ax2_r.set_ylim(0.0, 7.6)
    ax2.set_ylabel("Offline early Jacobian alignment cos(dz, g)", color="#1D6F65")
    ax2_r.set_ylabel("Closed-loop censored onset delay vs Native (ticks)", color="#A34912")
    ax2.set_title("B. Mechanism: Early Alignment Cuts Reaction Lag")
    ax2.grid(axis="y", alpha=0.22)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7.3, frameon=True, framealpha=0.95)

    # ---- Panel C: 6-Condition Held-Out Closed-Loop Kick Battery ----
    hs = s3["halfsine_3seed_dev60"]["A2_vs_base_3seed_boot"]
    sm = ood_small["pooled_3seed_all60"]["A2_vs_base_3seed_boot"]
    sh = ood_short["pooled_3seed_all60"]["A2_vs_base_3seed_boot"]
    c6 = ood6["conditions"]

    cond_rows = [
        ("Half-Sine 1.2s\n(3-seed)", hs["mean_diff"], hs["ci95_lo"], hs["ci95_hi"], True, hs["p_signflip_perm"]),
        ("Late t0=6.9s\n(s7)", c6["ood_t69"]["diff_all60"], c6["ood_t69"]["ci95_all60"][0], c6["ood_t69"]["ci95_all60"][1], False, c6["ood_t69"]["p_all60"]),
        ("Mid t0=4.7s\n(s7)", c6["ood_t47"]["diff_all60"], c6["ood_t47"]["ci95_all60"][0], c6["ood_t47"]["ci95_all60"][1], False, c6["ood_t47"]["p_all60"]),
        ("Short 0.4s\n(3-seed)", sh["mean_diff"], sh["ci95_lo"], sh["ci95_hi"], True, sh["p_signflip_perm"]),
        ("Hard 2.0 m/s^2\n(s7)", c6["ood_large"]["diff_all60"], c6["ood_large"]["ci95_all60"][0], c6["ood_large"]["ci95_all60"][1], False, c6["ood_large"]["p_all60"]),
        ("Small 0.75 m/s^2\n(3-seed)", sm["mean_diff"], sm["ci95_lo"], sm["ci95_hi"], True, sm["p_signflip_perm"]),
    ]
    yc = np.arange(len(cond_rows))
    diffs = [r[1] for r in cond_rows]
    err_lo = [r[1] - r[2] for r in cond_rows]
    err_hi = [r[3] - r[1] for r in cond_rows]
    colors_c = ["#2A9D8F" if r[4] else "#6C8EBF" for r in cond_rows]

    ax3.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    ax3.barh(yc, diffs, height=0.56, color=colors_c, alpha=0.88, edgecolor="#222222", linewidth=0.8)
    ax3.errorbar(diffs, yc, xerr=[err_lo, err_hi], fmt="none", ecolor="#111111", elinewidth=1.2, capsize=3.5, zorder=5)

    for i, (_, dval, _, hi, is_3s, pval) in enumerate(cond_rows):
        star = "**" if pval < 0.01 else ("*" if pval < 0.05 else "")
        ax3.text(max(hi, dval) + 0.008, i, f"{dval:+.3f}{star}", va="center", ha="left", fontsize=8.0, fontweight="bold")

    ax3.set_yticks(yc)
    ax3.set_yticklabels([r[0] for r in cond_rows], fontsize=8.3)
    ax3.invert_yaxis()
    ax3.set_xlim(-0.06, 0.35)
    ax3.set_xlabel("Paired closed-loop score gain: A2 - Base (95% CI)")
    ax3.set_title("C. Varied Kick Settings (Mixed 3-Seed / s7; 2/6 Holm)")
    ax3.grid(axis="x", alpha=0.25)

    # Custom legend for Panel C
    from matplotlib.patches import Patch
    ax3.legend(
        handles=[
            Patch(facecolor="#2A9D8F", edgecolor="#222222", label="3-seed pooled (n=60)"),
            Patch(facecolor="#6C8EBF", edgecolor="#222222", label="Single-seed s7 (n=60)"),
        ],
        loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92,
    )

    fig.suptitle(
        "Zero-Simulator Cure via Pure-Yaw Counterfactual Twins & Paired Differential Distillation (dev-60, 10 Hz)",
        fontsize=12.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "fig6_dev60_zero_sim_cure_and_attribution.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def _signed_lat_error_vs_nom(poses_k: np.ndarray, poses_nom: np.ndarray, kick_sign: float) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    L = min(len(poses_k), len(poses_nom))
    pk = poses_k[:L]
    pn = poses_nom[:L]
    dx = pk[:, 0] - pn[:, 0]
    dy = pk[:, 1] - pn[:, 1]
    yaw = pn[:, 2]
    lat_left = -np.sin(yaw) * dx + np.cos(yaw) * dy
    signed_err = lat_left * kick_sign
    x0, y0, th0 = pn[30, 0], pn[30, 1], pn[30, 2]
    c0, s0 = math.cos(th0), math.sin(th0)
    rx = pk[:, 0] - x0
    ry = pk[:, 1] - y0
    lon = c0 * rx + s0 * ry
    lat = (-s0 * rx + c0 * ry) * kick_sign
    return signed_err, (lon, lat)


def _build_fig7() -> Path:
    data = json.loads((RESULTS / "fig7_dev60_3scene_telemetry.json").read_text(encoding="utf-8"))
    scenes = [
        ("clipgt-c6c01d25-ff8a-4cc3-9d33-27598d48dd90", "Scene 1 (dev-60): Prior Delayed Onset"),
        ("clipgt-96eb4700-3f26-4629-86df-7e736935f51d", "Scene 2 (dev-60): Prior Late Counter-Steer"),
        ("clipgt-a95fd3b2-ae3e-4c4a-8e24-f543bb0e3db0", "Scene 3 (dev-60): Live Feedback vs Blind Replay"),
    ]
    arms = data["arms"]

    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, axes = plt.subplots(3, 3, figsize=(15.5, 11.2), dpi=200)
    fig.patch.set_facecolor("white")

    def _sign_for_scene(scene_id: str) -> float:
        h = int(hashlib.sha256(scene_id.encode("utf-8")).hexdigest()[:8], 16)
        return 1.0 if (h % 2 == 0) else -1.0

    styles = [
        ("kick_A2_s7", "nom_A2_s7", "A2 Zero-Sim Cure (s7)", "#1B9E77", "-", 2.3),
        ("kick_A1_s7", "nom_A1_s7", "A1 Yaw-Twins Only (s7)", "#377EB8", "-.", 2.0),
        ("kick_B1_s7", "nom_B1_s7", "B1 Sim-Paired Ref (s7)", "#984EA3", "--", 1.8),
        ("kick_A2_s7_replay", "nom_A2_s7", "A2 Blind Replay Control (s7)", "#7F7F7F", ":", 1.9),
    ]

    for col, (sid, title) in enumerate(scenes):
        ref_nom = np.asarray(arms["nom_A2_s7"][sid]["ego_pose_xyyaw"], dtype=np.float64)
        ksign = _sign_for_scene(sid)

        # Row 0: 2D trajectory from t0=30..75
        ax0, ax1, ax2 = axes[0, col], axes[1, col], axes[2, col]
        _, (nom_lon, nom_lat) = _signed_lat_error_vs_nom(ref_nom, ref_nom, ksign)
        ax0.plot(nom_lon[25:75], nom_lat[25:75], color="#222222", linestyle="--", linewidth=1.4, label="Nominal path (A2)")
        ax0.scatter([0.0], [0.0], color="#B2182B", s=45, zorder=6, label="Kick onset (t=0 s)")

        for k_arm, n_arm, lbl, color, ls, lw in styles:
            kd = arms[k_arm][sid]
            nd = arms[n_arm][sid]
            pk = np.asarray(kd["ego_pose_xyyaw"], dtype=np.float64)
            pn = np.asarray(nd["ego_pose_xyyaw"], dtype=np.float64)
            ak = np.asarray(kd["policy_lat_accel"], dtype=np.float64)
            an = np.asarray(nd["policy_lat_accel"], dtype=np.float64)

            L = min(len(pk), len(pn), len(ak), len(an))
            end_i = min(L, 76)
            sl = slice(20, end_i)
            t_rel = (np.arange(L) - 30) * 0.1

            # Signed cross-track error vs own nominal trajectory (exact 0.0 pre-kick!)
            s_err, (lon, lat) = _signed_lat_error_vs_nom(pk, pn, ksign)
            # Counter-steering lateral acceleration relative to own nominal (positive = opposing kick)
            dlat_a = (ak[:L] - an[:L]) * (-ksign)

            ax0.plot(lon[25:end_i], lat[25:end_i], color=color, linestyle=ls, linewidth=lw, label=lbl)
            ax1.plot(t_rel[sl], dlat_a[sl], color=color, linestyle=ls, linewidth=lw, label=lbl)
            ax2.plot(t_rel[sl], s_err[sl], color=color, linestyle=ls, linewidth=lw, label=lbl)

        ax0.set_title(title)
        ax0.set_xlabel("Longitudinal travel from kick (m)")
        if col == 0:
            ax0.set_ylabel("Lateral offset in kick dir (m)")
        ax0.grid(alpha=0.25)

        for ax_t in (ax1, ax2):
            ax_t.axvspan(0.0, 0.8, color="#FDEBD0", alpha=0.75, zorder=0)
            ax_t.axhline(0.0, color="#666666", linestyle=":", linewidth=0.9)
            ax_t.set_xlim(-1.0, 4.5)
            ax_t.grid(alpha=0.25)

        ax1.set_xlabel("Time from kick onset (s)")
        ax2.set_xlabel("Time from kick onset (s)")
        if col == 0:
            ax1.set_ylabel("Signed counter-steering (m/s^2)")
            ax2.set_ylabel("Time-sync cross-track offset (m)")

        if col == 2:
            ax0.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Synchronized 10 Hz Recovery Telemetry on 3 Declared dev-60 Scenes: Zero-Sim Cure (A2) vs A1, B1 & Replay",
        fontsize=12.0, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = FIG_DIR / "fig7_dev60_cure_synchronized_telemetry.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def main() -> None:
    p6 = _build_fig6()
    p7 = _build_fig7()
    print(f"Generated {p6}")
    print(f"Generated {p7}")


if __name__ == "__main__":
    main()
