#!/usr/bin/env python3
"""Aggregate Milestone 2.6 Phase A: 10 Hz (dual_phase) 3-seed KickPulse, censored latency, and authenticated 5 Hz vs 10 Hz contrast."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.vision_bridge_bench.homotopy_driver import KickPulse
from experiments.vision_bridge_bench.split_guard import load_protected_splits, scene_list_sha256
from scripts.aggregate_results import _extract_bool_passed, compare_arms, load_arm_rollouts, paired_bootstrap_ci, summarize_rollouts
from scripts.analyze_kick_recovery import (
    REGISTERED_GRAFT_SEED_SHA256S,
    REGISTERED_KICK_SPEC,
    REGISTERED_NATIVE_PASS48_SHA256,
    _compare_dump_arms,
    _compute_ratios_vs_native,
    _evaluate_registered_adjudication,
    _exact_sign_test,
    _kick_sig_from_pulse,
    _load_gate2_approved_snapshot,
    _load_registered_native_pass48,
    _paired_ratio_bootstrap_ci,
    _require_sha256_hex,
    _validate_registered_conditioning,
    _verify_local_manifests_sha256,
    analyze_kick_recovery_cli,
)

SEEDS = ("s7", "s42", "s1337")
ARCHIVED_5HZ_NOM_PREFIXES = {
    "s7": "m25_nom_mv962_s7",
    "s1337": "vgb_mv962_s1337_16k_match",
}
ARCHIVED_5HZ_KICK_PREFIXES = {
    "s7": "m25_kick_mv962_s7_live",
}
PINNED_ARCHIVED_5HZ_SHARD_SHA256 = {
    "dev60rem_m25_nom_mv962_s7_g0": "f3bbbe797676654b81acebd8d19a2395c4714c05945f17b7172cb4d970d2303b",
    "dev60rem_m25_nom_mv962_s7_g1": "df0c13537448a1b6db43e51542c9c160c0084690c49a6e20074642bd2d655daa",
    "m020_m25_nom_mv962_s7_g0": "58dc3c2063d3c708dfaa1750e5b643516f92c212422b086cccb51943da20d243",
    "m020_m25_nom_mv962_s7_g1": "c2b0d755a8018ac770dc5cd64a79ca9509e0fc7ffb70d2c4de794c730c19ef24",
    "dev60rem_vgb_mv962_s1337_16k_match_g0": "566829af8893152d1515cce273ead83828949444db42c4e6251f9f0d430f59b5",
    "dev60rem_vgb_mv962_s1337_16k_match_g1": "708f1c183ee8766a2ce012744eb1ab7899eaffbe516caa10fbb8f883271bda4c",
    "m020_vgb_mv962_s1337_16k_match_g0": "0d61bbf785594cf7660db1a6adc62a2e1ccc2589d5ef0452a0420a111edc6875",
    "m020_vgb_mv962_s1337_16k_match_g1": "dd67725d70b25e4318bce22ad4b01c5931e84e2a48e248c30b87faa0c7ef7808",
    "dev60rem_m25_kick_mv962_s7_live_g0": "21d0addbe8a7f0e5a39ecb712d1f8154b00746e80f089cb74ce60fa816cf2c00",
    "dev60rem_m25_kick_mv962_s7_live_g1": "832d9bfe9035e1943e05c4607eaf2dc8788dc314ddc5fcc42bd3df6c9b925cd5",
    "m020_m25_kick_mv962_s7_live_g0": "061843b6abd9b69a8646b28b49e2f38db59041673ab9aa897150f7db8fcde599",
    "m020_m25_kick_mv962_s7_live_g1": "4ca8532999b160a4f21d89568da94f49ec4efbbd5aa14b02fb7bd8638839d870",
}


def _dev60_dirs(runs_root: Path, prefix: str) -> list[Path]:
    return [
        runs_root / f"dev60rem_{prefix}_g0",
        runs_root / f"dev60rem_{prefix}_g1",
        runs_root / f"m020_{prefix}_g0",
        runs_root / f"m020_{prefix}_g1",
    ]


def _load_authenticated_5hz_arm(
    runs_root: Path,
    prefix: str,
    *,
    expected_ckpt_sha: str,
    expected_kick_spec: str,
    expected_scenes: set[str],
) -> dict[str, dict[str, Any]]:
    """Fail-closed loader for archived 5 Hz single_phase arms scoring directly from single-read SHA-authenticated root bytes."""
    dirs = _dev60_dirs(runs_root, prefix)
    want_kick = _kick_sig_from_pulse(KickPulse.parse(expected_kick_spec))
    by_scene: dict[str, dict[str, Any]] = {}
    for d in dirs:
        if d.name not in PINNED_ARCHIVED_5HZ_SHARD_SHA256:
            raise RuntimeError(f"Unpinned archived 5 Hz shard {d.name!r} (refusing unauthenticated load)")
        nested_res = d / "sim" / "aggregate" / "results-summary.json"
        if nested_res.exists():
            raise RuntimeError(f"Refusing archived 5 Hz shard {d} with unexpected nested {nested_res}")
        mp = d / "run_meta.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Missing archived 5 Hz run_meta.json in {d} (refusing silent skip)")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if str(meta.get("mode", "")).strip().lower() != "bridge_eval":
            raise RuntimeError(f"Archived 5 Hz arm {d} mode={meta.get('mode')!r} != 'bridge_eval'")
        if str(meta.get("ext_mode", "")).strip().lower() != "matched":
            raise RuntimeError(f"Archived 5 Hz arm {d} ext_mode={meta.get('ext_mode')!r} != 'matched'")
        if str(meta.get("cadence", "")).strip().lower() != "single_phase":
            raise RuntimeError(f"Archived 5 Hz arm {d} cadence={meta.get('cadence')!r} != 'single_phase'")
        if str(meta.get("rig_canon", "")).strip().lower() != "modelview":
            raise RuntimeError(f"Archived 5 Hz arm {d} rig_canon={meta.get('rig_canon')!r} != 'modelview'")
        if meta.get("use_tele") is not False:
            raise RuntimeError(f"Archived 5 Hz arm {d} use_tele={meta.get('use_tele')!r} != False")
        if str(meta.get("ckpt_sha256", "")).strip().lower() != expected_ckpt_sha.lower():
            raise RuntimeError(
                f"Archived 5 Hz arm {d} ckpt_sha256={meta.get('ckpt_sha256')!r} != {expected_ckpt_sha!r}"
            )
        got_kick = _kick_sig_from_pulse(KickPulse.parse(str(meta.get("kick_spec", ""))))
        if got_kick != want_kick:
            raise RuntimeError(f"Archived 5 Hz arm {d} kick_spec={meta.get('kick_spec')!r} != {expected_kick_spec!r}")
        res_p = d / "results-summary.json"
        if not res_p.is_file():
            raise FileNotFoundError(f"Missing archived 5 Hz results-summary.json in {d}")
        raw_bytes = res_p.read_bytes()
        got_rsha = hashlib.sha256(raw_bytes).hexdigest()
        pinned_sha = PINNED_ARCHIVED_5HZ_SHARD_SHA256[d.name]
        if got_rsha != pinned_sha:
            raise RuntimeError(
                f"Archived 5 Hz arm {d} results-summary.json SHA mismatch vs pinned archive: {got_rsha} != {pinned_sha}"
            )
        meta_rsha = str(meta.get("results_summary_sha256", "")).strip()
        if meta_rsha and got_rsha != meta_rsha:
            raise RuntimeError(f"Archived 5 Hz arm {d} results_summary_sha256 mismatch vs run_meta.json")
        # Parse rollouts strictly from the exact authenticated bytes read above (never re-reading or delegating to nested paths!)
        data = json.loads(raw_bytes.decode("utf-8"))
        rollouts = data.get("rollouts")
        if not isinstance(rollouts, list) or not rollouts:
            raise RuntimeError(f"Archived 5 Hz arm {d} missing rollouts list")
        meta_scenes = [str(x) for x in meta.get("scenes", [])]
        if not meta_scenes or len(meta_scenes) != len(set(meta_scenes)):
            raise RuntimeError(f"Archived 5 Hz arm {d} invalid scenes list in run_meta.json")
        dir_ids: list[str] = []
        for r in rollouts:
            cid = str(r["clipgt_id"])
            dir_ids.append(cid)
            if cid in by_scene:
                raise RuntimeError(f"Duplicate archived 5 Hz scene {cid} across {dirs}")
            by_scene[cid] = r
        if len(dir_ids) != len(set(dir_ids)) or sorted(dir_ids) != sorted(meta_scenes):
            raise RuntimeError(f"Archived 5 Hz arm {d} rollout scenes mismatch run_meta.json scenes")
    if set(by_scene) != set(expected_scenes):
        raise RuntimeError(
            f"Archived 5 Hz arm {prefix!r} scenes mismatch expected split: "
            f"missing={sorted(set(expected_scenes) - set(by_scene))[:5]}, "
            f"extra={sorted(set(by_scene) - set(expected_scenes))[:5]}"
        )
    return by_scene


def _require_strict_bool(val: Any, label: str) -> bool:
    if type(val) is not bool:
        raise ValueError(f"{label} must be strict bool, got {val!r} ({type(val).__name__})")
    return val


def _require_exact_int(val: Any, label: str) -> int:
    if type(val) is bool or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{label} must be exact int (non-bool), got {val!r} ({type(val).__name__})")
    return int(val)


def _require_finite_num(val: Any, label: str) -> float:
    if type(val) is bool or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{label} must be finite non-bool number, got {val!r} ({type(val).__name__})")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{label} must be finite, got {val!r}")
    return fv


def _strict_equal(a: Any, b: Any) -> bool:
    """Type-strict recursive equality (rejecting Python's `1 == True` and `0 == False` coercion)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_strict_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_strict_equal(x, y) for x, y in zip(a, b))
    return a == b


def compute_3seed_pooled_summary(
    *,
    per_seed_summaries: dict[str, dict[str, Any]],
    nom_nat: dict[str, dict[str, Any]],
    kick_nat_live: dict[str, dict[str, Any]],
    kick_nat_rep: dict[str, dict[str, Any]],
    nom_gr: dict[str, dict[str, dict[str, Any]]],
    kick_gr_live: dict[str, dict[str, dict[str, Any]]],
    kick_gr_rep: dict[str, dict[str, dict[str, Any]]],
    archived_5hz_nom: dict[str, dict[str, dict[str, Any]]],
    archived_5hz_kick: dict[str, dict[str, dict[str, Any]]],
    dev60: list[str],
    cond48: list[str],
) -> dict[str, Any]:
    """Pure function computing complete 3-seed 10 Hz adjudication, pooled steering/censored-latency ratios, and authenticated 5 Hz contrasts."""
    if len(dev60) != 60 or len(set(dev60)) != 60:
        raise ValueError(f"Expected 60 unique dev60 scenes, got {len(dev60)}")
    if len(cond48) != 48 or len(set(cond48)) != 48 or not set(cond48).issubset(set(dev60)):
        raise ValueError(f"Expected 48 unique cond48 scenes inside dev60, got {len(cond48)}")
    for s in SEEDS:
        adj = per_seed_summaries[s].get("adjudication")
        if not isinstance(adj, dict):
            raise ValueError(f"Per-seed summary {s} missing adjudication dict")
        _require_strict_bool(adj.get("native_sanity_gate_pass"), f"{s}.adjudication.native_sanity_gate_pass")
        _require_strict_bool(adj.get("graft_feedback_proof_pass"), f"{s}.adjudication.graft_feedback_proof_pass")

    def _pool_stats(scenes: list[str]) -> dict[str, Any]:
        nat_nom_s = [float(nom_nat[c]["score"]) for c in scenes]
        nat_kl_s = [float(kick_nat_live[c]["score"]) for c in scenes]
        nat_kr_s = [float(kick_nat_rep[c]["score"]) for c in scenes]
        gr_nom_per_seed = {s: float(np.mean([nom_gr[s][c]["score"] for c in scenes])) for s in SEEDS}
        gr_kl_per_seed = {s: float(np.mean([kick_gr_live[s][c]["score"] for c in scenes])) for s in SEEDS}
        gr_kr_per_seed = {s: float(np.mean([kick_gr_rep[s][c]["score"] for c in scenes])) for s in SEEDS}
        gr_nom_scene_mean = [float(np.mean([nom_gr[s][c]["score"] for s in SEEDS])) for c in scenes]
        gr_kl_scene_mean = [float(np.mean([kick_gr_live[s][c]["score"] for s in SEEDS])) for c in scenes]
        gr_kr_scene_mean = [float(np.mean([kick_gr_rep[s][c]["score"] for s in SEEDS])) for c in scenes]

        # Pooled 3-seed counter-steering & right-censored response latency (non-responders right-censored at 31 ticks = >3.0s)
        nat_pcs = per_seed_summaries["s7"]["per_scene_control_summary"]["kick_native_live"]
        nat_lat_s = [float(nat_pcs[c]["mean_counter_lat_accel_3s"]) for c in scenes]
        nat_cens_s = [float(nat_pcs[c]["censored_latency_ticks"]) for c in scenes]
        nat_resp = [int(nat_pcs[c]["counter_latency_ticks"]) for c in scenes if int(nat_pcs[c]["counter_latency_ticks"]) > 0]

        gr_lat_per_seed: dict[str, float] = {}
        gr_cens_med_per_seed: dict[str, float] = {}
        gr_cens_mean_per_seed: dict[str, float] = {}
        gr_resp_med_per_seed: dict[str, float | None] = {}
        gr_lat_by_seed_scene: dict[str, list[float]] = {}
        gr_cens_by_seed_scene: dict[str, list[float]] = {}
        for s in SEEDS:
            gpcs = per_seed_summaries[s]["per_scene_control_summary"]["kick_graft_live"]
            ls = [float(gpcs[c]["mean_counter_lat_accel_3s"]) for c in scenes]
            cs = [float(gpcs[c]["censored_latency_ticks"]) for c in scenes]
            rs = [int(gpcs[c]["counter_latency_ticks"]) for c in scenes if int(gpcs[c]["counter_latency_ticks"]) > 0]
            gr_lat_by_seed_scene[s] = ls
            gr_cens_by_seed_scene[s] = cs
            gr_lat_per_seed[s] = float(np.mean(ls))
            gr_cens_med_per_seed[s] = float(np.median(cs))
            gr_cens_mean_per_seed[s] = float(np.mean(cs))
            gr_resp_med_per_seed[s] = float(np.median(rs)) if rs else None

        gr_lat_scene_mean = [float(np.mean([gr_lat_by_seed_scene[s][i] for s in SEEDS])) for i in range(len(scenes))]
        gr_cens_scene_mean = [float(np.mean([gr_cens_by_seed_scene[s][i] for s in SEEDS])) for i in range(len(scenes))]
        nat_nom_m = float(np.mean(nat_nom_s))
        nat_kl_m = float(np.mean(nat_kl_s))
        gr_nom_m = float(np.mean(list(gr_nom_per_seed.values())))
        gr_kl_m = float(np.mean(list(gr_kl_per_seed.values())))
        nat_lat_m = float(np.mean(nat_lat_s))
        gr_lat_m = float(np.mean(list(gr_lat_per_seed.values())))

        return {
            "n": len(scenes),
            "native_nom_mean": nat_nom_m,
            "native_kick_live_mean": nat_kl_m,
            "native_kick_replay_mean": float(np.mean(nat_kr_s)),
            "graft_nom_seed_means": gr_nom_per_seed,
            "graft_nom_mean": gr_nom_m,
            "graft_nom_seed_sd": float(np.std(list(gr_nom_per_seed.values()), ddof=1)),
            "graft_nom_ratio_vs_native": (gr_nom_m / nat_nom_m) if abs(nat_nom_m) > 1e-12 else None,
            "graft_nom_ratio_boot": _paired_ratio_bootstrap_ci(gr_nom_scene_mean, nat_nom_s),
            "graft_kick_live_seed_means": gr_kl_per_seed,
            "graft_kick_live_mean": gr_kl_m,
            "graft_kick_live_seed_sd": float(np.std(list(gr_kl_per_seed.values()), ddof=1)),
            "graft_kick_replay_seed_means": gr_kr_per_seed,
            "graft_kick_replay_mean": float(np.mean(list(gr_kr_per_seed.values()))),
            "graft_kick_recovery_ratio_vs_native": (gr_kl_m / nat_kl_m) if abs(nat_kl_m) > 1e-12 else None,
            "graft_kick_recovery_ratio_boot": _paired_ratio_bootstrap_ci(gr_kl_scene_mean, nat_kl_s),
            "graft_live_minus_replay_boot": paired_bootstrap_ci(gr_kl_scene_mean, gr_kr_scene_mean),
            "graft_live_minus_native_live_boot": paired_bootstrap_ci(gr_kl_scene_mean, nat_kl_s),
            "native_counter_lat_accel_3s_mean": nat_lat_m,
            "graft_counter_lat_accel_3s_seed_means": gr_lat_per_seed,
            "graft_counter_lat_accel_3s_mean": gr_lat_m,
            "graft_counter_lat_accel_3s_seed_sd": float(np.std(list(gr_lat_per_seed.values()), ddof=1)),
            "graft_counter_lat_gain_ratio_vs_native": (gr_lat_m / nat_lat_m) if abs(nat_lat_m) > 1e-12 else None,
            "graft_counter_lat_gain_ratio_boot": _paired_ratio_bootstrap_ci(gr_lat_scene_mean, nat_lat_s),
            "graft_minus_native_counter_lat_boot": paired_bootstrap_ci(gr_lat_scene_mean, nat_lat_s),
            "latency_censor_rule": "right_censored_at_31_ticks_gt_3.0s_for_nonresponders",
            "native_median_latency_responders_ticks": float(np.median(nat_resp)) if nat_resp else None,
            "native_median_censored_latency_ticks": float(np.median(nat_cens_s)),
            "native_mean_censored_latency_ticks": float(np.mean(nat_cens_s)),
            "graft_median_latency_responders_by_seed": gr_resp_med_per_seed,
            "graft_median_censored_latency_by_seed": gr_cens_med_per_seed,
            "graft_mean_censored_latency_by_seed": gr_cens_mean_per_seed,
            "graft_pooled_median_censored_latency_ticks": float(np.median(gr_cens_scene_mean)),
            "graft_pooled_mean_censored_latency_ticks": float(np.mean(gr_cens_scene_mean)),
            "graft_minus_native_censored_latency_boot": paired_bootstrap_ci(gr_cens_scene_mean, nat_cens_s),
        }

    pooled_all = _pool_stats(dev60)
    pooled_cond = _pool_stats(cond48)

    # Authenticated 5 Hz -> 10 Hz paired contrasts (scoped strictly to authenticated archived seeds; zero silent skipping!)
    nom_5hz_seeds = sorted(archived_5hz_nom)
    if set(nom_5hz_seeds) != set(ARCHIVED_5HZ_NOM_PREFIXES):
        raise RuntimeError(f"Expected authenticated 5 Hz nominal seeds {sorted(ARCHIVED_5HZ_NOM_PREFIXES)}, got {nom_5hz_seeds}")
    if set(archived_5hz_kick) != set(ARCHIVED_5HZ_KICK_PREFIXES):
        raise RuntimeError(f"Expected authenticated 5 Hz kicked seeds {sorted(ARCHIVED_5HZ_KICK_PREFIXES)}, got {sorted(archived_5hz_kick)}")

    nom_10_vs_5_per_seed = {
        s: paired_bootstrap_ci(
            [float(nom_gr[s][c]["score"]) for c in dev60],
            [float(archived_5hz_nom[s][c]["score"]) for c in dev60],
        )
        for s in nom_5hz_seeds
    }
    nom_10_vs_5_pooled = paired_bootstrap_ci(
        [float(np.mean([nom_gr[s][c]["score"] for s in nom_5hz_seeds])) for c in dev60],
        [float(np.mean([archived_5hz_nom[s][c]["score"] for s in nom_5hz_seeds])) for c in dev60],
    )
    s7_kick_10_vs_5 = paired_bootstrap_ci(
        [float(kick_gr_live["s7"][c]["score"]) for c in dev60],
        [float(archived_5hz_kick["s7"][c]["score"]) for c in dev60],
    )
    cadence_ablation = {
        "nominal_scope": "2_seed_authenticated_archived_5hz_contrast_s7_s1337",
        "nominal_10hz_minus_5hz_per_seed": nom_10_vs_5_per_seed,
        "nominal_10hz_minus_5hz_2seed_pooled": nom_10_vs_5_pooled,
        "kick_scope": "1_seed_s7_authenticated_paired_checkpoint_contrast_not_3seed_causal",
        "s7_kick_live_10hz_minus_5hz": s7_kick_10_vs_5,
    }

    native_sanity_all_pass = all(
        _require_strict_bool(per_seed_summaries[s]["adjudication"]["native_sanity_gate_pass"], f"{s}.native_sanity_gate_pass")
        for s in SEEDS
    )
    n_seeds_graft_pass = sum(
        1
        for s in SEEDS
        if _require_strict_bool(per_seed_summaries[s]["adjudication"]["graft_feedback_proof_pass"], f"{s}.graft_feedback_proof_pass")
    )
    nom_ratio = pooled_all["graft_nom_ratio_vs_native"]
    kick_ratio = pooled_all["graft_kick_recovery_ratio_vs_native"]
    if not native_sanity_all_pass:
        regime = "NATIVE_SANITY_FAILED_INVALID_EXAM"
    elif nom_ratio is not None and kick_ratio is not None and nom_ratio >= 0.75 and kick_ratio < 0.65:
        regime = "CADENCE_MATCHED_10HZ_NOMINAL_VS_PERTURBATION_RECOVERY_GAP"
    elif nom_ratio is not None and kick_ratio is not None and kick_ratio >= 0.65:
        regime = "CADENCE_MATCHED_10HZ_STRONG_RECOVERY"
    else:
        regime = "CADENCE_MATCHED_10HZ_LOW_NOMINAL_AND_RECOVERY"

    scientific_adjudication = {
        "native_sanity_all_seeds_pass": native_sanity_all_pass,
        "n_seeds_graft_feedback_pass": n_seeds_graft_pass,
        "per_seed_verdicts": {s: per_seed_summaries[s]["adjudication"]["verdict"] for s in SEEDS},
        "pooled_3seed_nom_ratio_vs_native_all": nom_ratio,
        "pooled_3seed_nom_ratio_boot_all": pooled_all["graft_nom_ratio_boot"],
        "pooled_3seed_kick_recovery_ratio_vs_native_all": kick_ratio,
        "pooled_3seed_kick_recovery_ratio_boot_all": pooled_all["graft_kick_recovery_ratio_boot"],
        "pooled_3seed_counter_lat_gain_ratio_vs_native_all": pooled_all["graft_counter_lat_gain_ratio_vs_native"],
        "pooled_3seed_counter_lat_gain_ratio_boot_all": pooled_all["graft_counter_lat_gain_ratio_boot"],
        "pooled_3seed_censored_latency_diff_ticks_all": pooled_all["graft_minus_native_censored_latency_boot"],
        "s7_paired_kick_10hz_minus_5hz": s7_kick_10_vs_5,
        "regime_thresholds": {"nominal_ratio_bar": 0.75, "kick_recovery_ratio_bar": 0.65},
        "descriptive_10hz_regime": regime,
    }

    return {
        "split": "dev_60",
        "cadence": "dual_phase",
        "component_precision": {"vjepa2_encoder": "fp16", "bridge_and_springbok_policy": "fp32", "native_onnx_vision": "fp32"},
        "seeds": list(SEEDS),
        "scientific_adjudication": scientific_adjudication,
        "per_seed_adjudication": {s: per_seed_summaries[s]["adjudication"] for s in SEEDS},
        "per_seed_ratios_all": {s: per_seed_summaries[s]["ratios_vs_native_all"]["kick_graft_live"] for s in SEEDS},
        "pooled_all": pooled_all,
        "pooled_nominal_pass48": pooled_cond,
        "nominal_summaries_all": {
            "native_10hz": summarize_rollouts(nom_nat),
            **{f"mv962_{s}_10hz": summarize_rollouts(nom_gr[s]) for s in SEEDS},
        },
        "cadence_ablation_authenticated_10hz_vs_5hz": cadence_ablation,
    }


def _parse_authenticated_per_seed_stdout(
    raw_bytes: bytes,
    *,
    expected_snapshot_sha: str,
    seed: str,
) -> tuple[dict[str, Any], str]:
    """Parse exact subprocess stdout bytes emitted by analyze_kick_recovery.py (zero mutable disk re-read) and return (summary, sha256)."""
    if not raw_bytes:
        raise RuntimeError(f"Empty stdout from analyze_kick_recovery.py for seed {seed!r}")
    out_sha = hashlib.sha256(raw_bytes).hexdigest()
    seed_sum = json.loads(raw_bytes.decode("utf-8"))
    if seed_sum.get("gate2_snapshot_sha256") != expected_snapshot_sha:
        raise RuntimeError(
            f"Per-seed stdout for {seed!r} gate2_snapshot_sha256={seed_sum.get('gate2_snapshot_sha256')!r} != {expected_snapshot_sha!r}"
        )
    return seed_sum, out_sha


REQUIRED_SHARED_TOP_KEYS = (
    "split",
    "expected_cadence",
    "expected_kick_spec",
    "gate2_code_sha256",
    "gate2_manifests_sha256",
    "gate2_snapshot_sha256",
    "is_registered_cadence",
    "is_registered_kick",
    "n_total",
    "condition_arm",
    "n_conditioned_nominal_pass",
    "conditioned_scenes_sha256",
    "conditioning_audit",
    "conditioned_scenes",
)
REQUIRED_NATIVE_ADJUDICATION_NUM_KEYS = (
    "native_minus_replay_score",
    "native_minus_replay_score_p",
    "native_minus_replay_score_cond",
    "native_minus_replay_score_cond_p",
    "native_counter_lat_all_mean",
    "native_counter_lat_all_p",
    "native_vs_replay_counter_lat_all_mean",
    "native_vs_replay_counter_lat_all_p",
    "native_vs_replay_counter_lat_cond_mean",
    "native_vs_replay_counter_lat_cond_p",
)
REQUIRED_GRAFT_ADJUDICATION_NUM_KEYS = (
    "graft_minus_replay_score",
    "graft_minus_replay_p",
    "graft_minus_replay_score_cond",
    "graft_minus_replay_score_cond_p",
    "graft_coupled_score_all",
    "graft_coupled_score_all_p",
    "graft_coupled_score_cond",
    "graft_coupled_score_cond_p",
    "graft_lat_err_reduction_all_m",
    "graft_lat_err_reduction_all_p",
    "graft_lat_err_reduction_cond_m",
    "graft_lat_err_reduction_cond_p",
    "graft_counter_lat_all_mean",
    "graft_counter_lat_all_p",
    "graft_counter_lat_cond_mean",
    "graft_counter_lat_cond_p",
    "graft_vs_replay_counter_lat_all_mean",
    "graft_vs_replay_counter_lat_all_p",
    "graft_vs_replay_counter_lat_cond_mean",
    "graft_vs_replay_counter_lat_cond_p",
)
REQUIRED_SHARED_NATIVE_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("authenticated_shard_results_sha256", ("nom_native", "kick_native_live", "kick_native_replay")),
    ("authenticated_arm_rollouts", ("nom_native", "kick_native_live", "kick_native_replay")),
    ("summaries_all", ("kick_native_live", "kick_native_replay")),
    ("summaries_nominal_pass", ("kick_native_live", "kick_native_replay")),
    ("comparisons_all", ("kick_native_live_vs_kick_native_replay",)),
    ("comparisons_nominal_pass", ("kick_native_live_vs_kick_native_replay",)),
    ("trajectory_control_all", ("kick_native_live", "kick_native_replay")),
    ("trajectory_control_nominal_pass", ("kick_native_live", "kick_native_replay")),
    ("counter_steer_comparisons_all", ("kick_native_live_vs_kick_native_replay",)),
    ("counter_steer_comparisons_nominal_pass", ("kick_native_live_vs_kick_native_replay",)),
    ("ratios_vs_native_all", ("kick_native_live", "kick_native_replay")),
    ("ratios_vs_native_nominal_pass", ("kick_native_live", "kick_native_replay")),
    ("per_scene_control_summary", ("kick_native_live", "kick_native_replay")),
)
PRIMARY_COUNTER_ENDPOINT = "mean_counter_lat_accel_3s_[t0+1,t0+31)"


def _validate_boot_block(d: Any, label: str) -> None:
    if not isinstance(d, dict):
        raise RuntimeError(f"{label} must be dict, got {type(d).__name__}")
    for k in ("mean_diff", "ci95_lo", "ci95_hi", "p_signflip_perm"):
        if k not in d:
            raise RuntimeError(f"{label} missing required key {k!r}")
        _require_finite_num(d[k], f"{label}.{k}")
    if float(d["ci95_lo"]) > float(d["ci95_hi"]) + 1e-12:
        raise RuntimeError(f"{label} inverted CI: {d['ci95_lo']} > {d['ci95_hi']}")
    p = float(d["p_signflip_perm"])
    if p < 0.0 or p > 1.0:
        raise RuntimeError(f"{label} invalid p_signflip_perm={p}")


def _validate_sign_block(d: Any, expected_n: int, label: str) -> None:
    if not isinstance(d, dict):
        raise RuntimeError(f"{label} must be dict, got {type(d).__name__}")
    n_val = _require_exact_int(d.get("n"), f"{label}.n")
    n_pos = _require_exact_int(d.get("n_pos"), f"{label}.n_pos")
    n_neg = _require_exact_int(d.get("n_neg"), f"{label}.n_neg")
    n_nz = _require_exact_int(d.get("n_nonzero"), f"{label}.n_nonzero")
    if n_val != expected_n or n_pos < 0 or n_neg < 0 or n_nz != (n_pos + n_neg) or n_nz > n_val:
        raise RuntimeError(f"{label} invalid sign-test counts: n={n_val} pos={n_pos} neg={n_neg} nz={n_nz}")
    frac = _require_finite_num(d.get("frac_pos_nonzero"), f"{label}.frac_pos_nonzero")
    want_frac = float(n_pos / n_nz) if n_nz > 0 else 0.0
    if abs(frac - want_frac) > 1e-9:
        raise RuntimeError(f"{label}.frac_pos_nonzero={frac} != {want_frac}")
    _require_finite_num(d.get("median_diff"), f"{label}.median_diff")
    p_s = _require_finite_num(d.get("p_sign"), f"{label}.p_sign")
    if p_s < 0.0 or p_s > 1.0:
        raise RuntimeError(f"{label} invalid p_sign={p_s}")


def _validate_rollout_summary_block(d: Any, expected_n: int, label: str) -> None:
    if not isinstance(d, dict):
        raise RuntimeError(f"{label} must be dict, got {type(d).__name__}")
    if _require_exact_int(d.get("n"), f"{label}.n") != expected_n:
        raise RuntimeError(f"{label}.n={d.get('n')!r} != {expected_n}")
    for ik in ("full_count", "pass_count", "caf_count", "off_count", "lcor_count"):
        if ik not in d:
            raise RuntimeError(f"{label} missing required key {ik!r}")
        iv = _require_exact_int(d[ik], f"{label}.{ik}")
        if iv < 0 or iv > expected_n:
            raise RuntimeError(f"{label}.{ik}={iv} out of [0, {expected_n}]")
    for fk in ("mean_score", "mean_progress"):
        if fk not in d:
            raise RuntimeError(f"{label} missing required key {fk!r}")
        _require_finite_num(d[fk], f"{label}.{fk}")


def _validate_per_seed_summary_schema(
    ss: dict[str, Any],
    *,
    seed: str,
    expected_snapshot_sha: str,
    dev60_set: set[str],
    locked48: list[str],
) -> None:
    """Enforce complete producer-matched schema AND reconcile conditioning, rollouts, controls, ratios & adjudication against evidence."""
    if ss.get("split") != "dev_60":
        raise RuntimeError(f"Per-seed summary {seed} split={ss.get('split')!r} != 'dev_60'")
    if ss.get("expected_cadence") != "dual_phase":
        raise RuntimeError(f"Per-seed summary {seed} expected_cadence={ss.get('expected_cadence')!r} != 'dual_phase'")
    if ss.get("expected_kick_spec") != REGISTERED_KICK_SPEC:
        raise RuntimeError(f"Per-seed summary {seed} expected_kick_spec={ss.get('expected_kick_spec')!r} != {REGISTERED_KICK_SPEC!r}")
    _require_sha256_hex(ss.get("gate2_code_sha256"), f"{seed}.gate2_code_sha256")
    _require_sha256_hex(ss.get("gate2_manifests_sha256"), f"{seed}.gate2_manifests_sha256")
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
    if _require_exact_int(ss.get("n_total"), f"{seed}.n_total") != 60:
        raise RuntimeError(f"Per-seed summary {seed} n_total != 60")
    if ss.get("condition_arm") != "nom_native":
        raise RuntimeError(f"Per-seed summary {seed} condition_arm != 'nom_native'")
    if _require_exact_int(ss.get("n_conditioned_nominal_pass"), f"{seed}.n_conditioned_nominal_pass") != 48:
        raise RuntimeError(f"Per-seed summary {seed} n_conditioned_nominal_pass != 48")

    arm4 = ("kick_native_live", "kick_native_replay", "kick_graft_live", "kick_graft_replay")
    pair3 = (
        ("kick_native_live", "kick_native_replay"),
        ("kick_graft_live", "kick_graft_replay"),
        ("kick_graft_live", "kick_native_live"),
    )
    dev60_sorted = sorted(dev60_set)

    # Validate authenticated_shard_results_sha256 & authenticated_arm_rollouts FIRST so conditioning,
    # summaries, comparisons, and coupled scores are all reconciled directly against authenticated rollouts!
    for sec in ("authenticated_shard_results_sha256", "authenticated_arm_rollouts"):
        blk = ss.get(sec)
        if not isinstance(blk, dict):
            raise RuntimeError(f"Per-seed summary {seed} missing required section {sec!r}")
        for an in ("nom_native", "nom_graft", *arm4):
            if an not in blk or not isinstance(blk[an], dict) or not blk[an]:
                raise RuntimeError(f"Per-seed summary {seed} missing or empty {sec}[{an!r}]")
    auth_rolls = ss["authenticated_arm_rollouts"]
    for an in ("nom_native", "nom_graft", *arm4):
        if set(auth_rolls[an]) != dev60_set:
            raise RuntimeError(f"Per-seed summary {seed} authenticated_arm_rollouts[{an!r}] scene set != dev_60")

    # Derive fresh Native pass population directly from authenticated_arm_rollouts["nom_native"]
    # and reconcile conditioned_scenes + conditioned_scenes_sha256 + conditioning_audit via producer _validate_registered_conditioning!
    fresh_nat_pass = sorted(c for c in dev60_sorted if _extract_bool_passed(auth_rolls["nom_native"][c], c))
    recon_cond, recon_audit = _validate_registered_conditioning(
        condition_on_nominal="nom_native",
        native_arm="kick_native_live",
        dump_spec_map={"kick_native_live": (Path("."), "nom_native")},
        fresh_native_pass_scenes=fresh_nat_pass,
        expected_pass48=locked48,
    )
    cs = ss.get("conditioned_scenes")
    if not _strict_equal(cs, recon_cond):
        raise RuntimeError(f"Per-seed summary {seed} conditioned_scenes does not match locked 48-scene Native manifest")
    got_csha = _require_sha256_hex(ss.get("conditioned_scenes_sha256"), f"{seed}.conditioned_scenes_sha256")
    if got_csha != REGISTERED_NATIVE_PASS48_SHA256 or scene_list_sha256(cs) != REGISTERED_NATIVE_PASS48_SHA256:
        raise RuntimeError(f"Per-seed summary {seed} conditioned_scenes_sha256 != locked48 {REGISTERED_NATIVE_PASS48_SHA256}")
    ca = ss.get("conditioning_audit")
    if not _strict_equal(ca, recon_audit):
        raise RuntimeError(
            f"Per-seed summary {seed} conditioning_audit contradicts authenticated nom_native rollouts: "
            f"got={ca!r} != expected={recon_audit!r}"
        )

    # Validate per_scene_control_summary strictly (lateral error, return, latency censoring & strict bool stabilization!)
    pcs = ss.get("per_scene_control_summary")
    if not isinstance(pcs, dict):
        raise RuntimeError(f"Per-seed summary {seed} missing per_scene_control_summary")
    for an in arm4:
        if an not in pcs or not isinstance(pcs[an], dict) or set(pcs[an]) != dev60_set:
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
                raise RuntimeError(
                    f"Per-seed summary {seed} {an}/{sid} censored_latency_ticks={cens_t} != expected {want_cens}"
                )
            r_orig = _require_strict_bool(row.get("settled_return_to_origin"), f"{seed}.{an}.{sid}.settled_return_to_origin")
            r_par = _require_strict_bool(row.get("settled_parallel_lane"), f"{seed}.{an}.{sid}.settled_parallel_lane")
            r_stab = _require_strict_bool(row.get("settled_stabilized"), f"{seed}.{an}.{sid}.settled_stabilized")
            if r_stab is not (r_orig or r_par):
                raise RuntimeError(f"Per-seed summary {seed} {an}/{sid} settled_stabilized != (return_to_origin or parallel_lane)")

    # Reconcile summaries_all & summaries_nominal_pass directly against authenticated_arm_rollouts!
    for sec, subset in (("summaries_all", dev60_sorted), ("summaries_nominal_pass", locked48)):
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

    # Reconcile comparisons_all & comparisons_nominal_pass for ALL 3 registered pairs against authenticated_arm_rollouts!
    for sec, subset in (("comparisons_all", dev60_sorted), ("comparisons_nominal_pass", locked48)):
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

    # Validate & reconcile trajectory_control_all & trajectory_control_nominal_pass against per_scene_control_summary!
    for sec, subset in (("trajectory_control_all", dev60_sorted), ("trajectory_control_nominal_pass", locked48)):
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
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].primary_counter_lat_accel_3s_vs_zero inconsistent with per_scene_control_summary")
            if not _strict_equal(tb["secondary_counter_curv_3s_vs_zero"], recon_curv_b):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].secondary_counter_curv_3s_vs_zero inconsistent with per_scene_control_summary")
            if not _strict_equal(tb["secondary_counter_curv_3s_sign_vs_zero"], recon_curv_s):
                raise RuntimeError(f"Per-seed summary {seed} {sec}[{an!r}].secondary_counter_curv_3s_sign_vs_zero inconsistent with per_scene_control_summary")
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

    # Reconcile COMPLETE counter_steer_comparisons_all & nominal_pass for ALL 3 registered pairs
    # directly via producer _compare_dump_arms (including coupled_score_gain, strict_return_coupled_score_gain,
    # post_kick_abs_lat_err_reduction_m, and joint scene counts)!
    for sec, subset in (("counter_steer_comparisons_all", dev60_sorted), ("counter_steer_comparisons_nominal_pass", locked48)):
        blk = ss.get(sec)
        if not isinstance(blk, dict):
            raise RuntimeError(f"Per-seed summary {seed} missing required section {sec!r}")
        for a, b in pair3:
            pk = f"{a}_vs_{b}"
            if pk not in blk or not isinstance(blk[pk], dict):
                raise RuntimeError(f"Per-seed summary {seed} missing {sec}[{pk!r}]")
            cb = blk[pk]
            recon_csc = _compare_dump_arms(
                pcs[a],
                pcs[b],
                subset,
                rollouts_a={c: auth_rolls[a][c] for c in subset},
                rollouts_b={c: auth_rolls[b][c] for c in subset},
            )
            if not _strict_equal(cb, recon_csc):
                raise RuntimeError(
                    f"Per-seed summary {seed} {sec}[{pk!r}] diverged from producer _compare_dump_arms"
                )

    # Reconcile ratios_vs_native_all & ratios_vs_native_nominal_pass directly via producer _compute_ratios_vs_native!
    for rsec, ssec, tsec, subset in (
        ("ratios_vs_native_all", "summaries_all", "trajectory_control_all", dev60_sorted),
        ("ratios_vs_native_nominal_pass", "summaries_nominal_pass", "trajectory_control_nominal_pass", locked48),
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

    # Reconcile complete adjudication directly via producer _evaluate_registered_adjudication!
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
        raise RuntimeError(
            f"Per-seed summary {seed} adjudication diverged from producer _evaluate_registered_adjudication: "
            f"got={adj!r} != expected={recon_adj!r}"
        )


def _extract_authenticated_10hz_arms(
    per_seed_summaries: dict[str, dict[str, Any]],
    runs_root: Path,
    dev60_set: set[str],
    *,
    expected_snapshot_sha: str,
    locked48: list[str] | None = None,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, dict[str, Any]]],
    dict[str, dict[str, dict[str, Any]]],
]:
    """Reuse exact per-seed authenticated rollouts AND enforce the complete strictly typed shared Native evidence schema across all 3 seeds."""
    want_locked48 = sorted(locked48) if locked48 is not None else _load_registered_native_pass48()
    for s in SEEDS:
        if s not in per_seed_summaries or not isinstance(per_seed_summaries[s], dict):
            raise RuntimeError(f"Missing per-seed summary dict for {s!r}")
        _validate_per_seed_summary_schema(
            per_seed_summaries[s],
            seed=s,
            expected_snapshot_sha=expected_snapshot_sha,
            dev60_set=dev60_set,
            locked48=want_locked48,
        )

    # Enforce type-strict bit-exact equality (rejecting 1 == True) of EVERY shared top-level key,
    # EVERY shared/Native adjudication field, and EVERY shared Native section/key across s7, s42, and s1337!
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

    def _load_checked(prefix: str, arm_key: str, seed_key: str) -> dict[str, dict[str, Any]]:
        want_shas = per_seed_summaries[seed_key]["authenticated_shard_results_sha256"][arm_key]
        want_rolls = per_seed_summaries[seed_key]["authenticated_arm_rollouts"][arm_key]
        disk_rolls = load_arm_rollouts(
            _dev60_dirs(runs_root, prefix),
            expected_scenes=dev60_set,
            require_meta_sha=True,
            expected_shard_shas=want_shas,
        )
        if not _strict_equal(disk_rolls, want_rolls):
            raise RuntimeError(f"Authenticated rollouts for {prefix!r} diverged between per-seed summary and disk")
        return want_rolls

    nom_nat = _load_checked("m26_10hz_nom_native", "nom_native", "s7")
    kick_nat_live = _load_checked("m26_10hz_kick_native_live", "kick_native_live", "s7")
    kick_nat_rep = _load_checked("m26_10hz_kick_native_replay", "kick_native_replay", "s7")
    nom_gr = {s: _load_checked(f"m26_10hz_nom_mv962_{s}", "nom_graft", s) for s in SEEDS}
    kick_gr_live = {s: _load_checked(f"m26_10hz_kick_mv962_{s}_live", "kick_graft_live", s) for s in SEEDS}
    kick_gr_rep = {s: _load_checked(f"m26_10hz_kick_mv962_{s}_replay", "kick_graft_replay", s) for s in SEEDS}
    return nom_nat, kick_nat_live, kick_nat_rep, nom_gr, kick_gr_live, kick_gr_rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dumps-root", type=Path, required=True, help="Local or mounted directory holding m26_10hz_* dumps")
    ap.add_argument("--runs-root", type=Path, default=ROOT / "results" / "alpasim_runs")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    g2_code_sha, g2_man_sha, g2_snap_sha = _load_gate2_approved_snapshot(ROOT)
    _verify_local_manifests_sha256(ROOT / "manifests")
    prot = load_protected_splits(ROOT / "manifests")
    dev60 = sorted(set(prot["dev_60_rem"]) | set(prot["m0_20"]))
    dev60_set = set(dev60)

    # 1. Run fail-closed analyze_kick_recovery_cli directly IN-PROCESS per seed (all at dual_phase 10 Hz!)
    #    Zero subprocess JSON round-trip or mutable file re-read; persist exact canonical JSON bytes atomically.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    locked48 = _load_registered_native_pass48()
    per_seed_summaries: dict[str, dict[str, Any]] = {}
    per_seed_summary_sha256: dict[str, str] = {}
    for seed in SEEDS:
        sha = REGISTERED_GRAFT_SEED_SHA256S[seed]
        out_p = args.out_dir / f"summary_m26_10hz_kick_{seed}_dev60.json"
        cli_argv = [
            "--expected-split", "dev_60",
            "--expected-cadence", "dual_phase",
            "--expected-graft-ckpt-sha", sha,
            "--nominal-arm", f"nom_native={','.join(str(d) for d in _dev60_dirs(args.runs_root, 'm26_10hz_nom_native'))}",
            "--nominal-arm", f"nom_graft={','.join(str(d) for d in _dev60_dirs(args.runs_root, f'm26_10hz_nom_mv962_{seed}'))}",
            "--nominal-dump", f"nom_native={args.dumps_root / 'm26_10hz_nom_native'}",
            "--nominal-dump", f"nom_graft={args.dumps_root / f'm26_10hz_nom_mv962_{seed}'}",
            "--arm", f"kick_native_live={','.join(str(d) for d in _dev60_dirs(args.runs_root, 'm26_10hz_kick_native_live'))}",
            "--arm", f"kick_native_replay={','.join(str(d) for d in _dev60_dirs(args.runs_root, 'm26_10hz_kick_native_replay'))}",
            "--arm", f"kick_graft_live={','.join(str(d) for d in _dev60_dirs(args.runs_root, f'm26_10hz_kick_mv962_{seed}_live'))}",
            "--arm", f"kick_graft_replay={','.join(str(d) for d in _dev60_dirs(args.runs_root, f'm26_10hz_kick_mv962_{seed}_replay'))}",
            "--dump-pair", f"kick_native_live={args.dumps_root / 'm26_10hz_kick_native_live'}:nom_native",
            "--dump-pair", f"kick_native_replay={args.dumps_root / 'm26_10hz_kick_native_replay'}:nom_native",
            "--dump-pair", f"kick_graft_live={args.dumps_root / f'm26_10hz_kick_mv962_{seed}_live'}:nom_graft",
            "--dump-pair", f"kick_graft_replay={args.dumps_root / f'm26_10hz_kick_mv962_{seed}_replay'}:nom_graft",
            "--native-arm", "kick_native_live",
            "--native-replay-arm", "kick_native_replay",
            "--graft-arm", "kick_graft_live",
            "--graft-replay-arm", "kick_graft_replay",
            "--condition-on-nominal", "nom_native",
        ]
        if seed != "s7":
            cli_argv.append("--allow-unregistered-graft-ckpt")
        _, raw_out = analyze_kick_recovery_cli(cli_argv, emit_stdout=False)
        seed_sum, out_sha = _parse_authenticated_per_seed_stdout(
            raw_out,
            expected_snapshot_sha=g2_snap_sha,
            seed=seed,
        )
        tmp_p = out_p.with_suffix(".json.tmp")
        tmp_p.write_bytes(raw_out)
        os.replace(tmp_p, out_p)
        per_seed_summaries[seed] = seed_sum
        per_seed_summary_sha256[seed] = out_sha

    cond48 = locked48
    nom_nat, kick_nat_live, kick_nat_rep, nom_gr, kick_gr_live, kick_gr_rep = _extract_authenticated_10hz_arms(
        per_seed_summaries,
        args.runs_root,
        dev60_set,
        expected_snapshot_sha=g2_snap_sha,
        locked48=locked48,
    )

    # Authenticate archived 5 Hz baselines (fail-closed!)
    archived_5hz_nom = {
        s: _load_authenticated_5hz_arm(
            args.runs_root,
            prefix,
            expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S[s],
            expected_kick_spec="",
            expected_scenes=dev60_set,
        )
        for s, prefix in ARCHIVED_5HZ_NOM_PREFIXES.items()
    }
    archived_5hz_kick = {
        s: _load_authenticated_5hz_arm(
            args.runs_root,
            prefix,
            expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S[s],
            expected_kick_spec=REGISTERED_KICK_SPEC,
            expected_scenes=dev60_set,
        )
        for s, prefix in ARCHIVED_5HZ_KICK_PREFIXES.items()
    }

    pooled = compute_3seed_pooled_summary(
        per_seed_summaries=per_seed_summaries,
        nom_nat=nom_nat,
        kick_nat_live=kick_nat_live,
        kick_nat_rep=kick_nat_rep,
        nom_gr=nom_gr,
        kick_gr_live=kick_gr_live,
        kick_gr_rep=kick_gr_rep,
        archived_5hz_nom=archived_5hz_nom,
        archived_5hz_kick=archived_5hz_kick,
        dev60=dev60,
        cond48=cond48,
    )
    pooled["gate2_code_sha256"] = g2_code_sha
    pooled["gate2_manifests_sha256"] = g2_man_sha
    pooled["gate2_snapshot_sha256"] = g2_snap_sha
    pooled["per_seed_summary_sha256"] = per_seed_summary_sha256
    out_main = args.out_dir / "summary_m26_10hz_3seed_dev60.json"
    out_main.write_text(json.dumps(pooled, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(pooled, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
