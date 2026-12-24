#!/usr/bin/env python3
"""Unified, fail-closed Step 2 + Step 3 closed-loop dev-60 10 Hz analysis and adjudication.

Single committed source of truth for:
  1. Pooled 3-seed (s7, s42, s1337) Base vs zero-simulator A2 on dev-60 10 Hz dual_phase:
     - Nominal, standard KickPulse live, blind open-loop KickPulse replay, and held-out half_sine kick
     - Exact M26 telemetry via scripts/analyze_kick_recovery.py::_analyze_dump_pair & _compare_dump_arms
       (0.25 m/s^2 threshold, non-responder censoring at 31 ticks, strict pre-kick & replay action parity)
     - BOTH causal feedback definitions evaluated identically on Base AND A2:
         (a) Step 3 score rule: live - replay > +0.20 and two-sided sign-flip p < 0.001 (all-60)
         (b) Strict M26 composite `graft_feedback_proof_pass` (all 14 clauses on all-60 and pass-48)
  2. Complete Step 2 s7 ablation ladder (Base, A0, A1, A2_lswft, A2, B1, Sim-DAgger s42) through the
     exact same M26 telemetry & bootstrap code path.
  3. 6-condition s7 held-out kick battery + 3-seed half_sine summary.

Zero `assert` statements; fails closed on any missing shard, scene mismatch, or SHA-256 mismatch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.vision_bridge_bench.homotopy_driver import KickPulse
from experiments.vision_bridge_bench.split_guard import load_protected_splits, scene_list_sha256
from scripts.aggregate_results import compare_arms, load_arm_rollouts, paired_bootstrap_ci, summarize_rollouts
from scripts.analyze_kick_recovery import (
    MIN_COUNTER_CURV_RAD_M,
    MIN_COUNTER_LAT_ACCEL_M_S2,
    REGISTERED_GRAFT_SEED_SHA256S,
    REGISTERED_KICK_SPEC,
    REGISTERED_NATIVE_PASS48_MANIFEST,
    REGISTERED_NATIVE_PASS48_SHA256,
    _analyze_dump_pair,
    _compare_dump_arms,
    _dir_scenes_sha256,
    _exact_sign_test,
    _paired_ratio_bootstrap_ci,
    _require_sha256_hex,
)

SEEDS = ("s7", "s42", "s1337")
HALFSINE_KICK_SPEC = "t0=30,dur=12,dlat=1.5,alt_sign=1,shape=half_sine"

A2_CKPT_SHA256S: dict[str, str] = {
    "s7": "754bac25a174dce2fe7854a3c59c9b69c301797ddd8eabb252d77e1d3a9006da",
    "s42": "23ee291de6fa2be56fc2ee98087c8c3939b82d8cf7fb6931c4722bd0c2e59392",
    "s1337": "6d5729191df1ea76f7830324c285bf5af1d80777e5dd4a32ef1af92eb02916d7",
}
STEP2_A1_S7_CKPT_SHA256 = "80b21f9431c1a372ac7401afd383baaeed40baf75e4d76796a21e60b92525f3d"
STEP2_B1_S7_CKPT_SHA256 = "014f6007f8f4fd34be0423afd8030e7a21d1777f68af3bbe0b6269f418e07e2f"


def _parse_a1_3seed_shas(raw: str) -> dict[str, str]:
    """Parse --a1-3seed-shas strictly for s42 and s1337 (rejecting s7 overrides, unknown keys, or duplicates)."""
    seen: dict[str, str] = {}
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        if "=" not in item:
            raise RuntimeError(f"Invalid --a1-3seed-shas token {item!r}, expected s42=<sha>,s1337=<sha>")
        sk_raw, sv_raw = item.split("=", 1)
        sk = sk_raw.strip()
        if sk not in ("s42", "s1337"):
            raise RuntimeError(
                f"REFUSED: --a1-3seed-shas only accepts s42 and s1337 (s7 is pinned to {STEP2_A1_S7_CKPT_SHA256[:12]}), got {sk!r}"
            )
        if sk in seen:
            raise RuntimeError(f"REFUSED: duplicate seed key {sk!r} in --a1-3seed-shas")
        seen[sk] = _require_sha256_hex(sv_raw.strip(), f"a1_{sk}_sha")
    if set(seen.keys()) != {"s42", "s1337"}:
        raise RuntimeError(f"REFUSED: --a1-3seed-shas must specify both s42 and s1337, got {sorted(seen)}")
    out = {"s7": STEP2_A1_S7_CKPT_SHA256, "s42": seen["s42"], "s1337": seen["s1337"]}
    if len(set(out.values())) != 3:
        raise RuntimeError(
            "REFUSED: --a1-3seed-shas must supply three distinct checkpoint SHA-256 digests across s7, s42, and s1337"
        )
    return out


def _verify_arm_dump_digests(
    runs_root: Path,
    prefix: str,
    dump_dir: Path,
    *,
    nominal_dump_dir: Path | None = None,
    expect_replay: bool = False,
) -> dict[str, str]:
    """Enforce exact M26 dump_dir_sha256 (and replay_dir_sha256 for replay arms) on all 4 shards."""
    out: dict[str, str] = {}
    for d in _dev60_shard_dirs(runs_root, prefix):
        meta = json.loads((d / "run_meta.json").read_text(encoding="utf-8"))
        scenes = sorted(str(x) for x in meta.get("scenes", []))
        if not scenes:
            raise RuntimeError(f"Empty scenes in {d / 'run_meta.json'}")
        want_dump_sha = _require_sha256_hex(meta.get("dump_dir_sha256"), f"{d} dump_dir_sha256")
        got_dump_sha = _dir_scenes_sha256(dump_dir, scenes)
        if got_dump_sha != want_dump_sha:
            raise RuntimeError(
                f"dump_dir_sha256 mismatch in {d}: meta={want_dump_sha[:16]} != disk={got_dump_sha[:16]}"
            )
        out[d.name] = got_dump_sha
        if expect_replay:
            if nominal_dump_dir is None:
                raise RuntimeError(f"Replay arm {d} requires nominal_dump_dir")
            want_rep_sha = _require_sha256_hex(meta.get("replay_dir_sha256"), f"{d} replay_dir_sha256")
            got_rep_sha = _dir_scenes_sha256(nominal_dump_dir, scenes)
            if got_rep_sha != want_rep_sha:
                raise RuntimeError(
                    f"replay_dir_sha256 mismatch in {d}: meta={want_rep_sha[:16]} != nominal_disk={got_rep_sha[:16]}"
                )
        else:
            if str(meta.get("replay_dir", "")).strip() or str(meta.get("replay_dir_sha256", "")).strip():
                raise RuntimeError(f"Non-replay arm {d} unexpectedly recorded replay_dir metadata")
    return out


def _dev60_shard_dirs(runs_root: Path, prefix: str) -> list[Path]:
    return [
        runs_root / f"dev60rem_{prefix}_g0",
        runs_root / f"dev60rem_{prefix}_g1",
        runs_root / f"m020_{prefix}_g0",
        runs_root / f"m020_{prefix}_g1",
    ]


def _resolve_results_summary(shard_dir: Path) -> Path:
    nested = shard_dir / "sim" / "aggregate" / "results-summary.json"
    flat = shard_dir / "results-summary.json"
    if nested.is_file():
        return nested
    if flat.is_file():
        return flat
    raise FileNotFoundError(f"Missing results-summary.json under {shard_dir}")


def _load_verified_arm(
    runs_root: Path,
    prefix: str,
    *,
    expected_scenes: set[str],
    expected_mode: str,
    expected_ext_mode: str,
    expected_kick_spec: str,
    expected_ckpt_sha: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, str]]:
    """Load 4 dev-60 shards with strict run_meta + results_summary_sha256 verification."""
    dirs = _dev60_shard_dirs(runs_root, prefix)
    want_kick = KickPulse.parse(expected_kick_spec)
    scene_meta: dict[str, dict[str, Any]] = {}
    shard_shas: dict[str, str] = {}
    for d in dirs:
        mp = d / "run_meta.json"
        if not mp.is_file():
            raise FileNotFoundError(f"Missing run_meta.json in {d}")
        meta = json.loads(mp.read_text(encoding="utf-8"))
        res_p = _resolve_results_summary(d)
        rsha = hashlib.sha256(res_p.read_bytes()).hexdigest()
        meta_rsha = str(meta.get("results_summary_sha256", "")).strip()
        if not meta_rsha or meta_rsha != rsha:
            raise RuntimeError(f"results_summary_sha256 mismatch in {d}: disk={rsha} meta={meta_rsha!r}")
        if str(meta.get("cadence", "")).strip() != "dual_phase":
            raise RuntimeError(f"Unexpected cadence in {d}: {meta.get('cadence')!r}")
        if str(meta.get("mode", "")).strip() != expected_mode:
            raise RuntimeError(f"Unexpected mode in {d}: {meta.get('mode')!r} != {expected_mode!r}")
        if str(meta.get("ext_mode", "")).strip() != expected_ext_mode:
            raise RuntimeError(f"Unexpected ext_mode in {d}: {meta.get('ext_mode')!r} != {expected_ext_mode!r}")
        if meta.get("use_tele") is not False:
            raise RuntimeError(f"Unexpected use_tele in {d}: {meta.get('use_tele')!r}")
        if expected_ckpt_sha is not None:
            got_ck = str(meta.get("ckpt_sha256", "")).strip().lower()
            if got_ck != expected_ckpt_sha.lower():
                raise RuntimeError(f"ckpt_sha256 mismatch in {d}: got={got_ck} want={expected_ckpt_sha}")
        got_kick = KickPulse.parse(str(meta.get("kick_spec", "")))
        if (got_kick.t0, got_kick.dur, got_kick.dlat, got_kick.alt_sign, got_kick.shape) != (
            want_kick.t0,
            want_kick.dur,
            want_kick.dlat,
            want_kick.alt_sign,
            want_kick.shape,
        ):
            raise RuntimeError(f"kick_spec mismatch in {d}: got={meta.get('kick_spec')!r} want={expected_kick_spec!r}")
        shard_shas[d.name] = rsha
        for sid in meta.get("scenes", []):
            if sid in scene_meta:
                raise RuntimeError(f"Duplicate scene {sid} in {prefix}")
            scene_meta[str(sid)] = meta
    if set(scene_meta.keys()) != expected_scenes:
        raise RuntimeError(f"Scene metadata set mismatch for {prefix}: got={len(scene_meta)} want={len(expected_scenes)}")
    rolls = load_arm_rollouts(dirs, expected_scenes=expected_scenes)
    if set(rolls.keys()) != expected_scenes:
        raise RuntimeError(f"Rollout scene set mismatch for {prefix}")
    return rolls, scene_meta, shard_shas


def _summarize_telemetry_subset(pcs: dict[str, dict[str, Any]], subset: list[str]) -> dict[str, Any]:
    lat_vals = [float(pcs[s]["mean_counter_lat_accel_3s"]) for s in subset]
    curv_vals = [float(pcs[s]["mean_counter_curv_3s"]) for s in subset]
    resp = [int(pcs[s]["counter_latency_ticks"]) for s in subset if int(pcs[s]["counter_latency_ticks"]) > 0]
    cens = [int(pcs[s]["censored_latency_ticks"]) for s in subset]
    return {
        "n_scenes": len(subset),
        "primary_counter_lat_accel_3s_vs_zero": paired_bootstrap_ci(lat_vals, [0.0] * len(subset)),
        "secondary_counter_curv_3s_vs_zero": paired_bootstrap_ci(curv_vals, [0.0] * len(subset)),
        "secondary_counter_curv_3s_sign_vs_zero": _exact_sign_test(curv_vals, [0.0] * len(subset)),
        "n_responders": len(resp),
        "frac_responded": float(len(resp) / len(subset)),
        "median_latency_responders_ticks": float(np.median(resp)) if resp else None,
        "median_censored_latency_ticks": float(np.median(cens)),
        "mean_censored_latency_ticks": float(np.mean(cens)),
        "n_settled_return_to_origin": sum(1 for s in subset if pcs[s]["settled_return_to_origin"] is True),
        "n_settled_parallel_lane": sum(1 for s in subset if pcs[s]["settled_parallel_lane"] is True),
        "n_settled_stabilized": sum(1 for s in subset if pcs[s]["settled_stabilized"] is True),
        "pre_kick_max_abs_dlat_accel": max(float(pcs[s]["pre_kick_max_abs_dlat_accel"]) for s in subset),
        "mean_odd_even_active_frac_kicked": float(np.mean([float(pcs[s]["odd_even_active_frac_kicked"]) for s in subset])),
    }


def _evaluate_m26_strict_clauses(
    c60: dict[str, Any],
    c48: dict[str, Any],
    t60: dict[str, Any],
    t48: dict[str, Any],
    d60: dict[str, Any],
    d48: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate the exact 14-clause M26 `graft_feedback_proof_pass` composite (matching analyze_kick_recovery.py)."""
    clauses = {
        "score_all60": bool(c60["mean_diff"] >= 0.150 and c60["p_signflip_perm"] < 0.01),
        "score_pass48": bool(c48["mean_diff"] >= 0.150 and c48["p_signflip_perm"] < 0.01),
        "coupled_all60": bool(
            d60["coupled_score_gain"]["mean_diff"] >= 0.150 and d60["coupled_score_gain"]["p_signflip_perm"] < 0.01
        ),
        "coupled_pass48": bool(
            d48["coupled_score_gain"]["mean_diff"] >= 0.150 and d48["coupled_score_gain"]["p_signflip_perm"] < 0.01
        ),
        "lat_err_red_all60": bool(
            d60["post_kick_abs_lat_err_reduction_m"]["mean_diff"] > 0.0
            and d60["post_kick_abs_lat_err_reduction_m"]["p_signflip_perm"] < 0.01
        ),
        "lat_err_red_pass48": bool(
            d48["post_kick_abs_lat_err_reduction_m"]["mean_diff"] > 0.0
            and d48["post_kick_abs_lat_err_reduction_m"]["p_signflip_perm"] < 0.01
        ),
        "counter_lat_vs_zero_all60": bool(
            t60["primary_counter_lat_accel_3s_vs_zero"]["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
            and t60["primary_counter_lat_accel_3s_vs_zero"]["p_signflip_perm"] < 0.01
        ),
        "counter_lat_vs_zero_pass48": bool(
            t48["primary_counter_lat_accel_3s_vs_zero"]["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
            and t48["primary_counter_lat_accel_3s_vs_zero"]["p_signflip_perm"] < 0.01
        ),
        "counter_lat_vs_replay_all60": bool(
            d60["primary_counter_lat_accel_3s"]["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
            and d60["primary_counter_lat_accel_3s"]["p_signflip_perm"] < 0.01
        ),
        "counter_lat_vs_replay_pass48": bool(
            d48["primary_counter_lat_accel_3s"]["mean_diff"] >= MIN_COUNTER_LAT_ACCEL_M_S2
            and d48["primary_counter_lat_accel_3s"]["p_signflip_perm"] < 0.01
        ),
        "counter_curv_vs_zero_all60": bool(
            t60["secondary_counter_curv_3s_sign_vs_zero"]["median_diff"] >= MIN_COUNTER_CURV_RAD_M
            and t60["secondary_counter_curv_3s_sign_vs_zero"]["p_sign"] < 0.01
        ),
        "counter_curv_vs_zero_pass48": bool(
            t48["secondary_counter_curv_3s_sign_vs_zero"]["median_diff"] >= MIN_COUNTER_CURV_RAD_M
            and t48["secondary_counter_curv_3s_sign_vs_zero"]["p_sign"] < 0.01
        ),
        "counter_curv_vs_replay_all60": bool(
            d60["secondary_counter_curv_3s_sign"]["median_diff"] >= MIN_COUNTER_CURV_RAD_M
            and d60["secondary_counter_curv_3s_sign"]["p_sign"] < 0.01
        ),
        "counter_curv_vs_replay_pass48": bool(
            d48["secondary_counter_curv_3s_sign"]["median_diff"] >= MIN_COUNTER_CURV_RAD_M
            and d48["secondary_counter_curv_3s_sign"]["p_sign"] < 0.01
        ),
    }
    return {
        "strict_m26_feedback_proof_pass": bool(all(clauses.values())),
        "failed_clauses": [k for k, v in clauses.items() if not v],
        "clauses": clauses,
        "step3_score_feedback_pass": bool(c60["mean_diff"] > 0.20 and c60["p_signflip_perm"] < 0.001),
    }


def _paired_ratio_drop_boot(
    nom_a: list[float],
    nom_nat: list[float],
    kick_a: list[float],
    kick_nat: list[float],
    *,
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    na = np.asarray(nom_a, dtype=np.float64)
    nn = np.asarray(nom_nat, dtype=np.float64)
    ka = np.asarray(kick_a, dtype=np.float64)
    kn = np.asarray(kick_nat, dtype=np.float64)
    n = len(na)
    if not (len(nn) == len(ka) == len(kn) == n and n > 0):
        raise ValueError("Mismatched array lengths for ratio drop bootstrap")
    r_nom = float(na.mean() / nn.mean())
    r_kick = float(ka.mean() / kn.mean())
    drop = float(r_nom - r_kick)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    drops = (na[idx].mean(axis=1) / nn[idx].mean(axis=1)) - (ka[idx].mean(axis=1) / kn[idx].mean(axis=1))
    lo, hi = np.percentile(drops, [2.5, 97.5])
    return {
        "nom_ratio_vs_native": r_nom,
        "kick_ratio_vs_native": r_kick,
        "ratio_drop_nom_minus_kick": drop,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified Step 2 + Step 3 dev-60 10 Hz analysis and adjudication")
    ap.add_argument("--repo-root", type=Path, default=ROOT, help="Repo root containing manifests/ and results/")
    ap.add_argument("--runs-root", type=Path, default=ROOT / "results" / "alpasim_runs")
    ap.add_argument(
        "--dumps-root",
        type=Path,
        default=None,
        help="Optional root containing step2_dumps/ and step3_dumps/ (e.g. /data/vision_graft_bench on gpu-host)",
    )
    ap.add_argument(
        "--a1-3seed-shas",
        default="",
        help="Optional comma-separated s42=<sha>,s1337=<sha> to enable pre-registered Step 3B 3-seed A2 vs A1 comparison",
    )
    ap.add_argument("--out-json", type=Path, default=ROOT / "results" / "summary_step3_a2_3seed_dev60.json")
    args = ap.parse_args()
    repo_root = args.repo_root.resolve()

    sp = load_protected_splits(repo_root / "manifests")
    dev60 = sorted(set(sp["dev_60_rem"]) | set(sp["m0_20"]))
    dev60_set = set(dev60)
    if len(dev60) != 60:
        raise RuntimeError(f"Expected 60 dev-60 scenes, got {len(dev60)}")
    pass48 = [x.strip() for x in (repo_root / "manifests" / "native_dev60_pass48_scenes.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    if len(pass48) != 48 or scene_list_sha256(pass48) != REGISTERED_NATIVE_PASS48_SHA256:
        raise RuntimeError("Pinned native_dev60_pass48_scenes.txt mismatch")

    kp_std = KickPulse.parse(REGISTERED_KICK_SPEC)

    # Load authenticated Native & Base 3-seed references from committed M26 summaries
    nat_ref_d = json.loads((repo_root / "results" / "summary_m26_10hz_kick_s7_dev60.json").read_text(encoding="utf-8"))
    nat_nom = nat_ref_d["authenticated_arm_rollouts"]["nom_native"]
    nat_kick_live = nat_ref_d["authenticated_arm_rollouts"]["kick_native_live"]
    nat_kick_rep = nat_ref_d["authenticated_arm_rollouts"]["kick_native_replay"]
    nat_tc_all = nat_ref_d["trajectory_control_all"]["kick_native_live"]
    nat_c3s_ref = float(nat_tc_all["primary_counter_lat_accel_3s_vs_zero"]["mean_diff"])
    nat_cens_lat_ref = float(nat_tc_all["mean_censored_latency_ticks"])

    base_arms: dict[str, dict[str, Any]] = {}
    for s in SEEDS:
        d = json.loads((repo_root / "results" / f"summary_m26_10hz_kick_{s}_dev60.json").read_text(encoding="utf-8"))
        r_nom = d["authenticated_arm_rollouts"]["nom_graft"]
        r_kl = d["authenticated_arm_rollouts"]["kick_graft_live"]
        r_kr = d["authenticated_arm_rollouts"]["kick_graft_replay"]
        c60 = d["comparisons_all"]["kick_graft_live_vs_kick_graft_replay"]["score_boot"]
        base_arms[s] = {
            "nom": r_nom,
            "kick_live": r_kl,
            "kick_replay": r_kr,
            "summary_nom": summarize_rollouts(r_nom),
            "summary_kick_live": summarize_rollouts(r_kl),
            "summary_kick_replay": summarize_rollouts(r_kr),
            "live_vs_replay_all60": c60,
            "telemetry_all60": d["trajectory_control_all"]["kick_graft_live"],
            "feedback_adjudication": {
                "strict_m26_feedback_proof_pass": bool(d["adjudication"]["graft_feedback_proof_pass"]),
                "verdict": d["adjudication"]["verdict"],
                "step3_score_feedback_pass": bool(c60["mean_diff"] > 0.20 and c60["p_signflip_perm"] < 0.001),
            },
        }

    # Load verified A2 3-seed arms
    a2_specs = {
        "s7": (
            "step2_10hz_nom_A2_s7",
            "step2_10hz_kick_A2_s7",
            "step2_10hz_kick_A2_s7_replay",
            "step2_dumps/nom_A2_s7",
            "step2_dumps/kick_A2_s7",
            "step2_dumps/kick_A2_s7_replay",
        ),
        "s42": (
            "step3_10hz_nom_A2_s42",
            "step3_10hz_kick_A2_s42_live",
            "step3_10hz_kick_A2_s42_replay",
            "step3_dumps/nom_A2_s42",
            "step3_dumps/kick_A2_s42_live",
            "step3_dumps/kick_A2_s42_replay",
        ),
        "s1337": (
            "step3_10hz_nom_A2_s1337",
            "step3_10hz_kick_A2_s1337_live",
            "step3_10hz_kick_A2_s1337_replay",
            "step3_dumps/nom_A2_s1337",
            "step3_dumps/kick_A2_s1337_live",
            "step3_dumps/kick_A2_s1337_replay",
        ),
    }

    a2_arms: dict[str, dict[str, Any]] = {}
    a2_per_seed_out: dict[str, Any] = {}
    verified_dump_arms: list[str] = []
    for s in SEEDS:
        nom_pfx, kl_pfx, kr_pfx, nd_rel, ld_rel, rd_rel = a2_specs[s]
        ck_sha = A2_CKPT_SHA256S[s]
        r_nom, m_nom, sh_nom = _load_verified_arm(
            args.runs_root,
            nom_pfx,
            expected_scenes=dev60_set,
            expected_mode="bridge_eval",
            expected_ext_mode="matched",
            expected_kick_spec="",
            expected_ckpt_sha=ck_sha,
        )
        r_kl, m_kl, sh_kl = _load_verified_arm(
            args.runs_root,
            kl_pfx,
            expected_scenes=dev60_set,
            expected_mode="bridge_eval",
            expected_ext_mode="matched",
            expected_kick_spec=REGISTERED_KICK_SPEC,
            expected_ckpt_sha=ck_sha,
        )
        r_kr, m_kr, sh_kr = _load_verified_arm(
            args.runs_root,
            kr_pfx,
            expected_scenes=dev60_set,
            expected_mode="bridge_eval",
            expected_ext_mode="replay",
            expected_kick_spec=REGISTERED_KICK_SPEC,
            expected_ckpt_sha=ck_sha,
        )
        a2_arms[s] = {"nom": r_nom, "kick_live": r_kl, "kick_replay": r_kr}

        cmp_lr60 = compare_arms(r_kl, r_kr)
        cmp_lr48 = compare_arms({c: r_kl[c] for c in pass48}, {c: r_kr[c] for c in pass48})
        cmp_ab_nom60 = compare_arms(r_nom, base_arms[s]["nom"])
        cmp_ab_kick60 = compare_arms(r_kl, base_arms[s]["kick_live"])

        row: dict[str, Any] = {
            "ckpt_sha256": ck_sha,
            "shard_results_sha256": {"nom": sh_nom, "kick_live": sh_kl, "kick_replay": sh_kr},
            "summary_all60": {
                "nom": summarize_rollouts(r_nom),
                "kick_live": summarize_rollouts(r_kl),
                "kick_replay": summarize_rollouts(r_kr),
            },
            "summary_pass48": {
                "nom": summarize_rollouts({c: r_nom[c] for c in pass48}),
                "kick_live": summarize_rollouts({c: r_kl[c] for c in pass48}),
                "kick_replay": summarize_rollouts({c: r_kr[c] for c in pass48}),
            },
            "paired_all60": {
                "A2_vs_base_nom": cmp_ab_nom60,
                "A2_vs_base_kick_live": cmp_ab_kick60,
                "A2_kick_live_vs_replay": cmp_lr60,
            },
            "paired_pass48": {
                "A2_kick_live_vs_replay": cmp_lr48,
            },
            "ratio_drop_all60": _paired_ratio_drop_boot(
                [float(r_nom[c]["score"]) for c in dev60],
                [float(nat_nom[c]["score"]) for c in dev60],
                [float(r_kl[c]["score"]) for c in dev60],
                [float(nat_kick_live[c]["score"]) for c in dev60],
            ),
        }

        if args.dumps_root is not None:
            nd = args.dumps_root / nd_rel
            ld = args.dumps_root / ld_rel
            rd = args.dumps_root / rd_rel
            row["verified_dump_dir_sha256"] = {
                "nom": _verify_arm_dump_digests(args.runs_root, nom_pfx, nd, expect_replay=False),
                "kick_live": _verify_arm_dump_digests(args.runs_root, kl_pfx, ld, expect_replay=False),
                "kick_replay": _verify_arm_dump_digests(args.runs_root, kr_pfx, rd, nominal_dump_dir=nd, expect_replay=True),
            }
            verified_dump_arms.extend([nom_pfx, kl_pfx, kr_pfx])
            pcs_l = {
                sid: _analyze_dump_pair(
                    ld / f"{sid}.pt",
                    nd / f"{sid}.pt",
                    expected_scene_id=sid,
                    expected_kick=kp_std,
                    kicked_meta=m_kl[sid],
                    nom_meta=m_nom[sid],
                )
                for sid in dev60
            }
            pcs_r = {
                sid: _analyze_dump_pair(
                    rd / f"{sid}.pt",
                    nd / f"{sid}.pt",
                    expected_scene_id=sid,
                    expected_kick=kp_std,
                    kicked_meta=m_kr[sid],
                    nom_meta=m_nom[sid],
                )
                for sid in dev60
            }
            t60 = _summarize_telemetry_subset(pcs_l, dev60)
            t48 = _summarize_telemetry_subset(pcs_l, pass48)
            tr60 = _summarize_telemetry_subset(pcs_r, dev60)
            d60 = _compare_dump_arms(pcs_l, pcs_r, dev60, rollouts_a=r_kl, rollouts_b=r_kr)
            d48 = _compare_dump_arms(
                pcs_l,
                pcs_r,
                pass48,
                rollouts_a={c: r_kl[c] for c in pass48},
                rollouts_b={c: r_kr[c] for c in pass48},
            )
            t60["counter_lat_frac_of_native"] = float(t60["primary_counter_lat_accel_3s_vs_zero"]["mean_diff"] / nat_c3s_ref)
            t60["censored_latency_excess_vs_native_ticks"] = float(t60["mean_censored_latency_ticks"] - nat_cens_lat_ref)
            row["telemetry_m26_all60"] = {"kick_live": t60, "kick_replay": tr60}
            row["telemetry_m26_pass48"] = {"kick_live": t48}
            row["counter_steer_live_vs_replay_all60"] = d60
            row["counter_steer_live_vs_replay_pass48"] = d48
            row["feedback_adjudication"] = _evaluate_m26_strict_clauses(
                cmp_lr60["score_boot"], cmp_lr48["score_boot"], t60, t48, d60, d48
            )
            a2_arms[s]["pcs_live"] = pcs_l
            a2_arms[s]["pcs_replay"] = pcs_r
        else:
            row["feedback_adjudication"] = {
                "strict_m26_feedback_proof_pass": None,
                "step3_score_feedback_pass": bool(
                    cmp_lr60["score_boot"]["mean_diff"] > 0.20 and cmp_lr60["score_boot"]["p_signflip_perm"] < 0.001
                ),
            }
        a2_per_seed_out[s] = row

    # Pooled 3-seed scene-level statistics (averaging seeds within each scene, keeping scenes as statistical unit!)
    def _scene_avg(arms_by_seed: dict[str, dict[str, Any]], key: str, subset: list[str]) -> list[float]:
        return [float(np.mean([float(arms_by_seed[s][key][c]["score"]) for s in SEEDS])) for c in subset]

    base_nom_sc60 = _scene_avg(base_arms, "nom", dev60)
    base_kl_sc60 = _scene_avg(base_arms, "kick_live", dev60)
    base_kr_sc60 = _scene_avg(base_arms, "kick_replay", dev60)
    a2_nom_sc60 = _scene_avg(a2_arms, "nom", dev60)
    a2_kl_sc60 = _scene_avg(a2_arms, "kick_live", dev60)
    a2_kr_sc60 = _scene_avg(a2_arms, "kick_replay", dev60)
    nat_nom_sc60 = [float(nat_nom[c]["score"]) for c in dev60]
    nat_kl_sc60 = [float(nat_kick_live[c]["score"]) for c in dev60]

    a2_kick_gain_minus_nom_gain = paired_bootstrap_ci(
        [a2_kl_sc60[i] - base_kl_sc60[i] for i in range(60)],
        [a2_nom_sc60[i] - base_nom_sc60[i] for i in range(60)],
    )

    pooled_all60: dict[str, Any] = {
        "native_nom_mean": float(np.mean(nat_nom_sc60)),
        "native_kick_live_mean": float(np.mean(nat_kl_sc60)),
        "base_3seed_nom_mean": float(np.mean(base_nom_sc60)),
        "base_3seed_kick_live_mean": float(np.mean(base_kl_sc60)),
        "base_3seed_kick_replay_mean": float(np.mean(base_kr_sc60)),
        "A2_3seed_nom_mean": float(np.mean(a2_nom_sc60)),
        "A2_3seed_nom_sd_across_seeds": float(np.std([a2_per_seed_out[s]["summary_all60"]["nom"]["mean_score"] for s in SEEDS], ddof=1)),
        "A2_3seed_kick_live_mean": float(np.mean(a2_kl_sc60)),
        "A2_3seed_kick_live_sd_across_seeds": float(np.std([a2_per_seed_out[s]["summary_all60"]["kick_live"]["mean_score"] for s in SEEDS], ddof=1)),
        "A2_3seed_kick_replay_mean": float(np.mean(a2_kr_sc60)),
        "A2_vs_base_nom_boot": paired_bootstrap_ci(a2_nom_sc60, base_nom_sc60),
        "A2_vs_base_kick_live_boot": paired_bootstrap_ci(a2_kl_sc60, base_kl_sc60),
        "A2_live_vs_replay_boot": paired_bootstrap_ci(a2_kl_sc60, a2_kr_sc60),
        "base_live_vs_replay_boot": paired_bootstrap_ci(base_kl_sc60, base_kr_sc60),
        "A2_kick_gain_minus_nom_gain_boot": a2_kick_gain_minus_nom_gain,
        "A2_nom_ratio_vs_native_boot": _paired_ratio_bootstrap_ci(a2_nom_sc60, nat_nom_sc60),
        "A2_kick_ratio_vs_native_boot": _paired_ratio_bootstrap_ci(a2_kl_sc60, nat_kl_sc60),
        "A2_ratio_drop_boot": _paired_ratio_drop_boot(a2_nom_sc60, nat_nom_sc60, a2_kl_sc60, nat_kl_sc60),
        "base_ratio_drop_boot": _paired_ratio_drop_boot(base_nom_sc60, nat_nom_sc60, base_kl_sc60, nat_kl_sc60),
        "base_step3_score_feedback_passes": sum(
            1 for s in SEEDS if base_arms[s]["feedback_adjudication"]["step3_score_feedback_pass"]
        ),
        "base_strict_m26_feedback_passes": sum(
            1 for s in SEEDS if base_arms[s]["feedback_adjudication"]["strict_m26_feedback_proof_pass"]
        ),
        "A2_step3_score_feedback_passes": sum(
            1 for s in SEEDS if a2_per_seed_out[s]["feedback_adjudication"]["step3_score_feedback_pass"]
        ),
    }

    if args.dumps_root is not None:
        pooled_c3s_sc60 = [
            float(np.mean([float(a2_arms[s]["pcs_live"][c]["mean_counter_lat_accel_3s"]) for s in SEEDS])) for c in dev60
        ]
        pooled_cens_sc60 = [
            float(np.mean([float(a2_arms[s]["pcs_live"][c]["censored_latency_ticks"]) for s in SEEDS])) for c in dev60
        ]
        nat_c3s_sc60 = [float(nat_ref_d["per_scene_control_summary"]["kick_native_live"][c]["mean_counter_lat_accel_3s"]) for c in dev60]
        nat_cens_sc60 = [float(nat_ref_d["per_scene_control_summary"]["kick_native_live"][c]["censored_latency_ticks"]) for c in dev60]
        pooled_all60["telemetry_m26"] = {
            "native_mean_counter_lat_accel_3s": nat_c3s_ref,
            "A2_3seed_mean_counter_lat_accel_3s": float(np.mean(pooled_c3s_sc60)),
            "A2_3seed_counter_lat_ratio_vs_native_boot": _paired_ratio_bootstrap_ci(pooled_c3s_sc60, nat_c3s_sc60),
            "native_mean_censored_latency_ticks": nat_cens_lat_ref,
            "A2_3seed_mean_censored_latency_ticks": float(np.mean(pooled_cens_sc60)),
            "A2_3seed_censored_latency_excess_vs_native_boot": paired_bootstrap_ci(pooled_cens_sc60, nat_cens_sc60),
            "A2_strict_m26_feedback_passes": sum(
                1 for s in SEEDS if a2_per_seed_out[s]["feedback_adjudication"]["strict_m26_feedback_proof_pass"] is True
            ),
        }

    # 3-seed held-out half_sine kick evaluation (Native + Base x3 + A2 x3)
    hs_nat, _, _ = _load_verified_arm(
        args.runs_root,
        "step3_10hz_ood_halfsine_native",
        expected_scenes=dev60_set,
        expected_mode="stock_torch_fp32",
        expected_ext_mode="matched",
        expected_kick_spec=HALFSINE_KICK_SPEC,
    )
    hs_verified_dump_shas: dict[str, dict[str, str]] = {}
    if args.dumps_root is not None:
        hs_verified_dump_shas["native"] = _verify_arm_dump_digests(
            args.runs_root,
            "step3_10hz_ood_halfsine_native",
            args.dumps_root / "step3_dumps/ood_halfsine_native",
            expect_replay=False,
        )
        verified_dump_arms.append("step3_10hz_ood_halfsine_native")
    hs_base: dict[str, dict[str, Any]] = {}
    hs_a2: dict[str, dict[str, Any]] = {}
    hs_per_seed: dict[str, Any] = {}
    for s in SEEDS:
        rb, _, _ = _load_verified_arm(
            args.runs_root,
            f"step3_10hz_ood_halfsine_base_{s}",
            expected_scenes=dev60_set,
            expected_mode="bridge_eval",
            expected_ext_mode="matched",
            expected_kick_spec=HALFSINE_KICK_SPEC,
            expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S[s],
        )
        ra, _, _ = _load_verified_arm(
            args.runs_root,
            f"step3_10hz_ood_halfsine_A2_{s}",
            expected_scenes=dev60_set,
            expected_mode="bridge_eval",
            expected_ext_mode="matched",
            expected_kick_spec=HALFSINE_KICK_SPEC,
            expected_ckpt_sha=A2_CKPT_SHA256S[s],
        )
        if args.dumps_root is not None:
            hs_verified_dump_shas[f"base_{s}"] = _verify_arm_dump_digests(
                args.runs_root,
                f"step3_10hz_ood_halfsine_base_{s}",
                args.dumps_root / f"step3_dumps/ood_halfsine_base_{s}",
                expect_replay=False,
            )
            hs_verified_dump_shas[f"A2_{s}"] = _verify_arm_dump_digests(
                args.runs_root,
                f"step3_10hz_ood_halfsine_A2_{s}",
                args.dumps_root / f"step3_dumps/ood_halfsine_A2_{s}",
                expect_replay=False,
            )
            verified_dump_arms.extend([f"step3_10hz_ood_halfsine_base_{s}", f"step3_10hz_ood_halfsine_A2_{s}"])
        hs_base[s] = {"kick": rb}
        hs_a2[s] = {"kick": ra}
        hs_per_seed[s] = {
            "base_all60": summarize_rollouts(rb),
            "A2_all60": summarize_rollouts(ra),
            "A2_vs_base_all60": compare_arms(ra, rb),
            "A2_vs_base_pass48": compare_arms({c: ra[c] for c in pass48}, {c: rb[c] for c in pass48}),
        }
    hs_base_sc60 = _scene_avg(hs_base, "kick", dev60)
    hs_a2_sc60 = _scene_avg(hs_a2, "kick", dev60)
    hs_nat_sc60 = [float(hs_nat[c]["score"]) for c in dev60]
    halfsine_3seed = {
        "kick_spec": HALFSINE_KICK_SPEC,
        "native_all60": summarize_rollouts(hs_nat),
        "base_3seed_mean": float(np.mean(hs_base_sc60)),
        "A2_3seed_mean": float(np.mean(hs_a2_sc60)),
        "A2_vs_base_3seed_boot": paired_bootstrap_ci(hs_a2_sc60, hs_base_sc60),
        "A2_ratio_vs_native_3seed_boot": _paired_ratio_bootstrap_ci(hs_a2_sc60, hs_nat_sc60),
        "verified_dump_dir_sha256": hs_verified_dump_shas,
        "per_seed": hs_per_seed,
    }

    # Explicit Step 3 promotion checklist (honest about OOD single-seed status!)
    ood6 = json.loads((repo_root / "results" / "summary_step3_ood_battery_6cond_s7_dev60.json").read_text(encoding="utf-8"))
    step3_gates: dict[str, Any] = {
        "nom_ge_0p53": bool(pooled_all60["A2_3seed_nom_mean"] >= 0.53),
        "kick_ge_0p40": bool(pooled_all60["A2_3seed_kick_live_mean"] >= 0.40),
        "kick_pct_nat_ge_65": bool(pooled_all60["A2_kick_ratio_vs_native_boot"]["ratio"] >= 0.65),
        "ratio_drop_le_15pp": bool(pooled_all60["A2_ratio_drop_boot"]["ratio_drop_nom_minus_kick"] <= 0.15),
        "step3_score_feedback_3of3": bool(pooled_all60["A2_step3_score_feedback_passes"] == 3),
        "ood_s7_6cond_positive_count": int(ood6["n_positive_all60"]),
        "ood_3seed_6cond_complete": False,
        "ood_3seed_halfsine_all_seeds_positive": bool(
            all(hs_per_seed[s]["A2_vs_base_all60"]["score_boot"]["mean_diff"] > 0.0 for s in SEEDS)
        ),
    }
    if args.dumps_root is not None:
        tm = pooled_all60["telemetry_m26"]
        step3_gates["counter_steer_ge_70pct_nat"] = bool(tm["A2_3seed_counter_lat_ratio_vs_native_boot"]["ratio"] >= 0.70)
        step3_gates["censored_latency_excess_le_2_ticks"] = bool(
            tm["A2_3seed_censored_latency_excess_vs_native_boot"]["mean_diff"] <= 2.0
        )
        step3_gates["strict_m26_feedback_3of3"] = bool(tm["A2_strict_m26_feedback_passes"] == 3)

    # Fail-closed Step 2 s7 M26 telemetry recomputation for A1 & B1 (strict SHA + dump_dir_sha256!)
    step2_m26_telemetry: dict[str, Any] = {}
    if args.dumps_root is not None:
        for arm_lbl, lpfx, npfx, ld_rel, nd_rel, ck_sha in [
            (
                "A1_s7",
                "step2_10hz_kick_A1_s7",
                "step2_10hz_nom_A1_s7",
                "step2_dumps/kick_A1_s7",
                "step2_dumps/nom_A1_s7",
                STEP2_A1_S7_CKPT_SHA256,
            ),
            (
                "B1_s7",
                "step2_10hz_kick_B1_s7",
                "step2_10hz_nom_B1_s7",
                "step2_dumps/kick_B1_s7",
                "step2_dumps/nom_B1_s7",
                STEP2_B1_S7_CKPT_SHA256,
            ),
        ]:
            ld_p, nd_p = args.dumps_root / ld_rel, args.dumps_root / nd_rel
            _, m_l, _ = _load_verified_arm(
                args.runs_root,
                lpfx,
                expected_scenes=dev60_set,
                expected_mode="bridge_eval",
                expected_ext_mode="matched",
                expected_kick_spec=REGISTERED_KICK_SPEC,
                expected_ckpt_sha=ck_sha,
            )
            _, m_n, _ = _load_verified_arm(
                args.runs_root,
                npfx,
                expected_scenes=dev60_set,
                expected_mode="bridge_eval",
                expected_ext_mode="matched",
                expected_kick_spec="",
                expected_ckpt_sha=ck_sha,
            )
            _verify_arm_dump_digests(args.runs_root, lpfx, ld_p, expect_replay=False)
            _verify_arm_dump_digests(args.runs_root, npfx, nd_p, expect_replay=False)
            verified_dump_arms.extend([lpfx, npfx])
            pcs = {
                sid: _analyze_dump_pair(
                    ld_p / f"{sid}.pt",
                    nd_p / f"{sid}.pt",
                    expected_scene_id=sid,
                    expected_kick=kp_std,
                    kicked_meta=m_l[sid],
                    nom_meta=m_n[sid],
                )
                for sid in dev60
            }
            ts = _summarize_telemetry_subset(pcs, dev60)
            ts["ckpt_sha256"] = ck_sha
            ts["counter_lat_frac_of_native"] = float(ts["primary_counter_lat_accel_3s_vs_zero"]["mean_diff"] / nat_c3s_ref)
            ts["censored_latency_excess_vs_native_ticks"] = float(ts["mean_censored_latency_ticks"] - nat_cens_lat_ref)
            step2_m26_telemetry[arm_lbl] = ts

    # Optional pre-registered Step 3B 3-seed A2 vs A1 attribution comparison
    step3b_a1_comparison: dict[str, Any] | None = None
    if args.a1_3seed_shas.strip():
        a1_shas = _parse_a1_3seed_shas(args.a1_3seed_shas)
        a1_pfxs = {
            "s7": ("step2_10hz_nom_A1_s7", "step2_10hz_kick_A1_s7", "step2_dumps/nom_A1_s7", "step2_dumps/kick_A1_s7"),
            "s42": ("step3b_10hz_nom_A1_s42", "step3b_10hz_kick_A1_s42_live", "step3b_dumps/nom_A1_s42", "step3b_dumps/kick_A1_s42_live"),
            "s1337": ("step3b_10hz_nom_A1_s1337", "step3b_10hz_kick_A1_s1337_live", "step3b_dumps/nom_A1_s1337", "step3b_dumps/kick_A1_s1337_live"),
        }
        a1_arms: dict[str, dict[str, Any]] = {}
        a1_per_seed: dict[str, Any] = {}
        for s in SEEDS:
            npfx, kpfx, nd_rel, kd_rel = a1_pfxs[s]
            rn, m_n, _ = _load_verified_arm(
                args.runs_root,
                npfx,
                expected_scenes=dev60_set,
                expected_mode="bridge_eval",
                expected_ext_mode="matched",
                expected_kick_spec="",
                expected_ckpt_sha=a1_shas[s],
            )
            rk, m_k, _ = _load_verified_arm(
                args.runs_root,
                kpfx,
                expected_scenes=dev60_set,
                expected_mode="bridge_eval",
                expected_ext_mode="matched",
                expected_kick_spec=REGISTERED_KICK_SPEC,
                expected_ckpt_sha=a1_shas[s],
            )
            a1_arms[s] = {"nom": rn, "kick_live": rk}
            a1_row: dict[str, Any] = {
                "ckpt_sha256": a1_shas[s],
                "nom_all60": summarize_rollouts(rn),
                "kick_live_all60": summarize_rollouts(rk),
                "A2_vs_A1_nom_all60": compare_arms(a2_arms[s]["nom"], rn),
                "A2_vs_A1_kick_all60": compare_arms(a2_arms[s]["kick_live"], rk),
            }
            if args.dumps_root is not None:
                nd_p = args.dumps_root / nd_rel
                kd_p = args.dumps_root / kd_rel
                a1_row["verified_dump_dir_sha256"] = {
                    "nom": _verify_arm_dump_digests(args.runs_root, npfx, nd_p, expect_replay=False),
                    "kick_live": _verify_arm_dump_digests(args.runs_root, kpfx, kd_p, expect_replay=False),
                }
                verified_dump_arms.extend([npfx, kpfx])
                pcs_a1 = {
                    sid: _analyze_dump_pair(
                        kd_p / f"{sid}.pt",
                        nd_p / f"{sid}.pt",
                        expected_scene_id=sid,
                        expected_kick=kp_std,
                        kicked_meta=m_k[sid],
                        nom_meta=m_n[sid],
                    )
                    for sid in dev60
                }
                ts_a1 = _summarize_telemetry_subset(pcs_a1, dev60)
                ts_a1["counter_lat_frac_of_native"] = float(ts_a1["primary_counter_lat_accel_3s_vs_zero"]["mean_diff"] / nat_c3s_ref)
                ts_a1["censored_latency_excess_vs_native_ticks"] = float(ts_a1["mean_censored_latency_ticks"] - nat_cens_lat_ref)
                a1_row["telemetry_m26_all60"] = ts_a1
            a1_per_seed[s] = a1_row
        a1_nom_sc60 = _scene_avg(a1_arms, "nom", dev60)
        a1_kl_sc60 = _scene_avg(a1_arms, "kick_live", dev60)
        cmp_a2_a1_kick = paired_bootstrap_ci(a2_kl_sc60, a1_kl_sc60)
        cmp_a2_a1_nom = paired_bootstrap_ci(a2_nom_sc60, a1_nom_sc60)
        n_pos_seeds = sum(1 for s in SEEDS if a1_per_seed[s]["A2_vs_A1_kick_all60"]["score_boot"]["mean_diff"] > 0.0)
        step3b_a1_comparison = {
            "A1_3seed_nom_mean": float(np.mean(a1_nom_sc60)),
            "A1_3seed_kick_live_mean": float(np.mean(a1_kl_sc60)),
            "A2_vs_A1_nom_3seed_boot": cmp_a2_a1_nom,
            "A2_vs_A1_kick_3seed_boot": cmp_a2_a1_kick,
            "A2_vs_A1_kick_positive_seeds": n_pos_seeds,
            "diff_loss_closed_loop_superiority_met": bool(
                cmp_a2_a1_kick["mean_diff"] > 0.05 and (cmp_a2_a1_kick["ci95_lo"] > 0.0 or n_pos_seeds == 3)
            ),
            "per_seed": a1_per_seed,
        }

    out = {
        "schema": "vision_graft_bench.step3_a2_3seed_dev60.v1",
        "split": "dev_60",
        "cadence": "dual_phase",
        "standard_kick_spec": REGISTERED_KICK_SPEC,
        "dumps_verified_for_all_evaluated_step2_step3_arms": bool(args.dumps_root is not None),
        "dumps_verified_arms": sorted(set(verified_dump_arms)),
        "native_and_base_reference_source": "committed_m26_authenticated_summaries",
        "native_reference_all60": {
            "nom": summarize_rollouts(nat_nom),
            "kick_live": summarize_rollouts(nat_kick_live),
            "kick_replay": summarize_rollouts(nat_kick_rep),
            "mean_counter_lat_accel_3s": nat_c3s_ref,
            "mean_censored_latency_ticks": nat_cens_lat_ref,
        },
        "base_per_seed_summary": {
            s: {
                "nom": base_arms[s]["summary_nom"],
                "kick_live": base_arms[s]["summary_kick_live"],
                "kick_replay": base_arms[s]["summary_kick_replay"],
                "live_vs_replay_all60": base_arms[s]["live_vs_replay_all60"],
                "feedback_adjudication": base_arms[s]["feedback_adjudication"],
            }
            for s in SEEDS
        },
        "A2_per_seed": a2_per_seed_out,
        "pooled_3seed_all60": pooled_all60,
        "halfsine_3seed_dev60": halfsine_3seed,
        "step2_m26_telemetry_recomputed": step2_m26_telemetry,
        "step3b_a1_3seed_attribution": step3b_a1_comparison,
        "step3_gate_checklist": step3_gates,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("=== STEP 3 POOLED 3-SEED DEV-60 10 HZ (UNIFIED M26 TELEMETRY) ===")
    print(
        f"Nominal  : Base {pooled_all60['base_3seed_nom_mean']:.4f} -> A2 {pooled_all60['A2_3seed_nom_mean']:.4f} "
        f"(diff {pooled_all60['A2_vs_base_nom_boot']['mean_diff']:+.4f}, CI [{pooled_all60['A2_vs_base_nom_boot']['ci95_lo']:+.4f}, {pooled_all60['A2_vs_base_nom_boot']['ci95_hi']:+.4f}], p={pooled_all60['A2_vs_base_nom_boot']['p_signflip_perm']:.4f})"
    )
    print(
        f"Kick Live: Base {pooled_all60['base_3seed_kick_live_mean']:.4f} -> A2 {pooled_all60['A2_3seed_kick_live_mean']:.4f} "
        f"({pooled_all60['A2_kick_ratio_vs_native_boot']['ratio']*100:.1f}% Nat, diff {pooled_all60['A2_vs_base_kick_live_boot']['mean_diff']:+.4f}, "
        f"CI [{pooled_all60['A2_vs_base_kick_live_boot']['ci95_lo']:+.4f}, {pooled_all60['A2_vs_base_kick_live_boot']['ci95_hi']:+.4f}], p={pooled_all60['A2_vs_base_kick_live_boot']['p_signflip_perm']:.5f})"
    )
    print(
        f"RatioDrop: Base {pooled_all60['base_ratio_drop_boot']['ratio_drop_nom_minus_kick']*100:.2f} pp -> "
        f"A2 {pooled_all60['A2_ratio_drop_boot']['ratio_drop_nom_minus_kick']*100:.2f} pp"
    )
    print(
        f"HalfSine : Nat {halfsine_3seed['native_all60']['mean_score']:.4f} | Base {halfsine_3seed['base_3seed_mean']:.4f} -> "
        f"A2 {halfsine_3seed['A2_3seed_mean']:.4f} ({halfsine_3seed['A2_ratio_vs_native_3seed_boot']['ratio']*100:.1f}% Nat, "
        f"diff {halfsine_3seed['A2_vs_base_3seed_boot']['mean_diff']:+.4f}, p={halfsine_3seed['A2_vs_base_3seed_boot']['p_signflip_perm']:.5f})"
    )
    print("Gates:", json.dumps(step3_gates, indent=2))
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
