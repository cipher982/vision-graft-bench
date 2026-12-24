#!/usr/bin/env python3
"""Standardized offline recovery assay for rapid Step 2 screening on unseen trajectories.

Evaluates one or more bridge checkpoints on:
  1. Unseen 44-scene AlpaSim kicked vs unkicked counterfactual pairs (`mv_dagger44_kicked` vs `kick2`),
     scoring BOTH all-44 scenes (with TRUE applied kick sign from raw dumps) AND the 38-scene moving
     subset:
       - Early (0.2-0.8 s) signed counter-steering & % of Native (None when Native <= 0)
       - Peak (1.0-1.6 s) signed counter-steering & % of Native (None when Native <= 0)
       - 2.0x perturbation amplification monotonicity: strictly `amp2x > 1.0x > 0.0`
       - Exact Jacobian alignment cos(dz_pred, g_graft) and ||dz_pred||/||dz_nat|| on 0.2-0.8 s
     Fails closed on checkpoints trained with `mv_dagger44` (`paired_sim_pair` or `extra_dagger_chunks`)
     unless `--allow-indist-sim-ckpt` is passed (in which case marks `promotion_eligible=False`).
  2. Unseen nominal PAI-AV `val36`, untouched `val36_unseen20` (excluding the 16 clips inspected in
     Step 1 Teacher Gate), and 3DGS `val5_3dgs` (`pai_mv_val_bundle.pt`), using exact 0..T5-1 zero-padded
     warmup parity matching `train_scaled_bridge.py::_gather_batch` bit-for-bit!

Zero `assert` statements; fail-closed checks; runs on CPU or GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.spatial_world_ft.ft_policy_torch import N_FRAMES, load_fairy_tale_policy_torch
from experiments.vision_bridge_bench.homotopy_bridge import build_homotopy_bridge
from experiments.vision_bridge_bench.split_guard import scene_list_sha256

DEFAULT_DATA_DIR = Path(
    "/data/vision_graft_bench/scratch/phase_a2_probe_data"
)
DEFAULT_STEP1_JSON = ROOT / "results" / "step1_yaw_twin_teacher_gate.json"

PINNED_ASSAY_FILE_SHA256: dict[str, str] = {
    "model.swft_policy_torch.pt": "169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8",
    "mv_dagger44_kicked_vjepa2_wt_4x8_4f.pt": "3679cc2d25c8a53d0279917883ed0cd348c9704067f79aff0456cfb730cde31a",
    "mv_dagger44_kick2_vjepa2_wt_4x8_4f.pt": "da4557b1dac83ab225d07333aeda809cbf2dff7af78ae22f717e73a4b00f2d78",
    "pai_mv_val_bundle.pt": "c1232cdf47796de213a6b4bea905fa5e025079708da86c1d25d1b736cad1d11d",
    "mv_dagger44_true_signs.json": "7f3b1a3710ffff5fc84d59706021a10948acaca990d24c15d1bdba23ff00d22d",
    "step1_yaw_twin_teacher_gate.json": "34e4532cf79c071dd42a9611239f386d530426a2f535efa38e5e430dd1a5757c",
}
PINNED_ASSAY_SCENE_SHA256: dict[str, tuple[int, str]] = {
    "mv_dagger44_all": (44, "2407eea888f77a07b2947fa01a7f277747588f100da3cf7680a678f70a4ceceb"),
    "mv_dagger44_moving": (38, "60b7ad840af5f3b36eb4ce8625dc3191df11ce896cb940b33b69cd7f8a579758"),
    "val36_all": (36, "89520e6824f6f38e50625248049da8dcee12a2ce29f012fb789a029354aa55e0"),
    "step1_excluded": (16, "d4c5b3a7eceb7acf6080b747f21666259b7f1cf8af95455bcdcf5dfe7bdf3913"),
    "val36_unseen20": (20, "aaad8a04013fac68abf5ace939b52cd27f97c6a3005fcf2eac32cde61d32523d"),
    "val5_3dgs": (5, "abc9f8374aa45d486bb045e842768cc516ac83902f5aa30e2dce215dfcf2420f"),
}


def _verify_pinned_file(path: Path, key: str) -> str:
    if not path.is_file():
        raise RuntimeError(f"Missing pinned assay input {key}: {path}")
    got = _sha256_file(path)
    want = PINNED_ASSAY_FILE_SHA256[key]
    if got != want:
        raise RuntimeError(f"Pinned assay input SHA-256 mismatch for {key} ({path}): got {got} != {want}")
    return got


def _verify_pinned_scenes(scenes: list[str], key: str) -> str:
    want_n, want_sha = PINNED_ASSAY_SCENE_SHA256[key]
    uniq = sorted({str(s).strip() for s in scenes})
    if len(scenes) != len(uniq):
        raise RuntimeError(f"Duplicate scene IDs in pinned assay split {key}: raw={len(scenes)} uniq={len(uniq)}")
    got_sha = scene_list_sha256(uniq)
    if len(uniq) != want_n or got_sha != want_sha:
        raise RuntimeError(
            f"Pinned assay split {key} mismatch: got n={len(uniq)} sha={got_sha} != expected n={want_n} sha={want_sha}"
        )
    return got_sha


def _select_unseen_val36(val36_all: list[dict[str, Any]], step1_json: Path) -> tuple[list[dict[str, Any]], set[str]]:
    """Fail-closed selection of the exact 20 untouched val36 clips excluding the 16 Step 1 diagnostic clips."""
    _verify_pinned_file(step1_json, "step1_yaw_twin_teacher_gate.json")
    s1 = json.loads(step1_json.read_text(encoding="utf-8"))
    clips = s1.get("clips")
    if not isinstance(clips, list) or not clips:
        raise RuntimeError(f"Invalid or empty clips list in {step1_json}")
    step1_uuids = sorted({str(c["clip_id"]).strip() for c in clips if str(c.get("clip_id", "")).strip()})
    _verify_pinned_scenes(step1_uuids, "step1_excluded")
    step1_set = set(step1_uuids)
    all_sids = [str(r["scene_id"]).strip() for r in val36_all]
    _verify_pinned_scenes(all_sids, "val36_all")
    excluded = [r for r in val36_all if str(r["scene_id"]).removeprefix("pai-").removeprefix("clipgt-") in step1_set]
    unseen = [r for r in val36_all if str(r["scene_id"]).removeprefix("pai-").removeprefix("clipgt-") not in step1_set]
    if len(excluded) != 16:
        raise RuntimeError(f"Expected exactly 16 Step 1 exclusions from val36, got {len(excluded)}")
    _verify_pinned_scenes([str(r["scene_id"]).strip() for r in unseen], "val36_unseen20")
    return unseen, step1_set


REGISTERED_STEP2_CANDIDATES = ("A2", "A2_lswft")
PINNED_STEP2_MV962_SCENES_SHA256 = "d0bdf152477a302a92a5abeee6cf92e1400787d13582baf6c71ff64e714b1a18"
PINNED_STEP2_INIT_S7_SHA256 = "7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409"
PINNED_STEP2_TRAIN_CACHE_SHA256 = "37c36b771a6eedcee6c69dad2b8d21b94d08b3169597da5d32540453033896dd"
PINNED_STEP2_NOMINAL_CHUNKS_SHA256: dict[str, str] = {
    "pai_mv_chunk_0001.pt": "ca6950597a7a6e04ef712b785ae270e5ab65f9a0acd9545f8b2cb37d3f42a02d",
    "pai_mv_chunk_0002.pt": "0c457842c21ac5ab270b420e6d914b9783fb28595e24dd644643b5b0391dbe6a",
    "pai_mv_chunk_0003.pt": "c44f614bdd50e20725f9616a4c4c12c2a6e6c25792edca1ac9513b193c8fc9a7",
    "pai_mv_chunk_0004.pt": "2b325c0d6efde296216fead1779a1cd9bc8c73eb4d5562efdca80b8e521fdfb0",
    "pai_mv_chunk_0005.pt": "284d652c53f9161b26062dc1026b60a3a3c4d9423fc6a1c519c166bf4a511257",
    "pai_mv_chunk_0006.pt": "ccf9233958de35909910d5d4dd6a81b6c4fd81360a8f9b5fed68bec954c0a2d5",
    "pai_mv_chunk_0007.pt": "0ec84349c91fe08116167932e3c0ef4e84e66b2b318ae35ee800e50eb2d64099",
    "pai_mv_chunk_0008.pt": "f72c2338f27a50dd0da206db262133a62d139ab82d31ecf7bd07222febf5beb6",
    "pai_mv_chunk_0009.pt": "cdb0e43d263734d5834f616604a196e2a5eb566e274537767baed90f8d217bd3",
}
PINNED_STEP2_TWIN_CHUNKS_SHA256: dict[str, str] = {
    "pai_yaw_twins_c0000.pt": "ec2ab402d94f109fb7e14a2adaa60722a9bdda217759451b02889a1805ccbfdb",
    "pai_yaw_twins_c0001.pt": "dd1f81b8e2ed6992343ec02c70e54f6ef0d71efb50ac88f9259e1790453a4f00",
    "pai_yaw_twins_c0002.pt": "a1a21cfe10f11e50b1f11542aff0530b0cc0f0a9b56692661ab90e310c0bc05d",
    "pai_yaw_twins_c0003.pt": "80cf6da77dec5278594abc40baa5702b8a8150121f6b955f7610e14e5173675c",
    "pai_yaw_twins_c0004.pt": "6bad537673be3b8c46fab22d6379d11784a60f81b889e9790e81c595e6ff73a8",
}
EXPECTED_STEP2_TWIN_CHUNKS = tuple(sorted(PINNED_STEP2_TWIN_CHUNKS_SHA256))


def _extract_ckpt_provenance(ck: dict[str, Any], *, ckpt_path: Path | None = None, ckpt_sha256: str = "") -> dict[str, Any]:
    raw_tw = str(ck.get("paired_twin_chunks", "") or "")
    tw_tuple = sorted(x.strip() for x in raw_tw.split(",") if x.strip())
    raw_extra = ck.get("extra_train_chunks_sha256")
    extra_shas = {str(k): str(v) for k, v in raw_extra.items()} if isinstance(raw_extra, dict) else {}
    report_final_sha_match: bool | None = None
    if ckpt_path is not None and ckpt_sha256:
        rn = str(ck.get("run_name", "") or "").strip()
        rep_p = ckpt_path.parent / f"{rn}.json" if rn else None
        if rep_p is not None and rep_p.is_file():
            rep_d = json.loads(rep_p.read_text(encoding="utf-8"))
            report_final_sha_match = bool(str(rep_d.get("ckpt_final_sha256", "")).strip() == ckpt_sha256)
    return {
        "run_name": str(ck.get("run_name", "") or ""),
        "checkpoint_kind": str(ck.get("checkpoint_kind", "") or ""),
        "saved_step": int(ck.get("saved_step", -1) if ck.get("saved_step") is not None else -1),
        "report_final_sha_match": report_final_sha_match,
        "encoder_spec": str(ck.get("encoder_spec", "") or ""),
        "arch": str(ck.get("arch", "") or ""),
        "lora_rank": int(ck.get("lora_rank", 0) or 0),
        "include_3dgs": bool(ck.get("include_3dgs", False)),
        "loss_mode": str(ck.get("loss_mode", "") or ""),
        "steps": int(ck.get("steps", -1) if ck.get("steps") is not None else -1),
        "batch_size": int(ck.get("batch_size", -1) if ck.get("batch_size") is not None else -1),
        "lr": float(ck.get("lr", -1.0) if ck.get("lr") is not None else -1.0),
        "seed": int(ck.get("seed", -1) if ck.get("seed") is not None else -1),
        "train_scenes_sha256": str(ck.get("train_scenes_sha256", "") or ""),
        "expected_train_scenes_sha256": str(ck.get("expected_train_scenes_sha256", "") or ""),
        "train_cache_sha256": str(ck.get("train_cache_sha256", "") or ""),
        "val_bundle_sha256": str(ck.get("val_bundle_sha256", "") or ""),
        "extra_train_chunks_sha256": extra_shas,
        "init_ckpt_sha256": str(ck.get("init_ckpt_sha256", "") or ""),
        "policy_pt_sha256": str(ck.get("policy_pt_sha256", "") or ""),
        "point_policy_weight": float(ck.get("point_policy_weight", 0.0) or 0.0),
        "point_policy_mode": str(ck.get("point_policy_mode", "none") or "none"),
        "point_policy_sha256": str(ck.get("point_policy_sha256", "") or ""),
        "freeze_base": bool(ck.get("freeze_base", False)),
        "tube_noise_std": float(ck.get("tube_noise_std", 0.0) or 0.0),
        "paired_twin_chunks": tw_tuple,
        "paired_sim_pair": str(ck.get("paired_sim_pair", "") or ""),
        "extra_dagger_chunks": str(ck.get("extra_dagger_chunks", "") or ""),
        "twin_batch_frac": float(ck.get("twin_batch_frac", 0.0) or 0.0),
        "twin_active_oversample": float(ck.get("twin_active_oversample", 0.0) or 0.0),
        "diff_act_weight": float(ck.get("diff_act_weight", 0.0) or 0.0),
        "diff_z_weight": float(ck.get("diff_z_weight", 0.0) or 0.0),
        "diff_mid_weight": float(ck.get("diff_mid_weight", 0.0) or 0.0),
    }


def _validate_step2_arm_provenance(arm_name: str, prov: dict[str, Any]) -> list[str]:
    """Return list of provenance errors for a registered Step 2 control/candidate arm (empty == valid)."""
    errs: list[str] = []
    if not isinstance(prov, dict) or not prov:
        return ["missing_provenance"]
    if prov.get("checkpoint_kind") != "final":
        errs.append(f"checkpoint_kind={prov.get('checkpoint_kind')!r}!=final")
    if int(prov.get("saved_step", -1)) != 4000:
        errs.append(f"saved_step={prov.get('saved_step')!r}!=4000")
    if prov.get("report_final_sha_match") is not True:
        errs.append(f"report_final_sha_match={prov.get('report_final_sha_match')!r}!=True")
    if prov.get("encoder_spec") != "vjepa2_wt_4x8_4f":
        errs.append(f"encoder_spec={prov.get('encoder_spec')!r}")
    if prov.get("arch") != "ray_xattn_6m":
        errs.append(f"arch={prov.get('arch')!r}!=ray_xattn_6m")
    if int(prov.get("lora_rank", -1)) != 0:
        errs.append(f"lora_rank={prov.get('lora_rank')!r}!=0")
    if bool(prov.get("include_3dgs", False)):
        errs.append("include_3dgs=True")
    if abs(float(prov.get("point_policy_weight", 0.0))) > 1e-8 or prov.get("point_policy_mode", "none") not in ("none", "") or str(prov.get("point_policy_sha256", "") or ""):
        errs.append(f"prohibited_point_policy=({prov.get('point_policy_weight')},{prov.get('point_policy_mode')})")
    if bool(prov.get("freeze_base", False)):
        errs.append("prohibited_freeze_base=True")
    if abs(float(prov.get("tube_noise_std", 0.0))) > 1e-8:
        errs.append(f"prohibited_tube_noise_std={prov.get('tube_noise_std')}")
    if str(prov.get("paired_sim_pair", "") or "").strip():
        errs.append("nonempty_paired_sim_pair")
    if str(prov.get("extra_dagger_chunks", "") or "").strip():
        errs.append("nonempty_extra_dagger_chunks")
    if prov.get("train_scenes_sha256") != PINNED_STEP2_MV962_SCENES_SHA256:
        errs.append(f"train_scenes_sha256={prov.get('train_scenes_sha256')!r}")
    if prov.get("expected_train_scenes_sha256") != PINNED_STEP2_MV962_SCENES_SHA256:
        errs.append(f"expected_train_scenes_sha256={prov.get('expected_train_scenes_sha256')!r}")
    if prov.get("train_cache_sha256") != PINNED_STEP2_TRAIN_CACHE_SHA256:
        errs.append(f"train_cache_sha256={prov.get('train_cache_sha256')!r}")
    if prov.get("val_bundle_sha256") != PINNED_ASSAY_FILE_SHA256["pai_mv_val_bundle.pt"]:
        errs.append(f"val_bundle_sha256={prov.get('val_bundle_sha256')!r}")
    if prov.get("init_ckpt_sha256") != PINNED_STEP2_INIT_S7_SHA256:
        errs.append(f"init_ckpt_sha256={prov.get('init_ckpt_sha256')!r}")
    if prov.get("policy_pt_sha256") != PINNED_ASSAY_FILE_SHA256["model.swft_policy_torch.pt"]:
        errs.append(f"policy_pt_sha256={prov.get('policy_pt_sha256')!r}")
    if int(prov.get("steps", -1)) != 4000:
        errs.append(f"steps={prov.get('steps')!r}!=4000")
    if int(prov.get("batch_size", -1)) != 48:
        errs.append(f"batch_size={prov.get('batch_size')!r}!=48")
    if abs(float(prov.get("lr", -1.0)) - 1.5e-4) > 1e-8:
        errs.append(f"lr={prov.get('lr')!r}!=1.5e-4")
    if int(prov.get("seed", -1)) != 7:
        errs.append(f"seed={prov.get('seed')!r}!=7")

    tw = tuple(sorted(prov.get("paired_twin_chunks", [])))
    extra_shas = prov.get("extra_train_chunks_sha256")
    tbf = float(prov.get("twin_batch_frac", 0.0))
    tao = float(prov.get("twin_active_oversample", 0.0))
    da = float(prov.get("diff_act_weight", 0.0))
    dz = float(prov.get("diff_z_weight", 0.0))
    dm = float(prov.get("diff_mid_weight", 0.0))
    lm = str(prov.get("loss_mode", ""))

    want_extra_a0 = dict(PINNED_STEP2_NOMINAL_CHUNKS_SHA256)
    want_extra_tw = {**PINNED_STEP2_NOMINAL_CHUNKS_SHA256, **PINNED_STEP2_TWIN_CHUNKS_SHA256}

    if arm_name == "A0":
        if lm != "L_swft":
            errs.append(f"A0_loss_mode={lm!r}!=L_swft")
        if tw != ():
            errs.append(f"A0_has_twins={tw}")
        if extra_shas != want_extra_a0:
            errs.append("A0_extra_train_chunks_sha256_mismatch")
        if any(abs(v) > 1e-6 for v in (tbf, tao, da, dz, dm)):
            errs.append("A0_nonzero_twin_or_diff_weights")
    elif arm_name == "A1":
        if lm != "L_swft":
            errs.append(f"A1_loss_mode={lm!r}!=L_swft")
        if tw != EXPECTED_STEP2_TWIN_CHUNKS:
            errs.append(f"A1_twins={tw}")
        if extra_shas != want_extra_tw:
            errs.append("A1_extra_train_chunks_sha256_mismatch")
        if abs(tbf - 0.5) > 1e-6 or abs(tao - 0.75) > 1e-6:
            errs.append(f"A1_twin_sampling=({tbf},{tao})")
        if any(abs(v) > 1e-6 for v in (da, dz, dm)):
            errs.append(f"A1_nonzero_diff=({da},{dz},{dm})")
    elif arm_name == "A2":
        if lm != "L_swft_v2":
            errs.append(f"A2_loss_mode={lm!r}!=L_swft_v2")
        if tw != EXPECTED_STEP2_TWIN_CHUNKS:
            errs.append(f"A2_twins={tw}")
        if extra_shas != want_extra_tw:
            errs.append("A2_extra_train_chunks_sha256_mismatch")
        if abs(tbf - 0.5) > 1e-6 or abs(tao - 0.75) > 1e-6:
            errs.append(f"A2_twin_sampling=({tbf},{tao})")
        if abs(da - 4.0) > 1e-6 or abs(dz - 1.0) > 1e-6 or abs(dm - 0.5) > 1e-6:
            errs.append(f"A2_diff_weights=({da},{dz},{dm})")
    elif arm_name == "A2_lswft":
        if lm != "L_swft":
            errs.append(f"A2_lswft_loss_mode={lm!r}!=L_swft")
        if tw != EXPECTED_STEP2_TWIN_CHUNKS:
            errs.append(f"A2_lswft_twins={tw}")
        if extra_shas != want_extra_tw:
            errs.append("A2_lswft_extra_train_chunks_sha256_mismatch")
        if abs(tbf - 0.5) > 1e-6 or abs(tao - 0.75) > 1e-6:
            errs.append(f"A2_lswft_twin_sampling=({tbf},{tao})")
        if abs(da - 4.0) > 1e-6 or abs(dz - 1.0) > 1e-6 or abs(dm - 0.5) > 1e-6:
            errs.append(f"A2_lswft_diff_weights=({da},{dz},{dm})")
    else:
        errs.append(f"unregistered_arm={arm_name!r}")
    return errs


def adjudicate_step2_screening(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Explicitly adjudicate the full preregistered Step 2 offline screening bar against validated A0 and A1 controls."""
    a0 = models.get("A0")
    a1 = models.get("A1")
    if a0 is None or a1 is None:
        return {
            "status": "INCOMPLETE_MISSING_CONTROLS",
            "missing_controls": [k for k in ("A0", "A1") if k not in models],
            "passing_candidates": [],
            "per_model": {
                nm: {
                    "registered_candidate": nm in REGISTERED_STEP2_CANDIDATES,
                    "unseen_eval_eligible": bool(m.get("unseen_eval_eligible", False)),
                    "screening_passed": False,
                    "reason": "Missing A0 and/or A1 controls required for full Step 2 adjudication",
                }
                for nm, m in models.items()
            },
        }
    control_errors: dict[str, list[str]] = {}
    for ctrl_nm, ctrl_m in (("A0", a0), ("A1", a1)):
        cerrs: list[str] = []
        if ctrl_m.get("eval_regime") != "UNSEEN_EVAL" or not bool(ctrl_m.get("unseen_eval_eligible", False)):
            cerrs.append(f"eval_regime={ctrl_m.get('eval_regime')!r}")
        cerrs.extend(_validate_step2_arm_provenance(ctrl_nm, ctrl_m.get("provenance", {})))
        if cerrs:
            control_errors[ctrl_nm] = cerrs
    if control_errors:
        return {
            "status": "INVALID_CONTROLS",
            "control_errors": control_errors,
            "passing_candidates": [],
            "per_model": {
                nm: {
                    "registered_candidate": nm in REGISTERED_STEP2_CANDIDATES,
                    "unseen_eval_eligible": bool(m.get("unseen_eval_eligible", False)),
                    "screening_passed": False,
                    "reason": f"Control validation failed: {control_errors}",
                }
                for nm, m in models.items()
            },
        }

    a0_early = float(a0["moving_early_0p2_0p8s"]["graft_signed_da"])
    a1_early = float(a1["moving_early_0p2_0p8s"]["graft_signed_da"])
    a0_u20_mae = float(a0["val36_unseen20_nominal"]["lat_mae"])
    a0_v36_mae = float(a0["val36_nominal"]["lat_mae"])

    per_model: dict[str, Any] = {}
    passing: list[str] = []
    for nm, m in models.items():
        me = m["moving_early_0p2_0p8s"]
        u20 = m["val36_unseen20_nominal"]
        v36 = m["val36_nominal"]
        frac = me.get("graft_frac_of_native")
        is_reg_cand = nm in REGISTERED_STEP2_CANDIDATES
        prov_errs = _validate_step2_arm_provenance(nm, m.get("provenance", {})) if is_reg_cand else [f"not_in_{REGISTERED_STEP2_CANDIDATES}"]
        checks = {
            "registered_candidate": is_reg_cand,
            "provenance_valid": len(prov_errs) == 0,
            "unseen_eval_regime": m.get("eval_regime") == "UNSEEN_EVAL" and bool(m.get("unseen_eval_eligible", False)),
            "early_frac_ge_0p60": frac is not None and float(frac) >= 0.60,
            "beats_A0_early": float(me["graft_signed_da"]) > a0_early,
            "beats_A1_early": float(me["graft_signed_da"]) > a1_early,
            "amp2x_non_inverting_gt_0p10": bool(me.get("amp2x_non_inverting", False)),
            "amp1p5x_non_degrading": bool(me.get("amp1p5x_non_degrading", False)),
            "cos_dz_g_ge_0p010": float(me.get("cos_dz_g_signed", -1.0)) >= 0.010,
            "val36_unseen20_mae_ok": float(u20["lat_mae"]) <= a0_u20_mae + 0.015,
            "val36_all_mae_ok": float(v36["lat_mae"]) <= a0_v36_mae + 0.015,
        }
        passed = all(checks.values())
        if passed:
            passing.append(nm)
        per_model[nm] = {
            "registered_candidate": is_reg_cand,
            "provenance_errors": prov_errs,
            "unseen_eval_eligible": checks["unseen_eval_regime"],
            "screening_passed": passed,
            "checks": checks,
            "delta_u20_mae_vs_A0": round(float(u20["lat_mae"]) - a0_u20_mae, 6),
            "delta_v36_mae_vs_A0": round(float(v36["lat_mae"]) - a0_v36_mae, 6),
        }
    return {
        "status": "ADJUDICATED",
        "registered_candidates": list(REGISTERED_STEP2_CANDIDATES),
        "a0_reference": {
            "moving_early_da": a0_early,
            "val36_unseen20_lat_mae": a0_u20_mae,
            "val36_all_lat_mae": a0_v36_mae,
        },
        "a1_reference": {"moving_early_da": a1_early},
        "passing_candidates": passing,
        "per_model": per_model,
    }


def _r2(pred: np.ndarray, tgt: np.ndarray) -> float:
    return float(1.0 - np.sum((pred - tgt) ** 2) / (np.sum((tgt - tgt.mean()) ** 2) + 1e-8))


def _build_windows_strict(seq: torch.Tensor, ticks: list[int]) -> torch.Tensor:
    wins = []
    for t in ticks:
        if t < N_FRAMES - 1:
            raise ValueError(f"tick {t} < {N_FRAMES - 1}")
        wins.append(seq[t - N_FRAMES + 1 : t + 1])
    return torch.stack(wins, dim=0).float()


def _build_windows_with_zero_warmup(seq: torch.Tensor) -> torch.Tensor:
    """Build all T5 causal 9-frame windows (ticks 0..T5-1) with left zero-padding matching train_scaled_bridge.py."""
    T5 = int(seq.shape[0])
    out = torch.zeros((T5, N_FRAMES, *seq.shape[1:]), dtype=torch.float32)
    seq_f = seq.float()
    for t in range(T5):
        if t < N_FRAMES - 1:
            n_cur = t + 1
            out[t, N_FRAMES - n_cur :] = seq_f[:n_cur]
        else:
            out[t] = seq_f[t - N_FRAMES + 1 : t + 1]
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_sim_dagger_trained(ck: dict[str, Any]) -> tuple[bool, str]:
    """Detect whether a checkpoint trained on mv_dagger44 or 3DGS simulator trajectories."""
    if bool(ck.get("include_3dgs", False)):
        return True, "include_3dgs=True"
    ps = str(ck.get("paired_sim_pair", "") or "").strip()
    if ps:
        return True, f"paired_sim_pair={ps}"
    ed = str(ck.get("extra_dagger_chunks", "") or "").strip()
    if ed:
        return True, f"extra_dagger_chunks={ed}"
    extra = ck.get("extra_train_chunks_sha256")
    if isinstance(extra, dict):
        for k in extra:
            kl = str(k).lower()
            if "dagger" in kl or "3dgs" in kl:
                return True, f"extra_train_chunks_sha256[{k}]"
    rn = str(ck.get("run_name", "") or "").lower()
    if "dagger" in rn or "simpair" in rn or "3dgs" in rn:
        return True, f"run_name={ck.get('run_name')}"
    return False, ""


def _compute_kicked_metrics_from_arrays(
    a_nat1: np.ndarray,
    a_nat2: np.ndarray,
    a_gr1: np.ndarray,
    a_gr2: np.ndarray,
    a_amp2: np.ndarray,
    signs: np.ndarray,
    *,
    a_amp1p5: np.ndarray | None = None,
    a_nat_amp1p5: np.ndarray | None = None,
    a_nat_amp2: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute signed counter-steering, 1.5x/2.0x amplification checks, and safe Native ratio."""
    nat_da = float(np.mean(-signs * (a_nat1 - a_nat2)))
    gr_da = float(np.mean(-signs * (a_gr1 - a_gr2)))
    amp2_da = float(np.mean(-signs * (a_amp2 - a_gr2)))
    frac_nat = float(gr_da / nat_da) if nat_da > 0.0 else None
    out: dict[str, Any] = {
        "native_signed_da": nat_da,
        "graft_signed_da": gr_da,
        "graft_frac_of_native": frac_nat,
        "amp2x_signed_da": amp2_da,
        "amp2x_positive_monotonic": bool(amp2_da > gr_da and gr_da > 0.0 and amp2_da > 0.0),
        "amp2x_non_inverting": bool(amp2_da > 0.10 and gr_da > 0.0),
        "da_mae_vs_native": float(np.mean(np.abs((a_gr1 - a_gr2) - (a_nat1 - a_nat2)))),
        "da_r2_vs_native": _r2(a_gr1 - a_gr2, a_nat1 - a_nat2),
    }
    if a_amp1p5 is not None:
        amp1p5_da = float(np.mean(-signs * (a_amp1p5 - a_gr2)))
        out["amp1p5x_signed_da"] = amp1p5_da
        out["amp1p5x_non_degrading"] = bool(amp1p5_da >= 0.90 * gr_da and gr_da > 0.0)
    if a_nat_amp1p5 is not None:
        out["native_amp1p5x_signed_da"] = float(np.mean(-signs * (a_nat_amp1p5 - a_nat2)))
    if a_nat_amp2 is not None:
        out["native_amp2x_signed_da"] = float(np.mean(-signs * (a_nat_amp2 - a_nat2)))
    return out


@torch.inference_mode()
def _eval_val_records(records: list[dict[str, Any]], bridge, on_policy, device: str) -> dict[str, float]:
    if not records:
        raise ValueError("Empty validation record list")
    preds, tchs, cos_l, nr_l, dtr_l = [], [], [], [], []
    for r in records:
        ex_seq = r["ext_5hz"]
        zn_seq = r["z_nat_5hz"]
        if int(ex_seq.shape[0]) < N_FRAMES + 1:
            raise ValueError(f"Short validation record {r.get('scene_id')}: T5={ex_seq.shape[0]}")
        ex = _build_windows_with_zero_warmup(ex_seq).to(device)
        zn = _build_windows_with_zero_warmup(zn_seq).to(device)
        for i in range(0, len(ex), 64):
            eb = ex[i : i + 64]
            zb_n = zn[i : i + 64]
            zb_p = bridge.map_features(eb)
            ap = on_policy(zb_p)["action"][:, :2]
            at = on_policy(zb_n)["action"][:, :2]
            preds.append(ap.cpu().numpy())
            tchs.append(at.cpu().numpy())
            cos_l.append(float(F.cosine_similarity(zb_p, zb_n, dim=-1).mean().item()))
            nr_l.append(float((zb_p[:, -1].norm(dim=-1).mean() / zb_n[:, -1].norm(dim=-1).mean().clamp(min=1e-6)).item()))
            dtr_l.append(float(((zb_p[:, -1] - zb_p[:, -2]).norm(dim=-1).mean() / (zb_n[:, -1] - zb_n[:, -2]).norm(dim=-1).mean().clamp(min=1e-6)).item()))
    pr = np.concatenate(preds, axis=0)
    ta = np.concatenate(tchs, axis=0)
    return {
        "n_scenes": len(records),
        "n_windows": int(len(pr)),
        "lat_r2": _r2(pr[:, 0], ta[:, 0]),
        "lon_r2": _r2(pr[:, 1], ta[:, 1]),
        "lat_mae": float(np.mean(np.abs(pr[:, 0] - ta[:, 0]))),
        "lon_mae": float(np.mean(np.abs(pr[:, 1] - ta[:, 1]))),
        "cos_mean": float(np.mean(cos_l)),
        "norm_ratio": float(np.mean(nr_l)),
        "dt_ratio": float(np.mean(dtr_l)),
    }


def _eval_kicked_subset(
    ex1: torch.Tensor,
    ex2: torch.Tensor,
    zn1: torch.Tensor,
    zn2: torch.Tensor,
    signs: np.ndarray,
    bridge,
    on_policy,
    device: str,
    *,
    compute_jacobian: bool = True,
) -> dict[str, Any]:
    M = len(ex1)
    with torch.inference_mode():
        zp1_l, zp2_l, a_gr1_l, a_gr2_l, a_nat1_l, a_nat2_l = [], [], [], [], [], []
        for i in range(0, M, 64):
            z1p = bridge.map_features(ex1[i : i + 64].to(device))
            z2p = bridge.map_features(ex2[i : i + 64].to(device))
            z1n = zn1[i : i + 64].to(device)
            z2n = zn2[i : i + 64].to(device)
            zp1_l.append(z1p.cpu())
            zp2_l.append(z2p.cpu())
            a_gr1_l.append((-on_policy(z1p)["action"][:, 0]).cpu().numpy())
            a_gr2_l.append((-on_policy(z2p)["action"][:, 0]).cpu().numpy())
            a_nat1_l.append((-on_policy(z1n)["action"][:, 0]).cpu().numpy())
            a_nat2_l.append((-on_policy(z2n)["action"][:, 0]).cpu().numpy())
        zp1 = torch.cat(zp1_l, dim=0)
        zp2 = torch.cat(zp2_l, dim=0)
        a_gr1 = np.concatenate(a_gr1_l)
        a_gr2 = np.concatenate(a_gr2_l)
        a_nat1 = np.concatenate(a_nat1_l)
        a_nat2 = np.concatenate(a_nat2_l)

        dz = zp1 - zp2
        dz_n_all = zn1 - zn2
        a_amp1p5_l, a_amp2_l, a_nat1p5_l, a_nat2_l = [], [], [], []
        for i in range(0, M, 64):
            z_amp1p5 = (zp2[i : i + 64] + 1.5 * dz[i : i + 64]).to(device)
            z_amp2 = (zp2[i : i + 64] + 2.0 * dz[i : i + 64]).to(device)
            zn_amp1p5 = (zn2[i : i + 64] + 1.5 * dz_n_all[i : i + 64]).to(device)
            zn_amp2 = (zn2[i : i + 64] + 2.0 * dz_n_all[i : i + 64]).to(device)
            a_amp1p5_l.append((-on_policy(z_amp1p5)["action"][:, 0]).cpu().numpy())
            a_amp2_l.append((-on_policy(z_amp2)["action"][:, 0]).cpu().numpy())
            a_nat1p5_l.append((-on_policy(zn_amp1p5)["action"][:, 0]).cpu().numpy())
            a_nat2_l.append((-on_policy(zn_amp2)["action"][:, 0]).cpu().numpy())
        a_amp1p5 = np.concatenate(a_amp1p5_l)
        a_amp2 = np.concatenate(a_amp2_l)
        a_nat_amp1p5 = np.concatenate(a_nat1p5_l)
        a_nat_amp2 = np.concatenate(a_nat2_l)

    res = _compute_kicked_metrics_from_arrays(
        a_nat1,
        a_nat2,
        a_gr1,
        a_gr2,
        a_amp2,
        signs,
        a_amp1p5=a_amp1p5,
        a_nat_amp1p5=a_nat_amp1p5,
        a_nat_amp2=a_nat_amp2,
    )
    if compute_jacobian:
        g_l = []
        for i in range(0, M, 16):
            z_in = zp2[i : i + 16].to(device).clone().detach().requires_grad_(True)
            y = (-on_policy(z_in)["action"][:, 0]).sum()
            (gb,) = torch.autograd.grad(y, z_in)
            g_l.append(gb.detach().cpu())
        g = torch.cat(g_l, dim=0)
        dz_n = zn1 - zn2
        g_flat = g.reshape(M, -1)
        dz_flat = dz.reshape(M, -1)
        dzn_flat = dz_n.reshape(M, -1)
        sgn_t = torch.from_numpy((-signs).astype(np.float32))
        cos_g = (g_flat * dz_flat).sum(dim=-1) / (g_flat.norm(dim=-1) * dz_flat.norm(dim=-1) + 1e-8) * sgn_t
        res["cos_dz_g_signed"] = float(cos_g.mean().item())
        res["dz_norm_ratio_vs_nat"] = float((dz_flat.norm(dim=-1).mean() / (dzn_flat.norm(dim=-1).mean() + 1e-8)).item())
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--step1-json", type=Path, default=DEFAULT_STEP1_JSON)
    ap.add_argument("--ckpt", action="append", required=True, help="name=/path/to/ckpt.pt (repeatable)")
    ap.add_argument("--allow-indist-sim-ckpt", action="store_true", help="Explicitly allow diagnostic scoring of mv_dagger44-trained checkpoints (marked promotion_eligible=False)")
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        torch.set_num_threads(min(24, os.cpu_count() or 8))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Fail-closed SHA-256 verification on ALL 6 pinned offline assay inputs before loading!
    pol_p = args.data_dir / "model.swft_policy_torch.pt"
    k1_p = args.data_dir / "mv_dagger44_kicked_vjepa2_wt_4x8_4f.pt"
    k2_p = args.data_dir / "mv_dagger44_kick2_vjepa2_wt_4x8_4f.pt"
    vb_p = args.data_dir / "pai_mv_val_bundle.pt"
    ts_p = args.data_dir / "mv_dagger44_true_signs.json"
    verified_input_shas = {
        "model.swft_policy_torch.pt": _verify_pinned_file(pol_p, "model.swft_policy_torch.pt"),
        "mv_dagger44_kicked_vjepa2_wt_4x8_4f.pt": _verify_pinned_file(k1_p, "mv_dagger44_kicked_vjepa2_wt_4x8_4f.pt"),
        "mv_dagger44_kick2_vjepa2_wt_4x8_4f.pt": _verify_pinned_file(k2_p, "mv_dagger44_kick2_vjepa2_wt_4x8_4f.pt"),
        "pai_mv_val_bundle.pt": _verify_pinned_file(vb_p, "pai_mv_val_bundle.pt"),
        "mv_dagger44_true_signs.json": _verify_pinned_file(ts_p, "mv_dagger44_true_signs.json"),
        "step1_yaw_twin_teacher_gate.json": _verify_pinned_file(args.step1_json, "step1_yaw_twin_teacher_gate.json"),
    }

    pol = load_fairy_tale_policy_torch(pol_p, device=device).eval()
    on_policy = pol.on_policy

    k1 = torch.load(k1_p, map_location="cpu", weights_only=False)
    k2 = torch.load(k2_p, map_location="cpu", weights_only=False)
    vb = torch.load(vb_p, map_location="cpu", weights_only=False)
    true_signs_map = json.loads(ts_p.read_text(encoding="utf-8"))

    by1 = {str(r["scene_id"]): r for r in k1["records"]}
    by2 = {str(r["scene_id"]): r for r in k2["records"]}
    if len(by1) != len(k1["records"]) or len(by2) != len(k2["records"]):
        raise RuntimeError("Duplicate scene_ids in mv_dagger44 bundles")
    if set(by1.keys()) != set(by2.keys()) or set(by1.keys()) != set(true_signs_map.keys()):
        raise RuntimeError(
            f"Scene set mismatch across mv_dagger44 kicked/kick2/true_signs (silent intersection forbidden): "
            f"k1={len(by1)} k2={len(by2)} signs={len(true_signs_map)}"
        )
    sids = sorted(by1.keys())
    _verify_pinned_scenes(sids, "mv_dagger44_all")
    mov_sids = sorted(sid for sid in sids if float(true_signs_map[sid]["mean_speed_t30_60"]) >= 3.0)
    _verify_pinned_scenes(mov_sids, "mv_dagger44_moving")

    val36_all = list(vb["val36_records"])
    val36_unseen, _ = _select_unseen_val36(val36_all, args.step1_json)
    _verify_pinned_scenes([str(r["scene_id"]).strip() for r in vb["val5_3dgs_records"]], "val5_3dgs")

    early_ticks = [16, 17, 18, 19]
    peak_ticks = [20, 21, 22, 23]

    def _collect(ticks: list[int], moving_only: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        e1, e2, z1, z2, sg = [], [], [], [], []
        for sid in sids:
            info = true_signs_map[sid]
            if moving_only and float(info["mean_speed_t30_60"]) < 3.0:
                continue
            r1, r2 = by1[sid], by2[sid]
            e1.append(_build_windows_strict(r1["ext_5hz"], ticks))
            e2.append(_build_windows_strict(r2["ext_5hz"], ticks))
            z1.append(_build_windows_strict(r1["z_nat_5hz"], ticks))
            z2.append(_build_windows_strict(r2["z_nat_5hz"], ticks))
            sg.extend([float(info["applied_kick_sign_iso_left"])] * len(ticks))
        return torch.cat(e1), torch.cat(e2), torch.cat(z1), torch.cat(z2), np.asarray(sg, dtype=np.float64)

    all44_early = _collect(early_ticks, moving_only=False)
    mov_early = _collect(early_ticks, moving_only=True)
    mov_peak = _collect(peak_ticks, moving_only=True)

    results: dict[str, Any] = {
        "schema": "vision_graft_bench.offline_recovery_assay.v3",
        "device": device,
        "verified_input_sha256": verified_input_shas,
        "n_all_scenes": len(sids),
        "n_moving_scenes": len(mov_early[4]) // len(early_ticks),
        "n_val36_all": len(val36_all),
        "n_val36_unseen_excl_step1": len(val36_unseen),
        "models": {},
    }

    print(
        f"{'model':24s} | {'mov_e_da':>8s} {'%Nat':>6s} {'amp1.5':>7s} {'amp2x':>7s} {'ok2x':>4s} {'cos_g':>7s} | "
        f"{'all44_e':>7s} {'mov_pk':>7s} | {'u20_mae':>7s} {'v36_mae':>7s} {'dt_r':>5s} {'regime'}",
        flush=True,
    )
    print("-" * 132, flush=True)

    for item in args.ckpt:
        if "=" not in item:
            raise ValueError(f"Expected name=/path/to/ckpt.pt, got {item!r}")
        name, path_s = item.split("=", 1)
        cp = Path(path_s)
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        is_indist, reason = _is_sim_dagger_trained(ck)
        if is_indist and not args.allow_indist_sim_ckpt:
            raise RuntimeError(
                f"REFUSED: checkpoint {name} ({cp}) trained on simulator DAgger trajectories ({reason}); "
                f"scoring on mv_dagger44 is in-distribution leakage (pass --allow-indist-sim-ckpt only for diagnostic runs)"
            )
        br = build_homotopy_bridge(ck["arch"], ck["ext_dim"], ck["ray_coords"]).to(device).eval()
        br.load_state_dict(ck["bridge_state_dict"], strict=True)

        m_mov_e = _eval_kicked_subset(*mov_early, br, on_policy, device, compute_jacobian=True)
        m_all_e = _eval_kicked_subset(*all44_early, br, on_policy, device, compute_jacobian=False)
        m_mov_p = _eval_kicked_subset(*mov_peak, br, on_policy, device, compute_jacobian=False)
        m_v36 = _eval_val_records(val36_all, br, on_policy, device)
        m_u20 = _eval_val_records(val36_unseen, br, on_policy, device)
        m_v5 = _eval_val_records(vb["val5_3dgs_records"], br, on_policy, device)

        regime = "IN_DIST_DIAGNOSTIC_ONLY" if is_indist else "UNSEEN_EVAL"
        ckpt_sha = _sha256_file(cp)
        results["models"][name] = {
            "ckpt_path": str(cp),
            "ckpt_sha256": ckpt_sha,
            "arch": str(ck["arch"]),
            "eval_regime": regime,
            "indist_reason": reason,
            "unseen_eval_eligible": bool(not is_indist),
            "provenance": _extract_ckpt_provenance(ck, ckpt_path=cp, ckpt_sha256=ckpt_sha),
            "moving_early_0p2_0p8s": m_mov_e,
            "all44_early_0p2_0p8s": m_all_e,
            "moving_peak_1p0_1p6s": m_mov_p,
            "val36_nominal": m_v36,
            "val36_unseen20_nominal": m_u20,
            "val5_3dgs_nominal": m_v5,
        }
        pct_s = f"{m_mov_e['graft_frac_of_native']:6.1%}" if m_mov_e["graft_frac_of_native"] is not None else "   N/A"
        u20_mae = m_u20["lat_mae"]
        print(
            f"{name:24s} | {m_mov_e['graft_signed_da']:+8.3f} {pct_s} "
            f"{m_mov_e.get('amp1p5x_signed_da', float('nan')):+7.3f} "
            f"{m_mov_e['amp2x_signed_da']:+7.3f} {'YES' if m_mov_e['amp2x_non_inverting'] else 'NO ':>4s} "
            f"{m_mov_e['cos_dz_g_signed']:+7.4f} | "
            f"{m_all_e['graft_signed_da']:+7.3f} {m_mov_p['graft_signed_da']:+7.3f} | "
            f"{u20_mae:7.4f} {m_v36['lat_mae']:7.4f} {m_v36['dt_ratio']:5.2f} {regime}",
            flush=True,
        )

    results["step2_screening_adjudication"] = adjudicate_step2_screening(results["models"])
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nAdjudication: {results['step2_screening_adjudication']['status']} | passing={results['step2_screening_adjudication']['passing_candidates']}")
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
