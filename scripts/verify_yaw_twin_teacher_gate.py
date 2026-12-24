#!/usr/bin/env python3
"""Step 1 Teacher Gate: verify pure-yaw (and optional yaw+lat) Yaw-Twins on real PAI-AV clips.

Tests on 16 clean moving training-split PAI-AV clips from chunk_0000 (0 overlap with all 7 protected
splits):
  1. Sign & monotonicity: +ego_yaw_left_deg shifts road right -> Native Springbok steers right (-lat_iso).
  2. Real-pixel coverage: v_narrow.real and v_wide.real stay >= 0.90 across +/-3.5 deg yaw.
  3. Teacher magnitude: how much counterfactual counter-steering delta_a_N(t) = -sgn * (a_twin - a_clean)
     does frozen Springbok ONNX emit for:
       - yaw_only_2deg   (pure 3D rotation, peak 2.0 deg, zero parallax!)
       - yaw_only_3p5deg (pure 3D rotation, peak 3.5 deg, zero parallax!)
       - yaw_kin_3p5deg  (pure 3D rotation with kinematic kick-pulse yaw_rate profile, zero parallax!)
       - lat_only_0p6m   (pure road-plane lateral shift 0.6 m, yaw=0)
       - yaw3p5_lat0p6   (combined 3.5 deg yaw + 0.6 m road-plane shift)
  4. Crucial Graft Deficit Reproduction check: does our current base 3-seed graft (s7, s42, s1337)
     show the EXACT SAME early suppression deficit on zero-simulator real PAI-AV Yaw-Twins as on
     AlpaSim 3DGS KickPulse?!

Self-contained (uses vendored third_party/openpilot_compat on Colab or gpu-host). Fail-closed SHA-256 checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import zipfile
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_COMPAT = _ROOT / "third_party" / "openpilot_compat"
for _p in (str(_COMPAT / "openpilot_model"), str(_COMPAT)):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)
_EXTRA_SITE = "/scratch/fairy_tale_coarse_map/.venv/lib/python3.12/site-packages"
if os.path.isdir(_EXTRA_SITE) and _EXTRA_SITE not in sys.path:
    sys.path.append(_EXTRA_SITE)

import cv2
import numpy as np
import torch

from experiments.spatial_world_ft.ft_policy_torch import N_FRAMES, load_fairy_tale_policy_torch
from experiments.vision_bridge_bench.canonical_encoders import (
    ENCODER_SPECS,
    VJEPA2_HF_REPO,
    VJEPA2_HF_REVISION,
    VJEPA2_WEIGHTS_SHA256,
    preprocess_bgr_to_chw,
    verify_pinned_vjepa2_weights,
)
from experiments.vision_bridge_bench.homotopy_bridge import build_homotopy_bridge
from experiments.vision_bridge_bench.split_guard import (
    INTERNAL_VAL_5_SCENES,
    VAL_247_SCENES,
    load_all_forbidden_training_ids,
)
from experiments.vision_bridge_bench.views import pool_tokens_4x8
from experiments.vision_bridge_bench.yaw_twins import PaiFthetaModelView, make_kick_like_profile_10hz
from openpilot_driver.policy import OpenpilotState, OrtBackend

PINNED_ONNX_SHA256 = "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"
PINNED_SLICES_SHA256 = "9ef1c9ddf8eb143c05b91973a0f13dc157a24987640928d57ac5c870efa61d52"
PINNED_POLICY_PT_SHA256 = "169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_file_sha(path: Path, want_sha: str, label: str) -> None:
    if not path.is_file():
        raise RuntimeError(f"Missing required {label}: {path}")
    got = _sha256_file(path)
    if got != want_sha:
        raise RuntimeError(f"SHA-256 mismatch for {label} ({path}): got {got} != {want_sha}")


def _decode_mp4_10hz(mp4_bytes: bytes) -> tuple[list[np.ndarray], float]:
    frames: list[np.ndarray] = []
    with tempfile.NamedTemporaryFile(suffix=".mp4") as tf:
        tf.write(mp4_bytes)
        tf.flush()
        cap = cv2.VideoCapture(tf.name)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        idx = 0
        while True:
            if idx % 3 == 0:
                ok, frame = cap.read()
                if not ok:
                    break
                frames.append(frame)
            else:
                if not cap.grab():
                    break
            idx += 1
        cap.release()
    return frames, fps


@torch.inference_mode()
def _encode_vjepa_stream(model, patch: int, chws_5hz: list[np.ndarray], *, batch_size: int = 64, device: str = "cuda") -> torch.Tensor:
    arr = np.stack(chws_5hz, axis=0)
    T, _, H, W = arr.shape
    gh, gw = H // patch, W // patch
    n_sp = gh * gw
    idx = np.clip(np.arange(T)[:, None] - np.array([3, 2, 1, 0])[None, :], 0, T - 1)
    chunks = []
    for s in range(0, T, batch_size):
        clip_np = arr[idx[s : s + batch_size]]
        x = torch.from_numpy(clip_np).to(device=device, dtype=torch.float16, non_blocking=True)
        try:
            out = model(pixel_values_videos=x)
        except TypeError:
            out = model(x)
        hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        sp = hs[:, -n_sp:, :].float().reshape(x.shape[0], gh, gw, -1).permute(0, 3, 1, 2).contiguous()
        chunks.append(pool_tokens_4x8(sp).to(torch.float16).cpu())
    return torch.cat(chunks, dim=0)


def _eval_stream_through_springbok_and_vjepa(
    frames_10hz: list[np.ndarray],
    v_narrow: PaiFthetaModelView,
    v_wide: PaiFthetaModelView,
    backend: OrtBackend,
    vjepa,
    patch: int,
    spec_wh: tuple[int, int],
    yaw_10hz: np.ndarray,
    lat_10hz: np.ndarray,
    device: str,
) -> dict[str, Any]:
    st = OpenpilotState(backend, 1)
    T10 = min(len(frames_10hz), len(yaw_10hz))
    lat_iso_10hz = []
    ego_v_est = []
    w_chw_5hz, t_chw_5hz = [], []
    z_nat_5hz = []
    min_real_w, min_real_n = 1.0, 1.0

    for t10 in range(T10):
        bgr = frames_10hz[t10]
        y_deg = float(yaw_10hz[t10])
        l_m = float(lat_10hz[t10])
        vn_bgr, rn = v_narrow.preview(bgr, ego_yaw_left_deg=y_deg, ego_lat_left_m=l_m)
        vw_bgr, rw = v_wide.preview(bgr, ego_yaw_left_deg=y_deg, ego_lat_left_m=l_m)
        min_real_n = min(min_real_n, rn)
        min_real_w = min(min_real_w, rw)
        outs = st.tick(v_narrow.preview_to_yuv_input(vn_bgr), v_wide.preview_to_yuv_input(vw_bgr))
        if outs is None:
            raise RuntimeError("OpenpilotState.tick returned None")
        lat_iso_10hz.append(float(-outs["action"][0, 0]))
        if "pose" in outs:
            ego_v_est.append(float(outs["pose"][0, 0]))
        if t10 % 2 == 0:
            z_nat_5hz.append(st.state["state_feat_q"][-1, 0].reshape(32, 512).astype(np.float16))
            w_chw_5hz.append(preprocess_bgr_to_chw(vw_bgr, spec_wh))
            t_chw_5hz.append(preprocess_bgr_to_chw(vn_bgr, spec_wh))

    ew = _encode_vjepa_stream(vjepa, patch, w_chw_5hz, device=device)
    et = _encode_vjepa_stream(vjepa, patch, t_chw_5hz, device=device)
    ext_5hz = torch.cat([ew, et], dim=1).contiguous()
    return {
        "lat_iso_10hz": np.asarray(lat_iso_10hz, dtype=np.float64),
        "lat_iso_5hz": np.asarray(lat_iso_10hz[::2], dtype=np.float64),
        "ego_v_mean": float(np.mean(ego_v_est)) if ego_v_est else 0.0,
        "ext_5hz": ext_5hz,
        "z_nat_5hz": torch.from_numpy(np.stack(z_nat_5hz, axis=0)),
        "min_real_narrow": min_real_n,
        "min_real_wide": min_real_w,
    }


@torch.inference_mode()
def _eval_bridges_on_ext5hz(ext_5hz: torch.Tensor, bridges: dict[str, torch.nn.Module], on_policy, device: str) -> dict[str, np.ndarray]:
    T5 = int(ext_5hz.shape[0])
    wins = []
    for t in range(T5):
        if t < N_FRAMES - 1:
            pad = torch.zeros((N_FRAMES - (t + 1), ext_5hz.shape[1], ext_5hz.shape[2]), dtype=torch.float32)
            wins.append(torch.cat([pad, ext_5hz[: t + 1].float()], dim=0))
        else:
            wins.append(ext_5hz[t - N_FRAMES + 1 : t + 1].float())
    xb = torch.stack(wins, dim=0).to(device)
    out = {}
    for name, br in bridges.items():
        lat_parts = []
        for s in range(0, T5, 32):
            zp = br.map_features(xb[s : s + 32])
            act = on_policy(zp)["action"]
            lat_parts.append((-act[:, 0]).cpu().numpy())
        out[name] = np.concatenate(lat_parts, axis=0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wide-zip", type=Path, required=True)
    ap.add_argument("--meta-json", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, default=Path("/data/springbok/model.onnx"))
    ap.add_argument("--slices", type=Path, default=Path("/data/springbok/slices.json"))
    ap.add_argument("--policy-pt", type=Path, default=Path("/data/springbok/model.swft_policy_torch.pt"))
    ap.add_argument("--ckpt-s7", type=Path, default=Path("/data/vision_graft_bench/ckpts/7290cda337d1f2d5_wild_mv962_6m_lswft_s7_16k_final.pt"))
    ap.add_argument("--ckpt-s42", type=Path, default=Path("/data/vision_graft_bench/ckpts/6a820ab3f10eeaa4_wild_mv962_6m_lswft_s42_16k_final.pt"))
    ap.add_argument("--ckpt-s1337", type=Path, default=Path("/data/vision_graft_bench/ckpts/e1068a7a02f6d330_vgb_mv962_6m_lswft_s1337_16k_final.pt"))
    ap.add_argument("--allow-hf-download", action="store_true")
    ap.add_argument("--filter-scenes-file", type=Path, default=None, help="Optional allowlist of pai-<uuid> scenes (e.g. manifests/mv962_train_scenes.txt) to exclude val36")
    ap.add_argument("--n-clips", type=int, default=16)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--preview-dir", type=Path, default=None)
    args = ap.parse_args()

    device = "cuda"
    t0_wall = time.time()

    _verify_file_sha(args.onnx, PINNED_ONNX_SHA256, "model.onnx")
    _verify_file_sha(args.slices, PINNED_SLICES_SHA256, "slices.json")
    _verify_file_sha(args.policy_pt, PINNED_POLICY_PT_SHA256, "model.swft_policy_torch.pt")

    meta = json.loads(args.meta_json.read_text())
    intr_map = meta["wide_intrinsics"]
    extr_map = meta["wide_extrinsics"]
    train_allow = set(meta["train_clip_ids"])
    if args.filter_scenes_file is not None:
        allow_u = {
            x.strip().removeprefix("pai-").removeprefix("clipgt-")
            for x in args.filter_scenes_file.read_text(encoding="utf-8").splitlines()
            if x.strip()
        }
        train_allow &= allow_u
    forb = {s.removeprefix("clipgt-") for s in (set(load_all_forbidden_training_ids()) | set(INTERNAL_VAL_5_SCENES) | set(VAL_247_SCENES))}
    train_allow -= forb

    spec = ENCODER_SPECS["vjepa2_wt_4x8_4f"]
    backend = OrtBackend(str(args.onnx), str(args.slices))
    pol = load_fairy_tale_policy_torch(args.policy_pt, device=device).eval()

    from transformers import AutoModel
    if args.allow_hf_download:
        vjepa = AutoModel.from_pretrained(VJEPA2_HF_REPO, revision=VJEPA2_HF_REVISION, trust_remote_code=True)
    rev, w_sha = verify_pinned_vjepa2_weights()
    if w_sha != VJEPA2_WEIGHTS_SHA256:
        raise RuntimeError(f"V-JEPA2 SHA mismatch: {w_sha} != {VJEPA2_WEIGHTS_SHA256}")
    if not args.allow_hf_download:
        vjepa = AutoModel.from_pretrained(VJEPA2_HF_REPO, revision=rev, trust_remote_code=True, local_files_only=True)
    vjepa = vjepa.to(device=device, dtype=torch.float16).eval()
    patch = int(getattr(vjepa.config, "patch_size", 16))

    ckpt_paths = {"s7": args.ckpt_s7, "s42": args.ckpt_s42, "s1337": args.ckpt_s1337}
    bridges = {}
    for k, cp in ckpt_paths.items():
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        br = build_homotopy_bridge(ck["arch"], ck["ext_dim"], ck["ray_coords"]).to(device).eval()
        br.load_state_dict(ck["bridge_state_dict"], strict=True)
        bridges[k] = br

    conds = {
        "yaw_only_2deg": dict(peak_yaw_deg=2.0, peak_lat_m=0.0, dur=8, hold_ticks=6, return_ticks=18, shape="ramp_hold_return"),
        "yaw_only_3p5deg": dict(peak_yaw_deg=3.5, peak_lat_m=0.0, dur=8, hold_ticks=6, return_ticks=18, shape="ramp_hold_return"),
        "yaw_kin_3p5deg": dict(peak_yaw_deg=3.5, peak_lat_m=0.0, dur=8, hold_ticks=6, return_ticks=18, shape="kinematic_pulse"),
        "lat_only_0p6m": dict(peak_yaw_deg=0.0, peak_lat_m=0.6, dur=8, hold_ticks=6, return_ticks=18, shape="ramp_hold_return"),
        "yaw3p5_lat0p6": dict(peak_yaw_deg=3.5, peak_lat_m=0.6, dur=8, hold_ticks=6, return_ticks=18, shape="ramp_hold_return"),
    }

    per_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in conds}
    selected_clips: list[dict[str, Any]] = []
    preview_saved = False

    with zipfile.ZipFile(args.wide_zip, "r") as zw:
        w_map = {n.split(".")[0]: n for n in zw.namelist() if n.endswith(".mp4")}
        cands = sorted(set(w_map) & set(intr_map) & set(extr_map) & train_allow)
        for cid in cands:
            if len(selected_clips) >= args.n_clips:
                break
            frames_10hz, fps = _decode_mp4_10hz(zw.read(w_map[cid]))
            if abs(fps - 30.0) > 2.0 or len(frames_10hz) < 110:
                continue
            frames_10hz = frames_10hz[:110]
            hw = frames_10hz[0].shape[:2]
            v_narrow = PaiFthetaModelView(intr_map[cid], extr_map[cid], big=False, image_hw=hw)
            v_wide = PaiFthetaModelView(intr_map[cid], extr_map[cid], big=True, image_hw=hw)
            if v_narrow.real < 0.92 or v_wide.real < 0.92:
                continue

            zeros = np.zeros(len(frames_10hz), dtype=np.float64)
            clean = _eval_stream_through_springbok_and_vjepa(
                frames_10hz, v_narrow, v_wide, backend, vjepa, patch, spec.wh, zeros, zeros, device
            )
            if clean["ego_v_mean"] < 4.0:
                continue
            clean_gr = _eval_bridges_on_ext5hz(clean["ext_5hz"], bridges, pol.on_policy, device)
            sgn = 1.0 if (len(selected_clips) % 2 == 0) else -1.0
            selected_clips.append({"clip_id": cid, "sign": sgn, "ego_v_mean": round(clean["ego_v_mean"], 2)})

            if args.preview_dir is not None and not preview_saved:
                args.preview_dir.mkdir(parents=True, exist_ok=True)
                fr = frames_10hz[42]
                b0, _ = v_wide.preview(fr, ego_yaw_left_deg=0.0, ego_lat_left_m=0.0)
                by, _ = v_wide.preview(fr, ego_yaw_left_deg=3.5, ego_lat_left_m=0.0)
                bl, _ = v_wide.preview(fr, ego_yaw_left_deg=0.0, ego_lat_left_m=0.6)
                bb, _ = v_wide.preview(fr, ego_yaw_left_deg=3.5, ego_lat_left_m=0.6)
                for im, txt in ((b0, "Clean (0 deg, 0 m)"), (by, "Pure Yaw (+3.5 deg left)"), (bl, "Pure Lat (+0.6 m left)"), (bb, "Yaw +3.5 deg & Lat +0.6 m")):
                    cv2.putText(im, txt, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
                grid = np.vstack([np.hstack([b0, by]), np.hstack([bl, bb])])
                cv2.imwrite(str(args.preview_dir / f"yaw_twin_preview_{cid[:12]}.png"), grid)
                preview_saved = True

            for cname, cfg in conds.items():
                y_prof, l_prof = make_kick_like_profile_10hz(len(frames_10hz), t0=30, sign=sgn, **cfg)
                tw = _eval_stream_through_springbok_and_vjepa(
                    frames_10hz, v_narrow, v_wide, backend, vjepa, patch, spec.wh, y_prof, l_prof, device
                )
                tw_gr = _eval_bridges_on_ext5hz(tw["ext_5hz"], bridges, pol.on_policy, device)
                nat_da_5hz = -sgn * (tw["lat_iso_5hz"] - clean["lat_iso_5hz"])
                gr_da_5hz = {s: -sgn * (tw_gr[s] - clean_gr[s]) for s in bridges}
                per_cond[cname].append({
                    "clip_id": cid,
                    "sign": sgn,
                    "min_real_wide": tw["min_real_wide"],
                    "min_real_narrow": tw["min_real_narrow"],
                    "nat_early": float(np.mean(nat_da_5hz[16:20])),
                    "nat_hold": float(np.mean(nat_da_5hz[20:24])),
                    "nat_curve": nat_da_5hz[13:33].tolist(),
                    "graft_early": {s: float(np.mean(gr_da_5hz[s][16:20])) for s in bridges},
                    "graft_hold": {s: float(np.mean(gr_da_5hz[s][20:24])) for s in bridges},
                    "graft_curve": {s: gr_da_5hz[s][13:33].tolist() for s in bridges},
                })
            print(
                f"[{len(selected_clips):2d}/{args.n_clips}] cid={cid[:12]} v={clean['ego_v_mean']:.1f}m/s sgn={sgn:+.0f} | "
                f"yaw3.5 Nat(e/h)={per_cond['yaw_only_3p5deg'][-1]['nat_early']:+.2f}/{per_cond['yaw_only_3p5deg'][-1]['nat_hold']:+.2f} "
                f"s7={per_cond['yaw_only_3p5deg'][-1]['graft_early']['s7']:+.2f}/{per_cond['yaw_only_3p5deg'][-1]['graft_hold']['s7']:+.2f} | "
                f"kin3.5 Nat(e/h)={per_cond['yaw_kin_3p5deg'][-1]['nat_early']:+.2f}/{per_cond['yaw_kin_3p5deg'][-1]['nat_hold']:+.2f} "
                f"s7={per_cond['yaw_kin_3p5deg'][-1]['graft_early']['s7']:+.2f}/{per_cond['yaw_kin_3p5deg'][-1]['graft_hold']['s7']:+.2f}",
                flush=True,
            )

    summary: dict[str, Any] = {
        "schema": "vision_graft_bench.step1_yaw_twin_teacher_gate.v1",
        "n_clips": len(selected_clips),
        "elapsed_s": round(time.time() - t0_wall, 1),
        "encoder_revision": rev,
        "encoder_weights_sha256": w_sha,
        "clips": selected_clips,
        "conditions": {},
    }
    print("\n" + "=" * 92)
    print(f"STEP 1 ZERO-SIMULATOR YAW-TWIN TEACHER GATE (n={len(selected_clips)} moving PAI-AV clips)")
    print("=" * 92)
    for cname, rows in per_cond.items():
        nat_e = float(np.mean([r["nat_early"] for r in rows]))
        nat_h = float(np.mean([r["nat_hold"] for r in rows]))
        nat_pos_frac = float(np.mean([1.0 if r["nat_early"] > 0.05 else 0.0 for r in rows]))
        min_rw = float(np.min([r["min_real_wide"] for r in rows]))
        min_rn = float(np.min([r["min_real_narrow"] for r in rows]))
        gr_e = {s: float(np.mean([r["graft_early"][s] for r in rows])) for s in bridges}
        gr_h = {s: float(np.mean([r["graft_hold"][s] for r in rows])) for s in bridges}
        gr_e_mean = float(np.mean(list(gr_e.values())))
        gr_h_mean = float(np.mean(list(gr_h.values())))
        summary["conditions"][cname] = {
            "min_real_wide": min_rw,
            "min_real_narrow": min_rn,
            "native_early_0p2_0p8s": nat_e,
            "native_hold_1p0_1p6s": nat_h,
            "native_positive_early_frac": nat_pos_frac,
            "graft_early_by_seed": gr_e,
            "graft_hold_by_seed": gr_h,
            "graft_early_3seed_mean": gr_e_mean,
            "graft_hold_3seed_mean": gr_h_mean,
            "graft_to_native_early_ratio": gr_e_mean / max(nat_e, 1e-6),
            "graft_to_native_hold_ratio": gr_h_mean / max(nat_h, 1e-6),
            "native_mean_curve_dt_m04_to_p34s": np.mean([r["nat_curve"] for r in rows], axis=0).tolist(),
            "graft_mean_curve_dt_m04_to_p34s": np.mean(
                [[r["graft_curve"][s] for s in ("s7", "s42", "s1337")] for r in rows], axis=(0, 1)
            ).tolist(),
        }
        print(
            f"{cname:16s} | real=({min_rn:.3f},{min_rw:.3f}) | "
            f"Native early={nat_e:+.3f} hold={nat_h:+.3f} (pos={nat_pos_frac:.0%}) | "
            f"Graft3s early={gr_e_mean:+.3f} ({gr_e_mean/max(nat_e,1e-6):5.1%}) "
            f"hold={gr_h_mean:+.3f} ({gr_h_mean/max(nat_h,1e-6):5.1%})"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved -> {args.out_json}")


if __name__ == "__main__":
    main()
