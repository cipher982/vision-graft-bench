#!/usr/bin/env python3
"""Extract zero-simulator paired Yaw-Twins chunks from real PAI-AV wide camera video.

For every clean moving training-split PAI-AV clip (strictly disjoint from ALL 7 protected splits
and INTERNAL_VAL_5 / VAL_247), extracts BOTH:
  - Clean stream (`yaw=0, lat=0`):  `ext_clean_5hz`, `z_nat_clean_5hz`, `onnx_act_clean_5hz`
  - Twin stream (randomized smooth multi-event heading/lateral profile):
    `ext_twin_5hz`, `z_nat_twin_5hz`, `onnx_act_twin_5hz`, `yaw_5hz`, `lat_5hz`

Zero simulator data, zero rendered frames, 100% real-world PAI-AV video with exact geometric
pure-rotation (and optional road-plane lateral) ModelView re-projection!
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

_ROOT = Path(__file__).resolve().parents[2]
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

from experiments.spatial_world_ft.ft_policy_torch import load_fairy_tale_policy_torch
from experiments.vision_bridge_bench.canonical_encoders import (
    ENCODER_SPECS,
    VJEPA2_HF_REPO,
    VJEPA2_HF_REVISION,
    VJEPA2_WEIGHTS_SHA256,
    build_view_ray_coords,
    preprocess_bgr_to_chw,
    verify_pinned_vjepa2_weights,
)
from experiments.vision_bridge_bench.split_guard import (
    INTERNAL_VAL_5_SCENES,
    VAL_247_SCENES,
    assert_clean_training_scenes,
    load_all_forbidden_training_ids,
    scene_list_sha256,
)
from experiments.vision_bridge_bench.views import pool_tokens_4x8
from experiments.vision_bridge_bench.yaw_twins import (
    PaiFthetaModelView,
    sample_random_yaw_twin_profile_10hz,
)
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


def _verify_file_sha(path: Path, want: str, label: str) -> None:
    if not path.is_file():
        raise RuntimeError(f"Missing required {label}: {path}")
    got = _sha256_file(path)
    if got != want:
        raise RuntimeError(f"SHA-256 mismatch for {label} ({path}): got {got} != {want}")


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


def _run_stream(
    frames_10hz: list[np.ndarray],
    v_narrow: PaiFthetaModelView,
    v_wide: PaiFthetaModelView,
    backend: OrtBackend,
    vjepa,
    patch: int,
    spec_wh: tuple[int, int],
    yaw_10hz: np.ndarray,
    lat_10hz: np.ndarray,
    *,
    batch_size: int = 64,
    device: str = "cuda",
) -> dict[str, Any]:
    st = OpenpilotState(backend, 1)
    T10 = min(len(frames_10hz), len(yaw_10hz))
    z_nat_5hz_l, act_5hz_l, w_chw_5hz, t_chw_5hz = [], [], [], []
    ego_v_l = []
    min_real_n, min_real_w = 1.0, 1.0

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
        if "pose" in outs:
            ego_v_l.append(float(outs["pose"][0, 0]))
        if t10 % 2 == 0:
            z_nat_5hz_l.append(st.state["state_feat_q"][-1, 0].reshape(32, 512).astype(np.float16))
            act_5hz_l.append(np.asarray(outs["action"][0, :2], dtype=np.float32))
            w_chw_5hz.append(preprocess_bgr_to_chw(vw_bgr, spec_wh))
            t_chw_5hz.append(preprocess_bgr_to_chw(vn_bgr, spec_wh))

    ew = _encode_vjepa_stream(vjepa, patch, w_chw_5hz, batch_size=batch_size, device=device)
    et = _encode_vjepa_stream(vjepa, patch, t_chw_5hz, batch_size=batch_size, device=device)
    ext_5hz = torch.cat([ew, et], dim=1).contiguous()
    z_nat_5hz = torch.from_numpy(np.stack(z_nat_5hz_l, axis=0)).contiguous()
    onnx_act_5hz = torch.from_numpy(np.stack(act_5hz_l, axis=0)).contiguous()
    return {
        "ext_5hz": ext_5hz,
        "z_nat_5hz": z_nat_5hz,
        "onnx_act_5hz": onnx_act_5hz,
        "ego_v_mean": float(np.mean(ego_v_l)) if ego_v_l else 0.0,
        "min_real_narrow": min_real_n,
        "min_real_wide": min_real_w,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-id", type=int, required=True)
    ap.add_argument("--meta-json", type=Path, required=True)
    ap.add_argument("--wide-zip", type=Path, required=True)
    ap.add_argument("--out-pt", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, default=Path("/data/springbok/model.onnx"))
    ap.add_argument("--slices", type=Path, default=Path("/data/springbok/slices.json"))
    ap.add_argument("--policy-pt", type=Path, default=Path("/data/springbok/model.swft_policy_torch.pt"))
    ap.add_argument("--max-yaw-deg", type=float, default=5.0)
    ap.add_argument("--max-lat-m", type=float, default=0.0)
    ap.add_argument("--n-events", type=int, default=2)
    ap.add_argument("--min-speed-mps", type=float, default=3.0)
    ap.add_argument("--max-clips", type=int, default=0, help="0 = all clean moving clips in chunk")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--allow-hf-download", action="store_true")
    ap.add_argument("--filter-scenes-file", type=Path, default=None, help="Optional allowlist of pai-<uuid> scenes (e.g. mv962_train_scenes.txt)")
    args = ap.parse_args()

    t0 = time.time()
    device = "cuda"
    _verify_file_sha(args.onnx, PINNED_ONNX_SHA256, "model.onnx")
    _verify_file_sha(args.slices, PINNED_SLICES_SHA256, "slices.json")
    _verify_file_sha(args.policy_pt, PINNED_POLICY_PT_SHA256, "model.swft_policy_torch.pt")

    meta = json.loads(args.meta_json.read_text(encoding="utf-8"))
    intr_by_clip: dict[str, dict[str, Any]] = meta["wide_intrinsics"]
    extr_by_clip: dict[str, dict[str, Any]] = meta["wide_extrinsics"]
    train_allow = set(meta["train_clip_ids"])

    filter_sha = ""
    if args.filter_scenes_file is not None:
        filter_sha = _sha256_file(args.filter_scenes_file)
        allow_uuids = {
            x.strip().removeprefix("pai-").removeprefix("clipgt-")
            for x in args.filter_scenes_file.read_text(encoding="utf-8").splitlines()
            if x.strip()
        }
        train_allow &= allow_uuids

    forb_full = set(load_all_forbidden_training_ids()) | set(INTERNAL_VAL_5_SCENES) | set(VAL_247_SCENES)
    forb_uuids = {s.removeprefix("clipgt-").removeprefix("pai-") for s in forb_full}
    train_allow -= forb_uuids
    if not train_allow.isdisjoint(forb_uuids):
        raise RuntimeError("Split firewall violation after filtering")

    spec = ENCODER_SPECS["vjepa2_wt_4x8_4f"]
    ray_coords = build_view_ray_coords(spec)  # legacy (64, 6) matching existing 962-scene checkpoints

    backend = OrtBackend(str(args.onnx), str(args.slices))
    pol_pt = load_fairy_tale_policy_torch(args.policy_pt, device=device).eval()

    from transformers import AutoModel
    if args.allow_hf_download:
        vjepa = AutoModel.from_pretrained(VJEPA2_HF_REPO, revision=VJEPA2_HF_REVISION, trust_remote_code=True)
    rev, w_sha = verify_pinned_vjepa2_weights()
    if w_sha != VJEPA2_WEIGHTS_SHA256:
        raise RuntimeError(f"V-JEPA2 SHA mismatch: {w_sha} != {VJEPA2_WEIGHTS_SHA256}")
    if not args.allow_hf_download:
        vjepa = AutoModel.from_pretrained(VJEPA2_HF_REPO, revision=rev, trust_remote_code=True, local_files_only=True)
    vjepa = vjepa.to(device=device, dtype=torch.float16).eval()
    for p in vjepa.parameters():
        p.requires_grad = False
    patch = int(getattr(vjepa.config, "patch_size", 16))

    records: list[dict[str, Any]] = []
    parity_checked = False
    skipped = 0
    skipped_slow = 0

    with zipfile.ZipFile(args.wide_zip, "r") as zw:
        w_map = {n.split(".")[0]: n for n in zw.namelist() if n.endswith(".mp4")}
        cands = sorted(set(w_map) & set(intr_by_clip) & set(extr_by_clip) & train_allow)
        if args.max_clips > 0:
            cands = cands[: args.max_clips]
        print(
            f"[yaw-twins chunk {args.chunk_id:04d}] candidates={len(cands)} max_yaw={args.max_yaw_deg} max_lat={args.max_lat_m}",
            flush=True,
        )
        for ci, cid in enumerate(cands, 1):
            frames_10hz, fps = _decode_mp4_10hz(zw.read(w_map[cid]))
            if abs(fps - 30.0) > 2.0 or len(frames_10hz) < 100:
                skipped += 1
                continue
            hw = frames_10hz[0].shape[:2]
            v_narrow = PaiFthetaModelView(intr_by_clip[cid], extr_by_clip[cid], big=False, image_hw=hw)
            v_wide = PaiFthetaModelView(intr_by_clip[cid], extr_by_clip[cid], big=True, image_hw=hw)
            if v_narrow.real < 0.90 or v_wide.real < 0.90:
                skipped += 1
                continue

            T10 = (len(frames_10hz) // 2) * 2
            frames_10hz = frames_10hz[:T10]
            zeros = np.zeros(T10, dtype=np.float64)
            clean = _run_stream(
                frames_10hz, v_narrow, v_wide, backend, vjepa, patch, spec.wh, zeros, zeros,
                batch_size=args.batch_size, device=device,
            )
            if clean["ego_v_mean"] < args.min_speed_mps:
                skipped_slow += 1
                continue

            clip_seed = int(hashlib.sha256(f"{args.seed}:{cid}".encode("utf-8")).hexdigest()[:8], 16)
            rng = np.random.default_rng(clip_seed)
            yaw_10hz, lat_10hz, events = sample_random_yaw_twin_profile_10hz(
                T10, rng, max_yaw_deg=args.max_yaw_deg, max_lat_m=args.max_lat_m, n_events=args.n_events,
            )
            if float(np.max(np.abs(yaw_10hz))) > float(args.max_yaw_deg) + 1e-6:
                raise RuntimeError(f"Composite yaw exceeded max_yaw_deg={args.max_yaw_deg}: {float(np.max(np.abs(yaw_10hz)))}")
            if float(np.max(np.abs(lat_10hz))) > float(args.max_lat_m) + 1e-6:
                raise RuntimeError(f"Composite lat exceeded max_lat_m={args.max_lat_m}: {float(np.max(np.abs(lat_10hz)))}")
            twin = _run_stream(
                frames_10hz, v_narrow, v_wide, backend, vjepa, patch, spec.wh, yaw_10hz, lat_10hz,
                batch_size=args.batch_size, device=device,
            )
            if twin["min_real_narrow"] < 0.88 or twin["min_real_wide"] < 0.88:
                skipped += 1
                continue

            for key in ("ext_5hz", "z_nat_5hz", "onnx_act_5hz"):
                if not torch.isfinite(clean[key]).all() or not torch.isfinite(twin[key]).all():
                    raise RuntimeError(f"Non-finite values in clip {cid} field {key}")

            if not parity_checked:
                seq_9 = twin["z_nat_5hz"][10:19].float().unsqueeze(0).to(device)
                with torch.no_grad():
                    pt_act = pol_pt(seq_9, run_off_policy=False)["action"][0, :2].cpu().numpy()
                ort_act = twin["onnx_act_5hz"][18].numpy()
                diff = float(np.max(np.abs(pt_act - ort_act)))
                if diff >= 0.02:
                    raise RuntimeError(f"PyTorch vs ONNX parity failed on twin clip {cid}: {diff}")
                # Verify sign-aligned differential response on perturbed frames
                yaw_5 = yaw_10hz[::2]
                da_iso = -(twin["onnx_act_5hz"][:, 0].numpy() - clean["onnx_act_5hz"][:, 0].numpy())
                act_mask = np.abs(yaw_5) > 0.5
                sign_corr = float(np.mean(-np.sign(yaw_5[act_mask]) * da_iso[act_mask])) if act_mask.any() else 0.0
                print(
                    f"[chunk {args.chunk_id:04d}] CLIP1_SELF_CHECK cid={cid[:12]} pt_vs_ort={diff:.6f} "
                    f"min_real=({twin['min_real_narrow']:.3f},{twin['min_real_wide']:.3f}) "
                    f"ego_v={clean['ego_v_mean']:.1f}m/s signed_da_mean={sign_corr:+.3f}",
                    flush=True,
                )
                parity_checked = True

            records.append(
                {
                    "scene_id": f"pai-{cid}",
                    "clip_id": cid,
                    "tag": f"pai_yaw_twin_c{args.chunk_id:04d}",
                    "ext_clean_5hz": clean["ext_5hz"],
                    "z_nat_clean_5hz": clean["z_nat_5hz"],
                    "onnx_act_clean_5hz": clean["onnx_act_5hz"],
                    "ext_twin_5hz": twin["ext_5hz"],
                    "z_nat_twin_5hz": twin["z_nat_5hz"],
                    "onnx_act_twin_5hz": twin["onnx_act_5hz"],
                    "yaw_5hz": torch.from_numpy(yaw_10hz[::2].astype(np.float32)),
                    "lat_5hz": torch.from_numpy(lat_10hz[::2].astype(np.float32)),
                    "ego_v_mean": float(clean["ego_v_mean"]),
                    "events": events,
                }
            )
            if len(records) % 10 == 0 or ci == len(cands):
                print(
                    f"  [chunk {args.chunk_id:04d}] [{ci:3d}/{len(cands)}] kept={len(records)} "
                    f"slow={skipped_slow} skipped={skipped} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    if not records:
        raise RuntimeError(f"No valid moving Yaw-Twin clips extracted from chunk {args.chunk_id}")
    sids = assert_clean_training_scenes([r["scene_id"] for r in records], label=f"yaw_twins_c{args.chunk_id:04d}")

    args.out_pt.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "schema": "vision_graft_bench.pai_yaw_twins_chunk.v1",
        "chunk_id": int(args.chunk_id),
        "encoder_spec": spec.name,
        "encoder_revision": rev,
        "encoder_weights_sha256": w_sha,
        "onnx_sha256": PINNED_ONNX_SHA256,
        "slices_sha256": PINNED_SLICES_SHA256,
        "max_yaw_deg": float(args.max_yaw_deg),
        "max_lat_m": float(args.max_lat_m),
        "min_speed_mps": float(args.min_speed_mps),
        "n_events": int(args.n_events),
        "seed": int(args.seed),
        "filter_scenes_file": str(args.filter_scenes_file) if args.filter_scenes_file is not None else "",
        "filter_scenes_sha256": filter_sha,
        "ext_dim": spec.ext_dim,
        "n_ext_tokens": spec.n_ext_tokens,
        "ray_coords": ray_coords,
        "n_scenes": len(records),
        "total_frames_5hz": int(sum(int(r["ext_clean_5hz"].shape[0]) for r in records)),
        "scenes_sha256": scene_list_sha256(sids),
        "records": records,
    }
    torch.save(blob, args.out_pt)
    out_sha = _sha256_file(args.out_pt)
    rep = {k: v for k, v in blob.items() if k not in ("records", "ray_coords")}
    rep["out_pt"] = str(args.out_pt)
    rep["out_pt_sha256"] = out_sha
    rep["out_pt_mb"] = round(args.out_pt.stat().st_size / (1024 * 1024), 1)
    rep["skipped"] = skipped
    rep["skipped_slow"] = skipped_slow
    rep["elapsed_s"] = round(time.time() - t0, 1)
    args.out_pt.with_suffix(".json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"[yaw-twins chunk {args.chunk_id:04d}] SAVED {args.out_pt} ({rep['n_scenes']} clips, {rep['out_pt_mb']} MB, sha={out_sha[:16]})", flush=True)


if __name__ == "__main__":
    main()
