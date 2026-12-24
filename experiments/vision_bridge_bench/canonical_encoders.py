"""Single unified foreign vision encoder shared 1:1 between offline extraction and live AlpaSim.

Fixes Astra, Fable, and DeepSeek catches:
  - ONE encode implementation used both offline and online (zero drift / no VOID runs).
  - Supports UNPOOLED spatial tokens (`16x16` per view for V-JEPA2, stride-32 native grids for
    high-res DINOv3-ConvNeXt with exact `head.norm`) AND calibrated per-token ray coordinates
    `(rx, ry, cam_id, fov_norm)` so `wide` + `tele` are never concatenated on misaligned cells!
  - True 5 Hz streaming cadence (`Streaming5HzEncoder`): runs the heavy vision encoder strictly
    every 2nd 10 Hz tick (200 ms spacing), eliminating 50% wasted compute while preserving exact
    streaming invariance (frame t in slot 8 now == slot 7 two 10 Hz ticks later).
  - Supports explicit ablations: unpooled vs 4x8-pooled, 4-frame vs 1-frame repeated, wide+tele
    vs wide-only.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from experiments.vision_bridge_bench.views import IMAGENET_MEAN, IMAGENET_STD, pool_tokens_4x8

# Pinned frozen V-JEPA 2 HuggingFace snapshot revision, exact model.safetensors SHA-256, and inference dtype
VJEPA2_HF_REPO = "facebook/vjepa2-vitl-fpc16-256-ssv2"
VJEPA2_HF_REVISION = "4aa02df83918538fc21cfaf576382fa20e489a80"
VJEPA2_WEIGHTS_SHA256 = "35aeab96e8513d9cc60ee08c1642dd121c86452c926ce3599b3317896a320396"
VJEPA2_ENCODER_DTYPE = "fp16"


def _sha256_file_chunked(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pinned_vjepa2_weights(hf_hub_cache: str | Path | None = None) -> tuple[str, str]:
    """Locate and cryptographically verify pinned V-JEPA 2 model.safetensors against VJEPA2_WEIGHTS_SHA256."""
    cache_root = Path(
        hf_hub_cache
        or os.environ.get("HF_HUB_CACHE")
        or (Path(os.environ.get("HF_HOME", "/scratch/hf_cache")) / "hub")
    )
    snap_dir = cache_root / "models--facebook--vjepa2-vitl-fpc16-256-ssv2" / "snapshots" / VJEPA2_HF_REVISION
    weights_p = (snap_dir / "model.safetensors").resolve()
    if not weights_p.is_file():
        raise FileNotFoundError(
            f"Pinned V-JEPA 2 weights missing at {snap_dir / 'model.safetensors'} (resolved={weights_p})"
        )
    got_sha = _sha256_file_chunked(weights_p)
    if got_sha != VJEPA2_WEIGHTS_SHA256:
        raise RuntimeError(
            f"Pinned V-JEPA 2 weights SHA-256 mismatch for {weights_p}: got {got_sha} != expected {VJEPA2_WEIGHTS_SHA256}"
        )
    return VJEPA2_HF_REVISION, got_sha


@dataclass(frozen=True)
class EncoderSpec:
    name: str
    backbone: str  # "vjepa2" | "dinov3"
    use_tele: bool
    pooled_4x8: bool
    temporal_mode: str  # "4f" | "1f_rep" | "1f" | "2f_diff"
    wh: tuple[int, int]  # (W, H) resize per view
    grid_hw: tuple[int, int]  # spatial grid per view after backbone/pool
    ext_dim: int

    @property
    def n_views(self) -> int:
        return 2 if self.use_tele else 1

    @property
    def n_tokens_per_view(self) -> int:
        return self.grid_hw[0] * self.grid_hw[1]

    @property
    def n_ext_tokens(self) -> int:
        mult = 2 if self.temporal_mode == "2f_diff" else 1
        return self.n_views * self.n_tokens_per_view * mult


ENCODER_SPECS: dict[str, EncoderSpec] = {
    # Unpooled 4-frame V-JEPA2 on wide + tele (16x16 per view = 512 tokens/frame)
    "vjepa2_wt_unpooled_4f": EncoderSpec(
        name="vjepa2_wt_unpooled_4f",
        backbone="vjepa2",
        use_tele=True,
        pooled_4x8=False,
        temporal_mode="4f",
        wh=(256, 256),
        grid_hw=(16, 16),
        ext_dim=1024,
    ),
    # Unpooled 1-frame repeated ablation on wide + tele (zero motion, identical architecture!)
    "vjepa2_wt_unpooled_1f": EncoderSpec(
        name="vjepa2_wt_unpooled_1f",
        backbone="vjepa2",
        use_tele=True,
        pooled_4x8=False,
        temporal_mode="1f_rep",
        wh=(256, 256),
        grid_hw=(16, 16),
        ext_dim=1024,
    ),
    # Unpooled 4-frame V-JEPA2 wide-only (256 tokens/frame)
    "vjepa2_w_unpooled_4f": EncoderSpec(
        name="vjepa2_w_unpooled_4f",
        backbone="vjepa2",
        use_tele=False,
        pooled_4x8=False,
        temporal_mode="4f",
        wh=(256, 256),
        grid_hw=(16, 16),
        ext_dim=1024,
    ),
    # Pooled 4x8 V-JEPA2 wide+tele ablation (64 tokens/frame)
    "vjepa2_wt_4x8_4f": EncoderSpec(
        name="vjepa2_wt_4x8_4f",
        backbone="vjepa2",
        use_tele=True,
        pooled_4x8=True,
        temporal_mode="4f",
        wh=(256, 256),
        grid_hw=(4, 8),
        ext_dim=1024,
    ),
    # High-res unpooled DINOv3-ConvNeXt-Base (with head.norm) on wide + tele (640x360 -> 11x20 = 220/view -> 440 tokens)
    "dinov3_wt_unpooled_1f": EncoderSpec(
        name="dinov3_wt_unpooled_1f",
        backbone="dinov3",
        use_tele=True,
        pooled_4x8=False,
        temporal_mode="1f",
        wh=(640, 360),
        grid_hw=(11, 20),
        ext_dim=1024,
    ),
    # High-res unpooled DINOv3-ConvNeXt-Base wide-only with 5 Hz motion delta ([t, t - prev_5hz] -> 440 tokens)
    "dinov3_w_unpooled_2f": EncoderSpec(
        name="dinov3_w_unpooled_2f",
        backbone="dinov3",
        use_tele=False,
        pooled_4x8=False,
        temporal_mode="2f_diff",
        wh=(640, 360),
        grid_hw=(11, 20),
        ext_dim=1024,
    ),
    # High-res unpooled DINOv3-ConvNeXt-Base wide+tele with 5 Hz motion delta (880 tokens)
    "dinov3_wt_unpooled_2f": EncoderSpec(
        name="dinov3_wt_unpooled_2f",
        backbone="dinov3",
        use_tele=True,
        pooled_4x8=False,
        temporal_mode="2f_diff",
        wh=(640, 360),
        grid_hw=(11, 20),
        ext_dim=1024,
    ),
}


def preprocess_bgr_to_chw(bgr: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    """Single deterministic BGR -> ImageNet-normalized CHW float32 preprocessing."""
    rgb = cv2.cvtColor(cv2.resize(bgr, wh, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
    return ((chw - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)


def build_view_ray_coords(spec: EncoderSpec, *, rig_canon: str = "none") -> np.ndarray:
    """Calibrated angular ray coordinates `[N_ext_tokens, 6]` in rig-aligned units.

    Each token carries `[tan_az, tan_el, u_norm, v_norm, is_tele, is_diff]`:
      - `rig_canon="none"` (default, legacy backward-compatible):
          wide = 120 deg x 75 deg, tele = 30 deg x 17 deg
      - `rig_canon="modelview"` (exact Springbok ModelView 512x256 intrinsics):
          big (f=455) = 58.7 deg x 31.4 deg, narrow (f=910) = 31.4 deg x 16.0 deg
    """
    rc_mode = str(rig_canon or "none").strip().lower()
    if rc_mode == "none":
        w_hfov, w_vfov = 120.0, 75.0
        t_hfov, t_vfov = 30.0, 17.0
    elif rc_mode == "modelview":
        w_hfov = math.degrees(2.0 * math.atan(256.0 / 455.0))
        w_vfov = math.degrees(2.0 * math.atan(128.0 / 455.0))
        t_hfov = math.degrees(2.0 * math.atan(256.0 / 910.0))
        t_vfov = math.degrees(2.0 * math.atan(128.0 / 910.0))
    else:
        raise ValueError(f"Unsupported rig_canon={rig_canon!r} (expected 'none' or 'modelview')")

    gh, gw = spec.grid_hw
    us = (np.arange(gw, dtype=np.float32) + 0.5) / float(gw) * 2.0 - 1.0  # [-1, 1] left->right
    vs = (np.arange(gh, dtype=np.float32) + 0.5) / float(gh) * 2.0 - 1.0  # [-1, 1] top->bottom
    vv, uu = np.meshgrid(vs, us, indexing="ij")
    u_flat = uu.reshape(-1)
    v_flat = vv.reshape(-1)

    def _one_view(hfov_deg: float, vfov_deg: float, is_tele: float, is_diff: float) -> np.ndarray:
        tan_az = u_flat * math.tan(math.radians(hfov_deg * 0.5))
        tan_el = v_flat * math.tan(math.radians(vfov_deg * 0.5))
        return np.stack(
            [
                tan_az,
                tan_el,
                u_flat,
                v_flat,
                np.full_like(u_flat, is_tele),
                np.full_like(u_flat, is_diff),
            ],
            axis=-1,
        ).astype(np.float32)

    parts = [_one_view(w_hfov, w_vfov, 0.0, 0.0)]
    if spec.use_tele:
        parts.append(_one_view(t_hfov, t_vfov, 1.0, 0.0))
    if spec.temporal_mode == "2f_diff":
        parts.append(_one_view(w_hfov, w_vfov, 0.0, 1.0))
        if spec.use_tele:
            parts.append(_one_view(t_hfov, t_vfov, 1.0, 1.0))
    out = np.concatenate(parts, axis=0)
    if out.shape != (spec.n_ext_tokens, 6):
        raise RuntimeError(f"Ray coords {out.shape} != {(spec.n_ext_tokens, 6)}")
    return out


class CanonicalForeignEncoder:
    """Single canonical encoder implementation shared across offline extraction & live AlpaSim."""

    def __init__(self, spec_name: str, device: str = "cuda", *, dummy_for_tests: bool = False) -> None:
        if spec_name not in ENCODER_SPECS:
            raise ValueError(f"Unknown encoder spec={spec_name!r}; valid={sorted(ENCODER_SPECS)}")
        self.spec = ENCODER_SPECS[spec_name]
        self.device = device
        self.dummy_for_tests = bool(dummy_for_tests)
        self.ray_coords = build_view_ray_coords(self.spec)
        self.norm_w: torch.Tensor | None = None
        self.norm_b: torch.Tensor | None = None
        self.norm_eps: float = 1e-6
        self.patch = 16
        self.encoder_revision: str = ""
        self.encoder_weights_sha256: str = ""
        self.encoder_dtype: str = "fp32" if self.dummy_for_tests else VJEPA2_ENCODER_DTYPE

        if self.dummy_for_tests:
            self.model = None
            return

        if self.spec.backbone == "dinov3":
            import timm

            m = timm.create_model("convnext_base.dinov3_lvd1689m", pretrained=True, num_classes=0)
            self.model = m.to(device=device, dtype=torch.float16).eval()
            self.norm_w = self.model.head.norm.weight.float().detach().to(device)
            self.norm_b = self.model.head.norm.bias.float().detach().to(device)
            self.norm_eps = float(self.model.head.norm.eps)
            h_p = hashlib.sha256()
            for k_p in sorted(self.model.state_dict()):
                h_p.update(k_p.encode("utf-8"))
                h_p.update(self.model.state_dict()[k_p].detach().cpu().contiguous().numpy().tobytes())
            self.encoder_revision = "convnext_base.dinov3_lvd1689m"
            self.encoder_weights_sha256 = h_p.hexdigest()
        else:
            from transformers import AutoModel

            rev, w_sha = verify_pinned_vjepa2_weights()
            m = AutoModel.from_pretrained(
                VJEPA2_HF_REPO,
                revision=rev,
                trust_remote_code=True,
                local_files_only=True,
            )
            self.model = m.to(device=device, dtype=torch.float16).eval()
            self.patch = int(getattr(self.model.config, "patch_size", 16))
            self.encoder_revision = rev
            self.encoder_weights_sha256 = w_sha
        for p in self.model.parameters():
            p.requires_grad = False

    def _encode_vjepa_clips(self, clips_btchw: np.ndarray) -> np.ndarray:
        """clips_btchw: [V, 4, 3, 256, 256] -> [V * N_sp, 1024] float32."""
        V = clips_btchw.shape[0]
        if self.dummy_for_tests:
            # Deterministic pixel-derived representation for CPU unit tests (exact streaming invariance!).
            gh, gw = self.spec.grid_hw
            t = torch.from_numpy(clips_btchw).float().mean(dim=1)  # [V, 3, H, W]
            sp = F.adaptive_avg_pool2d(t, (gh, gw)).flatten(2).transpose(1, 2)  # [V, N, 3]
            out = torch.zeros(V, gh * gw, self.spec.ext_dim, dtype=torch.float32)
            out[..., :3] = sp
            out[..., 3] = torch.from_numpy(clips_btchw[:, -1] - clips_btchw[:, 0]).float().mean(dim=(1, 2, 3))[:, None]
            return out.reshape(-1, self.spec.ext_dim).numpy()

        x = torch.from_numpy(clips_btchw).to(device=self.device, dtype=torch.float16)
        try:
            out = self.model(pixel_values_videos=x)
        except TypeError:
            out = self.model(x)
        hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        gh = self.spec.wh[1] // self.patch
        gw = self.spec.wh[0] // self.patch
        n_sp = gh * gw
        # Note: V-JEPA2 tubelet stride=2 on 4 frames yields 2 temporal slices x (gh*gw);
        # we take the newest spatial slice `hs[:, -n_sp:, :]` (strictly causal current-time tokens).
        sp = hs[:, -n_sp:, :].float().reshape(V, gh, gw, -1).permute(0, 3, 1, 2).contiguous()
        if self.spec.pooled_4x8:
            toks = pool_tokens_4x8(sp)  # [V, 32, 1024]
        else:
            toks = sp.flatten(2).transpose(1, 2).contiguous()  # [V, 256, 1024]
        return toks.reshape(-1, self.spec.ext_dim).cpu().numpy().astype(np.float32)

    def _encode_dinov3_images(self, imgs_vchw: np.ndarray) -> np.ndarray:
        """imgs_vchw: [V, 3, H, W] -> [V * N_sp, 1024] float32 with exact head.norm applied."""
        V = imgs_vchw.shape[0]
        if self.dummy_for_tests:
            gh, gw = self.spec.grid_hw
            t = torch.from_numpy(imgs_vchw).float()
            sp = F.adaptive_avg_pool2d(t, (gh, gw)).flatten(2).transpose(1, 2)
            out = torch.zeros(V, gh * gw, self.spec.ext_dim, dtype=torch.float32)
            out[..., :3] = sp
            return out.reshape(-1, self.spec.ext_dim).numpy()

        x = torch.from_numpy(imgs_vchw).to(device=self.device, dtype=torch.float16)
        fmap = self.model.forward_features(x).float()  # [V, 1024, 11, 20] for 640x360
        if self.spec.pooled_4x8:
            toks = pool_tokens_4x8(fmap)
        else:
            if tuple(fmap.shape[-2:]) != self.spec.grid_hw:
                raise RuntimeError(
                    f"DINOv3 spatial grid {tuple(fmap.shape[-2:])} != expected {self.spec.grid_hw}"
                )
            toks = fmap.flatten(2).transpose(1, 2).contiguous()
        toks = F.layer_norm(toks, (self.spec.ext_dim,), self.norm_w, self.norm_b, self.norm_eps)
        return toks.reshape(-1, self.spec.ext_dim).cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def encode_5hz_step(
        self,
        wide_5hz_hist: list[np.ndarray],
        tele_5hz_hist: list[np.ndarray] | None,
        prev_static_feat: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Encode the current 5 Hz step from exact 5 Hz histories (newest frame last).

        Returns `(ext_tokens [N_ext, D], cur_static_feat_for_next_delta)`.
        """
        if len(wide_5hz_hist) < 1:
            raise RuntimeError("encode_5hz_step requires non-empty wide_5hz_hist")
        if self.spec.use_tele:
            if tele_5hz_hist is None or len(tele_5hz_hist) != len(wide_5hz_hist):
                raise RuntimeError("use_tele=True requires length-matched wide and tele 5 Hz histories")

        if self.spec.backbone == "vjepa2":
            def _clip4(hist: list[np.ndarray]) -> np.ndarray:
                if self.spec.temporal_mode == "1f_rep":
                    return np.repeat(hist[-1][None], 4, axis=0)
                idx = [max(0, len(hist) - 1 - k) for k in (3, 2, 1, 0)]
                return np.stack([hist[i] for i in idx], axis=0)

            clips = [_clip4(wide_5hz_hist)]
            if self.spec.use_tele and tele_5hz_hist is not None:
                clips.append(_clip4(tele_5hz_hist))
            feat = self._encode_vjepa_clips(np.stack(clips, axis=0))
            if feat.shape != (self.spec.n_ext_tokens, self.spec.ext_dim):
                raise RuntimeError(f"V-JEPA2 feat shape {feat.shape} != {(self.spec.n_ext_tokens, self.spec.ext_dim)}")
            return feat, None

        # DINOv3
        imgs = [wide_5hz_hist[-1]]
        if self.spec.use_tele and tele_5hz_hist is not None:
            imgs.append(tele_5hz_hist[-1])
        cur = self._encode_dinov3_images(np.stack(imgs, axis=0))
        if self.spec.temporal_mode == "2f_diff":
            prev = cur if prev_static_feat is None else prev_static_feat
            feat = np.concatenate([cur, cur - prev], axis=0)
        else:
            feat = cur
        if feat.shape != (self.spec.n_ext_tokens, self.spec.ext_dim):
            raise RuntimeError(f"DINOv3 feat shape {feat.shape} != {(self.spec.n_ext_tokens, self.spec.ext_dim)}")
        return feat, cur

    @torch.inference_mode()
    def encode_sequence_5hz(
        self,
        wide_bgrs_5hz: list[np.ndarray],
        tele_bgrs_5hz: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Offline exact-parity sequence encoding on a 5 Hz stream -> `[T, N_ext, D]` float32."""
        T = len(wide_bgrs_5hz)
        if self.spec.use_tele and (tele_bgrs_5hz is None or len(tele_bgrs_5hz) != T):
            raise RuntimeError("encode_sequence_5hz with use_tele=True requires length-matched tele_bgrs_5hz")
        w_chws = [preprocess_bgr_to_chw(b, self.spec.wh) for b in wide_bgrs_5hz]
        t_chws = [preprocess_bgr_to_chw(b, self.spec.wh) for b in tele_bgrs_5hz] if (self.spec.use_tele and tele_bgrs_5hz is not None) else None

        out = np.empty((T, self.spec.n_ext_tokens, self.spec.ext_dim), dtype=np.float32)
        prev_static: np.ndarray | None = None
        for t in range(T):
            w_sub = w_chws[max(0, t - 3) : t + 1]
            t_sub = t_chws[max(0, t - 3) : t + 1] if t_chws is not None else None
            feat, prev_static = self.encode_5hz_step(w_sub, t_sub, prev_static)
            out[t] = feat
        return out


class Streaming10HzTo5HzBuffer:
    """True 5 Hz encoder wrapper over a 10 Hz live camera stream (ZERO wasted odd-tick compute).

    Maintains two exact phase-locked 5 Hz sub-streams (phase 0 = ticks 0,2,4,...; phase 1 = ticks 1,3,5,...)
    OR single-phase 5 Hz encoding (`cadence="single_phase"`, updating on even ticks 0,2,4,... and reusing
    the latest 5 Hz token on odd ticks — cutting backbone FLOPs strictly in half while guaranteeing
    streaming invariance on every 5 Hz slot!).

    In `"dual_phase"` mode, each 10 Hz tick belongs strictly to phase `tick_idx % 2`, so frame `t`
    encoded at tick `k` appears BIT-IDENTICALLY in slot `8` at tick `k` and slot `7` at tick `k + 2`!
    In `"single_phase"` mode, encoding runs ONLY on even ticks (`tick_idx % 2 == 0`, true 5 Hz = 200 ms),
    and the 9-frame 5 Hz window shifts once every 200 ms (exact match to 5 Hz offline extraction!).
    """

    def __init__(self, encoder: CanonicalForeignEncoder, *, cadence: str = "single_phase", n_frames: int = 9) -> None:
        if cadence not in ("single_phase", "dual_phase"):
            raise ValueError(f"Unsupported cadence={cadence!r} (expected 'dual_phase' or 'single_phase')")
        self.encoder = encoder
        self.cadence = cadence
        self.n_frames = int(n_frames)
        self.reset()

    def reset(self) -> None:
        self.tick_idx = 0
        self.encode_calls = 0
        # Per-phase buffers (phase 0 always used; phase 1 used only in dual_phase)
        self._w_hist: list[deque[np.ndarray]] = [deque(maxlen=4), deque(maxlen=4)]
        self._t_hist: list[deque[np.ndarray]] = [deque(maxlen=4), deque(maxlen=4)]
        self._prev_static: list[np.ndarray | None] = [None, None]
        self._feat_5hz: list[deque[np.ndarray]] = [deque(maxlen=self.n_frames), deque(maxlen=self.n_frames)]

    def push_10hz(self, wide_bgr: np.ndarray, tele_bgr: np.ndarray | None = None) -> np.ndarray:
        """Push one 10 Hz frame and return the exact `[9, N_ext, D]` 5 Hz window."""
        if self.encoder.spec.use_tele and tele_bgr is None:
            raise ValueError(f"Encoder {self.encoder.spec.name!r} requires synchronized tele_bgr!")

        if self.cadence == "single_phase":
            phase = 0
            do_encode = (self.tick_idx % 2 == 0) or (len(self._feat_5hz[0]) == 0)
        else:
            phase = self.tick_idx % 2
            do_encode = True

        if do_encode:
            self._w_hist[phase].append(preprocess_bgr_to_chw(wide_bgr, self.encoder.spec.wh))
            if self.encoder.spec.use_tele and tele_bgr is not None:
                self._t_hist[phase].append(preprocess_bgr_to_chw(tele_bgr, self.encoder.spec.wh))
            t_list = list(self._t_hist[phase]) if self.encoder.spec.use_tele else None
            feat, prev_s = self.encoder.encode_5hz_step(list(self._w_hist[phase]), t_list, self._prev_static[phase])
            self._prev_static[phase] = prev_s
            self._feat_5hz[phase].append(feat)
            self.encode_calls += 1

        self.tick_idx += 1
        return self.current_window(phase)

    def current_window(self, phase: int = 0) -> np.ndarray:
        """Return exact `[n_frames, N_ext, D]` 5 Hz window with ZERO-padding during warmup (matching native ONNX!)."""
        buf = list(self._feat_5hz[phase])
        if len(buf) < 1:
            raise RuntimeError(f"Empty feature buffer for phase={phase}")
        if len(buf) < self.n_frames:
            zero = np.zeros_like(buf[0])
            pad = [zero] * (self.n_frames - len(buf))
            buf = pad + buf
        return np.stack(buf[-self.n_frames :], axis=0)
