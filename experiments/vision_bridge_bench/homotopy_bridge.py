"""Ray-aware unpooled temporal bridge, calibrated latent homotopy operators, and tripwire guards.

Fixes Astra, Fable, and DeepSeek catches:
  - ZERO `BatchNorm` anywhere (`LayerNorm` / `GroupNorm` only) -> bit-identical eval save/reload.
  - Explicit `replaces_native = True` contract + `TripwireNativeProvider` that raises on ANY read
    during `alpha = 1.0` eval mode.
  - `blend_latent(z_nat, z_pred, alpha, mode)` right at the `[B, 9, 32, 512]` policy interface:
      * `lerp`:       `(1 - a) z_nat + a z_pred`
      * `norm_lerp`:  linear direction blend rescaled to `(1 - a)||z_nat|| + a||z_pred||`
      * `slerp`:      spherical interpolation preserving exact token norm trajectory
      * `token_swap`: literal "50 marbles" discrete replacement of `round(a * 32)` whole tokens
      * `frame_swap`: discrete replacement of newest `round(a * 9)` frames
  - `RayCrossViewTemporalBridge`: per-frame ray-aware cross-attention (`32` spatial queries reading
    unpooled `wide + tele` tokens with angular ray embeddings) + frame-causal temporal transformer!
  - `extract_branch_with_intermediates`: clean hook-free intermediate activation capture for all 4
    frozen `FairyTaleBranchTorch` blocks with verified gradient flow and 0 frozen weight mutation.
  - `PolicyLoRAAdapterBridge` (Branch K control): tiny zero-init internal LoRA inside frozen
    `Springbok` transformer blocks to cleanly separate "frozen input-only wall" from "encoder lacks signal".
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.spatial_world_ft.ft_policy_torch import (
    D_MODEL,
    LN_EPS,
    N_FRAMES,
    N_LAYERS,
    N_TOKENS,
    SEQ_LEN,
    FairyTaleBranchTorch,
)


class TripwireNativeProvider:
    """Poisoned native provider that fails closed if ANY code touches native features in eval mode."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"TRIPWIRE VIOLATION: native provider attribute {name!r} accessed in alpha=1.0 eval mode!")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("TRIPWIRE VIOLATION: native provider called in alpha=1.0 eval mode!")


def _freeze_module(mod: nn.Module) -> None:
    mod.eval()
    for p in mod.parameters():
        p.requires_grad = False


def extract_branch_with_intermediates(
    branch: FairyTaleBranchTorch,
    feat_seq: torch.Tensor,
    *,
    desire_seq: torch.Tensor | None = None,
    traffic_convention: torch.Tensor | None = None,
    action_t: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run `FairyTaleBranchTorch` identically to `branch.forward(...)`, also returning all 4 block outputs."""
    B = feat_seq.shape[0]
    device, dtype = feat_seq.device, branch.spatial_pos_embedding.dtype
    x = feat_seq.reshape(B, N_FRAMES, N_TOKENS, D_MODEL).to(device=device, dtype=dtype)
    h = branch.mlp2(branch.mlp1(x)).reshape(B, SEQ_LEN, D_MODEL)

    pos = (branch.temporal_pos_embedding + branch.spatial_pos_embedding.unsqueeze(0)).reshape(1, SEQ_LEN, D_MODEL)
    h = h + pos

    d_in = torch.zeros(B, N_FRAMES, 200, device=device, dtype=dtype) if desire_seq is None else desire_seq.to(device=device, dtype=dtype)
    h = h + branch.desire_encoder(d_in).unsqueeze(2).expand(B, N_FRAMES, N_TOKENS, D_MODEL).reshape(B, SEQ_LEN, D_MODEL)

    tc = torch.tensor([1.0, 0.0], device=device, dtype=dtype).view(1, 2).expand(B, 2) if traffic_convention is None else traffic_convention.to(device=device, dtype=dtype)
    h = h + branch.traffic_encoder(tc).unsqueeze(1)

    at = torch.tensor([0.275, 0.525], device=device, dtype=dtype).view(1, 2).expand(B, 2) if action_t is None else action_t.to(device=device, dtype=dtype)
    h = h + branch.action_t_encoder(at).unsqueeze(1)

    layer_outs: list[torch.Tensor] = []
    for layer in branch.layers:
        h = layer(h)
        layer_outs.append(h)

    summary = h[:, -1, :]
    out: dict[str, Any] = {name: head(summary) for name, head in branch.heads.items()}
    out["summary"] = summary
    out["layer_outs"] = layer_outs
    return out


# Deterministic permutation of 32 spatial tokens for reproducible marble swaps.
_MARBLE_PERM_32: tuple[int, ...] = (
    14, 27, 3, 19, 8, 30, 1, 22, 11, 25, 6, 17, 29, 0, 12, 23,
    4, 15, 28, 9, 20, 2, 13, 26, 7, 18, 31, 5, 16, 24, 10, 21,
)


def blend_latent(
    z_nat: torch.Tensor,
    z_pred: torch.Tensor,
    alpha: float,
    *,
    mode: str = "slerp",
    token_order: tuple[int, ...] = _MARBLE_PERM_32,
) -> torch.Tensor:
    """Calibrated latent homotopy operator at the `[B, 9, 32, 512]` interface.

    Guaranteed exact endpoint identities:
      - `alpha == 0.0` -> `z_nat`
      - `alpha == 1.0` -> `z_pred`
    """
    a = float(alpha)
    if a <= 0.0:
        return z_nat
    if a >= 1.0:
        return z_pred

    m = str(mode).strip().lower()
    if m == "lerp":
        return (1.0 - a) * z_nat + a * z_pred

    if m == "norm_lerp":
        n0 = z_nat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        n1 = z_pred.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        mix = (1.0 - a) * z_nat + a * z_pred
        target_norm = (1.0 - a) * n0 + a * n1
        return mix * (target_norm / mix.norm(dim=-1, keepdim=True).clamp(min=1e-6))

    if m == "slerp":
        n0 = z_nat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        n1 = z_pred.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        u0 = z_nat / n0
        u1 = z_pred / n1
        dot = (u0 * u1).sum(dim=-1, keepdim=True).clamp(-0.9999, 0.9999)
        omega = torch.acos(dot)
        sin_o = torch.sin(omega).clamp(min=1e-6)
        # Fall back smoothly to lerp for tiny angles (< 1e-3 rad) to avoid 0/0 instability.
        w0 = torch.where(omega > 1e-3, torch.sin((1.0 - a) * omega) / sin_o, torch.full_like(omega, 1.0 - a))
        w1 = torch.where(omega > 1e-3, torch.sin(a * omega) / sin_o, torch.full_like(omega, a))
        target_norm = (1.0 - a) * n0 + a * n1
        return (w0 * u0 + w1 * u1) * target_norm

    if m == "token_swap":
        k = int(round(a * N_TOKENS))
        out = z_nat.clone()
        if k > 0:
            idx = torch.tensor(token_order[:k], device=z_nat.device, dtype=torch.long)
            out[:, :, idx, :] = z_pred[:, :, idx, :]
        return out

    if m == "frame_swap":
        k = int(round(a * N_FRAMES))
        out = z_nat.clone()
        if k > 0:
            out[:, -k:, :, :] = z_pred[:, -k:, :, :]
        return out

    raise ValueError(f"Unknown blend mode={mode!r}")


class _PreLNCrossAttnBlock(nn.Module):
    """Per-frame cross-attention from 32 spatial policy queries into unpooled multi-view tokens."""

    def __init__(self, d_model: int, n_heads: int = 8, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.scale = float(self.head_dim**-0.5)
        self.q_norm = nn.LayerNorm(d_model, eps=LN_EPS)
        self.kv_norm = nn.LayerNorm(d_model, eps=LN_EPS)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)
        self.mlp_norm = nn.LayerNorm(d_model, eps=LN_EPS)
        hid = int(round(d_model * mlp_ratio))
        self.mlp = nn.Sequential(nn.Linear(d_model, hid), nn.GELU(), nn.Linear(hid, d_model))

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        B, Nq, D = q_in.shape
        Nk = kv_in.shape[1]
        q = self.q_proj(self.q_norm(q_in)).reshape(B, Nq, self.n_heads, self.head_dim).transpose(1, 2)
        kv_n = self.kv_norm(kv_in)
        k = self.k_proj(kv_n).reshape(B, Nk, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_n).reshape(B, Nk, self.n_heads, self.head_dim).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        h = q_in + self.o_proj(ctx.transpose(1, 2).reshape(B, Nq, D))
        return h + self.mlp(self.mlp_norm(h))


class _FrameCausalSelfAttnBlock(nn.Module):
    """Strictly frame-causal self-attention across `[B, 9*32, D]` (frame t attends only to <= t)."""

    def __init__(self, d_model: int, n_heads: int = 8, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.scale = float(self.head_dim**-0.5)
        self.norm = nn.LayerNorm(d_model, eps=LN_EPS)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.mlp_norm = nn.LayerNorm(d_model, eps=LN_EPS)
        hid = int(round(d_model * mlp_ratio))
        self.mlp = nn.Sequential(nn.Linear(d_model, hid), nn.GELU(), nn.Linear(hid, d_model))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(self.norm(x)).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        h = x + self.proj(ctx.transpose(1, 2).reshape(B, T, D))
        return h + self.mlp(self.mlp_norm(h))


def _frame_causal_mask(n_frames: int = N_FRAMES, n_tokens: int = N_TOKENS, device: torch.device | str = "cpu") -> torch.Tensor:
    f_idx = torch.arange(n_frames, device=device).repeat_interleave(n_tokens)  # [288]
    return f_idx.unsqueeze(0) <= f_idx.unsqueeze(1)  # [288, 288] True = allowed


class RayCrossViewTemporalBridge(nn.Module):
    """High-capacity ray-aware cross-view + frame-causal temporal replacement bridge.

    Maps unpooled multi-camera external vision `[B, 9, N_ext, D_ext]` + angular ray coords `[N_ext, 6]`
    strictly into `Springbok`'s `[B, 9, 32, 512]` native interface. ZERO BatchNorm!
    """

    replaces_native: bool = True

    def __init__(
        self,
        ext_dim: int,
        ray_coords: np.ndarray | torch.Tensor,
        *,
        d_bridge: int = 512,
        n_heads: int = 8,
        n_cross_layers: int = 2,
        n_temp_layers: int = 3,
        mlp_ratio: float = 2.0,
    ) -> None:
        super().__init__()
        self.ext_dim = int(ext_dim)
        self.d_bridge = int(d_bridge)
        rc = torch.as_tensor(ray_coords, dtype=torch.float32)
        assert rc.ndim == 2 and rc.shape[1] == 6
        self.n_ext_tokens = int(rc.shape[0])
        self.register_buffer("ray_coords", rc, persistent=True)

        self.ext_norm = nn.LayerNorm(self.ext_dim, eps=LN_EPS)
        self.ext_proj = nn.Linear(self.ext_dim, self.d_bridge)
        self.ray_mlp = nn.Sequential(
            nn.Linear(6, self.d_bridge // 2),
            nn.GELU(),
            nn.Linear(self.d_bridge // 2, self.d_bridge),
        )
        self.spatial_queries = nn.Parameter(torch.randn(1, N_TOKENS, self.d_bridge) * 0.02)
        self.cross_blocks = nn.ModuleList(
            [_PreLNCrossAttnBlock(self.d_bridge, n_heads=n_heads, mlp_ratio=mlp_ratio) for _ in range(n_cross_layers)]
        )
        self.temp_pos = nn.Parameter(torch.randn(1, N_FRAMES, 1, self.d_bridge) * 0.02)
        self.temp_blocks = nn.ModuleList(
            [_FrameCausalSelfAttnBlock(self.d_bridge, n_heads=n_heads, mlp_ratio=mlp_ratio) for _ in range(n_temp_layers)]
        )
        self.out_norm = nn.LayerNorm(self.d_bridge, eps=LN_EPS)
        self.out_proj = nn.Linear(self.d_bridge, D_MODEL)
        self.register_buffer("_causal_mask", _frame_causal_mask(N_FRAMES, N_TOKENS), persistent=False)

    def map_features_with_cond(self, ext_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(z_pred [B, 9, 32, 512], h_cond [B, 9, 32, d_bridge])` strictly frame-causally."""
        B, T, N, D = ext_seq.shape
        assert T == N_FRAMES and N == self.n_ext_tokens and D == self.ext_dim, (
            f"Expected [B,{N_FRAMES},{self.n_ext_tokens},{self.ext_dim}], got {tuple(ext_seq.shape)}"
        )
        # Per-frame ray-aware spatial cross-attention
        kv = self.ext_proj(self.ext_norm(ext_seq)) + self.ray_mlp(self.ray_coords).view(1, 1, N, self.d_bridge)
        kv_bt = kv.reshape(B * T, N, self.d_bridge)
        q = self.spatial_queries.expand(B * T, -1, -1)
        for blk in self.cross_blocks:
            q = blk(q, kv_bt)
        h = q.reshape(B, T, N_TOKENS, self.d_bridge) + self.temp_pos
        h_flat = h.reshape(B, T * N_TOKENS, self.d_bridge)
        mask = self._causal_mask.to(device=ext_seq.device)
        for tblk in self.temp_blocks:
            h_flat = tblk(h_flat, mask)
        h_out = self.out_norm(h_flat)
        z_pred = self.out_proj(h_out).reshape(B, T, N_TOKENS, D_MODEL)
        return z_pred, h_out.reshape(B, T, N_TOKENS, self.d_bridge)

    def map_features(self, ext_seq: torch.Tensor) -> torch.Tensor:
        """Strictly frame-causal mapping `[B, 9, N_ext, D_ext]` -> `[B, 9, 32, 512]`."""
        return self.map_features_with_cond(ext_seq)[0]


class _AdaLNFrameCausalBlock(nn.Module):
    """AdaLN-Zero time-conditioned frame-causal spatiotemporal transformer block for latent Rectified Flow."""

    def __init__(self, d_model: int, n_heads: int = 8, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.scale = float(self.head_dim**-0.5)
        self.norm1 = nn.LayerNorm(d_model, eps=LN_EPS, elementwise_affine=False)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model, eps=LN_EPS, elementwise_affine=False)
        hid = int(round(d_model * mlp_ratio))
        self.mlp = nn.Sequential(nn.Linear(d_model, hid), nn.GELU(), nn.Linear(hid, d_model))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 6 * d_model))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(t_emb).unsqueeze(1).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + sc1) + sh1
        qkv = self.qkv(h1).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        x = x + g1 * self.proj(ctx.transpose(1, 2).reshape(B, T, D))
        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        return x + g2 * self.mlp(h2)


def _sinusoidal_t_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1))
    ang = t.float().unsqueeze(-1) * freqs.unsqueeze(0) * 100.0
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class FlowManifoldBridge(nn.Module):
    """Bridge-Anchored Conditional Rectified-Flow Latent Manifold Projector.

    Fixes MSE conditional-mean collapse (`norm_ratio ~ 0.84`, `dt_ratio ~ 0.34`):
      1. `base` produces deterministic anchor `z_base` and spatiotemporal context `h_cond`.
      2. A frame-causal AdaLN-Zero velocity field `v_theta(z_t, t | h_cond)` transports
         `z_0 = z_base + sigma * eps` onto the sharp `Springbok` latent manifold in `N` Euler ODE steps.
      3. Output projection is zero-initialized, so step 0 reproduces `base` identically.
    """

    replaces_native: bool = True

    def __init__(
        self,
        ext_dim: int,
        ray_coords: np.ndarray | torch.Tensor,
        *,
        d_bridge: int = 320,
        n_heads: int = 8,
        n_flow_layers: int = 3,
        mlp_ratio: float = 2.0,
        default_steps: int = 4,
    ) -> None:
        super().__init__()
        self.ext_dim = int(ext_dim)
        self.d_bridge = int(d_bridge)
        self.default_steps = int(default_steps)
        self.base = RayCrossViewTemporalBridge(
            ext_dim, ray_coords, d_bridge=d_bridge, n_heads=n_heads, n_cross_layers=2, n_temp_layers=2, mlp_ratio=mlp_ratio
        )
        self.n_ext_tokens = self.base.n_ext_tokens
        self.z_in_norm = nn.LayerNorm(D_MODEL, eps=LN_EPS)
        self.z_in_proj = nn.Linear(D_MODEL, d_bridge)
        self.cond_proj = nn.Linear(d_bridge, d_bridge)
        self.t_mlp = nn.Sequential(nn.Linear(d_bridge, d_bridge), nn.SiLU(), nn.Linear(d_bridge, d_bridge))
        self.flow_pos = nn.Parameter(torch.randn(1, N_FRAMES * N_TOKENS, d_bridge) * 0.02)
        self.flow_blocks = nn.ModuleList(
            [_AdaLNFrameCausalBlock(d_bridge, n_heads=n_heads, mlp_ratio=mlp_ratio) for _ in range(n_flow_layers)]
        )
        self.flow_out_norm = nn.LayerNorm(d_bridge, eps=LN_EPS)
        self.flow_out_proj = nn.Linear(d_bridge, D_MODEL)
        nn.init.zeros_(self.flow_out_proj.weight)
        nn.init.zeros_(self.flow_out_proj.bias)
        self.register_buffer("_causal_mask", _frame_causal_mask(N_FRAMES, N_TOKENS), persistent=False)

    def predict_velocity(self, z_t: torch.Tensor, t_flow: torch.Tensor, h_cond: torch.Tensor) -> torch.Tensor:
        """Predict rectified-flow velocity `v_theta(z_t, t_flow | h_cond)` -> `[B, 9, 32, 512]`."""
        B, T, K, _ = z_t.shape
        x = (
            self.z_in_proj(self.z_in_norm(z_t)).reshape(B, T * K, self.d_bridge)
            + self.cond_proj(h_cond).reshape(B, T * K, self.d_bridge)
            + self.flow_pos
        )
        t_emb = self.t_mlp(_sinusoidal_t_embed(t_flow, self.d_bridge).to(dtype=x.dtype))
        mask = self._causal_mask.to(device=z_t.device)
        for blk in self.flow_blocks:
            x = blk(x, t_emb, mask)
        return self.flow_out_proj(self.flow_out_norm(x)).reshape(B, T, K, D_MODEL)

    def map_features(self, ext_seq: torch.Tensor, *, n_steps: int | None = None, sigma: float = 0.0) -> torch.Tensor:
        """Integrate rectified-flow ODE from `z_0 = z_base (+ sigma * eps)` onto `Springbok` manifold."""
        z_base, h_cond = self.base.map_features_with_cond(ext_seq)
        steps = int(self.default_steps if n_steps is None else n_steps)
        if steps <= 0:
            return z_base
        z = z_base + float(sigma) * torch.randn_like(z_base) if sigma > 0.0 else z_base
        dt = 1.0 / float(steps)
        B = ext_seq.shape[0]
        for i in range(steps):
            t_cur = torch.full((B,), i * dt, device=ext_seq.device, dtype=torch.float32)
            z = z + dt * self.predict_velocity(z, t_cur, h_cond)
        return z


class ResidualDynamicsBridge(nn.Module):
    """Dual-Stream Anchor + High-Pass Motion-Residual Bridge (`z = z_anchor(ext) + z_vel(ext_t - ext_{t-1})`).

    Separates static scene semantics from frame-to-frame visual shift so temporal self-attention
    cannot low-pass blur lateral drift velocity (`dt_ratio`). Strictly frame-causal, ZERO BatchNorm.
    """

    replaces_native: bool = True

    def __init__(
        self,
        ext_dim: int,
        ray_coords: np.ndarray | torch.Tensor,
        *,
        d_bridge: int = 320,
        d_vel: int = 192,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.ext_dim = int(ext_dim)
        self.anchor = RayCrossViewTemporalBridge(
            ext_dim, ray_coords, d_bridge=d_bridge, n_heads=n_heads, n_cross_layers=2, n_temp_layers=2, mlp_ratio=2.0
        )
        self.n_ext_tokens = self.anchor.n_ext_tokens
        rc = torch.as_tensor(ray_coords, dtype=torch.float32)
        self.register_buffer("ray_coords", rc, persistent=True)
        # Dedicated high-pass motion-delta stream: consumes strictly causal `ext[:, t] - ext[:, t-1]`
        self.vel_norm = nn.LayerNorm(ext_dim, eps=LN_EPS)
        self.vel_proj = nn.Linear(ext_dim, d_vel)
        self.vel_ray_mlp = nn.Sequential(nn.Linear(6, d_vel // 2), nn.GELU(), nn.Linear(d_vel // 2, d_vel))
        self.vel_queries = nn.Parameter(torch.randn(1, N_TOKENS, d_vel) * 0.02)
        self.vel_cross = _PreLNCrossAttnBlock(d_vel, n_heads=6, mlp_ratio=2.0)
        self.vel_out_norm = nn.LayerNorm(d_vel, eps=LN_EPS)
        self.vel_out_proj = nn.Linear(d_vel, D_MODEL)
        nn.init.zeros_(self.vel_out_proj.weight)
        nn.init.zeros_(self.vel_out_proj.bias)

    def map_features(self, ext_seq: torch.Tensor) -> torch.Tensor:
        B, T, N, D = ext_seq.shape
        z_anchor = self.anchor.map_features(ext_seq)
        # Strictly causal temporal difference AFTER input LayerNorm so zero motion stays zero
        # and velocity magnitude is preserved linearly instead of normalized away!
        ext_normed = self.vel_norm(ext_seq)
        ext_diff = torch.zeros_like(ext_normed)
        ext_diff[:, 1:] = ext_normed[:, 1:] - ext_normed[:, :-1]
        kv = self.vel_proj(ext_diff) + self.vel_ray_mlp(self.ray_coords).view(1, 1, N, -1)
        q = self.vel_queries.expand(B * T, -1, -1)
        q = self.vel_cross(q, kv.reshape(B * T, N, -1))
        z_vel = self.vel_out_proj(self.vel_out_norm(q)).reshape(B, T, N_TOKENS, D_MODEL)
        return z_anchor + z_vel


class LinearRayReplacementBridge(nn.Module):
    """Minimal-capacity replacement baseline (`Linear` over ray-weighted spatial pooling -> 32x512)."""

    replaces_native: bool = True

    def __init__(self, ext_dim: int, ray_coords: np.ndarray | torch.Tensor) -> None:
        super().__init__()
        rc = torch.as_tensor(ray_coords, dtype=torch.float32)
        self.ext_dim = int(ext_dim)
        self.n_ext_tokens = int(rc.shape[0])
        self.register_buffer("ray_coords", rc, persistent=True)
        # Learned spatial pooling weights [32, N_ext] + single LN+Linear projection
        self.pool_logits = nn.Parameter(torch.zeros(N_TOKENS, self.n_ext_tokens))
        self.norm = nn.LayerNorm(self.ext_dim, eps=LN_EPS)
        self.proj = nn.Linear(self.ext_dim, D_MODEL)

    def map_features(self, ext_seq: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.pool_logits, dim=-1)  # [32, N_ext]
        pooled = torch.einsum("kn,btnd->btkd", w, ext_seq)
        return self.proj(self.norm(pooled))


class LookupTableControl(nn.Module):
    """Explicit memorization baseline: predicts `z_nat` from `(scene_idx, tick_idx)` with ZERO vision."""

    replaces_native: bool = True

    def __init__(self, n_scenes: int, max_ticks: int = 256, d_embed: int = 256) -> None:
        super().__init__()
        self.scene_emb = nn.Embedding(n_scenes, d_embed)
        self.tick_emb = nn.Embedding(max_ticks, d_embed)
        self.mlp = nn.Sequential(
            nn.LayerNorm(d_embed, eps=LN_EPS),
            nn.Linear(d_embed, d_embed * 2),
            nn.GELU(),
            nn.Linear(d_embed * 2, N_TOKENS * D_MODEL),
        )

    def map_indices(self, scene_idx: torch.Tensor, tick_seq: torch.Tensor) -> torch.Tensor:
        """scene_idx: [B], tick_seq: [B, 9] -> [B, 9, 32, 512]."""
        B, T = tick_seq.shape
        se = self.scene_emb(scene_idx).unsqueeze(1).expand(B, T, -1)
        te = self.tick_emb(tick_seq.clamp(0, self.tick_emb.num_embeddings - 1))
        return self.mlp(se + te).reshape(B, T, N_TOKENS, D_MODEL)


class PolicyLoRAAdapterBridge(nn.Module):
    """Branch K control: pairs RayCrossViewTemporalBridge with tiny zero-init LoRA inside frozen Springbok.

    If frozen input-only grafting fails on the 5-scene kicked state tube, this cleanly tests whether
    unlocking a tiny rank-r internal policy adapter fixes recovery on the exact same foreign encoder.
    """

    replaces_native: bool = True

    def __init__(
        self,
        base_on_policy: FairyTaleBranchTorch,
        input_bridge: RayCrossViewTemporalBridge,
        *,
        rank: int = 16,
    ) -> None:
        super().__init__()
        self.base_on_policy = copy.deepcopy(base_on_policy)
        _freeze_module(self.base_on_policy)
        self.input_bridge = input_bridge
        self.rank = int(rank)
        # Zero-init residual LoRA adapters on each of the 4 transformer blocks
        self.lora_a = nn.ModuleList([nn.Linear(D_MODEL, rank, bias=False) for _ in range(N_LAYERS)])
        self.lora_b = nn.ModuleList([nn.Linear(rank, D_MODEL, bias=False) for _ in range(N_LAYERS)])
        for a, b in zip(self.lora_a, self.lora_b):
            nn.init.normal_(a.weight, std=0.02)
            nn.init.zeros_(b.weight)

    def train(self, mode: bool = True) -> "PolicyLoRAAdapterBridge":
        super().train(mode)
        self.base_on_policy.eval()
        return self

    def forward(
        self,
        ext_seq: torch.Tensor,
        *,
        desire_seq: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        z_pred = self.input_bridge.map_features(ext_seq)
        branch = self.base_on_policy
        B = z_pred.shape[0]
        device, dtype = z_pred.device, branch.spatial_pos_embedding.dtype
        x = z_pred.reshape(B, N_FRAMES, N_TOKENS, D_MODEL).to(device=device, dtype=dtype)
        h = branch.mlp2(branch.mlp1(x)).reshape(B, SEQ_LEN, D_MODEL)
        pos = (branch.temporal_pos_embedding + branch.spatial_pos_embedding.unsqueeze(0)).reshape(1, SEQ_LEN, D_MODEL)
        h = h + pos
        d_in = torch.zeros(B, N_FRAMES, 200, device=device, dtype=dtype) if desire_seq is None else desire_seq.to(device=device, dtype=dtype)
        h = h + branch.desire_encoder(d_in).unsqueeze(2).expand(B, N_FRAMES, N_TOKENS, D_MODEL).reshape(B, SEQ_LEN, D_MODEL)
        tc = torch.tensor([1.0, 0.0], device=device, dtype=dtype).view(1, 2).expand(B, 2)
        h = h + branch.traffic_encoder(tc).unsqueeze(1)
        at = torch.tensor([0.275, 0.525], device=device, dtype=dtype).view(1, 2).expand(B, 2)
        h = h + branch.action_t_encoder(at).unsqueeze(1)
        for i, layer in enumerate(branch.layers):
            h = layer(h) + self.lora_b[i](F.gelu(self.lora_a[i](h)))
        summary = h[:, -1, :]
        out: dict[str, Any] = {name: head(summary) for name, head in branch.heads.items()}
        out["summary"] = summary
        out["mapped_feat"] = z_pred
        return out


def assert_no_batchnorm(module: nn.Module) -> None:
    """Fail closed if any BatchNorm layer exists inside `module`."""
    bad = [name for name, m in module.named_modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))]
    if bad:
        raise AssertionError(f"Forbidden BatchNorm modules found: {bad}")


def build_homotopy_bridge(
    arch: str,
    ext_dim: int,
    ray_coords: np.ndarray | torch.Tensor,
) -> nn.Module:
    a = str(arch).strip().lower()
    if a == "ray_xattn_20m":
        return RayCrossViewTemporalBridge(ext_dim, ray_coords, d_bridge=512, n_heads=8, n_cross_layers=2, n_temp_layers=3, mlp_ratio=2.5)
    if a == "ray_xattn_6m":
        return RayCrossViewTemporalBridge(ext_dim, ray_coords, d_bridge=320, n_heads=8, n_cross_layers=2, n_temp_layers=2, mlp_ratio=2.0)
    if a == "ray_xattn_1.5m":
        return RayCrossViewTemporalBridge(ext_dim, ray_coords, d_bridge=192, n_heads=6, n_cross_layers=1, n_temp_layers=1, mlp_ratio=2.0)
    if a == "flow_manifold_6m":
        return FlowManifoldBridge(ext_dim, ray_coords, d_bridge=320, n_heads=8, n_flow_layers=3, mlp_ratio=2.0, default_steps=4)
    if a == "res_dyn_6m":
        return ResidualDynamicsBridge(ext_dim, ray_coords, d_bridge=320, d_vel=192, n_heads=8)
    if a == "linear_ray":
        return LinearRayReplacementBridge(ext_dim, ray_coords)
    raise ValueError(f"Unknown homotopy bridge arch={arch!r}")
