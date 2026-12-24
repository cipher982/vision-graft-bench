"""Standalone differentiable PyTorch port of Springbok's frozen `point_policy` (lane_lines, road_edges, pose, road_transform).

Reads the EXACT same `[..., 32, 512]` vision bottleneck (`state_feat_q[-1]` = `view_39`) via
`mean(dim=-2)` and decodes `Springbok`'s own geometric heads (`lane_lines`, `lane_lines_prob`,
`road_edges`, `road_transform`, `pose`, `meta`, `desire_pred`) with verified live FP16 ONNX
parity (`4.0e-4` road_transform, `8.1e-4` pose, `1.05e-2` lane_lines, `2.27e-2` road_edges).

Used as a no-extra-human-label, differentiable, frozen-teacher-head geometric supervision loss
(`L_point_policy`) so foreign vision bridges preserve sub-meter lane-centering, road-edge, and
ego yaw-rate geometry!
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.spatial_world_ft.ft_policy_torch import D_MODEL, LN_EPS, MLP_DIM, _PreLNMLP

LINEAR_HEADS: tuple[tuple[str, int], ...] = (
    ("lane_lines", 528),
    ("lane_lines_prob", 8),
    ("road_edges", 264),
    ("road_transform", 12),
    ("wide_from_device_euler", 6),
    ("meta", 80),
    ("desire_pred", 32),
)


class SpringbokPointPolicyTorch(nn.Module):
    """Exact differentiable PyTorch port of `model.point_policy` from Springbok `model.onnx`."""

    def __init__(self, head_dims: dict[str, int] | None = None) -> None:
        super().__init__()
        self.mlp1 = _PreLNMLP(D_MODEL, MLP_DIM, bias=False)
        self.mlp2 = _PreLNMLP(D_MODEL, MLP_DIM, bias=False)
        dims = dict(LINEAR_HEADS)
        if head_dims:
            for k, v in head_dims.items():
                if k != "pose":
                    dims[k] = int(v)
        self.heads = nn.ModuleDict({k: nn.Linear(D_MODEL, int(d), bias=True) for k, d in dims.items()})
        pose_dim = int((head_dims or {}).get("pose", 12))
        self.pose_mlp = _PreLNMLP(D_MODEL, MLP_DIM, bias=False)
        self.pose_final = nn.Linear(D_MODEL, pose_dim, bias=True)
        self.pose_scale = nn.Parameter(torch.ones(pose_dim, dtype=torch.float32))

    def forward(self, z_tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        """z_tokens: `[..., 32, 512]` -> dict of `[..., head_dim]` tensors."""
        orig_shape = z_tokens.shape[:-2]
        x = z_tokens.reshape(-1, z_tokens.shape[-2], D_MODEL).mean(dim=1)
        x = self.mlp2(self.mlp1(x))
        out = {k: head(x).reshape(*orig_shape, -1) for k, head in self.heads.items()}
        pose = (self.pose_final(self.pose_mlp(x)) * self.pose_scale).reshape(*orig_shape, -1)
        out["pose"] = pose
        out["summary"] = x.reshape(*orig_shape, D_MODEL)
        return out


def extract_point_policy_weights(onnx_path: str | Path) -> dict[str, Any]:
    """Extract exact `model.point_policy` weights from Springbok `model.onnx`."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path), load_external_data=True)
    inits = {t.name: np.asarray(numpy_helper.to_array(t), dtype=np.float32) for t in m.graph.initializer}

    def _t(name: str) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(inits[name]).copy())

    sd: dict[str, torch.Tensor] = {}
    for mn in ("mlp1", "mlp2"):
        sd[f"{mn}.norm.weight"] = _t(f"model.point_policy.summarizer.{mn}.norm.weight")
        sd[f"{mn}.norm.bias"] = _t(f"model.point_policy.summarizer.{mn}.norm.bias")
        sd[f"{mn}.c_fc.weight"] = _t(f"model.point_policy.summarizer.{mn}.c_fc.weight")
        sd[f"{mn}.c_proj.weight"] = _t(f"model.point_policy.summarizer.{mn}.c_proj.weight")

    head_dims: dict[str, int] = {}
    for hname, _ in LINEAR_HEADS:
        w = _t(f"model.point_policy.hydra.final_layer.{hname}.weight")
        b = _t(f"model.point_policy.hydra.final_layer.{hname}.bias")
        sd[f"heads.{hname}.weight"] = w
        sd[f"heads.{hname}.bias"] = b
        head_dims[hname] = int(w.shape[0])

    sd["pose_mlp.norm.weight"] = _t("model.point_policy.hydra.head_mlp.pose.norm.weight")
    sd["pose_mlp.norm.bias"] = _t("model.point_policy.hydra.head_mlp.pose.norm.bias")
    sd["pose_mlp.c_fc.weight"] = _t("model.point_policy.hydra.head_mlp.pose.c_fc.weight")
    sd["pose_mlp.c_proj.weight"] = _t("model.point_policy.hydra.head_mlp.pose.c_proj.weight")
    pw = _t("model.point_policy.hydra.final_layer.pose.weight")
    sd["pose_final.weight"] = pw
    sd["pose_final.bias"] = _t("model.point_policy.hydra.final_layer.pose.bias")
    sd["pose_scale"] = _t("model.point_policy.hydra.scale_layer.pose.scale")
    head_dims["pose"] = int(pw.shape[0])

    return {
        "source_onnx": str(onnx_path),
        "head_dims": head_dims,
        "state_dict": sd,
    }


def load_springbok_point_policy_torch(pt_path: str | Path, *, device: str = "cuda") -> SpringbokPointPolicyTorch:
    blob = torch.load(pt_path, map_location="cpu", weights_only=False)
    mod = SpringbokPointPolicyTorch(head_dims=blob.get("head_dims"))
    mod.load_state_dict(blob["state_dict"], strict=True)
    return mod.to(device).eval()


def compute_point_policy_loss(
    pp_pred: dict[str, torch.Tensor],
    pp_tgt: dict[str, torch.Tensor],
    *,
    mode: str = "full",
) -> torch.Tensor:
    """Geometry-focused frozen-head loss targeting lane centering, road edges, pose, and road_transform.

    Modes:
      - "full": geometric heads + 0.30 * MSE(summary_pred, summary_tgt)
      - "geo_only": geometric heads ONLY (0.0 * l_sum; isolates geometric outputs from hidden-state MSE)
      - "summary_only": 0.30 * MSE(summary_pred, summary_tgt) ONLY (exact additive decomposition: full == geo_only + summary_only)

    Verified against live Springbok ONNX:
      - lane_lines raw (528) -> (..., 2, 4, 33, 2) where dim -4 idx 0 = mean, idx 1 = std!
      - road_edges raw (264) -> (..., 2, 2, 33, 2) where dim -4 idx 0 = mean, idx 1 = std!
    """
    if mode not in ("full", "geo_only", "summary_only"):
        raise ValueError(f"Unsupported point_policy loss mode: {mode!r}")
    l_sum = F.mse_loss(pp_pred["summary"], pp_tgt["summary"])
    if mode == "summary_only":
        return 0.30 * l_sum

    orig_shape = pp_pred["lane_lines"].shape[:-1]
    ln_p = pp_pred["lane_lines"].reshape(*orig_shape, 2, 4, 33, 2)[..., 0, :, :, :]  # [..., 4, 33, 2]
    ln_t = pp_tgt["lane_lines"].reshape(*orig_shape, 2, 4, 33, 2)[..., 0, :, :, :]
    ego_center_p = 0.5 * (ln_p[..., 1, :12, 0] + ln_p[..., 2, :12, 0])
    ego_center_t = 0.5 * (ln_t[..., 1, :12, 0] + ln_t[..., 2, :12, 0])
    l_ego_center = F.smooth_l1_loss(ego_center_p, ego_center_t, beta=0.15)
    l_ego_dt = (
        F.smooth_l1_loss(
            ego_center_p[:, 1:] - ego_center_p[:, :-1],
            ego_center_t[:, 1:] - ego_center_t[:, :-1],
            beta=0.05,
        )
        if len(orig_shape) >= 2 and orig_shape[1] >= 2
        else ego_center_p.new_zeros(())
    )
    l_lanes = F.smooth_l1_loss(ln_p, ln_t, beta=0.5)
    re_p = pp_pred["road_edges"].reshape(*orig_shape, 2, 2, 33, 2)[..., 0, :, :, :]  # [..., 2, 33, 2]
    re_t = pp_tgt["road_edges"].reshape(*orig_shape, 2, 2, 33, 2)[..., 0, :, :, :]
    l_edges = F.smooth_l1_loss(re_p, re_t, beta=0.5)
    l_prob = F.mse_loss(torch.sigmoid(pp_pred["lane_lines_prob"]), torch.sigmoid(pp_tgt["lane_lines_prob"]))
    l_pose = F.smooth_l1_loss(pp_pred["pose"][..., :6], pp_tgt["pose"][..., :6], beta=0.2)
    l_rt = F.smooth_l1_loss(pp_pred["road_transform"][..., :6], pp_tgt["road_transform"][..., :6], beta=0.1)
    geo_loss = (
        1.50 * l_ego_center
        + 1.00 * l_ego_dt
        + 0.50 * l_lanes
        + 0.40 * l_edges
        + 0.50 * l_prob
        + 1.00 * l_pose
        + 1.00 * l_rt
    )
    if mode == "geo_only":
        return geo_loss
    return geo_loss + 0.30 * l_sum
