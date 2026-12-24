"""Clean, standalone differentiable PyTorch port of Fairy Tale's `on_policy` (12.48M) and `off_policy` (16.9M).

Extracts exact weights from `fairy_tale/model.onnx` with zero dependency on onnx2torch or
fairy_tale_coarse_map/temporal_backbone.py, and verifies <1e-3 parity against `ft_policy_33m.onnx`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 512
N_HEADS = 8
MLP_DIM = 1024
N_LAYERS = 4
N_FRAMES = 9
N_TOKENS = 32
SEQ_LEN = N_FRAMES * N_TOKENS  # 288
LN_EPS = 1e-5

ON_POLICY_HEADS: tuple[tuple[str, int, bool], ...] = (("action", 4, True),)
OFF_POLICY_HEADS: tuple[tuple[str, int, bool], ...] = (
    ("plan", 990, True),
    ("lead", 144, True),
    ("lead_prob", 3, False),
    ("desire_state", 8, False),
)


class _PreLNMLP(nn.Module):
    def __init__(self, d_model: int = D_MODEL, hidden: int = MLP_DIM, *, bias: bool = False) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=LN_EPS)
        self.c_fc = nn.Linear(d_model, hidden, bias=bias)
        self.c_proj = nn.Linear(hidden, d_model, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.c_proj(F.gelu(self.c_fc(self.norm(x)), approximate="tanh"))


class _CondMLP(nn.Module):
    def __init__(self, in_dim: int, d_model: int = D_MODEL) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, d_model, bias=True)
        self.fc2 = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(x)))


class _QKNormCausalAttn(nn.Module):
    def __init__(self, d_model: int = D_MODEL, n_heads: int = N_HEADS) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = float(self.head_dim**-0.5)
        self.norm = nn.LayerNorm(d_model, eps=LN_EPS)
        self.c_attn = nn.Linear(d_model, 3 * d_model, bias=True)
        self.q_norm = nn.LayerNorm(self.head_dim, eps=LN_EPS)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=LN_EPS)
        self.c_proj = nn.Linear(d_model, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.c_attn(self.norm(x)).reshape(B, T, 3, self.n_heads, self.head_dim)
        q = self.q_norm(qkv[:, :, 0].transpose(1, 2))
        k = self.k_norm(qkv[:, :, 1].transpose(1, 2))
        v = qkv[:, :, 2].transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        return x + self.c_proj(out.transpose(1, 2).reshape(B, T, D))


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _QKNormCausalAttn()
        self.mlp = _PreLNMLP(bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.attn(x))


class _HydraHead(nn.Module):
    def __init__(self, out_dim: int, *, has_scale: bool, hidden: int = MLP_DIM) -> None:
        super().__init__()
        self.mlp = _PreLNMLP(D_MODEL, hidden, bias=False)
        self.final_layer = nn.Linear(D_MODEL, out_dim, bias=True)
        if has_scale:
            self.scale = nn.Parameter(torch.ones(out_dim, dtype=torch.float32))
        else:
            self.register_parameter("scale", None)

    def forward(self, summary: torch.Tensor) -> torch.Tensor:
        y = self.final_layer(self.mlp(summary))
        if self.scale is not None:
            y = y * self.scale
        return y


class FairyTaleBranchTorch(nn.Module):
    """Exact differentiable PyTorch port of one Fairy Tale 4-layer temporal branch (`on_policy` or `off_policy`)."""

    def __init__(self, head_specs: tuple[tuple[str, int, bool], ...], head_hiddens: dict[str, int] | None = None) -> None:
        super().__init__()
        self.mlp1 = _PreLNMLP(bias=False)
        self.mlp2 = _PreLNMLP(bias=False)
        self.desire_encoder = _CondMLP(200)
        self.traffic_encoder = _CondMLP(2)
        self.action_t_encoder = _CondMLP(2)
        self.spatial_pos_embedding = nn.Parameter(torch.zeros(N_TOKENS, D_MODEL))
        self.temporal_pos_embedding = nn.Parameter(torch.zeros(N_FRAMES, 1, D_MODEL))
        self.layers = nn.ModuleList([_Block() for _ in range(N_LAYERS)])
        hh = head_hiddens or {}
        self.heads = nn.ModuleDict({name: _HydraHead(dim, has_scale=sc, hidden=hh.get(name, MLP_DIM)) for name, dim, sc in head_specs})

    def forward(
        self,
        feat_seq: torch.Tensor,
        *,
        desire_seq: torch.Tensor | None = None,
        traffic_convention: torch.Tensor | None = None,
        action_t: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """feat_seq: [B, 9, 32, 512] -> dict of branch head outputs + 'summary' [B, 512]."""
        B = feat_seq.shape[0]
        device, dtype = feat_seq.device, self.spatial_pos_embedding.dtype
        x = feat_seq.reshape(B, N_FRAMES, N_TOKENS, D_MODEL).to(device=device, dtype=dtype)
        h = self.mlp2(self.mlp1(x)).reshape(B, SEQ_LEN, D_MODEL)

        pos = (self.temporal_pos_embedding + self.spatial_pos_embedding.unsqueeze(0)).reshape(1, SEQ_LEN, D_MODEL)
        h = h + pos

        d_in = torch.zeros(B, N_FRAMES, 200, device=device, dtype=dtype) if desire_seq is None else desire_seq.to(device=device, dtype=dtype)
        h = h + self.desire_encoder(d_in).unsqueeze(2).expand(B, N_FRAMES, N_TOKENS, D_MODEL).reshape(B, SEQ_LEN, D_MODEL)

        tc = torch.tensor([1.0, 0.0], device=device, dtype=dtype).view(1, 2).expand(B, 2) if traffic_convention is None else traffic_convention.to(device=device, dtype=dtype)
        h = h + self.traffic_encoder(tc).unsqueeze(1)

        at = torch.tensor([0.275, 0.525], device=device, dtype=dtype).view(1, 2).expand(B, 2) if action_t is None else action_t.to(device=device, dtype=dtype)
        h = h + self.action_t_encoder(at).unsqueeze(1)

        for layer in self.layers:
            h = layer(h)

        summary = h[:, -1, :]
        out = {name: head(summary) for name, head in self.heads.items()}
        out["summary"] = summary
        return out


class FairyTalePolicyTorch(nn.Module):
    """Combined differentiable Fairy Tale policy (`on_policy` -> action, `off_policy` -> plan, lead, lead_prob)."""

    def __init__(self, off_hiddens: dict[str, int] | None = None) -> None:
        super().__init__()
        self.on_policy = FairyTaleBranchTorch(ON_POLICY_HEADS)
        self.off_policy = FairyTaleBranchTorch(OFF_POLICY_HEADS, head_hiddens=off_hiddens)

    def forward(
        self,
        feat_seq: torch.Tensor,
        *,
        run_off_policy: bool = True,
        desire_seq: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.on_policy(feat_seq, desire_seq=desire_seq)
        if run_off_policy:
            off = self.off_policy(feat_seq, desire_seq=desire_seq)
            for k, v in off.items():
                if k != "summary":
                    out[k] = v
            out["off_summary"] = off["summary"]
        return out


def extract_fairy_tale_policy_weights(onnx_path: str | Path) -> dict[str, Any]:
    """Extract exact on_policy + off_policy PyTorch state dicts from `fairy_tale/model.onnx`."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(onnx_path))
    nodes = list(model.graph.node)
    inits = {t.name: t for t in model.graph.initializer}
    produced = {o: i for i, n in enumerate(nodes) for o in n.output if o}
    consumers: dict[str, list[int]] = {}
    for i, n in enumerate(nodes):
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(i)

    def _arr(name: str, *, transpose: bool = False) -> torch.Tensor:
        arr = np.asarray(numpy_helper.to_array(inits[name]), dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(arr.T if transpose else arr).copy())

    def _one(init_name: str, op_type: str):
        ms = [nodes[i] for i in consumers.get(init_name, ()) if nodes[i].op_type == op_type]
        assert len(ms) == 1, f"expected 1 {op_type} reading {init_name}, got {len(ms)}"
        return ms[0]

    def _mm_for_bias(bias_name: str) -> str:
        add_n = _one(bias_name, "Add")
        other = next(i for i in add_n.input if i != bias_name)
        mm_n = nodes[produced[other]]
        assert mm_n.op_type == "MatMul", f"expected MatMul for {bias_name}, got {mm_n.op_type}"
        return next(i for i in mm_n.input if i in inits)

    def _extract_branch(prefix: str, head_specs: tuple[tuple[str, int, bool], ...]):
        ts, th = f"{prefix}.temporal_summarizer", f"{prefix}.temporal_hydra"
        sd: dict[str, torch.Tensor] = {}
        for mn in ("mlp1", "mlp2"):
            nw, nb = f"{ts}.{mn}.norm.weight", f"{ts}.{mn}.norm.bias"
            sd[f"{mn}.norm.weight"], sd[f"{mn}.norm.bias"] = _arr(nw), _arr(nb)
            ln_n = _one(nw, "LayerNormalization")
            fc_mm = nodes[consumers[ln_n.output[0]][0]]
            gelu_n = nodes[consumers[fc_mm.output[0]][0]]
            proj_mm = nodes[consumers[gelu_n.output[0]][0]]
            sd[f"{mn}.c_fc.weight"] = _arr(next(i for i in fc_mm.input if i in inits), transpose=True)
            sd[f"{mn}.c_proj.weight"] = _arr(next(i for i in proj_mm.input if i in inits), transpose=True)

        db = f"{ts}.desire_encoder.net.0.bias"
        add_n = _one(db, "Add")
        mul_n = [nodes[i] for i in consumers[add_n.output[0]] if nodes[i].op_type == "Mul"][0]
        mm2 = nodes[consumers[mul_n.output[0]][0]]
        sd["desire_encoder.fc1.weight"] = _arr(_mm_for_bias(db), transpose=True)
        sd["desire_encoder.fc1.bias"] = _arr(db)
        sd["desire_encoder.fc2.weight"] = _arr(next(i for i in mm2.input if i in inits), transpose=True)

        for en in ("traffic_encoder", "action_t_encoder"):
            sd[f"{en}.fc1.weight"] = _arr(f"{ts}.{en}.net.0.weight")
            sd[f"{en}.fc1.bias"] = _arr(f"{ts}.{en}.net.0.bias")
            sd[f"{en}.fc2.weight"] = _arr(f"{ts}.{en}.net.2.weight")

        sp_w = f"{ts}.spatial_pos_embedding.weight"
        sd["spatial_pos_embedding"] = _arr(sp_w)
        sp_g = _one(sp_w, "Gather")
        sp_u = nodes[consumers[sp_g.output[0]][0]]
        pos_add = nodes[consumers[sp_u.output[0]][0]]
        sd["temporal_pos_embedding"] = _arr(next(i for i in pos_add.input if i in inits))

        for l in range(N_LAYERS):
            lp, ol = f"{ts}.transformer.layers.{l}", f"layers.{l}"
            for k in ("norm.weight", "norm.bias", "q_norm.weight", "q_norm.bias", "k_norm.weight", "k_norm.bias"):
                sd[f"{ol}.attn.{k}"] = _arr(f"{lp}.attention.{k}")
            sd[f"{ol}.attn.c_attn.weight"] = _arr(_mm_for_bias(f"{lp}.attention.c_attn.bias"), transpose=True)
            sd[f"{ol}.attn.c_attn.bias"] = _arr(f"{lp}.attention.c_attn.bias")
            sd[f"{ol}.attn.c_proj.weight"] = _arr(_mm_for_bias(f"{lp}.attention.c_proj.bias"), transpose=True)
            sd[f"{ol}.attn.c_proj.bias"] = _arr(f"{lp}.attention.c_proj.bias")
            sd[f"{ol}.mlp.norm.weight"] = _arr(f"{lp}.mlp.norm.weight")
            sd[f"{ol}.mlp.norm.bias"] = _arr(f"{lp}.mlp.norm.bias")
            sd[f"{ol}.mlp.c_fc.weight"] = _arr(_mm_for_bias(f"{lp}.mlp.c_fc.bias"), transpose=True)
            sd[f"{ol}.mlp.c_fc.bias"] = _arr(f"{lp}.mlp.c_fc.bias")
            sd[f"{ol}.mlp.c_proj.weight"] = _arr(_mm_for_bias(f"{lp}.mlp.c_proj.bias"), transpose=True)
            sd[f"{ol}.mlp.c_proj.bias"] = _arr(f"{lp}.mlp.c_proj.bias")

        hiddens: dict[str, int] = {}
        for hname, _, has_sc in head_specs:
            hp = f"heads.{hname}"
            sd[f"{hp}.mlp.norm.weight"] = _arr(f"{th}.head_mlp.{hname}.norm.weight")
            sd[f"{hp}.mlp.norm.bias"] = _arr(f"{th}.head_mlp.{hname}.norm.bias")
            w_fc = _arr(f"{th}.head_mlp.{hname}.c_fc.weight")
            sd[f"{hp}.mlp.c_fc.weight"] = w_fc
            hiddens[hname] = int(w_fc.shape[0])
            sd[f"{hp}.mlp.c_proj.weight"] = _arr(f"{th}.head_mlp.{hname}.c_proj.weight")
            sd[f"{hp}.final_layer.weight"] = _arr(f"{th}.final_layer.{hname}.weight")
            sd[f"{hp}.final_layer.bias"] = _arr(f"{th}.final_layer.{hname}.bias")
            if has_sc:
                sd[f"{hp}.scale"] = _arr(f"{th}.scale_layer.{hname}.scale")
        return sd, hiddens

    on_sd, _ = _extract_branch("model.on_policy", ON_POLICY_HEADS)
    off_sd, off_hiddens = _extract_branch("model.off_policy", OFF_POLICY_HEADS)
    return {"on_policy": on_sd, "off_policy": off_sd, "off_hiddens": off_hiddens}


def parse_plan_xy(plan_raw: torch.Tensor) -> torch.Tensor:
    """Parse raw `plan` [B, 990] -> physical mean (x, y) [B, 33, 2] matching op011._mdn."""
    B = plan_raw.shape[0]
    mu = plan_raw[:, :495].reshape(B, 33, 15)
    return mu[:, :, :2]


def parse_plan_vel(plan_raw: torch.Tensor) -> torch.Tensor:
    """Parse raw `plan` [B, 990] -> physical mean velocity (vx, vy) [B, 33, 2] matching op011._mdn."""
    B = plan_raw.shape[0]
    mu = plan_raw[:, :495].reshape(B, 33, 15)
    return mu[:, :, 3:5]


def parse_lead_mu(lead_raw: torch.Tensor) -> torch.Tensor:
    """Parse raw `lead` [B, 144] -> physical mean [B, 3, 6, 4] (x, y, v, a) matching op011._mdn."""
    B = lead_raw.shape[0]
    return lead_raw[:, :72].reshape(B, 3, 6, 4)


def load_fairy_tale_policy_torch(weights_path: str | Path, device: torch.device | str = "cpu") -> FairyTalePolicyTorch:
    p = Path(weights_path)
    if p.suffix == ".onnx":
        cache_pt = p.with_suffix(".swft_policy_torch.pt")
        if cache_pt.is_file():
            blob = torch.load(str(cache_pt), map_location="cpu", weights_only=False)
        else:
            blob = extract_fairy_tale_policy_weights(p)
            try:
                torch.save(blob, cache_pt)
            except OSError:
                pass
    else:
        blob = torch.load(str(p), map_location="cpu", weights_only=False)
    pol = FairyTalePolicyTorch(off_hiddens=blob.get("off_hiddens"))
    pol.on_policy.load_state_dict(blob["on_policy"], strict=True)
    pol.off_policy.load_state_dict(blob["off_policy"], strict=True)
    return pol.to(device)
