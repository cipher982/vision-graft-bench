"""Gate 0A CPU invariant tests for Vision-to-Policy Homotopy (v2 spec + DeepSeek pre-flight fixes).

Verifies BEFORE any GPU job runs:
  1. Split guard excludes m0_20, dev_clean[67:], decision_v2, val, vault, AND VAL_247_SCENES,
     and FROZEN_TRAIN_49_SCENES has strictly 0 overlap with all protected splits.
  2. Unified CanonicalForeignEncoder + Streaming10HzTo5HzBuffer satisfies exact streaming
     invariance (slot 8 at tick k == slot 7 at tick k+2) and matches offline `encode_sequence_5hz`
     bit-for-bit at 5 Hz.
  3. Camera timestamp sync fails closed when wide/tele diverge > 20 ms.
  4. ZERO BatchNorm layers exist in any homotopy bridge; checkpoint save/reload is bit-identical.
  5. `blend_latent` satisfies exact endpoints (alpha=0 -> z_nat, alpha=1 -> z_pred), preserves
     norm under `slerp` and `norm_lerp`, and performs exact discrete swaps under `token_swap`/`frame_swap`.
  6. `TripwireNativeProvider` raises RuntimeError on any access.
  7. `RayCrossViewTemporalBridge` is strictly frame-causal (mutating frame 8 alters action and NEVER
     leaks into frames 0..7) and pulls nonzero gradients through frozen `on_policy` + intermediates +
     `off_policy` while leaving 100% of frozen policy weights bit-identical.
  8. `KickPulse` parses and applies deterministic curvature/accel kicks cleanly.
  9. `PolicyLoRAAdapterBridge` (Branch K) matches its base input bridge bit-for-bit at step 0.
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

from experiments.spatial_world_ft.ft_policy_torch import (
    D_MODEL,
    N_FRAMES,
    N_LAYERS,
    N_TOKENS,
    OFF_POLICY_HEADS,
    ON_POLICY_HEADS,
    FairyTaleBranchTorch,
)
from experiments.vision_bridge_bench.canonical_encoders import (
    ENCODER_SPECS,
    CanonicalForeignEncoder,
    Streaming10HzTo5HzBuffer,
    build_view_ray_coords,
)
from experiments.vision_bridge_bench.homotopy_bridge import (
    PolicyLoRAAdapterBridge,
    TripwireNativeProvider,
    assert_no_batchnorm,
    blend_latent,
    build_homotopy_bridge,
    extract_branch_with_intermediates,
)
from experiments.vision_bridge_bench.homotopy_driver import (
    KickPulse,
    check_camera_timestamp_sync,
    sample_5hz_window_from_10hz,
)
from experiments.vision_bridge_bench.split_guard import (
    FROZEN_TRAIN_49_SCENES,
    TOP15_CANDIDATE_SCENES,
    VAL_247_SCENES,
    assert_clean_training_scenes,
    load_protected_splits,
    write_frozen_train_manifest,
)


def _make_on_policy() -> FairyTaleBranchTorch:
    torch.manual_seed(0)
    m = FairyTaleBranchTorch(ON_POLICY_HEADS).eval()
    for p in m.parameters():
        p.requires_grad = False
    return m


def _make_off_policy() -> FairyTaleBranchTorch:
    torch.manual_seed(1)
    m = FairyTaleBranchTorch(OFF_POLICY_HEADS).eval()
    for p in m.parameters():
        p.requires_grad = False
    return m


def test_split_guard_strict_disjointness_and_manifest() -> None:
    protected = load_protected_splits()
    assert len(protected["m0_20"]) == 20
    assert len(protected["dev_60_rem"]) == 40
    assert len(protected["dev_sel"]) == 20
    assert len(protected["decision_v2"]) == 345
    assert len(protected["val"]) == 147
    assert len(protected["vault"]) == 147
    assert len(protected["val_247"]) == 36

    # Frozen 49 and top-15 candidates must pass cleanly
    clean49 = assert_clean_training_scenes(FROZEN_TRAIN_49_SCENES, label="test_49")
    assert len(clean49) == 49
    assert len(assert_clean_training_scenes(TOP15_CANDIDATE_SCENES, label="test_top15")) == 15

    # Every protected split must trigger fail-closed RuntimeError
    for name, sset in protected.items():
        sample = next(iter(sset))
        with pytest.raises(RuntimeError, match="SPLIT GUARD FAIL"):
            assert_clean_training_scenes([FROZEN_TRAIN_49_SCENES[0], sample], label=f"leak_{name}")

    with pytest.raises(RuntimeError, match="SPLIT GUARD FAIL"):
        assert_clean_training_scenes([], label="empty")

    with tempfile.TemporaryDirectory() as td:
        manifest = write_frozen_train_manifest(Path(td) / "manifest.json")
        assert manifest["n_train_49"] == 49
        assert len(str(manifest["train_49_sha256"])) == 64


def test_unified_encoder_streaming_invariance_and_offline_parity() -> None:
    rng = np.random.default_rng(42)
    # 20 frames at 10 Hz -> 10 frames at 5 Hz (even indices 0,2,4,...,18)
    wide_10hz = [rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8) for _ in range(20)]
    tele_10hz = [rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8) for _ in range(20)]

    for spec_name in ("vjepa2_wt_unpooled_4f", "vjepa2_wt_unpooled_1f", "dinov3_wt_unpooled_2f"):
        enc = CanonicalForeignEncoder(spec_name, device="cpu", dummy_for_tests=True)
        offline_5hz = enc.encode_sequence_5hz(wide_10hz[0::2], tele_10hz[0::2])  # [10, N_ext, D]

        buf = Streaming10HzTo5HzBuffer(enc, cadence="single_phase", n_frames=N_FRAMES)
        windows = []
        for t in range(20):
            w = buf.push_10hz(wide_10hz[t], tele_10hz[t])
            windows.append(w.copy())

        # Single-phase 5 Hz MUST invoke backbone only 10 times for 20 ticks (zero 50% waste!)
        assert buf.encode_calls == 10, f"Expected 10 encode calls, got {buf.encode_calls}"
        # Warmup slot 0 at tick 0 MUST be ZERO-padded (matching native ONNX warmup=zero!)
        assert np.all(windows[0][0] == 0.0) and np.all(windows[0][7] == 0.0), f"Warmup zero-pad broken on {spec_name}"

        # Streaming invariance: token in slot 8 at even tick 2*k MUST equal slot 7 at tick 2*(k+1)
        for k in range(1, 9):
            slot8_now = windows[2 * k][8]
            slot7_next = windows[2 * (k + 1)][7]
            assert np.allclose(slot8_now, slot7_next, atol=0.0), f"Streaming invariance broken on {spec_name} at k={k}"
            # Exact bit-parity with offline `encode_sequence_5hz`!
            assert np.allclose(slot8_now, offline_5hz[k], atol=1e-6), f"Online/offline drift on {spec_name} at k={k}"


def test_camera_timestamp_sync_fail_closed() -> None:
    check_camera_timestamp_sync(1_000_000, 1_000_000)
    check_camera_timestamp_sync(1_000_000, 1_015_000)
    with pytest.raises(RuntimeError, match="CAMERA SYNC VIOLATION"):
        check_camera_timestamp_sync(1_000_000, 1_050_000)


def test_blend_latent_endpoints_and_norm_preservation() -> None:
    torch.manual_seed(7)
    z0 = torch.randn(2, N_FRAMES, N_TOKENS, D_MODEL)
    z1 = torch.randn(2, N_FRAMES, N_TOKENS, D_MODEL) * 1.3

    for mode in ("lerp", "norm_lerp", "slerp", "token_swap", "frame_swap"):
        assert torch.equal(blend_latent(z0, z1, 0.0, mode=mode), z0)
        assert torch.equal(blend_latent(z0, z1, 1.0, mode=mode), z1)

    # Orthogonal equal-norm vectors: lerp shrinks by 1/sqrt(2), slerp & norm_lerp preserve norm!
    u0 = torch.zeros(1, N_FRAMES, N_TOKENS, D_MODEL)
    u1 = torch.zeros(1, N_FRAMES, N_TOKENS, D_MODEL)
    u0[..., 0] = 3.0
    u1[..., 1] = 3.0
    lerp_mid = blend_latent(u0, u1, 0.5, mode="lerp").norm(dim=-1).mean().item()
    slerp_mid = blend_latent(u0, u1, 0.5, mode="slerp").norm(dim=-1).mean().item()
    nlerp_mid = blend_latent(u0, u1, 0.5, mode="norm_lerp").norm(dim=-1).mean().item()
    assert abs(lerp_mid - 3.0 / (2.0**0.5)) < 1e-4
    assert abs(slerp_mid - 3.0) < 1e-4
    assert abs(nlerp_mid - 3.0) < 1e-4

    # Discrete token swap replaces exact fraction k/32
    sw = blend_latent(u0, u1, 0.5, mode="token_swap")
    n_from_u1 = int((sw[0, 0, :, 1] > 1.0).sum().item())
    assert n_from_u1 == 16


def test_tripwire_native_provider_fails_closed() -> None:
    tp = TripwireNativeProvider()
    with pytest.raises(RuntimeError, match="TRIPWIRE VIOLATION"):
        _ = tp.session
    with pytest.raises(RuntimeError, match="TRIPWIRE VIOLATION"):
        tp({"new_img": None})


def test_bridges_no_batchnorm_and_bit_exact_checkpoint_reload() -> None:
    ray_coords = build_view_ray_coords(ENCODER_SPECS["vjepa2_wt_4x8_4f"])
    ext = torch.randn(1, N_FRAMES, ray_coords.shape[0], 1024)

    for arch in ("ray_xattn_20m", "ray_xattn_6m", "ray_xattn_1.5m", "linear_ray"):
        m = build_homotopy_bridge(arch, 1024, ray_coords).eval()
        assert getattr(m, "replaces_native", False) is True
        assert_no_batchnorm(m)
        with torch.no_grad():
            y1 = m.map_features(ext)
        assert y1.shape == (1, N_FRAMES, N_TOKENS, D_MODEL)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / f"{arch}.pt"
            torch.save(m.state_dict(), p)
            m2 = build_homotopy_bridge(arch, 1024, ray_coords).eval()
            m2.load_state_dict(torch.load(p, map_location="cpu", weights_only=True), strict=True)
            with torch.no_grad():
                y2 = m2.map_features(ext)
        assert torch.equal(y1, y2), f"Reload mismatch for {arch}"


def test_frame_causality_and_frozen_intermediates_grad_flow() -> None:
    on_pol = _make_on_policy()
    off_pol = _make_off_policy()
    ray_coords = build_view_ray_coords(ENCODER_SPECS["vjepa2_wt_4x8_4f"])
    bridge = build_homotopy_bridge("ray_xattn_1.5m", 1024, ray_coords).eval()

    # 1. Strict frame causality: mutating frame 8 MUST NOT affect mapped frames 0..7!
    torch.manual_seed(3)
    ext_a = torch.randn(1, N_FRAMES, ray_coords.shape[0], 1024)
    ext_b = ext_a.clone()
    ext_b[:, 8, :, :] = torch.randn_like(ext_b[:, 8, :, :]) * 4.0
    with torch.no_grad():
        za = bridge.map_features(ext_a)
        zb = bridge.map_features(ext_b)
    early_diff = float((za[:, :8] - zb[:, :8]).abs().max().item())
    last_diff = float((za[:, 8] - zb[:, 8]).abs().max().item())
    assert early_diff < 1e-5, f"Future frame 8 leaked into frames 0..7: {early_diff}"
    assert last_diff > 1e-3, f"Frame 8 mutation had no effect: {last_diff}"

    # 2. Intermediate extraction matches `branch.forward(...)` bit-exact + nonzero grad flow + 0 frozen mutation!
    bridge.train()
    snap_on = {k: v.detach().clone() for k, v in on_pol.state_dict().items()}
    snap_off = {k: v.detach().clone() for k, v in off_pol.state_dict().items()}

    z_ref = torch.randn(1, N_FRAMES, N_TOKENS, D_MODEL)
    with torch.no_grad():
        ref_std = on_pol(z_ref)
        ref_int = extract_branch_with_intermediates(on_pol, z_ref)
    assert torch.allclose(ref_std["action"], ref_int["action"], atol=1e-6)
    assert len(ref_int["layer_outs"]) == N_LAYERS

    opt = torch.optim.AdamW(bridge.parameters(), lr=1e-3)
    ext_req = ext_a.clone().requires_grad_(True)
    z_pred = bridge.map_features(ext_req)
    out_on = extract_branch_with_intermediates(on_pol, z_pred)
    out_off = off_pol(z_pred)
    loss = (
        out_on["action"].pow(2).mean()
        + sum(h.pow(2).mean() for h in out_on["layer_outs"])
        + out_off["plan"].pow(2).mean()
    )
    opt.zero_grad()
    loss.backward()
    assert ext_req.grad is not None and float(ext_req.grad.abs().max().item()) > 1e-6
    opt.step()

    for k, v in on_pol.state_dict().items():
        assert torch.equal(v, snap_on[k]), f"Frozen on_policy mutated: {k}"
    for k, v in off_pol.state_dict().items():
        assert torch.equal(v, snap_off[k]), f"Frozen off_policy mutated: {k}"


def test_kick_pulse_and_warmup_and_branch_k_zero_init() -> None:
    k = KickPulse.parse("t0=20,dur=8,dk=0.015,da=-0.5")
    assert not k.active_at(19)
    assert k.active_at(20)
    assert k.active_at(27)
    assert not k.active_at(28)
    a, curv, on = k.apply(22, 0.2, 0.005)
    assert on and abs(a - (-0.3)) < 1e-6 and abs(curv - 0.020) < 1e-6

    # Warmup zero vs repeat padding
    hist = [np.ones((2, 4), dtype=np.float32) * (i + 1) for i in range(3)]
    w_zero = sample_5hz_window_from_10hz(hist, n_frames=4, warmup_mode="zero")
    assert np.all(w_zero[0] == 0.0) and np.all(w_zero[2] == 1.0) and np.all(w_zero[3] == 3.0)

    # Branch K PolicyLoRAAdapterBridge matches base input bridge bit-exact at step 0!
    on_pol = _make_on_policy()
    rc = build_view_ray_coords(ENCODER_SPECS["vjepa2_wt_4x8_4f"])
    in_b = build_homotopy_bridge("ray_xattn_1.5m", 1024, rc).eval()
    lora_b = PolicyLoRAAdapterBridge(on_pol, in_b, rank=8).eval()
    assert_no_batchnorm(lora_b)
    ext = torch.randn(1, N_FRAMES, rc.shape[0], 1024)
    with torch.no_grad():
        ref_a = on_pol(in_b.map_features(ext))["action"]
        lora_a = lora_b(ext)["action"]
    assert float((ref_a - lora_a).abs().max().item()) < 1e-5


def test_qa1_canonical_split_phase_parity_and_budget_guards() -> None:
    from experiments.vision_bridge_bench.homotopy_driver import sample_5hz_window_from_5hz
    from experiments.vision_bridge_bench.split_guard import (
        FROZEN_TRAIN_49_SCENES,
        HARD_5_SCENES,
        INTERNAL_VAL_5_SCENES,
        TRAIN_44_SCENES,
        assert_frozen_pool_49,
        assert_train_44_subset,
    )
    from experiments.vision_bridge_bench.train_homotopy_colab import _build_windows_from_records

    # 1. Canonical 44/5 manifest invariants (QA-1 #3, #6, #8)
    assert len(INTERNAL_VAL_5_SCENES) == 5
    assert len(TRAIN_44_SCENES) == 44
    assert set(INTERNAL_VAL_5_SCENES).isdisjoint(set(HARD_5_SCENES))
    assert set(INTERNAL_VAL_5_SCENES).isdisjoint(set(TRAIN_44_SCENES))
    assert (set(INTERNAL_VAL_5_SCENES) | set(TRAIN_44_SCENES)) == set(FROZEN_TRAIN_49_SCENES)
    assert_frozen_pool_49(FROZEN_TRAIN_49_SCENES, exact=True)
    assert_train_44_subset(TRAIN_44_SCENES, exact=True)
    with pytest.raises(RuntimeError, match="INTERNAL_VAL_5"):
        assert_train_44_subset(list(TRAIN_44_SCENES[:5]) + [INTERNAL_VAL_5_SCENES[0]])

    # 2. Exact 5 Hz single-phase parity between native_hist_5hz and Streaming10HzTo5HzBuffer (QA-1 #5)
    nat_5hz = []
    for t10 in range(24):
        if t10 % 2 == 0:
            nat_5hz.append(np.full((2, 4), float(t10), dtype=np.float32))
        win = sample_5hz_window_from_5hz(nat_5hz, n_frames=9, warmup_mode="zero")
        expected_last = float(t10 - (t10 % 2))
        assert float(win[-1, 0, 0]) == expected_last
        if t10 < 16:
            assert float(win[0, 0, 0]) == 0.0

    # 3. Alternating scene-deterministic kick signs (QA-1 #4)
    ka = KickPulse.parse("t0=42,dur=6,dlat=0.8,alt_sign=1")
    signs = [ka.sign_for_scene(s) for s in TRAIN_44_SCENES]
    assert sum(1 for x in signs if x > 0) >= 15 and sum(1 for x in signs if x < 0) >= 15

    # 4. Positive M cap guard & failure on 0 or insufficient windows (QA-1 #2)
    dummy_rec = [
        {
            "scene_id": TRAIN_44_SCENES[0],
            "tag": "t",
            "ext_5hz": torch.randn(15, 4, 8),
            "z_nat_5hz": torch.randn(15, 32, 16),
            "onnx_act_5hz": torch.randn(15, 2),
        }
    ]
    with pytest.raises(RuntimeError, match="max_windows=0"):
        _build_windows_from_records(dummy_rec, max_windows=0)
    with pytest.raises(RuntimeError, match="Insufficient windows"):
        _build_windows_from_records(dummy_rec, max_windows=20)
    ds10 = _build_windows_from_records(dummy_rec, max_windows=10, seed=42)
    assert ds10["n_used"] == 10 and ds10["n_raw"] == 15


def test_wild_novel_bridges_causality_zero_init_and_exam_guard() -> None:
    import subprocess
    from experiments.vision_bridge_bench.homotopy_bridge import FlowManifoldBridge, ResidualDynamicsBridge

    rc = build_view_ray_coords(ENCODER_SPECS["vjepa2_wt_4x8_4f"])
    torch.manual_seed(11)
    ext_a = torch.randn(1, N_FRAMES, rc.shape[0], 1024)
    ext_b = ext_a.clone()
    ext_b[:, 8, :, :] = torch.randn_like(ext_b[:, 8, :, :]) * 3.0

    # 1. FlowManifoldBridge: zero-init step-0 parity with .base + strict frame causality + finite ODE
    fm = build_homotopy_bridge("flow_manifold_6m", 1024, rc).eval()
    assert isinstance(fm, FlowManifoldBridge)
    assert getattr(fm, "replaces_native", False) is True
    assert_no_batchnorm(fm)
    with torch.no_grad():
        z_base = fm.base.map_features(ext_a)
        z_ode0 = fm.map_features(ext_a, n_steps=4, sigma=0.0)
        z_ode_stoch = fm.map_features(ext_a, n_steps=4, sigma=0.25)
        z_ode_b = fm.map_features(ext_b, n_steps=4, sigma=0.0)
    assert float((z_base - z_ode0).abs().max().item()) < 1e-5, "FlowManifoldBridge step-0 parity failed"
    assert torch.isfinite(z_ode_stoch).all()
    assert float((z_ode0[:, :8] - z_ode_b[:, :8]).abs().max().item()) < 1e-5, "FlowManifoldBridge leaked future frame!"
    assert float((z_ode0[:, 8] - z_ode_b[:, 8]).abs().max().item()) > 1e-3

    # 2. ResidualDynamicsBridge: zero-init step-0 parity with .anchor + strict frame causality + delta sensitivity
    rd = build_homotopy_bridge("res_dyn_6m", 1024, rc).eval()
    assert isinstance(rd, ResidualDynamicsBridge)
    assert getattr(rd, "replaces_native", False) is True
    assert_no_batchnorm(rd)
    with torch.no_grad():
        z_anc = rd.anchor.map_features(ext_a)
        z_rd0 = rd.map_features(ext_a)
        z_rdb = rd.map_features(ext_b)
    assert float((z_anc - z_rd0).abs().max().item()) < 1e-5, "ResidualDynamicsBridge step-0 parity failed"
    assert float((z_rd0[:, :8] - z_rdb[:, :8]).abs().max().item()) < 1e-5, "ResidualDynamicsBridge leaked future frame!"
    assert float((z_rd0[:, 8] - z_rdb[:, 8]).abs().max().item()) > 1e-3

    # 3. Fixed run_homotopy_alpasim.sh exam guard MUST fail closed on ALL protected splits (val, vault, dev_sel, decision_v2)
    import os
    protected = load_protected_splits()
    runner_sh = Path(__file__).resolve().parents[1] / "run_homotopy_alpasim.sh"
    standalone_root = Path(__file__).resolve().parents[3]
    env = dict(
        os.environ,
        HOMOTOPY_CODE_ROOT=str(standalone_root),
        G55_ALPASIM_DIR=str(standalone_root / "manifests"),
    )
    for split_name in ("val", "vault", "dev_sel", "decision_v2"):
        sample_sid = next(iter(protected[split_name]))
        proc = subprocess.run(
            ["bash", str(runner_sh), "0", f"pytest_guard_{split_name}", sample_sid, "stock_onnx"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert proc.returncode != 0, f"Exam guard failed to block {split_name} scene {sample_sid}!"
        assert "REFUSED: run_homotopy_alpasim.sh forbids protected split" in (proc.stdout + proc.stderr), (
            f"Expected exam guard refusal for {split_name}, got: {(proc.stdout + proc.stderr)[-300:]}"
        )

    # 4. SpringbokPointPolicyTorch geometric loss: exact shape, nonzero grad to z_tokens, zero frozen mutation
    from experiments.vision_bridge_bench.point_policy_torch import SpringbokPointPolicyTorch, compute_point_policy_loss

    pp = SpringbokPointPolicyTorch().eval()
    for p in pp.parameters():
        p.requires_grad = False
    snap_pp = {k: v.detach().clone() for k, v in pp.state_dict().items()}
    z_p = torch.randn(2, N_FRAMES, N_TOKENS, D_MODEL, requires_grad=True)
    z_t = torch.randn(2, N_FRAMES, N_TOKENS, D_MODEL)
    with torch.no_grad():
        out_t = pp(z_t)
    out_p = pp(z_p)
    assert out_p["lane_lines"].shape == (2, N_FRAMES, 528)
    assert out_p["road_edges"].shape == (2, N_FRAMES, 264)
    assert out_p["pose"].shape == (2, N_FRAMES, 12)
    loss_pp = compute_point_policy_loss(out_p, out_t)
    assert torch.isfinite(loss_pp)
    loss_pp.backward()
    assert z_p.grad is not None and float(z_p.grad.abs().max().item()) > 1e-6
    for k, v in pp.state_dict().items():
        assert torch.equal(v, snap_pp[k]), f"Frozen point_policy mutated: {k}"

    # 5. RigFthetaCanonicalizer exact identity + yaw/pitch sign physics verification!
    from experiments.vision_bridge_bench.rig_canon import build_ftheta_canon_maps, rot_rig_target

    poly = np.array([0.0, 950.0, 0.0, -15.0], dtype=np.float64)
    lin = np.eye(2, dtype=np.float64)
    H, W = 108, 192
    pp_act = np.array([0.5 * W, 0.7 * H], dtype=np.float64)
    R_act = rot_rig_target(1.25, -0.60, 0.0)
    # Verify rot_rig_target optical axis sign: +yaw -> +y_rig (left), +pitch -> +z_rig (up)
    fwd = R_act @ np.array([0.0, 0.0, 1.0])
    assert abs(np.degrees(np.arctan2(fwd[1], fwd[0])) - 1.25) < 1e-6
    assert abs(np.degrees(np.arcsin(fwd[2])) - (-0.60)) < 1e-6
    # Identity round-trip: target == actual -> map == pixel grid (< 1e-2 px)
    mx, my, frac = build_ftheta_canon_maps(
        R_act, poly * 0.1, lin, pp_act, 1.4, (H, W),
        target_yaw_deg=1.25, target_pitch_deg=-0.60, target_cx_norm=0.5, target_cy_norm=0.7,
    )
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    assert float(np.max(np.abs(mx - uu))) < 1e-2 and float(np.max(np.abs(my - vv))) < 1e-2
    assert frac > 0.95
    # Physics sign check: camera pointed +2 deg LEFT -> straight-ahead road is at u > cx -> canon center samples u > cx!
    R_left = rot_rig_target(+2.0, 0.0, 0.0)
    mx2, my2, _ = build_ftheta_canon_maps(
        R_left, poly * 0.1, lin, np.array([0.5 * W, 0.5 * H]), 1.4, (H, W),
        target_yaw_deg=0.0, target_pitch_deg=0.0, target_cx_norm=0.5, target_cy_norm=0.5,
    )
    assert mx2[H // 2, W // 2] > 0.5 * W + 1.0, f"Yaw sign inverted! center sampled x={mx2[H // 2, W // 2]} vs cx={0.5 * W}"
    # Pitch sign check: camera tilted +2 deg UP -> level horizon is BELOW center (v > cy) -> canon center samples v > cy!
    R_up = rot_rig_target(0.0, +2.0, 0.0)
    mx3, my3, _ = build_ftheta_canon_maps(
        R_up, poly * 0.1, lin, np.array([0.5 * W, 0.5 * H]), 1.4, (H, W),
        target_yaw_deg=0.0, target_pitch_deg=0.0, target_cx_norm=0.5, target_cy_norm=0.5,
    )
    assert my3[H // 2, W // 2] > 0.5 * H + 1.0, f"Pitch sign inverted! center sampled y={my3[H // 2, W // 2]} vs cy={0.5 * H}"


def test_gate2_exact_962_manifest_filter_and_warmstart_parity() -> None:
    from experiments.vision_bridge_bench.split_guard import (
        INTERNAL_VAL_5_SCENES,
        load_all_forbidden_training_ids,
        scene_list_sha256,
    )
    from experiments.vision_bridge_bench.train_scaled_bridge import filter_records_by_scene_manifest

    standalone_root = Path(__file__).resolve().parents[3]
    manifest_p = standalone_root / "manifests" / "mv962_train_scenes.txt"
    expected_sha = "d0bdf152477a302a92a5abeee6cf92e1400787d13582baf6c71ff64e714b1a18"
    assert manifest_p.is_file(), f"Missing canonical manifest: {manifest_p}"
    sids = sorted({x.strip() for x in manifest_p.read_text(encoding="utf-8").splitlines() if x.strip()})
    assert len(sids) == 962
    assert scene_list_sha256(sids) == expected_sha

    # Verify zero UUID overlap with all 7 protected splits + INTERNAL_VAL_5
    forb_uuids = {
        s.removeprefix("clipgt-").removeprefix("pai-")
        for s in (set(load_all_forbidden_training_ids()) | set(INTERNAL_VAL_5_SCENES))
    }
    tr_uuids = {s.removeprefix("clipgt-").removeprefix("pai-") for s in sids}
    assert len(tr_uuids) == 962
    assert tr_uuids.isdisjoint(forb_uuids), f"UUID overlap: {sorted(tr_uuids & forb_uuids)[:5]}"

    # Filter helper must keep exact 962, drop extras, and fail closed on missing scenes or bad SHA
    recs = [{"scene_id": s, "i": i} for i, s in enumerate(sids)] + [{"scene_id": "pai-extra-drop-me", "i": -1}]
    kept, got_sha = filter_records_by_scene_manifest(recs, manifest_p, expected_sha256=expected_sha)
    assert len(kept) == 962 and got_sha == expected_sha
    assert all(r["scene_id"] != "pai-extra-drop-me" for r in kept)

    with pytest.raises(RuntimeError, match="missing 1/962"):
        filter_records_by_scene_manifest(recs[1:], manifest_p, expected_sha256=expected_sha)
    with pytest.raises(RuntimeError, match="SHA mismatch"):
        filter_records_by_scene_manifest(recs, manifest_p, expected_sha256="0" * 64)

    # Exact step-0 warm-start parity for ray_xattn_6m continuation (Control B invariant)
    rc = build_view_ray_coords(ENCODER_SPECS["vjepa2_wt_4x8_4f"])
    torch.manual_seed(7)
    parent = build_homotopy_bridge("ray_xattn_6m", 1024, rc).eval()
    child = build_homotopy_bridge("ray_xattn_6m", 1024, rc).eval()
    child.load_state_dict(parent.state_dict(), strict=True)
    x = torch.randn(2, N_FRAMES, rc.shape[0], 1024)
    with torch.no_grad():
        diff = float((parent.map_features(x) - child.map_features(x)).abs().max().item())
    assert diff == 0.0, f"Warm-start exact parity failed: max_diff={diff}"


def test_gate3_blocker_regressions_short_record_deranged_uuid_and_rollout_match() -> None:
    import json as _json
    from experiments.vision_bridge_bench.homotopy_driver import canonical_scene_uuid, select_disjoint_donor
    from experiments.vision_bridge_bench.train_scaled_bridge import _index_scene_records
    from scripts.aggregate_results import load_arm_rollouts

    # Blocker 1 regression: _index_scene_records drops T5 < 10 -> indexed count != raw count must be caught
    short_rec = {
        "scene_id": "pai-short-scene",
        "ext_5hz": torch.zeros(5, 4, 8),
        "z_nat_5hz": torch.zeros(5, 32, 16),
        "onnx_act_5hz": torch.zeros(5, 2),
    }
    good_rec = {
        "scene_id": "pai-good-scene",
        "ext_5hz": torch.zeros(12, 4, 8),
        "z_nat_5hz": torch.zeros(12, 32, 16),
        "onnx_act_5hz": torch.zeros(12, 2),
    }
    st = _index_scene_records([short_rec, good_rec])
    assert set(st["scene_ids"]) == {"pai-good-scene"}
    assert set(["pai-short-scene", "pai-good-scene"]) - set(st["scene_ids"]) == {"pai-short-scene"}

    # Blocker 2 regression: deranged donor exclusion MUST compare canonical UUID across clipgt-/pai- prefixes
    assert canonical_scene_uuid("clipgt-abc-123") == "abc-123"
    assert canonical_scene_uuid("pai-abc-123") == "abc-123"
    with pytest.raises(ValueError):
        canonical_scene_uuid("")
    with pytest.raises(ValueError):
        canonical_scene_uuid("clipgt-")
    # Only donor has same physical UUID with different prefix -> must FAIL CLOSED
    with pytest.raises(RuntimeError, match="No disjoint donor"):
        select_disjoint_donor("clipgt-abc-123", [("pai-abc-123", np.zeros((2, 2)))])
    # Mixed prefixes with 1 valid disjoint donor -> must pick only the disjoint one
    d_sid, _ = select_disjoint_donor(
        "clipgt-abc-123",
        [("pai-abc-123", np.zeros((2, 2))), ("clipgt-xyz-999", np.ones((2, 2)))],
    )
    assert d_sid == "clipgt-xyz-999"

    # Blocker 3 regression: aggregate_results must reject wrong-scene summary even if count matches
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "run_meta.json").write_text(_json.dumps({"scenes": ["clipgt-a", "clipgt-b"]}))
        (d / "results-summary.json").write_text(
            _json.dumps({"rollouts": [{"clipgt_id": "clipgt-a", "score": 1.0}, {"clipgt_id": "clipgt-WRONG", "score": 1.0}]})
        )
        with pytest.raises(RuntimeError, match="Rollout/run_meta scene mismatch"):
            load_arm_rollouts([d])
        # Also reject mismatch against expected_scenes even when run_meta matches the wrong scenes
        (d / "run_meta.json").write_text(_json.dumps({"scenes": ["clipgt-a", "clipgt-WRONG"]}))
        with pytest.raises(RuntimeError, match="Arm scenes mismatch expected split"):
            load_arm_rollouts([d], expected_scenes={"clipgt-a", "clipgt-b"})

    # Gate 3 Round-2 Blocker 1 regression: independent CPU sampling generator is unaffected by PointPolicy init
    from experiments.vision_bridge_bench.point_policy_torch import SpringbokPointPolicyTorch

    torch.manual_seed(42)
    g1 = torch.Generator(device="cpu").manual_seed(42)
    draws_without_pp = [torch.randint(0, 97140, (48,), generator=g1).tolist() for _ in range(5)]

    torch.manual_seed(42)
    _ = SpringbokPointPolicyTorch()  # advances global CPU RNG
    g2 = torch.Generator(device="cpu").manual_seed(42)
    draws_with_pp = [torch.randint(0, 97140, (48,), generator=g2).tolist() for _ in range(5)]
    assert draws_without_pp == draws_with_pp, "Auxiliary PointPolicy init perturbed dedicated sampling RNG!"

    # Gate 3 Round-3 Blocker regression: failed rerun must invalidate stale summary & never publish run_meta.json early
    import os
    import subprocess

    runner_sh = Path(__file__).resolve().parents[1] / "run_homotopy_alpasim.sh"
    standalone_root = Path(__file__).resolve().parents[3]
    sample_dev = next(iter(load_protected_splits()["m0_20"]))
    with tempfile.TemporaryDirectory() as td:
        out_root = Path(td) / "runs"
        run_dir = out_root / "stale_test"
        (run_dir / "sim" / "aggregate").mkdir(parents=True)
        (run_dir / "sim" / "aggregate" / "results-summary.json").write_text(
            _json.dumps({"rollouts": [{"clipgt_id": sample_dev, "score": 0.99}]})
        )
        (run_dir / "run_meta.json").write_text(_json.dumps({"ckpt_sha256": "old_ckpt", "scenes": [sample_dev]}))
        env = dict(
            os.environ,
            HOMOTOPY_CODE_ROOT=str(standalone_root),
            HOMOTOPY_OUT_ROOT=str(out_root),
            G55_ALPASIM_DIR=str(standalone_root / "manifests"),
        )
        # First invocation with mismatched meta fails when sourcing missing /data/alpasim/env.sh on <WORKSTATION>,
        # AFTER invalidating stale files.
        p1 = subprocess.run(
            ["bash", str(runner_sh), "0", "stale_test", sample_dev, "stock_onnx"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert p1.returncode != 0
        assert not (run_dir / "run_meta.json").exists(), "Stale run_meta.json was not invalidated before rerun!"
        assert not (run_dir / "sim" / "aggregate" / "results-summary.json").exists(), "Stale summary survived failed rerun!"
        # Retry must NOT skip!
        p2 = subprocess.run(
            ["bash", str(runner_sh), "0", "stale_test", sample_dev, "stock_onnx"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert p2.returncode != 0 and "[SKIP]" not in (p2.stdout + p2.stderr)


def test_milestone25_replay_pp_modes_and_signflip_invariants() -> None:
    """Milestone 2.5 invariants: PointPolicy causal isolation modes, RNG isolation, streaming bridge
    consistency measurement, paired sign-flip permutation null test, and replay_dir metadata guards."""
    from experiments.vision_bridge_bench.point_policy_torch import (
        SpringbokPointPolicyTorch,
        compute_point_policy_loss,
    )
    from scripts.aggregate_results import paired_bootstrap_ci, paired_signflip_permutation

    # 1. PointPolicy loss modes cleanly isolate geometric heads vs hidden summary MSE
    torch.manual_seed(11)
    pp = SpringbokPointPolicyTorch().eval()
    for p in pp.parameters():
        p.requires_grad = False
    z_t = torch.randn(2, 4, N_TOKENS, D_MODEL)
    z_p = (z_t + 0.1 * torch.randn_like(z_t)).detach().requires_grad_(True)
    with torch.no_grad():
        out_t = pp(z_t)
    out_p = pp(z_p)

    l_full = compute_point_policy_loss(out_p, out_t, mode="full")
    l_geo = compute_point_policy_loss(out_p, out_t, mode="geo_only")
    l_sum = compute_point_policy_loss(out_p, out_t, mode="summary_only")
    assert torch.allclose(l_full, l_geo + l_sum, atol=1e-6), "full must equal geo_only + summary_only (exact additive decomposition)"
    assert l_geo.item() > 0.0 and l_sum.item() > 0.0
    # Verify summary_only produces zero gradient on geometric head outputs if detached at summary
    g_sum = torch.autograd.grad(l_sum, out_p["lane_lines"], allow_unused=True)[0]
    assert g_sum is None, "summary_only must not depend on geometric head outputs"
    g_geo_sum = torch.autograd.grad(l_geo, out_p["summary"], allow_unused=True)[0]
    assert g_geo_sum is None, "geo_only must not directly depend on summary tensor"
    with pytest.raises(ValueError, match="Unsupported point_policy loss mode"):
        compute_point_policy_loss(out_p, out_t, mode="bogus")

    # 2. random_head fork_rng leaves global CPU RNG and dedicated sampler bit-identical
    torch.manual_seed(123)
    ref_draw = torch.randn(8)
    torch.manual_seed(123)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9999)
        rp1 = SpringbokPointPolicyTorch()
    after_draw = torch.randn(8)
    assert torch.equal(ref_draw, after_draw), "fork_rng random_head init leaked into global CPU RNG!"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9999)
        rp2 = SpringbokPointPolicyTorch()
    for (k1, v1), (k2, v2) in zip(rp1.state_dict().items(), rp2.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2), f"random_head not deterministic on {k1}"

    # 3. RayCrossViewTemporalBridge consecutive-window streaming drift is finite and causal
    torch.manual_seed(5)
    ray_coords = build_view_ray_coords(ENCODER_SPECS["vjepa2_wt_4x8_4f"])
    bridge = build_homotopy_bridge("ray_xattn_1.5m", 1024, ray_coords).eval()
    seq_10 = torch.randn(1, N_FRAMES + 1, ray_coords.shape[0], 1024)
    with torch.no_grad():
        z_t0 = bridge.map_features(seq_10[:, :N_FRAMES])
        z_t1 = bridge.map_features(seq_10[:, 1 : N_FRAMES + 1])
    assert torch.isfinite(z_t0).all() and torch.isfinite(z_t1).all()
    overlap_cos = torch.nn.functional.cosine_similarity(z_t0[:, 1:], z_t1[:, :-1], dim=-1).mean().item()
    assert math.isfinite(overlap_cos)

    # 4. Paired sign-flip permutation, McNemar & aggregate_results fail-closed invariants (Round 1 #7 + Round 2 #7)
    from scripts.aggregate_results import exact_mcnemar_p, summarize_rollouts

    same = paired_signflip_permutation([0.5, 0.7, 0.2, 1.0], [0.5, 0.7, 0.2, 1.0], n_resamples=2000, seed=42)
    assert same["p_signflip_perm"] == 1.0 and same["mean_diff"] == 0.0
    strong = paired_bootstrap_ci([1.0] * 20, [0.0] * 20, n_resamples=2000, seed=42)
    assert strong["mean_diff"] == 1.0 and strong["ci95_lo"] == 1.0 and strong["p_signflip_perm"] < 1e-3
    assert "p_signflip_perm" in strong and "p_two_sided_mc" not in strong
    with pytest.raises(ValueError, match="empty"):
        paired_signflip_permutation([], [])
    with pytest.raises(ValueError, match="Unequal"):
        paired_signflip_permutation([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="Non-finite"):
        paired_signflip_permutation([1.0, float("nan")], [0.0, 0.0])
    with pytest.raises(ValueError, match="Missing or non-numeric score"):
        summarize_rollouts({"clipgt-a": {"clipgt_id": "clipgt-a", "passed": True}})
    with pytest.raises(ValueError, match="Non-finite score"):
        summarize_rollouts({"clipgt-a": {"clipgt_id": "clipgt-a", "score": float("nan"), "passed": True}})
    with pytest.raises(ValueError, match="non-boolean `passed`"):
        summarize_rollouts({"clipgt-a": {"clipgt_id": "clipgt-a", "score": 1.0}})
    with pytest.raises(ValueError, match="non-boolean `passed`"):
        summarize_rollouts({"clipgt-a": {"clipgt_id": "clipgt-a", "score": 1.0, "passed": "false"}})
    with pytest.raises(ValueError, match="empty"):
        exact_mcnemar_p([], [])
    with pytest.raises(ValueError, match="Unequal"):
        exact_mcnemar_p([1, 0], [1])
    with pytest.raises(ValueError, match="Non-binary"):
        exact_mcnemar_p([1, 2], [1, 0])
    with pytest.raises(ValueError, match="Missing safety flag"):
        summarize_rollouts({"clipgt-a": {"clipgt_id": "clipgt-a", "score": 1.0, "passed": True, "progress": 1.0}})
    with pytest.raises(ValueError, match="Non-finite `progress"):
        summarize_rollouts(
            {
                "clipgt-a": {
                    "clipgt_id": "clipgt-a",
                    "score": 1.0,
                    "passed": True,
                    "collision_at_fault": 0.0,
                    "offroad": 0.0,
                    "left_corridor_laterally": 0.0,
                    "progress": float("nan"),
                }
            }
        )
    with pytest.raises(ValueError, match="non-numeric score"):
        summarize_rollouts(
            {
                "clipgt-a": {
                    "clipgt_id": "clipgt-a",
                    "score": True,
                    "passed": True,
                    "collision_at_fault": 0.0,
                    "offroad": 0.0,
                    "left_corridor_laterally": 0.0,
                    "progress": 1.0,
                }
            }
        )
    with pytest.raises(ValueError, match="non-numeric score"):
        summarize_rollouts(
            {
                "clipgt-a": {
                    "clipgt_id": "clipgt-a",
                    "score": "1.0",
                    "passed": True,
                    "collision_at_fault": 0.0,
                    "offroad": 0.0,
                    "left_corridor_laterally": 0.0,
                    "progress": 1.0,
                }
            }
        )
    with pytest.raises(ValueError, match="Non-numeric or boolean"):
        paired_signflip_permutation([True, False], [0.0, 0.0])
    with pytest.raises(ValueError, match="non-numeric `progress`"):
        summarize_rollouts(
            {
                "clipgt-a": {
                    "clipgt_id": "clipgt-a",
                    "score": 1.0,
                    "passed": True,
                    "collision_at_fault": 0.0,
                    "offroad": 0.0,
                    "left_corridor_laterally": 0.0,
                    "progress": True,
                }
            }
        )
    with pytest.raises(ValueError, match="non-binary safety flag"):
        summarize_rollouts(
            {
                "clipgt-a": {
                    "clipgt_id": "clipgt-a",
                    "score": 1.0,
                    "passed": True,
                    "collision_at_fault": 2.0,
                    "offroad": 0.0,
                    "left_corridor_laterally": 0.0,
                    "progress": 1.0,
                }
            }
        )

    # 5. run_homotopy_alpasim.sh hashes replay/deranged/dump/onnx/slices/self_blend and cleans stale dumps (Round 3 #6-7)
    runner_txt = (Path(__file__).resolve().parents[1] / "run_homotopy_alpasim.sh").read_text(encoding="utf-8")
    for tok in (
        '"replay_dir_sha256"',
        '"deranged_dir_sha256"',
        '"dump_dir"',
        '"dump_dir_sha256"',
        '"results_summary_sha256"',
        '"self_blend_kind"',
        '"self_blend_scale"',
        '"onnx_sha256"',
        '"slices_sha256"',
        'POLICY_PT="$POLICY_PT_PATH"',
        'fp.unlink()',
        'HOMOTOPY_DUMP_DIR and HOMOTOPY_REPLAY_DIR resolve to the same physical path',
        'os.path.realpath',
        '/data/world_bottleneck/stage1_20261215/cache',
        'old_m.get("dump_dir_sha256") == cur_dump_sha',
        'old_m.get("results_summary_sha256") == cur_res_sha',
    ):
        assert tok in runner_txt, f"Missing cache-invalidation guard {tok} in run_homotopy_alpasim.sh"

    # 6. Replay loaders fail closed on wrong capture mode, cadence/timestamp mismatch, provenance, shape, NaN (Round 3 #1-2)
    from experiments.vision_bridge_bench.homotopy_driver import load_replay_ext, load_replay_z_nat

    with tempfile.TemporaryDirectory() as td:
        rdir = Path(td)
        n_ticks_nom = 20
        ts_nom = np.arange(n_ticks_nom, dtype=np.int64) * 100_000
        base_native_nom = {
            "scene_id": "clipgt-abc-123",
            "mode": "stock_torch_fp32",
            "ext_mode": "matched",
            "cadence": "single_phase",
            "dtype": "fp32",
            "warmup_mode": "zero",
            "alpha": 0.0,
            "rig_canon": "modelview",
            "use_tele": False,
            "encoder_spec": "vjepa2_wt_4x8_4f",
            "ckpt_sha256": "",
            "extra_ckpts_sha256": [],
            "policy_pt_sha256": "pol_sha_good",
            "n_ticks": n_ticks_nom,
            "replay_overrun_ticks": 0,
            "ts_wide_us": ts_nom,
            "kick": {"t0": -1, "dur": 0},
            "kick_active": np.zeros(n_ticks_nom, dtype=bool),
            "z_native_10hz": torch.zeros(n_ticks_nom, N_TOKENS, D_MODEL),
        }
        base_bridge_nom = {
            "scene_id": "clipgt-abc-123",
            "mode": "bridge_eval",
            "ext_mode": "matched",
            "cadence": "single_phase",
            "dtype": "fp32",
            "warmup_mode": "zero",
            "alpha": 1.0,
            "rig_canon": "modelview",
            "use_tele": False,
            "encoder_spec": "vjepa2_wt_4x8_4f",
            "ckpt_sha256": "ckpt_sha_good",
            "extra_ckpts_sha256": [],
            "policy_pt_sha256": "pol_sha_good",
            "n_ticks": n_ticks_nom,
            "replay_overrun_ticks": 0,
            "ts_wide_us": ts_nom,
            "kick": {"t0": -1, "dur": 0},
            "kick_active": np.zeros(n_ticks_nom, dtype=bool),
            "ext_5hz_live": torch.ones((n_ticks_nom + 1) // 2, 64, 1024),
        }
        torch.save({**base_native_nom, "scene_id": "clipgt-nat"}, rdir / "clipgt-nat.pt")
        torch.save(base_bridge_nom, rdir / "clipgt-abc-123.pt")
        assert (
            load_replay_z_nat(
                rdir,
                "clipgt-nat",
                want_policy_sha="pol_sha_good",
                want_rig_canon="modelview",
                want_use_tele=False,
                want_cadence="single_phase",
            ).shape
            == (n_ticks_nom, N_TOKENS, D_MODEL)
        )
        assert (
            load_replay_ext(
                rdir,
                "clipgt-abc-123",
                want_tokens=64,
                want_dim=1024,
                want_mode="bridge_eval",
                want_rig_canon="modelview",
                want_use_tele=False,
                want_cadence="single_phase",
                want_encoder_spec="vjepa2_wt_4x8_4f",
                want_ckpt_sha="ckpt_sha_good",
                want_policy_sha="pol_sha_good",
            ).shape
            == ((n_ticks_nom + 1) // 2, 64, 1024)
        )
        # Dual-phase capture/replay, ensemble nominal, dtype mismatch, native ckpt/rig/overrun all verified fail-closed
        torch.save({**base_bridge_nom, "scene_id": "clipgt-ensnom", "extra_ckpts_sha256": ["extra1"]}, rdir / "clipgt-ensnom.pt")
        with pytest.raises(RuntimeError, match="extra_ckpts_sha256 mismatch"):
            load_replay_ext(rdir, "clipgt-ensnom", want_tokens=64, want_dim=1024, want_cadence="single_phase", want_extra_ckpts_sha=[])
        torch.save({**base_bridge_nom, "scene_id": "clipgt-bf16", "dtype": "bf16"}, rdir / "clipgt-bf16.pt")
        with pytest.raises(RuntimeError, match="dtype mismatch"):
            load_replay_ext(rdir, "clipgt-bf16", want_tokens=64, want_dim=1024, want_cadence="single_phase", want_dtype="fp32")
        # Dual-phase (10 Hz) replay accepts exact ext_10hz_live [n_ticks, 64, 1024] and rejects single_phase / missing ext_10hz_live!
        base_dual_nom = {
            **base_bridge_nom,
            "scene_id": "clipgt-dualcad",
            "cadence": "dual_phase",
            "ext_10hz_live": torch.ones(n_ticks_nom, 64, 1024),
        }
        torch.save(base_dual_nom, rdir / "clipgt-dualcad.pt")
        assert (
            load_replay_ext(rdir, "clipgt-dualcad", want_tokens=64, want_dim=1024, want_cadence="dual_phase").shape
            == (n_ticks_nom, 64, 1024)
        )
        with pytest.raises(RuntimeError, match="cadence mismatch"):
            load_replay_ext(rdir, "clipgt-dualcad", want_tokens=64, want_dim=1024, want_cadence="single_phase")
        with pytest.raises(RuntimeError, match="cadence mismatch"):
            load_replay_ext(rdir, "clipgt-abc-123", want_tokens=64, want_dim=1024, want_cadence="dual_phase")
        no_10hz = {k: v for k, v in base_dual_nom.items() if k != "ext_10hz_live"}
        torch.save({**no_10hz, "scene_id": "clipgt-dualno10"}, rdir / "clipgt-dualno10.pt")
        with pytest.raises(RuntimeError, match="missing required ext_10hz_live"):
            load_replay_ext(rdir, "clipgt-dualno10", want_tokens=64, want_dim=1024, want_cadence="dual_phase")
        torch.save({**base_dual_nom, "scene_id": "clipgt-dualshort", "ext_10hz_live": torch.ones(n_ticks_nom - 1, 64, 1024)}, rdir / "clipgt-dualshort.pt")
        with pytest.raises(RuntimeError, match="dual_phase cadence length mismatch"):
            load_replay_ext(rdir, "clipgt-dualshort", want_tokens=64, want_dim=1024, want_cadence="dual_phase")
        torch.save({**base_native_nom, "scene_id": "clipgt-natov", "replay_overrun_ticks": 2}, rdir / "clipgt-natov.pt")
        with pytest.raises(RuntimeError, match="replay_overrun_ticks=0"):
            load_replay_z_nat(rdir, "clipgt-natov")
        # Round 8 Blocker #2: Native replay MUST reject stock_onnx nominal source (requires stock_torch_fp32 parity!)
        torch.save({**base_native_nom, "scene_id": "clipgt-natonnx", "mode": "stock_onnx"}, rdir / "clipgt-natonnx.pt")
        with pytest.raises(RuntimeError, match="stock_torch_fp32"):
            load_replay_z_nat(rdir, "clipgt-natonnx")
        torch.save({**base_native_nom, "scene_id": "clipgt-natckpt", "ckpt_sha256": "bogus"}, rdir / "clipgt-natckpt.pt")
        with pytest.raises(RuntimeError, match="empty ckpt_sha256"):
            load_replay_z_nat(rdir, "clipgt-natckpt")
        with pytest.raises(RuntimeError, match="rig_canon mismatch"):
            load_replay_z_nat(rdir, "clipgt-nat", want_rig_canon="none")
        # External replay MUST reject stock_onnx, non-matched ext_mode, and alpha < 1.0
        torch.save({**base_bridge_nom, "scene_id": "clipgt-wrongmode", "mode": "stock_onnx"}, rdir / "clipgt-wrongmode.pt")
        with pytest.raises(RuntimeError, match="capture mode mismatch"):
            load_replay_ext(rdir, "clipgt-wrongmode", want_tokens=64, want_dim=1024, want_cadence="single_phase", want_mode="bridge_eval")
        torch.save({**base_bridge_nom, "scene_id": "clipgt-wrongext", "ext_mode": "deranged"}, rdir / "clipgt-wrongext.pt")
        with pytest.raises(RuntimeError, match="ext_mode must be 'matched'"):
            load_replay_ext(rdir, "clipgt-wrongext", want_tokens=64, want_dim=1024, want_cadence="single_phase")
        torch.save({**base_bridge_nom, "scene_id": "clipgt-lowalpha", "alpha": 0.5}, rdir / "clipgt-lowalpha.pt")
        with pytest.raises(RuntimeError, match="alpha must be >= 1.0"):
            load_replay_ext(rdir, "clipgt-lowalpha", want_tokens=64, want_dim=1024, want_cadence="single_phase")
        # Cadence length mismatch and non-increasing timestamps rejected
        torch.save(
            {**base_bridge_nom, "scene_id": "clipgt-badcadence", "ext_5hz_live": torch.ones(9, 64, 1024)},
            rdir / "clipgt-badcadence.pt",
        )
        with pytest.raises(RuntimeError, match="single_phase cadence length mismatch"):
            load_replay_ext(rdir, "clipgt-badcadence", want_tokens=64, want_dim=1024, want_cadence="single_phase")
        dup_ts = ts_nom.copy()
        dup_ts[5] = dup_ts[4]
        torch.save({**base_native_nom, "scene_id": "clipgt-dupts", "ts_wide_us": dup_ts}, rdir / "clipgt-dupts.pt")
        with pytest.raises(RuntimeError, match="violates 10 Hz cadence"):
            load_replay_z_nat(rdir, "clipgt-dupts")
        # UUID spoof, missing kick, wrong ckpt_sha, wrong policy_sha, kicked source, bad shape, NaN
        torch.save({**base_native_nom, "scene_id": "clipgt-WRONG-999"}, rdir / "clipgt-spoof.pt")
        with pytest.raises(RuntimeError, match="scene_id mismatch"):
            load_replay_z_nat(rdir, "clipgt-spoof")
        no_kick = {k: v for k, v in base_native_nom.items() if k != "kick"}
        torch.save({**no_kick, "scene_id": "clipgt-nokick"}, rdir / "clipgt-nokick.pt")
        with pytest.raises(RuntimeError, match="missing required `kick`"):
            load_replay_z_nat(rdir, "clipgt-nokick")
        with pytest.raises(RuntimeError, match="ckpt_sha256 mismatch"):
            load_replay_ext(rdir, "clipgt-abc-123", want_tokens=64, want_dim=1024, want_cadence="single_phase", want_ckpt_sha="other_seed_sha")
        with pytest.raises(RuntimeError, match="policy_pt_sha256 mismatch"):
            load_replay_z_nat(rdir, "clipgt-nat", want_policy_sha="other_pol_sha")
        torch.save({**base_native_nom, "scene_id": "clipgt-kicked", "kick": {"t0": 30, "dur": 8}}, rdir / "clipgt-kicked.pt")
        with pytest.raises(RuntimeError, match="active KickPulse"):
            load_replay_z_nat(rdir, "clipgt-kicked")
        torch.save(
            {**base_native_nom, "scene_id": "clipgt-badshape", "z_native_10hz": torch.zeros(n_ticks_nom, 16, D_MODEL)},
            rdir / "clipgt-badshape.pt",
        )
        with pytest.raises(RuntimeError, match="bad shape"):
            load_replay_z_nat(rdir, "clipgt-badshape")
        nan_ext = torch.ones((n_ticks_nom + 1) // 2, 64, 1024)
        nan_ext[0, 0, 0] = float("nan")
        torch.save({**base_bridge_nom, "scene_id": "clipgt-nan", "ext_5hz_live": nan_ext}, rdir / "clipgt-nan.pt")
        with pytest.raises(RuntimeError, match="non-finite"):
            load_replay_ext(rdir, "clipgt-nan", want_tokens=64, want_dim=1024, want_cadence="single_phase")
        with pytest.raises(RuntimeError, match="rig_canon mismatch"):
            load_replay_ext(rdir, "clipgt-abc-123", want_tokens=64, want_dim=1024, want_cadence="single_phase", want_rig_canon="none")

    # 7. Kick recovery analyzer: exact lengths, NaN-proof kick/overrun, nominal+replay SHA binding,
    #    paired capture identity, and registered adjudication gate (Round 3 #3-5, #8)
    from scripts.analyze_kick_recovery import (
        _analyze_dump_pair,
        _bind_arm_run_meta,
        _compute_ratios_vs_native,
        _dir_scenes_sha256,
        _evaluate_registered_adjudication,
        _summarize_dump_metrics,
        _validate_registered_role_metas,
    )

    with tempfile.TemporaryDirectory() as td:
        kdir, ndir, rdir_meta = Path(td) / "k", Path(td) / "n", Path(td) / "run"
        kdir.mkdir()
        ndir.mkdir()
        rdir_meta.mkdir()
        T = 110
        sid = "clipgt-s"
        kick_spec_str = "t0=30,dur=8,dlat=1.5,alt_sign=1"
        kp = KickPulse.parse(kick_spec_str)
        want_sgn = kp.sign_for_scene(sid)
        ts = np.arange(T, dtype=np.int64) * 100_000
        speed = np.full(T, 10.0, dtype=np.float32)
        nom_pose = np.column_stack([np.arange(T, dtype=np.float64), np.zeros(T), np.zeros(T)])
        k_pose = nom_pose.copy()
        k_pose[38:55, 1] = want_sgn * 0.8
        k_pose[55:, 1] = want_sgn * 0.2
        from scripts.analyze_kick_recovery import _reconstruct_action_step

        nom_act = np.zeros((T, 2), dtype=np.float32)
        nom_lat = (-nom_act[:, 0]).astype(np.float32)
        nom_accel, nom_curv = _reconstruct_action_step(nom_act, speed)
        nom_accel = nom_accel.astype(np.float32)
        nom_curv = nom_curv.astype(np.float32)

        k_lat = np.zeros(T, dtype=np.float32)
        k_lat[34:50] = -want_sgn * 1.0  # ISO +left lateral accel (m/s^2) opposing kick (even-odd paired 5 Hz!)
        k_act = np.zeros((T, 2), dtype=np.float32)
        k_act[:, 0] = -k_lat  # action[:, 0] is +right lateral accel (exact inverse of policy_lat_accel)
        k_act[32:, 1] = want_sgn * 0.5  # post-kick longitudinal accel (even-aligned 5 Hz!) must NOT pollute counter-steering
        k_accel_f64, k_curv_f64 = _reconstruct_action_step(k_act, speed)
        k_accel = k_accel_f64.astype(np.float32)
        k_curv = k_curv_f64.astype(np.float32)
        ka = np.array([30 <= i < 38 for i in range(T)], dtype=bool)
        realized_cmd_k = (k_curv + np.where(ka, want_sgn * (1.5 / 100.0), 0.0)).astype(np.float32)
        common_prov = {
            "mode": "bridge_eval",
            "ext_mode": "matched",
            "alpha": 1.0,
            "cadence": "single_phase",
            "dtype": "fp32",
            "warmup_mode": "zero",
            "rig_canon": "modelview",
            "use_tele": False,
            "encoder_spec": "vjepa2_wt_4x8_4f",
            "encoder_revision": "4aa02df83918538fc21cfaf576382fa20e489a80",
            "encoder_weights_sha256": "35aeab96e8513d9cc60ee08c1642dd121c86452c926ce3599b3317896a320396",
            "ckpt_sha256": "7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409",
            "extra_ckpts_sha256": [],
            "policy_pt_sha256": "169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8",
            "code_sha256": "2" * 64,
            "openpilot_code_sha256": "6" * 64,
        }
        nom_blob = {
            **common_prov,
            "scene_id": sid,
            "n_ticks": T,
            "drive_calls": T,
            "duplicate_frame_drive_calls": 0,
            "drive_kicked_calls": 0,
            "drive_time_now_us": ts,
            "ts_ego_us": ts,
            "replay_overrun_ticks": 0,
            "ts_wide_us": ts,
            "kick": {"t0": -1, "dur": 0},
            "kick_active": np.zeros(T, dtype=bool),
            "ego_pose_xyyaw": nom_pose,
            "ego_speed": speed,
            "policy_lat_accel": nom_lat,
            "policy_accel": nom_accel,
            "cmd_accel": nom_accel,
            "policy_curvature": nom_curv,
            "cmd_curvature": nom_curv,
            "action_used": np.zeros((T, 2), dtype=np.float32),
        }
        k_blob = {
            **common_prov,
            "scene_id": sid,
            "n_ticks": T,
            "drive_calls": T,
            "duplicate_frame_drive_calls": 0,
            "drive_kicked_calls": 8,
            "drive_time_now_us": ts,
            "ts_ego_us": ts,
            "ts_wide_us": ts,
            "kick": {"t0": 30, "dur": 8, "dk": 0.0, "dlat": 1.5, "da": 0.0, "alt_sign": 1, "sign_applied": want_sgn},
            "kick_active": ka,
            "ego_pose_xyyaw": k_pose,
            "ego_speed": speed,
            "policy_lat_accel": k_lat,
            "policy_accel": k_accel,
            "cmd_accel": k_accel,
            "policy_curvature": k_curv,
            "cmd_curvature": realized_cmd_k,
            "action_used": k_act,
            "replay_overrun_ticks": 0,
        }
        torch.save(nom_blob, ndir / f"{sid}.pt")
        torch.save(k_blob, kdir / f"{sid}.pt")

        res = _analyze_dump_pair(kdir / f"{sid}.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert res["pre_kick_max_abs_dlat_accel"] == 0.0 and res["pre_kick_max_abs_dlon_accel"] == 0.0 and res["pre_kick_max_abs_dcurv"] == 0.0 and res["pre_kick_max_yaw_err_rad"] == 0.0 and res["counter_latency_ticks"] == 4
        assert res["mean_counter_lat_accel_3s"] > 0.5 and res["mean_counter_curv_3s"] > 0.004 and abs(res["lat_err_kick_end_m"] - 0.8) < 1e-6

        # Round 10 Blocker #1: duplicate-frame drive() call MUST NOT deliver a 9th kick AND analyzer rejects cadence/drive_kicked mismatch!
        torch.save({**k_blob, "duplicate_frame_drive_calls": 1}, kdir / "dup_drive.pt")
        with pytest.raises(RuntimeError, match="duplicate_frame_drive_calls"):
            _analyze_dump_pair(kdir / "dup_drive.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**k_blob, "drive_kicked_calls": 9}, kdir / "kick9.pt")
        with pytest.raises(RuntimeError, match="drive_kicked_calls"):
            _analyze_dump_pair(kdir / "kick9.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**k_blob, "drive_calls": T + 1}, kdir / "drive_extra.pt")
        with pytest.raises(RuntimeError, match="drive_calls"):
            _analyze_dump_pair(kdir / "drive_extra.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        # Direct driver-level test: calling drive() twice on same camera frame at tick 37 never delivers a 9th kick!
        import threading as _th10
        from types import SimpleNamespace as _NS10
        import experiments.vision_bridge_bench.homotopy_driver as _hd10

        drv10 = object.__new__(_hd10.HomotopyAlpaSimDriver)
        drv10.kick = kp
        sess10 = _hd10.HomotopySession(
            scene_id=sid,
            speed=10.0,
            accel=0.0,
            curvature=0.0,
            has_action=True,
            pose=_NS10(pose=_NS10(vec=_NS10(x=0.0, y=0.0, z=0.0), quat=_NS10(w=1.0, x=0.0, y=0.0, z=0.0))),
        )
        sess10.last_cmd_accel, sess10.last_cmd_curvature, sess10.last_kick_on = 0.0, want_sgn * 0.015, True
        drv10.sessions = {"u1": sess10}
        drv10.lock = _th10.Lock()
        drv10._maybe_tick = lambda _s, drive_now_us=None: False  # simulate duplicate camera frame (no tick advance)
        req10 = _NS10(session_uuid="u1", time_now_us=3_700_000)
        orig_cpb, orig_epb, orig_air = _hd10.common_pb2, _hd10.egodriver_pb2, _hd10.action_in_rig
        orig_yfq, orig_qfy = _hd10.yaw_from_quat, _hd10.quat_from_yaw
        try:
            _hd10.common_pb2 = _NS10(
                PoseAtTime=lambda timestamp_us, pose: _NS10(timestamp_us=timestamp_us, pose=pose),
                Pose=lambda vec, quat: _NS10(vec=vec, quat=quat),
                Vec3=lambda x=0.0, y=0.0, z=0.0: _NS10(x=x, y=y, z=z),
                Quat=lambda w=1.0, x=0.0, y=0.0, z=0.0: _NS10(w=w, x=x, y=y, z=z),
                Trajectory=lambda poses: _NS10(poses=poses),
            )
            _hd10.egodriver_pb2 = _NS10(DriveResponse=lambda trajectory: _NS10(trajectory=trajectory))
            _hd10.yaw_from_quat = lambda _q: 0.0
            _hd10.quat_from_yaw = lambda yaw: _NS10(w=1.0, x=0.0, y=0.0, z=float(yaw))
            _hd10.action_in_rig = lambda a, k, v, h: (
                np.array([0.0, 1.0]),
                np.array([[0.0, 0.0], [v, 0.5 * k * v * v]]),
                np.array([0.0, k * v]),
            )
            resp10 = drv10.drive(req10, None)
        finally:
            _hd10.common_pb2, _hd10.egodriver_pb2, _hd10.action_in_rig = orig_cpb, orig_epb, orig_air
            _hd10.yaw_from_quat, _hd10.quat_from_yaw = orig_yfq, orig_qfy
        assert sess10.duplicate_frame_drive_calls == 1 and sess10.drive_kicked_calls == 0
        # Output trajectory must follow un-kicked curvature=0.0 (y == 0), NOT re-deliver kick!
        assert abs(resp10.trajectory.poses[-1].pose.vec.y) < 1e-6

        # Round 14 Blocker #2: immutable egomotion snapshot across inference -> action_step -> kick -> dump -> drive()!
        drv14 = object.__new__(_hd10.HomotopyAlpaSimDriver)
        drv14.mode = "iface_zero"
        drv14.need_native = False
        drv14.use_tele = False
        drv14.rig_canon = "modelview"
        drv14.device = "cpu"
        drv14.kick = kp
        drv14.dump_dir = Path(td) / "d14"
        drv14.dump_images = False
        drv14.infer_lock = _th10.Lock()
        drv14.lock = _th10.Lock()
        sess14 = _hd10.HomotopySession(
            scene_id=sid,
            speed=10.0,
            ego_ts_us=3_000_000,
            pose=_NS10(timestamp_us=3_000_000, pose=_NS10(vec=_NS10(x=0.0, y=0.0, z=0.0), quat=_NS10(w=1.0, x=0.0, y=0.0, z=0.0))),
            latest_wide=(3_000_000, np.zeros((4, 4, 3), dtype=np.uint8), b""),
            tick_idx=30,
        )
        drv14.sessions = {"u14": sess14}
        def _mutating_policy(_z):
            # Simulate concurrent egomotion update during inference changing s.speed 10.0 -> 20.0!
            sess14.speed = 20.0
            return np.array([-0.5, 0.0], dtype=np.float32)
        drv14._run_on_policy = _mutating_policy
        orig_as = _hd10.action_step
        orig_cpb2, orig_epb2, orig_air2 = _hd10.common_pb2, _hd10.egodriver_pb2, _hd10.action_in_rig
        orig_yfq2, orig_qfy2 = _hd10.yaw_from_quat, _hd10.quat_from_yaw
        seen_drive_speeds: list[float] = []
        try:
            _hd10.action_step = lambda outs, pa, pk, v: (float(outs["action"][0, 1]), -float(outs["action"][0, 0]) / (max(1.0, v) ** 2))
            _hd10.common_pb2 = _NS10(
                PoseAtTime=lambda timestamp_us, pose: _NS10(timestamp_us=timestamp_us, pose=pose),
                Pose=lambda vec, quat: _NS10(vec=vec, quat=quat),
                Vec3=lambda x=0.0, y=0.0, z=0.0: _NS10(x=x, y=y, z=z),
                Quat=lambda w=1.0, x=0.0, y=0.0, z=0.0: _NS10(w=w, x=x, y=y, z=z),
                Trajectory=lambda poses: _NS10(poses=poses),
            )
            _hd10.egodriver_pb2 = _NS10(DriveResponse=lambda trajectory: _NS10(trajectory=trajectory))
            _hd10.yaw_from_quat = lambda _q: 0.0
            _hd10.quat_from_yaw = lambda yaw: _NS10(w=1.0, x=0.0, y=0.0, z=float(yaw))
            def _rec_air(a, k, v, h):
                seen_drive_speeds.append(float(v))
                return np.array([0.0, 1.0]), np.array([[0.0, 0.0], [v, 0.5 * k * v * v]]), np.array([0.0, k * v])
            _hd10.action_in_rig = _rec_air
            drv14.drive(_NS10(session_uuid="u14", time_now_us=3_000_000), None)
        finally:
            _hd10.action_step = orig_as
            _hd10.common_pb2, _hd10.egodriver_pb2, _hd10.action_in_rig = orig_cpb2, orig_epb2, orig_air2
            _hd10.yaw_from_quat, _hd10.quat_from_yaw = orig_yfq2, orig_qfy2
        rec14 = sess14.dump_records[-1]
        assert rec14["ego_speed"] == 10.0 and rec14["ts_ego_us"] == 3_000_000 and seen_drive_speeds == [10.0]
        assert abs(rec14["policy_curvature"] - (0.5 / 100.0)) < 1e-6
        assert abs((rec14["cmd_curvature"] - rec14["policy_curvature"]) - want_sgn * (1.5 / 100.0)) < 1e-6

        # Round 15 Blocker #2: mismatched dynamic_states count & stale egomotion timestamp FAIL CLOSED in driver AND analyzer!
        bad_ego_req = _NS10(
            session_uuid="u14",
            trajectory=_NS10(poses=[_NS10(timestamp_us=3_100_000)]),
            dynamic_states=[],  # count mismatch!
        )
        with pytest.raises(RuntimeError, match="Synchronized egomotion violation"):
            drv14.submit_egomotion_observation(bad_ego_req, None)
        sess15_stale = _hd10.HomotopySession(
            scene_id=sid,
            speed=10.0,
            ego_ts_us=2_500_000,  # 500ms stale relative to drive_now_us=3_000_000!
            pose=_NS10(timestamp_us=2_500_000),
            latest_wide=(3_000_000, np.zeros((4, 4, 3), dtype=np.uint8), b""),
        )
        with pytest.raises(RuntimeError, match="Egomotion-to-drive timestamp alignment"):
            drv14._maybe_tick(sess15_stale, drive_now_us=3_000_000)
        torch.save({**k_blob, "ts_ego_us": ts - 500_000}, kdir / "stale_ego.pt")
        with pytest.raises(RuntimeError, match="Egomotion-to-drive alignment"):
            _analyze_dump_pair(kdir / "stale_ego.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        # Round 11 Blocker #1: future camera timestamps (+500ms ahead of drive_time_now_us) FAIL CLOSED in analyzer AND driver!
        ts_fut = ts + 500_000
        torch.save({**k_blob, "ts_wide_us": ts_fut}, kdir / "cam_future.pt")
        torch.save({**nom_blob, "ts_wide_us": ts_fut}, ndir / "cam_future.pt")
        with pytest.raises(RuntimeError, match="camera-to-drive alignment"):
            _analyze_dump_pair(kdir / "cam_future.pt", ndir / "cam_future.pt", expected_scene_id=sid, expected_kick=kp)
        drv11 = object.__new__(_hd10.HomotopyAlpaSimDriver)
        drv11.use_tele = False
        sess11 = _hd10.HomotopySession(scene_id=sid, latest_wide=(4_200_000, np.zeros((4, 4, 3), dtype=np.uint8), b""))
        with pytest.raises(RuntimeError, match="Camera-to-drive timestamp alignment"):
            drv11._maybe_tick(sess11, drive_now_us=3_700_000)

        # Round 11 Blocker #2: even tiny 9e-6 signed discrepancy between policy_lat_accel and -action_used[:, 0] FAILS CLOSED!
        torch.save({**k_blob, "policy_lat_accel": (k_lat + 9e-6).astype(np.float32)}, kdir / "lat_9e6.pt")
        with pytest.raises(RuntimeError, match="disagrees with"):
            _analyze_dump_pair(kdir / "lat_9e6.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 10 Blocker #2: pre-kick yaw divergence (1.57 rad) AND 3m lateral offset AT tick 30 (kick onset) FAIL CLOSED!
        bad_yaw_pose = k_pose.copy()
        bad_yaw_pose[10, 2] = 1.57
        torch.save({**k_blob, "ego_pose_xyyaw": bad_yaw_pose}, kdir / "bad_yaw.pt")
        with pytest.raises(RuntimeError, match="Pre-kick parity violation"):
            _analyze_dump_pair(kdir / "bad_yaw.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        bad_t30_pose = k_pose.copy()
        bad_t30_pose[30, 1] = 3.0
        torch.save({**k_blob, "ego_pose_xyyaw": bad_t30_pose}, kdir / "bad_t30.pt")
        with pytest.raises(RuntimeError, match="Pre-kick parity violation"):
            _analyze_dump_pair(kdir / "bad_t30.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 9 Blocker #2: contaminated nominal control (kick injected into nominal cmd_curvature or cmd_accel) FAILS CLOSED!
        torch.save({**nom_blob, "cmd_curvature": realized_cmd_k}, ndir / "contam_nom_k.pt")
        with pytest.raises(RuntimeError, match="Contaminated nominal dump"):
            _analyze_dump_pair(kdir / f"{sid}.pt", ndir / "contam_nom_k.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**nom_blob, "cmd_accel": nom_accel + 0.5}, ndir / "contam_nom_a.pt")
        with pytest.raises(RuntimeError, match="Contaminated nominal dump"):
            _analyze_dump_pair(kdir / f"{sid}.pt", ndir / "contam_nom_a.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 9 Blocker #3: pre-kick longitudinal divergence (e.g. 3.0 m/s^2 during warmup) and pre-kick pose/speed drift FAIL CLOSED!
        bad_pre_lon = k_act.copy()
        bad_pre_lon[:30, 1] = 3.0
        bad_lon_a, bad_lon_k = _reconstruct_action_step(bad_pre_lon, speed)
        torch.save(
            {
                **k_blob,
                "action_used": bad_pre_lon,
                "policy_accel": bad_lon_a.astype(np.float32),
                "cmd_accel": bad_lon_a.astype(np.float32),
                "policy_curvature": bad_lon_k.astype(np.float32),
                "cmd_curvature": (bad_lon_k + np.where(ka, want_sgn * (1.5 / 100.0), 0.0)).astype(np.float32),
            },
            kdir / "bad_pre_lon.pt",
        )
        with pytest.raises(RuntimeError, match="Pre-kick parity violation"):
            _analyze_dump_pair(kdir / "bad_pre_lon.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        bad_pre_speed = speed.copy()
        bad_pre_speed[15] = 11.0
        bad_spd_a, bad_spd_k = _reconstruct_action_step(k_act, bad_pre_speed)
        torch.save(
            {
                **k_blob,
                "ego_speed": bad_pre_speed,
                "policy_accel": bad_spd_a.astype(np.float32),
                "cmd_accel": bad_spd_a.astype(np.float32),
                "policy_curvature": bad_spd_k.astype(np.float32),
                "cmd_curvature": (bad_spd_k + np.where(ka, want_sgn * (1.5 / np.maximum(bad_pre_speed, 4.0) ** 2), 0.0)).astype(np.float32),
            },
            kdir / "bad_pre_spd.pt",
        )
        with pytest.raises(RuntimeError, match="Pre-kick parity violation"):
            _analyze_dump_pair(kdir / "bad_pre_spd.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 9 Blocker #4: 110ms timestamp spacing (turns 3.0s window into 3.3s) FAILS CLOSED!
        ts_110 = np.arange(T, dtype=np.int64) * 110_000
        torch.save({**k_blob, "ts_wide_us": ts_110, "ts_ego_us": ts_110, "drive_time_now_us": ts_110}, kdir / "ts110.pt")
        torch.save({**nom_blob, "ts_wide_us": ts_110, "ts_ego_us": ts_110, "drive_time_now_us": ts_110}, ndir / "ts110.pt")
        with pytest.raises(RuntimeError, match="cadence"):
            _analyze_dump_pair(kdir / "ts110.pt", ndir / "ts110.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 8 Blocker #3 + Round 12 Blocker #2: physically consistent speed-change-only replay gives EXACT 0.0 primary counter-steering,
        # while replay with spurious braking (-5 m/s^2) or inconsistent curvature FAILS CLOSED!
        turn_act = np.zeros((T, 2), dtype=np.float32)
        turn_act[:, 0] = want_sgn * 0.5  # constant turn (-turn_act[:,0] = -want_sgn * 0.5)
        turn_nom_a, turn_nom_k = _reconstruct_action_step(turn_act, speed)
        speed_drop = speed.copy()
        speed_drop[34:50] = 5.0  # speed drops after kick -> curvature doubles without ANY visual feedback!
        turn_rep_a, turn_rep_k = _reconstruct_action_step(turn_act, speed_drop)
        turn_rep_cmd_k = (turn_rep_k + np.where(ka, want_sgn * (1.5 / np.maximum(speed_drop, 4.0) ** 2), 0.0)).astype(np.float32)
        torch.save(
            {
                **nom_blob,
                "action_used": turn_act,
                "policy_lat_accel": (-turn_act[:, 0]).astype(np.float32),
                "policy_accel": turn_nom_a.astype(np.float32),
                "cmd_accel": turn_nom_a.astype(np.float32),
                "policy_curvature": turn_nom_k.astype(np.float32),
                "cmd_curvature": turn_nom_k.astype(np.float32),
            },
            ndir / "turn_nom.pt",
        )
        torch.save(
            {
                **k_blob,
                "ext_mode": "replay",
                "ego_speed": speed_drop,
                "action_used": turn_act,
                "policy_lat_accel": (-turn_act[:, 0]).astype(np.float32),
                "policy_accel": turn_rep_a.astype(np.float32),
                "cmd_accel": turn_rep_a.astype(np.float32),
                "policy_curvature": turn_rep_k.astype(np.float32),
                "cmd_curvature": turn_rep_cmd_k,
            },
            kdir / "rep_speed_only.pt",
        )
        rep_res = _analyze_dump_pair(kdir / "rep_speed_only.pt", ndir / "turn_nom.pt", expected_scene_id=sid, expected_kick=kp)
        assert rep_res["mean_counter_lat_accel_3s"] == 0.0 and abs(rep_res["mean_counter_curv_3s"]) > 0.005

        # Round 12 Blocker #1: constant sign-aligned 0.005 m/s^2 pre+post bias cancels to EXACT 0.0 after baseline subtraction!
        bias_act = np.zeros((T, 2), dtype=np.float32)
        bias_act[:, 0] = want_sgn * 0.005  # -bias_act[:,0] = -want_sgn * 0.005 -> counter_lat == +0.005 everywhere!
        bias_a, bias_k = _reconstruct_action_step(bias_act, speed)
        bias_cmd_k = (bias_k + np.where(ka, want_sgn * (1.5 / 100.0), 0.0)).astype(np.float32)
        torch.save(
            {
                **k_blob,
                "action_used": bias_act,
                "policy_lat_accel": (-bias_act[:, 0]).astype(np.float32),
                "policy_accel": bias_a.astype(np.float32),
                "cmd_accel": bias_a.astype(np.float32),
                "policy_curvature": bias_k.astype(np.float32),
                "cmd_curvature": bias_cmd_k,
            },
            kdir / "const_bias.pt",
        )
        bias_res = _analyze_dump_pair(kdir / "const_bias.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert abs(bias_res["mean_counter_lat_accel_3s"]) < 1e-8

        # Round 13 Blocker #1: braking into OpenPilot low-speed hold (`v_ego <= 0.3 m/s`) disables lateral steering actuation!
        # Even if raw action_used[:, 0] changes post-kick, actuator-active counter_lat AND realized counter_curv MUST both be 0.0!
        hold_spd = speed.copy()
        hold_spd[31:] = 0.2  # <= MIN_LAT_CONTROL_SPEED (0.3 m/s) -> action_step holds prev_curvature=0.0!
        hold_act = np.zeros((T, 2), dtype=np.float32)
        hold_act[34:50, 0] = want_sgn * 1.0  # raw action attempts counter-steer while held at 0.2 m/s
        hold_a, hold_k = _reconstruct_action_step(hold_act, hold_spd)
        assert float(np.max(np.abs(hold_k))) == 0.0  # steering completely inactive during low-speed hold
        hold_cmd_k = (hold_k + np.where(ka, want_sgn * (1.5 / np.maximum(hold_spd, 4.0) ** 2), 0.0)).astype(np.float32)
        torch.save(
            {
                **k_blob,
                "ego_speed": hold_spd,
                "action_used": hold_act,
                "policy_lat_accel": (-hold_act[:, 0]).astype(np.float32),
                "policy_accel": hold_a.astype(np.float32),
                "cmd_accel": hold_a.astype(np.float32),
                "policy_curvature": hold_k.astype(np.float32),
                "cmd_curvature": hold_cmd_k,
            },
            kdir / "low_speed_hold.pt",
        )
        hold_res = _analyze_dump_pair(kdir / "low_speed_hold.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert hold_res["mean_counter_lat_accel_3s"] == 0.0 and hold_res["mean_counter_curv_3s"] == 0.0

        # Round 16 Blocker: braking to a stop while nominal subsequently turns in direction +sgn MUST earn 0.0 corrective curvature!
        # Moving ticks [31,40): kicked slows to 5 m/s and scales raw lat accel by 0.25x so curv_k == curv_n (0 moving curvature);
        # Stopped ticks [40,61): kicked stops (0.2 m/s, frozen curv_k) while nominal turns 5x harder (+0.05 rad/m).
        r16_nom_act = np.zeros((T, 2), dtype=np.float32)
        r16_nom_act[:, 0] = -want_sgn * 1.0  # -act_n[:,0] = +want_sgn * 1.0 -> curv_n = +want_sgn * 0.01
        r16_nom_act[40:, 0] = -want_sgn * 5.0  # nominal turns harder (+want_sgn * 0.05) after tick 40
        r16_nom_a, r16_nom_k = _reconstruct_action_step(r16_nom_act, speed)
        r16_k_spd = speed.copy()
        r16_k_spd[32:40] = 5.0
        r16_k_spd[40:] = 0.2  # stopped -> low-speed hold freezes curvature at +want_sgn * 0.01!
        r16_k_act = r16_nom_act.copy()
        r16_k_act[32:40, 0] = -want_sgn * 0.25  # curv_k == +want_sgn * 0.01 == curv_n while moving (even-odd paired)!
        r16_k_act[40:, 0] = 0.0
        r16_k_a, r16_k_k = _reconstruct_action_step(r16_k_act, r16_k_spd)
        r16_k_cmd_k = (r16_k_k + np.where(ka, want_sgn * (1.5 / np.maximum(r16_k_spd, 4.0) ** 2), 0.0)).astype(np.float32)
        torch.save(
            {
                **nom_blob,
                "action_used": r16_nom_act,
                "policy_lat_accel": (-r16_nom_act[:, 0]).astype(np.float32),
                "policy_accel": r16_nom_a.astype(np.float32),
                "cmd_accel": r16_nom_a.astype(np.float32),
                "policy_curvature": r16_nom_k.astype(np.float32),
                "cmd_curvature": r16_nom_k.astype(np.float32),
            },
            ndir / "r16_brake_nom.pt",
        )
        torch.save(
            {
                **k_blob,
                "ego_speed": r16_k_spd,
                "action_used": r16_k_act,
                "policy_lat_accel": (-r16_k_act[:, 0]).astype(np.float32),
                "policy_accel": r16_k_a.astype(np.float32),
                "cmd_accel": r16_k_a.astype(np.float32),
                "policy_curvature": r16_k_k.astype(np.float32),
                "cmd_curvature": r16_k_cmd_k,
            },
            kdir / "r16_brake_k.pt",
        )
        r16_res = _analyze_dump_pair(kdir / "r16_brake_k.pt", ndir / "r16_brake_nom.pt", expected_scene_id=sid, expected_kick=kp)
        assert abs(r16_res["mean_counter_curv_3s"]) < 1e-8, f"Frozen stopped curvature earned steering credit: {r16_res['mean_counter_curv_3s']}"

        # Round 17 Blocker #1: negative pre-kick curvature bias + zero post-kick curvature diff MUST NOT yield positive curvature credit!
        r17_k_act = np.zeros((T, 2), dtype=np.float32)
        r17_k_act[:30, 0] = -want_sgn * 0.006  # even-odd paired negative pre-kick counter_curv = -0.00006/m, zero post-kick!
        r17_k_a, r17_k_k = _reconstruct_action_step(r17_k_act, speed)
        r17_k_cmd_k = (r17_k_k + np.where(ka, want_sgn * (1.5 / 100.0), 0.0)).astype(np.float32)
        torch.save(
            {
                **k_blob,
                "action_used": r17_k_act,
                "policy_lat_accel": (-r17_k_act[:, 0]).astype(np.float32),
                "policy_accel": r17_k_a.astype(np.float32),
                "cmd_accel": r17_k_a.astype(np.float32),
                "policy_curvature": r17_k_k.astype(np.float32),
                "cmd_curvature": r17_k_cmd_k,
            },
            kdir / "r17_neg_pre_bias.pt",
        )
        r17_res = _analyze_dump_pair(kdir / "r17_neg_pre_bias.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert r17_res["mean_counter_curv_3s"] <= 0.0 and r17_res["mean_counter_lat_accel_3s"] <= 0.0

        # Round 21 Blocker #2: odd-tick-only graft response (violating single-phase 5 Hz hold) FAILS CLOSED!
        odd_act = np.zeros((T, 2), dtype=np.float32)
        odd_act[31, 0] = want_sgn * 0.5  # odd tick 31 differs from even tick 30 (impossible under single_phase!)
        odd_a, odd_k = _reconstruct_action_step(odd_act, speed)
        torch.save(
            {
                **k_blob,
                "action_used": odd_act,
                "policy_lat_accel": (-odd_act[:, 0]).astype(np.float32),
                "policy_accel": odd_a.astype(np.float32),
                "cmd_accel": odd_a.astype(np.float32),
                "policy_curvature": odd_k.astype(np.float32),
                "cmd_curvature": (odd_k + np.where(ka, want_sgn * (1.5 / 100.0), 0.0)).astype(np.float32),
            },
            kdir / "r21_odd_tick.pt",
        )
        with pytest.raises(RuntimeError, match="Single-phase 5 Hz hold violation"):
            _analyze_dump_pair(kdir / "r21_odd_tick.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 13 Blocker #2: exact replay with zero threshold crossings produces strict valid JSON (`null`, never `NaN`)!
        rep_summ = _summarize_dump_metrics({sid: rep_res}, [sid])
        assert rep_summ["median_latency_ticks"] is None
        import json as _json_strict
        _json_strict.dumps(rep_summ, allow_nan=False)
        # Round 12 Blocker #2: replay with spurious post-kick braking (-5 m/s^2) or curvature FAILS CLOSED!
        spurious_brake = nom_accel.copy()
        spurious_brake[35:] = -5.0
        torch.save(
            {
                **k_blob,
                "ext_mode": "replay",
                "action_used": nom_act,
                "policy_lat_accel": nom_lat,
                "policy_accel": spurious_brake,
                "cmd_accel": spurious_brake,
                "policy_curvature": nom_curv,
                "cmd_curvature": (nom_curv + np.where(ka, want_sgn * (1.5 / 100.0), 0.0)).astype(np.float32),
            },
            kdir / "rep_spurious_brake.pt",
        )
        with pytest.raises(RuntimeError, match="action_step consistency violation"):
            _analyze_dump_pair(kdir / "rep_spurious_brake.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 8 Blocker #2: pre-kick divergence on live arm and any raw policy divergence on replay arm FAIL CLOSED!
        bad_pre_act = k_act.copy()
        bad_pre_act[10:12, 0] = -0.2  # even-odd pair so 5 Hz hold passes and pre-kick parity check triggers!
        bad_pre_a, bad_pre_k = _reconstruct_action_step(bad_pre_act, speed)
        bad_pre_cmd_k = (bad_pre_k + np.where(ka, want_sgn * (1.5 / 100.0), 0.0)).astype(np.float32)
        torch.save(
            {
                **k_blob,
                "policy_lat_accel": (-bad_pre_act[:, 0]).astype(np.float32),
                "action_used": bad_pre_act,
                "policy_accel": bad_pre_a.astype(np.float32),
                "cmd_accel": bad_pre_a.astype(np.float32),
                "policy_curvature": bad_pre_k.astype(np.float32),
                "cmd_curvature": bad_pre_cmd_k,
            },
            kdir / "bad_pre.pt",
        )
        with pytest.raises(RuntimeError, match="Pre-kick parity violation"):
            _analyze_dump_pair(kdir / "bad_pre.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**k_blob, "ext_mode": "replay"}, kdir / "rep_diverged.pt")
        with pytest.raises(RuntimeError, match="Open-loop replay raw action_used diverged"):
            _analyze_dump_pair(kdir / "rep_diverged.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        # Disagreement between policy_lat_accel and -action_used[:, 0] fails closed
        torch.save({**k_blob, "policy_lat_accel": k_lat + 0.01}, kdir / "lat_mismatch.pt")
        with pytest.raises(RuntimeError, match="disagrees with"):
            _analyze_dump_pair(kdir / "lat_mismatch.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)

        summ = _summarize_dump_metrics({sid: res}, [sid])
        assert summ["primary_counter_lat_accel_3s_vs_zero"]["mean_diff"] > 0.5
        ratios = _compute_ratios_vs_native(
            {"native": {"mean_score": 0.8}, "graft": {"mean_score": 0.6}},
            {"native": summ, "graft": summ},
            "native",
        )
        assert abs(ratios["graft"]["recovery_score_ratio_vs_native"] - 0.75) < 1e-6

        # Registered adjudication enforces Native sanity gate, Graft proof, live-vs-replay counter-steering,
        # realized positive curvature, scene-level score+steer coupling, AND post-kick lateral error reduction!
        from scripts.analyze_kick_recovery import _compare_dump_arms

        fake_cs_pass = {
            "primary_counter_lat_accel_3s_vs_zero": {"mean_diff": 0.50, "p_signflip_perm": 0.0001},
            "secondary_counter_curv_3s_vs_zero": {"mean_diff": 0.005, "p_signflip_perm": 0.0001},
            "secondary_counter_curv_3s_sign_vs_zero": {"median_diff": 0.005, "p_sign": 0.0001},
        }
        fake_cs_zero_curv = {
            "primary_counter_lat_accel_3s_vs_zero": {"mean_diff": 0.50, "p_signflip_perm": 0.0001},
            "secondary_counter_curv_3s_vs_zero": {"mean_diff": 0.0, "p_signflip_perm": 1.0},
            "secondary_counter_curv_3s_sign_vs_zero": {"median_diff": 0.0, "p_sign": 1.0},
        }
        fake_vs_rep_pass = {
            "nat_vs_nat_rep": {
                "primary_counter_lat_accel_3s": {"mean_diff": 0.50, "p_signflip_perm": 0.0001},
                "secondary_counter_curv_3s": {"mean_diff": 0.005, "p_signflip_perm": 0.0001},
                "secondary_counter_curv_3s_sign": {"median_diff": 0.005, "p_sign": 0.0001},
                "coupled_score_gain": {"mean_diff": 0.40, "p_signflip_perm": 0.0001},
                "post_kick_abs_lat_err_reduction_m": {"mean_diff": 1.5, "p_signflip_perm": 0.0001},
            },
            "gr_vs_gr_rep": {
                "primary_counter_lat_accel_3s": {"mean_diff": 0.45, "p_signflip_perm": 0.0001},
                "secondary_counter_curv_3s": {"mean_diff": 0.004, "p_signflip_perm": 0.0001},
                "secondary_counter_curv_3s_sign": {"median_diff": 0.004, "p_sign": 0.0001},
                "coupled_score_gain": {"mean_diff": 0.30, "p_signflip_perm": 0.0001},
                "post_kick_abs_lat_err_reduction_m": {"mean_diff": 1.2, "p_signflip_perm": 0.0001},
            },
        }
        ok_scores = {
            "nat_vs_nat_rep": {"score_boot": {"mean_diff": 0.40, "p_signflip_perm": 0.0001}},
            "gr_vs_gr_rep": {"score_boot": {"mean_diff": 0.30, "p_signflip_perm": 0.0001}},
        }
        adj_pass = _evaluate_registered_adjudication(
            comps_all=ok_scores,
            comps_cond=ok_scores,
            traj_all={"nat": fake_cs_pass, "gr": fake_cs_pass},
            traj_cond={"nat": fake_cs_pass, "gr": fake_cs_pass},
            cs_comps_all=fake_vs_rep_pass,
            cs_comps_cond=fake_vs_rep_pass,
            native_arm="nat",
            native_replay_arm="nat_rep",
            graft_arm="gr",
            graft_replay_arm="gr_rep",
        )
        assert adj_pass["verdict"] == "PASS" and adj_pass["native_sanity_gate_pass"] and adj_pass["graft_feedback_proof_pass"]

        # Round 14 Blocker #1: split-population counterexample (half improve score without steering, half steer without score gain)
        # MUST fail coupled_score_gain and MUST NOT PASS adjudication!
        split_ids = [f"s{i}" for i in range(48)]
        per_live_split = {}
        per_rep_split = {}
        roll_live_split = {}
        roll_rep_split = {}
        for i, sc in enumerate(split_ids):
            per_rep_split[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 1.0, "settled_stabilized": False}
            roll_rep_split[sc] = {"score": 0.4}
            if i < 24:
                # Score improved without steering!
                per_live_split[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 1.0, "settled_stabilized": False}
                roll_live_split[sc] = {"score": 0.8}
            else:
                # Steered without improving score!
                per_live_split[sc] = {"mean_counter_lat_accel_3s": 0.2, "mean_counter_curv_3s": 0.002, "mean_abs_lat_err_post_m": 1.0, "settled_stabilized": False}
                roll_live_split[sc] = {"score": 0.4}
        split_cmp = _compare_dump_arms(per_live_split, per_rep_split, split_ids, rollouts_a=roll_live_split, rollouts_b=roll_rep_split)
        assert split_cmp["n_joint_score_and_steer_scenes"] == 0 and split_cmp["coupled_score_gain"]["mean_diff"] == 0.0
        assert split_cmp["post_kick_abs_lat_err_reduction_m"]["mean_diff"] == 0.0
        adj_split = _evaluate_registered_adjudication(
            comps_all=ok_scores,
            comps_cond=ok_scores,
            traj_all={"nat": fake_cs_pass, "gr": fake_cs_pass},
            traj_cond={"nat": fake_cs_pass, "gr": fake_cs_pass},
            cs_comps_all={"nat_vs_nat_rep": fake_vs_rep_pass["nat_vs_nat_rep"], "gr_vs_gr_rep": split_cmp},
            cs_comps_cond={"nat_vs_nat_rep": fake_vs_rep_pass["nat_vs_nat_rep"], "gr_vs_gr_rep": split_cmp},
            native_arm="nat",
            native_replay_arm="nat_rep",
            graft_arm="gr",
            graft_replay_arm="gr_rep",
        )
        assert not adj_split["graft_feedback_proof_pass"] and adj_split["verdict"] != "PASS"
        # Round 15 Blocker #1: exact paired-swap permutation test recomputes eligibility under EVERY arm swap!
        # Counterexample: 10 qualified wins + 10 unqualified wins + 40 ties -> mean +0.167, MUST give p ~ 0.10 (> 0.05), NOT 0.00195!
        asym_ids = [f"a{i}" for i in range(60)]
        pa_asym, pb_asym, ra_asym, rb_asym = {}, {}, {}, {}
        for i, sc in enumerate(asym_ids):
            pb_asym[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 1.0, "settled_stabilized": False}
            rb_asym[sc] = {"score": 0.0}
            if i < 10:
                pa_asym[sc] = {"mean_counter_lat_accel_3s": 0.2, "mean_counter_curv_3s": 0.01, "mean_abs_lat_err_post_m": 0.2, "abs_lat_err_return_m": 0.5, "settled_stabilized": True}
                ra_asym[sc] = {"score": 1.0}
            elif i < 20:
                pa_asym[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 1.0, "abs_lat_err_return_m": 0.0, "settled_stabilized": False}
                ra_asym[sc] = {"score": 1.0}
            else:
                pa_asym[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 1.0, "abs_lat_err_return_m": 0.0, "settled_stabilized": False}
                ra_asym[sc] = {"score": 0.0}
        asym_cmp = _compare_dump_arms(pa_asym, pb_asym, asym_ids, rollouts_a=ra_asym, rollouts_b=rb_asym)
        assert abs(asym_cmp["coupled_score_gain"]["mean_diff"] - (10.0 / 60.0)) < 1e-6
        assert asym_cmp["coupled_score_gain"]["p_signflip_perm"] > 0.05, (
            f"Paired-swap permutation failed to penalize asymmetric unqualified wins: p={asym_cmp['coupled_score_gain']['p_signflip_perm']}"
        )

        # Round 21 Blocker #1: monotonic outward drift (0.336m -> 2.638m, abs_lat_err_return_m == 0.0) MUST NOT earn coupled recovery credit!
        r21_ids = [f"r21_{i}" for i in range(48)]
        pa21 = {sc: {"mean_counter_lat_accel_3s": 0.16, "mean_counter_curv_3s": 0.002, "mean_abs_lat_err_post_m": 1.5, "abs_lat_err_return_m": 0.0, "settled_stabilized": False} for sc in r21_ids}
        pb21 = {sc: {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 2.5, "abs_lat_err_return_m": 0.0, "settled_stabilized": False} for sc in r21_ids}
        ra21 = {sc: {"score": 0.8} for sc in r21_ids}
        rb21 = {sc: {"score": 0.6} for sc in r21_ids}
        r21_cmp = _compare_dump_arms(pa21, pb21, r21_ids, rollouts_a=ra21, rollouts_b=rb21)
        assert r21_cmp["n_joint_score_and_steer_scenes"] == 0 and r21_cmp["coupled_score_gain"]["mean_diff"] == 0.0

        # Round 22 Blocker #1: 2mm polyline chord discretization return (0.002m < 0.05m floor) MUST earn ZERO coupled credit!
        pa22 = {sc: {"mean_counter_lat_accel_3s": 0.16, "mean_counter_curv_3s": 0.002, "mean_abs_lat_err_post_m": 1.0, "abs_lat_err_return_m": 0.002024, "settled_stabilized": False} for sc in r21_ids}
        r22_cmp = _compare_dump_arms(pa22, pb21, r21_ids, rollouts_a=ra21, rollouts_b=rb21)
        assert r22_cmp["n_joint_score_and_steer_scenes"] == 0 and r22_cmp["coupled_score_gain"]["mean_diff"] == 0.0

        # Round 22 Blocker #2: 99.5ms cumulative ego timestamp drift (2.985s over 30 ticks != 3.000 ± 0.010s) FAILS CLOSED!
        ego_99 = np.arange(T, dtype=np.int64) * 99_500
        torch.save({**k_blob, "ts_ego_us": ego_99}, kdir / "ego99.pt")
        torch.save({**nom_blob, "ts_ego_us": ego_99}, ndir / "ego99.pt")
        with pytest.raises(RuntimeError, match="ts_ego_us.*window span"):
            _analyze_dump_pair(kdir / "ego99.pt", ndir / "ego99.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 23 Blocker #1: exact paired-swap enumeration for 10 eligible + 4 ineligible wins + ties gives EXACT p = 0.010498 (> 0.01)!
        for n_pop in (60, 48):
            r23_ids = [f"r23_{i}" for i in range(n_pop)]
            pa23, pb23, ra23, rb23 = {}, {}, {}, {}
            for i, sc in enumerate(r23_ids):
                pb23[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 1.0, "abs_lat_err_return_m": 0.0, "settled_stabilized": False}
                rb23[sc] = {"score": 0.0}
                if i < 10:
                    pa23[sc] = {"mean_counter_lat_accel_3s": 0.2, "mean_counter_curv_3s": 0.01, "mean_abs_lat_err_post_m": 0.2, "abs_lat_err_return_m": 0.5, "settled_stabilized": True}
                    ra23[sc] = {"score": 1.0}
                elif i < 14:
                    pa23[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 1.0, "abs_lat_err_return_m": 0.0, "settled_stabilized": False}
                    ra23[sc] = {"score": 1.0}
                else:
                    pa23[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 1.0, "abs_lat_err_return_m": 0.0, "settled_stabilized": False}
                    ra23[sc] = {"score": 0.0}
            c23 = _compare_dump_arms(pa23, pb23, r23_ids, rollouts_a=ra23, rollouts_b=rb23)
            assert abs(c23["coupled_score_gain"]["p_signflip_perm"] - (172 / 16384)) < 1e-6
            assert c23["coupled_score_gain"]["p_signflip_perm"] >= 0.01

        # Round 23 Blocker #2: pre-existing -9cm offset at tick 30 drifting monotonically in kick direction to +3cm MUST give 0.0 return!
        r23_pose = nom_pose.copy()
        r23_pose[:31, 1] = -want_sgn * 0.09
        r23_pose[31:, 1] = want_sgn * np.linspace(-0.09, 0.03, T - 31)
        torch.save({**k_blob, "ego_pose_xyyaw": r23_pose}, kdir / "r23_pre_drift.pt")
        r23_res = _analyze_dump_pair(kdir / "r23_pre_drift.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert r23_res["abs_lat_err_return_m"] == 0.0

        # Round 24 Blocker #1: overshooting (+0.02m -> -0.50m) finishes 25x farther from nominal -> MUST earn 0.0 return!
        r24_pose = nom_pose.copy()
        r24_pose[38:45, 1] = want_sgn * 0.02
        r24_pose[45:, 1] = -want_sgn * 0.50
        torch.save({**k_blob, "ego_pose_xyyaw": r24_pose}, kdir / "r24_overshoot.pt")
        r24_res = _analyze_dump_pair(kdir / "r24_overshoot.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert r24_res["abs_lat_err_return_m"] == 0.0

        # Round 24 Blocker #3: 70-tick dump (missing tick 70 = t0+40 settle observation) MUST FAIL CLOSED!
        short70 = {
            **k_blob,
            "n_ticks": 70,
            "drive_calls": 70,
            "drive_time_now_us": ts[:70],
            "ts_ego_us": ts[:70],
            "ts_wide_us": ts[:70],
            "kick_active": ka[:70],
            "ego_pose_xyyaw": k_pose[:70],
            "ego_speed": speed[:70],
            "policy_lat_accel": k_lat[:70],
            "policy_accel": k_accel[:70],
            "cmd_accel": k_accel[:70],
            "policy_curvature": k_curv[:70],
            "cmd_curvature": realized_cmd_k[:70],
            "action_used": k_act[:70],
        }
        nom70 = {
            **nom_blob,
            "n_ticks": 70,
            "drive_calls": 70,
            "drive_time_now_us": ts[:70],
            "ts_ego_us": ts[:70],
            "ts_wide_us": ts[:70],
            "kick_active": np.zeros(70, dtype=bool),
            "ego_pose_xyyaw": nom_pose[:70],
            "ego_speed": speed[:70],
            "policy_lat_accel": nom_lat[:70],
            "policy_accel": nom_accel[:70],
            "cmd_accel": nom_accel[:70],
            "policy_curvature": nom_curv[:70],
            "cmd_curvature": nom_curv[:70],
            "action_used": nom_act[:70],
        }
        torch.save(short70, kdir / "short70.pt")
        torch.save(nom70, ndir / "short70.pt")
        with pytest.raises(RuntimeError, match="Truncated scene"):
            _analyze_dump_pair(kdir / "short70.pt", ndir / "short70.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 25 Blocker #1: severe opposite-side overshoot (+2.105m -> -2.004m diverging on terminal ticks) MUST earn 0.0 return!
        r25_pose = nom_pose.copy()
        r25_pose[38:50, 1] = want_sgn * 2.105
        r25_pose[50:71, 1] = -want_sgn * np.linspace(0.5, 2.004, 21)
        r25_pose[71:, 1] = -want_sgn * 2.2
        torch.save({**k_blob, "ego_pose_xyyaw": r25_pose}, kdir / "r25_overshoot.pt")
        r25_res = _analyze_dump_pair(kdir / "r25_overshoot.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert r25_res["abs_lat_err_return_m"] == 0.0

        # Round 26 Blocker: crossing nominal and diverging on the opposite side (both exact Round 26 0.63 m/s^2
        # and delayed-crossing 0.462 m/s^2 pulse) MUST earn 0.0 return, while genuine damped PD recovery settling
        # to sub-cm error with minor ripple MUST earn full positive return!
        def _sim_kin(acc_fn):
            y_s, v_s = [0.0], 0.0
            for t_i in range(1, T):
                a_i = (1.5 if 30 <= t_i < 38 else 0.0) + acc_fn(t_i, y_s[-1], v_s)
                v_s += a_i * 0.1
                y_s.append(y_s[-1] + v_s * 0.1)
            p_s = nom_pose.copy()
            p_s[:, 1] = want_sgn * np.array(y_s, dtype=np.float64)
            return p_s

        r26_pose = _sim_kin(lambda t_i, y_i, v_i: -0.63 if t_i >= 32 else 0.0)
        torch.save({**k_blob, "ego_pose_xyyaw": r26_pose}, kdir / "r26_cross_div.pt")
        r26_res = _analyze_dump_pair(kdir / "r26_cross_div.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert r26_res["abs_lat_err_return_m"] == 0.0

        r26_late_pose = _sim_kin(lambda t_i, y_i, v_i: -0.462 if 33 <= t_i < 75 else 0.0)
        torch.save({**k_blob, "ego_pose_xyyaw": r26_late_pose}, kdir / "r26_late_cross_div.pt")
        r26_late_res = _analyze_dump_pair(kdir / "r26_late_cross_div.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert r26_late_res["abs_lat_err_return_m"] == 0.0

        pd_good_pose = _sim_kin(lambda t_i, y_i, v_i: -1.5 * y_i - 2.0 * v_i)
        torch.save({**k_blob, "ego_pose_xyyaw": pd_good_pose}, kdir / "pd_good.pt")
        pd_good_res = _analyze_dump_pair(kdir / "pd_good.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert pd_good_res["abs_lat_err_return_m"] > 0.30

        # Round 25 Blocker #2: float64 speed serialization preserves exact 0.3 == MIN_LAT_CONTROL_SPEED boundary!
        spd_03 = np.full(T, 0.3, dtype=np.float64)
        a03, k03 = _reconstruct_action_step(k_act, spd_03)
        assert float(np.max(np.abs(k03))) == 0.0  # exact 0.3 stays in low-speed hold (would fail if cast to float32!)
        drv_txt = (Path(__file__).resolve().parents[1] / "homotopy_driver.py").read_text(encoding="utf-8")
        assert '"ego_speed": np.array([r["ego_speed"] for r in recs], dtype=np.float64)' in drv_txt

        # Round 17 Blocker #2: split score+steer (with WORSE displacement) vs displacement reduction (without score/steer) MUST NOT PASS!
        r17_ids = [f"r17_{i}" for i in range(48)]
        pa17, pb17, ra17, rb17 = {}, {}, {}, {}
        for i, sc in enumerate(r17_ids):
            pb17[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 1.0, "settled_stabilized": False}
            rb17[sc] = {"score": 0.0}
            if i < 24:
                # Score + steer win, but WORSE lateral displacement (1.1m > 1.0m)!
                pa17[sc] = {"mean_counter_lat_accel_3s": 0.2, "mean_counter_curv_3s": 0.01, "mean_abs_lat_err_post_m": 1.1, "settled_stabilized": True}
                ra17[sc] = {"score": 1.0}
            else:
                # Better lateral displacement (0.0m < 1.0m), but ZERO score or steer gain!
                pa17[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 0.0, "settled_stabilized": True}
                ra17[sc] = {"score": 0.0}
        r17_cmp = _compare_dump_arms(pa17, pb17, r17_ids, rollouts_a=ra17, rollouts_b=rb17)
        assert r17_cmp["n_joint_score_and_steer_scenes"] == 0 and r17_cmp["coupled_score_gain"]["mean_diff"] == 0.0
        adj_r17 = _evaluate_registered_adjudication(
            comps_all=ok_scores,
            comps_cond=ok_scores,
            traj_all={"nat": fake_cs_pass, "gr": fake_cs_pass},
            traj_cond={"nat": fake_cs_pass, "gr": fake_cs_pass},
            cs_comps_all={"nat_vs_nat_rep": fake_vs_rep_pass["nat_vs_nat_rep"], "gr_vs_gr_rep": r17_cmp},
            cs_comps_cond={"nat_vs_nat_rep": fake_vs_rep_pass["nat_vs_nat_rep"], "gr_vs_gr_rep": r17_cmp},
            native_arm="nat",
            native_replay_arm="nat_rep",
            graft_arm="gr",
            graft_replay_arm="gr_rep",
        )
        assert not adj_r17["graft_feedback_proof_pass"] and adj_r17["verdict"] != "PASS"

        # Round 18 Blocker #1: wrong-way curvature vs nominal (curv_live = -0.001, curv_replay = -0.005 -> d_curv = +0.004)
        # MUST NOT earn coupled score credit even though d_curv > 0!
        r18_ids = [f"r18_{i}" for i in range(48)]
        pa18, pb18, ra18, rb18 = {}, {}, {}, {}
        for i, sc in enumerate(r18_ids):
            pb18[sc] = {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": -0.005, "mean_abs_lat_err_post_m": 1.0, "settled_stabilized": False}
            rb18[sc] = {"score": 0.0}
            if i < 24:
                # Wrong-way curvature vs nominal (-0.001 < 0), even though > replay (-0.005)!
                pa18[sc] = {"mean_counter_lat_accel_3s": 0.2, "mean_counter_curv_3s": -0.001, "mean_abs_lat_err_post_m": 0.3, "settled_stabilized": True}
                ra18[sc] = {"score": 1.0}
            else:
                pa18[sc] = {"mean_counter_lat_accel_3s": 0.2, "mean_counter_curv_3s": 0.01, "mean_abs_lat_err_post_m": 0.3, "settled_stabilized": True}
                ra18[sc] = {"score": 0.0}
        r18_cmp = _compare_dump_arms(pa18, pb18, r18_ids, rollouts_a=ra18, rollouts_b=rb18)
        assert r18_cmp["n_joint_score_and_steer_scenes"] == 0 and r18_cmp["coupled_score_gain"]["mean_diff"] == 0.0

        # Round 18 Blocker #2: longitudinal lag (10m behind) + 1.0m outside a 50m radius curve MUST report ~1.0m
        # cross-track error, NOT the 0.017m same-timestamp tangent projection artifact!
        from scripts.analyze_kick_recovery import _signed_lateral_err_m

        R_curve = 50.0
        s_arc = np.arange(100, dtype=np.float64) * 1.0  # 1m per tick along circular left turn
        th_nom = s_arc / R_curve
        nom_curve = np.column_stack([R_curve * np.sin(th_nom), R_curve * (1.0 - np.cos(th_nom)), th_nom])
        # Kicked car lags 10m behind along the arc and sits 1.0m OUTSIDE (right of) the 50m left turn!
        th_lag = np.maximum(0.0, (s_arc - 10.0) / R_curve)
        r_out = R_curve + 1.0
        k_curve_lag = np.column_stack([r_out * np.sin(th_lag), R_curve - r_out * np.cos(th_lag), th_lag])
        err_curve = _signed_lateral_err_m(k_curve_lag, nom_curve, sgn=-1.0)
        # At ticks >= 15 (10m behind nominal), true cross-track distance outside the curve is ~1.0m!
        assert abs(float(np.mean(np.abs(err_curve[20:80]))) - 1.0) < 0.02, (
            f"Curved cross-track error suffered longitudinal lag artifact: got {float(np.mean(np.abs(err_curve[20:80]))):.4f}m vs 1.0m"
        )

        # Round 19 Blocker: endpoint longitudinal overshoot MUST measure pure normal lateral offset (0.50m, NOT 2.062m)!
        nom_end = np.column_stack([np.linspace(0.0, 10.0, 11), np.zeros(11), np.zeros(11)])
        live_end = np.tile(np.array([[10.0, 0.75, 0.0]]), (11, 1))
        rep_end = np.tile(np.array([[12.0, 0.50, 0.0]]), (11, 1))
        e_live = _signed_lateral_err_m(live_end, nom_end, sgn=1.0)
        e_rep = _signed_lateral_err_m(rep_end, nom_end, sgn=1.0)
        assert abs(float(e_live[-1]) - 0.75) < 1e-6 and abs(float(e_rep[-1]) - 0.50) < 1e-6
        assert float(np.abs(e_rep[-1])) < float(np.abs(e_live[-1]))  # replay (0.50m) is strictly closer laterally than live (0.75m)!

        # Round 20 Blocker #1: repeated terminal poses (nominal stops at (10,0) for multiple ticks) MUST still report
        # identical 0.50m lateral offset for (10, 0.50) and (12, 0.50)!
        nom_stop = np.vstack([nom_end, np.tile(np.array([[10.0, 0.0, 0.0]]), (10, 1))])
        car_a = np.tile(np.array([[10.0, 0.50, 0.0]]), (len(nom_stop), 1))
        car_b = np.tile(np.array([[12.0, 0.50, 0.0]]), (len(nom_stop), 1))
        ea_stop = _signed_lateral_err_m(car_a, nom_stop, sgn=1.0)
        eb_stop = _signed_lateral_err_m(car_b, nom_stop, sgn=1.0)
        assert abs(float(ea_stop[-1]) - 0.50) < 1e-6 and abs(float(eb_stop[-1]) - 0.50) < 1e-6

        # Round 20 Blocker #2: cross-model timing grid mismatch between Native and Graft MUST fail closed!
        from scripts.analyze_kick_recovery import _validate_cross_arm_timing_parity

        _validate_cross_arm_timing_parity(
            {"nat": {sid: {"n_ticks": 80, "timing_sha256": "abc"}}, "gr": {sid: {"n_ticks": 80, "timing_sha256": "abc"}}},
            [sid],
        )
        with pytest.raises(RuntimeError, match="Cross-arm timing grid mismatch"):
            _validate_cross_arm_timing_parity(
                {"nat": {sid: {"n_ticks": 80, "timing_sha256": "abc"}}, "gr": {sid: {"n_ticks": 80, "timing_sha256": "def"}}},
                [sid],
            )
        # Round 13 Blocker #1: zero realized curvature fails adjudication even with positive score & raw lat accel!
        adj_zero_curv = _evaluate_registered_adjudication(
            comps_all=ok_scores,
            comps_cond=ok_scores,
            traj_all={"nat": fake_cs_pass, "gr": fake_cs_zero_curv},
            traj_cond={"nat": fake_cs_pass, "gr": fake_cs_zero_curv},
            cs_comps_all=fake_vs_rep_pass,
            cs_comps_cond=fake_vs_rep_pass,
            native_arm="nat",
            native_replay_arm="nat_rep",
            graft_arm="gr",
            graft_replay_arm="gr_rep",
        )
        assert not adj_zero_curv["graft_feedback_proof_pass"] and adj_zero_curv["verdict"] != "PASS"
        # Round 11 Blocker #3: winning ONLY on excluded 12 scenes (pooled +0.200, locked-48 0.000) MUST NOT PASS!
        adj_zero_cond = _evaluate_registered_adjudication(
            comps_all=ok_scores,
            comps_cond={
                "nat_vs_nat_rep": {"score_boot": {"mean_diff": 0.40, "p_signflip_perm": 0.0001}},
                "gr_vs_gr_rep": {"score_boot": {"mean_diff": 0.00, "p_signflip_perm": 1.0}},
            },
            traj_all={"nat": fake_cs_pass, "gr": fake_cs_pass},
            traj_cond={"nat": fake_cs_pass, "gr": fake_cs_pass},
            cs_comps_all=fake_vs_rep_pass,
            cs_comps_cond=fake_vs_rep_pass,
            native_arm="nat",
            native_replay_arm="nat_rep",
            graft_arm="gr",
            graft_replay_arm="gr_rep",
        )
        assert not adj_zero_cond["graft_feedback_proof_pass"] and adj_zero_cond["verdict"] == "FAIL_DOWNGRADE"
        # Live fails adjudication if it does NOT beat replay on counter-steering even when > 0 vs zero!
        fake_vs_rep_fail_gr = {
            "nat_vs_nat_rep": fake_vs_rep_pass["nat_vs_nat_rep"],
            "gr_vs_gr_rep": {
                **fake_vs_rep_pass["gr_vs_gr_rep"],
                "primary_counter_lat_accel_3s": {"mean_diff": 0.01, "p_signflip_perm": 0.40},
            },
        }
        adj_no_vs_rep = _evaluate_registered_adjudication(
            comps_all=ok_scores,
            comps_cond=ok_scores,
            traj_all={"nat": fake_cs_pass, "gr": fake_cs_pass},
            traj_cond={"nat": fake_cs_pass, "gr": fake_cs_pass},
            cs_comps_all=fake_vs_rep_fail_gr,
            cs_comps_cond=fake_vs_rep_fail_gr,
            native_arm="nat",
            native_replay_arm="nat_rep",
            graft_arm="gr",
            graft_replay_arm="gr_rep",
        )
        assert not adj_no_vs_rep["graft_feedback_proof_pass"] and adj_no_vs_rep["verdict"] != "PASS"
        adj_bad_kick = _evaluate_registered_adjudication(
            comps_all={
                "nat_vs_nat_rep": {"score_boot": {"mean_diff": 0.05, "p_signflip_perm": 0.2}},
                "gr_vs_gr_rep": {"score_boot": {"mean_diff": 0.30, "p_signflip_perm": 0.0001}},
            },
            comps_cond=ok_scores,
            traj_all={"nat": fake_cs_pass, "gr": fake_cs_pass},
            traj_cond={"nat": fake_cs_pass, "gr": fake_cs_pass},
            cs_comps_all=fake_vs_rep_pass,
            cs_comps_cond=fake_vs_rep_pass,
            native_arm="nat",
            native_replay_arm="nat_rep",
            graft_arm="gr",
            graft_replay_arm="gr_rep",
        )
        assert adj_bad_kick["verdict"] == "INVALID_KICK_RECALIBRATE"

        # Cryptographic binding checks results_summary_sha256, dump_dir_sha256, AND replay_dir_sha256 (Round 8 Blocker #1)
        import hashlib as _hl2, json as _json2
        from scripts.aggregate_results import load_arm_rollouts

        res_p = rdir_meta / "results-summary.json"
        res_p.write_text(_json2.dumps({"rollouts": [{"clipgt_id": sid, "score": 1.0, "passed": True}]}))
        res_sha = _hl2.sha256(res_p.read_bytes()).hexdigest()
        k_sha = _dir_scenes_sha256(kdir, [sid])
        n_sha = _dir_scenes_sha256(ndir, [sid])
        base_meta_ok = {
            "mode": "bridge_eval",
            "ext_mode": "replay",
            "kick_spec": kick_spec_str,
            "dump_dir": str(kdir),
            "dump_dir_sha256": k_sha,
            "replay_dir": str(ndir),
            "replay_dir_sha256": n_sha,
            "results_summary_sha256": res_sha,
            "scenes": [sid],
        }
        nom_meta_ok = {"dump_dir": str(ndir)}
        (rdir_meta / "run_meta.json").write_text(_json2.dumps(base_meta_ok))
        _bind_arm_run_meta([rdir_meta], expected_kick_spec=kick_spec_str, dump_dir=kdir, nominal_dump_dir=ndir, nominal_run_metas=[nom_meta_ok])
        assert sid in load_arm_rollouts([rdir_meta], expected_scenes={sid})
        # Gate 3 Round 10 High #5: padded dump_dir, empty replay_dir, or replay_dir != nominal dump_dir MUST fail!
        (rdir_meta / "run_meta.json").write_text(_json2.dumps({**base_meta_ok, "dump_dir": f" {kdir} "}))
        with pytest.raises(RuntimeError, match="missing or noncanonical dump_dir"):
            _bind_arm_run_meta([rdir_meta], expected_kick_spec=kick_spec_str, dump_dir=kdir, nominal_dump_dir=ndir, nominal_run_metas=[nom_meta_ok])
        (rdir_meta / "run_meta.json").write_text(_json2.dumps({**base_meta_ok, "replay_dir": ""}))
        with pytest.raises(RuntimeError, match="missing or noncanonical replay_dir"):
            _bind_arm_run_meta([rdir_meta], expected_kick_spec=kick_spec_str, dump_dir=kdir, nominal_dump_dir=ndir, nominal_run_metas=[nom_meta_ok])
        (rdir_meta / "run_meta.json").write_text(_json2.dumps({**base_meta_ok, "replay_dir": "/tmp/wrong_nominal_dir"}))
        with pytest.raises(RuntimeError, match="!= paired nominal dump_dir"):
            _bind_arm_run_meta([rdir_meta], expected_kick_spec=kick_spec_str, dump_dir=kdir, nominal_dump_dir=ndir, nominal_run_metas=[nom_meta_ok])
        (rdir_meta / "run_meta.json").write_text(_json2.dumps(base_meta_ok))
        # Swapping results-summary.json fails BOTH _bind_arm_run_meta AND load_arm_rollouts!
        res_p.write_text(_json2.dumps({"rollouts": [{"clipgt_id": sid, "score": 0.1, "passed": False}]}))
        with pytest.raises(RuntimeError, match="results_summary_sha256 mismatch"):
            _bind_arm_run_meta([rdir_meta], expected_kick_spec=kick_spec_str, dump_dir=kdir, nominal_dump_dir=ndir)
        with pytest.raises(RuntimeError, match="SHA mismatch"):
            load_arm_rollouts([rdir_meta], expected_scenes={sid})
        res_p.write_text(_json2.dumps({"rollouts": [{"clipgt_id": sid, "score": 1.0, "passed": True}]}))
        (rdir_meta / "run_meta.json").write_text(_json2.dumps({**base_meta_ok, "results_summary_sha256": ""}))
        with pytest.raises(RuntimeError, match="Invalid SHA-256 digest.*results_summary_sha256"):
            _bind_arm_run_meta([rdir_meta], expected_kick_spec=kick_spec_str, dump_dir=kdir, nominal_dump_dir=ndir)
        (rdir_meta / "run_meta.json").write_text(_json2.dumps({**base_meta_ok, "replay_dir_sha256": "0" * 64}))
        with pytest.raises(RuntimeError, match="replay_dir_sha256 mismatch"):
            _bind_arm_run_meta([rdir_meta], expected_kick_spec=kick_spec_str, dump_dir=kdir, nominal_dump_dir=ndir)

        # Reject: NaN sign_applied, float replay_overrun_ticks, tail length mismatch, paired ckpt mismatch, non-increasing ts
        torch.save({**k_blob, "kick": {**k_blob["kick"], "sign_applied": float("nan")}}, kdir / "nan_sgn.pt")
        with pytest.raises(RuntimeError, match="Kick sign invalid"):
            _analyze_dump_pair(kdir / "nan_sgn.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**k_blob, "replay_overrun_ticks": 0.5}, kdir / "float_ov.pt")
        with pytest.raises(RuntimeError, match="must be exact int"):
            _analyze_dump_pair(kdir / "float_ov.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**k_blob, "ckpt_sha256": "9" * 64}, kdir / "other_ckpt.pt")
        with pytest.raises(RuntimeError, match="ckpt_sha256 mismatch"):
            _analyze_dump_pair(kdir / "other_ckpt.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        tail_short = {
            **k_blob,
            "n_ticks": 65,
            "drive_calls": 65,
            "drive_time_now_us": ts[:65],
            "ts_ego_us": ts[:65],
            "ts_wide_us": ts[:65],
            "kick_active": ka[:65],
            "ego_pose_xyyaw": k_pose[:65],
            "ego_speed": speed[:65],
            "policy_lat_accel": k_lat[:65],
            "policy_accel": k_accel[:65],
            "cmd_accel": k_accel[:65],
            "policy_curvature": k_curv[:65],
            "cmd_curvature": realized_cmd_k[:65],
            "action_used": k_act[:65],
        }
        torch.save(tail_short, kdir / "tail_short.pt")
        with pytest.raises(RuntimeError, match="Trajectory length mismatch"):
            _analyze_dump_pair(kdir / "tail_short.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**k_blob, "n_ticks": 1}, kdir / "bad_k_nt.pt")
        with pytest.raises(RuntimeError, match="Kicked length mismatch"):
            _analyze_dump_pair(kdir / "bad_k_nt.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        bad_ts = ts.copy()
        bad_ts[50] = bad_ts[49]
        torch.save({**k_blob, "ts_wide_us": bad_ts, "ts_ego_us": bad_ts, "drive_time_now_us": bad_ts}, kdir / "dup_ts.pt")
        torch.save({**nom_blob, "ts_wide_us": bad_ts, "ts_ego_us": bad_ts, "drive_time_now_us": bad_ts}, ndir / "dup_ts.pt")
        with pytest.raises(RuntimeError, match="cadence"):
            _analyze_dump_pair(kdir / "dup_ts.pt", ndir / "dup_ts.pt", expected_scene_id=sid, expected_kick=kp)
        # Reject 5 Hz timestamps, float n_ticks, and non-integer timestamps
        hz5_ts = np.arange(T, dtype=np.int64) * 200_000
        torch.save({**k_blob, "ts_wide_us": hz5_ts, "ts_ego_us": hz5_ts, "drive_time_now_us": hz5_ts}, kdir / "hz5.pt")
        torch.save({**nom_blob, "ts_wide_us": hz5_ts, "ts_ego_us": hz5_ts, "drive_time_now_us": hz5_ts}, ndir / "hz5.pt")
        with pytest.raises(RuntimeError, match="cadence"):
            _analyze_dump_pair(kdir / "hz5.pt", ndir / "hz5.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**nom_blob, "n_ticks": 80.5}, ndir / "float_nt.pt")
        with pytest.raises(RuntimeError, match="n_ticks=80.5"):
            _analyze_dump_pair(kdir / f"{sid}.pt", ndir / "float_nt.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 4 & 5 blockers: nominal overrun, nominal short mask, role masquerade, ensemble mismatch, raw graft rejected
        torch.save({**nom_blob, "replay_overrun_ticks": 1}, ndir / "nom_ov.pt")
        with pytest.raises(RuntimeError, match="invalid replay_overrun_ticks"):
            _analyze_dump_pair(kdir / f"{sid}.pt", ndir / "nom_ov.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**nom_blob, "kick_active": np.zeros(5, dtype=bool)}, ndir / "nom_shortka.pt")
        with pytest.raises(RuntimeError, match="n_ticks="):
            _analyze_dump_pair(kdir / f"{sid}.pt", ndir / "nom_shortka.pt", expected_scene_id=sid, expected_kick=kp)

        s7_sha = "7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409"
        s42_sha = "6a820ab3f10eeaa4c530b21757d6996e7b52d25e4da79bf77405e8ff88021eae"
        pol1_sha = "169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8"
        code1_sha = "2" * 64
        code2_sha = "3" * 64
        onnx1_sha = "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"
        sl1_sha = "9ef1c9ddf8eb143c05b91973a0f13dc157a24987640928d57ac5c870efa61d52"
        op1_sha = "6" * 64
        op2_sha = "7" * 64
        enc_sha = "35aeab96e8513d9cc60ee08c1642dd121c86452c926ce3599b3317896a320396"
        enc_bad_sha = "8" * 64
        man_sha = "241a1d62eb48d1e77c08e91537d17f373fbf41293281765663ed5a595b3938f8"
        snap1_sha = "4" * 64
        snap2_sha = "5" * 64
        enc_rev = "4aa02df83918538fc21cfaf576382fa20e489a80"
        base_m_nat = {"mode": "stock_torch_fp32", "alpha": 0.0, "ckpt_sha256": "", "extra_ckpts_sha256": [], "policy_pt_sha256": pol1_sha, "code_sha256": code1_sha, "manifests_sha256": man_sha, "snapshot_sha256": snap1_sha, "openpilot_code_sha256": op1_sha, "onnx_sha256": onnx1_sha, "slices_sha256": sl1_sha, "encoder_revision": "", "encoder_weights_sha256": "", "encoder_dtype": "", "rig_canon": "modelview", "use_tele": False, "cadence": "dual_phase", "dtype": "fp32", "warmup": "zero"}
        base_m_nrep = {"mode": "iface_time_replay", "alpha": 1.0, "ckpt_sha256": "", "extra_ckpts_sha256": [], "policy_pt_sha256": pol1_sha, "code_sha256": code1_sha, "manifests_sha256": man_sha, "snapshot_sha256": snap1_sha, "openpilot_code_sha256": op1_sha, "encoder_revision": "", "encoder_weights_sha256": "", "encoder_dtype": "", "rig_canon": "modelview", "use_tele": False, "cadence": "dual_phase", "dtype": "fp32", "warmup": "zero"}
        base_m_gr = {"mode": "bridge_eval", "ext_mode": "matched", "alpha": 1.0, "ckpt_sha256": s7_sha, "extra_ckpts_sha256": [], "policy_pt_sha256": pol1_sha, "code_sha256": code1_sha, "manifests_sha256": man_sha, "snapshot_sha256": snap1_sha, "openpilot_code_sha256": op1_sha, "encoder_revision": enc_rev, "encoder_weights_sha256": enc_sha, "encoder_dtype": "fp16", "rig_canon": "modelview", "use_tele": False, "cadence": "dual_phase", "dtype": "fp32", "warmup": "zero"}
        base_m_grep = {"mode": "bridge_eval", "ext_mode": "replay", "alpha": 1.0, "ckpt_sha256": s7_sha, "extra_ckpts_sha256": [], "policy_pt_sha256": pol1_sha, "code_sha256": code1_sha, "manifests_sha256": man_sha, "snapshot_sha256": snap1_sha, "openpilot_code_sha256": op1_sha, "encoder_revision": enc_rev, "encoder_weights_sha256": enc_sha, "encoder_dtype": "fp16", "rig_canon": "modelview", "use_tele": False, "cadence": "dual_phase", "dtype": "fp32", "warmup": "zero"}
        dmap = {"nat": (kdir, "nom_nat"), "nrep": (kdir, "nom_nat"), "gr": (kdir, "nom_gr"), "grep": (kdir, "nom_gr")}
        _validate_registered_role_metas(
            arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [base_m_grep]},
            dump_spec_map=dmap,
            native_arm="nat",
            native_replay_arm="nrep",
            graft_arm="gr",
            graft_replay_arm="grep",
            nom_arm_metas={"nom_nat": [base_m_nat], "nom_gr": [base_m_gr]},
            expected_code_sha=code1_sha,
            expected_snapshot_sha=snap1_sha,
        )
        # M2.6 Round 2 Blocker #4: mismatched snapshot_sha256 or code_sha256 vs Gate-2 approved snapshot MUST fail closed!
        with pytest.raises(RuntimeError, match="snapshot_sha256"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
                nom_arm_metas={"nom_nat": [base_m_nat], "nom_gr": [base_m_gr]},
                expected_code_sha=code1_sha,
                expected_snapshot_sha=snap2_sha,
            )
        with pytest.raises(RuntimeError, match="snapshot_sha256"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
                nom_arm_metas={"nom_nat": [base_m_nat], "nom_gr": [{**base_m_gr, "snapshot_sha256": snap2_sha}]},
                expected_code_sha=code1_sha,
                expected_snapshot_sha=snap1_sha,
            )
        with pytest.raises(RuntimeError, match="code_sha256"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
                expected_code_sha=code2_sha,
                expected_snapshot_sha=snap1_sha,
            )
        # Round 12 Blocker #3: FP32 Native vs BF16 graft AND mismatched code_sha256 MUST FAIL CLOSED!
        with pytest.raises(RuntimeError, match="dtype='fp32'"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [{**base_m_gr, "dtype": "bf16"}], "grep": [{**base_m_grep, "dtype": "bf16"}]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        with pytest.raises(RuntimeError, match="code_sha256"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [{**base_m_gr, "code_sha256": code2_sha}], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        # Round 8 Blocker #2: Native live MUST reject stock_onnx (requires stock_torch_fp32 parity with iface_time_replay!)
        with pytest.raises(RuntimeError, match="stock_torch_fp32"):
            _validate_registered_role_metas(
                arm_metas={"nat": [{**base_m_nat, "mode": "stock_onnx"}], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        # Round 6 regressions: dtype mismatch between live/replay, nominal ensemble dump mismatch, and symlink alias collision
        with pytest.raises(RuntimeError, match="mismatch on dtype"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [{**base_m_grep, "dtype": "bf16"}]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        torch.save({**nom_blob, "extra_ckpts_sha256": ["extra_nom"]}, ndir / "ens_nom.pt")
        with pytest.raises(RuntimeError, match="extra_ckpts_sha256 mismatch"):
            _analyze_dump_pair(kdir / f"{sid}.pt", ndir / "ens_nom.pt", expected_scene_id=sid, expected_kick=kp)
        import os as _os_sym, subprocess as _sub_sym
        real_d = Path(td) / "real_replay"
        real_d.mkdir()
        (real_d / "clipgt-s.pt").write_bytes(b"keep")
        sym_d = Path(td) / "sym_dump"
        sym_d.symlink_to(real_d)
        runner_sh = Path(__file__).resolve().parents[1] / "run_homotopy_alpasim.sh"
        standalone_root = Path(__file__).resolve().parents[3]
        sample_dev = next(iter(load_protected_splits()["m0_20"]))
        sym_env = dict(
            _os_sym.environ,
            HOMOTOPY_CODE_ROOT=str(standalone_root),
            HOMOTOPY_OUT_ROOT=str(Path(td) / "runs_sym"),
            G55_ALPASIM_DIR=str(standalone_root / "manifests"),
            HOMOTOPY_REPLAY_DIR=str(real_d),
            HOMOTOPY_DUMP_DIR=str(sym_d),
        )
        p_sym = _sub_sym.run(["bash", str(runner_sh), "0", "sym_test", sample_dev, "iface_time_replay"], capture_output=True, text=True, env=sym_env, check=False)
        assert p_sym.returncode != 0 and "same physical path" in p_sym.stderr
        assert (real_d / "clipgt-s.pt").is_file(), "Symlink alias guard failed to protect replay source!"
        # Ensemble live graft, raw rig_canon, masquerade, different seed, and duplicate arms all fail closed
        with pytest.raises(RuntimeError, match="single-ckpt modelview"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [{**base_m_gr, "extra_ckpts_sha256": ["extra"]}], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        with pytest.raises(RuntimeError, match="single-ckpt modelview"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [{**base_m_gr, "rig_canon": "none"}], "grep": [{**base_m_grep, "rig_canon": "none"}]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        with pytest.raises(RuntimeError, match="ext_mode=replay"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [base_m_gr]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        with pytest.raises(RuntimeError, match="mismatch on ckpt_sha256"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [{**base_m_grep, "ckpt_sha256": s42_sha}]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        with pytest.raises(RuntimeError, match="4 distinct arm names"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [base_m_gr]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="gr",
            )
        ak_txt = (Path(__file__).resolve().parents[3] / "scripts" / "analyze_kick_recovery.py").read_text(encoding="utf-8")
        assert 'choices=["dev_60", "val"]' in ak_txt and "--allow-final-exam-split" in ak_txt

        # Round 7 & 9 regressions: conditioning MUST lock to archived Native 48-scene manifest (rejecting graft & >2 fresh diff)
        from scripts.analyze_kick_recovery import _load_registered_native_pass48, _validate_registered_conditioning

        locked48 = _load_registered_native_pass48()
        assert len(locked48) == 48
        got_cond, cond_aud = _validate_registered_conditioning(
            condition_on_nominal="nom_nat",
            native_arm="nat",
            dump_spec_map=dmap,
            fresh_native_pass_scenes=list(locked48),
        )
        assert got_cond == locked48 and cond_aud["sym_diff_count"] == 0
        # 1 borderline ONNX-vs-PyTorch scene flip still locks conditioning to exact archived 48 scenes & logs diff!
        got_cond_1, cond_aud_1 = _validate_registered_conditioning(
            condition_on_nominal="nom_nat",
            native_arm="nat",
            dump_spec_map=dmap,
            fresh_native_pass_scenes=locked48[:-1],
        )
        assert got_cond_1 == locked48 and cond_aud_1["sym_diff_count"] == 1 and len(cond_aud_1["dropped_vs_locked48"]) == 1
        # Reject graft nominal conditioning even if passing scenes happened to match
        with pytest.raises(RuntimeError, match="must be the Native nominal arm"):
            _validate_registered_conditioning(
                condition_on_nominal="nom_gr",
                native_arm="nat",
                dump_spec_map=dmap,
                fresh_native_pass_scenes=list(locked48),
            )
        # Reject corrupted nominal run (>2 symmetric diff vs locked 48 manifest)
        with pytest.raises(RuntimeError, match="diverges excessively"):
            _validate_registered_conditioning(
                condition_on_nominal="nom_nat",
                native_arm="nat",
                dump_spec_map=dmap,
                fresh_native_pass_scenes=locked48[:-3],
            )
        dev60_all = sorted(set(load_protected_splits()["dev_60_rem"]) | set(load_protected_splits()["m0_20"]))
        non_pass_scenes = [s for s in dev60_all if s not in set(locked48)][:2]
        swapped48 = sorted(locked48[:-2] + non_pass_scenes)
        assert len(swapped48) == 48  # sym_diff == 4 (>2)
        with pytest.raises(RuntimeError, match="diverges excessively"):
            _validate_registered_conditioning(
                condition_on_nominal="nom_nat",
                native_arm="nat",
                dump_spec_map=dmap,
                fresh_native_pass_scenes=swapped48,
            )

        # Round 27 Blocker #1: raw validation records checked against protected splits BEFORE indexing or ego_kin baseline!
        from experiments.vision_bridge_bench.train_scaled_bridge import _validate_raw_val_records

        prot_val_sid = sorted(load_protected_splits()["val"])[0]
        with pytest.raises(RuntimeError, match="protected eval split"):
            _validate_raw_val_records(
                [{"scene_id": prot_val_sid}],
                [{"scene_id": "pai-safe-val5"}],
                allow_custom_val=True,
            )
        with pytest.raises(RuntimeError, match="overlapped train"):
            _validate_raw_val_records(
                [{"scene_id": "pai-overlap-1"}],
                [{"scene_id": "pai-safe-val5"}],
                train_sids=["clipgt-overlap-1"],
                allow_custom_val=True,
            )

        # Round 27 Blocker #2: Wave C pins & verifies SHA-256 of ALL 16 inputs (2 policies, 10 chunks, val bundle, 3 parents)
        from scripts.launch_colab_wave import WAVE_C_EXPECTED_SHA256, _build_wave_c_script

        assert len(WAVE_C_EXPECTED_SHA256) == 16
        wc_script = _build_wave_c_script("blob_x", "sha_x")
        for fn, sha_val in WAVE_C_EXPECTED_SHA256.items():
            assert fn in wc_script and sha_val in wc_script, f"Wave C script missing pinned SHA for {fn}"
        assert "sha256_file(dst) == want" in wc_script and "raise RuntimeError" in wc_script

        # Round 27 Blocker #3: colliding serialized comparison keys (`a` vs `b_vs_c` and `a_vs_b` vs `c`) MUST fail closed!
        from scripts.analyze_kick_recovery import _validate_comparison_pairs

        with pytest.raises(RuntimeError, match="Comparison key collision"):
            _validate_comparison_pairs([("a", "b_vs_c"), ("a_vs_b", "c")])
        with pytest.raises(RuntimeError, match="Comparison key collision"):
            _evaluate_registered_adjudication(
                comps_all={},
                comps_cond={},
                traj_all={},
                traj_cond={},
                cs_comps_all={},
                cs_comps_cond={},
                native_arm="a",
                native_replay_arm="b_vs_c",
                graft_arm="a_vs_b",
                graft_replay_arm="c",
            )

        # Round 28 Blocker #1: 9e-5 rad/m curvature leakage outside kick pulse (0.081 m/s^2 at 30 m/s) AND active-pulse
        # residual > 1e-6 MUST fail closed!
        leak_cmd_k = realized_cmd_k.astype(np.float64).copy()
        leak_cmd_k[38:68] += 9e-5
        torch.save({**k_blob, "cmd_curvature": leak_cmd_k}, kdir / "r28_leak_post.pt")
        with pytest.raises(RuntimeError, match="Off-kick curvature contamination"):
            _analyze_dump_pair(kdir / "r28_leak_post.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        bad_act_cmd_k = realized_cmd_k.astype(np.float64).copy()
        bad_act_cmd_k[32] += 5e-5
        torch.save({**k_blob, "cmd_curvature": bad_act_cmd_k}, kdir / "r28_bad_pulse.pt")
        with pytest.raises(RuntimeError, match="Realized kick delta mismatch"):
            _analyze_dump_pair(kdir / "r28_bad_pulse.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 28 Blocker #2: JSON null (None) or malformed short digest for code_sha256 MUST fail closed across all arms!
        with pytest.raises(RuntimeError, match="Invalid SHA-256 digest"):
            _validate_registered_role_metas(
                arm_metas={
                    "nat": [{**base_m_nat, "code_sha256": None}],
                    "nrep": [{**base_m_nrep, "code_sha256": None}],
                    "gr": [{**base_m_gr, "code_sha256": None}],
                    "grep": [{**base_m_grep, "code_sha256": None}],
                },
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
                nom_arm_metas={"nom_nat": [{**base_m_nat, "code_sha256": None}], "nom_gr": [{**base_m_gr, "code_sha256": None}]},
            )
        with pytest.raises(RuntimeError, match="Invalid SHA-256 digest"):
            _validate_registered_role_metas(
                arm_metas={
                    "nat": [{**base_m_nat, "code_sha256": "not_a_64_hex_sha"}],
                    "nrep": [{**base_m_nrep, "code_sha256": "not_a_64_hex_sha"}],
                    "gr": [{**base_m_gr, "code_sha256": "not_a_64_hex_sha"}],
                    "grep": [{**base_m_grep, "code_sha256": "not_a_64_hex_sha"}],
                },
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )

        # Round 29 Blocker #1: empty expected_graft_ckpt_sha MUST NEVER disable checkpoint verification (both analyzer & staging!)
        from scripts.eval_cube_alpasim import _stage_ckpt_to_cube

        with pytest.raises(RuntimeError, match="Invalid SHA-256 digest.*expected_graft_ckpt_sha"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
                expected_graft_ckpt_sha="",
            )
        with pytest.raises(ValueError, match="Invalid SHA-256 digest"):
            _stage_ckpt_to_cube("vision_graft_bench/fake.pt", "")

        # Round 29 Blocker #2: warmup parity (repeat vs zero) MUST fail closed in role metas, replay loaders, AND dump/meta reconciliation!
        with pytest.raises(RuntimeError, match="mismatch on warmup"):
            _validate_registered_role_metas(
                arm_metas={"nat": [{**base_m_nat, "warmup": "repeat"}], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        with pytest.raises(RuntimeError, match="warmup='zero'"):
            _validate_registered_role_metas(
                arm_metas={
                    "nat": [{**base_m_nat, "warmup": "repeat"}],
                    "nrep": [{**base_m_nrep, "warmup": "repeat"}],
                    "gr": [{**base_m_gr, "warmup": "repeat"}],
                    "grep": [{**base_m_grep, "warmup": "repeat"}],
                },
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        from scripts.analyze_kick_recovery import _reconcile_dump_with_meta

        with pytest.raises(RuntimeError, match="warmup_mode vs warmup"):
            _reconcile_dump_with_meta(
                {**common_prov, "encoder_dtype": "fp16", "warmup_mode": "repeat"},
                {**base_m_gr, "cadence": "single_phase", "policy_pt_sha256": common_prov["policy_pt_sha256"], "warmup": "zero"},
                kdir / f"{sid}.pt",
            )
        torch.save({**k_blob, "warmup_mode": "repeat"}, kdir / "r29_wm_rep.pt")
        with pytest.raises(RuntimeError, match="warmup_mode must be 'zero'"):
            _analyze_dump_pair(kdir / "r29_wm_rep.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**base_native_nom, "scene_id": "clipgt-wmrep", "warmup_mode": "repeat"}, kdir / "clipgt-wmrep.pt")
        with pytest.raises(RuntimeError, match="warmup_mode mismatch"):
            load_replay_z_nat(kdir, "clipgt-wmrep", want_warmup_mode="zero")
        torch.save({**base_bridge_nom, "scene_id": "clipgt-ewmrep", "warmup_mode": "repeat"}, kdir / "clipgt-ewmrep.pt")
        with pytest.raises(RuntimeError, match="warmup_mode mismatch"):
            load_replay_ext(kdir, "clipgt-ewmrep", want_tokens=64, want_dim=1024, want_cadence="single_phase", want_warmup_mode="zero")

        # Round 30 Blocker #1: terminal OLS velocity uses egomotion timestamps `ets_k`, NOT camera timestamps `ts_k`!
        # Construct valid cadence grids where camera dt=101ms over [95..100] (extrap=0.5960 <= 0.6000) while
        # egomotion dt=99ms over [95..100] (extrap=0.6040 > 0.6000) -> MUST earn 0.0 return!
        ts_r30 = ts.copy()
        ets_r30 = ts.copy()
        dts_r30 = ts.copy()
        for idx_i in range(96, 101):
            ts_r30[idx_i] = ts_r30[idx_i - 1] + 101_000
            ets_r30[idx_i] = ets_r30[idx_i - 1] + 99_000
            dts_r30[idx_i] = max(ts_r30[idx_i], ets_r30[idx_i])
        for idx_i in range(101, T):
            ts_r30[idx_i] = ts_r30[idx_i - 1] + 100_000
            ets_r30[idx_i] = ets_r30[idx_i - 1] + 100_000
            dts_r30[idx_i] = dts_r30[idx_i - 1] + 100_000
        # peak = 0.80 -> 0.75 * peak = 0.6000; over [95..100] y rises from 0.10 to 0.20 (+0.10m over 0.495s ego vs 0.505s cam):
        # cam slope = 0.10/0.505 = 0.19802 -> 0.20 + 2*0.19802 = 0.59604 <= 0.6000;
        # ego slope = 0.10/0.495 = 0.20202 -> 0.20 + 2*0.20202 = 0.60404 > 0.6000!
        r30_pose = nom_pose.copy()
        r30_pose[38:55, 1] = want_sgn * 0.80
        r30_pose[55:95, 1] = want_sgn * 0.10
        r30_pose[95:101, 1] = want_sgn * np.linspace(0.10, 0.20, 6)
        r30_pose[101:, 1] = want_sgn * 0.20
        torch.save({**k_blob, "ego_pose_xyyaw": r30_pose, "ts_wide_us": ts_r30, "ts_ego_us": ets_r30, "drive_time_now_us": dts_r30}, kdir / "r30_ets.pt")
        torch.save({**nom_blob, "ts_wide_us": ts_r30, "ts_ego_us": ets_r30, "drive_time_now_us": dts_r30}, ndir / "r30_ets.pt")
        r30_res = _analyze_dump_pair(kdir / "r30_ets.pt", ndir / "r30_ets.pt", expected_scene_id=sid, expected_kick=kp)
        assert r30_res["abs_lat_err_return_m"] == 0.0

        # Round 30 Blocker #2: replay with sustained 9e-5 raw lateral action discrepancy MUST fail closed (exact float32 parity!)
        rep9e5_act = nom_act.copy()
        rep9e5_act[31:, 0] += np.float32(want_sgn * 9e-5)
        rep9e5_lat = (-rep9e5_act[:, 0]).astype(np.float32)
        rep9e5_a, rep9e5_k = _reconstruct_action_step(rep9e5_act, speed)
        rep9e5_cmd_k = rep9e5_k + np.where(ka, want_sgn * (1.5 / 100.0), 0.0)
        torch.save(
            {
                **k_blob,
                "ext_mode": "replay",
                "action_used": rep9e5_act,
                "policy_lat_accel": rep9e5_lat,
                "policy_accel": rep9e5_a,
                "cmd_accel": rep9e5_a,
                "policy_curvature": rep9e5_k,
                "cmd_curvature": rep9e5_cmd_k,
            },
            kdir / "r30_rep9e5.pt",
        )
        with pytest.raises(RuntimeError, match="exact float32 parity required"):
            _analyze_dump_pair(kdir / "r30_rep9e5.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)

        # Round 30 Blocker #3: openpilot_code_sha256 mismatch across arms or dump-vs-meta MUST fail closed!
        with pytest.raises(RuntimeError, match="openpilot_code_sha256"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [{**base_m_gr, "openpilot_code_sha256": op2_sha}], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        with pytest.raises(RuntimeError, match="openpilot_code_sha256"):
            _reconcile_dump_with_meta(
                {**common_prov, "encoder_dtype": "fp16", "openpilot_code_sha256": op2_sha},
                {**base_m_gr, "cadence": "single_phase", "policy_pt_sha256": common_prov["policy_pt_sha256"]},
                kdir / f"{sid}.pt",
            )
        assert '"openpilot_code_sha256"' in runner_txt and 'openpilot_model/op011.py' in runner_txt

        # Round 31 Blocker: content-addressed immutable code snapshots prevent concurrent-launch overwrite,
        # driver & launcher compute identical experiments code_sha256, and dump-vs-meta code_sha256 mismatch fails closed!
        from experiments.vision_bridge_bench.homotopy_driver import _compute_experiments_code_sha256 as drv_code_sha
        from scripts.eval_cube_alpasim import (
            _compute_experiments_code_sha256 as eval_code_sha,
            _content_addressed_remote_code_dir,
        )

        assert drv_code_sha() == eval_code_sha(standalone_root)
        dir_rev_a = _content_addressed_remote_code_dir("v1", code1_sha)
        dir_rev_b = _content_addressed_remote_code_dir("v1", code2_sha)
        assert dir_rev_a != dir_rev_b and code1_sha[:16] in dir_rev_a and code2_sha[:16] in dir_rev_b
        with pytest.raises(RuntimeError, match="code_sha256"):
            _reconcile_dump_with_meta(
                {**common_prov, "encoder_dtype": "fp16", "code_sha256": code2_sha},
                {**base_m_gr, "cadence": "single_phase", "policy_pt_sha256": common_prov["policy_pt_sha256"], "code_sha256": code1_sha},
                kdir / f"{sid}.pt",
            )
        assert "HOMOTOPY_EXPECTED_CODE_SHA256" in runner_txt and "Post-run code_sha256 mutation detected" in runner_txt

        # Round 32 Blocker #1: same-basename checkpoints (`a/final.pt` vs `b/final.pt`) map to distinct digest-addressed
        # remote paths, and runner verifies HOMOTOPY_EXPECTED_CKPT_SHA256 before launch and after completion!
        from scripts.eval_cube_alpasim import _content_addressed_remote_ckpt_path

        rp_a = _content_addressed_remote_ckpt_path("dir_a/final.pt", s7_sha)
        rp_b = _content_addressed_remote_ckpt_path("dir_b/final.pt", s42_sha)
        assert rp_a != rp_b and s7_sha[:16] in rp_a and s42_sha[:16] in rp_b
        assert "HOMOTOPY_EXPECTED_CKPT_SHA256" in runner_txt and "Post-run ckpt_sha256 mutation detected" in runner_txt

        # Round 32 Blocker #2: primary "PASS" verdict is reserved strictly for registered s7 + registered kick;
        # secondary seeds and recalibrated kicks are labeled explicitly with actual ckpt SHA and registration status!
        adj_sec = _evaluate_registered_adjudication(
            comps_all=ok_scores,
            comps_cond=ok_scores,
            traj_all={"nat": fake_cs_pass, "gr": fake_cs_pass},
            traj_cond={"nat": fake_cs_pass, "gr": fake_cs_pass},
            cs_comps_all=fake_vs_rep_pass,
            cs_comps_cond=fake_vs_rep_pass,
            native_arm="nat",
            native_replay_arm="nat_rep",
            graft_arm="gr",
            graft_replay_arm="gr_rep",
            graft_ckpt_sha256=s42_sha,
            is_registered_kick=True,
        )
        assert adj_sec["verdict"] == "SECONDARY_SEED_PASS"
        assert adj_sec["graft_ckpt_sha256"] == s42_sha
        assert adj_sec["is_registered_primary_ckpt"] is False and adj_sec["is_registered_primary_exam"] is False
        adj_recal = _evaluate_registered_adjudication(
            comps_all=ok_scores,
            comps_cond=ok_scores,
            traj_all={"nat": fake_cs_pass, "gr": fake_cs_pass},
            traj_cond={"nat": fake_cs_pass, "gr": fake_cs_pass},
            cs_comps_all=fake_vs_rep_pass,
            cs_comps_cond=fake_vs_rep_pass,
            native_arm="nat",
            native_replay_arm="nat_rep",
            graft_arm="gr",
            graft_replay_arm="gr_rep",
            graft_ckpt_sha256=s7_sha,
            is_registered_kick=False,
        )
        assert adj_recal["verdict"] == "RECALIBRATED_KICK_PASS" and adj_recal["is_registered_kick"] is False

        # Round 33 Blocker: missing or mismatched frozen V-JEPA 2 encoder_weights_sha256 MUST fail closed
        # across paired dumps, role metadata, nominal metadata, AND replay ext loader!
        torch.save({**k_blob, "encoder_weights_sha256": enc_bad_sha}, kdir / "r33_bad_enc.pt")
        with pytest.raises(RuntimeError, match="encoder_weights_sha256 mismatch"):
            _analyze_dump_pair(kdir / "r33_bad_enc.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        with pytest.raises(RuntimeError, match="encoder_weights_sha256"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [{**base_m_gr, "encoder_weights_sha256": enc_bad_sha}], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
            )
        with pytest.raises(RuntimeError, match="encoder_weights_sha256"):
            _validate_registered_role_metas(
                arm_metas={"nat": [base_m_nat], "nrep": [base_m_nrep], "gr": [base_m_gr], "grep": [base_m_grep]},
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
                nom_arm_metas={"nom_nat": [base_m_nat], "nom_gr": [{**base_m_gr, "encoder_weights_sha256": enc_bad_sha}]},
            )
        torch.save({**base_bridge_nom, "scene_id": "clipgt-badenc", "encoder_weights_sha256": enc_bad_sha}, kdir / "clipgt-badenc.pt")
        with pytest.raises(RuntimeError, match="encoder_weights_sha256 mismatch"):
            load_replay_ext(kdir, "clipgt-badenc", want_tokens=64, want_dim=1024, want_cadence="single_phase", want_encoder_weights_sha=enc_sha)
        assert '"encoder_weights_sha256"' in runner_txt and enc_sha in runner_txt

        # Round 34 Blocker #1: uniformly wrong frozen policy_pt_sha256 (e.g. "1"*64 across ALL 6 arms!) MUST fail closed!
        wrong_pol = "1" * 64
        with pytest.raises(RuntimeError, match="pinned Springbok policy_pt_sha256"):
            _validate_registered_role_metas(
                arm_metas={
                    "nat": [{**base_m_nat, "policy_pt_sha256": wrong_pol}],
                    "nrep": [{**base_m_nrep, "policy_pt_sha256": wrong_pol}],
                    "gr": [{**base_m_gr, "policy_pt_sha256": wrong_pol}],
                    "grep": [{**base_m_grep, "policy_pt_sha256": wrong_pol}],
                },
                dump_spec_map=dmap,
                native_arm="nat",
                native_replay_arm="nrep",
                graft_arm="gr",
                graft_replay_arm="grep",
                nom_arm_metas={
                    "nom_nat": [{**base_m_nat, "policy_pt_sha256": wrong_pol}],
                    "nom_gr": [{**base_m_gr, "policy_pt_sha256": wrong_pol}],
                },
            )

        # Round 34 Blocker #2: ZERO `assert` statements in run_homotopy_alpasim.sh / eval_cube_alpasim.py, and
        # stale cache reuse MUST STILL BE REJECTED under PYTHONOPTIMIZE=1!
        assert "\nassert " not in runner_txt and "    assert " not in runner_txt
        eval_txt = (standalone_root / "scripts" / "eval_cube_alpasim.py").read_text(encoding="utf-8")
        assert "assert " not in eval_txt
        opt_out = Path(td) / "runs_opt"
        opt_run = opt_out / "opt_stale"
        (opt_run / "sim" / "aggregate").mkdir(parents=True)
        (opt_run / "sim" / "aggregate" / "results-summary.json").write_text(
            _json2.dumps({"rollouts": [{"clipgt_id": sample_dev, "score": 0.99}]})
        )
        (opt_run / "run_meta.json").write_text(_json2.dumps({"ckpt_sha256": "0" * 64, "scenes": [sample_dev]}))
        opt_env = dict(
            _os_sym.environ,
            PYTHONOPTIMIZE="1",
            HOMOTOPY_CODE_ROOT=str(standalone_root),
            HOMOTOPY_OUT_ROOT=str(opt_out),
            G55_ALPASIM_DIR=str(standalone_root / "manifests"),
        )
        p_opt = _sub_sym.run(["bash", str(runner_sh), "0", "opt_stale", sample_dev, "stock_onnx"], capture_output=True, text=True, env=opt_env, check=False)
        assert p_opt.returncode != 0
        assert not (opt_run / "run_meta.json").exists(), "PYTHONOPTIMIZE=1 bypassed stale cache rejection!"

        # Round 35 Blocker: actually execute both generated remote verifier commands with matching (rc=0) AND mismatching (rc=1) digests!
        from scripts.eval_cube_alpasim import VERIFY_REMOTE_CODE_PY, VERIFY_REMOTE_FILE_PY

        real_code_sha = eval_code_sha(standalone_root)
        p_code_ok = _sub_sym.run(
            ["python3", "-O", "-c", VERIFY_REMOTE_CODE_PY, str(standalone_root), real_code_sha],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_code_ok.returncode == 0, f"VERIFY_REMOTE_CODE_PY failed on matching digest: {p_code_ok.stderr}"
        p_code_bad = _sub_sym.run(
            ["python3", "-O", "-c", VERIFY_REMOTE_CODE_PY, str(standalone_root), "0" * 64],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_code_bad.returncode == 1 and "mismatch" in p_code_bad.stderr
        tmp_f = Path(td) / "dummy_ckpt.pt"
        tmp_f.write_bytes(b"checkpoint-bytes-test")
        tmp_f_sha = _hl2.sha256(tmp_f.read_bytes()).hexdigest()
        p_file_ok = _sub_sym.run(
            ["python3", "-O", "-c", VERIFY_REMOTE_FILE_PY, str(tmp_f), tmp_f_sha],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_file_ok.returncode == 0, f"VERIFY_REMOTE_FILE_PY failed on matching digest: {p_file_ok.stderr}"
        p_file_bad = _sub_sym.run(
            ["python3", "-O", "-c", VERIFY_REMOTE_FILE_PY, str(tmp_f), "0" * 64],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_file_bad.returncode == 1 and "mismatch" in p_file_bad.stderr

        # Round 36 Blocker #1: Native ONNX/slices digests verified at driver load, post-run, and offline dump-vs-meta reconciliation!
        nat_k_blob = {
            **k_blob,
            "mode": "stock_torch_fp32",
            "alpha": 0.0,
            "ckpt_sha256": "",
            "encoder_revision": "",
            "encoder_weights_sha256": "",
            "encoder_dtype": "",
            "onnx_sha256": onnx1_sha,
            "slices_sha256": sl1_sha,
        }
        nat_n_blob = {
            **nom_blob,
            "mode": "stock_torch_fp32",
            "alpha": 0.0,
            "ckpt_sha256": "",
            "encoder_revision": "",
            "encoder_weights_sha256": "",
            "encoder_dtype": "",
            "onnx_sha256": onnx1_sha,
            "slices_sha256": sl1_sha,
        }
        torch.save(nat_k_blob, kdir / "r36_nat_ok.pt")
        torch.save(nat_n_blob, ndir / "r36_nat_ok.pt")
        _analyze_dump_pair(kdir / "r36_nat_ok.pt", ndir / "r36_nat_ok.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**nat_k_blob, "onnx_sha256": "0" * 64}, kdir / "r36_nat_bad_onnx.pt")
        with pytest.raises(RuntimeError, match="onnx/slices mismatch"):
            _analyze_dump_pair(kdir / "r36_nat_bad_onnx.pt", ndir / "r36_nat_ok.pt", expected_scene_id=sid, expected_kick=kp)
        with pytest.raises(RuntimeError, match="Dump/run_meta mismatch on onnx_sha256"):
            _reconcile_dump_with_meta(
                {**nat_k_blob, "onnx_sha256": "0" * 64},
                {**base_m_nat, "cadence": "single_phase", "ext_mode": "matched"},
                kdir / "r36_nat_bad_onnx.pt",
            )
        assert "Post-run {meta_k} mutation detected" in runner_txt and "Post-run replay_dir_sha256 mutation detected" in runner_txt
        assert "Native ONNX SHA-256 mismatch at driver load" in drv_txt

        # Round 36 Blocker #2: per-run input SHA-256 verification inside train_scaled_bridge.py rejects replaced policies/chunks,
        # and Wave C passes expected-input-shas-json + policy/point_policy/init_ckpt SHAs + --no-nvme-policy-fallback on every run!
        from experiments.vision_bridge_bench.train_scaled_bridge import _load_expected_input_shas, _verify_expected_file_sha256

        assert _verify_expected_file_sha256(tmp_f, tmp_f_sha, "policy_pt") == tmp_f_sha
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            _verify_expected_file_sha256(tmp_f, "0" * 64, "policy_pt")
        shas_json_p = Path(td) / "exp_shas.json"
        shas_json_p.write_text(_json2.dumps({"policy.pt": tmp_f_sha}))
        assert _load_expected_input_shas(str(shas_json_p)) == {"policy.pt": tmp_f_sha}
        for flag in (
            "--expected-input-shas-json",
            "--expected-policy-sha256",
            "--expected-point-policy-sha256",
            "--expected-init-ckpt-sha256",
            "--no-nvme-policy-fallback",
        ):
            assert flag in wc_script, f"Wave C run_cont missing per-run provenance flag {flag}"

        # Round 37 & 39 Blockers: quoted OR trailing-newline scene IDs for ALL 4 protected splits MUST fail closed BEFORE lock!
        prot_map = load_protected_splits()
        for sp_name in ("val", "vault", "dev_sel", "decision_v2"):
            raw_prot = sorted(prot_map[sp_name])[0]
            for tag_v, bad_sid in (("q", f'"{raw_prot}"'), ("nl", f"{raw_prot}\n")):
                q_env = dict(
                    _os_sym.environ,
                    HOMOTOPY_CODE_ROOT=str(standalone_root),
                    HOMOTOPY_OUT_ROOT=str(Path(td) / f"runs_{tag_v}_{sp_name}"),
                    G55_ALPASIM_DIR=str(standalone_root / "manifests"),
                )
                p_q = _sub_sym.run(
                    ["bash", str(runner_sh), "0", f"{tag_v}_{sp_name}", bad_sid, "stock_onnx"],
                    capture_output=True,
                    text=True,
                    env=q_env,
                    check=False,
                )
                assert p_q.returncode != 0 and "noncanonical scene ID" in p_q.stderr, f"Bad {tag_v} {sp_name} bypassed guard: {p_q.stderr}"

        # Round 37 Blocker #2: empty `{}` or incomplete `--expected-input-shas-json` MUST fail closed!
        from experiments.vision_bridge_bench.train_scaled_bridge import _resolve_expected_input_sha

        with pytest.raises(RuntimeError, match="non-empty dict"):
            _load_expected_input_shas("{}")
        with pytest.raises(RuntimeError, match="Missing required SHA-256 entry"):
            _resolve_expected_input_sha({"policy.pt": tmp_f_sha}, "pai_mv_chunk_0001.pt")
        # Round 38 Blocker: parsing the full 16-entry (>1.5 KB) inline Wave C JSON map must NOT trigger ENAMETOOLONG!
        wc_inline_json = _json2.dumps(WAVE_C_EXPECTED_SHA256, sort_keys=True)
        assert len(wc_inline_json) > 1000
        assert _load_expected_input_shas(wc_inline_json) == WAVE_C_EXPECTED_SHA256

        # Round 40 Blocker: trajectory clearing registered 0.75*peak_abs_post hold & 2s extrapolation (+0.09 -> +0.50 -> -0.25)
        # MUST earn its registered conservative return (0.070 m), NOT 0.000 m from an unregistered excursion extrapolation gate!
        r40_pose = nom_pose.copy()
        r40_pose[30, 1] = want_sgn * 0.09
        r40_pose[31:55, 1] = want_sgn * 0.50
        r40_pose[55:, 1] = -want_sgn * 0.25
        torch.save({**k_blob, "ego_pose_xyyaw": r40_pose}, kdir / "r40_reg_parity.pt")
        r40_res = _analyze_dump_pair(kdir / "r40_reg_parity.pt", ndir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        assert abs(r40_res["abs_lat_err_return_m"] - 0.070) < 1e-6


def test_milestone26_proper_10hz_dual_phase_and_robust_gates() -> None:
    """Milestone 2.6 invariants: bit-exact 10 Hz dual_phase streaming vs replay parity, hidden 5 Hz hold detection,
    outlier-proof nonparametric curvature sign test, and adversarial zero-false-pass verification of parallel-lane stabilization."""
    import os as _os26
    import subprocess as _sub26
    import sys as _sys26
    import tempfile

    from experiments.vision_bridge_bench.canonical_encoders import EncoderSpec, Streaming10HzTo5HzBuffer
    from experiments.vision_bridge_bench.homotopy_driver import (
        KickPulse,
        sample_5hz_window_from_10hz,
    )
    from experiments.vision_bridge_bench.split_guard import load_protected_splits
    from scripts.analyze_kick_recovery import (
        _analyze_dump_pair,
        _exact_sign_test,
        _reconstruct_action_step,
        _validate_cross_arm_dual_phase_activity,
    )

    # 1. Bit-exact 0.0 float32 parity between live Streaming10HzTo5HzBuffer(cadence='dual_phase')
    #    and sample_5hz_window_from_10hz(dumped_ext_10hz_live[:t+1]) across 30 ticks including full warmup!
    class _DetFakeEncoder:
        spec = EncoderSpec(
            name="fake_10hz",
            backbone="vjepa2",
            wh=(16, 16),
            grid_hw=(2, 2),
            ext_dim=8,
            use_tele=False,
            temporal_mode="4f",
            pooled_4x8=False,
        )

        def encode_5hz_step(self, w_hist, t_hist, prev_s):
            # Deterministic nonlinear function of the 4-frame 5 Hz history
            arr = np.stack([w_hist[max(0, len(w_hist) - 1 - k)] for k in (3, 2, 1, 0)], axis=0)
            vals = np.array([float(arr[i].mean()) * (i + 1.0) for i in range(4)], dtype=np.float32)
            toks = np.broadcast_to(vals[:, None], (4, 8)).copy()
            return toks, None

    enc = _DetFakeEncoder()
    buf = Streaming10HzTo5HzBuffer(enc, cadence="dual_phase", n_frames=N_FRAMES)
    dumped_10hz: list[np.ndarray] = []
    live_wins: list[np.ndarray] = []
    for t in range(30):
        frame = np.full((16, 16, 3), fill_value=(t * 7 + 3) % 255, dtype=np.uint8)
        w_live = buf.push_10hz(frame, None)
        live_wins.append(w_live.copy())
        dumped_10hz.append(w_live[-1].copy())
    assert buf.encode_calls == 30, f"dual_phase must encode on EVERY 10 Hz tick, got {buf.encode_calls}"
    ext_10hz_arr = np.stack(dumped_10hz, axis=0)
    for t in range(30):
        w_rep = sample_5hz_window_from_10hz(ext_10hz_arr[: t + 1], N_FRAMES, warmup_mode="zero")
        assert np.array_equal(live_wins[t], w_rep), f"Bit-exact 10 Hz dual_phase replay mismatch at tick {t}"
    # Verify odd ticks differ from even ticks (true 10 Hz updates, NOT 5 Hz hold!)
    odd_even_diffs = [float(np.max(np.abs(live_wins[2 * k + 1][-1] - live_wins[2 * k][-1]))) for k in range(15)]
    assert all(d > 1e-4 for d in odd_even_diffs), f"dual_phase failed to update on odd ticks: {odd_even_diffs}"

    # 2. Hidden 5 Hz hold OR single-tick glitch under a dual_phase label MUST fail closed!
    good_ps = {f"s{i}": {"n_moving_pairs_kicked": 40, "n_moving_pairs_nom": 40, "odd_even_active_frac_kicked": 0.95, "odd_even_active_frac_nom": 0.95} for i in range(10)}
    fake_5hz_ps = {f"s{i}": {"n_moving_pairs_kicked": 40, "n_moving_pairs_nom": 40, "odd_even_active_frac_kicked": 0.0, "odd_even_active_frac_nom": 0.0} for i in range(10)}
    glitch_1tick_ps = {f"s{i}": {"n_moving_pairs_kicked": 40, "n_moving_pairs_nom": 40, "odd_even_active_frac_kicked": 0.025, "odd_even_active_frac_nom": 0.025} for i in range(10)}
    _validate_cross_arm_dual_phase_activity({"nat": good_ps, "gr": good_ps}, list(good_ps))
    with pytest.raises(RuntimeError, match="Dual-phase 10 Hz dynamic activity violation"):
        _validate_cross_arm_dual_phase_activity({"nat": good_ps, "gr": fake_5hz_ps}, list(good_ps))
    with pytest.raises(RuntimeError, match="Dual-phase 10 Hz dynamic activity violation"):
        _validate_cross_arm_dual_phase_activity({"nat": good_ps, "gr": glitch_1tick_ps}, list(good_ps))

    # 2b. Single-phase run can NEVER emit registered primary PASS verdict!
    from scripts.analyze_kick_recovery import _evaluate_registered_adjudication

    ok_sc = {"nat_vs_nrep": {"score_boot": {"mean_diff": 0.4, "p_signflip_perm": 1e-4}}, "gr_vs_grep": {"score_boot": {"mean_diff": 0.3, "p_signflip_perm": 1e-4}}}
    ok_tj = {
        "nat": {"primary_counter_lat_accel_3s_vs_zero": {"mean_diff": 0.4, "p_signflip_perm": 1e-4}, "secondary_counter_curv_3s_sign_vs_zero": {"median_diff": 0.002, "p_sign": 1e-6}},
        "gr": {"primary_counter_lat_accel_3s_vs_zero": {"mean_diff": 0.3, "p_signflip_perm": 1e-4}, "secondary_counter_curv_3s_sign_vs_zero": {"median_diff": 0.002, "p_sign": 1e-6}},
    }
    ok_cs = {
        "nat_vs_nrep": {"primary_counter_lat_accel_3s": {"mean_diff": 0.4, "p_signflip_perm": 1e-4}, "secondary_counter_curv_3s_sign": {"median_diff": 0.002, "p_sign": 1e-6}, "coupled_score_gain": {"mean_diff": 0.35, "p_signflip_perm": 1e-4}, "post_kick_abs_lat_err_reduction_m": {"mean_diff": 1.0, "p_signflip_perm": 1e-4}},
        "gr_vs_grep": {"primary_counter_lat_accel_3s": {"mean_diff": 0.3, "p_signflip_perm": 1e-4}, "secondary_counter_curv_3s_sign": {"median_diff": 0.002, "p_sign": 1e-6}, "coupled_score_gain": {"mean_diff": 0.25, "p_signflip_perm": 1e-4}, "post_kick_abs_lat_err_reduction_m": {"mean_diff": 0.8, "p_signflip_perm": 1e-4}},
    }
    adj_sp = _evaluate_registered_adjudication(
        comps_all=ok_sc, comps_cond=ok_sc, traj_all=ok_tj, traj_cond=ok_tj, cs_comps_all=ok_cs, cs_comps_cond=ok_cs,
        native_arm="nat", native_replay_arm="nrep", graft_arm="gr", graft_replay_arm="grep", expected_cadence="single_phase",
    )
    assert adj_sp["verdict"] == "LEGACY_SINGLE_PHASE_PASS" and adj_sp["is_registered_primary_exam"] is False

    # 3. Exact nonparametric curvature sign test is immune to a single 5.1 m/s 1/v^2 outlier, while failing closed on replay/zero!
    curv_with_outlier = [0.0024] * 41 + [-0.054] + [0.0] * 6
    st_out = _exact_sign_test(curv_with_outlier, [0.0] * len(curv_with_outlier))
    assert st_out["n_pos"] == 41 and st_out["n_neg"] == 1 and st_out["median_diff"] > 0.001 and st_out["p_sign"] < 1e-9
    st_rep = _exact_sign_test([0.0] * 48, [0.0] * 48)
    assert st_rep["median_diff"] == 0.0 and st_rep["p_sign"] == 1.0
    st_noise = _exact_sign_test([0.001] * 24 + [-0.001] * 24, [0.0] * 48)
    assert st_noise["p_sign"] == 1.0

    # 4. Adversarial zero-false-pass check on settled_stabilized (blocks crossing/diverging & constant drift,
    #    admits true damped return-to-origin AND clean highway parallel-lane stabilization)!
    T = 110
    t0, dur = 30, 8
    ts_us = np.arange(T, dtype=np.int64) * 100_000 + 1_000_000
    t_s = np.arange(T, dtype=np.float64) * 0.1
    nom_pose = np.stack([20.0 * t_s, np.zeros(T), np.zeros(T)], axis=1)
    speed = np.full(T, 20.0, dtype=np.float64)
    kp = KickPulse.parse("t0=30,dur=8,dlat=1.5,alt_sign=1")
    sid = "clipgt-10hz-test-0001"
    sgn = kp.sign_for_scene(sid)
    act_n = np.zeros((T, 4), dtype=np.float32)
    act_n[:, 0] = np.sin(np.arange(T, dtype=np.float32) * 0.3) * 0.05  # genuine 10 Hz variation
    pol_an, pol_kn = _reconstruct_action_step(act_n, speed)
    act_k = act_n.copy()
    act_k[t0 + 1 : t0 + 31, 0] += sgn * 0.40  # genuine positive counter-steering (+0.40 m/s^2 in -sgn ISO direction)
    pol_ak, pol_kk = _reconstruct_action_step(act_k, speed)
    want_ka = np.array([t0 <= i < t0 + dur for i in range(T)], dtype=bool)
    cmd_kk = pol_kk + np.where(want_ka, sgn * 1.5 / (20.0**2), 0.0)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        base_common = {
            "scene_id": sid,
            "mode": "bridge_eval",
            "ext_mode": "matched",
            "cadence": "dual_phase",
            "rig_canon": "modelview",
            "use_tele": False,
            "ckpt_sha256": "7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409",
            "extra_ckpts_sha256": [],
            "policy_pt_sha256": "169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8",
            "onnx_sha256": "",
            "slices_sha256": "",
            "code_sha256": "a" * 64,
            "openpilot_code_sha256": "b" * 64,
            "alpha": 1.0,
            "blend_mode": "slerp",
            "dtype": "fp32",
            "warmup_mode": "zero",
            "encoder_spec": "vjepa2_wt_4x8_4f",
            "encoder_revision": "4aa02df83918538fc21cfaf576382fa20e489a80",
            "encoder_weights_sha256": "35aeab96e8513d9cc60ee08c1642dd121c86452c926ce3599b3317896a320396",
            "encoder_dtype": "fp16",
            "ext_encode_calls": T,
            "n_ticks": T,
            "drive_calls": T,
            "duplicate_frame_drive_calls": 0,
            "drive_time_now_us": ts_us,
            "ts_ego_us": ts_us,
            "ts_wide_us": ts_us,
            "ts_tele_us": np.full(T, -1, dtype=np.int64),
            "ego_speed": speed,
            "replay_overrun_ticks": 0,
        }
        nom_d = {
            **base_common,
            "kick": {"t0": -1, "dur": 0, "dk": 0.0, "dlat": 0.0, "da": 0.0, "alt_sign": 0, "sign_applied": 1.0},
            "kick_active": np.zeros(T, dtype=bool),
            "drive_kicked_calls": 0,
            "ego_pose_xyyaw": nom_pose,
            "action_used": act_n,
            "policy_lat_accel": (-act_n[:, 0]).astype(np.float32),
            "policy_accel": pol_an,
            "policy_curvature": pol_kn,
            "cmd_accel": pol_an,
            "cmd_curvature": pol_kn,
        }
        k_base = {
            **base_common,
            "kick": {"t0": t0, "dur": dur, "dk": 0.0, "dlat": 1.5, "da": 0.0, "alt_sign": 1, "sign_applied": sgn},
            "kick_active": want_ka,
            "drive_kicked_calls": dur,
            "action_used": act_k,
            "policy_lat_accel": (-act_k[:, 0]).astype(np.float32),
            "policy_accel": pol_ak,
            "policy_curvature": pol_kk,
            "cmd_accel": pol_ak,
            "cmd_curvature": cmd_kk,
        }
        torch.save(nom_d, p / "nom.pt")

        # (a) Clean highway parallel-lane stabilization (shifts 2.2m into adjacent lane, stabilizes parallel with v_end=0) -> MUST PASS!
        par_pose = nom_pose.copy()
        for k in range(t0 + 1, T):
            dt_k = (k - t0) * 0.1
            par_pose[k, 1] = sgn * 2.2 * (1.0 - math.exp(-dt_k / 0.8))
        torch.save({**k_base, "ego_pose_xyyaw": par_pose}, p / "par.pt")
        r_par = _analyze_dump_pair(p / "par.pt", p / "nom.pt", expected_scene_id=sid, expected_kick=kp)
        assert r_par["settled_parallel_lane"] and r_par["settled_stabilized"] and not r_par["settled_return_to_origin"]
        assert r_par["odd_even_max_abs_dact_kicked"] > 1e-4 and r_par["odd_even_active_frac_kicked"] >= 0.90
        assert r_par["counter_latency_ticks"] == 1 and r_par["censored_latency_ticks"] == 1
        # Verify non-responder is right-censored at 31 ticks (>3.0s)
        torch.save({**k_base, "ego_pose_xyyaw": par_pose, "action_used": act_n, "policy_lat_accel": (-act_n[:, 0]).astype(np.float32), "policy_accel": pol_an, "cmd_accel": pol_an, "policy_curvature": pol_kn, "cmd_curvature": pol_kn + np.where(want_ka, sgn * 1.5 / (20.0**2), 0.0)}, p / "nonresp.pt")
        r_nr = _analyze_dump_pair(p / "nonresp.pt", p / "nom.pt", expected_scene_id=sid, expected_kick=kp)
        assert r_nr["counter_latency_ticks"] == -1 and r_nr["censored_latency_ticks"] == 31
        # Missing/wrong ext_encode_calls or wrong encoder_dtype MUST fail closed on dual_phase matched dumps!
        torch.save({**k_base, "ego_pose_xyyaw": par_pose, "ext_encode_calls": T // 2}, p / "bad_ec.pt")
        with pytest.raises(RuntimeError, match="encode count violation"):
            _analyze_dump_pair(p / "bad_ec.pt", p / "nom.pt", expected_scene_id=sid, expected_kick=kp)
        torch.save({**k_base, "ego_pose_xyyaw": par_pose, "encoder_dtype": "fp32"}, p / "bad_ed.pt")
        with pytest.raises(RuntimeError, match="encoder_dtype must be 'fp16'"):
            _analyze_dump_pair(p / "bad_ed.pt", p / "nom.pt", expected_scene_id=sid, expected_kick=kp)

        # (b) Adversarial open-loop crossing/diverging & constant-drift sweeps -> 0 false passes!
        false_parallel = 0
        false_diverge = 0
        for v_drift in (-2.0, -1.0, -0.5, -0.25, -0.18, 0.18, 0.25, 0.5, 1.0):
            drift_pose = nom_pose.copy()
            for k in range(t0 + 1, T):
                dt_k = (k - t0) * 0.1
                if dt_k <= 2.0:
                    y_val = 1.5 * (dt_k / 2.0)
                else:
                    y_val = 1.5 + v_drift * (dt_k - 2.0)
                drift_pose[k, 1] = sgn * y_val
            torch.save({**k_base, "ego_pose_xyyaw": drift_pose}, p / "drift.pt")
            r_dr = _analyze_dump_pair(p / "drift.pt", p / "nom.pt", expected_scene_id=sid, expected_kick=kp)
            if r_dr["settled_parallel_lane"]:
                false_parallel += 1
            if v_drift not in (-0.25,) and r_dr["settled_stabilized"]:
                false_diverge += 1
        assert false_parallel == 0, f"Drifting trajectories falsely passed settled_parallel_lane: {false_parallel}"
        assert false_diverge == 0, f"Diverging/crossing trajectories falsely passed settled_stabilized: {false_diverge}"

        # 5. Runner script rejects invalid HOMOTOPY_CADENCE cleanly
        runner_sh = Path(__file__).resolve().parents[1] / "run_homotopy_alpasim.sh"
        standalone_root = Path(__file__).resolve().parents[3]
        sample_dev = next(iter(load_protected_splits()["m0_20"]))
        bad_cad_env = dict(
            _os26.environ,
            HOMOTOPY_CODE_ROOT=str(standalone_root),
            HOMOTOPY_OUT_ROOT=str(p / "runs_badcad"),
            G55_ALPASIM_DIR=str(standalone_root / "manifests"),
            HOMOTOPY_CADENCE="bogus_cadence",
        )
        p_bc = _sub26.run(
            ["bash", str(runner_sh), "0", "badcad", sample_dev, "stock_torch_fp32"],
            capture_output=True,
            text=True,
            env=bad_cad_env,
            check=False,
        )
        assert p_bc.returncode != 0 and "invalid HOMOTOPY_CADENCE" in p_bc.stderr

        # 6. Snapshot verification (code + pinned manifests + scripts) & manifest-fallback removal under python3 -O!
        from scripts.eval_cube_alpasim import VERIFY_REMOTE_SNAPSHOT_PY, _compute_snapshot_sha256

        _, _, snap_sha = _compute_snapshot_sha256(standalone_root)
        p_snap_ok = _sub26.run(
            ["python3", "-O", "-c", VERIFY_REMOTE_SNAPSHOT_PY, str(standalone_root), snap_sha],
            capture_output=True, text=True, check=False,
        )
        assert p_snap_ok.returncode == 0, f"VERIFY_REMOTE_SNAPSHOT_PY failed: {p_snap_ok.stderr}"
        p_snap_bad = _sub26.run(
            ["python3", "-O", "-c", VERIFY_REMOTE_SNAPSHOT_PY, str(standalone_root), "0" * 64],
            capture_output=True, text=True, check=False,
        )
        assert p_snap_bad.returncode == 1
        # Tampered manifest directory MUST fail closed BEFORE lock (no silent fallback to $ALP!)
        empty_mdir = p / "empty_manifests"
        empty_mdir.mkdir()
        p_nofb = _sub26.run(
            ["bash", str(runner_sh), "0", "nofb", sample_dev, "stock_torch_fp32"],
            capture_output=True, text=True,
            env=dict(_os26.environ, HOMOTOPY_CODE_ROOT=str(standalone_root), HOMOTOPY_OUT_ROOT=str(p / "runs_nofb"), G55_ALPASIM_DIR=str(empty_mdir)),
            check=False,
        )
        assert p_nofb.returncode != 0 and "silent fallback disabled" in p_nofb.stderr

        # 7. PYTHONOPTIMIZE=1 (-O) negative tests proving zero assert bypass in split_guard & canonical_encoders!
        bad_sp_dir = p / "bad_sp"
        bad_sp_dir.mkdir()
        (bad_sp_dir / "nurec_splits_v1.json").write_text('{"splits": {"dev": ["clipgt-a"], "m0_20": [], "val": [], "vault": []}}')
        (bad_sp_dir / "nurec_curated_train_decision_v2.json").write_text('{"scene_ids": []}')
        p_opt_sg = _sub26.run(
            [_sys26.executable, "-O", "-c", f"from pathlib import Path; from experiments.vision_bridge_bench.split_guard import load_protected_splits; load_protected_splits(Path({str(bad_sp_dir)!r}))"],
            capture_output=True, text=True, check=False,
            env=dict(_os26.environ, PYTHONPATH=str(standalone_root)),
        )
        assert p_opt_sg.returncode != 0 and "Expected 127 dev_clean" in p_opt_sg.stderr
        p_opt_ce = _sub26.run(
            [_sys26.executable, "-O", "-c", "from experiments.vision_bridge_bench.canonical_encoders import Streaming10HzTo5HzBuffer; Streaming10HzTo5HzBuffer(None, cadence='bogus')"],
            capture_output=True, text=True, check=False,
            env=dict(_os26.environ, PYTHONPATH=str(standalone_root)),
        )
        assert p_opt_ce.returncode != 0 and "Unsupported cadence" in p_opt_ce.stderr
        p_opt_hd = _sub26.run(
            [_sys26.executable, "-O", "-c", "from experiments.vision_bridge_bench.homotopy_driver import HomotopyAlpaSimDriver; HomotopyAlpaSimDriver()"],
            capture_output=True, text=True, check=False,
            env=dict(_os26.environ, PYTHONPATH=str(standalone_root), HOMOTOPY_MODE="bogus_mode"),
        )
        assert p_opt_hd.returncode != 0 and "Unknown HOMOTOPY_MODE" in p_opt_hd.stderr

        # 8. Synthetic 3-seed adjudication + paired ratio bootstrap CI + fail-closed archived 5 Hz loader + Round 2 blocker regressions!
        import json as _json26
        import shutil as _shutil26
        from scripts.analyze_m26_10hz_3seed import (
            ARCHIVED_5HZ_KICK_PREFIXES,
            ARCHIVED_5HZ_NOM_PREFIXES,
            SEEDS,
            _load_authenticated_5hz_arm,
            _paired_ratio_bootstrap_ci,
            compute_3seed_pooled_summary,
        )
        from scripts.analyze_kick_recovery import (
            REGISTERED_GRAFT_SEED_SHA256S,
            REGISTERED_NATIVE_PASS48_SHA256,
            _load_gate2_approved_snapshot,
            _load_registered_native_pass48,
            _verify_local_manifests_sha256,
        )
        from scripts.eval_cube_alpasim import _verify_gate2_approved_snapshot

        prot = load_protected_splits(standalone_root / "manifests")
        d60 = sorted(set(prot["dev_60_rem"]) | set(prot["m0_20"]))
        c48 = _load_registered_native_pass48(standalone_root / "manifests" / "native_dev60_pass48_scenes.txt")

        # Round 2 Blocker #1: paired ratio bootstrap CI exact ratio + valid 95% CI + safe None on zero denominator!
        rb_ok = _paired_ratio_bootstrap_ci([0.1, 0.2, 0.3, 0.4] * 10, [0.4, 0.4, 0.4, 0.4] * 10, n_resamples=2000, seed=42)
        assert abs(rb_ok["ratio"] - 0.625) < 1e-12 and rb_ok["n_nonpositive_den"] == 0
        assert rb_ok["ci95_lo"] < rb_ok["ratio"] < rb_ok["ci95_hi"]
        rb_zero = _paired_ratio_bootstrap_ci([0.1, 0.2], [0.0, 0.0], n_resamples=200, seed=42)
        assert rb_zero["ratio"] is None and rb_zero["ci95_lo"] is None and rb_zero["ci95_hi"] is None
        with pytest.raises(ValueError, match="Non-numeric or boolean"):
            _paired_ratio_bootstrap_ci([True, False], [1.0, 1.0])

        # Round 2 Blocker #2: real committed 5 Hz archives authenticate cleanly, while nested summary planting,
        # tampered root summary, or unpinned shard prefix ALL fail closed!
        real_runs = standalone_root / "results" / "alpasim_runs"
        auth_s7 = _load_authenticated_5hz_arm(
            real_runs, ARCHIVED_5HZ_NOM_PREFIXES["s7"],
            expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s7"], expected_kick_spec="", expected_scenes=set(d60),
        )
        assert len(auth_s7) == 60
        auth_s1337 = _load_authenticated_5hz_arm(
            real_runs, ARCHIVED_5HZ_NOM_PREFIXES["s1337"],
            expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s1337"], expected_kick_spec="", expected_scenes=set(d60),
        )
        assert len(auth_s1337) == 60
        # Plant a competing nested sim/aggregate/results-summary.json inside a copied s1337 shard -> MUST FAIL CLOSED!
        tampered_runs = p / "tampered_5hz_runs"
        for sub in ("dev60rem", "m020"):
            for g in ("g0", "g1"):
                sname = f"{sub}_{ARCHIVED_5HZ_NOM_PREFIXES['s1337']}_{g}"
                dst_s = tampered_runs / sname
                dst_s.mkdir(parents=True)
                _shutil26.copyfile(real_runs / sname / "run_meta.json", dst_s / "run_meta.json")
                _shutil26.copyfile(real_runs / sname / "results-summary.json", dst_s / "results-summary.json")
        nested_dir = tampered_runs / f"dev60rem_{ARCHIVED_5HZ_NOM_PREFIXES['s1337']}_g0" / "sim" / "aggregate"
        nested_dir.mkdir(parents=True)
        (nested_dir / "results-summary.json").write_text('{"rollouts": []}')
        with pytest.raises(RuntimeError, match="unexpected nested"):
            _load_authenticated_5hz_arm(
                tampered_runs, ARCHIVED_5HZ_NOM_PREFIXES["s1337"],
                expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s1337"], expected_kick_spec="", expected_scenes=set(d60),
            )
        (nested_dir / "results-summary.json").unlink()
        # Tamper root results-summary.json on s1337 (which lacks results_summary_sha256 in run_meta.json) -> MUST FAIL CLOSED via pinned digest!
        (tampered_runs / f"dev60rem_{ARCHIVED_5HZ_NOM_PREFIXES['s1337']}_g0" / "results-summary.json").write_text('{"rollouts": []}')
        with pytest.raises(RuntimeError, match="pinned archive"):
            _load_authenticated_5hz_arm(
                tampered_runs, ARCHIVED_5HZ_NOM_PREFIXES["s1337"],
                expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s1337"], expected_kick_spec="", expected_scenes=set(d60),
            )
        with pytest.raises(RuntimeError, match="Unpinned archived 5 Hz shard"):
            _load_authenticated_5hz_arm(
                real_runs, "unpinned_bogus_prefix",
                expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s7"], expected_kick_spec="", expected_scenes=set(d60),
            )
        with pytest.raises(RuntimeError, match="ckpt_sha256"):
            _load_authenticated_5hz_arm(
                real_runs, ARCHIVED_5HZ_NOM_PREFIXES["s7"],
                expected_ckpt_sha="0" * 64, expected_kick_spec="", expected_scenes=set(d60),
            )
        with pytest.raises(FileNotFoundError, match="Missing archived 5 Hz"):
            _load_authenticated_5hz_arm(
                p / "missing_runs", ARCHIVED_5HZ_NOM_PREFIXES["s7"],
                expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s7"], expected_kick_spec="", expected_scenes=set(d60),
            )

        # Round 2 Blocker #3: tampered local manifest MUST fail closed BEFORE deriving any split population!
        def _copy_writable_tree(src_d: Path, dst_d: Path) -> None:
            _shutil26.copytree(src_d, dst_d)
            dst_d.chmod(0o755)
            for item in dst_d.rglob("*"):
                item.chmod(0o755 if item.is_dir() else 0o644)

        assert _verify_local_manifests_sha256(standalone_root / "manifests") == "241a1d62eb48d1e77c08e91537d17f373fbf41293281765663ed5a595b3938f8"
        bad_mdir = p / "tampered_manifests"
        _copy_writable_tree(standalone_root / "manifests", bad_mdir)
        (bad_mdir / "nurec_splits_v1.json").write_text('{"splits": {}}')
        with pytest.raises(RuntimeError, match="Pinned local manifest SHA-256 mismatch"):
            _verify_local_manifests_sha256(bad_mdir)

        # Round 4 Blocker #1 & #2: Gate 2 full-suite JUnit XML enforcement + single-read consumed dump byte authentication!
        from scripts.run_gate2_cpu_invariants import _extract_ast_test_names, _verify_junit_full_suite
        from scripts.analyze_kick_recovery import _dir_scenes_sha256, _verify_consumed_dump_digests

        this_test_file = Path(__file__).resolve()
        ast_tests = _extract_ast_test_names(this_test_file)
        assert len(ast_tests) >= 14 and "test_milestone26_proper_10hz_dual_phase_and_robust_gates" in ast_tests
        full_xml = p / "full.xml"
        full_xml.write_text(
            "<testsuite>" + "".join(f'<testcase name="{tn}"/>' for tn in sorted(ast_tests)) + "</testsuite>",
            encoding="utf-8",
        )
        assert set(_verify_junit_full_suite(full_xml, ast_tests)) == ast_tests
        subset_xml = p / "subset.xml"
        subset_xml.write_text('<testsuite><testcase name="test_milestone26_proper_10hz_dual_phase_and_robust_gates"/></testsuite>', encoding="utf-8")
        with pytest.raises(RuntimeError, match="full-suite enforcement failed"):
            _verify_junit_full_suite(subset_xml, ast_tests)
        skipped_xml = p / "skipped.xml"
        skipped_xml.write_text(
            "<testsuite>"
            + "".join(
                f'<testcase name="{tn}"><skipped/></testcase>' if i == 0 else f'<testcase name="{tn}"/>'
                for i, tn in enumerate(sorted(ast_tests))
            )
            + "</testsuite>",
            encoding="utf-8",
        )
        with pytest.raises(RuntimeError, match="had <skipped>"):
            _verify_junit_full_suite(skipped_xml, ast_tests)

        # Single-read consumed dump authentication: verify exact file SHA returned by _analyze_dump_pair & reject replaced dump bytes!
        cons_k_dir = p / "cons_k"
        cons_n_dir = p / "cons_n"
        cons_k_dir.mkdir()
        cons_n_dir.mkdir()
        _shutil26.copy2(p / "par.pt", cons_k_dir / f"{sid}.pt")
        _shutil26.copy2(p / "nom.pt", cons_n_dir / f"{sid}.pt")
        cons_res = _analyze_dump_pair(cons_k_dir / f"{sid}.pt", cons_n_dir / f"{sid}.pt", expected_scene_id=sid, expected_kick=kp)
        want_k_dir_sha = _dir_scenes_sha256(cons_k_dir, [sid])
        want_n_dir_sha = _dir_scenes_sha256(cons_n_dir, [sid])
        km_ok = {"mode": "bridge_eval", "ext_mode": "replay", "scenes": [sid], "dump_dir_sha256": want_k_dir_sha, "replay_dir_sha256": want_n_dir_sha}
        nm_ok = {"mode": "bridge_eval", "ext_mode": "matched", "scenes": [sid], "dump_dir_sha256": want_n_dir_sha}
        _verify_consumed_dump_digests({sid: cons_res}, kicked_metas=[km_ok], nom_metas=[nm_ok], arm_name="kick_graft_replay")
        # Replaced kicked dump bytes (different SHA than run_meta dump_dir_sha256) MUST fail closed!
        with pytest.raises(RuntimeError, match="Consumed kicked dump bytes"):
            _verify_consumed_dump_digests(
                {sid: {**cons_res, "kicked_file_sha256": "0" * 64}},
                kicked_metas=[km_ok],
                nom_metas=[nm_ok],
                arm_name="kick_graft_replay",
            )
        # Replaced nominal/replay dump bytes MUST fail closed!
        with pytest.raises(RuntimeError, match="Consumed nominal replay dump bytes"):
            _verify_consumed_dump_digests(
                {sid: {**cons_res, "nom_file_sha256": "0" * 64}},
                kicked_metas=[km_ok],
                nom_metas=[nm_ok],
                arm_name="kick_graft_replay",
            )

        # Round 2 Blocker #4 & Round 5 Blocker #1: Gate 2 approval MUST verify full-suite test set at BOTH launch AND analysis!
        from scripts.run_gate2_cpu_invariants import _assert_snapshot_unchanged
        from scripts.aggregate_results import load_arm_rollouts
        from scripts.analyze_m26_10hz_3seed import _extract_authenticated_10hz_arms, _parse_authenticated_per_seed_stdout
        import hashlib as _hl26

        fake_repo = p / "fake_repo"
        (fake_repo / "experiments" / "vision_bridge_bench" / "tests").mkdir(parents=True)
        (fake_repo / "scripts").mkdir(parents=True)
        (fake_repo / "results").mkdir(parents=True)
        _copy_writable_tree(standalone_root / "manifests", fake_repo / "manifests")
        (fake_repo / "experiments" / "a.py").write_text("x = 1\n")
        (fake_repo / "experiments" / "vision_bridge_bench" / "tests" / "test_homotopy_invariants.py").write_text(
            "def test_alpha():\n    pass\n\ndef test_beta():\n    pass\n"
        )
        (fake_repo / "scripts" / "b.py").write_text("y = 2\n")
        fc_sha, fm_sha, fs_sha = _compute_snapshot_sha256(fake_repo)
        _assert_snapshot_unchanged((fc_sha, fm_sha, fs_sha), (fc_sha, fm_sha, fs_sha))
        # Missing or subset pytest_test_names / wrong pytest_tests_executed MUST fail closed at BOTH launch AND analysis!
        for bad_g2 in (
            {"pytest_returncode": 0, "code_sha256": fc_sha, "manifests_sha256": fm_sha, "snapshot_sha256": fs_sha, "openpilot_code_sha256": "a" * 64},
            {"pytest_returncode": 0, "code_sha256": fc_sha, "manifests_sha256": fm_sha, "snapshot_sha256": fs_sha, "openpilot_code_sha256": "a" * 64, "pytest_tests_executed": 1, "pytest_test_names": ["test_alpha"]},
            {"pytest_returncode": 0, "code_sha256": fc_sha, "manifests_sha256": fm_sha, "snapshot_sha256": fs_sha, "openpilot_code_sha256": "a" * 64, "pytest_tests_executed": 1, "pytest_test_names": ["test_alpha", "test_beta"]},
        ):
            (fake_repo / "results" / "gate2_cpu_invariants.json").write_text(_json26.dumps(bad_g2))
            with pytest.raises(RuntimeError, match="pytest_test"):
                _verify_gate2_approved_snapshot(fake_repo, fc_sha, fm_sha, fs_sha)
            with pytest.raises(RuntimeError, match="pytest_test"):
                _load_gate2_approved_snapshot(fake_repo)
        # Complete full-suite evidence passes cleanly
        (fake_repo / "results" / "gate2_cpu_invariants.json").write_text(
            _json26.dumps({
                "pytest_returncode": 0,
                "code_sha256": fc_sha,
                "manifests_sha256": fm_sha,
                "snapshot_sha256": fs_sha,
                "openpilot_code_sha256": "a" * 64,
                "pytest_tests_executed": 2,
                "pytest_test_names": ["test_alpha", "test_beta"],
            })
        )
        _verify_gate2_approved_snapshot(fake_repo, fc_sha, fm_sha, fs_sha)
        assert _load_gate2_approved_snapshot(fake_repo) == (fc_sha, fm_sha, fs_sha)
        # Mutating an analysis script without rerunning Gate 2 MUST fail closed at Gate 2 post-check, launch, AND analysis!
        (fake_repo / "scripts" / "b.py").write_text("y = 3\n")
        fc_mut, fm_mut, fs_mut = _compute_snapshot_sha256(fake_repo)
        with pytest.raises(RuntimeError, match="Snapshot mutated during Gate 2"):
            _assert_snapshot_unchanged((fc_sha, fm_sha, fs_sha), (fc_mut, fm_mut, fs_mut))
        with pytest.raises(RuntimeError, match="snapshot_sha256"):
            _verify_gate2_approved_snapshot(fake_repo, fc_sha, fm_sha, fs_mut)
        with pytest.raises(RuntimeError, match="snapshot_sha256"):
            _load_gate2_approved_snapshot(fake_repo)

        # Round 3 Blocker #2: require_meta_sha + expected_shard_shas + _extract_authenticated_10hz_arms reject
        # missing run_meta.json, blank results_summary_sha256, mutated summary bytes, and cross-seed Native drift!
        r3_runs = p / "r3_10hz_runs"
        d60_parts = {
            "dev60rem_g0": d60[:20],
            "dev60rem_g1": d60[20:40],
            "m020_g0": d60[40:50],
            "m020_g1": d60[50:60],
        }
        arm_prefixes = [
            "m26_10hz_nom_native",
            "m26_10hz_kick_native_live",
            "m26_10hz_kick_native_replay",
            *[f"m26_10hz_nom_mv962_{s}" for s in SEEDS],
            *[f"m26_10hz_kick_mv962_{s}_live" for s in SEEDS],
            *[f"m26_10hz_kick_mv962_{s}_replay" for s in SEEDS],
        ]
        from scripts.aggregate_results import compare_arms, summarize_rollouts
        from scripts.analyze_kick_recovery import (
            _compare_dump_arms,
            _compute_ratios_vs_native,
            _evaluate_registered_adjudication,
            _paired_swap_coupled_score,
            _reconcile_dump_with_meta,
            _summarize_dump_metrics,
        )

        # Round 9 Blocker #3: coupled score rejects non-bool ("false", 1) or missing settled_stabilized,
        # and dump/meta reconciliation rejects False vs 0!
        _rc_a = {"s0": {"mean_counter_lat_accel_3s": 0.4, "mean_counter_curv_3s": 0.005, "mean_abs_lat_err_post_m": 0.2, "abs_lat_err_return_m": 0.5, "settled_stabilized": True}}
        _rc_b = {"s0": {"mean_counter_lat_accel_3s": 0.0, "mean_counter_curv_3s": 0.0, "mean_abs_lat_err_post_m": 1.2, "abs_lat_err_return_m": 0.0, "settled_stabilized": False}}
        _rr_a = {"s0": {"score": 1.0}}
        _rr_b = {"s0": {"score": 0.0}}
        assert _paired_swap_coupled_score(_rc_a, _rc_b, _rr_a, _rr_b, ["s0"])[0] == 1
        for bad_stab in ("false", 1):
            with pytest.raises(ValueError, match="strict bool"):
                _paired_swap_coupled_score({"s0": {**_rc_a["s0"], "settled_stabilized": bad_stab}}, _rc_b, _rr_a, _rr_b, ["s0"])
        with pytest.raises(ValueError, match="Missing required strict-bool"):
            _paired_swap_coupled_score({"s0": {k: v for k, v in _rc_a["s0"].items() if k != "settled_stabilized"}}, _rc_b, _rr_a, _rr_b, ["s0"])
        with pytest.raises(RuntimeError, match="use_tele"):
            _reconcile_dump_with_meta(
                {**base_common, "use_tele": False},
                {**base_common, "use_tele": 0, "warmup": "zero"},
                p / "nom.pt",
            )

        # Give each arm realistic distinct scores so real producer functions produce authentic PASS / SECONDARY_SEED_PASS!
        score_by_pref = {
            "m26_10hz_nom_native": 0.85,
            "m26_10hz_kick_native_live": 0.80,
            "m26_10hz_kick_native_replay": 0.10,
            **{f"m26_10hz_nom_mv962_{s}": 0.65 for s in SEEDS},
            **{f"m26_10hz_kick_mv962_{s}_live": 0.50 for s in SEEDS},
            **{f"m26_10hz_kick_mv962_{s}_replay": 0.10 for s in SEEDS},
        }
        c48_set = set(c48)
        shard_shas_by_prefix: dict[str, dict[str, str]] = {}
        rolls_by_prefix: dict[str, dict[str, dict]] = {}
        for pref in arm_prefixes:
            shard_shas_by_prefix[pref] = {}
            rolls_by_prefix[pref] = {}
            sc_val = score_by_pref[pref]
            for sub_g, sc_list in d60_parts.items():
                sub, g = sub_g.split("_")
                sname = f"{sub}_{pref}_{g}"
                sd = r3_runs / sname
                sd.mkdir(parents=True)
                rows = [
                    {
                        "clipgt_id": c,
                        "score": (sc_val if (pref != "m26_10hz_nom_native" or c in c48_set) else 0.20),
                        "passed": ((c in c48_set) if pref == "m26_10hz_nom_native" else (sc_val >= 0.5)),
                        "metrics": {"collision_at_fault": 0, "offroad": 0, "left_corridor_laterally": 0, "progress": 1.0},
                    }
                    for c in sc_list
                ]
                raw_res = (_json26.dumps({"rollouts": rows}) + "\n").encode("utf-8")
                rsha = _hl26.sha256(raw_res).hexdigest()
                (sd / "results-summary.json").write_bytes(raw_res)
                (sd / "run_meta.json").write_text(_json26.dumps({"scenes": sc_list, "results_summary_sha256": rsha}))
                shard_shas_by_prefix[pref][sname] = rsha
                for row in rows:
                    rolls_by_prefix[pref][row["clipgt_id"]] = row

        def _mk_full_dump_row(lat: float, curv: float, lat_err: float, stab: bool) -> dict[str, Any]:
            return {
                "mean_counter_lat_accel_3s": lat,
                "mean_counter_lat_accel_early_desc": lat,
                "mean_counter_curv_3s": curv,
                "peak_counter_lat_accel_3s": lat * 1.5,
                "counter_latency_ticks": (5 if lat > 0.05 else -1),
                "censored_latency_ticks": (5 if lat > 0.05 else 31),
                "pre_kick_max_abs_dlat_accel": 0.0,
                "pre_kick_max_abs_dcurv": 0.0,
                "max_realized_dk_err": 0.0,
                "lat_err_kick_end_m": lat_err,
                "peak_lat_err_4s_m": lat_err,
                "mean_abs_lat_err_post_m": lat_err,
                "settled_lat_err_4s_m": lat_err * 0.5,
                "abs_lat_err_return_m": (0.4 if stab else 0.0),
                "settled_return_to_origin": stab,
                "settled_parallel_lane": False,
                "settled_stabilized": stab,
                "odd_even_active_frac_kicked": 0.95,
                "odd_even_active_frac_nom": 0.95,
            }

        r3_per_seed = {}
        arm4_names = ("kick_native_live", "kick_native_replay", "kick_graft_live", "kick_graft_replay")
        pair3_list = (
            ("kick_native_live", "kick_native_replay"),
            ("kick_graft_live", "kick_graft_replay"),
            ("kick_graft_live", "kick_native_live"),
        )
        for s in SEEDS:
            is_prim = s == "s7"
            s_rolls = {
                "nom_native": rolls_by_prefix["m26_10hz_nom_native"],
                "nom_graft": rolls_by_prefix[f"m26_10hz_nom_mv962_{s}"],
                "kick_native_live": rolls_by_prefix["m26_10hz_kick_native_live"],
                "kick_native_replay": rolls_by_prefix["m26_10hz_kick_native_replay"],
                "kick_graft_live": rolls_by_prefix[f"m26_10hz_kick_mv962_{s}_live"],
                "kick_graft_replay": rolls_by_prefix[f"m26_10hz_kick_mv962_{s}_replay"],
            }
            s_dumps = {
                "kick_native_live": {c: _mk_full_dump_row(0.40, 0.0020, 0.25, True) for c in d60},
                "kick_native_replay": {c: _mk_full_dump_row(0.00, 0.0000, 1.50, False) for c in d60},
                "kick_graft_live": {c: _mk_full_dump_row(0.25, 0.0012, 0.45, True) for c in d60},
                "kick_graft_replay": {c: _mk_full_dump_row(0.00, 0.0000, 1.50, False) for c in d60},
            }
            s_sum_all = {an: summarize_rollouts(s_rolls[an]) for an in arm4_names}
            s_sum_c48 = {an: summarize_rollouts({c: s_rolls[an][c] for c in c48}) for an in arm4_names}
            s_trj_all = {an: _summarize_dump_metrics(s_dumps[an], d60) for an in arm4_names}
            s_trj_c48 = {an: _summarize_dump_metrics(s_dumps[an], c48) for an in arm4_names}
            s_cmp_all = {f"{a}_vs_{b}": compare_arms(s_rolls[a], s_rolls[b]) for a, b in pair3_list}
            s_cmp_c48 = {f"{a}_vs_{b}": compare_arms({c: s_rolls[a][c] for c in c48}, {c: s_rolls[b][c] for c in c48}) for a, b in pair3_list}
            s_csc_all = {f"{a}_vs_{b}": _compare_dump_arms(s_dumps[a], s_dumps[b], d60, rollouts_a=s_rolls[a], rollouts_b=s_rolls[b]) for a, b in pair3_list}
            s_csc_c48 = {f"{a}_vs_{b}": _compare_dump_arms(s_dumps[a], s_dumps[b], c48, rollouts_a=s_rolls[a], rollouts_b=s_rolls[b]) for a, b in pair3_list}
            s_adj = _evaluate_registered_adjudication(
                comps_all=s_cmp_all,
                comps_cond=s_cmp_c48,
                traj_all=s_trj_all,
                traj_cond=s_trj_c48,
                cs_comps_all=s_csc_all,
                cs_comps_cond=s_csc_c48,
                native_arm="kick_native_live",
                native_replay_arm="kick_native_replay",
                graft_arm="kick_graft_live",
                graft_replay_arm="kick_graft_replay",
                graft_ckpt_sha256=REGISTERED_GRAFT_SEED_SHA256S[s],
                is_registered_kick=True,
                expected_cadence="dual_phase",
            )
            r3_per_seed[s] = {
                "split": "dev_60",
                "expected_cadence": "dual_phase",
                "expected_kick_spec": "t0=30,dur=8,dlat=1.5,alt_sign=1",
                "gate2_code_sha256": fc_sha,
                "gate2_manifests_sha256": fm_sha,
                "gate2_snapshot_sha256": fs_sha,
                "graft_ckpt_sha256": REGISTERED_GRAFT_SEED_SHA256S[s],
                "is_registered_primary_ckpt": is_prim,
                "is_registered_cadence": True,
                "is_registered_kick": True,
                "is_registered_primary_exam": is_prim,
                "n_total": 60,
                "condition_arm": "nom_native",
                "n_conditioned_nominal_pass": 48,
                "conditioned_scenes_sha256": REGISTERED_NATIVE_PASS48_SHA256,
                "conditioning_audit": {
                    "locked_manifest_count": 48,
                    "locked_manifest_sha256": REGISTERED_NATIVE_PASS48_SHA256,
                    "fresh_native_pass_count": 48,
                    "fresh_native_pass_sha256": REGISTERED_NATIVE_PASS48_SHA256,
                    "sym_diff_count": 0,
                    "dropped_vs_locked48": [],
                    "added_vs_locked48": [],
                },
                "conditioned_scenes": list(c48),
                "adjudication": s_adj,
                "summaries_all": s_sum_all,
                "summaries_nominal_pass": s_sum_c48,
                "comparisons_all": s_cmp_all,
                "comparisons_nominal_pass": s_cmp_c48,
                "trajectory_control_all": s_trj_all,
                "trajectory_control_nominal_pass": s_trj_c48,
                "counter_steer_comparisons_all": s_csc_all,
                "counter_steer_comparisons_nominal_pass": s_csc_c48,
                "ratios_vs_native_all": _compute_ratios_vs_native(
                    s_sum_all, s_trj_all, "kick_native_live", arm_rollouts=s_rolls, per_scene_dump=s_dumps, scene_subset=d60
                ),
                "ratios_vs_native_nominal_pass": _compute_ratios_vs_native(
                    s_sum_c48, s_trj_c48, "kick_native_live", arm_rollouts=s_rolls, per_scene_dump=s_dumps, scene_subset=c48
                ),
                "per_scene_control_summary": {
                    an: {
                        c: {
                            "mean_counter_lat_accel_3s": float(s_dumps[an][c]["mean_counter_lat_accel_3s"]),
                            "mean_counter_curv_3s": float(s_dumps[an][c]["mean_counter_curv_3s"]),
                            "mean_abs_lat_err_post_m": float(s_dumps[an][c]["mean_abs_lat_err_post_m"]),
                            "abs_lat_err_return_m": float(s_dumps[an][c]["abs_lat_err_return_m"]),
                            "counter_latency_ticks": int(s_dumps[an][c]["counter_latency_ticks"]),
                            "censored_latency_ticks": int(s_dumps[an][c]["censored_latency_ticks"]),
                            "settled_return_to_origin": s_dumps[an][c]["settled_return_to_origin"],
                            "settled_parallel_lane": s_dumps[an][c]["settled_parallel_lane"],
                            "settled_stabilized": s_dumps[an][c]["settled_stabilized"],
                            "odd_even_active_frac_kicked": float(s_dumps[an][c]["odd_even_active_frac_kicked"]),
                            "odd_even_active_frac_nom": float(s_dumps[an][c]["odd_even_active_frac_nom"]),
                        }
                        for c in d60
                    }
                    for an in arm4_names
                },
                "authenticated_shard_results_sha256": {
                    "nom_native": shard_shas_by_prefix["m26_10hz_nom_native"],
                    "kick_native_live": shard_shas_by_prefix["m26_10hz_kick_native_live"],
                    "kick_native_replay": shard_shas_by_prefix["m26_10hz_kick_native_replay"],
                    "nom_graft": shard_shas_by_prefix[f"m26_10hz_nom_mv962_{s}"],
                    "kick_graft_live": shard_shas_by_prefix[f"m26_10hz_kick_mv962_{s}_live"],
                    "kick_graft_replay": shard_shas_by_prefix[f"m26_10hz_kick_mv962_{s}_replay"],
                },
                "authenticated_arm_rollouts": s_rolls,
            }
        # Clean producer-matched case succeeds!
        nn_ok, _, _, _, _, _ = _extract_authenticated_10hz_arms(r3_per_seed, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        assert len(nn_ok) == 60 and r3_per_seed["s7"]["adjudication"]["verdict"] == "PASS" and r3_per_seed["s42"]["adjudication"]["verdict"] == "SECONDARY_SEED_PASS"
        # Deleting run_meta.json on a shard MUST fail closed when require_meta_sha=True!
        target_shard = r3_runs / "dev60rem_m26_10hz_nom_native_g0"
        saved_meta = (target_shard / "run_meta.json").read_text(encoding="utf-8")
        (target_shard / "run_meta.json").unlink()
        with pytest.raises(FileNotFoundError, match="Missing required run_meta.json"):
            load_arm_rollouts([target_shard], require_meta_sha=True)
        with pytest.raises(FileNotFoundError, match="Missing required run_meta.json"):
            _extract_authenticated_10hz_arms(r3_per_seed, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        # Replacing BOTH results-summary.json AND run_meta.json with forged matching SHA MUST STILL fail closed!
        forged_rows = [
            {"clipgt_id": c, "score": 0.99, "passed": True, "metrics": {"collision_at_fault": 0, "offroad": 0, "left_corridor_laterally": 0, "progress": 1.0}}
            for c in d60_parts["dev60rem_g0"]
        ]
        forged_bytes = (_json26.dumps({"rollouts": forged_rows}) + "\n").encode("utf-8")
        forged_sha = _hl26.sha256(forged_bytes).hexdigest()
        (target_shard / "results-summary.json").write_bytes(forged_bytes)
        (target_shard / "run_meta.json").write_text(_json26.dumps({"scenes": d60_parts["dev60rem_g0"], "results_summary_sha256": forged_sha}))
        with pytest.raises(RuntimeError, match="SHA mismatch vs authenticated digest"):
            _extract_authenticated_10hz_arms(r3_per_seed, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        # Restore exact original bytes for target_shard
        orig_rows = [
            {
                "clipgt_id": c,
                "score": (0.85 if c in c48_set else 0.20),
                "passed": (c in c48_set),
                "metrics": {"collision_at_fault": 0, "offroad": 0, "left_corridor_laterally": 0, "progress": 1.0},
            }
            for c in d60_parts["dev60rem_g0"]
        ]
        (target_shard / "results-summary.json").write_bytes((_json26.dumps({"rollouts": orig_rows}) + "\n").encode("utf-8"))
        (target_shard / "run_meta.json").write_text(saved_meta)
        r3_with_ctrl = r3_per_seed
        _extract_authenticated_10hz_arms(r3_with_ctrl, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)

        # Round 5/6/7/8/9 negative regressions: every tampering, omission, coercion, or inconsistent verdict MUST fail closed!
        raw_s7_bytes = (_json26.dumps(r3_per_seed["s7"]) + "\n").encode("utf-8")
        parsed_s7, parsed_sha = _parse_authenticated_per_seed_stdout(raw_s7_bytes, expected_snapshot_sha=fs_sha, seed="s7")
        assert parsed_s7 == r3_per_seed["s7"] and parsed_sha == _hl26.sha256(raw_s7_bytes).hexdigest()
        with pytest.raises(RuntimeError, match="gate2_snapshot_sha256"):
            _parse_authenticated_per_seed_stdout(raw_s7_bytes, expected_snapshot_sha="0" * 64, seed="s7")
        r3_bad_seed = {**r3_with_ctrl, "s42": {**r3_with_ctrl["s42"], "authenticated_shard_results_sha256": {**r3_with_ctrl["s42"]["authenticated_shard_results_sha256"], "nom_native": {"bad": "0" * 64}}}}
        with pytest.raises(RuntimeError, match="authenticated_shard_results_sha256.*diverged"):
            _extract_authenticated_10hz_arms(r3_bad_seed, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r3_bad_rep_ctrl = {
            **r3_with_ctrl,
            "s42": {
                **r3_with_ctrl["s42"],
                "per_scene_control_summary": {
                    **r3_with_ctrl["s42"]["per_scene_control_summary"],
                    "kick_native_replay": {c: {**r3_with_ctrl["s42"]["per_scene_control_summary"]["kick_native_replay"][c], "mean_counter_curv_3s": 0.009} for c in d60},
                },
            },
        }
        with pytest.raises(RuntimeError, match="inconsistent with per_scene_control_summary|diverged"):
            _extract_authenticated_10hz_arms(r3_bad_rep_ctrl, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        # Missing Graft-vs-Native contrast, missing strict_return_coupled_score_gain, negative fresh pass count,
        # malformed latency, inconsistent p=1.0 sanity, or PASS on secondary seed s42 -> ALL FAIL CLOSED!
        r9_drop_gvn = {s: {**r3_with_ctrl[s], "comparisons_all": {k: v for k, v in r3_with_ctrl[s]["comparisons_all"].items() if k != "kick_graft_live_vs_kick_native_live"}} for s in SEEDS}
        with pytest.raises(RuntimeError, match="kick_graft_live_vs_kick_native_live"):
            _extract_authenticated_10hz_arms(r9_drop_gvn, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r9_drop_strict = {
            s: {
                **r3_with_ctrl[s],
                "counter_steer_comparisons_all": {
                    **r3_with_ctrl[s]["counter_steer_comparisons_all"],
                    "kick_native_live_vs_kick_native_replay": {
                        k: v for k, v in r3_with_ctrl[s]["counter_steer_comparisons_all"]["kick_native_live_vs_kick_native_replay"].items() if k != "strict_return_coupled_score_gain"
                    },
                },
            }
            for s in SEEDS
        }
        with pytest.raises(RuntimeError, match="diverged from producer _compare_dump_arms"):
            _extract_authenticated_10hz_arms(r9_drop_strict, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        # Round 10 Blocker #1: fabricated strict_return_coupled_score_gain=99 OR zero stabilized Graft scenes keeping PASS MUST fail closed!
        r10_fab_strict = {
            s: {
                **r3_with_ctrl[s],
                "counter_steer_comparisons_all": {
                    **r3_with_ctrl[s]["counter_steer_comparisons_all"],
                    "kick_graft_live_vs_kick_graft_replay": {
                        **r3_with_ctrl[s]["counter_steer_comparisons_all"]["kick_graft_live_vs_kick_graft_replay"],
                        "strict_return_coupled_score_gain": {
                            **r3_with_ctrl[s]["counter_steer_comparisons_all"]["kick_graft_live_vs_kick_graft_replay"]["strict_return_coupled_score_gain"],
                            "mean_diff": 99.0,
                        },
                    },
                },
            }
            for s in SEEDS
        }
        with pytest.raises(RuntimeError, match="diverged from producer _compare_dump_arms"):
            _extract_authenticated_10hz_arms(r10_fab_strict, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r10_zero_stab = {
            s: {
                **r3_with_ctrl[s],
                "per_scene_control_summary": {
                    **r3_with_ctrl[s]["per_scene_control_summary"],
                    "kick_graft_live": {
                        c: {
                            **r3_with_ctrl[s]["per_scene_control_summary"]["kick_graft_live"][c],
                            "settled_return_to_origin": False,
                            "settled_parallel_lane": False,
                            "settled_stabilized": False,
                        }
                        for c in d60
                    },
                },
            }
            for s in SEEDS
        }
        with pytest.raises(RuntimeError, match="n_settled_|diverged from producer _compare_dump_arms"):
            _extract_authenticated_10hz_arms(r10_zero_stab, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        # Round 10 Blocker #2: conditioning_audit contradicting authenticated nom_native rollouts (e.g. 60 passes vs 48) MUST fail closed!
        r10_60_pass = {
            s: {
                **r3_with_ctrl[s],
                "authenticated_arm_rollouts": {
                    **r3_with_ctrl[s]["authenticated_arm_rollouts"],
                    "nom_native": {c: {**r3_with_ctrl[s]["authenticated_arm_rollouts"]["nom_native"][c], "passed": True} for c in d60},
                },
            }
            for s in SEEDS
        }
        with pytest.raises(RuntimeError, match="diverges excessively|contradicts authenticated nom_native"):
            _extract_authenticated_10hz_arms(r10_60_pass, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r9_neg_fresh = {s: {**r3_with_ctrl[s], "conditioning_audit": {**r3_with_ctrl[s]["conditioning_audit"], "fresh_native_pass_count": -1}} for s in SEEDS}
        with pytest.raises(RuntimeError, match="contradicts authenticated nom_native"):
            _extract_authenticated_10hz_arms(r9_neg_fresh, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r9_bad_lat = {
            s: {
                **r3_with_ctrl[s],
                "per_scene_control_summary": {
                    **r3_with_ctrl[s]["per_scene_control_summary"],
                    "kick_native_replay": {
                        c: {**r3_with_ctrl[s]["per_scene_control_summary"]["kick_native_replay"][c], "censored_latency_ticks": 5}
                        for c in d60
                    },
                },
            }
            for s in SEEDS
        }
        with pytest.raises(RuntimeError, match="censored_latency_ticks=5 != expected 31"):
            _extract_authenticated_10hz_arms(r9_bad_lat, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r9_bad_p = {s: {**r3_with_ctrl[s], "adjudication": {**r3_with_ctrl[s]["adjudication"], "native_minus_replay_score_p": 1.0}} for s in SEEDS}
        with pytest.raises(RuntimeError, match="adjudication diverged from producer"):
            _extract_authenticated_10hz_arms(r9_bad_p, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r9_sec_pass = {**r3_with_ctrl, "s42": {**r3_with_ctrl["s42"], "adjudication": {**r3_with_ctrl["s42"]["adjudication"], "verdict": "PASS"}}}
        with pytest.raises(RuntimeError, match="adjudication diverged from producer"):
            _extract_authenticated_10hz_arms(r9_sec_pass, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r8_str_false = {s: {**r3_with_ctrl[s], "adjudication": {**r3_with_ctrl[s]["adjudication"], "native_sanity_gate_pass": "false"}} for s in SEEDS}
        with pytest.raises(ValueError, match="strict bool"):
            _extract_authenticated_10hz_arms(r8_str_false, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r8_int_one = {**r3_with_ctrl, "s42": {**r3_with_ctrl["s42"], "adjudication": {**r3_with_ctrl["s42"]["adjudication"], "native_sanity_gate_pass": 1}}}
        with pytest.raises(ValueError, match="strict bool"):
            _extract_authenticated_10hz_arms(r8_int_one, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r8_short_cond = {s: {**r3_with_ctrl[s], "conditioned_scenes": [c48[0]]} for s in SEEDS}
        with pytest.raises(RuntimeError, match="does not match locked 48-scene"):
            _extract_authenticated_10hz_arms(r8_short_cond, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r8_empty_audit = {s: {**r3_with_ctrl[s], "conditioning_audit": {}} for s in SEEDS}
        with pytest.raises(RuntimeError, match="contradicts authenticated nom_native"):
            _extract_authenticated_10hz_arms(r8_empty_audit, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)
        r7_bad_ratios = {
            **r3_with_ctrl,
            "s42": {
                **r3_with_ctrl["s42"],
                "ratios_vs_native_all": {**r3_with_ctrl["s42"]["ratios_vs_native_all"], "kick_native_replay": {**r3_with_ctrl["s42"]["ratios_vs_native_all"]["kick_native_replay"], "recovery_score_ratio_vs_native": 0.99}},
            },
        }
        with pytest.raises(RuntimeError, match="ratios_vs_native_all.*does not match producer"):
            _extract_authenticated_10hz_arms(r7_bad_ratios, r3_runs, set(d60), expected_snapshot_sha=fs_sha, locked48=c48)

        def _mk_roll(val: float) -> dict[str, dict]:
            return {
                c: {"clipgt_id": c, "score": val, "passed": val >= 0.5, "metrics": {"collision_at_fault": 0, "offroad": 0, "left_corridor_laterally": 0, "progress": 1.0}}
                for c in d60
            }

        fake_per_seed = {}
        for idx_s, sd_name in enumerate(SEEDS):
            nat_pcs = {c: {"mean_counter_lat_accel_3s": 0.40, "counter_latency_ticks": 5, "censored_latency_ticks": 5} for c in d60}
            # Half non-responders right-censored at 31 ticks!
            gr_pcs = {
                c: {
                    "mean_counter_lat_accel_3s": 0.20,
                    "counter_latency_ticks": (10 if i < 30 else -1),
                    "censored_latency_ticks": (10 if i < 30 else 31),
                }
                for i, c in enumerate(d60)
            }
            fake_per_seed[sd_name] = {
                "adjudication": {"verdict": "PASS" if sd_name == "s7" else "SECONDARY_SEED_PASS", "native_sanity_gate_pass": True, "graft_feedback_proof_pass": True},
                "ratios_vs_native_all": {"kick_graft_live": {"recovery_score_ratio_vs_native": 0.45}},
                "per_scene_control_summary": {"kick_native_live": nat_pcs, "kick_graft_live": gr_pcs},
            }
        syn = compute_3seed_pooled_summary(
            per_seed_summaries=fake_per_seed,
            nom_nat=_mk_roll(0.80),
            kick_nat_live=_mk_roll(0.70),
            kick_nat_rep=_mk_roll(0.10),
            nom_gr={s: _mk_roll(0.64) for s in SEEDS},
            kick_gr_live={s: _mk_roll(0.35) for s in SEEDS},
            kick_gr_rep={s: _mk_roll(0.05) for s in SEEDS},
            archived_5hz_nom={"s7": _mk_roll(0.60), "s1337": _mk_roll(0.58)},
            archived_5hz_kick={"s7": _mk_roll(0.25)},
            dev60=d60,
            cond48=c48,
        )
        assert syn["scientific_adjudication"]["descriptive_10hz_regime"] == "CADENCE_MATCHED_10HZ_NOMINAL_VS_PERTURBATION_RECOVERY_GAP"
        assert abs(syn["pooled_all"]["graft_counter_lat_gain_ratio_vs_native"] - 0.50) < 1e-6
        assert abs(syn["pooled_all"]["graft_counter_lat_gain_ratio_boot"]["ratio"] - 0.50) < 1e-6
        assert abs(syn["scientific_adjudication"]["pooled_3seed_counter_lat_gain_ratio_boot_all"]["ratio"] - 0.50) < 1e-6
        assert syn["pooled_all"]["graft_pooled_median_censored_latency_ticks"] == 20.5  # 30 scenes @10 + 30 right-censored @31!
        assert abs(syn["cadence_ablation_authenticated_10hz_vs_5hz"]["s7_kick_live_10hz_minus_5hz"]["mean_diff"] - 0.10) < 1e-6
        # Non-boolean string "false" MUST raise inside compute_3seed_pooled_summary (never coerce to True!)
        bad_bool_ps = {
            s: {**fake_per_seed[s], "adjudication": {**fake_per_seed[s]["adjudication"], "native_sanity_gate_pass": "false"}}
            for s in SEEDS
        }
        with pytest.raises(ValueError, match="strict bool"):
            compute_3seed_pooled_summary(
                per_seed_summaries=bad_bool_ps,
                nom_nat=_mk_roll(0.80),
                kick_nat_live=_mk_roll(0.70),
                kick_nat_rep=_mk_roll(0.10),
                nom_gr={s: _mk_roll(0.64) for s in SEEDS},
                kick_gr_live={s: _mk_roll(0.35) for s in SEEDS},
                kick_gr_rep={s: _mk_roll(0.05) for s in SEEDS},
                archived_5hz_nom={"s7": _mk_roll(0.60), "s1337": _mk_roll(0.58)},
                archived_5hz_kick={"s7": _mk_roll(0.25)},
                dev60=d60,
                cond48=c48,
            )


def test_milestone3_val147_final_exam_guards_and_adjudication():
    """Milestone 3 sealed val-147 (n=147) 10 Hz final exam guards, Block A/B reconciliation, ratio-drop CI, and Claim 1/2/3 adjudication."""
    import hashlib as _hl3
    import json as _json3
    import os as _os3
    import subprocess as _sub3
    import sys as _sys3
    import tempfile as _tmp3

    from experiments.vision_bridge_bench.split_guard import load_protected_splits, scene_list_sha256
    from scripts.aggregate_results import compare_arms, summarize_rollouts
    from scripts.analyze_kick_recovery import (
        REGISTERED_ENCODER_DTYPE,
        REGISTERED_ENCODER_REVISION,
        REGISTERED_ENCODER_WEIGHTS_SHA256,
        REGISTERED_GRAFT_SEED_SHA256S,
        REGISTERED_MANIFESTS_SHA256,
        REGISTERED_ONNX_SHA256,
        REGISTERED_POLICY_PT_SHA256,
        REGISTERED_SLICES_SHA256,
        _compare_dump_arms,
        _compute_ratios_vs_native,
        _evaluate_registered_adjudication,
        _reconcile_dump_with_meta,
        _summarize_dump_metrics,
        analyze_kick_recovery_cli,
    )
    from scripts.analyze_m3_val147_10hz import (
        PINNED_M3_DERANGED_BANK_SHA256,
        PINNED_VAL147_SHA256,
        REGISTERED_MV_CKPT_PATHS,
        REGISTERED_MV_GCS_CKPTS,
        REGISTERED_RAW962_SEED_SHA256S,
        SEEDS,
        _classify_10hz_regime,
        _extract_authenticated_val147_block_b,
        _load_authenticated_val147_arm,
        _paired_ratio_diff_bootstrap_ci,
        compute_val147_final_exam_summary,
    )

    standalone_root = Path(__file__).resolve().parents[3]
    prot = load_protected_splits(standalone_root / "manifests")
    val147 = sorted(prot["val"])
    val147_set = set(val147)
    assert len(val147) == 147 and scene_list_sha256(val147) == PINNED_VAL147_SHA256

    # 1. analyze_kick_recovery_cli refuses --expected-split val without --allow-final-exam-split val,
    #    refuses standalone CLI execution on val even WITH --allow-final-exam-split val, and refuses stdout/--out-json!
    base_val_cli = [
        "--expected-split", "val",
        "--arm", "a=.",
        "--nominal-arm", "na=.",
        "--nominal-dump", "na=.",
        "--dump-pair", "a=.:na",
        "--native-arm", "a",
        "--native-replay-arm", "a",
        "--graft-arm", "a",
        "--graft-replay-arm", "a",
        "--condition-on-nominal", "na",
    ]
    with pytest.raises(SystemExit, match="REFUSED.*--allow-final-exam-split val"):
        analyze_kick_recovery_cli(base_val_cli, emit_stdout=False)
    with pytest.raises(SystemExit, match="REFUSED.*standalone sealed val-147 analysis is forbidden"):
        analyze_kick_recovery_cli([*base_val_cli, "--allow-final-exam-split", "val"], emit_stdout=False)
    with pytest.raises(SystemExit, match="REFUSED.*disclosure is forbidden"):
        analyze_kick_recovery_cli(
            [*base_val_cli, "--allow-final-exam-split", "val"],
            emit_stdout=True,
            _inprocess_sealed_exam=True,
        )
    with pytest.raises(SystemExit, match="REFUSED.*disclosure is forbidden"):
        analyze_kick_recovery_cli(
            [*base_val_cli, "--allow-final-exam-split", "val", "--out-json", "/tmp/never.json"],
            emit_stdout=False,
            _inprocess_sealed_exam=True,
        )

    # 1b. Standalone scripts/aggregate_results.py refuses --expected-split val AND refuses any shard containing sealed scenes!
    agg_py = standalone_root / "scripts" / "aggregate_results.py"
    p_agg_val_flag = _sub3.run(
        [_sys3.executable, "-O", str(agg_py), "--expected-split", "val", "--arm", "x=."],
        capture_output=True, text=True, check=False,
    )
    assert p_agg_val_flag.returncode != 0 and "invalid choice: 'val'" in p_agg_val_flag.stderr

    # 2. eval_cube_alpasim.py refuses invalid --expected-deranged-dir-sha256 and non-deranged usage!
    ev_py = standalone_root / "scripts" / "eval_cube_alpasim.py"
    p_bad_dsha = _sub3.run(
        [
            _sys3.executable, "-O", str(ev_py),
            "--run-prefix", "t", "--split", "dev_60", "--ext-mode", "deranged",
            "--deranged-dir", "/tmp/x", "--expected-deranged-dir-sha256", "not_a_sha",
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_bad_dsha.returncode != 0 and "REFUSED" in p_bad_dsha.stderr
    p_wrong_mode = _sub3.run(
        [
            _sys3.executable, "-O", str(ev_py),
            "--run-prefix", "t", "--split", "dev_60", "--ext-mode", "matched",
            "--expected-deranged-dir-sha256", PINNED_M3_DERANGED_BANK_SHA256,
        ],
        capture_output=True, text=True, check=False,
    )
    assert p_wrong_mode.returncode != 0 and "only valid with --ext-mode deranged" in p_wrong_mode.stderr

    # 3. run_homotopy_alpasim.sh refuses HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256 mismatch before launch!
    runner_sh = standalone_root / "experiments" / "vision_bridge_bench" / "run_homotopy_alpasim.sh"
    sample_dev = next(iter(prot["m0_20"]))
    with _tmp3.TemporaryDirectory() as td:
        p = Path(td)
        fake_bank = p / "fake_bank"
        fake_bank.mkdir()
        (fake_bank / "donor.pt").write_bytes(b"fake_donor_bytes")
        p_der_mis = _sub3.run(
            ["bash", str(runner_sh), "0", "der_mis", sample_dev, "bridge_eval"],
            capture_output=True,
            text=True,
            env=dict(
                _os3.environ,
                HOMOTOPY_CODE_ROOT=str(standalone_root),
                HOMOTOPY_OUT_ROOT=str(p / "runs_der"),
                G55_ALPASIM_DIR=str(standalone_root / "manifests"),
                HOMOTOPY_EXT_MODE="deranged",
                HOMOTOPY_DERANGED_DIR=str(fake_bank),
                HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256="a" * 64,
                HF_HUB_CACHE=str(p / "no_hf"),
            ),
            check=False,
        )
        # Note: on <WORKSTATION> without /scratch/hf_cache, either V-JEPA2 preflight or deranged_dir_sha256 preflight refuses;
        # test stock_torch_fp32 (which needs no HF cache) with explicit HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256 to exercise the exact branch!
        assert p_der_mis.returncode != 0 and "REFUSED" in p_der_mis.stderr
        p_der_exact = _sub3.run(
            ["bash", str(runner_sh), "0", "der_exact", sample_dev, "stock_torch_fp32"],
            capture_output=True,
            text=True,
            env=dict(
                _os3.environ,
                HOMOTOPY_CODE_ROOT=str(standalone_root),
                HOMOTOPY_OUT_ROOT=str(p / "runs_der2"),
                G55_ALPASIM_DIR=str(standalone_root / "manifests"),
                HOMOTOPY_DERANGED_DIR=str(fake_bank),
                HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256="a" * 64,
            ),
            check=False,
        )
        assert p_der_exact.returncode != 0 and "deranged_dir_sha256 mismatch before launch" in p_der_exact.stderr

        # 4. _paired_ratio_diff_bootstrap_ci exact math, valid CI, zero-den safety, and type safety!
        ng_v = [0.80] * 70 + [0.40] * 77
        nn_v = [1.00] * 70 + [0.50] * 77
        kg_v = [0.40] * 70 + [0.15] * 77
        kn_v = [1.00] * 70 + [0.50] * 77
        rd_ok = _paired_ratio_diff_bootstrap_ci(ng_v, nn_v, kg_v, kn_v, n_resamples=2000, seed=42)
        want_nom_r = float(np.mean(ng_v) / np.mean(nn_v))
        want_kick_r = float(np.mean(kg_v) / np.mean(kn_v))
        assert abs(rd_ok["nom_ratio"] - want_nom_r) < 1e-12
        assert abs(rd_ok["kick_ratio"] - want_kick_r) < 1e-12
        assert abs(rd_ok["diff_ratio"] - (want_nom_r - want_kick_r)) < 1e-12
        assert rd_ok["ci95_lo"] > 0.35 and rd_ok["boot_frac_le_zero"] == 0.0 and rd_ok["n_nonpositive_den"] == 0
        rd_zero = _paired_ratio_diff_bootstrap_ci([0.5, 0.5], [1.0, 1.0], [0.2, 0.2], [0.0, 0.0], n_resamples=100)
        assert rd_zero["diff_ratio"] is None and rd_zero["ci95_lo"] is None
        with pytest.raises(ValueError, match="Non-numeric or boolean"):
            _paired_ratio_diff_bootstrap_ci([True, False], [1.0, 1.0], [0.5, 0.5], [1.0, 1.0])

        # 5. Full synthetic 18-arm val-147 authentication + Block A/B reconciliation + negative tests!
        code_sha = "1" * 64
        snap_sha = "2" * 64
        op_sha = "3" * 64
        runs_root = p / "m3_runs"
        mid = (len(val147) + 1) // 2
        halves = [("g0", val147[:mid]), ("g1", val147[mid:])]
        _pt_sha_by_tag: dict[str, str] = {}
        _pt_b_sha = _hl3.sha256(b"pt").hexdigest()
        for _tg_h, _sc_h in halves:
            _dh_h = _hl3.sha256()
            for _sid_h in _sc_h:
                _dh_h.update(f"{_sid_h}.pt".encode("utf-8"))
                _dh_h.update(_pt_b_sha.encode("utf-8"))
            _pt_sha_by_tag[_tg_h] = _dh_h.hexdigest()
        nat_pass_set = set(val147[:115])
        nat_pass_list = sorted(nat_pass_set)

        def _write_arm(
            prefix: str,
            *,
            mode: str,
            ext_mode: str,
            rig_canon: str,
            use_tele: bool,
            ckpt_sha: str,
            der_sha: str,
            kick_spec: str,
            score_val: float,
            off_n: int = 0,
            caf_n: int = 0,
            pass_override: set[str] | None = None,
        ) -> tuple[dict[str, str], dict[str, dict]]:
            shas: dict[str, str] = {}
            rolls: dict[str, dict] = {}
            idx_g = 0
            for gtag, sc_list in halves:
                sd = runs_root / f"val_{prefix}_{gtag}"
                sd.mkdir(parents=True, exist_ok=True)
                rows = []
                for c in sc_list:
                    is_off = 1 if idx_g < off_n else 0
                    is_caf = 1 if (off_n <= idx_g < off_n + caf_n) else 0
                    passed = (c in pass_override) if pass_override is not None else (score_val >= 0.5)
                    sc_eff = (score_val if (pass_override is None or c in pass_override) else 0.20)
                    row = {
                        "clipgt_id": c,
                        "score": sc_eff,
                        "passed": passed,
                        "metrics": {"collision_at_fault": is_caf, "offroad": is_off, "left_corridor_laterally": 0, "progress": 1.0},
                    }
                    rows.append(row)
                    rolls[c] = row
                    idx_g += 1
                raw_res = (_json3.dumps({"rollouts": rows}) + "\n").encode("utf-8")
                rsha = _hl3.sha256(raw_res).hexdigest()
                (sd / "results-summary.json").write_bytes(raw_res)
                from scripts.analyze_m3_val147_10hz import (
                    CANON_M3_DERANGED_BANK,
                    CANON_M3_DUMP_BASE,
                    REGISTERED_MV_CKPT_PATHS,
                    REGISTERED_MV_GCS_CKPTS,
                    REGISTERED_RAW_CKPT_PATHS,
                    REGISTERED_RAW_GCS_CKPTS,
                )
                ckpt_path_val = ""
                gcs_ckpt_val = ""
                if mode == "bridge_eval":
                    for _s, _sha in REGISTERED_GRAFT_SEED_SHA256S.items():
                        if ckpt_sha == _sha:
                            ckpt_path_val = REGISTERED_MV_CKPT_PATHS[_s]
                            gcs_ckpt_val = REGISTERED_MV_GCS_CKPTS[_s]
                    for _s, _sha in REGISTERED_RAW962_SEED_SHA256S.items():
                        if ckpt_sha == _sha:
                            ckpt_path_val = REGISTERED_RAW_CKPT_PATHS[_s]
                            gcs_ckpt_val = REGISTERED_RAW_GCS_CKPTS[_s]
                rep_dir_val = ""
                if mode == "iface_time_replay":
                    rep_dir_val = f"{CANON_M3_DUMP_BASE}/m3_10hz_val_nom_native"
                elif ext_mode == "replay":
                    rep_dir_val = f"{CANON_M3_DUMP_BASE}/m3_10hz_val_nom_mv962_{prefix.split('_')[-2]}"
                meta = {
                    "run_name": sd.name,
                    "gpu_id": ("0" if gtag == "g0" else "1"),
                    "mode": mode,
                    "ext_mode": ext_mode,
                    "cadence": "dual_phase",
                    "rig_canon": rig_canon,
                    "use_tele": use_tele,
                    "dtype": "fp32",
                    "warmup": "zero",
                    "kick_spec": kick_spec,
                    "alpha": (0.0 if mode == "stock_torch_fp32" else 1.0),
                    "ckpt_path": ckpt_path_val,
                    "gcs_ckpt": gcs_ckpt_val,
                    "ckpt_sha256": ckpt_sha,
                    "extra_ckpts_sha256": [],
                    "policy_pt_sha256": REGISTERED_POLICY_PT_SHA256,
                    "onnx_sha256": (REGISTERED_ONNX_SHA256 if mode == "stock_torch_fp32" else ""),
                    "slices_sha256": (REGISTERED_SLICES_SHA256 if mode == "stock_torch_fp32" else ""),
                    "encoder_revision": (REGISTERED_ENCODER_REVISION if mode == "bridge_eval" else ""),
                    "encoder_weights_sha256": (REGISTERED_ENCODER_WEIGHTS_SHA256 if mode == "bridge_eval" else ""),
                    "encoder_dtype": (REGISTERED_ENCODER_DTYPE if mode == "bridge_eval" else ""),
                    "deranged_dir": (CANON_M3_DERANGED_BANK if der_sha else ""),
                    "deranged_dir_sha256": der_sha,
                    "replay_dir": rep_dir_val,
                    "replay_dir_sha256": (_pt_sha_by_tag[gtag] if (mode == "iface_time_replay" or ext_mode == "replay") else ""),
                    "code_sha256": code_sha,
                    "manifests_sha256": REGISTERED_MANIFESTS_SHA256,
                    "snapshot_sha256": snap_sha,
                    "openpilot_code_sha256": op_sha,
                    "scenes": sc_list,
                    "dump_dir": f"{CANON_M3_DUMP_BASE}/{prefix}",
                    "dump_images": False,
                    "dump_ext": prefix.startswith("m3_10hz_val_nom_mv962_"),
                    "dump_ext_spec": "",
                    "dump_dir_sha256": _pt_sha_by_tag[gtag],
                    "results_summary_sha256": rsha,
                }
                (sd / "run_meta.json").write_text(_json3.dumps(meta))
                shas[sd.name] = rsha
            return shas, rolls

        nat_shas, _ = _write_arm(
            "m3_10hz_val_nom_native", mode="stock_torch_fp32", ext_mode="matched", rig_canon="modelview",
            use_tele=False, ckpt_sha="", der_sha="", kick_spec="", score_val=0.80, pass_override=nat_pass_set,
        )
        kl_nat_shas, kl_nat_rolls = _write_arm(
            "m3_10hz_val_kick_native_live", mode="stock_torch_fp32", ext_mode="matched", rig_canon="modelview",
            use_tele=False, ckpt_sha="", der_sha="", kick_spec="t0=30,dur=8,dlat=1.5,alt_sign=1", score_val=0.70,
        )
        kr_nat_shas, kr_nat_rolls = _write_arm(
            "m3_10hz_val_kick_native_replay", mode="iface_time_replay", ext_mode="matched", rig_canon="modelview",
            use_tele=False, ckpt_sha="", der_sha="", kick_spec="t0=30,dur=8,dlat=1.5,alt_sign=1", score_val=0.08,
        )
        mv_nom_shas, mv_nom_rolls = {}, {}
        mv_der_shas, mv_der_rolls = {}, {}
        raw_nom_shas, raw_nom_rolls = {}, {}
        kl_mv_shas, kl_mv_rolls = {}, {}
        kr_mv_shas, kr_mv_rolls = {}, {}
        for s in SEEDS:
            mv_nom_shas[s], mv_nom_rolls[s] = _write_arm(
                f"m3_10hz_val_nom_mv962_{s}", mode="bridge_eval", ext_mode="matched", rig_canon="modelview",
                use_tele=False, ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S[s], der_sha="", kick_spec="", score_val=0.62, off_n=5, caf_n=8,
            )
            mv_der_shas[s], mv_der_rolls[s] = _write_arm(
                f"m3_10hz_val_der_mv962_{s}", mode="bridge_eval", ext_mode="deranged", rig_canon="modelview",
                use_tele=False, ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S[s], der_sha=PINNED_M3_DERANGED_BANK_SHA256, kick_spec="", score_val=0.12,
            )
            raw_nom_shas[s], raw_nom_rolls[s] = _write_arm(
                f"m3_10hz_val_nom_raw962_{s}", mode="bridge_eval", ext_mode="matched", rig_canon="none",
                use_tele=True, ckpt_sha=REGISTERED_RAW962_SEED_SHA256S[s], der_sha="", kick_spec="", score_val=0.52, off_n=14, caf_n=6,
            )
            kl_mv_shas[s], kl_mv_rolls[s] = _write_arm(
                f"m3_10hz_val_kick_mv962_{s}_live", mode="bridge_eval", ext_mode="matched", rig_canon="modelview",
                use_tele=False, ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S[s], der_sha="", kick_spec="t0=30,dur=8,dlat=1.5,alt_sign=1", score_val=0.28,
            )
            kr_mv_shas[s], kr_mv_rolls[s] = _write_arm(
                f"m3_10hz_val_kick_mv962_{s}_replay", mode="bridge_eval", ext_mode="replay", rig_canon="modelview",
                use_tele=False, ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S[s], der_sha="", kick_spec="t0=30,dur=8,dlat=1.5,alt_sign=1", score_val=0.06,
            )

        # Clean Block A loads succeed for all 4 arm types!
        a_nat, a_nat_shas, a_op1, _ = _load_authenticated_val147_arm(
            runs_root, "m3_10hz_val_nom_native", expected_mode="stock_torch_fp32", expected_ext_mode="matched",
            expected_rig_canon="modelview", expected_use_tele=False, expected_ckpt_sha="", expected_deranged_sha="",
            expected_code_sha=code_sha, expected_snapshot_sha=snap_sha, expected_scenes=val147_set,
        )
        a_der, _, _, a_der_metas = _load_authenticated_val147_arm(
            runs_root, "m3_10hz_val_der_mv962_s7", expected_mode="bridge_eval", expected_ext_mode="deranged",
            expected_rig_canon="modelview", expected_use_tele=False, expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s7"],
            expected_deranged_sha=PINNED_M3_DERANGED_BANK_SHA256, expected_code_sha=code_sha,
            expected_snapshot_sha=snap_sha, expected_scenes=val147_set,
        )
        a_raw, _, _, a_raw_metas = _load_authenticated_val147_arm(
            runs_root, "m3_10hz_val_nom_raw962_s7", expected_mode="bridge_eval", expected_ext_mode="matched",
            expected_rig_canon="none", expected_use_tele=True, expected_ckpt_sha=REGISTERED_RAW962_SEED_SHA256S["s7"],
            expected_deranged_sha="", expected_code_sha=code_sha, expected_snapshot_sha=snap_sha, expected_scenes=val147_set,
        )
        assert len(a_nat) == 147 and len(a_der) == 147 and len(a_raw) == 147 and a_op1 == {op_sha}

        # Negative Block A tests: wrong deranged SHA, wrong rig_canon, wrong snapshot, nested summary -> ALL FAIL CLOSED!
        with pytest.raises(RuntimeError, match="deranged_dir_sha256"):
            _load_authenticated_val147_arm(
                runs_root, "m3_10hz_val_der_mv962_s7", expected_mode="bridge_eval", expected_ext_mode="deranged",
                expected_rig_canon="modelview", expected_use_tele=False, expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s7"],
                expected_deranged_sha="0" * 64, expected_code_sha=code_sha, expected_snapshot_sha=snap_sha, expected_scenes=val147_set,
            )
        with pytest.raises(RuntimeError, match="rig_canon"):
            _load_authenticated_val147_arm(
                runs_root, "m3_10hz_val_nom_raw962_s7", expected_mode="bridge_eval", expected_ext_mode="matched",
                expected_rig_canon="modelview", expected_use_tele=True, expected_ckpt_sha=REGISTERED_RAW962_SEED_SHA256S["s7"],
                expected_deranged_sha="", expected_code_sha=code_sha, expected_snapshot_sha=snap_sha, expected_scenes=val147_set,
            )
        with pytest.raises(RuntimeError, match="snapshot_sha256"):
            _load_authenticated_val147_arm(
                runs_root, "m3_10hz_val_nom_native", expected_mode="stock_torch_fp32", expected_ext_mode="matched",
                expected_rig_canon="modelview", expected_use_tele=False, expected_ckpt_sha="", expected_deranged_sha="",
                expected_code_sha=code_sha, expected_snapshot_sha="f" * 64, expected_scenes=val147_set,
            )
        # Gate 3 Round 10 High #5 + Round 11 #3: Block A rejects whitespace/mixed-case metadata, wrong deranged_dir/dump_dir/ckpt_path/gcs_ckpt/gpu_id,
        # wrong dump_images/dump_ext/dump_ext_spec, and uppercase hex digests!
        der_g0_meta_p = runs_root / "val_m3_10hz_val_der_mv962_s7_g0" / "run_meta.json"
        saved_der_meta = der_g0_meta_p.read_text(encoding="utf-8")
        for bad_patch, match_pat in (
            ({"cadence": "dual_phase "}, "noncanonical cadence"),
            ({"rig_canon": "ModelView"}, "noncanonical rig_canon"),
            ({"gpu_id": "1"}, "noncanonical gpu_id"),
            ({"deranged_dir": "/tmp/alternate_bank"}, "noncanonical deranged_dir"),
            ({"dump_dir": "/tmp/alternate_dump"}, "noncanonical dump_dir"),
            ({"dump_images": True}, "dump_images="),
            ({"dump_ext": True}, "dump_ext="),
            ({"dump_ext_spec": "vjepa2_wt_4x8_4f"}, "noncanonical dump_ext_spec"),
            ({"ckpt_path": "/tmp/alternate_ckpt.pt"}, "ckpt_path="),
            ({"gcs_ckpt": "wrong/blob.pt"}, "gcs_ckpt="),
            ({"deranged_dir_sha256": PINNED_M3_DERANGED_BANK_SHA256.upper()}, "Noncanonical SHA-256"),
        ):
            der_g0_meta_p.write_text(_json3.dumps({**_json3.loads(saved_der_meta), **bad_patch}))
            with pytest.raises(RuntimeError, match=match_pat):
                _load_authenticated_val147_arm(
                    runs_root, "m3_10hz_val_der_mv962_s7", expected_mode="bridge_eval", expected_ext_mode="deranged",
                    expected_rig_canon="modelview", expected_use_tele=False, expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s7"],
                    expected_ckpt_path="/data/vision_graft_bench/ckpts/7290cda337d1f2d5_wild_mv962_6m_lswft_s7_16k_final.pt",
                    expected_gcs_ckpt="homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt",
                    expected_dump_ext=False,
                    expected_deranged_sha=PINNED_M3_DERANGED_BANK_SHA256, expected_code_sha=code_sha,
                    expected_snapshot_sha=snap_sha, expected_scenes=val147_set,
                )
        der_g0_meta_p.write_text(saved_der_meta)
        nested_d = runs_root / "val_m3_10hz_val_nom_native_g0" / "sim" / "aggregate"
        nested_d.mkdir(parents=True)
        (nested_d / "results-summary.json").write_text("{}")
        with pytest.raises(RuntimeError, match="unexpected nested"):
            _load_authenticated_val147_arm(
                runs_root, "m3_10hz_val_nom_native", expected_mode="stock_torch_fp32", expected_ext_mode="matched",
                expected_rig_canon="modelview", expected_use_tele=False, expected_ckpt_sha="", expected_deranged_sha="",
                expected_code_sha=code_sha, expected_snapshot_sha=snap_sha, expected_scenes=val147_set,
            )
        (nested_d / "results-summary.json").unlink()

        # Build authentic producer-reconciled per-seed Block B summaries on val-147!
        def _mk_dump_row(lat: float, curv: float, lat_err: float, stab: bool, lticks: int) -> dict[str, Any]:
            return {
                "mean_counter_lat_accel_3s": lat,
                "mean_counter_lat_accel_early_desc": lat,
                "mean_counter_curv_3s": curv,
                "peak_counter_lat_accel_3s": lat * 1.5,
                "counter_latency_ticks": lticks,
                "censored_latency_ticks": (31 if lticks == -1 else lticks),
                "pre_kick_max_abs_dlat_accel": 0.0,
                "pre_kick_max_abs_dcurv": 0.0,
                "max_realized_dk_err": 0.0,
                "lat_err_kick_end_m": lat_err,
                "peak_lat_err_4s_m": lat_err,
                "mean_abs_lat_err_post_m": lat_err,
                "settled_lat_err_4s_m": lat_err * 0.5,
                "abs_lat_err_return_m": (0.4 if stab else 0.0),
                "settled_return_to_origin": stab,
                "settled_parallel_lane": False,
                "settled_stabilized": stab,
                "odd_even_active_frac_kicked": 0.95,
                "odd_even_active_frac_nom": 0.95,
            }

        arm4 = ("kick_native_live", "kick_native_replay", "kick_graft_live", "kick_graft_replay")
        pair3 = (
            ("kick_native_live", "kick_native_replay"),
            ("kick_graft_live", "kick_graft_replay"),
            ("kick_graft_live", "kick_native_live"),
        )
        nat_pass_sha = scene_list_sha256(nat_pass_list)
        val_per_seed: dict[str, dict[str, Any]] = {}
        for s in SEEDS:
            s_rolls = {
                "nom_native": a_nat,
                "nom_graft": mv_nom_rolls[s],
                "kick_native_live": kl_nat_rolls,
                "kick_native_replay": kr_nat_rolls,
                "kick_graft_live": kl_mv_rolls[s],
                "kick_graft_replay": kr_mv_rolls[s],
            }
            s_dumps = {
                "kick_native_live": {c: _mk_dump_row(0.32, 0.0025, 0.25, True, 5) for c in val147},
                "kick_native_replay": {c: _mk_dump_row(0.00, 0.0000, 1.50, False, -1) for c in val147},
                "kick_graft_live": {c: _mk_dump_row(0.14, 0.0010, 0.65, (i < 40), (9 if i < 90 else -1)) for i, c in enumerate(val147)},
                "kick_graft_replay": {c: _mk_dump_row(0.00, 0.0000, 1.50, False, -1) for c in val147},
            }
            s_sum_all = {an: summarize_rollouts(s_rolls[an]) for an in arm4}
            s_sum_c = {an: summarize_rollouts({c: s_rolls[an][c] for c in nat_pass_list}) for an in arm4}
            s_trj_all = {an: _summarize_dump_metrics(s_dumps[an], val147) for an in arm4}
            s_trj_c = {an: _summarize_dump_metrics(s_dumps[an], nat_pass_list) for an in arm4}
            s_cmp_all = {f"{a}_vs_{b}": compare_arms(s_rolls[a], s_rolls[b]) for a, b in pair3}
            s_cmp_c = {f"{a}_vs_{b}": compare_arms({c: s_rolls[a][c] for c in nat_pass_list}, {c: s_rolls[b][c] for c in nat_pass_list}) for a, b in pair3}
            s_csc_all = {f"{a}_vs_{b}": _compare_dump_arms(s_dumps[a], s_dumps[b], val147, rollouts_a=s_rolls[a], rollouts_b=s_rolls[b]) for a, b in pair3}
            s_csc_c = {f"{a}_vs_{b}": _compare_dump_arms(s_dumps[a], s_dumps[b], nat_pass_list, rollouts_a=s_rolls[a], rollouts_b=s_rolls[b]) for a, b in pair3}
            s_adj = _evaluate_registered_adjudication(
                comps_all=s_cmp_all, comps_cond=s_cmp_c, traj_all=s_trj_all, traj_cond=s_trj_c,
                cs_comps_all=s_csc_all, cs_comps_cond=s_csc_c,
                native_arm="kick_native_live", native_replay_arm="kick_native_replay",
                graft_arm="kick_graft_live", graft_replay_arm="kick_graft_replay",
                graft_ckpt_sha256=REGISTERED_GRAFT_SEED_SHA256S[s], is_registered_kick=True, expected_cadence="dual_phase",
            )
            val_per_seed[s] = {
                "split": "val",
                "expected_cadence": "dual_phase",
                "expected_kick_spec": "t0=30,dur=8,dlat=1.5,alt_sign=1",
                "gate2_code_sha256": code_sha,
                "gate2_manifests_sha256": REGISTERED_MANIFESTS_SHA256,
                "gate2_snapshot_sha256": snap_sha,
                "graft_ckpt_sha256": REGISTERED_GRAFT_SEED_SHA256S[s],
                "is_registered_primary_ckpt": (s == "s7"),
                "is_registered_cadence": True,
                "is_registered_kick": True,
                "is_registered_primary_exam": (s == "s7"),
                "n_total": 147,
                "condition_arm": "nom_native",
                "n_conditioned_nominal_pass": len(nat_pass_list),
                "conditioned_scenes_sha256": nat_pass_sha,
                "conditioning_audit": {
                    "locked_manifest_count": len(nat_pass_list),
                    "locked_manifest_sha256": nat_pass_sha,
                    "fresh_native_pass_count": len(nat_pass_list),
                    "fresh_native_pass_sha256": nat_pass_sha,
                    "sym_diff_count": 0,
                    "dropped_vs_locked48": [],
                    "added_vs_locked48": [],
                },
                "conditioned_scenes": list(nat_pass_list),
                "adjudication": s_adj,
                "summaries_all": s_sum_all,
                "summaries_nominal_pass": s_sum_c,
                "comparisons_all": s_cmp_all,
                "comparisons_nominal_pass": s_cmp_c,
                "trajectory_control_all": s_trj_all,
                "trajectory_control_nominal_pass": s_trj_c,
                "counter_steer_comparisons_all": s_csc_all,
                "counter_steer_comparisons_nominal_pass": s_csc_c,
                "ratios_vs_native_all": _compute_ratios_vs_native(
                    s_sum_all, s_trj_all, "kick_native_live", arm_rollouts=s_rolls, per_scene_dump=s_dumps, scene_subset=val147
                ),
                "ratios_vs_native_nominal_pass": _compute_ratios_vs_native(
                    s_sum_c, s_trj_c, "kick_native_live", arm_rollouts=s_rolls, per_scene_dump=s_dumps, scene_subset=nat_pass_list
                ),
                "per_scene_control_summary": {
                    an: {
                        c: {
                            "mean_counter_lat_accel_3s": float(s_dumps[an][c]["mean_counter_lat_accel_3s"]),
                            "mean_counter_curv_3s": float(s_dumps[an][c]["mean_counter_curv_3s"]),
                            "mean_abs_lat_err_post_m": float(s_dumps[an][c]["mean_abs_lat_err_post_m"]),
                            "abs_lat_err_return_m": float(s_dumps[an][c]["abs_lat_err_return_m"]),
                            "counter_latency_ticks": int(s_dumps[an][c]["counter_latency_ticks"]),
                            "censored_latency_ticks": int(s_dumps[an][c]["censored_latency_ticks"]),
                            "settled_return_to_origin": s_dumps[an][c]["settled_return_to_origin"],
                            "settled_parallel_lane": s_dumps[an][c]["settled_parallel_lane"],
                            "settled_stabilized": s_dumps[an][c]["settled_stabilized"],
                            "odd_even_active_frac_kicked": float(s_dumps[an][c]["odd_even_active_frac_kicked"]),
                            "odd_even_active_frac_nom": float(s_dumps[an][c]["odd_even_active_frac_nom"]),
                        }
                        for c in val147
                    }
                    for an in arm4
                },
                "authenticated_shard_results_sha256": {
                    "nom_native": a_nat_shas,
                    "kick_native_live": kl_nat_shas,
                    "kick_native_replay": kr_nat_shas,
                    "nom_graft": mv_nom_shas[s],
                    "kick_graft_live": kl_mv_shas[s],
                    "kick_graft_replay": kr_mv_shas[s],
                },
                "authenticated_arm_rollouts": s_rolls,
            }

        cond_ok, b_knl, b_knr, b_kgl, b_kgr, op_b = _extract_authenticated_val147_block_b(
            val_per_seed, runs_root, val147_set,
            expected_code_sha=code_sha, expected_snapshot_sha=snap_sha,
            block_a_nom_nat_shas=a_nat_shas, block_a_nom_nat_rolls=a_nat,
            block_a_nom_mv_shas=mv_nom_shas, block_a_nom_mv_rolls=mv_nom_rolls,
        )
        assert cond_ok == nat_pass_list and op_b == {op_sha}

        # Block B negative tests: cross-block mismatch, fabricated coupled score, wrong code_sha, non-bool -> ALL FAIL CLOSED!
        with pytest.raises(RuntimeError, match="Block A nom_native shard SHAs diverged"):
            _extract_authenticated_val147_block_b(
                val_per_seed, runs_root, val147_set,
                expected_code_sha=code_sha, expected_snapshot_sha=snap_sha,
                block_a_nom_nat_shas={"wrong": "0" * 64}, block_a_nom_nat_rolls=a_nat,
                block_a_nom_mv_shas=mv_nom_shas, block_a_nom_mv_rolls=mv_nom_rolls,
            )
        with pytest.raises(RuntimeError, match="gate2_code_sha256"):
            _extract_authenticated_val147_block_b(
                val_per_seed, runs_root, val147_set,
                expected_code_sha="9" * 64, expected_snapshot_sha=snap_sha,
                block_a_nom_nat_shas=a_nat_shas, block_a_nom_nat_rolls=a_nat,
                block_a_nom_mv_shas=mv_nom_shas, block_a_nom_mv_rolls=mv_nom_rolls,
            )
        fab_ps = {
            s: {
                **val_per_seed[s],
                "counter_steer_comparisons_all": {
                    **val_per_seed[s]["counter_steer_comparisons_all"],
                    "kick_graft_live_vs_kick_graft_replay": {
                        **val_per_seed[s]["counter_steer_comparisons_all"]["kick_graft_live_vs_kick_graft_replay"],
                        "coupled_score_gain": {
                            **val_per_seed[s]["counter_steer_comparisons_all"]["kick_graft_live_vs_kick_graft_replay"]["coupled_score_gain"],
                            "mean_diff": 99.0,
                        },
                    },
                },
            }
            for s in SEEDS
        }
        with pytest.raises(RuntimeError, match="diverged from producer _compare_dump_arms"):
            _extract_authenticated_val147_block_b(
                fab_ps, runs_root, val147_set,
                expected_code_sha=code_sha, expected_snapshot_sha=snap_sha,
                block_a_nom_nat_shas=a_nat_shas, block_a_nom_nat_rolls=a_nat,
                block_a_nom_mv_shas=mv_nom_shas, block_a_nom_mv_rolls=mv_nom_rolls,
            )

        # 6. Full Milestone 3 Claim 1 / Claim 2 (PASS & KILL) / Claim 3 adjudication!
        m3_out = compute_val147_final_exam_summary(
            per_seed_summaries=val_per_seed,
            nom_nat=a_nat, nom_mv=mv_nom_rolls, der_mv=mv_der_rolls, nom_raw=raw_nom_rolls,
            kick_nat_live=b_knl, kick_nat_rep=b_knr, kick_mv_live=b_kgl, kick_mv_rep=b_kgr,
            val147=val147, cond_scenes=cond_ok,
        )
        assert m3_out["headline_verdicts"]["claim1"] == "CLAIM1_PASS"
        assert m3_out["headline_verdicts"]["claim2"] == "CLAIM2_PASS"
        assert m3_out["claim2_10hz_camera_canonicalization"]["safety_breakdown_side_by_side"]["mv962_offroad_mean"] == 5.0
        assert m3_out["claim2_10hz_camera_canonicalization"]["safety_breakdown_side_by_side"]["raw962_offroad_mean"] == 14.0
        assert m3_out["headline_verdicts"]["claim3_regime_all"] == "CADENCE_MATCHED_10HZ_NOMINAL_VS_PERTURBATION_RECOVERY_GAP"
        assert m3_out["headline_verdicts"]["claim3_nom_ratio_drop_ci95_gt_zero_all"] is True
        # Gate 3 Round 8 #4: EVERY per-seed ratio in BOTH populations includes paired bootstrap 95% CIs!
        for rpop in ("per_seed_ratios_all", "per_seed_ratios_nominal_pass"):
            for s_k in SEEDS:
                sr = m3_out["claim3_10hz_perturbation_recovery"][rpop][s_k]
                for b_k in ("nom_score_ratio_boot", "recovery_score_ratio_boot", "counter_lat_accel_ratio_boot", "counter_curv_ratio_boot"):
                    assert sr[b_k]["ratio"] is not None and sr[b_k]["ci95_lo"] is not None and sr[b_k]["ci95_hi"] is not None
                assert sr["nom_ratio_minus_kick_ratio_boot"]["ci95_lo"] > 0.0
        # Gate 3 Blocker #2: verify ALL registered pooled 3-seed Live vs Replay control endpoints in BOTH populations!
        for pop_key, exp_n in (("pooled_all", 147), ("pooled_nominal_pass", len(nat_pass_list))):
            pb = m3_out["claim3_10hz_perturbation_recovery"][pop_key]
            assert pb["n"] == exp_n
            assert abs(pb["graft_live_minus_replay_counter_lat_boot"]["mean_diff"] - 0.14) < 1e-6
            assert pb["graft_live_minus_replay_counter_lat_boot"]["p_signflip_perm"] < 0.001
            assert abs(pb["graft_live_minus_replay_counter_curv_boot"]["mean_diff"] - 0.0010) < 1e-6
            assert pb["graft_live_minus_replay_counter_curv_sign"]["n_pos"] == exp_n
            assert pb["graft_live_minus_replay_counter_curv_sign"]["p_sign"] < 0.001
            assert pb["graft_live_counter_curv_sign_vs_zero"]["n_pos"] == exp_n
            assert abs(pb["graft_live_minus_replay_lat_err_reduction_m_boot"]["mean_diff"] - 0.85) < 1e-6
            assert pb["graft_live_minus_replay_lat_err_reduction_m_boot"]["p_signflip_perm"] < 0.001
        # Gate 3 Blocker #1: sealed blinded verifier authenticates shards without exposing scores & rejects tampered SHAs!
        from scripts.eval_cube_alpasim import _verify_sealed_arm_blinded

        val_nat_dirs = [runs_root / "val_m3_10hz_val_nom_native_g0", runs_root / "val_m3_10hz_val_nom_native_g1"]
        blind_ok = _verify_sealed_arm_blinded(
            "m3_10hz_val_nom_native",
            "val",
            val_nat_dirs,
            val147_set,
            expected_code_sha=code_sha,
            expected_manifests_sha=REGISTERED_MANIFESTS_SHA256,
            expected_snapshot_sha=snap_sha,
        )
        assert blind_ok["blinded_authenticated"] is True and blind_ok["n_scenes"] == 147
        assert "score" not in _json3.dumps(blind_ok) and "pass" not in _json3.dumps(blind_ok)
        orig_g0_bytes = (val_nat_dirs[0] / "results-summary.json").read_bytes()
        (val_nat_dirs[0] / "results-summary.json").write_text('{"rollouts": []}')
        with pytest.raises(RuntimeError, match="SHA mismatch"):
            _verify_sealed_arm_blinded(
                "m3_10hz_val_nom_native",
                "val",
                val_nat_dirs,
                val147_set,
                expected_code_sha=code_sha,
                expected_manifests_sha=REGISTERED_MANIFESTS_SHA256,
                expected_snapshot_sha=snap_sha,
            )
        (val_nat_dirs[0] / "results-summary.json").write_bytes(orig_g0_bytes)
        runner_txt = runner_sh.read_text(encoding="utf-8")
        assert "HOMOTOPY_SEALED_COMPLETE" in runner_txt and "IS_SEALED_EXAM" in runner_txt
        ev_txt = ev_py.read_text(encoding="utf-8")
        assert "_verify_sealed_arm_blinded" in ev_txt and "scores suppressed until full exam adjudication" in ev_txt

        # Gate 3 Blocker #3 + Round 5 #1 + Round 6 #1/#2: sealed val launches bind strictly to the 18 registered arms,
        # canonical g0/g1 shards, canonical output/lock/dump/replay/deranged roots, and COMPLETE launch parameters!
        val_scene0 = val147[0]
        val_g0_csv = ",".join(val147[:mid])
        canon_shard = "val_m3_10hz_val_nom_native_g0"
        real_canon_out = "/data/vision_graft_bench/runs"
        real_canon_dump = "/data/alpasim/vision_graft_bench/dumps/m3_10hz_val_nom_native"
        from scripts.eval_cube_alpasim import _compute_snapshot_sha256 as _comp_snap3

        live_code_sha, live_man_sha, live_snap_sha = _comp_snap3(standalone_root)
        _h_op_live = _hl3.sha256()
        _repo_g55_live = Path(_os3.environ.get("HOMOTOPY_REPO", str(Path.home() / "git" / "g55")))
        _alp_g55_live = _repo_g55_live / "software" / "alpasim"
        for _lbl_ol, _p_ol in (
            ("openpilot_driver/driver.py", _alp_g55_live / "openpilot_driver" / "driver.py"),
            ("openpilot_driver/policy.py", _alp_g55_live / "openpilot_driver" / "policy.py"),
            ("openpilot_driver/views.py", _alp_g55_live / "openpilot_driver" / "views.py"),
            ("openpilot_model/op011.py", _repo_g55_live / "software" / "openpilot_model" / "op011.py"),
        ):
            _h_op_live.update(_lbl_ol.encode("utf-8"))
            _h_op_live.update(_p_ol.resolve().read_bytes())
        live_op_sha = _h_op_live.hexdigest()
        real_sealed_env = dict(
            _os3.environ,
            HOMOTOPY_CODE_ROOT=str(standalone_root),
            HOMOTOPY_OUT_ROOT=real_canon_out,
            HOMOTOPY_LOCK_DIR=real_canon_out,
            G55_ALPASIM_DIR=str(standalone_root / "manifests"),
            HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT="val",
            HOMOTOPY_ALPHA="0.0",
            HOMOTOPY_RIG_CANON="modelview",
            HOMOTOPY_USE_TELE="0",
            HOMOTOPY_EXT_MODE="matched",
            HOMOTOPY_CADENCE="dual_phase",
            HOMOTOPY_DUMP_IMAGES="0",
            HOMOTOPY_DUMP_EXT="0",
            HOMOTOPY_DUMP_DIR=real_canon_dump,
            HOMOTOPY_EXPECTED_CODE_SHA256=live_code_sha,
            HOMOTOPY_EXPECTED_MANIFESTS_SHA256=live_man_sha,
            HOMOTOPY_EXPECTED_SNAPSHOT_SHA256=live_snap_sha,
            HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256=live_op_sha,
        )
        # Round 5 #1 + Round 6 #1/#2 + Round 9 #1: REAL unmodified eval_cube_alpasim.py & run_homotopy_alpasim.sh refuse
        # alternate prefixes, whitespace-padded flags/digests, alternate OUT_ROOT / LOCK_DIR / DUMP_DIR, non-canonical scene slices,
        # wrong alpha, extra ensemble ckpts, wrong dump flags, and wrong replay_dir!
        for bad_ev_args in (
            ["--use-tele", " 0", "--dump-images", "0", "--dump-ext", "0"],
            ["--use-tele", "0", "--dump-images", "0 ", "--dump-ext", "0"],
            ["--use-tele", "0", "--dump-images", "0", "--dump-ext", "0 "],
            ["--use-tele", "0", "--dump-images", "0", "--dump-ext", "0", "--expected-ckpt-sha256", "   "],
            ["--use-tele", "0", "--dump-images", "0", "--dump-ext", "0", "--dump-dir", real_canon_dump + "/"],
        ):
            p_ws_ev = _sub3.run(
                [
                    _sys3.executable, "-O", str(ev_py),
                    "--run-prefix", "m3_10hz_val_nom_native", "--split", "val", "--allow-final-exam-split", "val",
                    "--mode", "stock_torch_fp32", "--rig-canon", "modelview", "--cadence", "dual_phase",
                    *([] if "--dump-dir" in bad_ev_args else ["--dump-dir", real_canon_dump]),
                    *bad_ev_args,
                ],
                capture_output=True, text=True, check=False,
            )
            assert p_ws_ev.returncode != 0, f"eval_cube_alpasim.py accepted whitespace/noncanonical args: {bad_ev_args}"
        p_unreg_ev = _sub3.run(
            [
                _sys3.executable, "-O", str(ev_py),
                "--run-prefix", "bogus_val_retry", "--split", "val", "--allow-final-exam-split", "val",
                "--mode", "stock_torch_fp32", "--rig-canon", "modelview", "--use-tele", "0",
                "--cadence", "dual_phase", "--dump-dir", real_canon_dump,
            ],
            capture_output=True, text=True, check=False,
        )
        assert p_unreg_ev.returncode != 0 and "Unregistered sealed val-147 --run-prefix" in p_unreg_ev.stderr
        p_baddump_ev = _sub3.run(
            [
                _sys3.executable, "-O", str(ev_py),
                "--run-prefix", "m3_10hz_val_nom_native", "--split", "val", "--allow-final-exam-split", "val",
                "--mode", "stock_torch_fp32", "--rig-canon", "modelview", "--use-tele", "0",
                "--cadence", "dual_phase", "--dump-dir", "/tmp/alternate_dump_bypass",
            ],
            capture_output=True, text=True, check=False,
        )
        assert p_baddump_ev.returncode != 0 and "requires exact canonical --dump-dir" in p_baddump_ev.stderr
        p_unreg_sh = _sub3.run(
            ["bash", str(runner_sh), "0", "val_bogus_retry_g0", val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=real_sealed_env, check=False,
        )
        assert p_unreg_sh.returncode != 0 and "not one of the 36 registered Milestone 3 canonical shards" in p_unreg_sh.stderr
        p_alt_out = _sub3.run(
            ["bash", str(runner_sh), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(real_sealed_env, HOMOTOPY_OUT_ROOT=str(p / "alt_out")), check=False,
        )
        assert p_alt_out.returncode != 0 and "requires exact canonical HOMOTOPY_OUT_ROOT" in p_alt_out.stderr
        p_alt_lock = _sub3.run(
            ["bash", str(runner_sh), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(real_sealed_env, HOMOTOPY_LOCK_DIR=str(p / "alt_lock")), check=False,
        )
        assert p_alt_lock.returncode != 0 and "requires exact canonical HOMOTOPY_LOCK_DIR" in p_alt_lock.stderr
        p_alt_dump = _sub3.run(
            ["bash", str(runner_sh), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(real_sealed_env, HOMOTOPY_DUMP_DIR=str(p / "alt_dump")), check=False,
        )
        assert p_alt_dump.returncode != 0 and "requires exact canonical HOMOTOPY_DUMP_DIR" in p_alt_dump.stderr
        p_badslice_sh = _sub3.run(
            ["bash", str(runner_sh), "0", canon_shard, val_scene0, "stock_torch_fp32"],
            capture_output=True, text=True, env=real_sealed_env, check=False,
        )
        assert p_badslice_sh.returncode != 0 and "do not match canonical g0 assignment" in p_badslice_sh.stderr
        p_bad_alpha = _sub3.run(
            ["bash", str(runner_sh), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(real_sealed_env, HOMOTOPY_ALPHA="0.5"), check=False,
        )
        assert p_bad_alpha.returncode != 0 and "HOMOTOPY_ALPHA" in p_bad_alpha.stderr
        # Gate 3 Round 7 #1: NaN and 0.9999999995 (near-1.0 native blend leak!) MUST BOTH be rejected in runner AND offline!
        mv_s7_shard = "val_m3_10hz_val_nom_mv962_s7_g0"
        mv_s7_env = dict(
            real_sealed_env,
            HOMOTOPY_ALPHA="1.0",
            HOMOTOPY_DUMP_EXT="1",
            HOMOTOPY_DUMP_DIR="/data/alpasim/vision_graft_bench/dumps/m3_10hz_val_nom_mv962_s7",
            HOMOTOPY_CKPT="/data/vision_graft_bench/ckpts/7290cda337d1f2d5_wild_mv962_6m_lswft_s7_16k_final.pt",
            HOMOTOPY_GCS_CKPT="homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt",
            HOMOTOPY_EXPECTED_CKPT_SHA256=REGISTERED_GRAFT_SEED_SHA256S["s7"],
        )
        # Gate 3 Round 10 High #4 + Round 11 #3: alternate GCS ckpt or alternate gpu-host HOMOTOPY_CKPT path MUST fail even when SHA matches!
        p_alt_gcs = _sub3.run(
            [
                _sys3.executable, "-O", str(ev_py),
                "--run-prefix", "m3_10hz_val_nom_mv962_s7", "--split", "val", "--allow-final-exam-split", "val",
                "--mode", "bridge_eval", "--rig-canon", "modelview", "--use-tele", "0", "--cadence", "dual_phase",
                "--dump-images", "0", "--dump-ext", "1",
                "--dump-dir", "/data/alpasim/vision_graft_bench/dumps/m3_10hz_val_nom_mv962_s7",
                "--gcs-ckpt", "alternate/unregistered_copy.pt",
                "--expected-ckpt-sha256", REGISTERED_GRAFT_SEED_SHA256S["s7"],
            ],
            capture_output=True, text=True, check=False,
        )
        assert p_alt_gcs.returncode != 0 and "gcs_ckpt=" in p_alt_gcs.stderr
        p_alt_ckpt_sh = _sub3.run(
            ["bash", str(runner_sh), "0", mv_s7_shard, val_g0_csv, "bridge_eval"],
            capture_output=True, text=True, env=dict(mv_s7_env, HOMOTOPY_CKPT="/tmp/alternate_copy.pt"), check=False,
        )
        assert p_alt_ckpt_sh.returncode != 0 and "requires exact canonical HOMOTOPY_CKPT" in p_alt_ckpt_sh.stderr
        p_alt_gcs_sh = _sub3.run(
            ["bash", str(runner_sh), "0", mv_s7_shard, val_g0_csv, "bridge_eval"],
            capture_output=True, text=True, env=dict(mv_s7_env, HOMOTOPY_GCS_CKPT="wrong/blob.pt"), check=False,
        )
        assert p_alt_gcs_sh.returncode != 0 and "requires exact canonical HOMOTOPY_GCS_CKPT" in p_alt_gcs_sh.stderr
        for bad_a_str in ("nan", "0.9999999995"):
            p_leak_a = _sub3.run(
                ["bash", str(runner_sh), "0", mv_s7_shard, val_g0_csv, "bridge_eval"],
                capture_output=True, text=True, env=dict(mv_s7_env, HOMOTOPY_ALPHA=bad_a_str), check=False,
            )
            assert p_leak_a.returncode != 0 and "HOMOTOPY_ALPHA" in p_leak_a.stderr
        # Driver rejects NaN and near-1.0 alpha directly in sealed_exam mode under python -O!
        p_drv_nan = _sub3.run(
            [_sys3.executable, "-O", "-c", "from experiments.vision_bridge_bench.homotopy_driver import HomotopyAlpaSimDriver; HomotopyAlpaSimDriver()"],
            capture_output=True, text=True, check=False,
            env=dict(_os3.environ, PYTHONPATH=str(standalone_root), HOMOTOPY_MODE="bridge_eval", HOMOTOPY_ALPHA="nan", HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT="val"),
        )
        assert p_drv_nan.returncode != 0 and "Invalid HOMOTOPY_ALPHA" in p_drv_nan.stderr
        # Offline Block A rejects near-1.0 alpha=0.9999999995!
        mv_g0_meta_p = runs_root / "val_m3_10hz_val_nom_mv962_s7_g0" / "run_meta.json"
        saved_mv_meta = mv_g0_meta_p.read_text(encoding="utf-8")
        mv_g0_meta_p.write_text(_json3.dumps({**_json3.loads(saved_mv_meta), "alpha": 0.9999999995}))
        with pytest.raises(RuntimeError, match="exact registered"):
            _load_authenticated_val147_arm(
                runs_root, "m3_10hz_val_nom_mv962_s7", expected_mode="bridge_eval", expected_ext_mode="matched",
                expected_rig_canon="modelview", expected_use_tele=False, expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s7"],
                expected_dump_ext=True,
                expected_deranged_sha="", expected_code_sha=code_sha, expected_snapshot_sha=snap_sha, expected_scenes=val147_set,
            )
        mv_g0_meta_p.write_text(saved_mv_meta)
        # Gate 3 Round 7 #2 + Round 8 #1/#2: wrong GPU_ID (including whitespace-padded "0 "), whitespace-padded
        # DUMP_DIR or DUMP_EXT="1 ", and swapped g0/g1 shard contents MUST ALL fail closed!
        for bad_gpu in ("1", "0 "):
            p_bad_gpu = _sub3.run(
                ["bash", str(runner_sh), bad_gpu, canon_shard, val_g0_csv, "stock_torch_fp32"],
                capture_output=True, text=True, env=real_sealed_env, check=False,
            )
            assert p_bad_gpu.returncode != 0 and "requires exact canonical GPU_ID='0'" in p_bad_gpu.stderr
        p_pad_dump = _sub3.run(
            ["bash", str(runner_sh), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(real_sealed_env, HOMOTOPY_DUMP_DIR=real_canon_dump + " "), check=False,
        )
        assert p_pad_dump.returncode != 0 and "requires exact canonical HOMOTOPY_DUMP_DIR" in p_pad_dump.stderr
        p_pad_dext = _sub3.run(
            ["bash", str(runner_sh), "0", mv_s7_shard, val_g0_csv, "bridge_eval"],
            capture_output=True, text=True, env=dict(mv_s7_env, HOMOTOPY_DUMP_EXT="1 "), check=False,
        )
        assert p_pad_dext.returncode != 0 and "capture flags mismatch" in p_pad_dext.stderr
        sw_dir = p / "swapped_val_shards"
        for src_g, dst_g in (("g0", "g1"), ("g1", "g0")):
            s_from = runs_root / f"val_m3_10hz_val_nom_native_{src_g}"
            s_to = sw_dir / f"val_m3_10hz_val_nom_native_{dst_g}"
            s_to.mkdir(parents=True)
            (s_to / "results-summary.json").write_bytes((s_from / "results-summary.json").read_bytes())
            # Even if attacker rewrites run_name & gpu_id to dst_g, scenes still belong to the wrong canonical half!
            sw_meta = {**_json3.loads((s_from / "run_meta.json").read_text()), "run_name": s_to.name, "gpu_id": ("0" if dst_g == "g0" else "1")}
            (s_to / "run_meta.json").write_text(_json3.dumps(sw_meta))
        with pytest.raises(RuntimeError, match="canonical .* half assignment"):
            _verify_sealed_arm_blinded(
                "m3_10hz_val_nom_native", "val",
                [sw_dir / "val_m3_10hz_val_nom_native_g0", sw_dir / "val_m3_10hz_val_nom_native_g1"],
                val147_set,
                expected_code_sha=code_sha,
                expected_manifests_sha=REGISTERED_MANIFESTS_SHA256,
                expected_snapshot_sha=snap_sha,
            )
        with pytest.raises(RuntimeError, match="canonical .* half assignment"):
            _load_authenticated_val147_arm(
                sw_dir, "m3_10hz_val_nom_native", expected_mode="stock_torch_fp32", expected_ext_mode="matched",
                expected_rig_canon="modelview", expected_use_tele=False, expected_ckpt_sha="", expected_deranged_sha="",
                expected_code_sha=code_sha, expected_snapshot_sha=snap_sha, expected_scenes=val147_set,
            )
        # Gate 3 Round 7 #3: direct sealed launch omitting any approved digest (CODE/MANIFESTS/SNAPSHOT) MUST refuse!
        for omit_k in ("HOMOTOPY_EXPECTED_CODE_SHA256", "HOMOTOPY_EXPECTED_MANIFESTS_SHA256", "HOMOTOPY_EXPECTED_SNAPSHOT_SHA256"):
            env_omit = dict(real_sealed_env)
            env_omit.pop(omit_k, None)
            p_omit = _sub3.run(
                ["bash", str(runner_sh), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
                capture_output=True, text=True, env=env_omit, check=False,
            )
            assert p_omit.returncode != 0 and f"requires exact 64-hex {omit_k}" in p_omit.stderr
        p_extra_ck = _sub3.run(
            ["bash", str(runner_sh), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(real_sealed_env, HOMOTOPY_EXTRA_CKPTS="/tmp/e.pt"), check=False,
        )
        assert p_extra_ck.returncode != 0 and "forbids HOMOTOPY_EXTRA_CKPTS" in p_extra_ck.stderr
        p_bad_cap = _sub3.run(
            ["bash", str(runner_sh), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(real_sealed_env, HOMOTOPY_DUMP_IMAGES="1"), check=False,
        )
        assert p_bad_cap.returncode != 0 and "capture flags mismatch" in p_bad_cap.stderr
        p_bad_rep = _sub3.run(
            ["bash", str(runner_sh), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(real_sealed_env, HOMOTOPY_REPLAY_DIR="/tmp/wrong_rep"), check=False,
        )
        assert p_bad_rep.returncode != 0 and "requires exact canonical HOMOTOPY_REPLAY_DIR" in p_bad_rep.stderr

        # Isolated temp copy of runner_sh (ONLY substituting the two hardcoded gpu-host root prefixes to temp dir)
        # with a sandboxed CODE_ROOT carrying a valid Gate 2 artifact to exercise Gate 2 enforcement, frozen-weight
        # preflight ordering (no .sealed_exam stamped on bad weights!), conflict, pending, driver.log, dump, and flock-n!
        from scripts.eval_cube_alpasim import _extract_expected_gate2_tests as _ext_g2_tests

        sb_code_root = p / "sb_code_root"
        sb_code_root.mkdir()
        for sub_link in ("experiments", "manifests", "scripts"):
            (sb_code_root / sub_link).symlink_to(standalone_root / sub_link)
        (sb_code_root / "results").mkdir()
        sb_tests = sorted(_ext_g2_tests(standalone_root))
        (sb_code_root / "results" / "gate2_cpu_invariants.json").write_text(
            _json3.dumps(
                {
                    "pytest_returncode": 0,
                    "code_sha256": live_code_sha,
                    "manifests_sha256": live_man_sha,
                    "snapshot_sha256": live_snap_sha,
                    "openpilot_code_sha256": live_op_sha,
                    "pytest_tests_executed": len(sb_tests),
                    "pytest_test_names": sb_tests,
                }
            )
        )

        def _mk_sandbox_runner(
            sub_name: str, *, include_gate2: bool = True, include_preflight: bool = True
        ) -> tuple[Path, Path, Path, dict[str, str]]:
            s_out = p / f"sb_{sub_name}_runs"
            s_out.mkdir(parents=True, exist_ok=True)
            if include_preflight:
                _pf_sb = s_out / f".m3_val147_preflight_{live_snap_sha[:16]}.json"
                _pf_sb.write_text(
                    _json3.dumps(
                        {
                            "preflight_ok": True,
                            "code_sha256": live_code_sha,
                            "manifests_sha256": live_man_sha,
                            "snapshot_sha256": live_snap_sha,
                            "openpilot_code_sha256": live_op_sha,
                            "deranged_bank_sha256": PINNED_M3_DERANGED_BANK_SHA256,
                            "n_ckpts_verified": 6,
                            "n_val_usdzs_verified": 147,
                            "n_registered_arms": 18,
                        },
                        sort_keys=True,
                    )
                    + "\n"
                )
                _os3.chmod(_pf_sb, 0o444)
            s_dbase = p / f"sb_{sub_name}_dumps"
            s_dump = s_dbase / "m3_10hz_val_nom_native"
            s_dump.mkdir(parents=True, exist_ok=True)
            s_sh = p / f"run_sb_{sub_name}.sh"
            sb_txt = (
                runner_txt
                .replace("/data/vision_graft_bench/runs", str(s_out))
                .replace("/data/alpasim/vision_graft_bench/dumps", str(s_dbase))
            )
            s_sh.write_text(sb_txt, encoding="utf-8")
            code_r = sb_code_root if include_gate2 else (p / f"sb_nog2_{sub_name}")
            if not include_gate2:
                code_r.mkdir(exist_ok=True)
                for sub_link in ("experiments", "manifests", "scripts"):
                    if not (code_r / sub_link).exists():
                        (code_r / sub_link).symlink_to(standalone_root / sub_link)
            s_env = dict(
                real_sealed_env,
                HOMOTOPY_CODE_ROOT=str(code_r),
                HOMOTOPY_OUT_ROOT=str(s_out),
                HOMOTOPY_LOCK_DIR=str(s_out),
                HOMOTOPY_DUMP_DIR=str(s_dump),
            )
            return s_sh, s_out, s_dump, s_env

        # Gate 3 Round 9 #2 + Round 10 High #3: Gate 2 validators (local eval_cube_alpasim, analyze_kick_recovery,
        # AND remote run_homotopy_alpasim.sh) ALL refuse missing Gate 2, float 0.0 / bool False returncode, and uppercase/padded digests!
        from scripts.eval_cube_alpasim import _verify_gate2_approved_snapshot as _ver_g2_local
        from scripts.analyze_kick_recovery import _load_gate2_approved_snapshot as _load_g2_off

        sb_sh_nog2, nog2_out, _, sb_env_nog2 = _mk_sandbox_runner("nog2", include_gate2=False)
        p_nog2 = _sub3.run(
            ["bash", str(sb_sh_nog2), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=sb_env_nog2, check=False,
        )
        assert p_nog2.returncode != 0 and "requires Gate 2 approval artifact" in p_nog2.stderr
        assert not (nog2_out / canon_shard / ".sealed_exam").exists()

        base_g2_dict = {
            "pytest_returncode": 0,
            "code_sha256": live_code_sha,
            "manifests_sha256": live_man_sha,
            "snapshot_sha256": live_snap_sha,
            "openpilot_code_sha256": live_op_sha,
            "pytest_tests_executed": len(sb_tests),
            "pytest_test_names": sb_tests,
        }
        for bad_tag, bad_g2 in (
            ("rc_float", {**base_g2_dict, "pytest_returncode": 0.0}),
            ("rc_bool", {**base_g2_dict, "pytest_returncode": False}),
            ("sha_upper", {**base_g2_dict, "snapshot_sha256": live_snap_sha.upper()}),
            ("sha_space", {**base_g2_dict, "code_sha256": " " + live_code_sha}),
        ):
            bad_cr = p / f"sb_badg2_{bad_tag}"
            bad_cr.mkdir()
            for sub_link in ("experiments", "manifests", "scripts"):
                (bad_cr / sub_link).symlink_to(standalone_root / sub_link)
            (bad_cr / "results").mkdir()
            (bad_cr / "results" / "gate2_cpu_invariants.json").write_text(_json3.dumps(bad_g2))
            with pytest.raises(RuntimeError):
                _ver_g2_local(bad_cr, live_code_sha, live_man_sha, live_snap_sha)
            with pytest.raises(RuntimeError):
                _load_g2_off(bad_cr)
            p_badg2_sh = _sub3.run(
                ["bash", str(sb_sh_nog2), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
                capture_output=True, text=True, env=dict(sb_env_nog2, HOMOTOPY_CODE_ROOT=str(bad_cr)), check=False,
            )
            assert p_badg2_sh.returncode != 0 and "Gate 2 artifact" in p_badg2_sh.stderr
            assert not (nog2_out / canon_shard / ".sealed_exam").exists()

        # Gate 3 Round 10 Critical #2: missing replay dir OR missing single replay scene file MUST fail BEFORE stamping .sealed_exam!
        sb_sh_rep, rep_out, rep_dump_nom, sb_env_rep = _mk_sandbox_runner("missrep", include_gate2=True)
        rep_shard = "val_m3_10hz_val_kick_native_replay_g0"
        rep_dump_k = rep_dump_nom.parent / "m3_10hz_val_kick_native_replay"
        rep_env_base = dict(
            sb_env_rep,
            HOMOTOPY_ALPHA="1.0",
            HOMOTOPY_KICK_SPEC="t0=30,dur=8,dlat=1.5,alt_sign=1",
            HOMOTOPY_DUMP_DIR=str(rep_dump_k),
            HOMOTOPY_REPLAY_DIR=str(rep_dump_nom),
        )
        # (a) Replay directory absent -> refused BEFORE .sealed_exam
        rep_dump_nom.rmdir()
        p_miss_rdir = _sub3.run(
            ["bash", str(sb_sh_rep), "0", rep_shard, val_g0_csv, "iface_time_replay"],
            capture_output=True, text=True, env=rep_env_base, check=False,
        )
        assert p_miss_rdir.returncode != 0 and "missing required replay_dir" in p_miss_rdir.stderr
        assert not (rep_out / rep_shard / ".sealed_exam").exists(), "Missing replay dir stamped .sealed_exam!"
        # (b) Replay directory exists with partial files (missing scenes) -> refused BEFORE .sealed_exam
        rep_dump_nom.mkdir()
        (rep_dump_nom / f"{val_scene0}.pt").write_bytes(b"partial-replay-file")
        p_part_rdir = _sub3.run(
            ["bash", str(sb_sh_rep), "0", rep_shard, val_g0_csv, "iface_time_replay"],
            capture_output=True, text=True, env=rep_env_base, check=False,
        )
        assert p_part_rdir.returncode != 0 and "missing or empty required replay_dir file(s)" in p_part_rdir.stderr
        assert not (rep_out / rep_shard / ".sealed_exam").exists(), "Partial replay dir stamped .sealed_exam!"
        # (c) Gate 3 Round 11 #2: all 74 nonempty replay files exist, but nominal shard run_meta.json missing -> refused BEFORE .sealed_exam!
        val_g0_list = val_g0_csv.split(",")
        for _sid_r in val_g0_list:
            (rep_dump_nom / f"{_sid_r}.pt").write_bytes(b"corrupt-nonempty-replay-bytes")
        rep_env_port = dict(rep_env_base, POLICY_PT=str(p / "nonexistent_policy_for_replay_test.pt"))
        p_nom_miss = _sub3.run(
            ["bash", str(sb_sh_rep), "0", rep_shard, val_g0_csv, "iface_time_replay"],
            capture_output=True, text=True, env=rep_env_port, check=False,
        )
        assert p_nom_miss.returncode != 0 and "requires completed nominal shard metadata" in p_nom_miss.stderr
        assert not (rep_out / rep_shard / ".sealed_exam").exists(), "Missing nominal run_meta stamped .sealed_exam!"
        # (d) Nominal shard run_meta.json exists, but corrupt replay files disagree with nominal dump_dir_sha256 -> refused BEFORE .sealed_exam!
        nom_s_dir = rep_out / "val_m3_10hz_val_nom_native_g0"
        nom_s_dir.mkdir(parents=True, exist_ok=True)
        # Compute live openpilot_code_sha256 matching run_homotopy_alpasim.sh so we specifically reach the dump_dir_sha256 check!
        _h_op_sb = _hl3.sha256()
        _repo_g55 = Path(_os3.environ.get("HOMOTOPY_REPO", str(Path.home() / "git" / "g55")))
        _alp_g55 = _repo_g55 / "software" / "alpasim"
        for _lbl_o, _p_o in [
            ("openpilot_driver/driver.py", _alp_g55 / "openpilot_driver" / "driver.py"),
            ("openpilot_driver/policy.py", _alp_g55 / "openpilot_driver" / "policy.py"),
            ("openpilot_driver/views.py", _alp_g55 / "openpilot_driver" / "views.py"),
            ("openpilot_model/op011.py", _repo_g55 / "software" / "openpilot_model" / "op011.py"),
        ]:
            _h_op_sb.update(_lbl_o.encode("utf-8"))
            _h_op_sb.update(_p_o.resolve().read_bytes())
        # (d) Gate 3 Round 12 #1 + Round 13 #1/#5: nominal shard with writable/missing sealed artifacts, incomplete/unregistered
        # nominal metadata, or leftover/symlink rollout.asl MUST fail replay preflight BEFORE stamping .sealed_exam!
        nom_s_dir = rep_out / "val_m3_10hz_val_nom_native_g0"
        (nom_s_dir / "sim" / "aggregate").mkdir(parents=True, exist_ok=True)
        (nom_s_dir / "sim" / "rollouts").mkdir(parents=True, exist_ok=True)
        nom_res_bytes = _json3.dumps({"rollouts": [{"clipgt_id": s, "score": 1.0, "passed": True} for s in val_g0_list]}).encode("utf-8")
        (nom_s_dir / "sim" / "aggregate" / "results-summary.json").write_bytes(nom_res_bytes)
        nom_res_sha = _hl3.sha256(nom_res_bytes).hexdigest()
        # Compute live openpilot_code_sha256 matching run_homotopy_alpasim.sh so we reach every sealed preflight check!
        _h_op_sb = _hl3.sha256()
        _repo_g55 = Path(_os3.environ.get("HOMOTOPY_REPO", str(Path.home() / "git" / "g55")))
        _alp_g55 = _repo_g55 / "software" / "alpasim"
        for _lbl_o, _p_o in [
            ("openpilot_driver/driver.py", _alp_g55 / "openpilot_driver" / "driver.py"),
            ("openpilot_driver/policy.py", _alp_g55 / "openpilot_driver" / "policy.py"),
            ("openpilot_driver/views.py", _alp_g55 / "openpilot_driver" / "views.py"),
            ("openpilot_model/op011.py", _repo_g55 / "software" / "openpilot_model" / "op011.py"),
        ]:
            _h_op_sb.update(_lbl_o.encode("utf-8"))
            _h_op_sb.update(_p_o.resolve().read_bytes())
        (nom_s_dir / ".sealed_exam").write_text('{"sealed_split":"val"}\n')
        (nom_s_dir / "driver.log").write_text("driver ok\n")
        (nom_s_dir / "alpasim_wizard.log").write_text("wizard ok\n")
        nom_meta_valid = {
            "run_name": "val_m3_10hz_val_nom_native_g0",
            "gpu_id": "0",
            "mode": "stock_torch_fp32",
            "alpha": 0.0,
            "blend_mode": "slerp",
            "ext_mode": "matched",
            "cadence": "dual_phase",
            "flow_steps": 4,
            "flow_sigma": 0.0,
            "flow_k": 1,
            "rig_canon": "modelview",
            "dtype": "fp32",
            "use_tele": False,
            "warmup": "zero",
            "kick_spec": "",
            "deranged_dir": "",
            "deranged_dir_sha256": "",
            "replay_dir": "",
            "replay_dir_sha256": "",
            "dump_dir": str(rep_dump_nom),
            "dump_images": False,
            "dump_ext": False,
            "dump_ext_spec": "",
            "self_blend_kind": "norm_scale",
            "self_blend_scale": 0.71,
            "ckpt_path": "",
            "gcs_ckpt": "",
            "ckpt_sha256": "",
            "extra_ckpts_sha256": [],
            "onnx_sha256": REGISTERED_ONNX_SHA256,
            "slices_sha256": REGISTERED_SLICES_SHA256,
            "encoder_revision": "",
            "encoder_weights_sha256": "",
            "encoder_dtype": "",
            "scenes": val_g0_list,
            "code_sha256": live_code_sha,
            "manifests_sha256": live_man_sha,
            "snapshot_sha256": live_snap_sha,
            "openpilot_code_sha256": _h_op_sb.hexdigest(),
            "policy_pt_sha256": "",
            "results_summary_sha256": nom_res_sha,
            "dump_dir_sha256": "0" * 64,
        }
        (nom_s_dir / "run_meta.json").write_text(_json3.dumps(nom_meta_valid))
        # Unfrozen nominal shard (writable .sealed_exam / run_meta / logs) MUST be rejected by replay preflight!
        p_nom_unfrozen = _sub3.run(
            ["bash", str(sb_sh_rep), "0", rep_shard, val_g0_csv, "iface_time_replay"],
            capture_output=True, text=True, env=rep_env_port, check=False,
        )
        assert p_nom_unfrozen.returncode != 0 and "not frozen read-only" in p_nom_unfrozen.stderr
        assert not (rep_out / rep_shard / ".sealed_exam").exists(), "Unfrozen nominal shard stamped replay .sealed_exam!"
        try:
            for _nf in (nom_s_dir / ".sealed_exam", nom_s_dir / "run_meta.json", nom_s_dir / "driver.log", nom_s_dir / "alpasim_wizard.log"):
                _os3.chmod(_nf, 0o444)
            # Leftover regular OR symlink nominal rollout.asl MUST be rejected by replay preflight!
            _nom_asl = nom_s_dir / "sim" / "rollouts" / val_scene0 / "r1" / "rollout.asl"
            _nom_asl.parent.mkdir(parents=True, exist_ok=True)
            _nom_asl.write_bytes(b"stale-asl")
            p_nom_asl = _sub3.run(
                ["bash", str(sb_sh_rep), "0", rep_shard, val_g0_csv, "iface_time_replay"],
                capture_output=True, text=True, env=rep_env_port, check=False,
            )
            assert p_nom_asl.returncode != 0 and "uncleaned transient rollout.asl" in p_nom_asl.stderr
            assert not (rep_out / rep_shard / ".sealed_exam").exists()
            _nom_asl.unlink()
            _nom_asl.symlink_to(p / "dangling_asl_target")
            p_nom_asl_sym = _sub3.run(
                ["bash", str(sb_sh_rep), "0", rep_shard, val_g0_csv, "iface_time_replay"],
                capture_output=True, text=True, env=rep_env_port, check=False,
            )
            assert p_nom_asl_sym.returncode != 0 and "symlink inside sim/rollouts" in p_nom_asl_sym.stderr
            assert not (rep_out / rep_shard / ".sealed_exam").exists()
            _nom_asl.unlink()
            # Gate 3 Round 13 #1: unregistered/incomplete nominal metadata (wrong mode, cadence, alpha, gpu_id, or missing run_name) MUST fail BEFORE .sealed_exam!
            for _bad_k, _bad_v in (
                ("mode", "bridge_eval"),
                ("cadence", "single_phase"),
                ("alpha", 1.0),
                ("gpu_id", "1"),
                ("dump_images", True),
                ("run_name", None),
            ):
                _os3.chmod(nom_s_dir / "run_meta.json", 0o644)
                _bad_nm = dict(nom_meta_valid)
                if _bad_v is None:
                    _bad_nm.pop(_bad_k)
                else:
                    _bad_nm[_bad_k] = _bad_v
                (nom_s_dir / "run_meta.json").write_text(_json3.dumps(_bad_nm))
                _os3.chmod(nom_s_dir / "run_meta.json", 0o444)
                p_nom_badm = _sub3.run(
                    ["bash", str(sb_sh_rep), "0", rep_shard, val_g0_csv, "iface_time_replay"],
                    capture_output=True, text=True, env=rep_env_port, check=False,
                )
                assert p_nom_badm.returncode != 0 and f" {_bad_k}=" in p_nom_badm.stderr, f"Bad nominal {_bad_k}={_bad_v!r} bypassed replay preflight: {p_nom_badm.stderr}"
                assert not (rep_out / rep_shard / ".sealed_exam").exists()
            _os3.chmod(nom_s_dir / "run_meta.json", 0o644)
            (nom_s_dir / "run_meta.json").write_text(_json3.dumps(nom_meta_valid))
            _os3.chmod(nom_s_dir / "run_meta.json", 0o444)
            # Writable nominal .pt dump MUST be rejected by replay preflight!
            p_nom_pt_w = _sub3.run(
                ["bash", str(sb_sh_rep), "0", rep_shard, val_g0_csv, "iface_time_replay"],
                capture_output=True, text=True, env=rep_env_port, check=False,
            )
            assert p_nom_pt_w.returncode != 0 and "replay dump" in p_nom_pt_w.stderr and "not frozen read-only" in p_nom_pt_w.stderr
            assert not (rep_out / rep_shard / ".sealed_exam").exists()
            # Freeze all 74 nominal .pt dumps -> now corrupt dump_dir_sha256 refusal fires BEFORE .sealed_exam!
            for _sid_r in val_g0_list:
                _os3.chmod(rep_dump_nom / f"{_sid_r}.pt", 0o444)
            p_corrupt_rep = _sub3.run(
                ["bash", str(sb_sh_rep), "0", rep_shard, val_g0_csv, "iface_time_replay"],
                capture_output=True, text=True, env=rep_env_port, check=False,
            )
            assert p_corrupt_rep.returncode != 0 and "!= authenticated nominal dump_dir_sha256" in p_corrupt_rep.stderr
            assert not (rep_out / rep_shard / ".sealed_exam").exists(), "Corrupt replay files stamped .sealed_exam!"
        finally:
            for _nf in (nom_s_dir / ".sealed_exam", nom_s_dir / "run_meta.json", nom_s_dir / "driver.log", nom_s_dir / "alpasim_wizard.log"):
                if _nf.exists():
                    _os3.chmod(_nf, 0o644)
            for _sid_r in val_g0_list:
                _rp_f = rep_dump_nom / f"{_sid_r}.pt"
                if _rp_f.exists():
                    _os3.chmod(_rp_f, 0o644)

        # Gate 3 Round 12 #1 + Round 13 #3/#5 (cache-skip freeze/canonical metadata/completeness verification):
        # a completed sealed shard passes [SKIP] ONLY when run_name + exact-typed metadata match, all host-owned
        # files are 0444, sim/rollouts is a real dir, and ZERO rollout.asl (regular or symlink) remain!
        sb_sh_skip, skip_out, skip_dump, sb_env_skip = _mk_sandbox_runner("skipfreeze", include_gate2=True)
        fk_pol = p / "fk_pol.pt"
        fk_onnx = p / "fk_onnx.onnx"
        fk_slc = p / "fk_slices.json"
        fk_pol.write_bytes(b"fake-springbok-policy")
        fk_onnx.write_bytes(b"fake-springbok-onnx")
        fk_slc.write_bytes(b"fake-springbok-slices")
        fk_pol_sha = _hl3.sha256(fk_pol.read_bytes()).hexdigest()
        fk_onnx_sha = _hl3.sha256(fk_onnx.read_bytes()).hexdigest()
        fk_slc_sha = _hl3.sha256(fk_slc.read_bytes()).hexdigest()
        sb_sh_skip.write_text(
            sb_sh_skip.read_text(encoding="utf-8")
            .replace(REGISTERED_POLICY_PT_SHA256, fk_pol_sha)
            .replace(REGISTERED_ONNX_SHA256, fk_onnx_sha)
            .replace(REGISTERED_SLICES_SHA256, fk_slc_sha),
            encoding="utf-8",
        )
        skip_env = dict(sb_env_skip, POLICY_PT=str(fk_pol), OP_ONNX=str(fk_onnx), OP_SLICES=str(fk_slc))
        skip_sdir = skip_out / canon_shard
        (skip_sdir / "sim" / "aggregate").mkdir(parents=True, exist_ok=True)
        (skip_sdir / "sim" / "rollouts").mkdir(parents=True, exist_ok=True)
        skip_res_b = _json3.dumps({"rollouts": [{"clipgt_id": s, "score": 1.0, "passed": True} for s in val_g0_list]}).encode("utf-8")
        (skip_sdir / "sim" / "aggregate" / "results-summary.json").write_bytes(skip_res_b)
        skip_res_sha = _hl3.sha256(skip_res_b).hexdigest()
        _dh_sk = _hl3.sha256()
        for _sid_sk in sorted(val_g0_list):
            _fp_sk = skip_dump / f"{_sid_sk}.pt"
            _fp_sk.write_bytes(b"sealed-dump-" + _sid_sk.encode("utf-8"))
            _dh_sk.update(_fp_sk.name.encode("utf-8"))
            _dh_sk.update(_hl3.sha256(_fp_sk.read_bytes()).hexdigest().encode("utf-8"))
        skip_meta = {
            "run_name": canon_shard,
            "gpu_id": "0", "mode": "stock_torch_fp32", "alpha": 0.0, "blend_mode": "slerp", "ext_mode": "matched",
            "cadence": "dual_phase", "flow_steps": 4, "flow_sigma": 0.0, "flow_k": 1, "rig_canon": "modelview",
            "dtype": "fp32", "use_tele": False, "warmup": "zero", "kick_spec": "",
            "deranged_dir": "", "deranged_dir_sha256": "", "replay_dir": "", "replay_dir_sha256": "",
            "dump_dir": str(skip_dump), "dump_images": False, "dump_ext": False, "dump_ext_spec": "",
            "self_blend_kind": "norm_scale", "self_blend_scale": 0.71,
            "ckpt_path": "", "gcs_ckpt": "", "ckpt_sha256": "", "extra_ckpts_sha256": [],
            "policy_pt_sha256": fk_pol_sha, "onnx_sha256": fk_onnx_sha, "slices_sha256": fk_slc_sha,
            "encoder_revision": "", "encoder_weights_sha256": "", "encoder_dtype": "",
            "code_sha256": live_code_sha, "manifests_sha256": live_man_sha, "snapshot_sha256": live_snap_sha,
            "openpilot_code_sha256": _h_op_sb.hexdigest(), "scenes": sorted(val_g0_list),
            "results_summary_sha256": skip_res_sha, "dump_dir_sha256": _dh_sk.hexdigest(),
        }
        (skip_sdir / ".sealed_exam").write_text('{"sealed_split":"val"}\n')
        (skip_sdir / "driver.log").write_text("driver ok\n")
        (skip_sdir / "alpasim_wizard.log").write_text("wizard ok\n")
        (skip_sdir / "run_meta.json").write_text(_json3.dumps(skip_meta, sort_keys=True) + "\n")
        try:
            # Before freezing (all writable) -> MUST refuse cache-skip!
            p_sk_unfr = _sub3.run(["bash", str(sb_sh_skip), "0", canon_shard, val_g0_csv, "stock_torch_fp32"], capture_output=True, text=True, env=skip_env, check=False)
            assert p_sk_unfr.returncode != 0 and "conflicting prior sealed exam artifacts" in p_sk_unfr.stderr
            # Freeze all host-owned files -> cache-skip SUCCEEDS!
            for _sf in (skip_sdir / ".sealed_exam", skip_sdir / "run_meta.json", skip_sdir / "driver.log", skip_sdir / "alpasim_wizard.log"):
                _os3.chmod(_sf, 0o444)
            for _sid_sk in val_g0_list:
                _os3.chmod(skip_dump / f"{_sid_sk}.pt", 0o444)
            p_sk_ok = _sub3.run(["bash", str(sb_sh_skip), "0", canon_shard, val_g0_csv, "stock_torch_fp32"], capture_output=True, text=True, env=skip_env, check=False)
            assert p_sk_ok.returncode == 0 and "[SKIP]" in p_sk_ok.stdout, f"Frozen sealed shard should skip cleanly: {p_sk_ok.stderr}"
            # Gate 3 Round 13 #3: missing run_name OR bool/int/float substitutions MUST fail cache-skip!
            for _mut_label, _mut_fn in (
                ("missing_run_name", lambda m: {k: v for k, v in m.items() if k != "run_name"}),
                ("wrong_run_name", lambda m: {**m, "run_name": "other_shard"}),
                ("bool_to_int_use_tele", lambda m: {**m, "use_tele": 0}),
                ("float_to_int_alpha", lambda m: {**m, "alpha": 0}),
                ("bool_to_int_dump_images", lambda m: {**m, "dump_images": 0}),
            ):
                _os3.chmod(skip_sdir / "run_meta.json", 0o644)
                (skip_sdir / "run_meta.json").write_text(_json3.dumps(_mut_fn(skip_meta), sort_keys=True) + "\n")
                _os3.chmod(skip_sdir / "run_meta.json", 0o444)
                p_sk_mut = _sub3.run(["bash", str(sb_sh_skip), "0", canon_shard, val_g0_csv, "stock_torch_fp32"], capture_output=True, text=True, env=skip_env, check=False)
                assert p_sk_mut.returncode != 0 and "conflicting prior sealed exam artifacts" in p_sk_mut.stderr, f"Noncanonical {_mut_label} bypassed cache-skip!"
            _os3.chmod(skip_sdir / "run_meta.json", 0o644)
            (skip_sdir / "run_meta.json").write_text(_json3.dumps(skip_meta, sort_keys=True) + "\n")
            _os3.chmod(skip_sdir / "run_meta.json", 0o444)
            # Unfreeze ONE file at a time (run_meta.json, driver.log, alpasim_wizard.log, .sealed_exam, one .pt dump) -> MUST refuse!
            for _target_w in (skip_sdir / "run_meta.json", skip_sdir / "driver.log", skip_sdir / "alpasim_wizard.log", skip_sdir / ".sealed_exam", skip_dump / f"{val_scene0}.pt"):
                _os3.chmod(_target_w, 0o644)
                p_sk_w = _sub3.run(["bash", str(sb_sh_skip), "0", canon_shard, val_g0_csv, "stock_torch_fp32"], capture_output=True, text=True, env=skip_env, check=False)
                assert p_sk_w.returncode != 0 and "conflicting prior sealed exam artifacts" in p_sk_w.stderr, f"Writable {_target_w} bypassed cache-skip!"
                _os3.chmod(_target_w, 0o444)
            # Leftover regular OR symlink rollout.asl in an otherwise frozen shard -> MUST refuse!
            _sk_asl = skip_sdir / "sim" / "rollouts" / val_scene0 / "r1" / "rollout.asl"
            _sk_asl.parent.mkdir(parents=True, exist_ok=True)
            _sk_asl.write_bytes(b"leftover")
            p_sk_asl = _sub3.run(["bash", str(sb_sh_skip), "0", canon_shard, val_g0_csv, "stock_torch_fp32"], capture_output=True, text=True, env=skip_env, check=False)
            assert p_sk_asl.returncode != 0 and "conflicting prior sealed exam artifacts" in p_sk_asl.stderr
            _sk_asl.unlink()
            _sk_asl.symlink_to(p / "dangling_skip_asl")
            p_sk_asl_s = _sub3.run(["bash", str(sb_sh_skip), "0", canon_shard, val_g0_csv, "stock_torch_fp32"], capture_output=True, text=True, env=skip_env, check=False)
            assert p_sk_asl_s.returncode != 0 and "conflicting prior sealed exam artifacts" in p_sk_asl_s.stderr
            _sk_asl.unlink()
        finally:
            for _sf in (skip_sdir / ".sealed_exam", skip_sdir / "run_meta.json", skip_sdir / "driver.log", skip_sdir / "alpasim_wizard.log"):
                if _sf.exists():
                    _os3.chmod(_sf, 0o644)
            for _sid_sk in val_g0_list:
                _fp_sk = skip_dump / f"{_sid_sk}.pt"
                if _fp_sk.exists():
                    _os3.chmod(_fp_sk, 0o644)

        # Gate 3 Round 13 #2: lock file symlink MUST be refused WITHOUT truncating its target or stamping .sealed_exam!
        sb_sh_lk, lk_out, _, sb_env_lk = _mk_sandbox_runner("symlock", include_gate2=True)
        lk_out.mkdir(parents=True, exist_ok=True)
        lk_victim = p / "lock_victim.txt"
        lk_victim.write_bytes(b"MUST-NOT-BE-TRUNCATED")
        for _lk_name in (f".shard_{canon_shard}.lock", ".gpu0.lock"):
            _lk_p = lk_out / _lk_name
            _lk_p.symlink_to(lk_victim)
            p_lk = _sub3.run(["bash", str(sb_sh_lk), "0", canon_shard, val_g0_csv, "stock_torch_fp32"], capture_output=True, text=True, env=sb_env_lk, check=False)
            assert p_lk.returncode != 0 and "must be a regular non-symlink file" in p_lk.stderr
            assert lk_victim.read_bytes() == b"MUST-NOT-BE-TRUNCATED", f"Lock symlink {_lk_name} truncated target!"
            assert not (lk_out / canon_shard / ".sealed_exam").exists()
            _lk_p.unlink()

        # Gate 3 Round 13 #4: writable donor bank dir, writable donor .pt, OR symlinked donor .pt MUST fail BEFORE .sealed_exam
        # AND fail in HomotopyAlpaSimDriver!
        sb_sh_dw, dw_out, dw_dump, sb_env_dw = _mk_sandbox_runner("derimm", include_gate2=True)
        dw_bank = p / "dw_der_bank"
        dw_bank.mkdir()
        dw_ckpt = p / f"{REGISTERED_GRAFT_SEED_SHA256S['s7'][:16]}_wild_mv962_6m_lswft_s7_16k_final.pt"
        dw_ckpt.write_bytes(b"dummy-ckpt-for-deranged-test")
        dw_sh = p / "run_sb_dw.sh"
        dw_sh.write_text(
            sb_sh_dw.read_text(encoding="utf-8")
            .replace("/data/alpasim/vision_graft_bench/banks/mv_dev60_10hz_ext_bank", str(dw_bank))
            .replace("/data/vision_graft_bench/ckpts", str(p)),
            encoding="utf-8",
        )
        dw_env = dict(
            sb_env_dw,
            HOMOTOPY_ALPHA="1.0",
            HOMOTOPY_EXT_MODE="deranged",
            HOMOTOPY_DUMP_DIR=str(dw_dump.parent / "m3_10hz_val_der_mv962_s7"),
            HOMOTOPY_DERANGED_DIR=str(dw_bank),
            HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256=PINNED_M3_DERANGED_BANK_SHA256,
            HOMOTOPY_EXPECTED_CKPT_SHA256=REGISTERED_GRAFT_SEED_SHA256S["s7"],
            HOMOTOPY_CKPT=str(dw_ckpt),
            HOMOTOPY_GCS_CKPT="homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt",
        )
        dw_pt = dw_bank / "clipgt-00000000-0000-0000-0000-000000000001.pt"
        dw_pt.write_bytes(b"writable-donor")
        try:
            # (a) Writable donor bank directory -> refused BEFORE .sealed_exam
            p_dw_dir = _sub3.run(["bash", str(dw_sh), "0", "val_m3_10hz_val_der_mv962_s7_g0", val_g0_csv, "bridge_eval"], capture_output=True, text=True, env=dw_env, check=False)
            assert p_dw_dir.returncode != 0 and "deranged_dir" in p_dw_dir.stderr and "not frozen read-only" in p_dw_dir.stderr
            assert not (dw_out / "val_m3_10hz_val_der_mv962_s7_g0" / ".sealed_exam").exists()
            # (b) Read-only dir but writable donor .pt -> refused BEFORE .sealed_exam
            _os3.chmod(dw_bank, 0o555)
            p_dw_f = _sub3.run(["bash", str(dw_sh), "0", "val_m3_10hz_val_der_mv962_s7_g0", val_g0_csv, "bridge_eval"], capture_output=True, text=True, env=dw_env, check=False)
            assert p_dw_f.returncode != 0 and "not frozen read-only" in p_dw_f.stderr
            assert not (dw_out / "val_m3_10hz_val_der_mv962_s7_g0" / ".sealed_exam").exists()
            # (c) Symlink donor .pt inside read-only dir -> refused BEFORE .sealed_exam
            _os3.chmod(dw_bank, 0o755)
            dw_target = p / "dw_sym_donor_target.pt"
            dw_target.write_bytes(b"sym-donor")
            _os3.chmod(dw_target, 0o444)
            dw_pt.unlink()
            dw_pt.symlink_to(dw_target)
            _os3.chmod(dw_bank, 0o555)
            p_dw_s = _sub3.run(["bash", str(dw_sh), "0", "val_m3_10hz_val_der_mv962_s7_g0", val_g0_csv, "bridge_eval"], capture_output=True, text=True, env=dw_env, check=False)
            assert p_dw_s.returncode != 0 and "must not be a symlink" in p_dw_s.stderr
            assert not (dw_out / "val_m3_10hz_val_der_mv962_s7_g0" / ".sealed_exam").exists()
        finally:
            _os3.chmod(dw_bank, 0o755)
            if (p / "dw_sym_donor_target.pt").exists():
                _os3.chmod(p / "dw_sym_donor_target.pt", 0o644)

        # Gate 3 Round 12 #2: canonical directory symlink bypass (HOMOTOPY_DUMP_DIR, HOMOTOPY_REPLAY_DIR,
        # HOMOTOPY_DERANGED_DIR, HOMOTOPY_OUT_ROOT) MUST ALL fail BEFORE stamping .sealed_exam!
        sb_sh_sym, sym_out, sym_dump, sb_env_sym = _mk_sandbox_runner("symdir", include_gate2=True)
        # (a) Symlinked HOMOTOPY_DUMP_DIR
        sym_dump_real = p / "sym_dump_target"
        sym_dump_real.mkdir()
        sym_dump.rmdir()
        sym_dump.symlink_to(sym_dump_real)
        p_sym_d = _sub3.run(["bash", str(sb_sh_sym), "0", canon_shard, val_g0_csv, "stock_torch_fp32"], capture_output=True, text=True, env=sb_env_sym, check=False)
        assert p_sym_d.returncode != 0 and "HOMOTOPY_DUMP_DIR must not resolve through a symlink" in p_sym_d.stderr
        assert not (sym_out / canon_shard / ".sealed_exam").exists()
        sym_dump.unlink()
        sym_dump.mkdir()
        # (b) Symlinked HOMOTOPY_REPLAY_DIR
        sym_rep_real = p / "sym_rep_target"
        sym_rep_real.mkdir()
        sym_dump.rmdir()
        sym_dump.symlink_to(sym_rep_real)
        sym_rep_env = dict(
            sb_env_sym,
            HOMOTOPY_ALPHA="1.0",
            HOMOTOPY_KICK_SPEC="t0=30,dur=8,dlat=1.5,alt_sign=1",
            HOMOTOPY_DUMP_DIR=str(sym_dump.parent / "m3_10hz_val_kick_native_replay"),
            HOMOTOPY_REPLAY_DIR=str(sym_dump),
        )
        p_sym_r = _sub3.run(["bash", str(sb_sh_sym), "0", rep_shard, val_g0_csv, "iface_time_replay"], capture_output=True, text=True, env=sym_rep_env, check=False)
        assert p_sym_r.returncode != 0 and "HOMOTOPY_REPLAY_DIR must not resolve through a symlink" in p_sym_r.stderr
        assert not (sym_out / rep_shard / ".sealed_exam").exists()
        sym_dump.unlink()
        sym_dump.mkdir()
        # (c) Symlinked HOMOTOPY_DERANGED_DIR
        sym_der_bank = p / "sym_der_bank"
        sym_der_target = p / "sym_der_target"
        sym_der_target.mkdir()
        sym_der_bank.symlink_to(sym_der_target)
        sym_der_sh = p / "run_sb_symder.sh"
        sym_der_sh.write_text(
            sb_sh_sym.read_text(encoding="utf-8")
            .replace("/data/alpasim/vision_graft_bench/banks/mv_dev60_10hz_ext_bank", str(sym_der_bank)),
            encoding="utf-8",
        )
        sym_der_env = dict(
            sb_env_sym,
            HOMOTOPY_ALPHA="1.0",
            HOMOTOPY_EXT_MODE="deranged",
            HOMOTOPY_DUMP_DIR=str(sym_dump.parent / "m3_10hz_val_der_mv962_s7"),
            HOMOTOPY_DERANGED_DIR=str(sym_der_bank),
            HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256=PINNED_M3_DERANGED_BANK_SHA256,
            HOMOTOPY_EXPECTED_CKPT_SHA256=REGISTERED_GRAFT_SEED_SHA256S["s7"],
            HOMOTOPY_CKPT=f"/data/vision_graft_bench/ckpts/{REGISTERED_GRAFT_SEED_SHA256S['s7'][:16]}_wild_mv962_6m_lswft_s7_16k_final.pt",
            HOMOTOPY_GCS_CKPT="homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt",
        )
        p_sym_der = _sub3.run(["bash", str(sym_der_sh), "0", "val_m3_10hz_val_der_mv962_s7_g0", val_g0_csv, "bridge_eval"], capture_output=True, text=True, env=sym_der_env, check=False)
        assert p_sym_der.returncode != 0 and "HOMOTOPY_DERANGED_DIR must not resolve through a symlink" in p_sym_der.stderr
        assert not (sym_out / "val_m3_10hz_val_der_mv962_s7_g0" / ".sealed_exam").exists()
        # (d) Symlinked HOMOTOPY_OUT_ROOT
        import shutil as _sh3
        if sym_out.is_dir():
            _sh3.rmtree(sym_out)
        sym_out_real = p / "sym_out_target"
        sym_out_real.mkdir()
        sym_out.symlink_to(sym_out_real)
        p_sym_o = _sub3.run(["bash", str(sb_sh_sym), "0", canon_shard, val_g0_csv, "stock_torch_fp32"], capture_output=True, text=True, env=sb_env_sym, check=False)
        assert p_sym_o.returncode != 0 and "HOMOTOPY_OUT_ROOT must not resolve through a symlink" in p_sym_o.stderr
        assert not (sym_out_real / canon_shard / ".sealed_exam").exists()
        sym_out.unlink()

        # Gate 3 Round 10 Critical #1 + Round 11 #1 + Round 12 #1/#3 + Round 13 #5: runner freezes ALL host-owned sealed outputs (0444)
        # AND cleans depth-3 rollout.asl fail-closed (rejecting missing sim/rollouts, unremovable files, OR symlink rollout.asl!)
        # STRICTLY BEFORE atomically publishing run_meta.json!
        _freeze_idx = runner_txt.index('out_d / "run_meta.json.pending"')
        _clean_idx = runner_txt.index('python3 - "$OUT/sim/rollouts" "$IS_SEALED_EXAM"')
        _pub_idx = runner_txt.index('mv "$OUT/run_meta.json.pending" "$OUT/run_meta.json"')
        assert _freeze_idx < _clean_idx < _pub_idx, "Freeze and transient cleanup MUST occur strictly before publishing run_meta.json!"
        assert 'rollout.asl" -delete || true' not in runner_txt
        assert 'os.chmod(fp, 0o444)' in runner_txt
        assert 'chmod a-w "$OUT/sim/aggregate/results-summary.json"' not in runner_txt
        assert 'find "$OUT/sim" -type f -name "rollout.asl" -delete' not in runner_txt
        # Extract the exact cleanup Python snippet from run_homotopy_alpasim.sh and exercise all 3 failure modes behaviorally!
        _clean_block_start = runner_txt.index("<<'PY'\n", _clean_idx) + len("<<'PY'\n")
        _clean_block_end = runner_txt.index("\nPY\n", _clean_block_start)
        _clean_py_src = runner_txt[_clean_block_start:_clean_block_end]
        # (i) Missing sim/rollouts on sealed run -> MUST exit nonzero!
        _p_miss_roll = _sub3.run([_sys3.executable, "-c", _clean_py_src, str(p / "no_such_rollouts"), "1"], capture_output=True, text=True, check=False)
        assert _p_miss_roll.returncode != 0 and "missing required rollouts directory" in _p_miss_roll.stderr
        # (ii) Symlink named rollout.asl -> MUST exit nonzero!
        _sym_asl_root = p / "sym_asl_test" / "sim" / "rollouts"
        (_sym_asl_root / val_scene0 / "r1").mkdir(parents=True)
        (_sym_asl_root / val_scene0 / "r1" / "rollout.asl").symlink_to(p / "sym_asl_target")
        _p_sym_asl = _sub3.run([_sys3.executable, "-c", _clean_py_src, str(_sym_asl_root), "1"], capture_output=True, text=True, check=False)
        assert _p_sym_asl.returncode != 0 and "non-regular or symlink rollout.asl" in _p_sym_asl.stderr
        # (iii) Unremovable regular rollout.asl inside a read-only parent dir -> MUST exit nonzero!
        _ro_out = p / "ro_asl_test"
        _ro_dir = _ro_out / "sim" / "rollouts" / val_scene0 / "r1"
        _ro_dir.mkdir(parents=True)
        (_ro_dir / "rollout.asl").write_bytes(b"cannot-delete")
        _os3.chmod(_ro_dir, 0o555)
        try:
            _p_asl_fail = _sub3.run([_sys3.executable, "-c", _clean_py_src, str(_ro_out / "sim" / "rollouts"), "1"], capture_output=True, text=True, check=False)
            assert _p_asl_fail.returncode != 0, "Fail-closed rollout.asl deletion MUST exit nonzero on permission error!"
        finally:
            _os3.chmod(_ro_dir, 0o755)
        # (iv) Gate 3 Round 14 #3: unreadable (chmod 000) subtree under sim/rollouts MUST fail closed via os.walk onerror!
        _unr_root = p / "unreadable_asl_test" / "sim" / "rollouts"
        _unr_sub = _unr_root / val_scene0 / "r1"
        _unr_sub.mkdir(parents=True)
        (_unr_sub / "rollout.asl").write_bytes(b"hidden-asl")
        _os3.chmod(_unr_sub, 0o000)
        try:
            _p_unr = _sub3.run([_sys3.executable, "-c", _clean_py_src, str(_unr_root), "1"], capture_output=True, text=True, check=False)
            assert _p_unr.returncode != 0 and "unreadable rollout directory" in _p_unr.stderr
        finally:
            _os3.chmod(_unr_sub, 0o755)

        # Gate 3 Round 14 #1/#2/#4:
        # (a) Zero-TOCTOU lock acquisition: runner uses O_NOFOLLOW + fcntl.flock + os.execv directly (zero bash exec 8>>/9>> reopen)!
        assert 'os.O_NOFOLLOW' in runner_txt and 'os.execv("/bin/bash"' in runner_txt
        assert 'exec 8>>' not in runner_txt and 'exec 9>>' not in runner_txt
        # (b) Graft replay preflight MUST accept runner-generated graft nominal metadata WITH Native ONNX/slices present on disk!
        sb_sh_gr, gr_out, gr_dump_base_nat, sb_env_gr = _mk_sandbox_runner("grrep", include_gate2=True)
        gr_dbase = gr_dump_base_nat.parent
        gr_nom_dump = gr_dbase / "m3_10hz_val_nom_mv962_s7"
        gr_nom_dump.mkdir(parents=True, exist_ok=True)
        gr_rep_dump = gr_dbase / "m3_10hz_val_kick_mv962_s7_replay"
        gr_ckpt = p / f"{REGISTERED_GRAFT_SEED_SHA256S['s7'][:16]}_wild_mv962_6m_lswft_s7_16k_final.pt"
        gr_ckpt.write_bytes(b"graft-s7-ckpt-bytes")
        gr_ckpt_sha = _hl3.sha256(gr_ckpt.read_bytes()).hexdigest()
        gr_hf_hub = p / "gr_hf_hub"
        gr_enc_p = gr_hf_hub / "models--facebook--vjepa2-vitl-fpc16-256-ssv2" / "snapshots" / "4aa02df83918538fc21cfaf576382fa20e489a80" / "model.safetensors"
        gr_enc_p.parent.mkdir(parents=True, exist_ok=True)
        gr_enc_p.write_bytes(b"graft-vjepa2-weights")
        gr_enc_sha = _hl3.sha256(gr_enc_p.read_bytes()).hexdigest()
        gr_sh_txt = (
            sb_sh_gr.read_text(encoding="utf-8")
            .replace("/data/vision_graft_bench/ckpts", str(p))
            .replace(REGISTERED_GRAFT_SEED_SHA256S["s7"], gr_ckpt_sha)
            .replace(REGISTERED_ENCODER_WEIGHTS_SHA256, gr_enc_sha)
            .replace(REGISTERED_ONNX_SHA256, fk_onnx_sha)
            .replace(REGISTERED_SLICES_SHA256, fk_slc_sha)
        )
        sb_sh_gr.write_text(gr_sh_txt, encoding="utf-8")
        # Build runner-generated graft nominal metadata WITH fk_onnx & fk_slc present (simulating live gpu-host)!
        _gr_nom_sdir = gr_out / "val_m3_10hz_val_nom_mv962_s7_g0"
        (_gr_nom_sdir / "sim" / "aggregate").mkdir(parents=True, exist_ok=True)
        (_gr_nom_sdir / "sim" / "rollouts").mkdir(parents=True, exist_ok=True)
        _gr_nom_res = _json3.dumps({"rollouts": [{"clipgt_id": s, "score": 1.0, "passed": True} for s in val_g0_list]}).encode("utf-8")
        (_gr_nom_sdir / "sim" / "aggregate" / "results-summary.json").write_bytes(_gr_nom_res)
        _dh_gr = _hl3.sha256()
        for _sid_g in sorted(val_g0_list):
            _fp_g = gr_nom_dump / f"{_sid_g}.pt"
            _fp_g.write_bytes(b"graft-nom-dump-" + _sid_g.encode("utf-8"))
            _dh_gr.update(_fp_g.name.encode("utf-8"))
            _dh_gr.update(_hl3.sha256(_fp_g.read_bytes()).hexdigest().encode("utf-8"))
            _os3.chmod(_fp_g, 0o444)
        # Extract & execute runner's own META_JSON python block for graft nominal (with OP_ONNX & OP_SLICES present!)
        _meta_hdr = 'META_JSON=$('
        _m_idx = gr_sh_txt.index(_meta_hdr)
        _m_start = gr_sh_txt.index("<<'PY'\n", _m_idx) + len("<<'PY'\n")
        _m_end = gr_sh_txt.index("\nPY\n", _m_start)
        _meta_py_src = gr_sh_txt[_m_start:_m_end]
        gr_nom_meta_env = dict(
            sb_env_gr,
            HF_HUB_CACHE=str(gr_hf_hub),
            MANIFEST_DIR=str(standalone_root / "manifests"),
            ALP_DIR=str(_alp_g55),
            REPO_DIR=str(_repo_g55),
            OP_ONNX=str(fk_onnx),
            OP_SLICES=str(fk_slc),
            POLICY_PT=str(fk_pol),
            META_OUT_ROOT=str(gr_out),
            META_GPU_ID="0",
            HOMOTOPY_ALPHA="1.0",
            HOMOTOPY_EXT_MODE="matched",
            HOMOTOPY_DUMP_DIR=str(gr_nom_dump),
            HOMOTOPY_DUMP_EXT="1",
            HOMOTOPY_CKPT=str(gr_ckpt),
            HOMOTOPY_GCS_CKPT="homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt",
            HOMOTOPY_EXPECTED_CKPT_SHA256=gr_ckpt_sha,
        )
        _p_gmeta = _sub3.run(
            [_sys3.executable, "-c", _meta_py_src, str(sb_code_root), "val_m3_10hz_val_nom_mv962_s7_g0", "bridge_eval", val_g0_csv],
            capture_output=True, text=True, env=gr_nom_meta_env, check=True,
        )
        _gr_nom_meta = _json3.loads(_p_gmeta.stdout)
        assert _gr_nom_meta["onnx_sha256"] == fk_onnx_sha and _gr_nom_meta["slices_sha256"] == fk_slc_sha
        _gr_nom_meta["results_summary_sha256"] = _hl3.sha256(_gr_nom_res).hexdigest()
        _gr_nom_meta["dump_dir_sha256"] = _dh_gr.hexdigest()
        (_gr_nom_sdir / ".sealed_exam").write_text('{"sealed_split":"val"}\n')
        (_gr_nom_sdir / "driver.log").write_text("driver ok\n")
        (_gr_nom_sdir / "alpasim_wizard.log").write_text("wizard ok\n")
        (_gr_nom_sdir / "run_meta.json").write_text(_json3.dumps(_gr_nom_meta, sort_keys=True) + "\n")
        try:
            for _gf in (_gr_nom_sdir / ".sealed_exam", _gr_nom_sdir / "run_meta.json", _gr_nom_sdir / "driver.log", _gr_nom_sdir / "alpasim_wizard.log"):
                _os3.chmod(_gf, 0o444)
            # Launch graft replay with Native OP_ONNX & OP_SLICES present: MUST pass ALL replay preflight checks
            # and proceed cleanly to the frozen POLICY_PT pin check (failing ONLY because fk_pol != PINNED_POLICY_PT_SHA)!
            gr_rep_env = dict(
                sb_env_gr,
                HF_HUB_CACHE=str(gr_hf_hub),
                OP_ONNX=str(fk_onnx),
                OP_SLICES=str(fk_slc),
                POLICY_PT=str(fk_pol),
                HOMOTOPY_ALPHA="1.0",
                HOMOTOPY_EXT_MODE="replay",
                HOMOTOPY_KICK_SPEC="t0=30,dur=8,dlat=1.5,alt_sign=1",
                HOMOTOPY_DUMP_DIR=str(gr_rep_dump),
                HOMOTOPY_REPLAY_DIR=str(gr_nom_dump),
                HOMOTOPY_CKPT=str(gr_ckpt),
                HOMOTOPY_GCS_CKPT="homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt",
                HOMOTOPY_EXPECTED_CKPT_SHA256=gr_ckpt_sha,
            )
            _p_gr_rep = _sub3.run(
                ["bash", str(sb_sh_gr), "0", "val_m3_10hz_val_kick_mv962_s7_replay_g0", val_g0_csv, "bridge_eval"],
                capture_output=True, text=True, env=gr_rep_env, check=False,
            )
            assert _p_gr_rep.returncode != 0 and "policy_pt_sha256" in _p_gr_rep.stderr and "!= pinned Springbok policy" in _p_gr_rep.stderr, (
                f"Graft replay preflight rejected valid runner-generated graft nominal shard with Native ONNX/slices present: {_p_gr_rep.stderr}"
            )
            assert not (gr_out / "val_m3_10hz_val_kick_mv962_s7_replay_g0" / ".sealed_exam").exists()
            # (c) Gate 3 Round 14 #4: symlinked paired nominal shard dir MUST fail replay preflight BEFORE .sealed_exam!
            _gr_real_nom = p / "gr_nom_real_target"
            _gr_nom_sdir.rename(_gr_real_nom)
            _gr_nom_sdir.symlink_to(_gr_real_nom)
            _p_gr_sym = _sub3.run(
                ["bash", str(sb_sh_gr), "0", "val_m3_10hz_val_kick_mv962_s7_replay_g0", val_g0_csv, "bridge_eval"],
                capture_output=True, text=True, env=gr_rep_env, check=False,
            )
            assert _p_gr_sym.returncode != 0 and "paired nominal shard directory must not resolve through a symlink" in _p_gr_sym.stderr
            assert not (gr_out / "val_m3_10hz_val_kick_mv962_s7_replay_g0" / ".sealed_exam").exists()
            _gr_nom_sdir.unlink()
            _gr_real_nom.rename(_gr_nom_sdir)
        finally:
            for _gf in (_gr_nom_sdir / ".sealed_exam", _gr_nom_sdir / "run_meta.json", _gr_nom_sdir / "driver.log", _gr_nom_sdir / "alpasim_wizard.log"):
                if _gf.exists():
                    _os3.chmod(_gf, 0o644)
            for _sid_g in val_g0_list:
                _fp_g = gr_nom_dump / f"{_sid_g}.pt"
                if _fp_g.exists():
                    _os3.chmod(_fp_g, 0o644)

        # Gate 3 Round 13 #6: EVERY ratio of means (live AND replay, per-seed AND pooled) MUST carry paired bootstrap CIs!
        for _s_rat in SEEDS:
            for _r_sec in ("ratios_vs_native_all", "ratios_vs_native_nominal_pass"):
                for _arm_k in ("kick_native_live", "kick_native_replay", "kick_graft_live", "kick_graft_replay"):
                    _rb = val_per_seed[_s_rat][_r_sec][_arm_k]
                    assert "recovery_score_ratio_vs_native_boot" in _rb and _rb["recovery_score_ratio_vs_native_boot"]["n_resamples"] == 10_000
                    assert "counter_steer_lat_accel_gain_ratio_vs_native_boot" in _rb
                    assert "counter_steer_curv_gain_ratio_vs_native_boot" in _rb
        assert "graft_kick_replay_ratio_boot" in m3_out["claim3_10hz_perturbation_recovery"]["pooled_all"]
        assert "native_kick_replay_ratio_boot" in m3_out["claim3_10hz_perturbation_recovery"]["pooled_all"]
        assert "replay_recovery_score_ratio_boot" in m3_out["claim3_10hz_perturbation_recovery"]["per_seed_ratios_all"]["s7"]

        # Gate 3 Round 15 #1: forged _HOMOTOPY_LOCK_PID=$$ with closed/bogus/unlocked FDs 8 & 9 MUST fail closed BEFORE .sealed_exam!
        sb_sh_lb, lb_out, _, sb_env_lb = _mk_sandbox_runner("lockbypass", include_gate2=True)
        # (a) Closed FDs 8 and 9 with _HOMOTOPY_LOCK_PID=$$
        p_lb_closed = _sub3.run(
            ["bash", "-c", 'export _HOMOTOPY_LOCK_PID=$$; exec bash "$1" 0 "$2" "$3" stock_torch_fp32 8<&- 9<&-', "_", str(sb_sh_lb), canon_shard, val_g0_csv],
            capture_output=True, text=True, env=sb_env_lb, check=False,
        )
        assert p_lb_closed.returncode != 0 and "lock descriptor" in p_lb_closed.stderr
        assert not (lb_out / canon_shard / ".sealed_exam").exists()
        # (b) Non-regular FD 8 (/dev/null) with _HOMOTOPY_LOCK_PID=$$
        p_lb_null = _sub3.run(
            ["bash", "-c", 'export _HOMOTOPY_LOCK_PID=$$; exec bash "$1" 0 "$2" "$3" stock_torch_fp32 8</dev/null 9</dev/null', "_", str(sb_sh_lb), canon_shard, val_g0_csv],
            capture_output=True, text=True, env=sb_env_lb, check=False,
        )
        assert p_lb_null.returncode != 0 and "is not a regular file" in p_lb_null.stderr
        assert not (lb_out / canon_shard / ".sealed_exam").exists()
        # (c) Real lock file opened WITHOUT flock while another holder owns flock + _HOMOTOPY_LOCK_PID=$$
        import fcntl as _fcntl15
        lb_out.mkdir(parents=True, exist_ok=True)
        _lb_slock = lb_out / f".shard_{canon_shard}.lock"
        _lb_glock = lb_out / ".gpu0.lock"
        _lb_glock.touch()
        with _lb_slock.open("wb") as _lb_fh:
            _fcntl15.flock(_lb_fh.fileno(), _fcntl15.LOCK_EX | _fcntl15.LOCK_NB)
            try:
                p_lb_cont = _sub3.run(
                    [
                        "bash", "-c",
                        'export _HOMOTOPY_LOCK_PID=$$; exec bash "$1" 0 "$2" "$3" stock_torch_fp32 8>>"$4" 9>>"$5"',
                        "_", str(sb_sh_lb), canon_shard, val_g0_csv, str(_lb_slock), str(_lb_glock),
                    ],
                    capture_output=True, text=True, env=sb_env_lb, check=False,
                )
            finally:
                _fcntl15.flock(_lb_fh.fileno(), _fcntl15.LOCK_UN)
        assert p_lb_cont.returncode != 0 and "concurrent invocation already holds exclusive lock" in p_lb_cont.stderr
        assert not (lb_out / canon_shard / ".sealed_exam").exists()

        # Gate 3 Round 15 #2: symlinked scene directory inside sim/rollouts hiding rollout.asl MUST fail closed in cleanup, cache-skip, AND replay preflight!
        _sym_sub_tgt = p / "sym_scene_target"
        (_sym_sub_tgt / "r1").mkdir(parents=True)
        (_sym_sub_tgt / "r1" / "rollout.asl").write_bytes(b"hidden-behind-symlink-dir")
        _sym_sub_roll = p / "sym_subtree_clean" / "sim" / "rollouts"
        _sym_sub_roll.mkdir(parents=True)
        (_sym_sub_roll / val_scene0).symlink_to(_sym_sub_tgt)
        _p_sub_clean = _sub3.run([_sys3.executable, "-c", _clean_py_src, str(_sym_sub_roll), "1"], capture_output=True, text=True, check=False)
        assert _p_sub_clean.returncode != 0 and "symlink" in _p_sub_clean.stderr
        # Also verify cache-skip rejects symlinked subtree inside sim/rollouts!
        try:
            for _sf in (skip_sdir / ".sealed_exam", skip_sdir / "run_meta.json", skip_sdir / "driver.log", skip_sdir / "alpasim_wizard.log"):
                _os3.chmod(_sf, 0o444)
            for _sid_sk in val_g0_list:
                _os3.chmod(skip_dump / f"{_sid_sk}.pt", 0o444)
            _sk_sym_sc = skip_sdir / "sim" / "rollouts" / "clipgt-symlinked-scene"
            _sk_sym_sc.symlink_to(_sym_sub_tgt)
            p_sk_symsub = _sub3.run(["bash", str(sb_sh_skip), "0", canon_shard, val_g0_csv, "stock_torch_fp32"], capture_output=True, text=True, env=skip_env, check=False)
            assert p_sk_symsub.returncode != 0 and "conflicting prior sealed exam artifacts" in p_sk_symsub.stderr
            _sk_sym_sc.unlink()
        finally:
            for _sf in (skip_sdir / ".sealed_exam", skip_sdir / "run_meta.json", skip_sdir / "driver.log", skip_sdir / "alpasim_wizard.log"):
                if _sf.exists():
                    _os3.chmod(_sf, 0o644)
            for _sid_sk in val_g0_list:
                _fp_sk = skip_dump / f"{_sid_sk}.pt"
                if _fp_sk.exists():
                    _os3.chmod(_fp_sk, 0o644)

        # Gate 3 Round 15 #3: uppercase SHA-256 hex MUST be rejected (zero silent lowercasing!) across _require_sha256_hex and load_arm_rollouts!
        from scripts.analyze_kick_recovery import _bind_arm_run_meta as _bind15, _dir_scenes_sha256 as _dsha15, _require_sha256_hex as _req_sha15
        from scripts.aggregate_results import load_arm_rollouts as _load_rolls15

        with pytest.raises(RuntimeError, match="Invalid SHA-256 digest.*noncanonical"):
            _req_sha15("A" * 64, "upper_test")
        # Gate 3 Round 15 #4: offline evidence loaders MUST reject symlinked shard dirs, run_meta.json, results-summary.json, dump_dir, and .pt dumps!
        _off_real = p / "off_sym_real"
        _off_real.mkdir()
        _off_res_b = _json3.dumps({"rollouts": [{"clipgt_id": val_scene0, "score": 1.0, "passed": True}]}).encode("utf-8")
        _off_res_sha = _hl3.sha256(_off_res_b).hexdigest()
        (_off_real / "results-summary.json").write_bytes(_off_res_b)
        (_off_real / "run_meta.json").write_text(_json3.dumps({"results_summary_sha256": _off_res_sha, "scenes": [val_scene0]}))
        _off_sym_dir = p / "off_sym_shard"
        _off_sym_dir.symlink_to(_off_real)
        with pytest.raises(RuntimeError, match="symlinked path.*shard directory"):
            _load_rolls15([_off_sym_dir], require_meta_sha=True)
        with pytest.raises(RuntimeError, match="symlinked path.*shard directory"):
            _bind15([_off_sym_dir], expected_kick_spec="", dump_dir=_off_real)
        # Uppercase results_summary_sha256 in run_meta.json MUST be rejected by load_arm_rollouts!
        _off_upper = p / "off_upper_shard"
        _off_upper.mkdir()
        (_off_upper / "results-summary.json").write_bytes(_off_res_b)
        (_off_upper / "run_meta.json").write_text(_json3.dumps({"results_summary_sha256": _off_res_sha.upper(), "scenes": [val_scene0]}))
        with pytest.raises(RuntimeError, match="noncanonical results_summary_sha256"):
            _load_rolls15([_off_upper], require_meta_sha=True)
        # Symlinked dump_dir & symlinked .pt file MUST be rejected by _dir_scenes_sha256!
        _off_d_real = p / "off_dump_real"
        _off_d_real.mkdir()
        (_off_d_real / f"{val_scene0}.pt").write_bytes(b"pt-bytes")
        _off_d_sym = p / "off_dump_sym"
        _off_d_sym.symlink_to(_off_d_real)
        with pytest.raises(RuntimeError, match="symlinked path.*dump directory"):
            _dsha15(_off_d_sym, [val_scene0])
        _off_d_ptsym = p / "off_dump_ptsym"
        _off_d_ptsym.mkdir()
        (_off_d_ptsym / f"{val_scene0}.pt").symlink_to(_off_d_real / f"{val_scene0}.pt")
        with pytest.raises(RuntimeError, match="symlinked dump file"):
            _dsha15(_off_d_ptsym, [val_scene0])

        # Gate 3 Round 16 #1/#2/#3/#4:
        # (1) Replay preflight MUST reject incomplete nominal results-summary.json (even when results_summary_sha256 matches!) BEFORE .sealed_exam!
        try:
            for _nf in (nom_s_dir / ".sealed_exam", nom_s_dir / "run_meta.json", nom_s_dir / "driver.log", nom_s_dir / "alpasim_wizard.log"):
                _os3.chmod(_nf, 0o644)
            _inc_res_b = _json3.dumps({"rollouts": [{"clipgt_id": val_g0_list[0], "score": 1.0, "passed": True}]}).encode("utf-8")
            (nom_s_dir / "sim" / "aggregate" / "results-summary.json").write_bytes(_inc_res_b)
            _inc_meta = {**nom_meta_valid, "results_summary_sha256": _hl3.sha256(_inc_res_b).hexdigest()}
            (nom_s_dir / "run_meta.json").write_text(_json3.dumps(_inc_meta))
            for _nf in (nom_s_dir / ".sealed_exam", nom_s_dir / "run_meta.json", nom_s_dir / "driver.log", nom_s_dir / "alpasim_wizard.log"):
                _os3.chmod(_nf, 0o444)
            p_nom_inc = _sub3.run(
                ["bash", str(sb_sh_rep), "0", rep_shard, val_g0_csv, "iface_time_replay"],
                capture_output=True, text=True, env=rep_env_port, check=False,
            )
            assert p_nom_inc.returncode != 0 and "rollouts mismatch requested scenes" in p_nom_inc.stderr
            assert not (rep_out / rep_shard / ".sealed_exam").exists()
        finally:
            for _nf in (nom_s_dir / ".sealed_exam", nom_s_dir / "run_meta.json", nom_s_dir / "driver.log", nom_s_dir / "alpasim_wizard.log"):
                if _nf.exists():
                    _os3.chmod(_nf, 0o644)
            (nom_s_dir / "sim" / "aggregate" / "results-summary.json").write_bytes(nom_res_bytes)
            (nom_s_dir / "run_meta.json").write_text(_json3.dumps(nom_meta_valid))
        # (2) Dangling <scene>.pt symlink inside HOMOTOPY_DUMP_DIR MUST fail preflight BEFORE stamping .sealed_exam!
        sb_sh_dang, dang_out, dang_dump, sb_env_dang = _mk_sandbox_runner("danglingpt", include_gate2=True)
        (dang_dump / f"{val_scene0}.pt").symlink_to(p / "does_not_exist_target.pt")
        p_dang = _sub3.run(
            ["bash", str(sb_sh_dang), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=sb_env_dang, check=False,
        )
        assert p_dang.returncode != 0 and "conflicting sealed exam dump files" in p_dang.stderr
        assert not (dang_out / canon_shard / ".sealed_exam").exists(), "Dangling .pt symlink stamped .sealed_exam!"
        # (3) Post-run cleanup MUST reject a symlinked sim/ ancestor directory WITHOUT unlinking target rollout.asl!
        _sym_sim_tgt = p / "sym_sim_target"
        (_sym_sim_tgt / "rollouts" / val_scene0 / "r1").mkdir(parents=True)
        _sym_sim_asl = _sym_sim_tgt / "rollouts" / val_scene0 / "r1" / "rollout.asl"
        _sym_sim_asl.write_bytes(b"must-not-unlink-via-sim-symlink")
        _sym_sim_shard = p / "sym_sim_shard"
        _sym_sim_shard.mkdir()
        (_sym_sim_shard / "sim").symlink_to(_sym_sim_tgt)
        _p_sim_anc = _sub3.run([_sys3.executable, "-c", _clean_py_src, str(_sym_sim_shard / "sim" / "rollouts"), "1"], capture_output=True, text=True, check=False)
        assert _p_sim_anc.returncode != 0 and "sim dir resolves through a symlink" in _p_sim_anc.stderr
        assert _sym_sim_asl.is_file(), "Symlinked sim/ ancestor allowed unlinking external rollout.asl!"
        # (4) Local blinded pull/verify & offline readers reject uppercase SHAs, symlinked targets, AND grandparent symlinked ancestors!
        from scripts.eval_cube_alpasim import (
            _commit_pulled_sealed_file as _commit16,
            _require_sha256_hex as _ev_sha16,
            _verify_sealed_arm_blinded as _ver_blind16,
        )
        with pytest.raises(ValueError, match="Invalid SHA-256 digest.*noncanonical"):
            _ev_sha16("F" * 64, "upper_ev")
        _gp_real = p / "gp_real_root"
        _gp_shard = _gp_real / "runs" / "val_m3_10hz_val_nom_native_g0"
        _gp_shard.mkdir(parents=True)
        _gp_res_b = _json3.dumps({"rollouts": [{"clipgt_id": s, "score": 1.0, "passed": True} for s in val_g0_list]}).encode("utf-8")
        _gp_res_sha = _hl3.sha256(_gp_res_b).hexdigest()
        (_gp_shard / "results-summary.json").write_bytes(_gp_res_b)
        (_gp_shard / "run_meta.json").write_text(_json3.dumps({"run_name": "val_m3_10hz_val_nom_native_g0", "results_summary_sha256": _gp_res_sha.upper(), "scenes": val_g0_list}))
        # Uppercase SHA in _verify_sealed_arm_blinded -> refused!
        with pytest.raises(ValueError, match="Invalid SHA-256 digest.*noncanonical"):
            _ver_blind16("m3_10hz_val_nom_native", "dev_60", [_gp_shard], set(val_g0_list))
        (_gp_shard / "run_meta.json").write_text(_json3.dumps({"run_name": "val_m3_10hz_val_nom_native_g0", "results_summary_sha256": _gp_res_sha, "scenes": val_g0_list}))
        # Grandparent symlinked ancestor -> refused in BOTH _verify_sealed_arm_blinded AND load_arm_rollouts!
        _gp_sym = p / "gp_sym_root"
        _gp_sym.symlink_to(_gp_real)
        _gp_via_sym = _gp_sym / "runs" / "val_m3_10hz_val_nom_native_g0"
        with pytest.raises(RuntimeError, match="symlinked path or ancestor forbidden"):
            _ver_blind16("m3_10hz_val_nom_native", "dev_60", [_gp_via_sym], set(val_g0_list))
        with pytest.raises(RuntimeError, match="symlinked path \\(or symlinked ancestor\\)"):
            _load_rolls15([_gp_via_sym], require_meta_sha=True)
        # Symlink target in _commit_pulled_sealed_file -> refused!
        _c_tmp = p / "c16.tmp"
        _c_tmp.write_bytes(b"data")
        _c_sym_tgt = p / "c16_sym_tgt"
        _c_sym_tgt.symlink_to(_gp_shard / "run_meta.json")
        with pytest.raises(RuntimeError, match="is a symlink"):
            _commit16(_c_tmp, _c_sym_tgt)

        # Gate 3 Round 17 #1/#2/#3/#4:
        # (1) Regular file at HOMOTOPY_DUMP_DIR path MUST fail preflight BEFORE stamping .sealed_exam!
        sb_sh_rf, rf_out, rf_dump, sb_env_rf = _mk_sandbox_runner("regfiledump", include_gate2=True)
        rf_dump.rmdir()
        rf_dump.write_bytes(b"regular-file-blocking-dump-dir")
        p_rf = _sub3.run(
            ["bash", str(sb_sh_rf), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=sb_env_rf, check=False,
        )
        assert p_rf.returncode != 0 and "exists as a non-directory" in p_rf.stderr
        assert not (rf_out / canon_shard / ".sealed_exam").exists(), "Regular file at dump path stamped .sealed_exam!"
        # (2) HF_HUB_CACHE_DIR bound consistently across pre-run, driver launch, and post-run (zero hardcoded /scratch/hf_cache/hub at launch!)
        assert 'HF_HUB_CACHE="$HF_HUB_CACHE_DIR"' in runner_txt
        assert "HF_HUB_CACHE=/scratch/hf_cache/hub" not in runner_txt
        # (3) _verify_sealed_arm_blinded on split='val' MUST verify full provenance (gpu_id, alpha, dump_images, Gate 2 digests, ckpt)!
        val_g1_list = val147[len(val_g0_list):]
        _bv_root = p / "blind_val_full"
        _bv_dirs = []
        for _sh_tag, _sh_gpu, _sh_scenes in (("g0", "0", val_g0_list), ("g1", "1", val_g1_list)):
            _sd = _bv_root / f"val_m3_10hz_val_nom_native_{_sh_tag}"
            _sd.mkdir(parents=True)
            _rb = _json3.dumps({"rollouts": [{"clipgt_id": s, "score": 1.0, "passed": True} for s in _sh_scenes]}).encode("utf-8")
            (_sd / "results-summary.json").write_bytes(_rb)
            _bm = {
                "run_name": _sd.name, "gpu_id": _sh_gpu, "mode": "stock_torch_fp32", "alpha": 0.0,
                "ext_mode": "matched", "cadence": "dual_phase", "rig_canon": "modelview", "dtype": "fp32",
                "use_tele": False, "warmup": "zero", "kick_spec": "",
                "dump_dir": "/data/alpasim/vision_graft_bench/dumps/m3_10hz_val_nom_native",
                "dump_images": False, "dump_ext": False, "dump_ext_spec": "",
                "replay_dir": "", "replay_dir_sha256": "", "deranged_dir": "", "deranged_dir_sha256": "",
                "ckpt_path": "", "gcs_ckpt": "", "ckpt_sha256": "", "extra_ckpts_sha256": [],
                "policy_pt_sha256": REGISTERED_POLICY_PT_SHA256, "onnx_sha256": REGISTERED_ONNX_SHA256,
                "slices_sha256": REGISTERED_SLICES_SHA256, "encoder_revision": "", "encoder_weights_sha256": "",
                "encoder_dtype": "", "code_sha256": live_code_sha,
                "manifests_sha256": live_man_sha, "snapshot_sha256": live_snap_sha,
                "openpilot_code_sha256": _h_op_sb.hexdigest(), "dump_dir_sha256": "a" * 64,
                "results_summary_sha256": _hl3.sha256(_rb).hexdigest(), "scenes": _sh_scenes,
            }
            (_sd / "run_meta.json").write_text(_json3.dumps(_bm))
            _bv_dirs.append(_sd)
        _bv_ok = _ver_blind16(
            "m3_10hz_val_nom_native", "val", _bv_dirs, val147_set,
            expected_code_sha=live_code_sha, expected_manifests_sha=live_man_sha, expected_snapshot_sha=live_snap_sha,
        )
        assert _bv_ok["blinded_authenticated"] is True and _bv_ok["n_scenes"] == 147
        _g0_orig_meta = _json3.loads((_bv_dirs[0] / "run_meta.json").read_text())
        for _bk, _bv in (("gpu_id", "1"), ("alpha", 1.0), ("dump_images", True), ("code_sha256", "0" * 64), ("ckpt_sha256", "b" * 64)):
            (_bv_dirs[0] / "run_meta.json").write_text(_json3.dumps({**_g0_orig_meta, _bk: _bv}))
            with pytest.raises(RuntimeError, match=_bk):
                _ver_blind16(
                    "m3_10hz_val_nom_native", "val", _bv_dirs, val147_set,
                    expected_code_sha=live_code_sha, expected_manifests_sha=live_man_sha, expected_snapshot_sha=live_snap_sha,
                )
        (_bv_dirs[0] / "run_meta.json").write_text(_json3.dumps(_g0_orig_meta))
        # (4) _publish_sealed_bundle_atomically MUST reject symlinked bundle dir, dangling symlink, AND symlinked member file!
        from scripts.analyze_m3_val147_10hz import _publish_sealed_bundle_atomically as _pub17
        _b_real = p / "b17_real"
        _pub17(_b_real, {"summary_m3_val147_10hz.json": b'{"ok":1}\n'})
        _b_sym = p / "b17_sym"
        _b_sym.symlink_to(_b_real)
        with pytest.raises(RuntimeError, match="is a symlink"):
            _pub17(_b_sym, {"summary_m3_val147_10hz.json": b'{"ok":1}\n'})
        _b_dang = p / "b17_dang"
        _b_dang.symlink_to(p / "b17_nonexistent")
        with pytest.raises(RuntimeError, match="is a symlink"):
            _pub17(_b_dang, {"summary_m3_val147_10hz.json": b'{"ok":1}\n'})
        _b_mem_tgt = p / "b17_member_target.json"
        _b_mem_tgt.write_bytes(b'{"ok":1}\n')
        (_b_real / "summary_m3_val147_10hz.json").unlink()
        (_b_real / "summary_m3_val147_10hz.json").symlink_to(_b_mem_tgt)
        with pytest.raises(RuntimeError, match="conflicting prior sealed adjudication file \\(or symlink\\)"):
            _pub17(_b_real, {"summary_m3_val147_10hz.json": b'{"ok":1}\n'})

        # Gate 3 Round 18 #1/#2/#3:
        # (1) Read-only existing HOMOTOPY_DUMP_DIR MUST fail preflight BEFORE stamping .sealed_exam!
        sb_sh_ro, ro_out, ro_dump, sb_env_ro = _mk_sandbox_runner("rodump", include_gate2=True)
        _os3.chmod(ro_dump, 0o555)
        try:
            p_ro = _sub3.run(
                ["bash", str(sb_sh_ro), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
                capture_output=True, text=True, env=sb_env_ro, check=False,
            )
            assert p_ro.returncode != 0 and "is not writable before launch" in p_ro.stderr
            assert not (ro_out / canon_shard / ".sealed_exam").exists(), "Read-only dump dir stamped .sealed_exam!"
        finally:
            _os3.chmod(ro_dump, 0o755)
        # (2) Post-run verifier MUST reject mutated run_meta.json.pending (e.g. altered alpha or gpu_id) BEFORE cleanup/publish!
        _pv_hdr = 'python3 - "$OUT/run_meta.json.pending" "$OUT/sim/aggregate/results-summary.json" "$META_JSON"'
        _pv_idx = runner_txt.index(_pv_hdr)
        _pv_start = runner_txt.index("<<'PY'\n", _pv_idx) + len("<<'PY'\n")
        _pv_end = runner_txt.index("\nPY\n", _pv_start)
        _pv_py_src = runner_txt[_pv_start:_pv_end]
        _pv_shard = p / "pv18_shard"
        (_pv_shard / "sim" / "aggregate").mkdir(parents=True)
        (_pv_shard / "sim" / "aggregate" / "results-summary.json").write_text('{"rollouts":[]}\n')
        _pv_preflight = {"alpha": 0.0, "gpu_id": "0", "mode": "stock_torch_fp32"}
        (_pv_shard / "run_meta.json.pending").write_text(_json3.dumps({**_pv_preflight, "alpha": 1.0}, sort_keys=True) + "\n")
        _p_pv_mut = _sub3.run(
            [_sys3.executable, "-c", _pv_py_src, str(_pv_shard / "run_meta.json.pending"), str(_pv_shard / "sim" / "aggregate" / "results-summary.json"), _json3.dumps(_pv_preflight, sort_keys=True)],
            capture_output=True, text=True, check=False,
        )
        assert _p_pv_mut.returncode != 0 and "run_meta.json.pending diverged from preflight metadata" in _p_pv_mut.stderr
        # (3) Post-run verifier MUST reject symlinked sim/aggregate OR symlinked results-summary.json!
        _pv_sym_res = p / "pv18_sym_res"
        (_pv_sym_res / "sim" / "aggregate").mkdir(parents=True)
        (_pv_sym_res / "run_meta.json.pending").write_text(_json3.dumps(_pv_preflight, sort_keys=True) + "\n")
        _pv_real_res = p / "pv18_real_summary.json"
        _pv_real_res.write_text('{"rollouts":[]}\n')
        (_pv_sym_res / "sim" / "aggregate" / "results-summary.json").symlink_to(_pv_real_res)
        _p_pv_sres = _sub3.run(
            [_sys3.executable, "-c", _pv_py_src, str(_pv_sym_res / "run_meta.json.pending"), str(_pv_sym_res / "sim" / "aggregate" / "results-summary.json"), _json3.dumps(_pv_preflight, sort_keys=True)],
            capture_output=True, text=True, check=False,
        )
        assert _p_pv_sres.returncode != 0 and "results-summary.json resolves through a symlink" in _p_pv_sres.stderr
        _pv_sym_agg = p / "pv18_sym_agg"
        (_pv_sym_agg / "sim").mkdir(parents=True)
        (_pv_sym_agg / "run_meta.json.pending").write_text(_json3.dumps(_pv_preflight, sort_keys=True) + "\n")
        _pv_real_agg = p / "pv18_real_agg"
        _pv_real_agg.mkdir()
        (_pv_real_agg / "results-summary.json").write_text('{"rollouts":[]}\n')
        (_pv_sym_agg / "sim" / "aggregate").symlink_to(_pv_real_agg)
        _p_pv_sagg = _sub3.run(
            [_sys3.executable, "-c", _pv_py_src, str(_pv_sym_agg / "run_meta.json.pending"), str(_pv_sym_agg / "sim" / "aggregate" / "results-summary.json"), _json3.dumps(_pv_preflight, sort_keys=True)],
            capture_output=True, text=True, check=False,
        )
        assert _p_pv_sagg.returncode != 0 and "aggregate dir resolves through a symlink" in _p_pv_sagg.stderr

        # Gate 3 Round 19 #1/#2/#3/#4:
        # (1) Unreadable sealed $OUT directory MUST fail closed before stamping .sealed_exam (never hidden by ls 2>/dev/null)!
        sb_sh_ur, ur_out, _, sb_env_ur = _mk_sandbox_runner("unreadableout", include_gate2=True)
        ur_shard = ur_out / canon_shard
        ur_shard.mkdir(parents=True)
        (ur_shard / "existing_evidence.txt").write_text("keep-me\n")
        _os3.chmod(ur_shard, 0o300)  # writable+searchable but unreadable!
        try:
            p_ur = _sub3.run(
                ["bash", str(sb_sh_ur), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
                capture_output=True, text=True, env=sb_env_ur, check=False,
            )
            assert p_ur.returncode != 0 and "cannot inspect sealed exam shard directory" in p_ur.stderr
            assert not (ur_shard / ".sealed_exam").exists(), "Unreadable sealed $OUT stamped .sealed_exam!"
        finally:
            _os3.chmod(ur_shard, 0o755)
        assert (ur_shard / "existing_evidence.txt").read_text() == "keep-me\n"
        # (2) Blinded pull pre-transfer verifier rejects symlinked remote sim/aggregate, and eval_cube_alpasim uses rsync --no-links!
        from scripts.eval_cube_alpasim import VERIFY_REMOTE_SEALED_PULL_PY as _ver_rem19
        _eval_src19 = (standalone_root / "scripts" / "eval_cube_alpasim.py").read_text(encoding="utf-8")
        assert '["rsync", "-rtz", "--no-links"' in _eval_src19
        _rem_ok = p / "rem19_ok"
        (_rem_ok / "sim" / "aggregate").mkdir(parents=True)
        (_rem_ok / "run_meta.json").write_text("{}\n")
        (_rem_ok / "driver.log").write_text("ok\n")
        (_rem_ok / "sim" / "aggregate" / "results-summary.json").write_text("{}\n")
        assert _sub3.run([_sys3.executable, "-c", _ver_rem19, str(_rem_ok)], capture_output=True, text=True, check=False).returncode == 0
        _rem_sym = p / "rem19_sym"
        (_rem_sym / "sim").mkdir(parents=True)
        (_rem_sym / "run_meta.json").write_text("{}\n")
        (_rem_sym / "driver.log").write_text("ok\n")
        (_rem_sym / "sim" / "aggregate").symlink_to(_rem_ok / "sim" / "aggregate")
        _p_rem_sym = _sub3.run([_sys3.executable, "-c", _ver_rem19, str(_rem_sym)], capture_output=True, text=True, check=False)
        assert _p_rem_sym.returncode != 0 and "resolves through a symlink" in _p_rem_sym.stderr
        # (3) Post-run verifier rejects symlinked replay_dir/ckpt/deranged_dir AND driver checks donor ancestor realpath!
        assert "replay_dir resolves through a symlink" in runner_txt
        assert "deranged_dir resolves through a symlink" in runner_txt
        assert "ckpt resolves through a symlink" in runner_txt
        _drv_src19 = (standalone_root / "experiments" / "vision_bridge_bench" / "homotopy_driver.py").read_text(encoding="utf-8")
        assert "Sealed deranged bank must not resolve through a symlink" in _drv_src19
        assert "Sealed deranged donor must not resolve through a symlink" in _drv_src19
        # (4) Missing or wrong encoder_revision MUST fail closed in blinded verify, Block A auth, and dump reconciliation!
        (_bv_dirs[0] / "run_meta.json").write_text(_json3.dumps({**_g0_orig_meta, "encoder_revision": "badrev"}))
        with pytest.raises(RuntimeError, match="encoder_revision"):
            _ver_blind16(
                "m3_10hz_val_nom_native", "val", _bv_dirs, val147_set,
                expected_code_sha=live_code_sha, expected_manifests_sha=live_man_sha, expected_snapshot_sha=live_snap_sha,
            )
        (_bv_dirs[0] / "run_meta.json").write_text(_json3.dumps(_g0_orig_meta))
        _s7_g0_m = runs_root / "val_m3_10hz_val_nom_mv962_s7_g0" / "run_meta.json"
        _s7_g0_orig = _s7_g0_m.read_text(encoding="utf-8")
        try:
            _s7_g0_m.write_text(_json3.dumps({**_json3.loads(_s7_g0_orig), "encoder_revision": ""}))
            with pytest.raises(RuntimeError, match="encoder_revision"):
                _load_authenticated_val147_arm(
                    runs_root, "m3_10hz_val_nom_mv962_s7",
                    expected_mode="bridge_eval", expected_ext_mode="matched",
                    expected_rig_canon="modelview", expected_use_tele=False,
                    expected_ckpt_sha=REGISTERED_GRAFT_SEED_SHA256S["s7"],
                    expected_ckpt_path=REGISTERED_MV_CKPT_PATHS["s7"],
                    expected_gcs_ckpt=REGISTERED_MV_GCS_CKPTS["s7"],
                    expected_deranged_sha="", expected_scenes=val147_set,
                    expected_code_sha=code_sha, expected_snapshot_sha=snap_sha,
                    expected_dump_ext=True,
                )
        finally:
            _s7_g0_m.write_text(_s7_g0_orig)
        _rec_d19 = {
            "mode": "bridge_eval", "ext_mode": "matched", "rig_canon": "modelview", "use_tele": False,
            "cadence": "dual_phase", "dtype": "fp32", "warmup_mode": "zero", "alpha": 1.0,
            "ckpt_sha256": REGISTERED_GRAFT_SEED_SHA256S["s7"], "extra_ckpts_sha256": [],
            "policy_pt_sha256": REGISTERED_POLICY_PT_SHA256, "code_sha256": code_sha,
            "openpilot_code_sha256": op_sha, "encoder_weights_sha256": REGISTERED_ENCODER_WEIGHTS_SHA256,
            "encoder_dtype": REGISTERED_ENCODER_DTYPE, "encoder_revision": "wrongrev",
        }
        _rec_m19 = {**_rec_d19, "warmup": "zero"}
        with pytest.raises(RuntimeError, match="encoder_revision"):
            _reconcile_dump_with_meta(_rec_d19, _rec_m19, p / "r19_bad_rev.pt")

        # Gate 3 Round 20 #1/#2:
        # (1) Upfront complete 18-arm preflight + pinned openpilot_code_sha256 BEFORE consuming Arm 1!
        sb_sh_op, op_out, _, sb_env_op = _mk_sandbox_runner("badopsha", include_gate2=True)
        env_no_op = dict(sb_env_op)
        env_no_op.pop("HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256", None)
        p_no_op = _sub3.run(
            ["bash", str(sb_sh_op), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=env_no_op, check=False,
        )
        assert p_no_op.returncode != 0 and "HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256" in p_no_op.stderr
        assert not (op_out / canon_shard / ".sealed_exam").exists()
        p_bad_op = _sub3.run(
            ["bash", str(sb_sh_op), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(sb_env_op, HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256="f" * 64), check=False,
        )
        assert p_bad_op.returncode != 0 and "openpilot_code_sha256 mismatch before launch" in p_bad_op.stderr
        assert not (op_out / canon_shard / ".sealed_exam").exists()
        p_ev_noop = _sub3.run(
            [
                _sys3.executable, "-O", str(ev_py),
                "--run-prefix", "m3_10hz_val_nom_native", "--split", "val", "--allow-final-exam-split", "val",
                "--mode", "stock_torch_fp32", "--rig-canon", "modelview", "--use-tele", "0",
                "--cadence", "dual_phase", "--dump-dir", real_canon_dump,
            ],
            capture_output=True, text=True, check=False,
        )
        assert p_ev_noop.returncode != 0 and "--expected-openpilot-code-sha256" in p_ev_noop.stderr
        from scripts.eval_cube_alpasim import (
            PREFLIGHT_VAL147_CUBE_PY as _pf20_py,
            VERIFY_REMOTE_PREFLIGHT_RECEIPT_PY as _vpf22_py,
            VERIFY_REMOTE_SEALED_SHARDS_BLINDED_PY as _vr20_py,
            _build_val147_remote_arm_spec as _bspec20,
        )
        import zipfile as _zf20
        _pf_root = p / "pf20"
        _pf_root.mkdir()
        _pf_pol = _pf_root / "policy.pt"
        _pf_pol.write_bytes(b"pol20")
        _pf_onnx = _pf_root / "model.onnx"
        _pf_onnx.write_bytes(b"onnx20")
        _pf_sl = _pf_root / "slices.json"
        _pf_sl.write_bytes(b"{}")
        _pf_hf = _pf_root / "hf"
        _pf_vj = _pf_hf / "models--facebook--vjepa2-vitl-fpc16-256-ssv2" / "snapshots" / REGISTERED_ENCODER_REVISION / "model.safetensors"
        _pf_vj.parent.mkdir(parents=True)
        _pf_vj.write_bytes(b"vj20")
        _pf_cp = _pf_root / "ckpt0.pt"
        _pf_cp.write_bytes(b"ckpt20")
        _os3.chmod(_pf_cp, 0o444)
        _pf_db = _pf_root / "bank"
        _pf_db.mkdir()
        _pf_dh = _hl3.sha256()
        for _di in range(60):
            _df = _pf_db / f"clipgt-00000000-0000-0000-0000-{_di:012d}.pt"
            _db_b = f"donor-{_di}".encode("utf-8")
            _df.write_bytes(_db_b)
            _os3.chmod(_df, 0o444)
            _pf_dh.update(_df.name.encode("utf-8"))
            _pf_dh.update(_hl3.sha256(_db_b).hexdigest().encode("utf-8"))
        _os3.chmod(_pf_db, 0o555)
        _pf_repo = _pf_root / "g55"
        (_pf_repo / "software" / "alpasim" / "openpilot_driver").mkdir(parents=True)
        (_pf_repo / "software" / "openpilot_model").mkdir(parents=True)
        _pf_h_op = _hl3.sha256()
        for _lbl_pf, _rel_op in (
            ("openpilot_driver/driver.py", "software/alpasim/openpilot_driver/driver.py"),
            ("openpilot_driver/policy.py", "software/alpasim/openpilot_driver/policy.py"),
            ("openpilot_driver/views.py", "software/alpasim/openpilot_driver/views.py"),
            ("openpilot_model/op011.py", "software/openpilot_model/op011.py"),
        ):
            _pf_b = f"# {_rel_op}\n".encode("utf-8")
            (_pf_repo / _rel_op).write_bytes(_pf_b)
            _pf_h_op.update(_lbl_pf.encode("utf-8"))
            _pf_h_op.update(_pf_b)
        _pf_op_sha = _pf_h_op.hexdigest()
        _pf_usdz_dir = _pf_root / "usdzs"
        _pf_usdz_dir.mkdir()
        _pf_csv = _pf_root / "sim_scenes.csv"
        _pf_sid = val147[0]
        _pf_uuid = "11111111-2222-3333-4444-555555555555"
        _pf_csv.write_text(f"uuid,scene_id,last_modified,path,hf_revision\n{_pf_uuid},{_pf_sid},2026-01-01,a.usdz,26.01\n")
        with _zf20.ZipFile(_pf_usdz_dir / f"{_pf_uuid}.usdz", "w") as _zfh:
            _zfh.writestr("metadata.yaml", f"scene_id: {_pf_sid}\nuuid: {_pf_uuid}\n")
        _pf_runs = _pf_root / "runs"
        _pf_runs.mkdir()
        _pf_dumps = _pf_root / "dumps"
        _pf_dumps.mkdir()
        _pf_cfg = {
            "code_sha": live_code_sha,
            "manifests_sha": live_man_sha,
            "snapshot_sha": live_snap_sha,
            "expected_op_sha": _pf_op_sha,
            "val_scenes": [_pf_sid],
            "ckpts": [(str(_pf_cp), _hl3.sha256(b"ckpt20").hexdigest())],
            "deranged_bank": str(_pf_db),
            "deranged_sha": _pf_dh.hexdigest(),
            "policy_pt": str(_pf_pol),
            "policy_pt_sha": _hl3.sha256(b"pol20").hexdigest(),
            "op_onnx": str(_pf_onnx),
            "onnx_sha": _hl3.sha256(b"onnx20").hexdigest(),
            "op_slices": str(_pf_sl),
            "slices_sha": _hl3.sha256(b"{}").hexdigest(),
            "hf_hub_cache": str(_pf_hf),
            "encoder_rev": REGISTERED_ENCODER_REVISION,
            "encoder_sha": _hl3.sha256(b"vj20").hexdigest(),
            "repo_dir": str(_pf_repo),
            "all_usdz_dir": str(_pf_usdz_dir),
            "scene_csvs": [str(_pf_csv)],
            "runs_root": str(_pf_runs),
            "dump_base": str(_pf_dumps),
            "registered_prefixes": ["m3_10hz_val_nom_native"],
        }
        try:
            _p_pf_ok = _sub3.run([_sys3.executable, "-c", _pf20_py], input=_json3.dumps(_pf_cfg), capture_output=True, text=True, check=False)
            assert _p_pf_ok.returncode == 0, _p_pf_ok.stderr
            _pf_rec = _json3.loads(_p_pf_ok.stdout.strip())
            assert _pf_rec["preflight_ok"] is True and _pf_rec["openpilot_code_sha256"] == _pf_op_sha
            # Gate 3 Round 23: GPU-Host OpenPilot differing from Gate-2-approved SHA MUST fail preflight!
            _p_pf_badop = _sub3.run([_sys3.executable, "-c", _pf20_py], input=_json3.dumps({**_pf_cfg, "expected_op_sha": "0" * 64}), capture_output=True, text=True, check=False)
            assert _p_pf_badop.returncode != 0 and "GPU-Host OpenPilot SHA mismatch vs Gate 2 approval" in _p_pf_badop.stderr
            _pf_rec_p = _pf_runs / f".m3_val147_preflight_{live_snap_sha[:16]}.json"
            assert _pf_rec_p.is_file() and (_pf_rec_p.stat().st_mode & 0o222) == 0
            # Gate 3 Round 22 #1: missing/writable preflight receipt MUST fail BEFORE consuming any sealed scene!
            sb_sh_nopf, nopf_out, _, sb_env_nopf = _mk_sandbox_runner("nopf", include_gate2=True, include_preflight=False)
            p_nopf = _sub3.run(
                ["bash", str(sb_sh_nopf), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
                capture_output=True, text=True, env=sb_env_nopf, check=False,
            )
            assert p_nopf.returncode != 0 and "requires completed upfront 18-arm preflight receipt" in p_nopf.stderr
            assert not (nopf_out / canon_shard / ".sealed_exam").exists()
            _vpf_cfg = {
                "runs_root": str(op_out),
                "code_sha": live_code_sha,
                "manifests_sha": live_man_sha,
                "snapshot_sha": live_snap_sha,
                "expected_op_sha": live_op_sha,
                "deranged_sha": PINNED_M3_DERANGED_BANK_SHA256,
            }
            assert _sub3.run([_sys3.executable, "-c", _vpf22_py], input=_json3.dumps(_vpf_cfg), capture_output=True, text=True, check=False).returncode == 0
            assert _sub3.run([_sys3.executable, "-c", _vpf22_py], input=_json3.dumps({**_vpf_cfg, "runs_root": str(nopf_out)}), capture_output=True, text=True, check=False).returncode != 0
            # Gate 3 Round 22 #2: driver enforces loaded code_sha256 and openpilot_code_sha256 BEFORE serving!
            assert "Loaded code_sha256 mismatch at driver load" in _drv_src19
            assert "Loaded openpilot_code_sha256 mismatch at driver load" in _drv_src19
            assert 'HOMOTOPY_EXPECTED_CODE_SHA256="${HOMOTOPY_EXPECTED_CODE_SHA256:-}"' in runner_txt
            assert 'HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256="${HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256:-}"' in runner_txt
            _drv_env22 = dict(
                _os3.environ,
                PYTHONPATH=f"{standalone_root}:{_alp_g55_live}:{_repo_g55_live / 'software' / 'openpilot_model'}",
                HOMOTOPY_MODE="stock_torch_fp32",
                HOMOTOPY_ALPHA="0.0",
                HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT="val",
            )
            _p_drv_badcode = _sub3.run(
                [_sys3.executable, "-O", "-c", "from experiments.vision_bridge_bench.homotopy_driver import HomotopyAlpaSimDriver; HomotopyAlpaSimDriver()"],
                capture_output=True, text=True, check=False,
                env={**_drv_env22, "HOMOTOPY_EXPECTED_CODE_SHA256": "0" * 64, "HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256": live_op_sha},
            )
            assert _p_drv_badcode.returncode != 0 and "Loaded code_sha256 mismatch at driver load" in _p_drv_badcode.stderr
            _p_drv_badop = _sub3.run(
                [_sys3.executable, "-O", "-c", "from experiments.vision_bridge_bench.homotopy_driver import HomotopyAlpaSimDriver; HomotopyAlpaSimDriver()"],
                capture_output=True, text=True, check=False,
                env={**_drv_env22, "HOMOTOPY_EXPECTED_CODE_SHA256": live_code_sha, "HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256": "0" * 64},
            )
            assert _p_drv_badop.returncode != 0 and "Loaded openpilot_code_sha256 mismatch at driver load" in _p_drv_badop.stderr
            # Pre-existing sealed shard dir MUST fail preflight before Arm 1!
            (_pf_runs / "val_m3_10hz_val_nom_native_g0").mkdir()
            _p_pf_pre = _sub3.run([_sys3.executable, "-c", _pf20_py], input=_json3.dumps(_pf_cfg), capture_output=True, text=True, check=False)
            assert _p_pf_pre.returncode != 0 and "pre-existing sealed val-147 paths" in _p_pf_pre.stderr
            (_pf_runs / "val_m3_10hz_val_nom_native_g0").rmdir()
            # Missing USDZ MUST fail preflight before Arm 1!
            (_pf_usdz_dir / f"{_pf_uuid}.usdz").unlink()
            _p_pf_mu = _sub3.run([_sys3.executable, "-c", _pf20_py], input=_json3.dumps(_pf_cfg), capture_output=True, text=True, check=False)
            assert _p_pf_mu.returncode != 0 and "val NuRec USDZ assets missing" in _p_pf_mu.stderr
        finally:
            _os3.chmod(_pf_db, 0o755)
            for _df in _pf_db.glob("*.pt"):
                _os3.chmod(_df, 0o644)
            _os3.chmod(_pf_cp, 0o644)
            _pf_rec_p_fin = _pf_runs / f".m3_val147_preflight_{live_snap_sha[:16]}.json"
            if _pf_rec_p_fin.exists():
                _os3.chmod(_pf_rec_p_fin, 0o644)
        # (2) Deferred sealed pull & upfront 18-arm completeness gate (incl. real telemetry dump & replay SHA authentication)!
        _vr_root = p / "vr20_runs"
        _vr_dumps = p / "vr20_dumps"
        _vr_root.mkdir()
        _vr_nom_dd = _vr_dumps / "m3_10hz_val_nom_native"
        _vr_rep_dd = _vr_dumps / "m3_10hz_val_kick_native_replay"
        _vr_nom_dd.mkdir(parents=True)
        _vr_rep_dd.mkdir(parents=True)
        for _sc20 in val147:
            for _dd20 in (_vr_nom_dd, _vr_rep_dd):
                _fp20 = _dd20 / f"{_sc20}.pt"
                _fp20.write_bytes(b"pt")
                _os3.chmod(_fp20, 0o444)
        _vr_nom_spec = {**_bspec20("m3_10hz_val_nom_native"), "want_dump_dir": str(_vr_nom_dd)}
        _vr_rep_spec = {
            **_bspec20("m3_10hz_val_kick_native_replay"),
            "want_dump_dir": str(_vr_rep_dd),
            "want_replay_dir": str(_vr_nom_dd),
        }
        for _ap20, _sp20 in (("m3_10hz_val_nom_native", _vr_nom_spec), ("m3_10hz_val_kick_native_replay", _vr_rep_spec)):
            for _tag20, _gpu20, _sc20 in (("g0", "0", val_g0_list), ("g1", "1", val_g1_list)):
                _sd20 = _vr_root / f"val_{_ap20}_{_tag20}"
                (_sd20 / "sim" / "aggregate").mkdir(parents=True)
                _rb20 = _json3.dumps({"rollouts": [{"clipgt_id": s, "score": 0.99, "passed": True} for s in _sc20]}).encode("utf-8")
                (_sd20 / "sim" / "aggregate" / "results-summary.json").write_bytes(_rb20)
                (_sd20 / "driver.log").write_text("ok\n")
                (_sd20 / "alpasim_wizard.log").write_text("ok\n")
                (_sd20 / ".sealed_exam").write_text('{"sealed_split":"val"}\n')
                _m20 = {
                    **_g0_orig_meta,
                    "run_name": _sd20.name, "gpu_id": _gpu20, "mode": _sp20["mode"],
                    "alpha": (0.0 if _sp20["mode"] == "stock_torch_fp32" else 1.0),
                    "kick_spec": _sp20["kick_spec"],
                    "dump_dir": _sp20["want_dump_dir"],
                    "dump_dir_sha256": _pt_sha_by_tag[_tag20],
                    "replay_dir": _sp20["want_replay_dir"],
                    "replay_dir_sha256": (_pt_sha_by_tag[_tag20] if _sp20["needs_replay"] else ""),
                    "onnx_sha256": (REGISTERED_ONNX_SHA256 if _sp20["mode"] == "stock_torch_fp32" else ""),
                    "slices_sha256": (REGISTERED_SLICES_SHA256 if _sp20["mode"] == "stock_torch_fp32" else ""),
                    "scenes": _sc20,
                    "results_summary_sha256": _hl3.sha256(_rb20).hexdigest(),
                }
                (_sd20 / "run_meta.json").write_text(_json3.dumps(_m20))
                for _f20 in ("run_meta.json", "driver.log", "alpasim_wizard.log", ".sealed_exam"):
                    _os3.chmod(_sd20 / _f20, 0o444)
        _vr_cfg = {
            "arm_specs": {
                "m3_10hz_val_nom_native": _vr_nom_spec,
                "m3_10hz_val_kick_native_replay": _vr_rep_spec,
            },
            "val_scenes": val147,
            "code_sha": live_code_sha,
            "manifests_sha": live_man_sha,
            "snapshot_sha": live_snap_sha,
            "expected_op_sha": _h_op_sb.hexdigest(),
            "runs_root": str(_vr_root),
            "policy_pt_sha": REGISTERED_POLICY_PT_SHA256,
            "onnx_sha": REGISTERED_ONNX_SHA256,
            "slices_sha": REGISTERED_SLICES_SHA256,
            "encoder_rev": REGISTERED_ENCODER_REVISION,
            "encoder_sha": REGISTERED_ENCODER_WEIGHTS_SHA256,
            "encoder_dtype": REGISTERED_ENCODER_DTYPE,
        }
        try:
            _p_vr_ok = _sub3.run([_sys3.executable, "-c", _vr20_py], input=_json3.dumps(_vr_cfg), capture_output=True, text=True, check=False)
            assert _p_vr_ok.returncode == 0 and "0.99" not in _p_vr_ok.stdout, _p_vr_ok.stderr
            # Corrupted remote telemetry .pt file MUST fail BEFORE pulling any score-bearing artifact!
            _cor_fp = _vr_rep_dd / f"{val_g0_list[0]}.pt"
            _os3.chmod(_cor_fp, 0o644)
            _cor_fp.write_bytes(b"corrupted-telemetry")
            _os3.chmod(_cor_fp, 0o444)
            _p_vr_cor = _sub3.run([_sys3.executable, "-c", _vr20_py], input=_json3.dumps(_vr_cfg), capture_output=True, text=True, check=False)
            assert _p_vr_cor.returncode != 0 and "dump_dir_sha256 mismatch" in _p_vr_cor.stderr
            # Missing remote telemetry .pt file MUST fail BEFORE pulling any score-bearing artifact!
            _os3.chmod(_cor_fp, 0o644)
            _cor_fp.unlink()
            _p_vr_mp = _sub3.run([_sys3.executable, "-c", _vr20_py], input=_json3.dumps(_vr_cfg), capture_output=True, text=True, check=False)
            assert _p_vr_mp.returncode != 0 and "missing or resolves through symlink" in _p_vr_mp.stderr
            _cor_fp.write_bytes(b"pt")
            _os3.chmod(_cor_fp, 0o444)
            # Asking for an additional missing arm MUST fail closed BEFORE pulling any shard!
            _vr_cfg_miss = {**_vr_cfg, "arm_specs": {**_vr_cfg["arm_specs"], "m3_10hz_val_kick_native_live": _bspec20("m3_10hz_val_kick_native_live")}}
            _p_vr_miss = _sub3.run([_sys3.executable, "-c", _vr20_py], input=_json3.dumps(_vr_cfg_miss), capture_output=True, text=True, check=False)
            assert _p_vr_miss.returncode != 0 and "missing or resolves through symlink" in _p_vr_miss.stderr
        finally:
            for _ap20 in ("m3_10hz_val_nom_native", "m3_10hz_val_kick_native_replay"):
                for _tag20 in ("g0", "g1"):
                    _sd20 = _vr_root / f"val_{_ap20}_{_tag20}"
                    for _f20 in ("run_meta.json", "driver.log", "alpasim_wizard.log", ".sealed_exam"):
                        if (_sd20 / _f20).exists():
                            _os3.chmod(_sd20 / _f20, 0o644)
            for _dd20 in (_vr_nom_dd, _vr_rep_dd):
                for _fp20 in _dd20.glob("*.pt"):
                    _os3.chmod(_fp20, 0o644)
        # analyze_m3_val147_10hz._verify_all_18_val147_arms_complete_and_consistent MUST authenticate real telemetry digests
        # AND replay-vs-nominal digests BEFORE touching any Block A score!
        from scripts.analyze_m3_val147_10hz import (
            REGISTERED_ALL_18_VAL147_PREFIXES as _all18_20,
            _verify_all_18_val147_arms_complete_and_consistent as _ver_all18_20,
        )
        _droot20 = p / "m3_dumps_all18"
        for _pr20 in _all18_20:
            _dp20 = _droot20 / _pr20
            _dp20.mkdir(parents=True)
            for _sc20 in val147:
                (_dp20 / f"{_sc20}.pt").write_bytes(b"pt")
        assert _ver_all18_20(runs_root, _droot20, val147_set, expected_code_sha=code_sha, expected_snapshot_sha=snap_sha, expected_openpilot_code_sha=op_sha) == op_sha
        with pytest.raises(RuntimeError, match="!= Gate-2-approved"):
            _ver_all18_20(runs_root, _droot20, val147_set, expected_code_sha=code_sha, expected_snapshot_sha=snap_sha, expected_openpilot_code_sha="0" * 64)
        # Corrupted Block B dump file bytes fail upfront BEFORE touching Block A!
        _bad_b_fp = _droot20 / "m3_10hz_val_kick_mv962_s1337_replay" / f"{val147[-1]}.pt"
        _bad_b_fp.write_bytes(b"tampered-pt")
        with pytest.raises(RuntimeError, match="telemetry dump_dir_sha256 mismatch before adjudication"):
            _ver_all18_20(runs_root, _droot20, val147_set, expected_code_sha=code_sha, expected_snapshot_sha=snap_sha)
        # Removing one Block B dump file fails upfront BEFORE touching Block A!
        _bad_b_fp.unlink()
        with pytest.raises(RuntimeError, match="Incomplete sealed exam: missing or symlinked dump file"):
            _ver_all18_20(runs_root, _droot20, val147_set, expected_code_sha=code_sha, expected_snapshot_sha=snap_sha)
        _bad_b_fp.write_bytes(b"pt")
        # Replay shard whose replay_dir_sha256 disagrees with authenticated nominal dump_dir_sha256 fails upfront!
        _a18_m = runs_root / "val_m3_10hz_val_kick_mv962_s1337_replay_g1" / "run_meta.json"
        _a18_orig = _a18_m.read_text(encoding="utf-8")
        try:
            _a18_m.write_text(_json3.dumps({**_json3.loads(_a18_orig), "replay_dir_sha256": "0" * 64}))
            with pytest.raises(RuntimeError, match="replay_dir_sha256 .* != authenticated nominal"):
                _ver_all18_20(runs_root, _droot20, val147_set, expected_code_sha=code_sha, expected_snapshot_sha=snap_sha)
            # Diverging openpilot_code_sha256 on arm 18 fails upfront BEFORE touching Block A!
            _a18_m.write_text(_json3.dumps({**_json3.loads(_a18_orig), "openpilot_code_sha256": "e" * 64}))
            with pytest.raises(RuntimeError, match="openpilot_code_sha256 diverged across the 36 Milestone 3 shards"):
                _ver_all18_20(runs_root, _droot20, val147_set, expected_code_sha=code_sha, expected_snapshot_sha=snap_sha)
        finally:
            _a18_m.write_text(_a18_orig)
        # run_m3_val147_10hz.sh MUST run --preflight-val147 before Arm 1 and --pull-sealed-val147-all after Arm 18!
        _m3_sh_txt = (standalone_root / "scripts" / "run_m3_val147_10hz.sh").read_text(encoding="utf-8")
        assert _m3_sh_txt.index("--preflight-val147") < _m3_sh_txt.index("run_native m3_10hz_val_nom_native")
        assert _m3_sh_txt.index("run_graft m3_10hz_val_kick_mv962_s1337_replay") < _m3_sh_txt.index("--pull-sealed-val147-all")
        assert "--expected-openpilot-code-sha256" in _m3_sh_txt

        # Gate 3 Round 9 #3: frozen-weight mismatch (e.g. missing/bad POLICY_PT) MUST fail BEFORE stamping .sealed_exam!
        sb_sh_wt, wt_out, _, sb_env_wt = _mk_sandbox_runner("badwt", include_gate2=True)
        bad_pol_p = p / "bad_policy.pt"
        bad_pol_p.write_bytes(b"corrupted-policy-weights")
        p_badwt = _sub3.run(
            ["bash", str(sb_sh_wt), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(sb_env_wt, POLICY_PT=str(bad_pol_p)), check=False,
        )
        assert p_badwt.returncode != 0 and "policy_pt_sha256" in p_badwt.stderr
        assert not (wt_out / canon_shard / ".sealed_exam").exists(), "Bad weight preflight stamped .sealed_exam!"

        sb_sh_f, _, _, sb_env_f = _mk_sandbox_runner("force")
        p_force = _sub3.run(
            ["bash", str(sb_sh_f), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=dict(sb_env_f, HOMOTOPY_FORCE="1"), check=False,
        )
        assert p_force.returncode != 0 and "HOMOTOPY_FORCE=1 is forbidden" in p_force.stderr
        # Conflicting prior run_meta.json + results-summary.json MUST refuse AND preserve both files untouched!
        sb_sh_c, conf_root, _, sb_env_c = _mk_sandbox_runner("conf")
        conf_out = conf_root / canon_shard
        (conf_out / "sim" / "aggregate").mkdir(parents=True)
        orig_meta_s = '{"mode":"bogus","scenes":["' + val_scene0 + '"]}\n'
        orig_res_s = '{"rollouts":[{"clipgt_id":"' + val_scene0 + '","score":0.5,"passed":true}]}\n'
        (conf_out / "run_meta.json").write_text(orig_meta_s)
        (conf_out / "sim" / "aggregate" / "results-summary.json").write_text(orig_res_s)
        p_conf = _sub3.run(
            ["bash", str(sb_sh_c), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=sb_env_c, check=False,
        )
        assert p_conf.returncode != 0 and "conflicting prior sealed exam artifacts" in p_conf.stderr
        assert (conf_out / "run_meta.json").read_text() == orig_meta_s
        assert (conf_out / "sim" / "aggregate" / "results-summary.json").read_text() == orig_res_s
        # Partial run_meta.json.pending MUST refuse AND stay intact!
        sb_sh_p, pend_root, _, sb_env_p = _mk_sandbox_runner("pend")
        pend_out = pend_root / canon_shard
        pend_out.mkdir(parents=True)
        (pend_out / "run_meta.json.pending").write_text("pending-evidence\n")
        p_pend = _sub3.run(
            ["bash", str(sb_sh_p), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=sb_env_p, check=False,
        )
        assert p_pend.returncode != 0 and "partial or conflicting sealed exam artifacts" in p_pend.stderr
        assert (pend_out / "run_meta.json.pending").read_text() == "pending-evidence\n"
        # Pre-existing sealed driver.log MUST refuse AND stay intact (never truncated!)
        sb_sh_l, log_root, _, sb_env_l = _mk_sandbox_runner("log")
        log_out = log_root / canon_shard
        log_out.mkdir(parents=True)
        (log_out / "driver.log").write_text("original-driver-log\n")
        p_dlog = _sub3.run(
            ["bash", str(sb_sh_l), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=sb_env_l, check=False,
        )
        assert p_dlog.returncode != 0 and "partial or conflicting sealed exam artifacts" in p_dlog.stderr
        assert (log_out / "driver.log").read_text() == "original-driver-log\n"
        sealed_runs = p / "sealed_runs"
        # Sealed AlpaSim wizard stdout/stderr is redirected to alpasim_wizard.log!
        assert 'alpasim_wizard.log" 2>&1' in runner_txt
        # Standalone aggregate_results.py refuses even unflagged val-147 shards!
        p_agg_sealed = _sub3.run(
            [_sys3.executable, "-O", str(agg_py), "--arm", f"nom={val_nat_dirs[0]}"],
            capture_output=True, text=True, check=False,
        )
        assert p_agg_sealed.returncode != 0 and "forbids sealed exam scenes" in p_agg_sealed.stderr

        # Gate 3 Round 3 High #4: exclusive atomic sealed file pull (_commit_pulled_sealed_file) for ALL files incl. driver.log!
        from scripts.eval_cube_alpasim import _commit_pulled_sealed_file

        pull_dir = p / "pull_sealed"
        pull_dir.mkdir()
        t_log = pull_dir / "driver.log"
        st1 = pull_dir / ".driver.log.tmp1"
        st1.write_bytes(b"sealed-log-v1\n")
        _commit_pulled_sealed_file(st1, t_log)
        assert t_log.read_bytes() == b"sealed-log-v1\n" and not st1.exists()
        # Idempotent identical pull succeeds cleanly
        st2 = pull_dir / ".driver.log.tmp2"
        st2.write_bytes(b"sealed-log-v1\n")
        _commit_pulled_sealed_file(st2, t_log)
        assert t_log.read_bytes() == b"sealed-log-v1\n" and not st2.exists()
        # Conflicting pull refuses, keeps original bytes intact, and cleans temp file!
        st3 = pull_dir / ".driver.log.tmp3"
        st3.write_bytes(b"CONFLICT-log-v2\n")
        with pytest.raises(RuntimeError, match="conflicts with existing local evidence"):
            _commit_pulled_sealed_file(st3, t_log)
        assert t_log.read_bytes() == b"sealed-log-v1\n" and not st3.exists()

        # Gate 3 Round 3 High #3 + Round 4 #3: one-shot atomic directory transaction using renameat2(RENAME_NOREPLACE),
        # failure-injection leaving ZERO partial bundle, AND direct empty-directory TOCTOU collision rejection!
        import scripts.analyze_m3_val147_10hz as _m3_mod
        from scripts.analyze_m3_val147_10hz import _publish_sealed_bundle_atomically, _rename_dir_noreplace

        b_dir = p / "m3_val147_10hz_adjudication"
        payload_ok = {"summary_m3_val147_10hz.json": b'{"ok":1}\n', "summary_m3_val147_10hz_kick_s7.json": b'{"s":7}\n'}
        # Failure injection mid-publish: rename failure MUST leave b_fail absent & clean up staging!
        b_fail = p / "m3_fail_bundle"
        orig_rn = _m3_mod._rename_dir_noreplace
        def _boom_rename(_src, _dst):
            raise OSError("injected rename failure")
        _m3_mod._rename_dir_noreplace = _boom_rename
        try:
            with pytest.raises(OSError, match="injected rename failure"):
                _publish_sealed_bundle_atomically(b_fail, payload_ok)
        finally:
            _m3_mod._rename_dir_noreplace = orig_rn
        assert not b_fail.exists() and not list(p.glob(".m3_fail_bundle.stage.*"))
        # Direct empty-directory TOCTOU collision test: simulate another writer creating an EMPTY bundle_dir
        # AFTER bundle_dir.exists() returned False, immediately before real kernel renameat2(RENAME_NOREPLACE)!
        b_race = p / "m3_empty_race_bundle"
        def _race_empty_dir(src_d, dst_d):
            dst_d.mkdir(exist_ok=False)  # created concurrently AFTER pre-check!
            return orig_rn(src_d, dst_d)
        _m3_mod._rename_dir_noreplace = _race_empty_dir
        try:
            with pytest.raises(RuntimeError, match="conflicting prior sealed adjudication bundle"):
                _publish_sealed_bundle_atomically(b_race, payload_ok)
        finally:
            _m3_mod._rename_dir_noreplace = orig_rn
        assert b_race.is_dir() and list(b_race.iterdir()) == [] and not list(p.glob(".m3_empty_race_bundle.stage.*"))
        # Clean atomic publish succeeds with bundle_sha256.json!
        _publish_sealed_bundle_atomically(b_dir, payload_ok)
        assert (b_dir / "summary_m3_val147_10hz.json").read_bytes() == b'{"ok":1}\n'
        assert (b_dir / "bundle_sha256.json").is_file()
        # Idempotent identical re-publish succeeds cleanly!
        _publish_sealed_bundle_atomically(b_dir, payload_ok)
        # Conflicting content refuses WITHOUT modifying existing bundle!
        with pytest.raises(RuntimeError, match="conflicting prior sealed adjudication"):
            _publish_sealed_bundle_atomically(b_dir, {**payload_ok, "summary_m3_val147_10hz.json": b'{"ok":999}\n'})
        assert (b_dir / "summary_m3_val147_10hz.json").read_bytes() == b'{"ok":1}\n'

        # Gate 3 Round 4 #1: persistent sealed protection blocks non-sealed overwrite of sealed shard,
        # and non-blocking per-shard lock blocks concurrent cross-GPU writers on the same RUN_NAME!
        import fcntl as _fcntl3
        nonsealed_env = dict(
            _os3.environ,
            HOMOTOPY_CODE_ROOT=str(standalone_root),
            HOMOTOPY_OUT_ROOT=str(sealed_runs),
            G55_ALPASIM_DIR=str(standalone_root / "manifests"),
        )
        nonsealed_env.pop("HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT", None)
        # (a) Non-sealed invocation reusing shard with .sealed_exam sentinel MUST refuse & keep files intact!
        sent_out = sealed_runs / "sealed_sentinel_shard"
        sent_out.mkdir(parents=True)
        (sent_out / ".sealed_exam").write_text('{"sealed_split":"val"}\n')
        (sent_out / "run_meta.json").write_text('{"keep":"yes"}\n')
        p_ns1 = _sub3.run(
            ["bash", str(runner_sh), "0", "sealed_sentinel_shard", sample_dev, "stock_torch_fp32"],
            capture_output=True, text=True, env=nonsealed_env, check=False,
        )
        assert p_ns1.returncode != 0 and "persistent sealed exam sentinel" in p_ns1.stderr
        assert (sent_out / "run_meta.json").read_text() == '{"keep":"yes"}\n'
        # (b) Non-sealed invocation reusing shard whose run_meta.json has a val scene (even without sentinel) MUST refuse!
        meta_seal_out = sealed_runs / "sealed_meta_only_shard"
        meta_seal_out.mkdir(parents=True)
        (meta_seal_out / "run_meta.json").write_text(_json3.dumps({"scenes": [val_scene0]}) + "\n")
        p_ns2 = _sub3.run(
            ["bash", str(runner_sh), "0", "sealed_meta_only_shard", sample_dev, "stock_torch_fp32"],
            capture_output=True, text=True, env=nonsealed_env, check=False,
        )
        assert p_ns2.returncode != 0 and "belongs to sealed exam evidence" in p_ns2.stderr
        assert (meta_seal_out / "run_meta.json").is_file()
        # (c) Concurrent cross-GPU invocation targeting the same RUN_NAME MUST fail immediately via flock -n 8!
        sb_sh_cc, conc_root, _, sb_env_cc = _mk_sandbox_runner("conc")
        conc_root.mkdir(parents=True, exist_ok=True)
        shard_lock_p = conc_root / f".shard_{canon_shard}.lock"
        with shard_lock_p.open("wb") as lock_fh:
            _fcntl3.flock(lock_fh.fileno(), _fcntl3.LOCK_EX | _fcntl3.LOCK_NB)
            try:
                p_conc = _sub3.run(
                    ["bash", str(sb_sh_cc), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
                    capture_output=True, text=True, env=sb_env_cc, check=False,
                )
            finally:
                _fcntl3.flock(lock_fh.fileno(), _fcntl3.LOCK_UN)
        assert p_conc.returncode != 0 and "concurrent invocation already holds exclusive lock" in p_conc.stderr

        # Gate 3 Round 5 #2 + Round 6 #3/#4: sealed drive() rejects non-advancing calls, and _verify_block_a_10hz_dumps
        # enforces full 10 Hz coverage, strict 99-101ms ts_tele_us cadence, AND strict dev-60 donor UUID isolation!
        import experiments.vision_bridge_bench.homotopy_driver as _hd_seal
        from types import SimpleNamespace as _NS3
        import threading as _th3

        drv_na = object.__new__(_hd_seal.HomotopyAlpaSimDriver)
        drv_na.sealed_exam = True
        drv_na.lock = _th3.Lock()
        sess_na = _hd_seal.HomotopySession(scene_id=val_scene0)
        drv_na.sessions = {"u_na": sess_na}
        drv_na._maybe_tick = lambda _s, drive_now_us=None: False
        with pytest.raises(RuntimeError, match="SEALED EXAM NON-ADVANCING DRIVE CALL"):
            drv_na.drive(_NS3(session_uuid="u_na", time_now_us=100_000), None)

        from scripts.analyze_m3_val147_10hz import _verify_block_a_10hz_dumps

        dev60_sorted = sorted(set(prot["dev_60_rem"]) | set(prot["m0_20"]))
        dev60_uuids = {_hd_seal.canonical_scene_uuid(x) for x in dev60_sorted}
        ba_scenes = {val147[0], val147[1]}
        ba_ts = np.arange(120, dtype=np.int64) * 100_000
        ba_act = np.column_stack([np.linspace(0.0, 1.2, 120, dtype=np.float32), np.zeros(120, dtype=np.float32)])
        ba_spd = np.full(120, 10.0, dtype=np.float64)
        for kind_dir, ext_m, rc, ut, ck, enc_calls, donor_s in (
            ("ba_raw", "matched", "none", True, REGISTERED_RAW962_SEED_SHA256S["s7"], 120, ""),
            ("ba_der", "deranged", "modelview", False, REGISTERED_GRAFT_SEED_SHA256S["s7"], 0, f"{dev60_sorted[0]}+{dev60_sorted[1]}"),
        ):
            dd = p / kind_dir
            dd.mkdir()
            dh_ba = _hl3.sha256()
            for sc in sorted(ba_scenes):
                blob = {
                    "scene_id": sc,
                    "mode": "bridge_eval",
                    "ext_mode": ext_m,
                    "rig_canon": rc,
                    "use_tele": ut,
                    "cadence": "dual_phase",
                    "dtype": "fp32",
                    "warmup_mode": "zero",
                    "alpha": 1.0,
                    "ckpt_sha256": ck,
                    "extra_ckpts_sha256": [],
                    "policy_pt_sha256": REGISTERED_POLICY_PT_SHA256,
                    "code_sha256": code_sha,
                    "openpilot_code_sha256": op_sha,
                    "encoder_revision": REGISTERED_ENCODER_REVISION,
                    "encoder_weights_sha256": REGISTERED_ENCODER_WEIGHTS_SHA256,
                    "encoder_dtype": REGISTERED_ENCODER_DTYPE,
                    "n_ticks": 120,
                    "drive_calls": 120,
                    "duplicate_frame_drive_calls": 0,
                    "drive_kicked_calls": 0,
                    "replay_overrun_ticks": 0,
                    "ext_encode_calls": enc_calls,
                    "donor_ext_scene": donor_s,
                    "kick_active": np.zeros(120, dtype=bool),
                    "ts_wide_us": ba_ts,
                    "ts_tele_us": ba_ts if ut else np.full(120, -1, dtype=np.int64),
                    "ts_ego_us": ba_ts,
                    "drive_time_now_us": ba_ts,
                    "action_used": ba_act,
                    "ego_speed": ba_spd,
                }
                fp_sc = dd / f"{sc}.pt"
                torch.save(blob, fp_sc)
                dh_ba.update(fp_sc.name.encode("utf-8"))
                dh_ba.update(_hl3.sha256(fp_sc.read_bytes()).hexdigest().encode("utf-8"))
            m_ba = {
                "mode": "bridge_eval", "ext_mode": ext_m, "rig_canon": rc, "use_tele": ut, "cadence": "dual_phase",
                "dtype": "fp32", "warmup": "zero", "alpha": 1.0, "ckpt_sha256": ck, "extra_ckpts_sha256": [],
                "policy_pt_sha256": REGISTERED_POLICY_PT_SHA256, "code_sha256": code_sha,
                "openpilot_code_sha256": op_sha, "encoder_revision": REGISTERED_ENCODER_REVISION,
                "encoder_weights_sha256": REGISTERED_ENCODER_WEIGHTS_SHA256,
                "encoder_dtype": REGISTERED_ENCODER_DTYPE, "scenes": sorted(ba_scenes),
                "dump_dir_sha256": dh_ba.hexdigest(),
            }
            aud_ba = _verify_block_a_10hz_dumps(
                kind_dir, dd, [m_ba], ba_scenes, allowed_deranged_donor_uuids=(dev60_uuids if ext_m == "deranged" else None)
            )
            assert aud_ba["n_scenes_verified"] == 2 and aud_ba["mean_odd_even_active_frac"] > 0.9
            # Tampered dump SHA MUST fail closed!
            with pytest.raises(RuntimeError, match="dump_dir_sha256"):
                _verify_block_a_10hz_dumps(kind_dir, dd, [{**m_ba, "dump_dir_sha256": "0" * 64}], ba_scenes)
            orig_sc0_bytes = (dd / f"{val147[0]}.pt").read_bytes()
            if ut:
                # Round 6 #4: alternating +/-10ms tele jitter (80/120ms intervals, still within 20ms sync tol) MUST fail closed!
                alt_tele = ba_ts.copy()
                alt_tele[1::2] -= 10_000
                alt_tele[2::2] += 10_000
                bad_t = torch.load(dd / f"{val147[0]}.pt", map_location="cpu", weights_only=False)
                bad_t["ts_tele_us"] = alt_tele
                torch.save(bad_t, dd / f"{val147[0]}.pt")
                with pytest.raises(RuntimeError, match="ts_tele_us violates 10 Hz cadence"):
                    _verify_block_a_10hz_dumps(kind_dir, dd, [m_ba], ba_scenes)
                (dd / f"{val147[0]}.pt").write_bytes(orig_sc0_bytes)
            if ext_m == "deranged":
                # Round 6 #3: duplicate donor, another val scene as donor, OR non-dev60 donor MUST ALL fail closed!
                for bad_donor, pat in (
                    (f"{dev60_sorted[0]}+{dev60_sorted[0]}", "duplicate donor UUIDs"),
                    (val147[1], "leaks target/exam split UUID"),
                    ("clipgt-99999999-9999-9999-9999-999999999999", "outside allowed dev-60 donor bank"),
                ):
                    bad_d = torch.load(dd / f"{val147[0]}.pt", map_location="cpu", weights_only=False)
                    bad_d["donor_ext_scene"] = bad_donor
                    torch.save(bad_d, dd / f"{val147[0]}.pt")
                    with pytest.raises(RuntimeError, match=pat):
                        _verify_block_a_10hz_dumps(kind_dir, dd, [m_ba], ba_scenes, allowed_deranged_donor_uuids=dev60_uuids)
                    (dd / f"{val147[0]}.pt").write_bytes(orig_sc0_bytes)
            # Gate 3 Round 8 #3: dump alpha with NaN, 0.9999999995, or boolean True MUST fail closed in _verify_block_a_10hz_dumps!
            for bad_alpha_val in (float("nan"), 0.9999999995, True):
                bad_al = torch.load(dd / f"{val147[0]}.pt", map_location="cpu", weights_only=False)
                bad_al["alpha"] = bad_alpha_val
                torch.save(bad_al, dd / f"{val147[0]}.pt")
                with pytest.raises(RuntimeError, match="exact finite alpha"):
                    _verify_block_a_10hz_dumps(kind_dir, dd, [m_ba], ba_scenes)
                (dd / f"{val147[0]}.pt").write_bytes(orig_sc0_bytes)
            bad_b = torch.load(dd / f"{val147[0]}.pt", map_location="cpu", weights_only=False)
            bad_b["duplicate_frame_drive_calls"] = 1
            torch.save(bad_b, dd / f"{val147[0]}.pt")
            with pytest.raises(RuntimeError, match="duplicate_frame_drive_calls"):
                _verify_block_a_10hz_dumps(kind_dir, dd, [m_ba], ba_scenes)

        # Gate 3 Round 4 #2 + Round 6 #3: select_disjoint_donor_stream rejects duplicate bank UUIDs,
        # chains distinct disjoint donors (zero frame reuse), and dual_phase deranged raises DERANGED DONOR OVERRUN!
        with pytest.raises(RuntimeError, match="Duplicate canonical donor UUID"):
            _hd_seal.select_disjoint_donor_stream(
                val_scene0,
                [
                    ("clipgt-00000000-0000-0000-0000-000000000001", np.ones((197, 2, 4), dtype=np.float32)),
                    ("pai-00000000-0000-0000-0000-000000000001", np.ones((197, 2, 4), dtype=np.float32)),
                ],
            )
        d_bank = [
            ("clipgt-00000000-0000-0000-0000-000000000001", np.ones((197, 2, 4), dtype=np.float32)),
            ("clipgt-00000000-0000-0000-0000-000000000002", np.full((198, 2, 4), 2.0, dtype=np.float32)),
            (val_scene0, np.full((199, 2, 4), 9.0, dtype=np.float32)),
        ]
        stream_id, stream_arr = _hd_seal.select_disjoint_donor_stream(val_scene0, d_bank, min_len=210)
        assert stream_arr.shape == (395, 2, 4) and val_scene0 not in stream_id and "+" in stream_id
        # Hard fail on deranged donor overrun at dual_phase (ZERO silent final-frame repetition!)

        drv_ov = object.__new__(_hd_seal.HomotopyAlpaSimDriver)
        drv_ov.mode = "bridge_eval"
        drv_ov.ext_mode = "deranged"
        drv_ov.cadence = "dual_phase"
        drv_ov.rig_canon = "modelview"
        drv_ov.use_tele = False
        drv_ov.need_native = False
        drv_ov.warmup_mode = "zero"
        drv_ov.bridge = object()
        drv_ov.infer_lock = _th3.Lock()
        drv_ov.lock = _th3.Lock()
        sess_ov = _hd_seal.HomotopySession(
            scene_id=val_scene0,
            tick_idx=12,
            deranged_ext=np.zeros((12, 2, 4), dtype=np.float32),
            deranged_ext_donor="clipgt-short-donor",
            speed=10.0,
            ego_ts_us=1_200_000,
            pose=_NS3(timestamp_us=1_200_000, pose=_NS3(vec=_NS3(x=0.0, y=0.0, z=0.0), quat=_NS3(w=1.0, x=0.0, y=0.0, z=0.0))),
            latest_wide=(1_200_000, np.zeros((4, 4, 3), dtype=np.uint8), b""),
        )
        with pytest.raises(RuntimeError, match="DERANGED DONOR OVERRUN"):
            drv_ov._maybe_tick(sess_ov, drive_now_us=1_200_000)

        # Gate 3 Round 3 High #5: HomotopyAlpaSimDriver._flush_dump refuses duplicate overwrite in sealed_exam mode!

        drv_s = object.__new__(_hd_seal.HomotopyAlpaSimDriver)
        drv_s.dump_dir = p / "driver_sealed_dumps"
        drv_s.sealed_exam = True
        drv_s.mode = "stock_torch_fp32"
        drv_s.ext_mode = "matched"
        drv_s.cadence = "dual_phase"
        drv_s.rig_canon = "modelview"
        drv_s.use_tele = False
        drv_s.ckpt_sha256 = ""
        drv_s.extra_ckpts_sha256 = []
        drv_s.policy_pt_sha256 = REGISTERED_POLICY_PT_SHA256
        drv_s.onnx_sha256 = REGISTERED_ONNX_SHA256
        drv_s.slices_sha256 = REGISTERED_SLICES_SHA256
        drv_s.code_sha256 = code_sha
        drv_s.openpilot_code_sha256 = op_sha
        drv_s.alpha = 0.0
        drv_s.blend_mode = "slerp"
        drv_s.dtype_str = "fp32"
        drv_s.warmup_mode = "zero"
        drv_s.encoder_spec_name = ""
        drv_s.encoder_revision = ""
        drv_s.encoder_weights_sha256 = ""
        drv_s.encoder_dtype = ""
        drv_s.kick = _hd_seal.KickPulse()
        drv_s.dump_ext = False
        drv_s.dump_images = False
        drv_s.encoder = None
        sess_s = _hd_seal.HomotopySession(
            scene_id=val_scene0,
            drive_calls=1,
            drive_time_now_us=[100_000],
            dump_records=[
                {
                    "ts_ego_us": 100_000,
                    "ts_wide_us": 100_000,
                    "ts_tele_us": -1,
                    "ego_pose_xyyaw": [0.0, 0.0, 0.0],
                    "ego_speed": 10.0,
                    "policy_lat_accel": 0.0,
                    "policy_accel": 0.0,
                    "policy_curvature": 0.0,
                    "cmd_accel": 0.0,
                    "cmd_curvature": 0.0,
                    "kick_active": False,
                    "action_used": np.zeros(2, dtype=np.float32),
                }
            ],
        )
        drv_s._flush_dump(sess_s)
        dump_fp = drv_s.dump_dir / f"{val_scene0}.pt"
        orig_dump_bytes = dump_fp.read_bytes()
        # Gate 3 Round 11 #1: sealed dumps MUST be published read-only (0444, zero write bits)!
        assert (dump_fp.stat().st_mode & 0o222) == 0, f"Sealed dump {dump_fp} remained writable: {oct(dump_fp.stat().st_mode)}"
        # Second flush for same scene MUST refuse AND preserve exact original bytes (plus clean up staging tmp)!
        with pytest.raises(RuntimeError, match="sealed exam dump already exists"):
            drv_s._flush_dump(sess_s)
        assert dump_fp.read_bytes() == orig_dump_bytes
        assert not list(drv_s.dump_dir.glob(f".{val_scene0}.pt.tmp.*"))

        # Pre-existing sealed dump file MUST refuse AND stay intact!
        sb_sh_d, _, sealed_dump, sb_env_d = _mk_sandbox_runner("dump")
        (sealed_dump / f"{val_scene0}.pt").write_bytes(b"original-sealed-dump")
        p_dump = _sub3.run(
            ["bash", str(sb_sh_d), "0", canon_shard, val_g0_csv, "stock_torch_fp32"],
            capture_output=True, text=True, env=sb_env_d, check=False,
        )
        assert p_dump.returncode != 0 and "conflicting sealed exam dump files" in p_dump.stderr
        assert (sealed_dump / f"{val_scene0}.pt").read_bytes() == b"original-sealed-dump"

        # Claim 2 kill rule fires cleanly when raw962 matches mv962!
        m3_kill2 = compute_val147_final_exam_summary(
            per_seed_summaries=val_per_seed,
            nom_nat=a_nat, nom_mv=mv_nom_rolls, der_mv=mv_der_rolls, nom_raw=mv_nom_rolls,
            kick_nat_live=b_knl, kick_nat_rep=b_knr, kick_mv_live=b_kgl, kick_mv_rep=b_kgr,
            val147=val147, cond_scenes=cond_ok,
        )
        assert m3_kill2["headline_verdicts"]["claim2"] == "KILL_CLAIM2_CAMERA_CANON"
        # Regime classifier handles unconfirmed CI, strong recovery, and invalid native sanity cleanly!
        assert _classify_10hz_regime(native_sanity_all_pass=False, nom_ratio=0.80, kick_ratio=0.40, nom_ratio_drop_ci95_gt_zero=True) == "NATIVE_SANITY_FAILED_INVALID_EXAM"
        assert _classify_10hz_regime(native_sanity_all_pass=True, nom_ratio=0.80, kick_ratio=0.40, nom_ratio_drop_ci95_gt_zero=False) == "CADENCE_MATCHED_10HZ_GAP_UNCONFIRMED_CI"
        assert _classify_10hz_regime(native_sanity_all_pass=True, nom_ratio=0.80, kick_ratio=0.70, nom_ratio_drop_ci95_gt_zero=True) == "CADENCE_MATCHED_10HZ_STRONG_RECOVERY"
        # Verify launch script pins every checkpoint SHA, deranged bank SHA, dual_phase, and val exam unlock!
        m3_sh = (standalone_root / "scripts" / "run_m3_val147_10hz.sh").read_text(encoding="utf-8")
        assert PINNED_M3_DERANGED_BANK_SHA256 in m3_sh and "--cadence dual_phase" in m3_sh
        assert "--split val" in m3_sh and "--allow-final-exam-split val" in m3_sh
        for sha_val in (*REGISTERED_GRAFT_SEED_SHA256S.values(), *REGISTERED_RAW962_SEED_SHA256S.values()):
            assert sha_val in m3_sh


def test_delayed_native_positive_control_and_sim_error_summary_invariants():
    """Verify causal 4-tick visual delay parity/causality and strict AlpaSim sim_error handling in summarize_rollouts."""
    from experiments.vision_bridge_bench.homotopy_driver import (
        sample_5hz_window_from_10hz,
        sample_delayed_5hz_window_from_10hz,
    )
    from scripts.aggregate_results import summarize_rollouts

    # 1. Causal 10 Hz delay helper: delay=0 matches baseline bit-identically; delay=4 shifts exactly by 4 ticks for t >= 4
    stream = [np.full((2, 3), float(t), dtype=np.float32) for t in range(40)]
    for t in range(40):
        w0 = sample_5hz_window_from_10hz(stream[: t + 1], n_frames=9, warmup_mode="zero")
        wd0 = sample_delayed_5hz_window_from_10hz(stream[: t + 1], n_frames=9, delay_ticks=0, warmup_mode="zero")
        assert np.array_equal(w0, wd0)
        wd4 = sample_delayed_5hz_window_from_10hz(stream[: t + 1], n_frames=9, delay_ticks=4, warmup_mode="zero")
        if t < 4:
            # Holds frame 0 with left zero-padding
            assert np.array_equal(wd4, sample_5hz_window_from_10hz(stream[:1], n_frames=9, warmup_mode="zero"))
        else:
            # Exact causal t-4 observation (zero leakage of frames t-3..t!)
            expected = sample_5hz_window_from_10hz(stream[: t + 1 - 4], n_frames=9, warmup_mode="zero")
            assert np.array_equal(wd4, expected)
            assert float(wd4[-1, 0, 0]) == float(t - 4)
    with pytest.raises(ValueError, match="delay_ticks"):
        sample_delayed_5hz_window_from_10hz(stream[:5], n_frames=9, delay_ticks=-1)
    with pytest.raises(ValueError, match="delay_ticks"):
        sample_delayed_5hz_window_from_10hz(stream[:5], n_frames=9, delay_ticks=16)

    # 2. summarize_rollouts strict simulator-error handling (Gate 4 regression coverage)
    good_r = {
        "clipgt_id": "clipgt-ok",
        "score": 1.0,
        "passed": True,
        "failure_reason": None,
        "metrics": {"collision_at_fault": 0.0, "offroad": 0.0, "left_corridor_laterally": 0.0, "progress": 0.9},
    }
    err_r = {
        "clipgt_id": "clipgt-err",
        "score": 0.0,
        "passed": False,
        "failure_reason": "index -1 is out of bounds for axis 0 with size 0",
        "metrics": {"error": "index -1 is out of bounds for axis 0 with size 0"},
    }
    sm = summarize_rollouts({"clipgt-ok": good_r, "clipgt-err": err_r})
    assert sm["n"] == 2 and sm["mean_score"] == 0.5 and sm["sim_error_count"] == 1 and sm["n_metrics_valid"] == 1
    assert sm["mean_progress"] == pytest.approx(0.9) and sm["off_count"] == 0
    # Must still reject inconsistent error records (nonzero score, passed=True, mismatched failure_reason, or missing metrics w/o error)
    with pytest.raises(ValueError, match="Inconsistent simulator error"):
        summarize_rollouts({"clipgt-ok": good_r, "clipgt-err": {**err_r, "score": 0.5}})
    with pytest.raises(ValueError, match="Inconsistent simulator error"):
        summarize_rollouts({"clipgt-ok": good_r, "clipgt-err": {**err_r, "passed": True}})
    with pytest.raises(ValueError, match="Inconsistent simulator error"):
        summarize_rollouts({"clipgt-ok": good_r, "clipgt-err": {**err_r, "failure_reason": "offroad"}})
    with pytest.raises(ValueError, match="Missing or non-numeric `progress`"):
        summarize_rollouts({"clipgt-ok": good_r, "clipgt-bad": {"clipgt_id": "clipgt-bad", "score": 0.0, "passed": False, "metrics": {}}})
    with pytest.raises(ValueError, match="Missing safety flag"):
        summarize_rollouts({"clipgt-ok": good_r, "clipgt-bad": {"clipgt_id": "clipgt-bad", "score": 0.0, "passed": False, "metrics": {"progress": 0.5}}})


def test_phase2_yaw_twins_and_paired_diff_loss_invariants():
    """Verify Yaw-Twins camera geometry/signs, fixed ResidualDynamicsBridge scaling, ModelView ray coords, KickPulse half_sine, and Paired Differential Response Loss."""
    from experiments.vision_bridge_bench.homotopy_bridge import ResidualDynamicsBridge
    from experiments.vision_bridge_bench.train_scaled_bridge import (
        _compute_loss,
        _compute_paired_diff_loss,
        _gather_paired_batch,
        _index_paired_twin_records,
        _sample_paired_indices,
    )
    from experiments.vision_bridge_bench.yaw_twins import (
        PaiFthetaModelView,
        make_kick_like_profile_10hz,
        sample_random_yaw_twin_profile_10hz,
    )

    # 1. Yaw-Twins geometry & exact sign conventions (+ego_yaw_left_deg shifts image RIGHT; +ego_lat_left_m shifts road RIGHT, sky invariant)
    intr = {"width": 1920, "height": 1080, "cx": 960.0, "cy": 540.0, "fw_poly_0": 0.0, "fw_poly_1": 900.0, "fw_poly_2": 0.0, "fw_poly_3": 0.0, "fw_poly_4": 0.0}
    extr = {"qw": 0.5, "qx": -0.5, "qy": 0.5, "qz": -0.5, "x": 1.5, "y": 0.0, "z": 1.5}
    vw = PaiFthetaModelView(intr, extr, big=True, image_hw=(1080, 1920))
    img = np.zeros((1080, 1920, 3), dtype=np.uint8)
    img[:, 955:966, :] = 255
    v0, r0 = vw.preview(img, ego_yaw_left_deg=0.0, ego_lat_left_m=0.0)
    vy, ry = vw.preview(img, ego_yaw_left_deg=4.0, ego_lat_left_m=0.0)
    vl, rl = vw.preview(img, ego_yaw_left_deg=0.0, ego_lat_left_m=1.0)
    assert r0 == 1.0 and ry == 1.0 and rl == 1.0
    c0_r = float(np.where(v0[200, :, 0] > 100)[0].mean())
    c0_s = float(np.where(v0[40, :, 0] > 100)[0].mean())
    cy_r = float(np.where(vy[200, :, 0] > 100)[0].mean())
    cy_s = float(np.where(vy[40, :, 0] > 100)[0].mean())
    cl_r = float(np.where(vl[200, :, 0] > 100)[0].mean())
    cl_s = float(np.where(vl[40, :, 0] > 100)[0].mean())
    assert cy_r > c0_r + 20.0 and cy_s > c0_s + 20.0 and abs((cy_r - c0_r) - (cy_s - c0_s)) < 2.0
    assert cl_r > c0_r + 10.0 and abs(cl_s - c0_s) < 1.0

    # Profile shapes & determinism (including zero-residual kinematic_pulse and strict composite max_yaw_deg bound!)
    for shp in ("ramp_hold_return", "kinematic_pulse", "half_sine"):
        yp, lp = make_kick_like_profile_10hz(110, t0=30, dur=8, peak_yaw_deg=3.5, peak_lat_m=0.5, sign=-1.0, shape=shp)
        assert yp[:30].max() == 0.0 and yp[:30].min() == 0.0
        assert abs(abs(yp).max() - 3.5) < 1e-4 and abs(abs(lp).max() - 0.5) < 1e-4
        assert abs(float(yp[-1])) < 1e-6, f"Profile {shp} left residual yaw={yp[-1]}"
    for s_rng in range(25):
        yr, lr, evs = sample_random_yaw_twin_profile_10hz(200, np.random.default_rng(s_rng), max_yaw_deg=5.0, max_lat_m=0.0)
        assert len(evs) == 2 and np.isfinite(yr).all() and np.isfinite(lr).all()
        assert float(np.max(np.abs(yr))) <= 5.0 + 1e-6 and float(np.max(np.abs(lr))) == 0.0

    # Gate 3 regression guards: launch_step2_colab SHA validation + eval_offline_recovery_assay strict checks
    from scripts.eval_offline_recovery_assay import (
        PINNED_ASSAY_FILE_SHA256,
        PINNED_ASSAY_SCENE_SHA256,
        _build_windows_with_zero_warmup,
        _compute_kicked_metrics_from_arrays,
        _is_sim_dagger_trained,
        _select_unseen_val36,
        _verify_pinned_file,
        _verify_pinned_scenes,
        adjudicate_step2_screening,
    )
    from scripts.launch_step2_colab import (
        BASE_EXPECTED_SHA256,
        EXPECTED_DEFAULT_TWIN_CHUNKS,
        EXPECTED_SIM_PAIR_FILES,
        _build_step2_ablation_script,
        _merge_validated_expected_shas,
        _validate_sha_map,
    )

    _validate_sha_map(BASE_EXPECTED_SHA256, "BASE_EXPECTED_SHA256")
    assert len(BASE_EXPECTED_SHA256["pai_mv_chunk_0009.pt"]) == 64
    fake_twins = {fn: "a" * 64 for fn in EXPECTED_DEFAULT_TWIN_CHUNKS}
    fake_sim = {fn: "b" * 64 for fn in EXPECTED_SIM_PAIR_FILES}
    merged, tw_names = _merge_validated_expected_shas(fake_twins, fake_sim, ["A0", "A1", "A2", "B1"])
    assert len(tw_names) == 5 and all(fn in merged for fn in EXPECTED_DEFAULT_TWIN_CHUNKS)
    b1_script = _build_step2_ablation_script("B", "S", fake_twins, fake_sim, arms=["B1"])
    assert "--expected-paired-sim-scenes-sha256 \"2407eea888f77a07b2947fa01a7f277747588f100da3cf7680a678f70a4ceceb\"" in b1_script
    with pytest.raises(ValueError, match="overwrite pinned BASE_EXPECTED_SHA256"):
        _merge_validated_expected_shas({"pai_mv_chunk_0009.pt": "c" * 64}, {}, ["A2"], allow_custom_twin_chunks=True)
    with pytest.raises(ValueError, match="cannot be empty"):
        _merge_validated_expected_shas({}, {}, ["A2"])
    with pytest.raises(ValueError, match="preregistered chunks 0000-0004"):
        _merge_validated_expected_shas({"pai_yaw_twins_c0000.pt": "a" * 64}, {}, ["A2"])
    with pytest.raises(ValueError, match="B1 requires exact sim_pair_shas"):
        _merge_validated_expected_shas(fake_twins, {}, ["B1"])

    assert _is_sim_dagger_trained({"paired_sim_pair": "k.pt:u.pt"})[0] is True
    assert _is_sim_dagger_trained({"extra_dagger_chunks": "d.pt"})[0] is True
    assert _is_sim_dagger_trained({"include_3dgs": True, "run_name": "step2_A2"})[0] is True
    assert _is_sim_dagger_trained({"paired_twin_chunks": "pai_yaw_twins_c0000.pt", "run_name": "step2_A2"})[0] is False
    # Pinned assay input & Step 1 unseen-20 exclusion fail closed on missing/tampered inputs!
    assert len(PINNED_ASSAY_FILE_SHA256) == 6 and len(PINNED_ASSAY_SCENE_SHA256) == 6
    with tempfile.TemporaryDirectory() as td_a:
        missing_p = Path(td_a) / "missing.json"
        with pytest.raises(RuntimeError, match="Missing pinned assay input"):
            _select_unseen_val36([], missing_p)
        bad_p = Path(td_a) / "bad.json"
        bad_p.write_text("{}", encoding="utf-8")
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            _verify_pinned_file(bad_p, "step1_yaw_twin_teacher_gate.json")
    with pytest.raises(RuntimeError, match="Pinned assay split mv_dagger44_all mismatch"):
        _verify_pinned_scenes(["clipgt-wrong-1"], "mv_dagger44_all")

    # Full Step 2 screening adjudication requires validated A0+A1 controls, canonical A2/A2_lswft names, and provenance!
    from scripts.eval_offline_recovery_assay import (
        EXPECTED_STEP2_TWIN_CHUNKS,
        PINNED_STEP2_INIT_S7_SHA256,
        PINNED_STEP2_MV962_SCENES_SHA256,
        PINNED_STEP2_NOMINAL_CHUNKS_SHA256,
        PINNED_STEP2_TRAIN_CACHE_SHA256,
        PINNED_STEP2_TWIN_CHUNKS_SHA256,
    )

    def _mk_prov(arm: str, **ov) -> dict:
        extra_m = dict(PINNED_STEP2_NOMINAL_CHUNKS_SHA256)
        if arm != "A0":
            extra_m.update(PINNED_STEP2_TWIN_CHUNKS_SHA256)
        base_p = {
            "run_name": f"step2_{arm}_s7_4k",
            "checkpoint_kind": "final",
            "saved_step": 4000,
            "report_final_sha_match": True,
            "encoder_spec": "vjepa2_wt_4x8_4f",
            "arch": "ray_xattn_6m",
            "lora_rank": 0,
            "include_3dgs": False,
            "loss_mode": "L_swft_v2" if arm == "A2" else "L_swft",
            "steps": 4000,
            "batch_size": 48,
            "lr": 1.5e-4,
            "seed": 7,
            "train_scenes_sha256": PINNED_STEP2_MV962_SCENES_SHA256,
            "expected_train_scenes_sha256": PINNED_STEP2_MV962_SCENES_SHA256,
            "train_cache_sha256": PINNED_STEP2_TRAIN_CACHE_SHA256,
            "val_bundle_sha256": PINNED_ASSAY_FILE_SHA256["pai_mv_val_bundle.pt"],
            "extra_train_chunks_sha256": extra_m,
            "init_ckpt_sha256": PINNED_STEP2_INIT_S7_SHA256,
            "policy_pt_sha256": PINNED_ASSAY_FILE_SHA256["model.swft_policy_torch.pt"],
            "point_policy_weight": 0.0,
            "point_policy_mode": "none",
            "point_policy_sha256": "",
            "freeze_base": False,
            "tube_noise_std": 0.0,
            "paired_twin_chunks": [] if arm == "A0" else list(EXPECTED_STEP2_TWIN_CHUNKS),
            "paired_sim_pair": "",
            "extra_dagger_chunks": "",
            "twin_batch_frac": 0.0 if arm == "A0" else 0.5,
            "twin_active_oversample": 0.0 if arm == "A0" else 0.75,
            "diff_act_weight": 4.0 if arm in ("A2", "A2_lswft") else 0.0,
            "diff_z_weight": 1.0 if arm in ("A2", "A2_lswft") else 0.0,
            "diff_mid_weight": 0.5 if arm in ("A2", "A2_lswft") else 0.0,
        }
        base_p.update(ov)
        return base_p

    def _mk_entry(
        da: float, frac: float, prov: dict, a2: bool = True, a15: bool = True, cos_g: float = 0.02,
        u20_mae: float = 0.075, v36_mae: float = 0.080, regime: str = "UNSEEN_EVAL", elig: bool = True,
    ) -> dict:
        return {
            "eval_regime": regime,
            "unseen_eval_eligible": elig,
            "provenance": prov,
            "moving_early_0p2_0p8s": {
                "graft_signed_da": da,
                "graft_frac_of_native": frac,
                "amp2x_non_inverting": a2,
                "amp1p5x_non_degrading": a15,
                "cos_dz_g_signed": cos_g,
            },
            "val36_unseen20_nominal": {"lat_mae": u20_mae},
            "val36_nominal": {"lat_mae": v36_mae},
        }

    adj_inc = adjudicate_step2_screening({"base_s7": _mk_entry(0.03, 0.11, _mk_prov("A0"), a2=False, a15=False, cos_g=0.0)})
    assert adj_inc["status"] == "INCOMPLETE_MISSING_CONTROLS" and adj_inc["passing_candidates"] == []

    # Diagnostic-only / invalid controls (in-dist A0 or A0 with tube_noise_std > 0) MUST reject entire adjudication!
    for bad_a0 in (
        _mk_entry(0.03, 0.12, _mk_prov("A0"), a2=False, a15=False, cos_g=0.0, regime="IN_DIST_DIAGNOSTIC_ONLY", elig=False),
        _mk_entry(0.03, 0.12, _mk_prov("A0", tube_noise_std=0.05), a2=False, a15=False, cos_g=0.0),
        _mk_entry(0.03, 0.12, _mk_prov("A0", checkpoint_kind="best", saved_step=2000), a2=False, a15=False, cos_g=0.0),
    ):
        adj_bad_ctrl = adjudicate_step2_screening({
            "A0": bad_a0,
            "A1": _mk_entry(0.09, 0.35, _mk_prov("A1"), a2=False, a15=False, cos_g=0.005),
            "A2": _mk_entry(0.20, 0.76, _mk_prov("A2"), a2=True, a15=True, cos_g=0.022),
        })
        assert adj_bad_ctrl["status"] == "INVALID_CONTROLS" and adj_bad_ctrl["passing_candidates"] == []

    # Valid A0/A1 + canonical A2 passes; unregistered names, best-ckpt, point_policy, bad twin SHA, or B1 MUST fail!
    bad_twin_map = {**PINNED_STEP2_NOMINAL_CHUNKS_SHA256, **PINNED_STEP2_TWIN_CHUNKS_SHA256, "pai_yaw_twins_c0000.pt": "0" * 64}
    adj_full = adjudicate_step2_screening({
        "A0": _mk_entry(0.03, 0.12, _mk_prov("A0"), a2=False, a15=False, cos_g=0.0, u20_mae=0.075, v36_mae=0.080),
        "A1": _mk_entry(0.09, 0.35, _mk_prov("A1"), a2=False, a15=False, cos_g=0.005, u20_mae=0.078, v36_mae=0.082),
        "A2": _mk_entry(0.20, 0.76, _mk_prov("A2"), a2=True, a15=True, cos_g=0.022, u20_mae=0.082, v36_mae=0.088),
        "A2_lswft": _mk_entry(0.20, 0.76, _mk_prov("A2_lswft", checkpoint_kind="best", saved_step=2000), a2=True, a15=True, cos_g=0.022, u20_mae=0.082, v36_mae=0.088),
        "A2_pass": _mk_entry(0.21, 0.80, _mk_prov("A2"), a2=True, a15=True, cos_g=0.025, u20_mae=0.075, v36_mae=0.080),
        "B1": _mk_entry(0.22, 0.84, _mk_prov("A2", paired_sim_pair="k:u"), a2=True, a15=True, cos_g=0.025, u20_mae=0.075, v36_mae=0.080, regime="IN_DIST_DIAGNOSTIC_ONLY", elig=False),
    })
    assert adj_full["status"] == "ADJUDICATED" and adj_full["passing_candidates"] == ["A2"]
    assert adj_full["per_model"]["A2_pass"]["screening_passed"] is False
    assert adj_full["per_model"]["A2_lswft"]["screening_passed"] is False
    assert adj_full["per_model"]["B1"]["screening_passed"] is False
    # Prohibited point_policy, tampered twin SHA, and missing/mismatched report_final_sha MUST all fail on canonical A2!
    for bad_a2_ov in (
        {"point_policy_weight": 0.5, "point_policy_mode": "full"},
        {"extra_train_chunks_sha256": bad_twin_map},
        {"report_final_sha_match": False},
        {"report_final_sha_match": None},
    ):
        adj_bad_a2 = adjudicate_step2_screening({
            "A0": _mk_entry(0.03, 0.12, _mk_prov("A0"), a2=False, a15=False, cos_g=0.0, u20_mae=0.075, v36_mae=0.080),
            "A1": _mk_entry(0.09, 0.35, _mk_prov("A1"), a2=False, a15=False, cos_g=0.005, u20_mae=0.078, v36_mae=0.082),
            "A2": _mk_entry(0.20, 0.76, _mk_prov("A2", **bad_a2_ov), a2=True, a15=True, cos_g=0.022, u20_mae=0.082, v36_mae=0.088),
        })
        assert adj_bad_a2["passing_candidates"] == [], f"Expected reject for {bad_a2_ov}"
    # Also verify metric failure on valid provenance A2 (v36_mae > A0 + 0.015 or cos_g < 0.010) fails!
    adj_fail_m = adjudicate_step2_screening({
        "A0": _mk_entry(0.03, 0.12, _mk_prov("A0"), a2=False, a15=False, cos_g=0.0, u20_mae=0.075, v36_mae=0.080),
        "A1": _mk_entry(0.09, 0.35, _mk_prov("A1"), a2=False, a15=False, cos_g=0.005, u20_mae=0.078, v36_mae=0.082),
        "A2": _mk_entry(0.20, 0.76, _mk_prov("A2"), a2=True, a15=True, cos_g=0.022, u20_mae=0.082, v36_mae=0.098),
        "A2_lswft": _mk_entry(0.20, 0.76, _mk_prov("A2_lswft"), a2=True, a15=True, cos_g=0.005, u20_mae=0.082, v36_mae=0.085),
    })
    assert adj_fail_m["passing_candidates"] == []

    # Verify train_scaled_bridge enforces twin chunk_id/cross-chunk/seed/min_speed/required-tensors + canonical sim pair SHA
    tsb_src = (Path(__file__).resolve().parents[1] / "train_scaled_bridge.py").read_text(encoding="utf-8")
    for tok in (
        "Cross-chunk duplicate twin UUID",
        "disagrees with filename chunk",
        "missing required yaw_5hz/lat_5hz/ego_v_mean",
        "violates min_speed>=3.0",
        "Paired sim pair canonical scene-list SHA mismatch",
        "2407eea888f77a07b2947fa01a7f277747588f100da3cf7680a678f70a4ceceb",
    ):
        assert tok in tsb_src, f"Missing fail-closed provenance check in train_scaled_bridge.py: {tok}"
    # Monotonicity must reject negative 1x even when 2x > 0, and nonpositive Native must return None ratio!
    m_neg1x = _compute_kicked_metrics_from_arrays(
        np.array([-0.3]), np.array([0.0]), np.array([0.05]), np.array([0.0]), np.array([-0.1]), np.array([1.0]),
        a_amp1p5=np.array([-0.08]), a_nat_amp1p5=np.array([-0.32]), a_nat_amp2=np.array([-0.22]),
    )
    assert (
        m_neg1x["graft_signed_da"] < 0.0
        and m_neg1x["amp2x_signed_da"] > 0.0
        and m_neg1x["amp2x_positive_monotonic"] is False
        and m_neg1x["amp2x_non_inverting"] is False
        and m_neg1x["amp1p5x_non_degrading"] is False
        and m_neg1x["native_amp2x_signed_da"] > 0.2
    )
    m_sat_ok = _compute_kicked_metrics_from_arrays(
        np.array([-0.268]), np.array([0.0]), np.array([-0.210]), np.array([0.0]), np.array([-0.165]), np.array([1.0]),
        a_amp1p5=np.array([-0.215]),
    )
    assert (
        m_sat_ok["amp2x_positive_monotonic"] is False
        and m_sat_ok["amp2x_non_inverting"] is True
        and m_sat_ok["amp1p5x_non_degrading"] is True
    )
    m_nonpos_nat = _compute_kicked_metrics_from_arrays(
        np.array([0.1]), np.array([0.0]), np.array([-0.2]), np.array([0.0]), np.array([-0.4]), np.array([1.0])
    )
    assert m_nonpos_nat["native_signed_da"] < 0.0 and m_nonpos_nat["graft_frac_of_native"] is None
    # Warmup window builder matches train_scaled_bridge zero-padding on t=0..7
    dummy_seq = torch.arange(1, 13, dtype=torch.float32).view(12, 1, 1)
    w_all = _build_windows_with_zero_warmup(dummy_seq)
    assert w_all.shape == (12, N_FRAMES, 1, 1)
    assert float(w_all[0, :8].abs().max().item()) == 0.0 and float(w_all[0, 8].item()) == 1.0
    assert float(w_all[8, 0].item()) == 1.0 and float(w_all[8, 8].item()) == 9.0

    # 2. ModelView ray_coords exact FOV vs backward-compatible legacy default
    spec = ENCODER_SPECS["vjepa2_wt_4x8_4f"]
    rc_leg = build_view_ray_coords(spec)
    rc_mv = build_view_ray_coords(spec, rig_canon="modelview")
    assert rc_leg.shape == (64, 6) and rc_mv.shape == (64, 6)
    assert float(np.abs(rc_leg[:32, 0]).max()) > 1.3  # legacy 120 deg tan(60) ~ 1.73
    assert 0.45 < float(np.abs(rc_mv[:32, 0]).max()) < 0.60  # ModelView big 58.7 deg tan(29.35) ~ 0.56
    with pytest.raises(ValueError, match="Unsupported rig_canon"):
        build_view_ray_coords(spec, rig_canon="bad")

    # 3. KickPulse half_sine envelope & backward-compatible rect default
    kp_rect = KickPulse.parse("t0=30,dur=8,dlat=1.5,alt_sign=1")
    kp_hs = KickPulse.parse("t0=30,dur=8,dlat=1.5,alt_sign=1,shape=half_sine")
    assert kp_rect.shape == "rect" and kp_rect.envelope_at(30) == 1.0 and kp_rect.envelope_at(33) == 1.0
    assert kp_hs.shape == "half_sine" and 0.0 < kp_hs.envelope_at(30) < 0.3 and kp_hs.envelope_at(33) > 0.95
    assert kp_hs.envelope_at(29) == 0.0 and kp_hs.envelope_at(38) == 0.0
    with pytest.raises(ValueError, match="Unsupported KickPulse shape"):
        KickPulse.parse("t0=30,dur=8,dlat=1.5,shape=sawtooth")

    # 4. Fixed ResidualDynamicsBridge: static sequence yields ZERO ext_diff -> velocity scaling preserved!
    torch.manual_seed(0)
    rdb = ResidualDynamicsBridge(1024, rc_leg).eval()
    torch.nn.init.normal_(rdb.vel_out_proj.weight, std=0.05)
    base_fr = torch.randn(1, 1, 64, 1024)
    static_seq = base_fr.expand(1, N_FRAMES, 64, 1024).clone()
    d_step = torch.randn(1, 1, 64, 1024) * 0.2
    mov1 = static_seq.clone(); mov1[:, -1:] = mov1[:, -1:] + d_step
    mov2 = static_seq.clone(); mov2[:, -1:] = mov2[:, -1:] + 2.0 * d_step
    with torch.no_grad():
        dv0 = (rdb.map_features(static_seq) - rdb.anchor.map_features(static_seq)).abs().max().item()
        dv1 = (rdb.map_features(mov1)[:, -1] - rdb.anchor.map_features(mov1)[:, -1]).norm().item()
        dv2 = (rdb.map_features(mov2)[:, -1] - rdb.anchor.map_features(mov2)[:, -1]).norm().item()
    assert dv1 > 0.0 and dv2 > dv1, f"Velocity magnitude should grow with motion amplitude: dv0={dv0} dv1={dv1} dv2={dv2}"

    # 5. Paired Yaw-Twins indexing, L_swft_v2, and Paired Differential Response Loss gradient + frozen-policy invariance
    class _DummyPol:
        def __init__(self):
            self.on_policy = _make_on_policy()
            self.off_policy = _make_off_policy()

    pol = _DummyPol()
    on_before = {k: v.clone() for k, v in pol.on_policy.state_dict().items()}
    T5 = 16
    ec = torch.randn(T5, 64, 1024, dtype=torch.float16)
    nc = torch.randn(T5, N_TOKENS, D_MODEL, dtype=torch.float16)
    et = ec.clone(); et[10:] = et[10:] + 0.3
    nt = nc.clone(); nt[10:] = nt[10:] + 0.3
    yaw5 = torch.zeros(T5); yaw5[10:] = 2.5
    pstore = _index_paired_twin_records([{
        "scene_id": "pai-test-1", "tag": "t",
        "ext_clean_5hz": ec, "z_nat_clean_5hz": nc, "onnx_act_clean_5hz": torch.zeros(T5, 2),
        "ext_twin_5hz": et, "z_nat_twin_5hz": nt, "onnx_act_twin_5hz": torch.zeros(T5, 2),
        "yaw_5hz": yaw5, "lat_5hz": torch.zeros(T5),
    }])
    assert pstore["n_windows"] == T5 and pstore["n_active_windows"] == 6
    idxs = _sample_paired_indices(pstore, 4, 0.75, torch.Generator().manual_seed(0))
    ec_b, nc_b, et_b, nt_b = _gather_paired_batch(pstore, idxs, "cpu")
    br = build_homotopy_bridge("ray_xattn_1.5m", 1024, rc_leg).train()
    zp_c = br.map_features(ec_b)
    zp_t = br.map_features(et_b)
    l_v2, st_v2 = _compute_loss("L_swft_v2", pol, zp_c, nc_b)
    l_diff_zero, _ = _compute_paired_diff_loss(pol, zp_c, nc_b, zp_c, nc_b)
    assert float(l_diff_zero.item()) == pytest.approx(0.0, abs=1e-6)
    l_diff, st_diff = _compute_paired_diff_loss(pol, zp_c, nc_b, zp_t, nt_b)
    assert float(l_v2.item()) > 0.0 and float(l_diff.item()) > 0.0 and "l_diff_act" in st_diff and "l_dt_cos" in st_v2
    (l_v2 + l_diff).backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in br.parameters() if p.grad is not None)
    assert grad_norm > 0.0
    for k, v in pol.on_policy.state_dict().items():
        assert torch.equal(v, on_before[k]), f"Frozen policy mutated at {k}"


def test_step3_multiseed_launcher_invariants():
    """Verify Step 3 multi-seed A2 launcher binds git-archive snapshot to Gate 2, enforces seed/twin SHAs, checks Yaw-Twins zero-overlap audit, and verifies KickPulse half_sine apply() path."""
    import json
    import math
    from scripts.launch_step2_colab import BASE_EXPECTED_SHA256
    from scripts.launch_step3_seeds_colab import (
        BASE_NOMINAL_SHA256,
        PINNED_STEP3_TWIN_SHA256,
        STEP3_SEED_SPECS,
        _build_step3_seeds_script,
        _validate_step3_inputs,
        _verify_gate2_snapshot_binding,
        _verify_yaw_twins_audit_artifact,
    )

    for k, v in BASE_NOMINAL_SHA256.items():
        assert BASE_EXPECTED_SHA256[k] == v, f"BASE_NOMINAL_SHA256 mismatch on {k}"
    for s, spec in STEP3_SEED_SPECS.items():
        assert BASE_EXPECTED_SHA256[spec["local_name"]] == spec["sha256"], f"Seed {s} warmstart SHA mismatch"

    merged, tw_names, clean_seeds = _validate_step3_inputs(dict(PINNED_STEP3_TWIN_SHA256), [42, 1337])
    assert clean_seeds == [42, 1337] and len(tw_names) == 5
    assert merged["mv962_s42_16k_final.pt"] == STEP3_SEED_SPECS[42]["sha256"]
    assert merged["mv962_s1337_16k_final.pt"] == STEP3_SEED_SPECS[1337]["sha256"]
    assert "mv962_s7_16k_final.pt" not in merged

    dummy_snaps = {
        "code_sha256": "1" * 64,
        "manifests_sha256": "2" * 64,
        "snapshot_sha256": "3" * 64,
        "third_party_sha256": "4" * 64,
    }
    script = _build_step3_seeds_script(
        "B", "S", dict(PINNED_STEP3_TWIN_SHA256), seeds=[42, 1337], snapshot_shas=dummy_snaps, steps=4000
    )
    assert f'--expected-init-ckpt-sha256 "{STEP3_SEED_SPECS[42]["sha256"]}"' in script
    assert f'--expected-init-ckpt-sha256 "{STEP3_SEED_SPECS[1337]["sha256"]}"' in script
    assert "--seed 42" in script and "--seed 1337" in script
    assert "--loss-mode L_swft_v2" in script
    assert "--diff-act-weight 4.0 --diff-z-weight 1.0 --diff-mid-weight 0.5" in script
    assert "--paired-sim-pair" not in script and "mv_dagger44" not in script
    assert "VERIFIED EXTRACTED SNAPSHOT" in script
    assert dummy_snaps["snapshot_sha256"] in script and dummy_snaps["third_party_sha256"] in script

    # Fail-closed checks: tampered twin SHA, unknown seed, duplicate seed, wrong step count, missing snapshot SHA
    bad_twins = dict(PINNED_STEP3_TWIN_SHA256)
    bad_twins["pai_yaw_twins_c0000.pt"] = "0" * 64
    with pytest.raises(ValueError, match="PINNED_STEP3_TWIN_SHA256"):
        _validate_step3_inputs(bad_twins, [42])
    with pytest.raises(ValueError, match="unsupported Step 3 seed"):
        _validate_step3_inputs(dict(PINNED_STEP3_TWIN_SHA256), [99])
    with pytest.raises(ValueError, match="duplicate Step 3 seed"):
        _validate_step3_inputs(dict(PINNED_STEP3_TWIN_SHA256), [42, 42])
    with pytest.raises(ValueError, match="locks steps=4000"):
        _build_step3_seeds_script("B", "S", dict(PINNED_STEP3_TWIN_SHA256), seeds=[42], snapshot_shas=dummy_snaps, steps=2000)
    with pytest.raises(ValueError, match="snapshot_shas"):
        _build_step3_seeds_script("B", "S", dict(PINNED_STEP3_TWIN_SHA256), seeds=[42], snapshot_shas={}, steps=4000)

    # Verify fail-closed Gate 2 binding (including third_party_sha256 + suite completeness) and Yaw-Twins audit checks
    from scripts.run_gate2_cpu_invariants import (
        _compute_snapshot_sha256 as _g2_snap,
        _compute_third_party_sha256 as _g2_tp,
        _extract_ast_test_names as _g2_tests,
    )

    repo_root = Path(__file__).resolve().parents[3]
    real_code, real_man, real_snap = _g2_snap(repo_root)
    real_tp = _g2_tp(repo_root)
    real_tests = sorted(_g2_tests(Path(__file__).resolve()))

    def _mk_valid_g2(**ov) -> dict:
        d = {
            "schema": "vision_graft_bench.gate2.v1",
            "code_sha256": real_code,
            "manifests_sha256": real_man,
            "snapshot_sha256": real_snap,
            "third_party_sha256": real_tp,
            "pytest_returncode": 0,
            "runner_python_optimize": 0,
            "pytest_python_optimize": 0,
            "mv962_uuid_overlaps": {
                k: 0
                for k in (
                    "decision_v2", "dev_60_rem", "dev_sel", "m0_20",
                    "val", "val_247", "vault", "internal_val_5", "val_247_explicit",
                )
            },
            "zero_assert_guard_files": [
                "experiments/vision_bridge_bench/split_guard.py",
                "experiments/vision_bridge_bench/homotopy_driver.py",
                "experiments/vision_bridge_bench/train_scaled_bridge.py",
                "scripts/launch_step3_seeds_colab.py",
                "scripts/analyze_step3_dev60.py",
            ],
            "pytest_tests_executed": len(real_tests),
            "pytest_test_names": real_tests,
        }
        d.update(ov)
        return d

    with tempfile.TemporaryDirectory() as td_s3:
        tdp = Path(td_s3)
        with pytest.raises(RuntimeError, match="missing Gate 2 certification"):
            _verify_gate2_snapshot_binding(tdp)
        with pytest.raises(RuntimeError, match="missing Yaw-Twins audit"):
            _verify_yaw_twins_audit_artifact(tdp)
        # Symlink immutable dirs into temp root so we can test valid + tampered gate2_cpu_invariants.json safely
        for sub in ("experiments", "manifests", "scripts", "third_party"):
            (tdp / sub).symlink_to(repo_root / sub)
        g2p = tdp / "results" / "gate2_cpu_invariants.json"
        g2p.parent.mkdir(parents=True, exist_ok=True)
        g2p.write_text(json.dumps(_mk_valid_g2()), encoding="utf-8")
        bound = _verify_gate2_snapshot_binding(tdp)
        assert bound["third_party_sha256"] == real_tp and bound["snapshot_sha256"] == real_snap
        # Negative regressions: tampered third_party_sha256, missing test, optimize=1, nonzero overlap, missing zero-assert file
        for bad_ov, match_pat in (
            ({"third_party_sha256": "0" * 64}, "does not match Gate 2 certified digests"),
            ({"pytest_test_names": real_tests[:-1], "pytest_tests_executed": len(real_tests) - 1}, "incomplete Gate 2 test suite"),
            ({"pytest_python_optimize": 1}, "optimize=0"),
            ({"mv962_uuid_overlaps": {**_mk_valid_g2()["mv962_uuid_overlaps"], "vault": 1}}, "nonzero mv962 split overlaps"),
            ({"zero_assert_guard_files": ["experiments/vision_bridge_bench/split_guard.py"]}, "zero_assert_guard_files missing"),
        ):
            g2p.write_text(json.dumps(_mk_valid_g2(**bad_ov)), encoding="utf-8")
            with pytest.raises(RuntimeError, match=match_pat):
                _verify_gate2_snapshot_binding(tdp)
        # Write a bad audit artifact with protected_overlap_count=1 and verify it fails closed
        ap = tdp / "results" / "yaw_twins_manifests" / "yaw_twins_v1_audit.json"
        ap.parent.mkdir(parents=True, exist_ok=True)
        bad_audit = {
            "schema": "vision_graft_bench.yaw_twins_v1_audit.v1",
            "mv962_file_sha256": "1c7b6a71c0f8e02087cb95001cac904f1f6b4ee678141ff379f86fc6d4050806",
            "total_unique_scenes": 436,
            "total_unique_uuids": 436,
            "global_realized_max_abs_lat_m": 0.0,
            "chunks": {
                fn: {
                    "pt_sha256": sha,
                    "dup_in_chunk": 0,
                    "dup_cross_chunk": 0,
                    "not_in_mv962_count": 0,
                    "protected_overlap_count": 1 if i == 0 else 0,
                    "missing_required_keys": 0,
                    "bad_events_count": 0,
                    "nonfinite_records": 0,
                }
                for i, (fn, sha) in enumerate(PINNED_STEP3_TWIN_SHA256.items())
            },
        }
        ap.write_text(json.dumps(bad_audit), encoding="utf-8")
        with pytest.raises(RuntimeError, match="protected_overlap_count=1"):
            _verify_yaw_twins_audit_artifact(tdp)

    # Verify Gate 2 pytest subprocess runs with sys.flags.optimize == 0 and run_gate2_cpu_invariants measures/enforces it
    import subprocess as _subproc_mod
    import sys as _sys_mod
    assert int(_sys_mod.flags.optimize) == 0, f"Gate 2 pytest must run with optimize=0, got {_sys_mod.flags.optimize}"
    g2_src = (repo_root / "scripts" / "run_gate2_cpu_invariants.py").read_text(encoding="utf-8")
    assert 'env.pop("PYTHONOPTIMIZE", None)' in g2_src
    assert '"pytest_python_optimize": measured_pytest_opt' in g2_src
    assert '"pytest_python_optimize": 0' not in g2_src
    # Negative regression: running the exact Gate 2 runner under `python -O` MUST fail closed immediately
    opt_check = _subproc_mod.run(
        [_sys_mod.executable, "-O", str(repo_root / "scripts" / "run_gate2_cpu_invariants.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert opt_check.returncode != 0 and "PYTHONOPTIMIZE" in (opt_check.stderr + opt_check.stdout)

    # Verify KickPulse OOD_HALFSINE full apply() path: zero pre/post, symmetric midpoint sin envelope, speed clamp, alt_sign
    kp = KickPulse.parse("t0=30,dur=12,dlat=1.5,alt_sign=1,shape=half_sine")
    pos_scene, neg_scene = None, None
    for i in range(100):
        cand = f"clipgt-test-scene-{i:04d}"
        sg = kp.sign_for_scene(cand)
        if sg > 0 and pos_scene is None:
            pos_scene = cand
        elif sg < 0 and neg_scene is None:
            neg_scene = cand
        if pos_scene and neg_scene:
            break
    assert pos_scene is not None and neg_scene is not None

    for sc, want_sgn in ((pos_scene, 1.0), (neg_scene, -1.0)):
        a0, k0, on0 = kp.apply(29, 0.2, 0.01, speed=10.0, scene_id=sc)
        assert (a0, k0, on0) == (0.2, 0.01, False)
        a_end, k_end, on_end = kp.apply(42, 0.2, 0.01, speed=10.0, scene_id=sc)
        assert (a_end, k_end, on_end) == (0.2, 0.01, False)
        dk_seq = []
        for idx in range(12):
            a_t, k_t, on_t = kp.apply(30 + idx, 0.2, 0.01, speed=10.0, scene_id=sc)
            assert on_t is True and a_t == pytest.approx(0.2)
            want_env = math.sin(math.pi * (idx + 0.5) / 12.0)
            want_dk = want_sgn * want_env * (1.5 / 100.0)
            assert (k_t - 0.01) == pytest.approx(want_dk, abs=1e-12)
            dk_seq.append(k_t - 0.01)
        # Symmetry and peak lateral accel (1.5 * sin(pi*5.5/12) == 1.4872 m/s^2)
        for idx in range(6):
            assert dk_seq[idx] == pytest.approx(dk_seq[11 - idx], abs=1e-12)
        assert abs(dk_seq[5]) * 100.0 == pytest.approx(1.5 * math.sin(math.pi * 5.5 / 12.0), abs=1e-9)
        # Speed clamp at 4.0 m/s for low-speed scenes
        _, k_low, on_low = kp.apply(35, 0.0, 0.0, speed=2.0, scene_id=sc)
        assert on_low is True and k_low == pytest.approx(want_sgn * math.sin(math.pi * 5.5 / 12.0) * (1.5 / 16.0), abs=1e-12)
    # Also verify `da` scales with half_sine envelope
    kp_da = KickPulse.parse("t0=10,dur=4,da=-2.0,shape=half_sine")
    a_mid, _, on_mid = kp_da.apply(11, 0.5, 0.0, speed=10.0)
    assert on_mid is True and a_mid == pytest.approx(0.5 + (-2.0) * math.sin(math.pi * 1.5 / 4.0), abs=1e-12)

    # Step 3B A1 arm parity: verifies --arm A1 emits L_swft + zero differential weights and refuses invalid arm
    a1_script = _build_step3_seeds_script(
        "BLOB",
        "0" * 64,
        PINNED_STEP3_TWIN_SHA256,
        seeds=[42, 1337],
        snapshot_shas={
            "code_sha256": "1" * 64,
            "manifests_sha256": "2" * 64,
            "snapshot_sha256": "3" * 64,
            "third_party_sha256": "4" * 64,
        },
        steps=4000,
        arm="A1",
    )
    assert "--loss-mode L_swft \\" in a1_script and "--loss-mode L_swft_v2" not in a1_script
    assert "--diff-act-weight 0.0 --diff-z-weight 0.0 --diff-mid-weight 0.0" in a1_script
    assert "--run-name step3b_A1_yawtwins_lswft_nodiff_s42_4k" in a1_script
    assert "--run-name step3b_A1_yawtwins_lswft_nodiff_s1337_4k" in a1_script
    with pytest.raises(ValueError, match="unsupported arm"):
        _build_step3_seeds_script(
            "BLOB",
            "0" * 64,
            PINNED_STEP3_TWIN_SHA256,
            seeds=[42],
            snapshot_shas={
                "code_sha256": "1" * 64,
                "manifests_sha256": "2" * 64,
                "snapshot_sha256": "3" * 64,
                "third_party_sha256": "4" * 64,
            },
            steps=4000,
            arm="BAD_ARM",
        )

    # Step 3B analyzer SHA parser regressions: reject s7 override, duplicate keys, unknown keys, missing seed
    from scripts.analyze_step3_dev60 import STEP2_A1_S7_CKPT_SHA256, _parse_a1_3seed_shas

    h42 = "a" * 64
    h1337 = "b" * 64
    parsed = _parse_a1_3seed_shas(f"s42={h42},s1337={h1337}")
    assert parsed == {"s7": STEP2_A1_S7_CKPT_SHA256, "s42": h42, "s1337": h1337}
    for bad_spec, pat in (
        (f"s7={'c'*64},s42={h42},s1337={h1337}", "only accepts s42 and s1337"),
        (f"s42={h42},s42={h1337},s1337={h1337}", "duplicate seed key"),
        (f"s9={h42},s1337={h1337}", "only accepts s42 and s1337"),
        (f"s42={h42}", "must specify both s42 and s1337"),
        (f"s42={h42},s1337={h42}", "three distinct checkpoint SHA-256"),
        (f"s42={STEP2_A1_S7_CKPT_SHA256},s1337={h1337}", "three distinct checkpoint SHA-256"),
    ):
        with pytest.raises(RuntimeError, match=pat):
            _parse_a1_3seed_shas(bad_spec)












