# Pre-Registration: 4-Tick (0.4 s) Delayed-Native Positive Control on `dev-60`

- **Date:** 2026-12-22
- **Repository:** `vision-graft-bench`
- **Split:** `dev-60` (`n=60` scenes = `dev_60_rem` 40 + `m0_20` 20). **Zero touch** to sealed `val`, `vault`, `dev_sel`, or `decision_v2`.
- **Cadence & Mode:** True 10 Hz (`dual_phase`), `stock_torch_fp32`, `HOMOTOPY_NATIVE_DELAY_TICKS=4` (exact causal `0.4 s` delay on Native `Springbok` visual features `z_nat` for every tick `t >= 4`, holding frame `0` with zero left-padding on ticks `0..3`), `dtype=fp32`, `warmup=zero`.
- **Locked KickPulse:** `t0=30,dur=8,dlat=1.5,alt_sign=1` (identical to Milestone 2.6 `dev-60` and Milestone 3 `val-147`).

## Scientific Question & Decision Rule

On `dev-60` (`+4.87` ticks) and sealed `val-147` (`+4.09` ticks; responder median `10.0` vs `5.0` ticks), double-frozen grafting preserves high nominal driving (`75.5%` / `80.5%` of Native) while dropping sharply under `KickPulse` (`40.9%` / `59.5%` of Native; `-21.0 pp` paired ratio drop on `val-147`). Offline Phase A2 probes on unseen trajectories showed the bridge has no temporal sluggishness (`S_latent(m=1)=0.82-0.83`, step response matching Native, nominal slope `0.90-1.09`) and instead suffers early-onset (`0.2-0.8 s`) subspace misalignment at the frozen policy's newest-frame readout.

This two-arm closed-loop positive control (`c1_10hz_dev60_nom_native_delay4` and `c1_10hz_dev60_kick_native_delay4`) directly tests whether a **pure uniform causal 0.4 s visual delay** applied to Native `Springbok` reproduces the graft's nominal-vs-perturbation dissociation:
1. **Nominal ratio:** `mean_score(nom_native_delay4) / mean_score(m26_10hz_nom_native)` (reference: Graft 3-seed mean `75.5%` on `dev-60`).
2. **Kicked recovery ratio:** `mean_score(kick_native_delay4) / mean_score(m26_10hz_kick_native_live)` (reference: Graft 3-seed mean `40.9%` on `dev-60`).
3. **Paired ratio drop:** `nom_ratio - kick_ratio` via `10,000`-draw paired scene bootstrap (`seed=42`).
4. **Interpretation rule:**
   - **Pure-delay dissociation:** If Delayed-Native retains `>= 70%` of Native nominal score AND drops by `>= 15 pp` (`CI95_lo > 0`) under KickPulse, a pure `0.4 s` response delay is causally sufficient to create a large nominal-vs-perturbation gap in closed-loop driving.
   - **Uniform-delay collapse:** If Delayed-Native collapses nominal driving below `60%` of Native (far below Graft's `75.5%`), pure uniform visual delay does NOT match the graft's regime, directly corroborating the offline Phase A2 finding that the graft's deficit is disturbance-onset-specific rather than uniform pipeline latency.
   - **Delay-tolerant Native:** If Delayed-Native retains `>= 65%` kicked recovery ratio, `0.4 s` delay alone is insufficient to explain the graft's `40.9%` kicked collapse.
