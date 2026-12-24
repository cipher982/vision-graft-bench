# Pre-Registration: Step 2 Zero-Simulator Pure-Yaw-Twins + Paired Differential Response Distillation

- **Date:** 2026-12-22
- **Target repo:** `.` (`main`, local-only)
- **Step 1 Teacher Gate evidence & disclosure:** `results/step1_yaw_twin_teacher_gate.json` (`n=16` moving real PAI-AV clips, zero simulator):
  - Pure 3D yaw (`±3.5 deg`, `lat = 0 m`, `real = 1.000`): frozen Native `Springbok` ONNX emits `+0.388 m/s^2` early (`0.2-0.8 s`, 94% positive) and `+0.622 m/s^2` hold (`1.0-1.6 s`), while base 3-seed graft reproduces the exact early suppression deficit (`+0.103 m/s^2`, `26.5%` of Native, rising to `49.6%` during hold).
  - Road-plane lateral shear (`+0.6 m`) visually sheared parked cars and inverted Native's early ramp (`-0.101 m/s^2`), locking Step 2 strictly to **pure 3D yaw (`max_lat_m = 0.0`)**.
  - **Split disclosure (caught by Gate 3 audit `hatch_20261222T224217`):** Because `chunk_0000` sorted alphabetically, those 16 diagnostic clips came from the `val36` slice of `chunk_0000` (`0` overlap with `mv962` training, `0` gradient/training exposure, `0` overlap with `mv_dagger44`, `dev-60`, `val`, or `vault-147`). Accordingly, offline nominal MAE gating in Step 2 is evaluated on the **20 completely untouched `val36_unseen20` clips** and `val5_3dgs` alongside full `val36`, while closed-loop promotion uses completely disjoint `dev-60` and one-shot sealed `vault-147`.

## 1. Claim

Fine-tuning a double-frozen `ModelView-962` bridge (`ray_xattn_6m`, `3,852,960` trainable parameters, 100% frozen `V-JEPA 2-ViT-L` and 100% frozen `Springbok.on_policy`) on **zero-simulator pure-rotation Yaw-Twins** generated from a strict subset of the existing 962 real PAI-AV training clips (zero simulator rollouts, zero extra real scenes) with **Paired Differential Response Distillation** (`L_swft_v2` + paired counterfactual steering/latent/intermediate differential loss) cures the early perturbation recovery deficit and eliminates the `2x` amplification sign inversion without degrading nominal driving.

## 2. Trivial & Isolating Baselines

All 5 single-seed ablation arms warm-start from the exact same `s7` 16k checkpoint (`7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409`) and run matched compute (`4,000` steps, `batch_size = 48` total bridge forwards/step, `lr = 1.5e-4`, cosine decay, `seed = 7`):

1. **`A0` (Nominal continuation control):** `L_swft` on nominal `mv962` only (`0` twins, `0` diff loss).
2. **`A1` (Yaw-Twins data-only control):** Pure-yaw PAI-AV Yaw-Twins (`twin_batch_frac = 0.5`, `active_oversample = 0.75`) with standard `L_swft` ONLY (`diff_act_weight = 0, diff_z_weight = 0, diff_mid_weight = 0`). Isolates data diversity from paired differential supervision.
3. **`A2` (Headline zero-simulator fix):** Pure-yaw PAI-AV Yaw-Twins (`twin_batch_frac = 0.5`, `active_oversample = 0.75`) + `L_swft_v2` (newest-frame weighting + sharp `beta=0.1` action loss + `l_dt_cos`/`l_dt_mag`) + Paired Differential Response Loss (`diff_act_weight = 4.0`, `diff_z_weight = 1.0`, `diff_mid_weight = 0.5`).
4. **`A2_lswft` (Loss-mode isolation):** Same Yaw-Twins + Paired Differential Response Loss (`4.0 / 1.0 / 0.5`) on base `L_swft` instead of `L_swft_v2`, isolating the paired differential loss from `L_swft_v2`.
5. **`B1` (Simulator-DAgger paired comparator):** Paired simulator kicked/unkicked trajectories (`mv_dagger44_kicked` vs `mv_dagger44_kick2`, sliced `t < 42`) + `L_swft_v2` + Paired Differential Response Loss (`4.0 / 1.0 / 0.5`). Evaluated strictly in closed-loop on `dev-60` (never scored on its own `mv_dagger44` training clips).

## 3. Exact Split

- **Training:** `mv962_train_scenes.txt` (`n=962` PAI-AV clips, canonical `scenes_sha256 = d0bdf152477a302a92a5abeee6cf92e1400787d13582baf6c71ff64e714b1a18`), plus paired pure-yaw Yaw-Twins extracted strictly from clips in `mv962_train_scenes.txt` across chunks `0000..0004` (`max_yaw_deg = 5.0`, `max_lat_m = 0.0`, `min_speed_mps = 3.0`, `2` randomized multi-event perturbations per clip). Zero overlap with all 7 protected splits (`m0_20`, `dev_60_rem`, `dev_sel`, `decision_v2`, `val`, `vault`, `val_247`) and `INTERNAL_VAL_5`.
- **Offline screening split (unseen for `A0`, `A1`, `A2`, `A2_lswft`):** 44 unseen AlpaSim kicked/unkicked scenes (`mv_dagger44_kicked` vs `mv_dagger44_kick2`, scored on both all-44 with true applied kick sign and moving subset) plus nominal `val36_unseen20` (strictly excluding the 16 Step 1 clips), full `val36`, and `val5_3dgs` (`pai_mv_val_bundle.pt`), all evaluated with exact `0..T5-1` zero-padded warmup parity matching training validation.
- **Closed-loop dev & OOD promotion split (Step 3):** `dev-60` (`n=60`, 10 Hz `dual_phase`) + unseen OOD disturbances (shifted onset `t0`, magnitudes, durations, `half_sine` waveform).
- **Sealed final exam reserve (UNTOUCHED until Step 4):** `vault-147` (`n=147`).

## 4. Kill / Promotion Rule

### Offline Screening Bar (Step 2 single-seed `s7` on unseen `mv_dagger44` + `val36`)
All ratios and screening gates are computed strictly against the contemporaneous Native denominator measured inside `scripts/eval_offline_recovery_assay.py` (`results/mechanistic_probes/offline_recovery_assay_baselines.json`: Native moving early `1.0x = +0.262 -> 1.5x = +0.261 -> 2.0x = +0.189 m/s^2`, vs base `s7/s42/s1337` `1.0x = +0.026/+0.051/+0.027 -> 1.5x = -0.082/-0.039/-0.061 -> 2.0x = -0.220/-0.162/-0.173 m/s^2`). A zero-simulator arm (`A2` or `A2_lswft`) advances to 3-seed training + closed-loop `dev-60` if ALL hold (adjudicated explicitly by `adjudicate_step2_screening` in `scripts/eval_offline_recovery_assay.py`):
1. `eval_regime == "UNSEEN_EVAL"` (strictly excludes simulator-trained `B1`/DAgger arms).
2. Early (`0.2-0.8 s`) signed counter-steering on unseen `mv_dagger44` moving scenes (`n=38`) increases from base `10-19%` (`+0.026 to +0.051 m/s^2`) to **`>= 60%` of contemporaneous Native** (`>= +0.157 m/s^2`) and strictly beats both `A0` and `A1`.
3. Perturbation amplification eliminates the base graft's sign inversion (`amp2x > +0.10 m/s^2` and `amp1.5x >= 0.90 * 1.0x > 0.0`), while Jacobian alignment `cos(dz_pred, g)` flips strongly positive (`>= +0.010`, vs base `-0.0014 to +0.0012`).
4. BOTH untouched `val36_unseen20` (`n=20`, strictly excluding the 16 Step 1 clips) AND full `val36` (`n=36`) nominal `lat_mae` degrade by **`<= 0.015 m/s^2`** relative to `A0`.

**Kill / fallback rule:** If neither `A2` nor `A2_lswft` reaches `>= 50%` of Native early counter-steering on unseen `mv_dagger44`, inspect Jacobian cosine `cos(dz_pred, g)` and run a targeted diagnostic with the fixed velocity-preserving `ResidualDynamicsBridge` (`res_dyn_6m`) before concluding an architecture wall.

### Closed-Loop Promotion Bar (Step 3 3-seed winner on `dev-60` 10 Hz `dual_phase`)
1. Nominal driving score `>= 0.53` (preserving nominal transfer).
2. Standard KickPulse live score `>= 0.40` (`>= 65%` of Native), counter-steering `>= 70%` of Native, excess onset delay `<= 2` ticks, and paired nominal-vs-kicked ratio drop `<= 15 pp`.
3. Outperforms base 3-seed graft on `>= 5/6` unseen OOD disturbances.

## 5. Check / Command

1. **Gate 2:** `uv run --project <USER_HOME>/git/g55/software/driving python scripts/run_gate2_cpu_invariants.py` (must pass `17/17` tests with zero `assert` statements in guard/analysis files).
2. **Gate 3:** Cold-start cross-family QA audit (`hatch codex astra --reasoning-effort high`) over committed diff, Gate 2 JSON, Yaw-Twin chunk manifests/SHAs, and `scripts/launch_step2_colab.py` before launching Colab training.
3. **Training (Colab via `<colab-launcher>`, never on `gpu-host`):** `python3 scripts/launch_step2_colab.py --twin-shas-json results/step2_yaw_twins_shas.json --sim-pair-shas-json results/step2_sim_pair_shas.json --arms A0,A1,A2,A2_lswft,B1` (or split across two parallel Colab GPUs via `--arms A0,A1,A2` + `--arms A2_lswft,B1` with disjoint `--gcs-out-prefix` paths).
4. **Offline screen:** `scripts/eval_offline_recovery_assay.py` comparing base `s7`, `A0`, `A1`, `A2`, `A2_lswft` on unseen `mv_dagger44` + `val36` + `val5_3dgs`.
