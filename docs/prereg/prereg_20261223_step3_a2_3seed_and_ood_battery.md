# Pre-Registration: Step 3 Three-Seed Zero-Simulator A2 Promotion and Unseen OOD Perturbation Battery

- **Date:** 2026-12-23
- **Target repo:** `.` (`main`, local-only)
- **Step 2 Adjudication Evidence (`results/step2_offline_assay_all5.json`, commit `7e70d55`):**
  - Among the registered Step 2 candidates (`A2`, `A2_lswft`), **`A2`** (`Yaw-Twins` + `L_swft_v2` + Paired Differential Response Loss `4.0/1.0/0.5`) is the sole candidate passing all 11/11 pre-registered offline screening gates (`mov_e_da = +0.240 [91.6% Native]`, `amp1.5 = +0.237`, `amp2x = +0.189` matching Native, `cos_g = +0.0372`, `val36_unseen20 lat_mae = 0.0804 [+0.0082 vs A0]`, `val36_all lat_mae = 0.0813 [+0.0049 vs A0]`).
  - `A2_lswft` isolated the mechanism (`mov_e_da = +0.265 [101.3% Native]`, `cos_g = +0.0490` at base `dt_r = 0.45`) but failed the nominal MAE cap (`u20_mae = 0.0976 [+0.0254 vs A0]`).
  - Single-seed `s7` closed-loop 10 Hz `dev-60` results committed prior to Step 3:
    - `A0` (`+4k` nominal continuation null control, `3beb2b8`): `kick = 0.2514` (`21/60` pass; `-0.0156` vs Base `s7` `0.2670`, `p = 0.69`).
    - `A1` (zero-sim `Yaw-Twins` data-only, base `L_swft`, `b29be4e`): `nom = 0.5777` (`40/60`), `kick = 0.3831` (`29/60`, `+0.1317` over `A0`, `p = 0.0113`).
    - `A2` (zero-sim headline fix, `030d7ef`, `f01c701`): `nom = 0.5249` (`37/60`), `kick_live = 0.4315` (`32/60`, `69.9%` Native, `+0.1801` over `A0`, `p = 0.0049`, `4.0`-tick median onset, `-2.4 pp` ratio drop), `kick_replay = 0.0434` (`8/60`, paired `live - replay = +0.3881`, `24-0` pass wins, `p = 1.19e-7`).

## 1. Claim

Promoting the sole Step 2 adjudicated winner **`A2`** (`ray_xattn_6m`, 3.85M trainable parameters, 100% frozen `V-JEPA 2-ViT-L` and 100% frozen `Springbok.on_policy`, zero simulator training data) across all three independent training seeds (`s7`, `s42`, `s1337`, each warm-started from its matched 16k base checkpoint) cures the closed-loop 10 Hz perturbation recovery deficit across seeds, establishes causal closed-loop visual feedback (`live` vs blind `replay`) on `3/3` seeds (up from `0/3` for Base), and generalizes to unseen out-of-distribution (OOD) disturbances (shifted onset times, smaller and larger amplitudes, shorter duration, and an unseen smooth `half_sine` waveform) on `dev-60`, qualifying for the locked one-shot sealed `vault-147` final exam (Step 4).

## 2. Trivial & Isolating Baselines

1. **Native Springbok 10 Hz (`stock_torch_fp32` + `iface_time_replay`):** `nom = 0.7269` (`48/60`), standard `kick_live = 0.6177` (`42/60`), `kick_replay = 0.0605` (`8/60`), plus Native reference runs on all 6 unseen OOD disturbances.
2. **Base 3-seed ModelView-962 graft (`s7`, `s42`, `s1337` 16k checkpoints):** `nom = 0.5486` (`75.5%` Native), standard `kick_live = 0.2526` (`40.9%` Native), `0/3` seeds passing `graft_feedback_proof_pass`, plus Base 3-seed reference runs on all 6 unseen OOD disturbances.
3. **Blind open-loop replay (`HOMOTOPY_EXT_MODE=replay`) per seed:** replaying each seed's own nominal `ext_10hz_live` trajectory during the standard KickPulse (`t0=30,dur=8,dlat=1.5,alt_sign=1`).
4. **Step 2 single-seed `s7` ablations & simulator comparators:** `A0` (`+4k` nominal continuation control), `A1` (data-only), `A2_lswft` (base `L_swft` + diff loss), `B1` (simulator-pair comparator), and Step 0B `Sim-DAgger` (`dagger88_s42`).

## 3. Exact Split & Unseen OOD Perturbation Battery

- **Training (strictly zero simulator data):** `mv962_train_scenes.txt` (`n=962`, `scenes_sha256 = d0bdf152477a302a92a5abeee6cf92e1400787d13582baf6c71ff64e714b1a18`) plus the 5 SHA-pinned pure-yaw `Yaw-Twins` chunks `pai_yaw_twins_c0000..c0004.pt` (`436` unique moving drives, `0` overlap with all 7 protected splits and `INTERNAL_VAL_5`, `0` simulator data, independently audited in `results/yaw_twins_manifests/yaw_twins_v1_audit.json` and fail-closed verified by `scripts/launch_step3_seeds_colab.py`).
- **Warm-start seed parity (exact match to Step 2 `A2` hyperparameters: `ray_xattn_6m`, `L_swft_v2`, `4000` steps, `batch_size=48`, `lr=1.5e-4`, `twin_batch_frac=0.5`, `twin_active_oversample=0.75`, `diff_act_weight=4.0`, `diff_z_weight=1.0`, `diff_mid_weight=0.5`):**
  - `s7` (already trained & evaluated in Step 2): warm-started from `mv962_s7_16k_final.pt` (`7290cda3...`) -> `step2_A2_yawtwins_v2_diff_s7_4k_final.pt` (`754bac25...`).
  - `s42` (trained in Step 3): warm-started from `mv962_s42_16k_final.pt` (`6a820ab3...`) -> `step3_A2_yawtwins_v2_diff_s42_4k_final.pt`.
  - `s1337` (trained in Step 3): warm-started from `mv962_s1337_16k_final.pt` (`e1068a7a...`) -> `step3_A2_yawtwins_v2_diff_s1337_4k_final.pt`.
- **Step 3 closed-loop evaluation split:** `dev-60` (`n=60` scenes = `dev_60_rem [40] U m0_20 [20]`), 10 Hz `dual_phase`, strictly disjoint from `dev_sel` (`20`), `decision_v2` (`345`), `val` (`147`), and sealed `vault-147` (`147`).
- **Unseen 6-condition OOD disturbance battery on `dev-60` (all 6 never used in training; `shape=half_sine` uses the Gate-2/3-audited snapshot containing `homotopy_driver.py` `half_sine` support):**
  1. `OOD_T47`: `t0=47,dur=8,dlat=1.5,alt_sign=1` (mid-clip shifted onset)
  2. `OOD_T69`: `t0=69,dur=8,dlat=1.5,alt_sign=1` (late-clip shifted onset)
  3. `OOD_SMALL`: `t0=30,dur=8,dlat=0.75,alt_sign=1` (half-amplitude gentle kick)
  4. `OOD_LARGE`: `t0=30,dur=8,dlat=2.0,alt_sign=1` (high-amplitude severe kick)
  5. `OOD_SHORT`: `t0=30,dur=4,dlat=1.5,alt_sign=1` (impulsive 0.4 s pulse)
  6. `OOD_HALFSINE`: `t0=30,dur=12,dlat=1.5,alt_sign=1,shape=half_sine` (unseen smooth sinusoidal 1.2 s pulse)
- **Sealed exam reserve (UNTOUCHED during Step 3):** `vault-147` (`n=147`).

## 4. Kill / Promotion Rule (to Step 4 Sealed `vault-147`)

Pooled 3-seed `A2` (`s7`, `s42`, `s1337`) on `dev-60` 10 Hz `dual_phase` advances to the one-shot sealed `vault-147` final exam if ALL hold:

1. **Nominal transfer preserved:** Pooled 3-seed nominal score `>= 0.53` (`>= 72.9%` of Native `0.7269`).
2. **Standard KickPulse recovery cured:**
   - Pooled 3-seed live score `>= 0.40` (`>= 65%` of Native `0.6177`).
   - Pooled 3-seed counter-steering lateral acceleration `>= 70%` of Native (`[t0+1, t0+31)`).
   - Pooled 3-seed censored onset latency excess `<= 2.0` ticks relative to Native.
   - Paired nominal-vs-kicked ratio drop `<= 15 pp`.
   - Causal visual feedback proof (`live - replay > +0.20`, sign-flip `p < 0.001`) holds on `3/3` seeds.
3. **Unseen OOD generalization:** Pooled 3-seed `A2` outperforms pooled 3-seed Base graft (`mean_score` difference `> 0`) on `>= 5/6` unseen OOD disturbance conditions.

**Kill / revision rule:** If pooled 3-seed `A2` satisfies the kick and OOD criteria but falls below `0.53` nominal (for example, if `L_swft_v2` systematically pulls nominal down by ~0.05 across all three seeds), STOP before touching sealed `vault-147` and report the exact trade-off honestly before pre-registering any follow-up nominal-anchor revision.

## 5. Check / Command

1. **Gate 2 (CPU invariants & zero-assert check):** `uv run --project <USER_HOME>/git/g55/software/driving python scripts/run_gate2_cpu_invariants.py` (must exit 0 with all AST test functions passing).
2. **Gate 3 (cold-start cross-family QA audit):** `hatch codex astra --reasoning-effort high` over committed Step 3 diff, Gate 2 JSON, and `scripts/launch_step3_seeds_colab.py` before launching Colab training.
3. **Colab 3-seed training (`s42`, `s1337`; never train kept checkpoints on `gpu-host`):**
   `python3 scripts/launch_step3_seeds_colab.py --twin-shas-json results/step2_yaw_twins_shas.json --seeds 42,1337 --job-name vgb_step3_a2_s42_s1337 --gcs-out-prefix vision_graft_bench/step3_a2_seeds_out --gpu G4,H100,A100,L4 --allow-slow-gpu --alloc-retries 36 --alloc-sleep-s 60`
   monitored with a live `hatch opencode-go deepseek --reasoning-effort max` sentinel.
4. **Offline recovery assay + Closed-loop `dev-60` 10 Hz (`nom`, `kick_live`, `kick_replay`, and 6-condition OOD battery):** evaluated on `gpu-host` GPU 0/1 using the Gate-2/3-locked snapshot (`code_sha256` pinned in `run_meta.json`).
