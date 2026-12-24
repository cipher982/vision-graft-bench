# Pre-Registration: Milestone 2.6 (Proper 10 Hz Dual-Phase Redesign, 3-Seed KickPulse Recovery, and Sealed val-147 Staging)

- **Date:** 2026-12-20
- **Repository:** `vision-graft-bench`
- **Status of prior locked experiments (preserved untouched in git):**
  - **Control A (`dev-60`, 3 seeds, `a41d2c3`):** `ModelView-962` (`0.5632 ± 0.0192`, offroad `2.33`) beat `raw962` (`0.4686 ± 0.0510`, offroad `7.67`) by `+0.0946` (`95% CI [+0.0138, +0.1805]`, `p = 0.0303`).
  - **Wave C PointPolicy Gate (`dev-60`, 3 seeds, `064b8b4`):** `cont_pp05` (`0.5830 ± 0.0282`, offroad `3.67`) vs `cont_pp0` (`0.5587 ± 0.0282`, offroad `2.00`) gained `+0.0244` (`95% CI [-0.0172, +0.0656]`, `p = 0.3046`), below the locked `+0.030` kill bar -> **`KILL_CLAIM2_DROP_POINTPOLICY`**. `PointPolicy` is permanently dropped; the locked recipe is plain 16k `L_swft` `ModelView-962`.
  - **Archived Milestone 2.5 5 Hz KickPulse (`dev-60`, `b2cbc5b`, `results/summary_kick_recovery_dev60.json`):** Graft live (`0.2605`) beat Graft same-scene replay (`0.0444`) by `+0.2161` (`p = 5.0e-5`, `13-0` McNemar) and Native live (`0.6177`) beat Native replay (`0.0605`) by `+0.5571` (`p = 1.0e-5`, `34-0` pass), but logged `INVALID_KICK_RECALIBRATE` and exposed two structural defects:
    1. **5 Hz vs 10 Hz cadence confound:** Graft ran `single_phase` (5 Hz vision/action updates with odd-tick hold, originally a FLOP shortcut), while Native `stock_torch_fp32` updated at 10 Hz (`sample_5hz_window_from_10hz`).
    2. **Two malformed secondary adjudication sub-gates:** (a) unweighted parametric mean of `1/v^2`-scaled curvature allowed a single `5.1 m/s` outlier (`clipgt-ce63741d-b3`, `-0.054 rad/m`, 25x highway weight) to push Native's own locked-48 curvature `p` to `0.0896` despite `41/42` moving scenes positive; (b) origin-only `hold <= 0.75 * peak` rejected `15/34` of Native's own `1.00` legal multi-lane parallel highway recoveries.
- **Protected splits (`val`, `vault`, `dev_sel`, `decision_v2`) remain strictly sealed throughout Phase A.**

---

## Redesign Principle: Proper 10 Hz Everywhere (Zero Shortcuts)

Both Native `Springbok.on_policy` and the trained `ray_xattn_6m` bridge expect a 9-slot feature buffer spaced at 5 Hz (`t, t-0.2s, ..., t-1.6s`). Native Springbok achieves true 10 Hz closed-loop control in AlpaSim via dual-phase interleaving (`sample_5hz_window_from_10hz`: phase 0 on even ticks `0, 2, 4, ...`, phase 1 on odd ticks `1, 3, 5, ...`).

In Milestone 2.6, every arm across the entire stack (`homotopy_driver.py`, `run_homotopy_alpasim.sh`, `eval_cube_alpasim.py`, `analyze_kick_recovery.py`, `analyze_m26_10hz_3seed.py`) defaults to and enforces **true 10 Hz (`cadence="dual_phase"`)**:
1. **Live Graft (`bridge_eval`, `ext_mode="matched"`):** `Streaming10HzTo5HzBuffer(cadence="dual_phase")` runs V-JEPA 2 + bridge + frozen `Springbok.on_policy` on **every 10 Hz tick** (zero odd-tick hold, zero retraining, zero training-distribution shift: each phase preserves exact 5 Hz frame spacing).
2. **Graft Nominal Dump & Exact 10 Hz Replay (`ext_mode="replay"`):** Nominal rollouts dump `ext_10hz_live` (`[n_ticks, 64, 1024]`, every tick). Replay reconstructs phase-exact windows via `sample_5hz_window_from_10hz(replay_ext[:t+1])`, proven bit-exact (`0.0` float32 maxdiff) against live `dual_phase` across warmup and steady state in Gate 2.
3. **10 Hz Deranged Donor Bank (`ext_mode="deranged"`):** Requires `dual_phase` (`ext_10hz_live` or explicitly tagged `cadence="dual_phase"`) donor sequences indexed at true 10 Hz (`sample_5hz_window_from_10hz`), failing closed if a legacy 5 Hz bank is passed.
4. **Native Live & Replay (`stock_torch_fp32`, `iface_time_replay`):** Explicitly tagged and validated as `cadence="dual_phase"`, running the exact same 10 Hz dual-phase windowing over `z_native_10hz` and sharing identical `code_sha256`, `manifests_sha256`, `openpilot_code_sha256`, `policy_pt_sha256`, `dtype="fp32"`, and `warmup="zero"` with all Graft arms.
5. **Fail-Closed Per-Tick 10 Hz Execution Proof:**
   - Every live matched `dual_phase` bridge dump (`kicked` AND `nominal`) records `ext_encode_calls` directly from `Streaming10HzTo5HzBuffer.encode_calls` and MUST equal `n_ticks` exactly.
   - Across moving post-warmup even/odd pairs (`2k >= 16` and `min(v[2k], v[2k+1]) > 0.3 m/s`), every `dual_phase` arm (Native live/replay AND Graft live/replay) MUST exhibit `odd_even_active_frac >= 0.50` (`max |action[2k+1, :2] - action[2k, :2]| > 1e-4`) on `>= 80%` of moving scenes AND arm mean `>= 0.50`.
   - Primary `"PASS"` adjudication (`is_registered_primary_exam`) is strictly bound to `cadence == "dual_phase"`; an explicitly selected `single_phase` run can emit at most `"LEGACY_SINGLE_PHASE_PASS"`.
6. **Component-Level Numerical Precision (Explicitly Registered & Recorded):**
   - Frozen `V-JEPA 2-ViT-L` (`CanonicalForeignEncoder`): **`fp16`** (`encoder_dtype="fp16"`, exact match to how the 962-clip PAI-AV training cache was extracted; output tokens cast to `fp32` before bridge input).
   - Trained `ray_xattn_6m` bridge + frozen `Springbok.on_policy`: **`fp32`** (`dtype="fp32"`).
   - Frozen Native `Springbok` ONNX vision + frozen `Springbok.on_policy`: **`fp32`** (`dtype="fp32"`, `encoder_dtype=""`).
   - All component precisions are recorded in `run_meta.json` and per-scene dumps and reconciled fail-closed across arms in `analyze_kick_recovery.py`.
7. **Remaining Architectural Difference (Explicit Scope):** Even at matched 10 Hz update cadence, Native Springbok's CNN consumes 2 frames spaced by `0.2 s`, whereas frozen V-JEPA 2 consumes 4 frames spaced by `0.2 s` (`0.6 s` temporal clip, tubelet stride 2). That is a real property of swapping in a frozen video foundation encoder, not a test-harness shortcut.

---

## Phase A: 10 Hz 3-Seed Nominal and KickPulse Suite (`dev-60`, `n=60`)

### Locked Checkpoints & Pinned Provenance Digests
- **Frozen policy (`model.swft_policy_torch.pt`):** `169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8`
- **Frozen Native ONNX & slices:** `833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432` / `9ef1c9ddf8eb143c05b91973a0f13dc157a24987640928d57ac5c870efa61d52`
- **Frozen V-JEPA 2 (`facebook/vjepa2-vitl-fpc16-256-ssv2`, rev `4aa02df83918538fc21cfaf576382fa20e489a80`):** `35aeab96e8513d9cc60ee08c1642dd121c86452c926ce3599b3317896a320396` (`encoder_dtype="fp16"`)
- **Pinned split & training manifests (`manifests_sha256 = 241a1d62eb48d1e77c08e91537d17f373fbf41293281765663ed5a595b3938f8`, verified pre-run and post-run with zero silent fallback):**
  - `manifests/nurec_splits_v1.json`: `5bab344f0438dfa4a8ac642741217e358600f64cda3278950a6cd69b0b62f8d6`
  - `manifests/nurec_curated_train_decision_v2.json`: `c8b071fff68bac248349699632ab6351f097258d89fff0cad794fc1b9e2d30ed`
  - `manifests/native_dev60_pass48_scenes.txt`: `77646e2ade40359f1d9aa169a057d06c17d31749a19d72e8753d6daa74f78d24` (canonical sorted SHA `c3c5057bee301c3eb838ea4947d5510c5950c4a1758cf08ef66991f646625316`, `n=48`)
  - `manifests/mv962_train_scenes.txt`: `1c7b6a71c0f8e02087cb95001cac904f1f6b4ee678141ff379f86fc6d4050806` (canonical sorted SHA `d0bdf152477a302a92a5abeee6cf92e1400787d13582baf6c71ff64e714b1a18`, `n=962`)
- **Locked 3-seed 16k `ModelView-962` (`L_swft`, 962 PAI-AV clips, zero 3DGS):**
  - `s7` (registered primary seed): `7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409`
  - `s42`: `6a820ab3f10eeaa4c530b21757d6996e7b52d25e4da79bf77405e8ff88021eae`
  - `s1337`: `e1068a7a02f6d330145b0ed1027ac3143ccc94b32eab6582286c7a0895efbcf5`
- **Locked KickPulse disturbance:** `HOMOTOPY_KICK_SPEC="t0=30,dur=8,dlat=1.5,alt_sign=1"` (unchanged from Milestone 2.5 for direct 5 Hz vs 10 Hz comparability).

### Locked 12-Arm Matrix (All `cadence="dual_phase"`, `rig_canon="modelview"`, `use_tele=0`, bridge+policy `fp32`, V-JEPA 2 `fp16`)
1. `m26_10hz_nom_native`: Native `stock_torch_fp32` nominal (`--dump-dir`, captures `z_native_10hz`)
2. `m26_10hz_kick_native_live`: Native `stock_torch_fp32` + KickPulse
3. `m26_10hz_kick_native_replay`: Native `iface_time_replay` + KickPulse (replaying `m26_10hz_nom_native`)
4–6. `m26_10hz_nom_mv962_{s7,s42,s1337}`: Graft `bridge_eval` matched nominal (`--dump-ext 1`, captures `ext_10hz_live`)
7–9. `m26_10hz_kick_mv962_{s7,s42,s1337}_live`: Graft `bridge_eval` matched + KickPulse
10–12. `m26_10hz_kick_mv962_{s7,s42,s1337}_replay`: Graft `bridge_eval` `ext_mode=replay` + KickPulse (each replaying its own exact 10 Hz nominal `ext_10hz_live`)

### Pre-Registered Adjudication Rules & Statistical Specification (1:1 Parity with `scripts/analyze_kick_recovery.py`)
Every paired parametric contrast (`score_boot`, `primary_counter_lat_accel_3s`, `post_kick_abs_lat_err_reduction_m`) uses `paired_bootstrap_ci` (`10,000` bootstrap resamples, `seed=42`) plus two-sided paired sign-flip permutation (`100,000` resamples, `seed=42`, `+1` Phipson-Smyth Monte Carlo floor).

Both **Native Sanity Gate** (`kick_native_live` vs `kick_native_replay`) and **Graft Closed-Loop Feedback Proof** (`kick_graft_live` vs `kick_graft_replay`, evaluated on primary `s7` and replicated on `s42` and `s1337`) MUST pass ALL of the following clauses on **BOTH** pooled `dev-60` (`n=60`) AND locked 48-scene Native nominal-pass (`n=48`):
1. **Marginal score gain:** `mean_diff >= +0.150` AND `p_signflip_perm < 0.01` (verdict precedence: `INVALID_KICK_RECALIBRATE` if Native Sanity fails; `PASS` / `SECONDARY_SEED_PASS` / `LEGACY_SINGLE_PHASE_PASS` if Native Sanity and all proof clauses pass; `FAIL_DOWNGRADE` if Native Sanity passes and marginal graft score gain `< +0.100` on either population; `BORDERLINE` otherwise).
2. **Primary counter-steering impulse:** Speed-invariant actuator-active `mean_counter_lat_accel_3s` over `[t0+1, t0+31)` with conservative one-sided `max(0, pre_mean)` bias subtraction: `mean_diff >= 0.05 m/s^2` AND `p_signflip_perm < 0.01` against **zero** AND against **same-scene replay**.
3. **Robust secondary realized-curvature gate:** Exact nonparametric **median + two-sided exact binomial sign test** (`_exact_sign_test`): `median_diff >= 1e-4 rad/m` AND exact binomial `p_sign < 0.01` against **zero** AND against **same-scene replay**. (Parametric mean `secondary_counter_curv_3s` is also logged alongside for transparency.)
4. **Post-kick cross-track lateral-error reduction:** Progress-invariant polyline cross-track error `mean_abs_lat_err_post_m` (replay minus live): `mean_diff > 0.0 m` AND `p_signflip_perm < 0.01`.
5. **Scene-level coupled score + counter-steering + stabilization gate (`coupled_score_gain`):**
   - Paired-swap permutation test (`_paired_swap_coupled_score`, `10,000`-draw bootstrap CI at `seed=0`, exact `2^k` enumeration whenever `<= 18` scenes have non-identical keep/swap values, and fixed-seed `seed=0` `100,000`-draw Phipson-Smyth Monte Carlo paired-swap permutation with `+1` floor above `18` active scenes): requires `mean_diff >= +0.150` AND `p_signflip_perm < 0.01`.
   - A scene earns positive score-gain credit ONLY if on that same scene the winning arm simultaneously achieved `ds > 0`, `lat >= 0.05 m/s^2`, `d_lat >= 0.05 m/s^2`, `curv >= 1e-4 rad/m`, `d_curv >= 1e-4 rad/m`, cross-track error reduction `d_lat_red >= 0.10 m`, AND `settled_stabilized == True`.
   - `settled_stabilized = settled_return_to_origin OR settled_parallel_lane`:
     - `settled_return_to_origin`: `peak_abs_post > 0`, `max(|lat_err[t0+40..70]|) <= 0.75 * peak_abs_post`, `|lat_err[t0+70] + 2.0 * v_end| <= 0.75 * peak_abs_post`.
     - `settled_parallel_lane` (kinematic parallel-lane tracking): `peak_abs_post > 0`, `max(|lat_err[t0+40..70]|) <= 1.15 * peak_abs_post`, `|lat_err[t0+70] + 2.0 * v_end| <= 1.15 * peak_abs_post`, `|v_end| <= 0.15 m/s` (`< 0.5 deg` heading drift at highway speed), `hold_span <= 0.60 m`, and `|lat_err[t0+70] - lat_err[t0+40]| <= 0.45 m`.
   - Original `strict_return_coupled_score_gain` (`d_lat_red >= 0.05 m`, `abs_lat_err_return_m >= 0.05 m`) is also computed and reported side-by-side.
6. **Response-latency censoring rule:** Report BOTH responder-only median (`median_latency_responders_ticks`, descriptive) AND **all-scene right-censored latency** (`median_censored_latency_ticks` and `mean_censored_latency_ticks`, with every non-responder in `[t0+1, t0+31)` explicitly right-censored at `31` ticks = `> 3.0 s`), so differing response rates never bias latency comparisons downward.

### Scoped Scientific Inference Rules (`scripts/analyze_m26_10hz_3seed.py`)
1. **3-Seed Matched-10 Hz Descriptive & Live-vs-Replay Measurement (Primary):**
   - Aggregates all 3 seeds (`s7`, `s42`, `s1337`) at matched 10 Hz (`dual_phase`) for: nominal score ratio vs Native, kicked score ratio vs Native, 3-seed live-vs-replay score CI/p, 3-seed counter-steering gain ratio vs Native (with paired CI), and 3-seed right-censored latency difference vs Native (with paired CI).
   - Descriptive 10 Hz regime classification (implemented explicitly in `analyze_m26_10hz_3seed.py`):
     - `CADENCE_MATCHED_10HZ_NOMINAL_VS_PERTURBATION_RECOVERY_GAP` if Native Sanity passes on all 3 seeds, 3-seed nominal ratio `>= 0.75`, and 3-seed kicked recovery ratio `< 0.65`.
     - `CADENCE_MATCHED_10HZ_STRONG_RECOVERY` if Native Sanity passes and 3-seed kicked recovery ratio `>= 0.65`.
   - Because Native and all 3 Graft seeds share identical 10 Hz update cadence, this measurement is free of the 5 Hz vs 10 Hz update-rate confound; it does NOT claim a 3-seed causal cadence contrast against 5 Hz.
2. **Authenticated Paired 5 Hz -> 10 Hz Cadence Contrasts (Strictly Scoped to Archived Checkpoints):**
   - **KickPulse (`s7` only, 1-seed paired checkpoint contrast):** Authenticated `m25_kick_mv962_s7_live` (`single_phase`) vs `m26_10hz_kick_mv962_s7_live` (`dual_phase`), reporting paired scene-bootstrap 95% CI and sign-flip `p` over `n=60` scenes. Explicitly scoped as a 1-seed (`s7`) checkpoint contrast, not a 3-seed causal cadence generalization.
   - **Nominal (`s7` and `s1337`, 2-seed authenticated archived contrast):** Authenticated `m25_nom_mv962_s7` and `vgb_mv962_s1337_16k_match` (`single_phase`) vs `m26_10hz_nom_mv962_{s7,s1337}` (`dual_phase`), reporting per-seed and 2-seed pooled paired 95% CI and sign-flip `p` over `n=60` scenes. Every archived shard is fail-closed authenticated on `mode`, `ext_mode`, `cadence`, `rig_canon`, `use_tele`, `ckpt_sha256`, `kick_spec`, and `results_summary_sha256`.

---

## Phase B Preview: Locked One-Shot Sealed `val-147` Final Exam (Executed Only After Phase A + Separate Gate 3)

After Phase A finishes:
1. Build an immutable 60-scene **10 Hz (`dual_phase`)** `ModelView` deranged donor bank directly from `m26_10hz_nom_mv962_s7` (`ext_10hz_live`, `n=60`, zero overlap with `val-147`) and record its `deranged_dir_sha256`.
2. Preregister and Gate-3 audit the locked one-shot 10 Hz `val-147` (`n=147`) matrix:
   - Native 10 Hz (`stock_torch_fp32`, `dual_phase`, `modelview`, `use_tele=0`)
   - 3-seed `ModelView-962` 10 Hz (`s42`, `s7`, `s1337` 16k, matched)
   - 3-seed `ModelView-962` 10 Hz (`s42`, `s7`, `s1337` 16k, 10 Hz `dev-60` deranged donor bank)
   - 3-seed `raw962` 10 Hz (`s42`, `s7`, `s1337` 16k, matched)
   - Plus 10 Hz `KickPulse` on `val-147` if Phase A clears the Native sanity gate cleanly, proving out-of-sample generalization of both nominal driving and perturbation recovery on untouched scenes.
