# Pre-Registration: Milestone 3 (Locked One-Shot Sealed `val-147` 10 Hz Final Exam)

- **Date:** 2026-12-21
- **Repository:** `vision-graft-bench`
- **Status:** Locked prior to any execution on sealed `val-147` (`n=147`). One-shot evaluation only: no hyperparameter tuning, no seed filtering, no threshold edits, and no peeking before all 18 arms finish.
- **Sealed splits remaining untouched after Milestone 3:** `vault` (`n=147`), `dev_sel` (`n=20`), `decision_v2` (`n=345`).

---

## Context from Completed `dev-60` Development Phase (Commits `a41d2c3`, `064b8b4`, `2e13a28`)

All design choices below are frozen strictly from `dev-60` (`n=60`):
1. **Control A (`dev-60`, 5 Hz, 3 seeds, `a41d2c3`):** `ModelView-962` (`0.5632 ± 0.0192`, offroad `2.33`) beat `raw962` (`0.4686 ± 0.0510`, offroad `7.67`) by `+0.0946` (`95% CI [+0.0138, +0.1805]`, `p = 0.0303`).
2. **Wave C PointPolicy Gate (`dev-60`, 5 Hz, 3 seeds, `064b8b4`):** `cont_pp05` (`0.5830`) vs `cont_pp0` (`0.5587`) gained `+0.0244` (`p = 0.3046`) < `+0.030` kill bar -> **`KILL_CLAIM2_DROP_POINTPOLICY`**. Plain 16k `L_swft` `ModelView-962` is locked.
3. **Milestone 2.6 Phase A (`dev-60`, true 10 Hz `dual_phase`, 12 arms, `2e13a28`):**
   - Native Sanity Gate **PASSED** cleanly (`native_sanity_all_seeds_pass = True`): Native 10 Hz Live (`0.6177`) vs Replay (`0.0605`) = `+0.5571` (`p = 1e-5`), coupled gain `+0.3718` (`p = 0.00026`, `23/60` scenes).
   - 3-seed Graft at matched 10 Hz achieved **`75.5%`** of Native nominal driving (`0.5486 ± 0.0502` vs `0.7269`, `95% CI [64.0%, 86.0%]`) and significant visual feedback over blind 10 Hz replay (`+0.2076`, `95% CI [+0.1305, +0.2928]`, `p = 1e-5`), YET dropped to **`40.9%`** of Native under `KickPulse` (`0.2526 ± 0.0157` vs `0.6177`, `95% CI [28.3%, 55.0%]`), with **`45.6%`** counter-steering gain (`0.1427` vs `0.3127 m/s^2`, `95% CI [4.7%, 73.8%]`) and **`+4.87` ticks (`+0.49 s`)** slower right-censored response onset (`p = 1e-5`; `9.0` vs `5.0` ticks responder median across all 3 seeds).
   - Paired `s7` 10 Hz (`0.2670`) vs archived 5 Hz (`0.2605`) kicked contrast = `+0.0065` (`95% CI [-0.0431, +0.0565]`, `p = 0.811`), ruling out the 5 Hz update-rate confound.
   - Pre-registered descriptive regime: **`CADENCE_MATCHED_10HZ_NOMINAL_VS_PERTURBATION_RECOVERY_GAP`**.

---

## Locked Population, Immutable Donor Bank, & Pinned Digests

- **Sealed exam split:** `val` (`n = 147` scenes), canonical sorted SHA-256 `a49188bd82abce1ce3dc4df59b928f44b1247cbfd991f4412ca1aa28627c9b19` (`0` overlap with `mv962` training `d0bdf152...`, `dev-60`, `vault`, `dev_sel`, `decision_v2`).
- **Pinned split & training manifests (`manifests_sha256 = 241a1d62eb48d1e77c08e91537d17f373fbf41293281765663ed5a595b3938f8`).**
- **Immutable 60-scene 10 Hz (`dual_phase`) `ModelView` deranged donor bank:**
  - Path on `gpu-host`: `/data/alpasim/vision_graft_bench/banks/mv_dev60_10hz_ext_bank` (read-only `a-w`, built strictly from `m26_10hz_nom_mv962_s7` `dev-60` `ext_10hz_live`, `0` overlap with `val-147`, every clip `197–199` ticks).
  - Pinned `deranged_dir_sha256`: `8aeb004ba4c315a98d311ebe3b7cdf6da7543b9a7628a9572c3ca9375fd9de59` (enforced pre-run via `HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256`, post-run in `run_homotopy_alpasim.sh`, and offline in `scripts/analyze_m3_val147_10hz.py`).
  - **Zero frame repetition / donor overrun contract:** Sealed `dual_phase` deranged runs enforce `len >= 190` ticks per donor at load, deterministically chain a second distinct disjoint donor (`select_disjoint_donor_stream(..., min_len=210)`) whenever primary donor `d1` is shorter than `210` ticks so 20 s clip boundaries never freeze/repeat frames, and immediately raise `RuntimeError("DERANGED DONOR OVERRUN")` if any tick ever reaches `len(stream)`.
- **Frozen weights (component precision explicitly registered: V-JEPA 2 `fp16`, bridge + Springbok policy `fp32`, Native ONNX `fp32`):**
  - `model.swft_policy_torch.pt`: `169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8`
  - `model.onnx` / `slices.json`: `833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432` / `9ef1c9ddf8eb143c05b91973a0f13dc157a24987640928d57ac5c870efa61d52`
  - `V-JEPA 2-ViT-L` (`facebook/vjepa2-vitl-fpc16-256-ssv2`, rev `4aa02df83918538fc21cfaf576382fa20e489a80`, `encoder_dtype="fp16"`): `35aeab96e8513d9cc60ee08c1642dd121c86452c926ce3599b3317896a320396`
- **Locked 3-seed 16k `ModelView-962` (`L_swft`, `rig_canon="modelview"`, `use_tele=0`):**
  - `s7` (primary): `homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt` (`7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409`)
  - `s42`: `homotopy_20261218/wild_v2_out/wild_mv962_6m_lswft_s42_16k_final.pt` (`6a820ab3f10eeaa4c530b21757d6996e7b52d25e4da79bf77405e8ff88021eae`)
  - `s1337`: `vision_graft_bench/wave_a_out/vgb_mv962_6m_lswft_s1337_16k_final.pt` (`e1068a7a02f6d330145b0ed1027ac3143ccc94b32eab6582286c7a0895efbcf5`)
- **Locked 3-seed 16k `raw962` (`L_swft`, `rig_canon="none"`, `use_tele=1`):**
  - `s7`: `vision_graft_bench/wave_b_out/vgb_raw962_6m_lswft_s7_16k_final.pt` (`e7814e001523d3f06a4649471ef883bcb7670ce6f2011890c48221fa73f687ff`)
  - `s42`: `vision_graft_bench/wave_b_out/vgb_raw962_6m_lswft_s42_16k_final.pt` (`c0d0b0c49661095c3385d0495c2b3dd06631f572225410c6bd38d091c25f94d2`)
  - `s1337`: `vision_graft_bench/wave_b_out/vgb_raw962_6m_lswft_s1337_16k_final.pt` (`6a22d456865c70839ce433ea80f5a362dc724de0f2626e74a4c2c6af865f2401`)
- **Locked KickPulse disturbance:** `t0=30,dur=8,dlat=1.5,alt_sign=1` (unchanged from `dev-60`).

---

## Locked 18-Arm `val-147` Matrix (`scripts/run_m3_val147_10hz.sh`, All `cadence="dual_phase"`, `dtype="fp32"`, `warmup="zero"`)

### Block A — Nominal Driving, 10 Hz Visual Grounding, and Control A (10 arms)
1. `m3_10hz_val_nom_native`: Native `stock_torch_fp32`, `rig_canon=modelview`, `use_tele=0`, `--dump-dir .../m3_10hz_val_nom_native`
2–4. `m3_10hz_val_nom_mv962_{s7,s42,s1337}`: `ModelView-962` `bridge_eval`, `ext_mode=matched`, `rig_canon=modelview`, `use_tele=0`, `--dump-ext 1`, `--dump-dir .../m3_10hz_val_nom_mv962_{seed}`
5–7. `m3_10hz_val_der_mv962_{s7,s42,s1337}`: `ModelView-962` `bridge_eval`, `ext_mode=deranged`, `rig_canon=modelview`, `use_tele=0`, `--dump-dir .../m3_10hz_val_der_mv962_{seed}`, `--deranged-dir /data/alpasim/vision_graft_bench/banks/mv_dev60_10hz_ext_bank`, `--expected-deranged-dir-sha256 8aeb004ba4c315a98d311ebe3b7cdf6da7543b9a7628a9572c3ca9375fd9de59`
8–10. `m3_10hz_val_nom_raw962_{s7,s42,s1337}`: `raw962` `bridge_eval`, `ext_mode=matched`, `rig_canon=none`, `use_tele=1`, `--dump-dir .../m3_10hz_val_nom_raw962_{seed}`

Every single one of the 18 arms records per-tick telemetry dumps (`dump_dir_sha256` bound to `run_meta.json`), enforces fail-closed non-advancing `drive()` rejection during sealed execution, and passes offline 10 Hz coverage verification (`drive_calls == n_ticks`, `duplicate_frame_drive_calls == 0`, strict 100 ms ± 1 ms timestamps, `ext_encode_calls == n_ticks` for matched arms, tele camera sync for `raw962`, and strict UUID-disjoint donor audit for `deranged` arms). Sealed `val` launches are bound strictly to these 18 registered arm names, canonical `g0`/`g1` shard assignments, canonical registered GCS and digest-addressed gpu-host checkpoint paths, and canonical dump/replay/deranged directories.

- **Sealed artifact retention & transient raw-frame log policy:** Every completed sealed shard freezes all host-owned (`drose`) sealed outputs strictly read-only (`chmod 0444`, failing closed on any chmod error) BEFORE atomically publishing `run_meta.json`: `run_meta.json.pending` -> `run_meta.json`, `driver.log`, `alpasim_wizard.log`, `.sealed_exam`, and all 147 per-tick `.pt` telemetry dumps under `/data/alpasim/vision_graft_bench/dumps/<arm>/` (published atomically read-only via `chmod 0444` + `os.link`). Container-written (`root`-owned) `sim/aggregate/results-summary.json` (cryptographically sealed via `results_summary_sha256` inside read-only `run_meta.json`) and per-scene `sim/rollouts/*/*/metrics.parquet` are retained permanently untouched. Transient AlpaSim `rollout.asl` raw rendered-frame logs (`~60–96 MB` per scene, `~200 GB` across 18 arms × 147 scenes, exceeding `gpu-host:/scratch`'s `108 GiB` free space and containing gated NuRec rendered camera frames barred from redistribution per `docs/licenses_and_reproducibility.md`) are pruned strictly AFTER `results-summary.json`, `run_meta.json.pending`, and all per-tick `.pt` dumps pass post-run SHA-256 verification and host-owned sealed outputs are frozen read-only, and strictly BEFORE atomic publication of `run_meta.json` (failing closed on any deletion error or leftover file), restricted exclusively to `$OUT/sim/rollouts/*/*/rollout.asl`.

### Block B — Cadence-Matched 10 Hz Perturbation Recovery (`KickPulse`, 8 arms)
11. `m3_10hz_val_kick_native_live`: Native `stock_torch_fp32`, `KickPulse`, `--dump-dir .../m3_10hz_val_kick_native_live`
12. `m3_10hz_val_kick_native_replay`: Native `iface_time_replay`, `KickPulse`, `--replay-dir .../m3_10hz_val_nom_native`, `--dump-dir .../m3_10hz_val_kick_native_replay`
13–15. `m3_10hz_val_kick_mv962_{s7,s42,s1337}_live`: `ModelView-962` `bridge_eval`, `ext_mode=matched`, `KickPulse`, `--dump-dir .../m3_10hz_val_kick_mv962_{seed}_live`
16–18. `m3_10hz_val_kick_mv962_{s7,s42,s1337}_replay`: `ModelView-962` `bridge_eval`, `ext_mode=replay`, `KickPulse`, `--replay-dir .../m3_10hz_val_nom_mv962_{seed}`, `--dump-dir .../m3_10hz_val_kick_mv962_{seed}_replay`

---

## Pre-Registered Claims, Kill Rules, & Statistical Standard (`scripts/analyze_m3_val147_10hz.py`)

Every unconstrained paired additive contrast uses `paired_bootstrap_ci` (`10,000` bootstrap resamples, `seed=42`) plus two-sided paired sign-flip permutation (`100,000` resamples, `seed=42`, `+1` Phipson-Smyth floor). Every ratio of means uses `_paired_ratio_bootstrap_ci` (`10,000` paired scene resamples, `seed=42`), and paired ratio drop uses `_paired_ratio_diff_bootstrap_ci` (`10,000` paired scene resamples, `seed=42`). Coupled score+counter-steering+stabilization endpoints (`coupled_score_gain` and `strict_return_coupled_score_gain` inside `analyze_kick_recovery.py`) use `_paired_swap_coupled_score` (`10,000` bootstrap resamples, `seed=0`, and exact `2^k` enumeration whenever `<= 18` scenes have non-identical keep/swap values, else `100,000`-draw paired arm-swap Monte Carlo permutation at `seed=0` with `+1` Phipson-Smyth floor, recomputing steering and stabilization eligibility under every paired arm swap, matching `docs/prereg_20261220_kick_and_pp_isolation.md`). Nonparametric curvature sign tests use exact two-sided binomial `_exact_sign_test`. Every arm across Block A and Block B must share identical Gate-2-approved `code_sha256`, `manifests_sha256`, `snapshot_sha256`, `openpilot_code_sha256`, `policy_pt_sha256`, `cadence="dual_phase"`, `dtype="fp32"`, and `warmup="zero"`.

- **Locked output bundle:** Published strictly via one atomic directory transaction (`results/m3_val147_10hz_adjudication/{summary_m3_val147_10hz.json, summary_m3_val147_10hz_kick_{s7,s42,s1337}.json, bundle_sha256.json}`) ONLY after all 18 arms finish, all 3 seeds pass reconciliation, and no conflicting prior sealed bundle exists. Standalone CLI access to `val` via `scripts/aggregate_results.py` or `scripts/analyze_kick_recovery.py` is refused.

### Claim 1 — Double-Frozen 10 Hz Vision Transplantation & Live Visual Grounding (`n=147`, 3 seeds)
- **Primary metric:** 3-seed scene-mean `ModelView-962` 10 Hz matched minus 3-seed scene-mean `ModelView-962` 10 Hz deranged (`paired_bootstrap_ci`), plus 3-seed `ModelView-962` / Native 10 Hz nominal ratio (`_paired_ratio_bootstrap_ci`).
- **Pass rule (`CLAIM1_PASS`):** 3-seed matched - deranged `>= +0.250` AND `p_signflip_perm < 0.001` AND 3-seed matched mean `>= 0.450` AND ratio vs Native `>= 0.60`. Otherwise `CLAIM1_FAIL`.

### Claim 2 — Camera Canonicalization (`ModelView-962` vs `raw962`, Control A at 10 Hz, `n=147`, 3 seeds)
- **Primary metric:** 3-seed scene-mean `ModelView-962` 10 Hz matched minus 3-seed scene-mean `raw962` 10 Hz matched (`paired_bootstrap_ci`), reporting offroad and at-fault collision counts side-by-side without blanket safety claims.
- **Pass / Kill rule:** `CLAIM2_PASS` if 3-seed mean diff `>= +0.050` AND `p_signflip_perm < 0.05`; otherwise **`KILL_CLAIM2_CAMERA_CANON`** (downgrade camera canonicalization to `dev-60`-only / inconclusive on `val-147`).

### Claim 3 — Cadence-Matched 10 Hz Perturbation Recovery & Nominal-vs-Recovery Gap (`n=147`, 3 seeds)
- Runs exact fail-closed `analyze_kick_recovery_cli` in-process for all 3 seeds (`--expected-split val --allow-final-exam-split val --expected-cadence dual_phase`).
- **Primary population:** Unconditional `val-147` (`n=147`). **Conditioned population:** Exact realized `m3_10hz_val_nom_native` (`stock_torch_fp32`) passed scenes on `val-147` (verified strictly identical across all 3 seeds and derived directly from authenticated `nom_native` boolean pass flags).
- **Pre-registered endpoints (unconditional `n=147` and realized Native nominal-pass subset):**
  1. Native Sanity Gate (`native_sanity_all_seeds_pass`).
  2. 3-seed Graft Live vs Replay score gain (`paired_bootstrap_ci`), counter-steering lateral accel (`mean_counter_lat_accel_3s`), nonparametric curvature sign test, cross-track error reduction, and per-seed coupled score+steer+stabilize verdicts.
  3. 3-seed nominal ratio vs Native (`_paired_ratio_bootstrap_ci`), 3-seed kicked recovery ratio vs Native (`_paired_ratio_bootstrap_ci`), and **paired ratio drop** `nom_ratio - kick_ratio` via paired scene-level bootstrap (`10,000` resamples, `seed=42`, two-sided `ci95_lo` / `ci95_hi` and `boot_frac_le_zero`).
  4. 3-seed counter-steering gain ratio vs Native (`_paired_ratio_bootstrap_ci`) and 3-seed right-censored response latency difference vs Native (non-responders right-censored at `31` ticks = `> 3.0 s`, `paired_bootstrap_ci`).
- **Pre-registered descriptive 10 Hz regime rule:**
  - `NATIVE_SANITY_FAILED_INVALID_EXAM` if `not native_sanity_all_seeds_pass`.
  - `CADENCE_MATCHED_10HZ_NOMINAL_VS_PERTURBATION_RECOVERY_GAP` if `nom_ratio >= 0.75` and `kick_ratio < 0.65` AND `nom_ratio_minus_kick_ratio_boot.ci95_lo > 0.0`.
  - `CADENCE_MATCHED_10HZ_GAP_UNCONFIRMED_CI` if `nom_ratio >= 0.75` and `kick_ratio < 0.65` but `nom_ratio_minus_kick_ratio_boot.ci95_lo <= 0.0` (or `None`).
  - `CADENCE_MATCHED_10HZ_STRONG_RECOVERY` if `kick_ratio >= 0.65`.
  - `CADENCE_MATCHED_10HZ_LOW_NOMINAL_AND_RECOVERY` otherwise.
