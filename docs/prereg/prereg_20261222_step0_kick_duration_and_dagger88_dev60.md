# Pre-Registration: Step 0A (Kick-Duration Mechanistic Discriminator) and Step 0B (DAgger-88 Dev-60 Comparator)

- **Date:** 2026-12-22
- **Base repo commit:** `532a79ab1cb62b05a0f7ef2131f220450408f590`
- **Locked execution snapshot (read-only on `gpu-host`):** `/data/vision_graft_bench/code_c1delay4_8363898491d02600`
  - `code_sha256`: `b3c03490caa678c6c04b54a0f36fd2be632f1affccfd8dbaa8977f96c451de30`
  - `manifests_sha256`: `241a1d62eb48d1e77c08e91537d17f373fbf41293281765663ed5a595b3938f8`
  - `snapshot_sha256`: `8363898491d0260051ef3061f960d163d6ba8b0ed445c381cdf8ff3acdf75962`
  - `openpilot_code_sha256`: `0fb40682c8a73d881aee96179d02ca835666013a244825c4f415734a6c9cb088`
- **Zero code changes:** Executes existing Gate-2-verified (`16/16` tests) driver and runner strictly on non-sealed `dev-60` scenes.

## 1. Claim

### Step 0A: Kick-Duration Discriminator (`dur = 4, 8, 16` ticks = `0.4 s, 0.8 s, 1.6 s`)
Varying KickPulse duration across `dur in {4, 8, 16}` at fixed onset `t0=30`, lateral kick `dlat=1.5`, and alternating sign `alt_sign=1` separates two mechanistic explanations for why frozen `V-JEPA 2 -> OpenPilot` grafting suppresses early counter-steering (`0.2-0.8 s`) and then surges at `1.0-1.4 s`:

1. **Yaw-rate shortcut hypothesis (`H_shortcut`):** Training only on smooth nominal driving teaches a strong correlation between scene rotation (`yaw_rate * speed`) and steering command (`r = 0.984` on unkicked frames). While the lateral kick is actively rotating the vehicle, that learned yaw-rate shortcut fights the lane-offset visual cue and suppresses counter-steering until the kick ends.
   - **Pre-registered signature:** Graft counter-steering onset shifts with kick duration, tracking kick termination: `median_onset(dur=16) - median_onset(dur=4) >= +4 ticks (+0.4 s)`, and/or mean graft counter-steering during `[0.8 s, 1.6 s]` stays `< 35%` of Native under `dur=16` while already reaching `>= 50%` of Native under `dur=4` or `dur=8`, then surging after `t = 46` (`1.6 s`) once the long kick ends.
2. **Fixed visual/temporal lag hypothesis (`H_lag`):** The bridge has a fixed internal temporal delay (`~0.4-0.5 s` after kick onset) regardless of whether the kick ends early or keeps running.
   - **Pre-registered signature:** Graft counter-steering onset is duration-invariant (`|median_onset(dur=16) - median_onset(dur=4)| <= 2 ticks`) and wakes up around the same post-onset time (`~0.7-1.0 s`) under `dur=16` even while the kick is still active.

### Step 0B: Free Simulator-DAgger Comparator (`wild_mv962_6m_dagger88_s42_8k`)
Evaluates the already-trained Wave 3 checkpoint `gs://<GCS_BUCKET>/homotopy_20261218/wild_v3_out/wild_mv962_6m_dagger88_s42_8k_final.pt` (`sha256: 82bbc99fa366913dec8d9ccdacbcb3c9b83c7fa390a795629f9dd5f118d0cd9f`, trained with 88 kicked simulator rollouts mixed into training under `L_swft`) on full `dev-60` (`n=60`) at 10 Hz `dual_phase` (`nominal` and `kick_live`), providing an exact simulator-DAgger reference before training zero-simulator fixes.

## 2. Trivial Baseline

- **Step 0A:** Matched Native `Springbok` (`stock_torch_fp32`, 10 Hz `dual_phase`) on the exact same 12 scenes across `nominal`, `dur=4`, `dur=8`, and `dur=16`, plus matched nominal un-kicked trajectories for both Native and Graft (`s7`) to compute exact paired `(kicked - nominal)` signed counter-steering curves.
- **Step 0B:** Matched 10 Hz `dev-60` Native (`0.7269` nom / `0.6177` kick) and base `ModelView-962` (`s42` and 3-seed mean `0.5621` nom / `0.2526` kick) from committed `results/summary_m26_10hz_3seed_dev60.json`.

## 3. Exact Split

- **Step 0A:** 12 balanced moving responsive scenes from `dev-60` (6 with `+1` kick sign, 6 with `-1` kick sign; selected strictly from Native nominal-pass, Native onset `<= 6` ticks, Native `mean_counter_lat_accel_3s >= 0.30` on `dev-60`, zero graft-outcome selection):
  - `+1` sign: `clipgt-7750265d-c41f-42a3-8b49-ee128b71fa55`, `clipgt-8457182d-fe0e-48bb-9411-6638b358ee92`, `clipgt-87a3b6d4-fd0f-487f-b409-f8ef2fe53681`, `clipgt-901c2cff-f4a4-4f21-8ba2-f2f357be7bb8`, `clipgt-a45776a3-df71-4dc5-accb-8f06135329bb`, `clipgt-a95fd3b2-ae3e-4c4a-8e24-f543bb0e3db0`
  - `-1` sign: `clipgt-450d5c8d-ed6b-419e-a995-6e707a6fd83b`, `clipgt-69fc21e8-6faf-487b-806f-1d24654805ce`, `clipgt-8120803d-0cca-49c5-afc7-c87529d87ce7`, `clipgt-94877a4a-cbf1-4353-ae4a-f4453def52cc`, `clipgt-96eb4700-3f26-4629-86df-7e736935f51d`, `clipgt-98f88a4e-6b92-4f69-9ef8-58641f5c9e1f`
- **Step 0B:** Full `dev-60` (`dev_60_rem` 40 + `m0_20` 20 = 60 scenes).
- **Protected-split guarantee:** Zero overlap with `val` (147), `vault` (147), `dev_sel` (20), or `decision_v2` (345).

## 4. Kill / Decision Rule

- **Step 0A:** Diagnostic discriminator (no training). Classifies the mechanism as `H_shortcut`, `H_lag`, or `MIXED` (both present) to guide Step 2 architecture and loss weighting.
- **Step 0B:** Comparator screen. Records whether naive simulator-DAgger (`wild_mv962_6m_dagger88_s42_8k`) already closes the `dev-60` recovery gap (`kicked >= 0.45` and ratio drop `<= 10 pp`) or leaves a substantial gap without paired differential supervision.

## 5. Check / Command

- All runs execute on idle `gpu-host` GPU 1 (leaving GPU 0 strictly free for other sessions) via locked `/data/vision_graft_bench/code_c1delay4_8363898491d02600/experiments/vision_bridge_bench/run_homotopy_alpasim.sh` with `HOMOTOPY_CADENCE=dual_phase`, `HOMOTOPY_RIG_CANON=modelview`, `HOMOTOPY_USE_TELE=0`, `HOMOTOPY_DUMP_IMAGES=0`, pinned `HOMOTOPY_EXPECTED_{CODE,MANIFESTS,SNAPSHOT,OPENPILOT_CODE}_SHA256`, and verified checkpoint SHA-256 (`7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409` for Step 0A `s7`, `82bbc99fa366913dec8d9ccdacbcb3c9b83c7fa390a795629f9dd5f118d0cd9f` for Step 0B `dagger88_s42`).
- Step 0A outputs analyzed via `scripts/analyze_step0a_kick_duration.py` into `results/step0a_kick_duration_dev12.json`.
- Step 0B outputs aggregated via `scripts/aggregate_results.py` and `scripts/analyze_kick_recovery.py` into `results/summary_step0b_dagger88_dev60.json`.
