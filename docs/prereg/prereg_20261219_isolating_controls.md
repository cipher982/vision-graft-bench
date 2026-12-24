# Gate 1 Pre-Registration: Isolating Controls for Closed-Loop Frozen-Policy Vision Grafting

- **Date (UTC):** 2026-12-19
- **Standalone Repo:** `~/git/vision-graft-bench` (extracted cleanly from `cipher982/g55@41011cd554cd14597f12f8e5baa46d149f4cdc03`; `<INTERNAL_REPO>` is untouched)
- **Locked Commit SHA:** `64896dbcc150736da7b34716be2ba9a8fc48012f`
- **Code Fingerprint (`experiments/**/*.py,*.sh`):** `ed2fa220338b2464dcedfca8e5ef2430af6bbd422e6f600a5c03bd26a509d418`

---

## 1. Claim

We test two specific causal claims for transplanting a 100% frozen foreign video encoder (`facebook/vjepa2-vitl-fpc16-256-ssv2`, `304M`, zero native vision weights at inference under `TripwireNativeProvider`) into 100% frozen `OpenPilot 1.0 Springbok.on_policy` via a `3.85M`-parameter `ray_xattn_6m` bridge trained strictly on `962` real `PAI-AV` driving clips (zero simulator training data):

- **Claim 1 (Camera-Geometry Isolation, Control A):** Classical pinhole camera-rig canonicalization (`ModelView`, deriving virtual `58.7 deg` wide + `31.4 deg` narrow views from the single front wide camera, `use_tele=False`) produces a genuine, multi-seed closed-loop driving improvement over raw dual-camera `wide+tele` (`120 deg` + physical `30 deg`, `use_tele=True`) when trained on the **exact same 962 `PAI-AV` clips** (`train_scenes_sha256 = d0bdf152477a302a92a5abeee6cf92e1400787d13582baf6c71ff64e714b1a18`), identical `16,000` steps, identical `batch_size=48`, `lr=3e-4`, `L_swft` loss, and `ray_xattn_6m` architecture across 3 independent seeds (`s42`, `s7`, `s1337`).
  - *Explicit scope caveat:* Both arms retain the identical nominal 2-view positional ray-coordinate tensor stored in the cached `vjepa2_wt_4x8_4f` chunks (`canonical_encoders.py`); this tests the exact `ModelView` single-camera pinhole front-end against raw dual-camera f-theta pixels on identical scenes.
- **Claim 2 (Frozen Sibling-Head Supervision Isolation, Control B):** Adding frozen `Springbok.point_policy` geometric supervision (`lane_lines`, `road_edges`, `ego_center`, `pose`, `road_transform`; `point_policy_weight=0.50`, discarded at inference) for `+8,000` warm-start continuation steps (`lr=1.5e-4`) from `wild_mv962_6m_lswft_s42_16k_final.pt` (`sha256 = 6a820ab3f10eeaa4c530b21757d6996e7b52d25e4da79bf77405e8ff88021eae`) beats an exact matched `+8,000`-step continuation with `point_policy_weight=0.0` (`lr=1.5e-4`, `seed=42`, identical init checkpoint and code SHA).

*Out of scope for this batch (strictly excluded):* Wave 3 `dagger88` / `pp_dagger88` simulator-data checkpoints (excluded to keep the pure zero-3DGS-training claim clean).

---

## 2. Trivial and Isolating Baselines

Every closed-loop arm is evaluated against:
1. **Native `Springbok` (`stock_onnx`, 10 Hz):** `0.7268` mean score on `dev-60` (`41/60` full, `48/60` pass), upper reference ceiling of the frozen policy.
2. **Exact same-checkpoint deranged video (`ext_mode=deranged`):** feeds mismatched-scene `V-JEPA 2` features from `mv_deranged_bank` (`ModelView`) or `deranged_ext_bank_4x8` (raw `wide+tele`) through the identical checkpoint, causal floor proving live visual control.
3. **Control A (`vgb_raw962_6m_lswft_s{42,7,1337}_16k`):** raw `wide+tele` bridge on the exact 962 `PAI-AV` UUIDs (`train_scenes_sha256 = d0bdf152...`).
4. **Control B1 (`vgb_mv962_cont_pp0_s42_8k`):** exact `+8,000`-step continuation (`lr=1.5e-4`, `point_policy_weight=0.0`) from `6a820ab3...`.

---

## 3. Exact Splits and Split Hygiene

- **Training split (all arms):** Exact 962 `PAI-AV` clips in `manifests/mv962_train_scenes.txt` (`canonical_sha256 = d0bdf152477a302a92a5abeee6cf92e1400787d13582baf6c71ff64e714b1a18`), verified `0` UUID overlap with all 7 protected splits (`m0_20`, `dev_60_rem`, `dev_sel`, `decision_v2`, `val`, `vault`, `val_247`) and `INTERNAL_VAL_5`.
- **Development / isolating-control eval split:** `dev-60` = disjoint union of `dev_60_rem` (`dev_clean[67:107]`, `40` scenes) and `m0_20` (`20` scenes), `1` rollout per scene, evaluated strictly on `_final.pt` checkpoints (never open-loop `best.pt`).
- **Protected exam splits (`dev_sel`, `decision_v2`, `val`, `vault`):** Remain strictly untouched during Milestones 1 and 2 (`run_homotopy_alpasim.sh` fails closed on all four). A separate, one-shot Milestone 3 pre-registration will unlock **one** protected split (`val`, 147 scenes, or a pre-registered deterministic slice if compute-bounded, decided before touching it) ONCE for the single winning 3-seed configuration + native + deranged + raw-962.

---

## 4. Kill Rules

1. **Seed-2 replication check (`s7`):** If already-trained `wild_mv962_6m_lswft_s7_16k` (`sha256 = 7290cda3...`) collapses near raw `S1200` (`< 0.50` on `dev-60`) or fails deranged separation, pause and diagnose seed variance before claiming `ModelView` stability.
2. **Claim 1 (Camera geometry) kill rule:** If 3-seed mean `ModelView-962` (`s42`, `s7`, `s1337`) on `dev-60` does **not** exceed 3-seed mean `raw962` (`s42`, `s7`, `s1337`) by at least **`+0.050`** mean score (roughly `> 2.3x` historical seed std `0.021`), **kill the camera-geometry claim** and downgrade to an existence/benchmark framing.
3. **Claim 2 (`PointPolicy` distillation) kill rule:** If `vgb_mv962_cont_pp05_s42_8k` does **not** beat `vgb_mv962_cont_pp0_s42_8k` by at least **`+0.030`** mean score on `dev-60` (and positive full-score win margin), **kill the `PointPolicy` distillation claim** and keep the simpler 16k `ModelView-962` recipe (`s42`, `s7`, `s1337`) as the sole final candidate. (If it clears `+0.030`, run matched `+8k` `pp05` continuations on `s7` and `s1337` before Milestone 3 so all 3 seeds match.)
4. **Milestone 3 exam downgrade rule:** On the one-shot untouched protected split, if the winning 3-seed graft falls back to raw-camera level (`<= 0.48` mean score or `< 65%` of native score), report honestly as a diagnostic/negative generalization result.

---

## 5. Exact Commands and Checks

1. **Gate 2 CPU invariants (must exit 0 before compute):**
   ```bash
   uv run --project <DRIVING_ENV> python ~/git/vision-graft-bench/scripts/run_gate2_cpu_invariants.py
   ```
2. **Score already-trained Seed 2 (`s7`, `sha256=7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409`) on `gpu-host`:**
   ```bash
   uv run --project <DRIVING_ENV> python ~/git/vision-graft-bench/scripts/eval_cube_alpasim.py \
     --run-prefix vgb_mv962_s7_16k_match --split dev_60 --mode bridge_eval \
     --rig-canon modelview --use-tele 0 --ext-mode matched \
     --gcs-ckpt homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt \
     --expected-ckpt-sha256 7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409
   uv run --project <DRIVING_ENV> python ~/git/vision-graft-bench/scripts/eval_cube_alpasim.py \
     --run-prefix vgb_mv962_s7_16k_der --split dev_60 --mode bridge_eval \
     --rig-canon modelview --use-tele 0 --ext-mode deranged \
     --gcs-ckpt homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt \
     --expected-ckpt-sha256 7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409
   ```
3. **Colab Wave A (`Control B1 pp0` + `Control B2 pp05` + `ModelView-962 Seed 3 s1337`):**
   ```bash
   python3 ~/git/vision-graft-bench/scripts/launch_colab_wave.py --wave wave_a
   ```
4. **Colab Wave B (`Control A raw962` 3 seeds `s42`, `s7`, `s1337` on exact 962 UUIDs):**
   ```bash
   python3 ~/git/vision-graft-bench/scripts/launch_colab_wave.py --wave wave_b
   ```
5. **Score Wave A & Wave B `_final.pt` checkpoints on `gpu-host` (`dev_60`, plus same-ckpt deranged for `raw962 s42` and winning `cont` arm) and aggregate raw `results-summary.json` via `scripts/aggregate_results.py`.**
