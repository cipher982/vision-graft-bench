# Pre-Registration: Step 3B Three-Seed `A1` (Yaw-Twins Data-Only) Attribution Control on `dev-60`

- **Date:** 2026-12-24
- **Target repo:** `.` (`main`, local-only)
- **Trigger:** Cold-start external reviews (`hatch claude opus` `hatch_20261223T233711.384675243Z_b54e6263cc4771ef` and `hatch codex astra` `hatch_20261223T233711.366913646Z_031a126e0ebdcafb`) flagged that on single seed `s7`, `A1` (pure-yaw Yaw-Twins data-only, base `L_swft`, zero differential loss) reached `kick = 0.3831` / `nom = 0.5777` vs `A2` `kick = 0.4315` (`+0.0484, p = 0.426`) / `nom = 0.5249` (`-0.0527, p = 0.176`), leaving open whether Paired Differential Response Loss (`A2`) adds real closed-loop recovery beyond Yaw-Twins augmentation alone (`A1`) across seeds.

## 1. Claim

Extending the Step 2 `A1` control (pure-yaw PAI-AV Yaw-Twins with base `L_swft` and `diff_act_weight = diff_z_weight = diff_mid_weight = 0.0`, zero simulator training data) across seeds `s42` and `s1337` (combining with committed `A1 s7`) cleanly resolves whether `A2`'s paired differential distillation + `L_swft_v2` outperforms data-only Yaw-Twins augmentation (`A1`) in 3-seed closed-loop 10 Hz `dev-60` recovery and offline Jacobian alignment.

## 2. Trivial & Isolating Baselines

- **Matched Base 3-seed graft (`s7`, `s42`, `s1337`):** `nom = 0.5486`, `kick_live = 0.2526`.
- **Matched `A2` 3-seed graft (`s7`, `s42`, `s1337`):** `nom = 0.5736`, `kick_live = 0.4410`, offline early `97.7%` Native (`amp2x > 0` `3/3`, `cos_g = +0.0383`).
- **`A1` 3-seed control (`s7` committed + `s42`, `s1337` trained identically):** exact Step 2 `A1` hyperparameters (`ray_xattn_6m`, `L_swft`, `4000` steps, `batch_size=48`, `lr=1.5e-4`, `twin_batch_frac=0.5`, `twin_active_oversample=0.75`, `diff_act=0.0`, `diff_z=0.0`, `diff_mid=0.0`), warm-started from matched 16k base checkpoints `s42` (`6a820ab3...`) and `s1337` (`e1068a7a...`).

## 3. Exact Split

- **Training (zero simulator data):** Identical to Step 3 `A2`: `mv962_train_scenes.txt` (`n=962`) + 5 SHA-pinned pure-yaw Yaw-Twins chunks `pai_yaw_twins_c0000..c0004.pt` (`436` unique moving drives, `0` protected overlaps).
- **Offline assay:** Unseen `mv_dagger44` + `val36_unseen20` + `val5_3dgs` via `scripts/eval_offline_recovery_assay.py`.
- **Closed-loop evaluation:** `dev-60` (`n=60`, 10 Hz `dual_phase`), `nom` and standard `KickPulse` (`t0=30,dur=8,dlat=1.5,alt_sign=1`) for `A1 s42` and `A1 s1337` (4 arms total).
- **Sealed exam reserve (UNTOUCHED):** `vault-147` (`n=147`) remains 100% untouched.

## 4. Decision / Attribution Rule

Compare pooled 3-seed `A2` vs pooled 3-seed `A1` on `dev-60` 10 Hz (`n=60` paired scenes, averaging seeds within scene):
- If `A2 - A1` kicked live score `> +0.05` with paired 95% CI excluding 0 (or `3/3` seeds positive) AND `A2` beats `A1` on offline `amp2x` / `cos_g` (`3/3` seeds): report that Paired Differential Response Distillation materially improves closed-loop recovery beyond Yaw-Twins augmentation alone.
- Otherwise (if `A1` matches or nearly matches `A2` in closed-loop recovery across 3 seeds): credit pure-yaw real-video counterfactual twins + frozen teacher supervision as the primary closed-loop driver, and report paired differential loss honestly as an offline Jacobian/extrapolation sharpener that is optional for closed-loop score. Keep the frozen `A2` checkpoints as the pre-registered `vault-147` model either way (no post-hoc swapping without a separate registration).

## 5. Check / Command

1. **Gate 2:** `uv run --project <USER_HOME>/git/g55/software/driving python scripts/run_gate2_cpu_invariants.py` (passes all tests with `sys.flags.optimize == 0` and zero asserts).
2. **Gate 3:** Cold-start cross-family QA audit (`hatch codex astra --reasoning-effort high`) over the Step 3B diff + Gate 2 JSON before launching Colab `A1` training.
3. **Colab training (never on `gpu-host`):**
   `python3 scripts/launch_step3_seeds_colab.py --arm A1 --twin-shas-json results/step2_yaw_twins_shas.json --seeds 42,1337 --job-name vgb_step3b_a1_s42_s1337 --gcs-out-prefix vision_graft_bench/step3b_a1_seeds_out --gpu G4,H100,A100,L4 --allow-slow-gpu --alloc-retries 36 --alloc-sleep-s 120`
   monitored with a live `hatch opencode-go deepseek --reasoning-effort max` sentinel.
4. **Offline assay + 4 `dev-60` arms (`nom` and standard `kick_live` for `A1 s42` and `A1 s1337` on `gpu-host`).**
