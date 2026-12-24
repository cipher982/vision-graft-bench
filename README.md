# Vision Graft Bench: Double-Frozen Vision Transplanting for Closed-Loop Driving

> **Authorship disclosure:** This repository, experiment suite, and technical writeup were executed and written by an AI research agent directed by David W. Rose. It is presented directly as an empirical engineering record: setup, raw evidence, statistical bounds, negative controls, unresolved gaps, and offline reproduction commands.

## Scope & Evidence Status (Read First)

- **Part 1 (Sealed `val-147`, `n = 147` scenes, 3 seeds):** One-shot sealed closed-loop benchmark testing **only the uncured Base graft** (`ModelView-962`), establishing `80.53%` nominal transfer alongside a `+21.05 pp` perturbation recovery deficit.
- **Part 2 (Mechanistic diagnosis, `dev-60` + `n = 38` kicked clips):** Controlled tests (`5 Hz -> 10 Hz`, Step 0A duration sweep `H_LAG`, 4-tick Delayed-Native, linear probing, and Jacobian analysis) localizing the deficit to a combination of response lag and early-onset readout misalignment.
- **Part 3 (Zero-simulator `Yaw-Twins` cure, `A1` attribution, and 6-variant kick battery):** Evaluated on the **`dev-60` (`n = 60`) development split** (the same 60-scene split used for diagnosis, checkpoint selection, and evaluation, though excluding selection seed `s7` gives `+0.2003`, `p = 0.00007`). **Sealed `vault-147` (`n = 147`) remains unopened and untouched**, so Part 3 is currently a multi-seed development-set result, not yet an independent sealed-exam confirmation.
- **Pre-registrations and audit trail:** All pre-registrations in [docs/prereg/](docs/prereg/) are self-dated in local git history (no external registry timestamp). Intermediate failed Gate 3 draft iterations were pruned from `HEAD` (kept in internal git history); final Gate 3 `PASS`, Gate 4 `PASS_WITH_CAVEATS`, and full cold-start 0-to-1 audits (`Opus`, `Astra`, `DeepSeek Max`) are archived verbatim in [docs/audits/](docs/audits/).

## First-Principles Setup & Glossary

- **Double-frozen vision grafting:** Replace 100% of the native vision encoder inside a frozen end-to-end driving policy (`OpenPilot 1.0 Springbok.on_policy`, PyTorch port) with a frozen general-purpose video backbone (`Meta V-JEPA 2-ViT-L`, zero LoRA, zero backbone fine-tuning) connected by a `3,852,960`-parameter (`3.85M`) ray-aware cross-attention temporal bridge (`ray_xattn_6m`). At evaluation (`alpha = 1.0`), `TripwireNativeProvider` replaces OpenPilot's native vision ONNX graph and throws an error if any code reads a native visual feature.
- **Closed-loop simulator and score (`NVIDIA AlpaSim`, 10 Hz `dual_phase`):** 20-second closed-loop 3DGS (`NuRec`) rollouts. Each rollout receives a continuous score in `[0, 1]` reflecting safe progress along the route; a rollout `passes` if it completes without off-road exit, at-fault collision, or lateral corridor departure.
- **Key evaluation conditions:**
  - `Native`: unmodified frozen `OpenPilot Springbok` using its own native vision encoder.
  - `Matched` vs `Deranged`: matched feeds live camera frames from the current scene; deranged feeds frames from a different driving scene (negative control proving visual grounding).
  - `KickPulse` (standard disturbance): deterministic steering-curvature command perturbation adding `1.5 m/s^2` lateral acceleration to the driving command for `8` ticks (`0.8 s`, starting at tick `t0 = 30`, alternating sign by scene hash). In closed-loop 3DGS, this produces both heading yaw (`~3.3 deg` at `0.8 s` on the 12-scene Step 0A subset) and physical lateral offset (`~0.30 m` at `0.8 s`).
  - `Live` vs `Blind Replay`: live runs the vision encoder on the perturbed closed-loop camera feed; blind replay injects the exact nominal (unkicked) visual features into the kicked rollout (isolating causal closed-loop visual feedback).
- **Metrics and statistical conventions:**
  - **Ratio to Native & Ratio Drop:** Ratio of paired scene-mean scores (`mean(Graft) / mean(Native)`). **Ratio drop** is reported positively as `Nominal % - Kicked %` (e.g., `+21.05 pp` means kicked transfer dropped `21.05` percentage points below nominal transfer). All CIs use `10,000`-resample paired scene bootstraps; p-values use paired sign-flip permutation tests.
  - **M26 telemetry (`0.25 m/s^2`, `31`-tick censor):** Signed counter-steering lateral acceleration over `[t0+1, t0+31)` (`3.0 s` post-onset) and onset latency in 10 Hz ticks (`0.1 s/tick`) until counter-steering exceeds `0.25 m/s^2`, with non-responders right-censored at `31` ticks. The **strict 14-clause M26 coupled proof** requires live-vs-replay superiority on score, coupled recovery, cross-track error reduction, counter-steering acceleration, and curvature across both all scenes and Native-nominal-pass scenes.
  - **Latent readout symbols (`z`, `dz`, `g`):** `z` is the `[9, 32, 512]` latent history fed into frozen `Springbok.on_policy`, `dz = z_kicked - z_nominal` is the perturbation shift on identical kicked frames, and `g = d(lat_accel)/dz` is the exact gradient of the frozen policy's steering output with respect to `z`.

## Summary of Empirical Findings

| Stage & Split | Contrast | Recomputed / Verified Measurement (95% CI, p-value) | Interpretation & Caveats |
|---|---|---|---|
| **Part 1: Sealed `val-147`** (`n=147`, 10 Hz, 3 seeds) | Base nominal transfer (`ModelView-962` vs Native `0.7998` & Deranged `0.1684`) | `0.6441` (`80.53%` Native `[73.99%, 87.05%]`); Matched - Deranged `+0.4757 [+0.4003, +0.5526]`, `p = 1.0e-5` | **Sealed pass.** Closed-loop nominal driving transfers through a double-frozen bridge. |
| **Part 1: Sealed `val-147`** (`n=147`, 10 Hz, 3 seeds) | View pipeline contrast (`ModelView-962` vs `raw962` `wide+tele` `0.5627`) | `+0.0814 [+0.0246, +0.1394]`, `p = 0.00618`; off-roads `26 vs 34`, at-fault collisions `33 vs 53` (of `441`) | **Sealed pipeline contrast.** Jointly varies view projection, camera count (`use_tele`), and checkpoints. |
| **Part 1: Sealed `val-147`** (`n=147`, 10 Hz, 3 seeds) | Base perturbation recovery (`KickPulse`: `0.8 s`, `1.5 m/s^2` curvature pulse) | `0.3856` (`59.48%` Native `[50.19%, 69.32%]`); Live - Replay `+0.2923` (`p = 1.0e-5`); **ratio drop `+21.05 pp [+10.60, +31.24]` (`0/10,000 <= 0`)**; counter-steer `49.9%` Native; onset lag `+4.09` ticks; strict M26 proof `0/3` | **Sealed deficit.** Live visual feedback exists, yet perturbation recovery lags nominal transfer across all 3 seeds. |
| **Part 2: Mechanism** (`dev-60` + `n=38` kicked clips) | Cadence, Step 0A duration sweep, 4-tick Delayed-Native, probes, and Jacobian analysis | `5 Hz -> 10 Hz` changed kick score by `+0.0065` (`p = 0.81`). Step 0A returned `H_LAG` (graft onset `5` vs Native `3` ticks across durations `4, 8, 16`). Delayed-Native (`+0.4 s`) drops `+19.48 pp [+2.59, +36.32]` but beats Base (`0.4968 vs 0.2526`, `p = 1.0e-4`). Bridge step response matches Native (`0.29 vs 0.29`). Ridge probes decode `R^2 = 0.50-0.56` early recovery from `z_pred`, while `cos(dz_pred, g)` drops to `-0.0004` (Native `+0.024`) and blind rank-1 Jacobian edits lift early response `2.4-4.0x` to `46.4%` Native. | **Supported mechanistic hypothesis.** Pure `0.4 s` lag explains roughly half the score collapse; early-onset readout misalignment explains the attenuated early response (first-order Taylor term captures `34%` of Native response, so nonlinear terms also contribute). |
| **Part 3: Zero-Sim Recovery** (`dev-60`, `n=60`, 10 Hz, 3 seeds) | Pure-yaw real-video `Yaw-Twins` (`436` real `PAI-AV` drives, `max_lat_m=0.0`) + `L_swft_v2` + paired differential loss (`A2`) vs Base | Nominal `0.5486 -> 0.5737` (`+0.0251 [-0.0272, +0.0809]`, `p = 0.379`; non-inferiority not formally tested). **Kick Live `0.2526 -> 0.4409` (`71.4%` Native, `+0.1884 [+0.0960, +0.2858]`, `p = 0.00015`; excl. selection seed `s7`: `+0.2003`, `p = 0.00007`).** Ratio drop `+34.58 pp -> +7.54 pp [-3.99, +19.50]`. Counter-steer `45.6% -> 72.9% [45.3%, 92.2%]` Native. Onset lag `+4.87t -> +1.46t [+0.40, +2.65]` (`3/3 <= +2.0t`). Strict M26 proof `0/3 -> 3/3`. | **Strong `dev-60` recovery gain.** Uses zero simulator rollouts in bridge training; competitive with smaller-budget simulator comparators (`B1 s7` `0.3401`, `Sim-DAgger s42` `0.3886`). Awaits sealed `vault-147` confirmation. |
| **Part 3B: Attribution** (`dev-60`, `n=60`, 10 Hz, 3 seeds) | `A1` (Yaw-Twins + base `L_swft`, zero diff loss) vs `A2` (Yaw-Twins + `L_swft_v2` + diff loss) | `A1` alone reaches `0.3967` (`+0.1442` vs Base, `p = 0.00047`, **~77% of closed-loop score gain**), nominal `0.5833`, `cos_g = +0.0215`, onset lag `+2.46t` (`0/3 <= +2.0t`). `A2 - A1` is `+0.0442 [-0.0051, +0.1007]` (`p = 0.101`, `3/3` seeds, `9-3` unique scenes, `15-4` scene-seed pairs) and `-1.00t` onset lag (`3/3` seeds). | **Partial attribution (bundled recipe).** Pure-yaw counterfactual data drives most of the score gain. `A2 - A1` bundles `L_swft_v2` with differential loss, misses the `+0.05` pre-registered superiority gate (`diff_loss_closed_loop_superiority_met: false`), and leaves differential loss optional for closed-loop score. |
| **Part 3C: Varied Kicks** (`dev-60`, `n=60`, 10 Hz) | 6 kick settings (mixed 3-seed / single-seed `s7`; see caveats) | On `s7` alone: `4/6` positive (`small -0.019`, `short -0.028`). Extending `small`, `short`, and `half_sine` to 3 seeds gives `half_sine +0.1860 (p=0.00006)`, `short +0.0698 (p=0.079)`, `small +0.0598 (p=0.104)`; `s7`-only `t69 +0.1691 (p=0.00069)`, `t47 +0.0878`, `large +0.0625`. | **Exploratory mixed-seed result.** Only `half_sine` and `t69` survive Holm correction; `t47`/`t69`/`large` remain single-seed, and the pre-registered 3-seed `>= 5/6` criterion (`ood_3seed_6cond_complete: false`) was not completed. |

## Visual Summary

### 1. Sealed `val-147` Baseline Diagnosis (Part 1)

![Sealed val-147 10 Hz closed-loop exam results](docs/figures/fig1_val147_10hz_main_results.png)

### 2. Offline Mechanistic Decomposition (Part 2)

![Offline mechanistic decomposition of the recovery deficit](docs/figures/fig3_mechanistic_subspace_decomposition.png)

*Estimator note for Figure 3 vs Table 3:* Figure 3 plots the Part 2 Native-sign responsive cohort (`scripts/analyze_mechanistic_probes.py`, 3-seed `2x` amplification `-0.163 m/s^2`, `cos = +0.0014`), whereas Table 3 reports the Part 3 physical-kick-sign speed-filtered cohort (`scripts/eval_offline_recovery_assay.py`, `2x` amplification `-0.185 m/s^2`, `cos = -0.0004`).

### 3. Zero-Simulator Recovery, `A1` Attribution, and Varied Kick Settings (`dev-60`, Part 3)

![Zero-simulator cure, A1 attribution, and varied kick settings on dev-60](docs/figures/fig6_dev60_zero_sim_cure_and_attribution.png)

### 4. Synchronized 10 Hz Recovery Telemetry on 3 Declared `dev-60` Scenes (Zero Raw Frames)

Compare pre-cure baseline telemetry ([fig4](docs/figures/fig4_dev60_synchronized_recovery_telemetry.png)) against the `A2`, `A1`, `B1`, and blind-replay trajectories ([fig7](docs/figures/fig7_dev60_cure_synchronized_telemetry.png)) on the exact same three declared `dev-60` scenes. In Scene 2, `A2` crosses the `0.25 m/s^2` counter-steering threshold at `0.6 s` inside the `0.0-0.8 s` kick window; Scene 1 shows a remaining hard-turn case where early negative steering dip persists even after training. Row 3 plots time-synchronized cross-track offset (whereas M26's summary metric uses progress-invariant distance to the nominal polyline).

![Synchronized 10 Hz cure telemetry on three declared dev-60 scenes](docs/figures/fig7_dev60_cure_synchronized_telemetry.png)

## Documentation & Audit Trail

- **[docs/REPORT.md](docs/REPORT.md):** Full technical report, reconciled tables, Step 0A `H_LAG` record, live-verified prior art (2024-2026 perception stitching, `Argus`, `TerraTransfer++`, `A Stitch in Time Saves Nine`, `ScaleDrive`, `FROST-Drive`, `VISTA`, `RoaD`, `Sobolev` / Jacobian matching), and explicit limitations.
- **[docs/prereg/](docs/prereg/):** Self-dated local pre-registrations and dated post-hoc amendments (original pre-registrations left unmodified).
- **[docs/audits/](docs/audits/):** Final Gate 3 `PASS`, Gate 4 `PASS_WITH_CAVEATS`, and full 0-to-1 cold-start audit reports (`Opus`, `Astra`, `DeepSeek Max`).
- **[docs/licenses_and_reproducibility.md](docs/licenses_and_reproducibility.md):** License boundaries for `OpenPilot Springbok` (MIT), `V-JEPA 2` (MIT), `PAI-AV` (NVIDIA gated; no raw frames distributed), and `AlpaSim`.

## Offline Verification (Bare NumPy Only, Zero Network)

The script below requires **only `numpy`** (no `torch`, no `cv2`, no SSH, no cloud access). It recomputes all **Tier 1** closed-loop scores, ratios, ratio drops, paired bootstrap 95% CIs, and permutation p-values directly from committed raw `results/alpasim_runs/*/results-summary.json` + `run_meta.json`, checks strict parity against published summaries, verifies the vendored OpenPilot digest (`0fb40682...`) and sealed `val-147` bundle hashes, and reports **Tier 2** archived telemetry (M26 counter-steering, censored latency, offline assays whose raw `.pt` dumps are excluded for size):

```bash
uv run --no-project --with numpy python scripts/reproduce_all_tables.py
```

To regenerate Figures 6 and 7 directly from committed JSONs (zero GPU, zero raw frames):

```bash
uv run --no-project --with matplotlib --with numpy python scripts/generate_cure_figures.py
```

## Repository Structure

- `experiments/vision_bridge_bench/`: Bridge model (`homotopy_bridge.py`), pure-yaw counterfactual generator (`yaw_twins.py`), training loop (`train_scaled_bridge.py`), `TripwireNativeProvider` and AlpaSim driver (`homotopy_driver.py`), fail-closed split guard (`split_guard.py`), and CPU invariant tests (`tests/test_homotopy_invariants.py`).
- `experiments/spatial_world_ft/ft_policy_torch.py`: Differentiable PyTorch port of `Springbok.on_policy`.
- `manifests/`: SHA-256 pinned split manifests (`nurec_splits_v1.json`, `nurec_curated_train_decision_v2.json`, `native_dev60_pass48_scenes.txt`, and `mv962_train_scenes.txt`).
- `results/`: Raw `results-summary.json` + `run_meta.json` per shard (`results/alpasim_runs/`), sealed `val-147` adjudication bundle (`results/m3_val147_10hz_adjudication/`), offline mechanistic probes and recovery assays, and unified JSON summaries.
- `scripts/`: Bare-NumPy offline verifier (`reproduce_all_tables.py`), unified Step 3/3B evaluator (`analyze_step3_dev60.py`), Gate 2 CPU invariant suite (`run_gate2_cpu_invariants.py`), offline recovery assay (`eval_offline_recovery_assay.py`), and figure generator (`generate_cure_figures.py`).
- `third_party/openpilot_compat/`: Exact vendored OpenPilot compatibility shims (`0fb40682...`).
- `LICENSE`: MIT license for original code and documentation in this repository.

*Public export note:* Site-specific cloud/cluster launcher scripts are omitted from this public repository, and local hostnames and filesystem paths inside archived logs and `run_meta.json` have been replaced with generic placeholders (`/data/...`, `<GPU_HOST>`, `<GCS_BUCKET>`) without altering any result JSON, score, or SHA-256 digest.
