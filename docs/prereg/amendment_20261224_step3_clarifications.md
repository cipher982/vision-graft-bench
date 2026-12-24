# Dated Amendment: Step 3 Clarifications and Unified M26 Telemetry Reconciliation

- **Date:** 2026-12-24
- **Original pre-registration (left unmodified):** `docs/prereg_20261223_step3_a2_3seed_and_ood_battery.md`
- **Trigger:** Cold-start three-model review on 2026-12-23 (`hatch claude opus`, `hatch_20261223T233711.384675243Z_b54e6263cc4771ef`; `hatch codex astra`, `hatch_20261223T233711.366913646Z_031a126e0ebdcafb`; `hatch opencode-go deepseek --reasoning-effort max`, `hatch_20261223T233712.445083848Z_1dbcb8030332497e`).

This dated amendment records four methodological and framing corrections identified by the external review before touching sealed `vault-147`:

## 1. Held-Out Kick Settings Terminology (Correcting "Unseen `half_sine`")

- `docs/prereg_20261223_step3_a2_3seed_and_ood_battery.md` referred to the six `dev-60` disturbance variants (including `shape=half_sine`) as "unseen OOD disturbances (never used in training)".
- **Correction:** `sample_random_yaw_twin_profile_10hz` in `experiments/vision_bridge_bench/yaw_twins.py` samples randomized onset times, durations (`4-16` ticks), magnitudes, and waveforms including `half_sine` during Yaw-Twin generation.
- **Accurate scientific claim:** Bridge training used **pure in-place 3D camera yaw rotation (`max_lat_m = 0.0`)** on real recorded `PAI-AV` video with zero simulator rollouts, whereas closed-loop evaluation applies **real physical vehicle lateral displacement and velocity** inside a 3DGS rendered world across varied held-out closed-loop kick settings (`t0=47`, `t0=69`, `dlat=0.75`, `dlat=2.0`, `dur=4`, `dur=12 half_sine`). All subsequent reports describe this battery as **varied held-out closed-loop kick settings**, not an unseen waveform.

## 2. Feedback Proof Parity (Reporting Both Strict M26 and Simple Score Rule)

- `docs/prereg_20261223_step3_a2_3seed_and_ood_battery.md` contrasted Base's `0/3` pass rate under the strict 14-clause M26 coupled visual feedback proof (`scripts/analyze_kick_recovery.py::_evaluate_registered_adjudication`, `graft_feedback_proof_pass`) with Step 3's score-only threshold (`live - replay > +0.20, p < 0.001`).
- **Correction:** Both models are now evaluated under **both** definitions through one committed script (`scripts/analyze_step3_dev60.py`):
  - **Strict 14-clause M26 coupled feedback proof (`graft_feedback_proof_pass`):** Base `0/3` (`coupled60 = +0.133, +0.111, +0.083`, none passing `>= 0.150` at `p < 0.01`) -> `A2` **`3/3`** (`coupled60 = +0.270, +0.321, +0.290`, all `14/14` clauses passing per seed, `42/42` total).
  - **Simple score-only feedback rule (`live - replay > +0.20, p < 0.001`):** Base `2/3` (`+0.222, +0.207, +0.194`) -> `A2` **`3/3`** (`+0.388, +0.445, +0.362`).

## 3. Unified M26 Onset Latency and Counter-Steering Definition

- Earlier uncommitted ad-hoc summaries (`results/summary_step2_A2_s7_dev60.json`, `results/summary_step2_A1_s7_dev60.json`) computed latency under a looser threshold (`60/60` responders, `5.05` ticks) that was not comparable to M26 Native (`48/60` responders, `10.97` ticks at the `0.25 m/s^2` pre-bias-subtracted threshold with non-responders censored at `31` ticks).
- **Correction:** `scripts/analyze_step3_dev60.py` recomputes all Step 2 (`A1`, `A2`, `B1`) and Step 3 (`A2` `s7`, `s42`, `s1337`) telemetry directly via `scripts/analyze_kick_recovery.py::_analyze_dump_pair` and `_compare_dump_arms`, placing Native, Base, and `A2` on the exact same `0.25 m/s^2` / `31`-tick censored latency and `[t0+1, t0+31)` counter-steering definitions.

## 4. Honest Status of Criterion 3 (6-Condition Held-Out Kick Battery) and Simulator Comparators

- **6-condition held-out kick battery:** Complete 6-condition evaluation on `s7` yielded `4/6` positive (`4/4` positive on all `>= 1.15 m/s` lane-threatening kicks `OOD_HALFSINE`, `OOD_T69`, `OOD_T47`, `OOD_LARGE`, cutting off-roads from `63` to `35`; statistical ties on the two tiny `0.60 m/s` nudges `OOD_SMALL` `-0.0186 p=0.66` and `OOD_SHORT` `-0.0278 p=0.61`), plus full 3-seed evaluation on `OOD_HALFSINE` (`3/3` seeds positive). Five Native reference runs (`t47, t69, small, large, short`) and `s42`/`s1337` on those five variants were not run during the initial Step 3 wave and are explicitly recorded as **not satisfied under the original pooled 3-seed `>= 5/6` wording** (exploratory single-seed 6-condition + 3-seed `half_sine`) unless explicitly completed prior to Step 4.
- **Claim scoping on comparators and loss attribution:**
  - Describe `A2` as **zero-simulator bridge training** (noting AlpaSim kicked trajectories were used for mechanistic diagnosis and offline screening).
  - Describe `A2` as **competitive with our simulator-trained comparators (`B1`, `Sim-DAgger`)**, not superior under a budget-matched simulator budget (`436` real Yaw-Twin clips vs `44-88` simulator clips).
  - Record that single-seed closed-loop `A2` vs `A1` (`+0.0484` kick, `p = 0.426`; `-0.0527` nom, `p = 0.176`) does not yet separate paired differential supervision from `Yaw-Twins` data augmentation alone in closed loop; a multi-seed `A1` (`s42`, `s1337`) `dev-60` control directly resolves attribution without touching `vault-147`.
  - Correct parameter count in all manuscripts from `"6M-parameter"` to `3,852,960` (`3.85M`) trainable bridge parameters, and cite Argus (`https://arxiv.org/abs/2611.37876`) in prior art.
