# Licenses and External Reproducibility

Checked live on 2026-12-22:

| Component | Source | License | Redistribution policy for this repo |
|---|---|---|---|
| `OpenPilot 1.0 Springbok` (`model.onnx`) | https://huggingface.co/commaai/openpilot_driving_models | MIT | Users download directly from Hugging Face (pinned SHA-256 `833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432`); extraction script converts `on_policy`, `off_policy`, and `point_policy` heads locally (`169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8`). |
| Vendored OpenPilot/AlpaSim driver modules (`third_party/openpilot_compat/`) | `commaai/openpilot` (`473eba53f280743d09c5bebc2d0613ea46883e02`) & `NVlabs/alpasim` | MIT & Apache-2.0 | Read-only snapshot vendored verbatim in `third_party/openpilot_compat/` with exact pinned combined SHA-256 `0fb40682c8a73d881aee96179d02ca835666013a244825c4f415734a6c9cb088`. |
| `V-JEPA 2` (`facebook/vjepa2-vitl-fpc16-256-ssv2`) | https://github.com/facebookresearch/vjepa2 | MIT | Users download directly via `transformers` / Hugging Face pinned to commit `4aa02df83918538fc21cfaf576382fa20e489a80` (weights SHA-256 `35aeab96e8513d9cc60ee08c1642dd121c86452c926ce3599b3317896a320396`). |
| `PhysicalAI-Autonomous-Vehicles` (`PAI-AV`) | https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles | NVIDIA Autonomous Vehicle Dataset License Agreement (gated click-through on HF) | Never redistribute raw clips, rendered frames, or extracted tensors publicly. Ship exact clip UUID manifests (`manifests/mv962_train_scenes.txt`) and deterministic extraction code so licensed users reproduce the identical 962-clip split. |
| `NVIDIA AlpaSim` + `NuRec` scenes | https://github.com/NVlabs/alpasim | Open simulator (Apache-2.0) + gated NVIDIA AV dataset license for NuRec scenes | Never redistribute NuRec `.usdz` scenes, rendered camera frames, or `rollout.asl` dumps. Ship exact split manifests (`manifests/nurec_splits_v1.json`), telemetry-only figures (`docs/figures/`), and committed raw `results-summary.json` / `run_meta.json` artifacts. |
| Bridge code, evaluation harness, and pre-registration | This repo | MIT ([LICENSE](../LICENSE)) | Publicly licensed under MIT; see root `LICENSE`. |

## Offline Table and Statistic Reproduction (Zero SSH, Zero GCS, Zero Gated Downloads)

Every headline number, bootstrap 95% confidence interval, permutation p-value, adversarial sensitivity bound, and provenance digest reported across all four headline tables (sealed `val-147`, `dev-60` Delayed-Native positive control, `dev-60` 3-seed Zero-Simulator Cure and `A1` attribution, and the `dev-60` 6-condition held-out kick battery) reproduces directly from committed raw JSON artifacts in `results/alpasim_runs/`, `results/m3_val147_10hz_adjudication/`, and `results/`:

```bash
uv run --no-project --with numpy python scripts/reproduce_all_tables.py
```

Figures 6 and 7 regenerate directly from committed JSONs (zero raw frames, zero GPU):

```bash
uv run --no-project --with matplotlib --with numpy python scripts/generate_cure_figures.py
```

Raw 10 Hz `.pt` feature dumps and NuRec camera frames are excluded due to size and NVIDIA dataset redistribution limits.
