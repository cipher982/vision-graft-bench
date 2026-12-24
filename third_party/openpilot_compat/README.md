# Vendored OpenPilot / AlpaSim Compatibility Modules (Read-Only Snapshot)

This directory vendors the exact read-only copies of the four external OpenPilot/AlpaSim interface modules loaded during the sealed Milestone 3 `val-147` 10 Hz exam (`openpilot_code_sha256 = 0fb40682c8a73d881aee96179d02ca835666013a244825c4f415734a6c9cb088`).

## Included Files & Upstream Licenses

- `openpilot_model/op011.py`: Derived from `github.com/commaai/openpilot` (`release-chestnut` commit `473eba53f280743d09c5bebc2d0613ea46883e02`), **MIT License**.
- `openpilot_driver/views.py`: Camera f-theta to OpenPilot `ModelView` warp following `NVlabs/alpasim` (`e2e_challenge/sample_submission_vavam/vavam_challenge/rectification.py`), **Apache-2.0 License** (Copyright (c) 2025-2026 NVIDIA Corporation).
- `openpilot_driver/driver.py`: AlpaSim gRPC driver shell following `NVlabs/alpasim`'s VAVAM sample driver structure, **Apache-2.0 License**.
- `openpilot_driver/policy.py`: OpenPilot ONNX runtime wrapper and action integrator (`action_step`, `action_in_rig`, `OpenpilotState`, `OrtBackend`), **MIT / Apache-2.0 compatible**.

## Cryptographic Verification

Verify that these four vendored files match the exact `openpilot_code_sha256` recorded in all 36 sealed `val-147` `run_meta.json` shards:

```bash
python3 - <<'PY'
import hashlib, pathlib
root = pathlib.Path("third_party/openpilot_compat")
h = hashlib.sha256()
for label in ("openpilot_driver/driver.py", "openpilot_driver/policy.py", "openpilot_driver/views.py", "openpilot_model/op011.py"):
    h.update(label.encode("utf-8"))
    h.update((root / label).read_bytes())
assert h.hexdigest() == "0fb40682c8a73d881aee96179d02ca835666013a244825c4f415734a6c9cb088"
print("OK:", h.hexdigest())
PY
```

To run standalone without an external checkout, add `third_party/openpilot_compat` and `third_party/openpilot_compat/openpilot_model` to `PYTHONPATH`.
