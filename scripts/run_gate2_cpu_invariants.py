#!/usr/bin/env python3
"""Gate 2 CPU invariants, split-disjointness audit, and archived baseline verification.

Run on CPU before requesting any GPU training or AlpaSim eval. Exits nonzero on any failure.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.vision_bridge_bench.split_guard import (
    INTERNAL_VAL_5_SCENES,
    VAL_247_SCENES,
    assert_clean_training_scenes,
    load_protected_splits,
    scene_list_sha256,
)


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _compute_code_sha256(root: Path = ROOT) -> str:
    h = hashlib.sha256()
    exp_root = root / "experiments"
    if not exp_root.is_dir():
        raise RuntimeError(f"Missing experiments directory under {root}")
    for fp in sorted(list(exp_root.rglob("*.py")) + list(exp_root.rglob("*.sh"))):
        if "__pycache__" in fp.parts:
            continue
        h.update(fp.relative_to(exp_root).as_posix().encode("utf-8"))
        h.update(fp.read_bytes())
    return h.hexdigest()


REGISTERED_MANIFESTS_SHA256 = "241a1d62eb48d1e77c08e91537d17f373fbf41293281765663ed5a595b3938f8"


def _compute_manifests_sha256(root: Path = ROOT) -> str:
    mdir = root / "manifests"
    pinned = {
        "mv962_train_scenes.txt": "1c7b6a71c0f8e02087cb95001cac904f1f6b4ee678141ff379f86fc6d4050806",
        "native_dev60_pass48_scenes.txt": "77646e2ade40359f1d9aa169a057d06c17d31749a19d72e8753d6daa74f78d24",
        "nurec_curated_train_decision_v2.json": "c8b071fff68bac248349699632ab6351f097258d89fff0cad794fc1b9e2d30ed",
        "nurec_splits_v1.json": "5bab344f0438dfa4a8ac642741217e358600f64cda3278950a6cd69b0b62f8d6",
    }
    h = hashlib.sha256()
    for fname, want in sorted(pinned.items()):
        fp = mdir / fname
        if not fp.is_file():
            raise RuntimeError(f"Missing pinned manifest {fp}")
        raw = fp.read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            raise RuntimeError(f"Pinned manifest SHA-256 mismatch for {fp}: got {got} != {want}")
        h.update(fname.encode("utf-8"))
        h.update(raw)
    digest = h.hexdigest()
    if digest != REGISTERED_MANIFESTS_SHA256:
        raise RuntimeError(f"Combined manifests_sha256 mismatch: got {digest} != {REGISTERED_MANIFESTS_SHA256}")
    return digest


def _compute_snapshot_sha256(root: Path = ROOT) -> tuple[str, str, str]:
    code_sha = _compute_code_sha256(root)
    man_sha = _compute_manifests_sha256(root)
    h = hashlib.sha256()
    h.update(b"code:")
    h.update(code_sha.encode("utf-8"))
    h.update(b"manifests:")
    h.update(man_sha.encode("utf-8"))
    sc_root = root / "scripts"
    if not sc_root.is_dir():
        raise RuntimeError(f"Missing scripts directory under {root}")
    for fp in sorted(list(sc_root.rglob("*.py")) + list(sc_root.rglob("*.sh"))):
        if "__pycache__" in fp.parts:
            continue
        h.update(fp.relative_to(sc_root).as_posix().encode("utf-8"))
        h.update(fp.read_bytes())
    return code_sha, man_sha, h.hexdigest()


def _compute_third_party_sha256(root: Path = ROOT) -> str:
    tp = root / "third_party"
    if not tp.is_dir():
        raise RuntimeError(f"Missing third_party directory under {root}")
    h = hashlib.sha256()
    for fp in sorted(tp.rglob("*")):
        if fp.is_dir() or "__pycache__" in fp.parts or ".pytest_cache" in fp.parts:
            continue
        h.update(fp.relative_to(tp).as_posix().encode("utf-8"))
        h.update(fp.read_bytes())
    return h.hexdigest()


def _assert_snapshot_unchanged(
    pre: tuple[str, str, str],
    post: tuple[str, str, str],
) -> None:
    if pre != post:
        raise RuntimeError(
            "Snapshot mutated during Gate 2 verification (refusing to certify untested state): "
            f"pre={pre} != post={post}"
        )


def _extract_ast_test_names(test_file: Path) -> set[str]:
    tree = ast.parse(test_file.read_text(encoding="utf-8"), filename=str(test_file))
    names = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
    }
    if not names:
        raise RuntimeError(f"No top-level test_* functions found in {test_file}")
    return names


def _verify_junit_full_suite(junit_xml: Path, expected_test_names: set[str]) -> list[str]:
    """Fail closed unless JUnit XML proves every expected test executed and passed with 0 failures, errors, or skips."""
    if not junit_xml.is_file():
        raise RuntimeError(f"Missing Gate 2 JUnit XML report: {junit_xml}")
    root = ET.parse(junit_xml).getroot()
    cases = list(root.iter("testcase"))
    executed: list[str] = []
    for tc in cases:
        tname = str(tc.attrib.get("name", "")).strip()
        if not tname:
            raise RuntimeError("JUnit XML contains unnamed testcase")
        for bad_tag in ("failure", "error", "skipped"):
            if tc.find(bad_tag) is not None:
                raise RuntimeError(f"Gate 2 testcase {tname!r} had <{bad_tag}> in JUnit XML")
        executed.append(tname)
    if len(executed) != len(set(executed)):
        raise RuntimeError(f"Duplicate testcases in Gate 2 JUnit XML: {sorted(executed)}")
    got_set = set(executed)
    if got_set != set(expected_test_names):
        missing = sorted(set(expected_test_names) - got_set)
        extra = sorted(got_set - set(expected_test_names))
        raise RuntimeError(
            f"Gate 2 full-suite enforcement failed: missing={missing}, extra={extra}"
        )
    return sorted(executed)


def _verify_zero_assert_guard_files(stage_root: Path) -> list[str]:
    """Fail closed if any runtime guard, driver, encoder, or offline analysis script uses Python `assert` (stripped under -O)."""
    targets = [
        stage_root / "experiments" / "vision_bridge_bench" / "split_guard.py",
        stage_root / "experiments" / "vision_bridge_bench" / "canonical_encoders.py",
        stage_root / "experiments" / "vision_bridge_bench" / "homotopy_driver.py",
        stage_root / "experiments" / "vision_bridge_bench" / "train_scaled_bridge.py",
        *sorted((stage_root / "scripts").glob("*.py")),
    ]
    checked: list[str] = []
    hits: list[str] = []
    for fp in targets:
        if not fp.is_file():
            raise RuntimeError(f"Missing required zero-assert guard target: {fp}")
        rel = fp.relative_to(stage_root).as_posix()
        checked.append(rel)
        tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                hits.append(f"{rel}:{node.lineno}")
    if hits:
        raise RuntimeError(f"Forbidden `assert` statement(s) in -O-sensitive guard/analysis files: {hits}")
    return checked


def _chmod_tree(root: Path, *, writable: bool) -> None:
    for cur, dirs, files in os.walk(root, topdown=not writable):
        for fn in files:
            fp = Path(cur) / fn
            if not fp.is_symlink():
                mode = fp.stat().st_mode
                fp.chmod((mode | stat.S_IWUSR) if writable else (mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)))
        for dn in dirs:
            dp = Path(cur) / dn
            if not dp.is_symlink():
                mode = dp.stat().st_mode
                dp.chmod((mode | stat.S_IWUSR) if writable else (mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)))
    rmode = root.stat().st_mode
    root.chmod((rmode | stat.S_IWUSR) if writable else (rmode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)))


def _stage_immutable_snapshot(src_root: Path, stage_root: Path) -> tuple[str, str, str]:
    """Copy experiments, manifests, scripts (plus archived 5 Hz shard metadata/summaries) into a read-only snapshot."""
    ignore = shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc")
    for sub in ("experiments", "manifests", "scripts", "third_party"):
        if (src_root / sub).is_dir():
            shutil.copytree(src_root / sub, stage_root / sub, ignore=ignore)
    # Copy committed archived 5 Hz shard metadata/summaries needed by offline archive authentication tests
    src_runs = src_root / "results" / "alpasim_runs"
    if src_runs.is_dir():
        dst_runs = stage_root / "results" / "alpasim_runs"
        dst_runs.mkdir(parents=True, exist_ok=True)
        for sdir in sorted(src_runs.iterdir()):
            if not sdir.is_dir():
                continue
            rm = sdir / "run_meta.json"
            rs = sdir / "results-summary.json"
            if rm.is_file() and rs.is_file():
                out_sd = dst_runs / sdir.name
                out_sd.mkdir(parents=True, exist_ok=True)
                shutil.copy2(rm, out_sd / "run_meta.json")
                shutil.copy2(rs, out_sd / "results-summary.json")
    snap = _compute_snapshot_sha256(stage_root)
    _chmod_tree(stage_root, writable=False)
    return snap


def main() -> None:
    if int(sys.flags.optimize) != 0:
        raise RuntimeError(f"REFUSED: Gate 2 runner must execute without -O/PYTHONOPTIMIZE (sys.flags.optimize={sys.flags.optimize})")
    out_path = ROOT / "results" / "gate2_cpu_invariants.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 0. Compute live snapshot, copy into an isolated read-only staging snapshot, and run ALL Gate 2
    #    manifest checks and full-suite pytest strictly against that immutable snapshot.
    pre_snap = _compute_snapshot_sha256(ROOT)
    pre_tp_sha = _compute_third_party_sha256(ROOT)
    with tempfile.TemporaryDirectory(prefix="vgb_gate2_snap_") as td:
        td_path = Path(td)
        stage_root = td_path / "repo"
        junit_path = td_path / "gate2_junit.xml"
        try:
            stage_snap = _stage_immutable_snapshot(ROOT, stage_root)
            _assert_snapshot_unchanged(pre_snap, stage_snap)
            stage_tp_sha = _compute_third_party_sha256(stage_root)
            if stage_tp_sha != pre_tp_sha:
                raise RuntimeError(f"third_party digest mismatch on staging: {stage_tp_sha} != {pre_tp_sha}")

            # 1. Verify canonical 962 PAI-AV training manifest and zero overlap with all 7 protected splits
            #    using ONLY the immutable snapshot's manifests!
            mv962_path = stage_root / "manifests" / "mv962_train_scenes.txt"
            mv962 = sorted({x.strip() for x in mv962_path.read_text(encoding="utf-8").splitlines() if x.strip()})
            if len(mv962) != 962:
                raise RuntimeError(f"Expected 962 scenes, got {len(mv962)}")
            mv962_sha = scene_list_sha256(mv962)
            expected_sha = "d0bdf152477a302a92a5abeee6cf92e1400787d13582baf6c71ff64e714b1a18"
            if mv962_sha != expected_sha:
                raise RuntimeError(f"MV962 SHA mismatch: {mv962_sha} != {expected_sha}")
            assert_clean_training_scenes(mv962, label="gate2_mv962")

            protected = load_protected_splits(stage_root / "manifests")
            tr_uuids = {s.removeprefix("pai-").removeprefix("clipgt-") for s in mv962}
            if len(tr_uuids) != 962:
                raise RuntimeError(f"Expected 962 unique training UUIDs, got {len(tr_uuids)}")

            overlaps: dict[str, int] = {}
            for split_name, sset in sorted(protected.items()):
                su = {s.removeprefix("pai-").removeprefix("clipgt-") for s in sset}
                ov = len(tr_uuids & su)
                overlaps[split_name] = ov
                if ov != 0:
                    raise RuntimeError(f"UUID overlap with protected split {split_name}: {ov}")
            iv5_ov = len(tr_uuids & {s.removeprefix("clipgt-") for s in INTERNAL_VAL_5_SCENES})
            v247_ov = len(tr_uuids & {s.removeprefix("clipgt-") for s in VAL_247_SCENES})
            overlaps["internal_val_5"] = iv5_ov
            overlaps["val_247_explicit"] = v247_ov
            if iv5_ov != 0 or v247_ov != 0:
                raise RuntimeError(f"UUID overlap with internal val splits: iv5={iv5_ov}, val_247={v247_ov}")

            # Verify dev-60 disjoint union: dev_60_rem (40) U m0_20 (20) == 60, disjoint from dev_sel, decision_v2, val, vault
            dev60_rem = set(protected["dev_60_rem"])
            m0_20 = set(protected["m0_20"])
            if not (len(dev60_rem) == 40 and len(m0_20) == 20 and dev60_rem.isdisjoint(m0_20)):
                raise RuntimeError(f"Invalid dev-60 partition: rem={len(dev60_rem)} m0={len(m0_20)}")
            dev60 = dev60_rem | m0_20
            for exam in ("dev_sel", "decision_v2", "val", "vault"):
                if not dev60.isdisjoint(protected[exam]):
                    raise RuntimeError(f"dev-60 overlaps {exam}!")

            # Verify locked Native dev-60 48-scene nominal-pass manifest for Milestone 2.5/2.6 conditioning
            pass48_path = stage_root / "manifests" / "native_dev60_pass48_scenes.txt"
            pass48_raw = [x.strip() for x in pass48_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            pass48 = sorted(set(pass48_raw))
            if not (len(pass48_raw) == 48 and len(pass48) == 48):
                raise RuntimeError(f"Expected 48 unique scenes in {pass48_path}, got raw={len(pass48_raw)} unique={len(pass48)}")
            if not set(pass48).issubset(dev60):
                raise RuntimeError("native_dev60_pass48_scenes.txt not a subset of dev-60")
            pass48_sha = scene_list_sha256(pass48)
            expected_pass48_sha = "c3c5057bee301c3eb838ea4947d5510c5950c4a1758cf08ef66991f646625316"
            if pass48_sha != expected_pass48_sha:
                raise RuntimeError(f"pass48 SHA mismatch: {pass48_sha} != {expected_pass48_sha}")

            # 2. Compute & pin OpenPilot source digest before pytest, verify zero `assert` statements
            #    in all runtime guard / driver / analysis scripts, then run full CPU invariant pytest suite
            #    strictly against the immutable read-only snapshot, stripping PYTEST_ADDOPTS and verifying
            #    every AST-defined test_* function passed via JUnit XML!
            def _compute_openpilot_code_sha256() -> str:
                repo_g55 = Path(os.environ.get("HOMOTOPY_REPO", str(Path.home() / "git" / "g55")))
                alp_g55 = repo_g55 / "software" / "alpasim"
                h_op = hashlib.sha256()
                for lbl, op_p in (
                    ("openpilot_driver/driver.py", alp_g55 / "openpilot_driver" / "driver.py"),
                    ("openpilot_driver/policy.py", alp_g55 / "openpilot_driver" / "policy.py"),
                    ("openpilot_driver/views.py", alp_g55 / "openpilot_driver" / "views.py"),
                    ("openpilot_model/op011.py", repo_g55 / "software" / "openpilot_model" / "op011.py"),
                ):
                    rp = op_p.resolve()
                    if not rp.is_file():
                        raise RuntimeError(f"Missing OpenPilot source file for Gate 2 provenance: {op_p} (resolved={rp})")
                    h_op.update(lbl.encode("utf-8"))
                    h_op.update(rp.read_bytes())
                return h_op.hexdigest()

            pre_op_sha = _compute_openpilot_code_sha256()
            zero_assert_files = _verify_zero_assert_guard_files(stage_root)
            test_file = stage_root / "experiments" / "vision_bridge_bench" / "tests" / "test_homotopy_invariants.py"
            expected_test_names = _extract_ast_test_names(test_file)
            opt_probe_path = td_path / "pytest_opt.json"
            pytest_runner_code = (
                "import json, sys, pytest; "
                "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps({'optimize': int(sys.flags.optimize)})); "
                "raise SystemExit(pytest.main(sys.argv[2:]))"
            )
            pytest_cmd = [
                sys.executable,
                "-c",
                pytest_runner_code,
                str(opt_probe_path),
                "-c",
                "/dev/null",
                "-o",
                "addopts=",
                "-p",
                "no:cacheprovider",
                "-v",
                f"--junitxml={junit_path}",
                str(test_file),
            ]
            env = dict(os.environ)
            env.pop("PYTEST_ADDOPTS", None)
            env.pop("PYTHONOPTIMIZE", None)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONPATH"] = str(stage_root)
            env["G55_ALPASIM_DIR"] = str(stage_root / "manifests")
            proc = subprocess.run(pytest_cmd, capture_output=True, text=True, env=env, cwd=str(td_path), check=False)
            if proc.returncode != 0:
                print(proc.stdout)
                print(proc.stderr, file=sys.stderr)
                raise SystemExit(f"Gate 2 pytest FAILED with exit code {proc.returncode}")
            if not opt_probe_path.is_file():
                raise RuntimeError("Gate 2 pytest subprocess failed to write optimization probe")
            measured_pytest_opt = int(json.loads(opt_probe_path.read_text(encoding="utf-8"))["optimize"])
            if measured_pytest_opt != 0:
                raise RuntimeError(f"REFUSED: Gate 2 pytest subprocess ran with sys.flags.optimize={measured_pytest_opt}")
            executed_tests = _verify_junit_full_suite(junit_path, expected_test_names)

            # Verify immutable snapshot, live repo, AND OpenPilot sources all match the exact tested digest!
            post_stage_snap = _compute_snapshot_sha256(stage_root)
            _assert_snapshot_unchanged(stage_snap, post_stage_snap)
            post_live_snap = _compute_snapshot_sha256(ROOT)
            _assert_snapshot_unchanged(stage_snap, post_live_snap)
            if _compute_third_party_sha256(stage_root) != pre_tp_sha or _compute_third_party_sha256(ROOT) != pre_tp_sha:
                raise RuntimeError("third_party mutated during Gate 2 run")
            post_op_sha = _compute_openpilot_code_sha256()
            if post_op_sha != pre_op_sha:
                raise RuntimeError(f"OpenPilot sources mutated during Gate 2 run: {pre_op_sha} != {post_op_sha}")

            manifest_file_shas = {
                "mv962_train_scenes_canonical": mv962_sha,
                "mv962_train_scenes_file": _sha256_file(mv962_path),
                "native_dev60_pass48_canonical": pass48_sha,
                "native_dev60_pass48_file": _sha256_file(pass48_path),
                "nurec_splits_v1": _sha256_file(stage_root / "manifests" / "nurec_splits_v1.json"),
                "nurec_curated_train_decision_v2": _sha256_file(stage_root / "manifests" / "nurec_curated_train_decision_v2.json"),
            }
        finally:
            if stage_root.exists():
                _chmod_tree(stage_root, writable=True)

    # 3. Record trivial/reference closed-loop baseline anchors from audited Dec 19 archive
    archive_dir = Path("/data/vision_graft_bench/scratch/overnight_wild_results/alpasim_runs")
    archived_anchors: dict[str, dict[str, float | int]] = {}
    if archive_dir.is_dir():
        def _score_runs(names: list[str]) -> dict[str, float | int]:
            rows = {}
            for nm in names:
                d = json.loads((archive_dir / nm / "results-summary.json").read_text())
                for r in d["rollouts"]:
                    rows[r["clipgt_id"]] = r
            rs = list(rows.values())
            n = len(rs)
            return {
                "n": n,
                "mean_score": round(sum(float(x.get("score", 0.0)) for x in rs) / max(1, n), 6),
                "full_count": sum(1 for x in rs if float(x.get("score", 0.0)) >= 0.9999),
                "pass_count": sum(1 for x in rs if bool(x.get("passed"))),
            }

        archived_anchors = {
            "native_springbok_dev60": _score_runs(["dev60rem_stock_g0", "dev60rem_stock_g1", "m0_20_stock_g0", "m0_20_stock_g1"]),
            "mv962_s42_16k_match_dev60": _score_runs(["dev60rem_wild_mv962_6m_s42_16k_match_g0", "dev60rem_wild_mv962_6m_s42_16k_match_g1", "m020_wild_mv962_6m_s42_16k_match"]),
            "mv962_s42_16k_deranged_dev60": _score_runs(["dev60rem_wild_mv962_6m_s42_16k_der_g0", "dev60rem_wild_mv962_6m_s42_16k_der_g1", "m020_wild_mv962_6m_s42_16k_der"]),
            "mv962_pp_s42_8k_match_dev60": _score_runs(["dev60rem_wild_mv962_6m_pp_s42_8k_match_g0", "dev60rem_wild_mv962_6m_pp_s42_8k_match_g1", "m020_wild_mv962_6m_pp_s42_8k_match"]),
            "mv962_pp_s42_8k_deranged_dev60": _score_runs(["dev60rem_wild_mv962_6m_pp_s42_8k_der_g0", "dev60rem_wild_mv962_6m_pp_s42_8k_der_g1", "m020_wild_mv962_6m_pp_s42_8k_der"]),
            "s1200_s42_16k_match_dev60": _score_runs(["dev60rem_s1200_6m_s42_16k_match_g0", "dev60rem_s1200_6m_s42_16k_match_g1", "m0_20_s1200_6m_s42_16k_match_g0", "m0_20_s1200_6m_s42_16k_match_g1"]),
            "s1200_s42_16k_deranged_dev60rem": _score_runs(["dev60rem_s1200_6m_s42_16k_der_g0", "dev60rem_s1200_6m_s42_16k_der_g1"]),
        }

    # Final live check before writing certification artifact
    final_live_snap = _compute_snapshot_sha256(ROOT)
    _assert_snapshot_unchanged(stage_snap, final_live_snap)
    final_tp_sha = _compute_third_party_sha256(ROOT)
    if final_tp_sha != pre_tp_sha:
        raise RuntimeError(f"third_party mutated before Gate 2 write: {pre_tp_sha} != {final_tp_sha}")
    final_op_sha = _compute_openpilot_code_sha256()
    if final_op_sha != pre_op_sha:
        raise RuntimeError(f"OpenPilot sources mutated before Gate 2 write: {pre_op_sha} != {final_op_sha}")
    code_sha, man_sha, snap_sha = final_live_snap
    report = {
        "schema": "vision_graft_bench.gate2.v1",
        "code_sha256": code_sha,
        "manifests_sha256": man_sha,
        "snapshot_sha256": snap_sha,
        "third_party_sha256": final_tp_sha,
        "openpilot_code_sha256": final_op_sha,
        "manifest_sha256": manifest_file_shas,
        "protected_split_counts": {k: len(v) for k, v in sorted(protected.items())},
        "mv962_uuid_overlaps": overlaps,
        "pytest_returncode": proc.returncode,
        "runner_python_optimize": int(sys.flags.optimize),
        "pytest_python_optimize": measured_pytest_opt,
        "zero_assert_guard_files": zero_assert_files,
        "pytest_tests_executed": len(executed_tests),
        "pytest_test_names": executed_tests,
        "pytest_summary": [ln for ln in proc.stdout.splitlines() if "passed" in ln or "failed" in ln][-3:],
        "archived_closed_loop_anchors": archived_anchors,
    }
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
