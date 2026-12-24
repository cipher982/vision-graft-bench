#!/usr/bin/env python3
"""Recompute exact closed-loop AlpaSim metrics and paired statistics directly from raw results-summary.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def _extract_bool_passed(row: dict[str, Any], scene_id: str = "") -> bool:
    if "passed" not in row or not isinstance(row["passed"], bool):
        raise ValueError(
            f"Missing or non-boolean `passed` field ({row.get('passed')!r}) in rollout {scene_id or row.get('clipgt_id', '?')}"
        )
    return row["passed"]


def exact_mcnemar_p(a_ok: list[int], b_ok: list[int]) -> tuple[int, int, float]:
    if len(a_ok) == 0 or len(b_ok) == 0:
        raise ValueError("Cannot compute exact McNemar test on empty input")
    if len(a_ok) != len(b_ok):
        raise ValueError(f"Unequal lengths in exact_mcnemar_p: {len(a_ok)} vs {len(b_ok)}")
    norm_a: list[int] = []
    norm_b: list[int] = []
    for x in a_ok:
        if isinstance(x, bool):
            norm_a.append(int(x))
        elif isinstance(x, int) and x in (0, 1):
            norm_a.append(x)
        else:
            raise ValueError(f"Non-binary value in exact_mcnemar_p: {x!r}")
    for x in b_ok:
        if isinstance(x, bool):
            norm_b.append(int(x))
        elif isinstance(x, int) and x in (0, 1):
            norm_b.append(x)
        else:
            raise ValueError(f"Non-binary value in exact_mcnemar_p: {x!r}")
    w = sum(1 for a, b in zip(norm_a, norm_b) if a == 1 and b == 0)
    l = sum(1 for a, b in zip(norm_a, norm_b) if a == 0 and b == 1)
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5**n))
    return w, l, float(p)


def _validate_paired_arrays(a: list[float], b: list[float]) -> tuple[np.ndarray, np.ndarray]:
    if len(a) == 0 or len(b) == 0:
        raise ValueError("Cannot run paired statistical test on empty input")
    if len(a) != len(b):
        raise ValueError(f"Unequal paired lengths: {len(a)} vs {len(b)}")
    for seq in (a, b):
        for x in seq:
            if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
                raise ValueError(f"Non-numeric or boolean value in paired statistical input: {x!r}")
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim != 1 or arr_b.ndim != 1:
        raise ValueError(f"Expected 1D paired arrays, got shapes {arr_a.shape} and {arr_b.shape}")
    if not (np.all(np.isfinite(arr_a)) and np.all(np.isfinite(arr_b))):
        raise ValueError("Non-finite value encountered in paired statistical input")
    return arr_a, arr_b


def _extract_finite_score(row: dict[str, Any], scene_id: str = "") -> float:
    raw = row.get("score")
    if "score" not in row or raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float, np.integer, np.floating)):
        raise ValueError(f"Missing or non-numeric score ({raw!r}) in rollout {scene_id or row.get('clipgt_id', '?')}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite score {val!r} in rollout {scene_id or row.get('clipgt_id', '?')}")
    return val


def paired_signflip_permutation(
    a: list[float],
    b: list[float],
    *,
    n_resamples: int = 100000,
    seed: int = 42,
) -> dict[str, float]:
    """Exact-null two-sided paired sign-flip permutation test (+1 Monte Carlo floor)."""
    arr_a, arr_b = _validate_paired_arrays(a, b)
    diff = arr_a - arr_b
    obs = abs(float(diff.mean()))
    if obs <= 1e-12 or np.all(np.abs(diff) <= 1e-12):
        return {"mean_diff": float(diff.mean()), "p_signflip_perm": 1.0, "n_resamples": float(n_resamples)}
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_resamples, len(diff)))
    null_abs = np.abs((signs * diff[None, :]).mean(axis=1))
    ge_count = int((null_abs >= obs - 1e-12).sum())
    p_perm = float((ge_count + 1) / (n_resamples + 1))
    return {
        "mean_diff": float(diff.mean()),
        "p_signflip_perm": p_perm,
        "n_resamples": float(n_resamples),
    }


def paired_bootstrap_ci(
    a: list[float],
    b: list[float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired scene-bootstrap 95% confidence interval plus paired sign-flip permutation p-value."""
    arr_a, arr_b = _validate_paired_arrays(a, b)
    diff = arr_a - arr_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    perm = paired_signflip_permutation(a, b, seed=seed)
    return {
        "mean_diff": float(diff.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_signflip_perm": perm["p_signflip_perm"],
        "boot_frac_le_zero": float((means <= 0.0).mean()),
        "boot_frac_ge_zero": float((means >= 0.0).mean()),
    }


_HEX_CHARS = frozenset("0123456789abcdef")


def _assert_no_symlink_ancestors(p: Path, label: str) -> None:
    import os as _os_agg
    if p.is_symlink() or _os_agg.path.realpath(str(p)) != _os_agg.path.abspath(str(p)):
        raise RuntimeError(f"Refusing symlinked path (or symlinked ancestor) for {label}: {p}")


def load_arm_rollouts(
    run_dirs: list[Path],
    *,
    expected_scenes: set[str] | None = None,
    require_meta_sha: bool = False,
    expected_shard_shas: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    by_scene: dict[str, dict[str, Any]] = {}
    seen_shards: set[str] = set()
    for d in run_dirs:
        _assert_no_symlink_ancestors(d, f"shard directory {d}")
        sim_d = d / "sim"
        agg_d = sim_d / "aggregate"
        if sim_d.is_symlink() or agg_d.is_symlink():
            raise RuntimeError(f"Refusing symlinked sim/aggregate path under {d}")
        p = agg_d / "results-summary.json"
        if p.is_symlink():
            raise RuntimeError(f"Refusing symlinked results-summary.json: {p}")
        if not p.is_file():
            p = d / "results-summary.json"
            if p.is_symlink():
                raise RuntimeError(f"Refusing symlinked results-summary.json: {p}")
        if not p.is_file():
            raise FileNotFoundError(f"Missing results-summary.json under {d}")
        _assert_no_symlink_ancestors(p, f"results-summary.json {p}")
        raw_bytes = p.read_bytes()
        got_res_sha = hashlib.sha256(raw_bytes).hexdigest()
        seen_shards.add(d.name)
        if expected_shard_shas is not None:
            if d.name not in expected_shard_shas:
                raise RuntimeError(f"Unexpected shard {d.name!r} not in expected_shard_shas {sorted(expected_shard_shas)}")
            want_exp_sha = expected_shard_shas[d.name]
            if not isinstance(want_exp_sha, str) or len(want_exp_sha) != 64 or any(c not in _HEX_CHARS for c in want_exp_sha):
                raise RuntimeError(f"Invalid expected shard SHA-256 for {d.name!r}: {want_exp_sha!r}")
            if got_res_sha != want_exp_sha:
                raise RuntimeError(
                    f"Shard {d.name!r} results-summary.json SHA mismatch vs authenticated digest: "
                    f"actual={got_res_sha[:16]} != expected={want_exp_sha[:16]}"
                )
        data = json.loads(raw_bytes.decode("utf-8"))
        dir_ids: list[str] = []
        for r in data["rollouts"]:
            cid = str(r["clipgt_id"])
            dir_ids.append(cid)
            if cid in by_scene:
                raise RuntimeError(f"Duplicate scene {cid} across {run_dirs}")
            by_scene[cid] = r
        meta_p = d / "run_meta.json"
        if meta_p.is_symlink():
            raise RuntimeError(f"Refusing symlinked run_meta.json: {meta_p}")
        if require_meta_sha and not meta_p.is_file():
            raise FileNotFoundError(f"Missing required run_meta.json in {d} (require_meta_sha=True)")
        if meta_p.is_file():
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            raw_res_sha = meta.get("results_summary_sha256")
            if require_meta_sha:
                if not isinstance(raw_res_sha, str) or len(raw_res_sha) != 64 or any(c not in _HEX_CHARS for c in raw_res_sha):
                    raise RuntimeError(
                        f"Missing or noncanonical results_summary_sha256 in {meta_p}: {raw_res_sha!r}"
                    )
                want_res_sha = raw_res_sha
            else:
                want_res_sha = raw_res_sha if isinstance(raw_res_sha, str) else ""
            if want_res_sha:
                if got_res_sha != want_res_sha:
                    raise RuntimeError(
                        f"results-summary.json SHA mismatch in {d}: actual={got_res_sha[:16]} != meta={want_res_sha[:16]}"
                    )
            if "scenes" in meta and meta["scenes"]:
                want = sorted(str(x) for x in meta["scenes"])
                if sorted(dir_ids) != want:
                    raise RuntimeError(
                        f"Rollout/run_meta scene mismatch in {d}: missing={sorted(set(want)-set(dir_ids))[:5]}, extra={sorted(set(dir_ids)-set(want))[:5]}"
                    )
    if expected_shard_shas is not None and seen_shards != set(expected_shard_shas):
        raise RuntimeError(
            f"Loaded shard set mismatch vs expected_shard_shas: got={sorted(seen_shards)} != want={sorted(expected_shard_shas)}"
        )
    if expected_scenes is not None and set(by_scene) != expected_scenes:
        raise RuntimeError(
            f"Arm scenes mismatch expected split: missing={sorted(expected_scenes - set(by_scene))[:5]}, extra={sorted(set(by_scene) - expected_scenes)[:5]}"
        )
    return by_scene


def summarize_rollouts(by_scene: dict[str, dict[str, Any]]) -> dict[str, Any]:
    rs = [by_scene[k] for k in sorted(by_scene)]
    n = len(rs)
    if n == 0:
        raise RuntimeError("Empty rollout set")
    scores = [_extract_finite_score(r) for r in rs]
    full = sum(1 for s in scores if s >= 0.9999)
    passed = sum(1 for r in rs if _extract_bool_passed(r))

    def _is_explicit_sim_error(r: dict[str, Any], s: float, p: bool) -> str | None:
        m = r.get("metrics") or r
        err = m.get("error")
        if not (isinstance(err, str) and err.strip()):
            return None
        if s != 0.0 or p is not False or r.get("failure_reason") != err:
            raise ValueError(
                f"Inconsistent simulator error rollout {r.get('clipgt_id', '?')}: "
                f"score={s!r} passed={p!r} failure_reason={r.get('failure_reason')!r} error={err!r}"
            )
        for req_k in ("collision_at_fault", "offroad", "left_corridor_laterally", "progress"):
            if m.get(req_k) is not None:
                return None
        return err

    sim_error_scenes: list[dict[str, str]] = []
    sim_error_ids: set[str] = set()
    for r, s in zip(rs, scores):
        cid = str(r.get("clipgt_id", "?"))
        p = _extract_bool_passed(r)
        err_msg = _is_explicit_sim_error(r, s, p)
        if err_msg is not None:
            sim_error_ids.add(cid)
            sim_error_scenes.append({"clipgt_id": cid, "error": err_msg})

    def _count_flag(key: str) -> int:
        c = 0
        for r in rs:
            if str(r.get("clipgt_id", "?")) in sim_error_ids:
                continue
            m = r.get("metrics") or r
            if key not in m or m[key] is None:
                raise ValueError(f"Missing safety flag `{key}` in rollout {r.get('clipgt_id', '?')}")
            v = m[key]
            if isinstance(v, bool):
                c += int(v)
            elif isinstance(v, (int, float)) and math.isfinite(float(v)) and float(v) in (0.0, 1.0):
                c += int(round(float(v)))
            else:
                raise ValueError(f"Invalid non-binary safety flag `{key}={v!r}` in rollout {r.get('clipgt_id', '?')}")
        return c

    progs: list[float] = []
    for r in rs:
        if str(r.get("clipgt_id", "?")) in sim_error_ids:
            continue
        m = r.get("metrics") or r
        raw_p = m.get("progress")
        if "progress" not in m or raw_p is None or isinstance(raw_p, bool) or not isinstance(raw_p, (int, float, np.integer, np.floating)):
            raise ValueError(f"Missing or non-numeric `progress` ({raw_p!r}) in rollout {r.get('clipgt_id', '?')}")
        pv = float(raw_p)
        if not math.isfinite(pv):
            raise ValueError(f"Non-finite `progress={pv!r}` in rollout {r.get('clipgt_id', '?')}")
        progs.append(pv)
    if not progs:
        raise ValueError("All rollouts failed with simulator errors; cannot compute mean_progress")
    out_summary: dict[str, Any] = {
        "n": n,
        "mean_score": float(np.mean(scores)),
        "full_count": full,
        "pass_count": passed,
        "caf_count": _count_flag("collision_at_fault"),
        "off_count": _count_flag("offroad"),
        "lcor_count": _count_flag("left_corridor_laterally"),
        "mean_progress": float(np.mean(progs)),
    }
    if sim_error_scenes:
        out_summary["sim_error_count"] = len(sim_error_scenes)
        out_summary["n_metrics_valid"] = len(progs)
        out_summary["sim_error_scenes"] = sim_error_scenes
    return out_summary


def compare_arms(arm_a: dict[str, dict[str, Any]], arm_b: dict[str, dict[str, Any]]) -> dict[str, Any]:
    common = sorted(set(arm_a) & set(arm_b))
    if len(common) != len(arm_a) or len(common) != len(arm_b):
        raise RuntimeError(f"Scene mismatch: |A|={len(arm_a)} |B|={len(arm_b)} |A&B|={len(common)}")
    sa = [_extract_finite_score(arm_a[k], k) for k in common]
    sb = [_extract_finite_score(arm_b[k], k) for k in common]
    fa = [int(s >= 0.9999) for s in sa]
    fb = [int(s >= 0.9999) for s in sb]
    pa = [int(_extract_bool_passed(arm_a[k], k)) for k in common]
    pb = [int(_extract_bool_passed(arm_b[k], k)) for k in common]
    fw, fl, fp = exact_mcnemar_p(fa, fb)
    pw, pl, pp = exact_mcnemar_p(pa, pb)
    return {
        "n": len(common),
        "score_boot": paired_bootstrap_ci(sa, sb),
        "full_mcnemar": {"wins": fw, "losses": fl, "p": fp},
        "pass_mcnemar": {"wins": pw, "losses": pl, "p": pp},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="name=dir1,dir2,...")
    ap.add_argument("--compare", action="append", default=[], help="armA:armB")
    ap.add_argument("--expected-split", choices=["", "dev_60_rem", "m0_20", "dev_60"], default="")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    import sys

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from experiments.vision_bridge_bench.split_guard import load_protected_splits
    from scripts.run_gate2_cpu_invariants import _compute_manifests_sha256

    _compute_manifests_sha256(root)
    prot = load_protected_splits(root / "manifests")
    sealed_scenes = set(prot["val"]) | set(prot["vault"]) | set(prot["dev_sel"]) | set(prot["decision_v2"])

    expected_scenes: set[str] | None = None
    if args.expected_split:
        if args.expected_split == "dev_60":
            expected_scenes = set(prot["dev_60_rem"]) | set(prot["m0_20"])
        else:
            expected_scenes = set(prot[args.expected_split])

    arms: dict[str, dict[str, dict[str, Any]]] = {}
    summaries: dict[str, Any] = {}
    for spec in args.arm:
        name, dirs_csv = spec.split("=", 1)
        dirs = [Path(x.strip()) for x in dirs_csv.split(",") if x.strip()]
        loaded = load_arm_rollouts(dirs, expected_scenes=expected_scenes)
        sealed_hit = sorted(set(loaded) & sealed_scenes)
        if sealed_hit:
            raise SystemExit(
                f"REFUSED: standalone aggregate_results.py forbids sealed exam scenes (found {len(sealed_hit)}, e.g. {sealed_hit[:3]}); "
                "use full 18-arm scripts/analyze_m3_val147_10hz.py"
            )
        arms[name] = loaded
        summaries[name] = summarize_rollouts(arms[name])

    comparisons: dict[str, Any] = {}
    for pair in args.compare:
        a, b = pair.split(":", 1)
        comparisons[f"{a}_vs_{b}"] = compare_arms(arms[a], arms[b])

    out = {"summaries": summaries, "comparisons": comparisons}
    txt = json.dumps(out, indent=2) + "\n"
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
