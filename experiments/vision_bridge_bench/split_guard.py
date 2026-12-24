"""Strict, fail-closed split guard and frozen 49-scene manifest for Vision-to-Policy Homotopy.

Fixes DeepSeek Max pre-flight catch #1:
  - Uses explicit `dev_clean = sorted(set(dev) - set(m0_20))` rather than `dev[67:]`.
  - Explicitly forbids ALL eval/exam/val splits:
      * `m0_20` (20 unseen screening scenes)
      * `dev_clean[67:]` (60 scenes: `dev-60` remainder [67:107] + `dev_sel` [107:127])
      * `decision_v2` (345 keep/discard scenes)
      * `val` (147 sealed exam scenes)
      * `vault` (147 sealed exam scenes)
      * `nurec_4cam_247_v5` 36-scene val split (used in prior offline evaluations)
  - Exposes the frozen, SHA-256 verified 49-scene disjoint `dev_clean[0:67]` training pool.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

# Exact 36 scenes from `/data/world_bottleneck/stage1_20261215/cache/manifest.json` (`split == "val"`).
VAL_247_SCENES: tuple[str, ...] = (
    "clipgt-071d15c4-a179-4311-b724-f7de1d45ab65",
    "clipgt-10eef229-32c8-4ef5-8a53-2e5e4b6675a0",
    "clipgt-1316f5fa-9b99-4979-90eb-1a8d56b32a73",
    "clipgt-1c576012-70de-43e6-8e3f-bee14bb7a35a",
    "clipgt-240c081f-03ca-4eae-89a3-1b821e47d502",
    "clipgt-27068a85-f418-41ba-9c6f-f1ce69c9f892",
    "clipgt-2b577fc2-dbfb-4d08-8093-6c48a3d372f9",
    "clipgt-3063e706-131a-476a-bc02-6b646896c6a7",
    "clipgt-317fbc5f-bffa-4c17-b143-f214d9453d8d",
    "clipgt-3b6a7ba3-9fca-428a-8fbc-8c4e44cb4c4d",
    "clipgt-444fca69-1f4c-47d2-8a21-ae6c11250b18",
    "clipgt-4541cef6-f424-4090-8ab3-1ead9616902d",
    "clipgt-4e4a2a51-db91-43d1-90b4-d9cd7aeba6e8",
    "clipgt-4ec84bcf-76d9-41bb-93e2-ffa5147f94c0",
    "clipgt-4ecc114d-4c76-49bb-874c-601561d738bb",
    "clipgt-5361354b-f1e7-4839-87d6-8087777f2eca",
    "clipgt-55b7be99-88a0-41b7-b46b-e96509c2d38c",
    "clipgt-599c94eb-1fa0-4abd-bd5a-2cb2910fc39a",
    "clipgt-630a2f71-b5de-4661-be26-9592bbe8f727",
    "clipgt-6ce9587c-acf1-4b80-824f-d198213caeab",
    "clipgt-6dcd2117-4204-4bc4-88f7-4373636a830d",
    "clipgt-6f753444-df7b-4015-ae38-ee691d6e8be4",
    "clipgt-78c4ceb6-d3c3-4653-9316-55f8cf3203d5",
    "clipgt-7c223679-68fe-41f4-87ee-fad337ca4752",
    "clipgt-835f8288-3884-41b4-9f6a-25539170c537",
    "clipgt-8c9a30c7-1283-4558-9b9e-5245ae607d2e",
    "clipgt-9b2b3274-205a-482b-9bf7-38b1534c5941",
    "clipgt-b22281c8-1f6f-4647-b59e-3f11331e82a6",
    "clipgt-bad8bcb5-b305-426b-9ca9-1d9504f2fa3b",
    "clipgt-d9af9815-c264-4be6-9a24-00d061f3ce4d",
    "clipgt-d9c1b946-498f-4cc2-8145-80d16a05c5d3",
    "clipgt-e206610d-26be-49e2-953f-7e0593c5dc4d",
    "clipgt-e297279a-6d0d-4d36-8882-ce69a79d324a",
    "clipgt-e5d24edf-619f-4d2e-8608-1c6dfe3d9a17",
    "clipgt-ed2774ed-8238-4eac-aa14-07bbd99f95a0",
    "clipgt-fc89c237-ee5e-40bd-be20-dcecb4ca97ae",
)

# Exact 49 simulatable `dev_clean[0:67]` scenes present in the cached NuRec training pool
# (0% overlap with m0_20, dev_clean[67:], VAL_247_SCENES, decision_v2, val, vault).
FROZEN_TRAIN_49_SCENES: tuple[str, ...] = (
    "clipgt-0026d903-764d-4bd0-96f5-7a6a3a6838e4",
    "clipgt-00fabf60-8aa0-48b3-b7c8-eb3d7e8df1e3",
    "clipgt-074e5ee3-d209-438e-8de4-40032539c331",
    "clipgt-0786d456-c40d-4f71-ac75-46dd8d0886d2",
    "clipgt-0810968d-325e-4478-8d07-cb874aadfc75",
    "clipgt-095cf563-c5d6-4f4f-9e98-7f179e733560",
    "clipgt-0a228e44-2e22-40fa-a4da-9dcded392963",
    "clipgt-0cc7fa67-c767-443b-97b7-29539591dbaa",
    "clipgt-0e05cb0c-9cfc-4e81-b801-0216fde5cd20",
    "clipgt-0ee89cab-e4a5-4010-b6e7-dd3cfd1f73f2",
    "clipgt-0fd06bc3-1899-4b45-9278-c5c018b3968d",
    "clipgt-0feb3afa-28c0-4a48-b74c-636676892966",
    "clipgt-145bf9cc-0547-4e74-9903-2b6bac686245",
    "clipgt-1594e89e-5d0a-48d6-8d2b-5a5c287d451c",
    "clipgt-1bfad87c-4f52-4353-9f42-763a6ab8fbf5",
    "clipgt-1d68b79f-8459-456f-856d-316ec5572242",
    "clipgt-1d6e30bc-00d2-4c1f-b7e5-647719481dfc",
    "clipgt-1e31b2ad-e61b-42b9-8c13-d40630d50172",
    "clipgt-1fcacc17-2f22-437e-84f3-a8451431f39b",
    "clipgt-213dfdac-3596-472d-8dc9-aaef6d0a7b92",
    "clipgt-21626256-03c1-4b4a-857e-09b20eb8f636",
    "clipgt-24535266-2711-4c57-a98d-bfc024a98782",
    "clipgt-2466266e-73bd-4eb4-b881-4e56ab62e0a7",
    "clipgt-2837a7e8-cccd-4e78-9b3c-2f7582592fa2",
    "clipgt-288829f8-8808-46dc-a7e0-29ed1f7fddbc",
    "clipgt-2eaf1872-7780-43df-bdf1-9f48975e6436",
    "clipgt-2fb5b2b5-a3cc-43ad-b0ac-995dc7c1cd22",
    "clipgt-300465f7-0025-4f39-ac20-9f0eaa36ea68",
    "clipgt-3057d8e3-04f2-4c81-97a0-ee7fd5c7ed0d",
    "clipgt-3a48e906-2733-4fc9-b687-6b2ed33defec",
    "clipgt-3ffad395-dabb-484e-aefa-ab29f411d12c",
    "clipgt-404541da-5297-4c32-b0af-21740de150b0",
    "clipgt-404cc92f-193e-4948-b600-77ddc425dcf0",
    "clipgt-4176f31d-dfb3-4af2-93f3-2ac1e41092cf",
    "clipgt-4a863a41-f6b3-4323-9a54-848d8c3d15a9",
    "clipgt-4e8c8f9e-f530-49d1-ba11-d05c96acba1d",
    "clipgt-4f7cb072-89c6-40f5-b6a5-d8c775784c2a",
    "clipgt-51242b4d-d47f-495e-943e-569541f15fb9",
    "clipgt-51e7f59e-a539-4c67-9c10-6c236b72487f",
    "clipgt-5266c7c9-e038-4555-b0b1-407521a5ec51",
    "clipgt-593ebf97-e555-4571-bb85-49ba33432b97",
    "clipgt-59e085d7-9047-4300-8228-33a618db27f1",
    "clipgt-5b5f9d86-b5c3-4612-bdc5-c1d877e0ae20",
    "clipgt-5cdc4c2f-7c2e-45bf-9800-da290dec829e",
    "clipgt-5e7775f9-b58f-425a-b8fb-31c41317c991",
    "clipgt-601c88bb-a638-4b9a-9274-0020e5d92dd4",
    "clipgt-61ef954c-3162-48c0-a5b8-e2b1ff479358",
    "clipgt-6250146a-7f9f-4508-851e-e25b7d9dc36a",
    "clipgt-637fd51a-7f9f-4f13-bc3c-1fd1540c4a50",
)

# Top 15 maneuver-rich disjoint scenes (turns + braking + moving) for fast Gate 0D hard-scene screening.
TOP15_CANDIDATE_SCENES: tuple[str, ...] = (
    "clipgt-5e7775f9-b58f-425a-b8fb-31c41317c991",
    "clipgt-4f7cb072-89c6-40f5-b6a5-d8c775784c2a",
    "clipgt-00fabf60-8aa0-48b3-b7c8-eb3d7e8df1e3",
    "clipgt-0fd06bc3-1899-4b45-9278-c5c018b3968d",
    "clipgt-0ee89cab-e4a5-4010-b6e7-dd3cfd1f73f2",
    "clipgt-0feb3afa-28c0-4a48-b74c-636676892966",
    "clipgt-074e5ee3-d209-438e-8de4-40032539c331",
    "clipgt-288829f8-8808-46dc-a7e0-29ed1f7fddbc",
    "clipgt-1bfad87c-4f52-4353-9f42-763a6ab8fbf5",
    "clipgt-3ffad395-dabb-484e-aefa-ab29f411d12c",
    "clipgt-4a863a41-f6b3-4323-9a54-848d8c3d15a9",
    "clipgt-0810968d-325e-4478-8d07-cb874aadfc75",
    "clipgt-637fd51a-7f9f-4f13-bc3c-1fd1540c4a50",
    "clipgt-2466266e-73bd-4eb4-b881-4e56ab62e0a7",
    "clipgt-61ef954c-3162-48c0-a5b8-e2b1ff479358",
)


# Locked 5 hard scenes used in Wave 1-3 state-tube & recovery verification (strict subset of FROZEN_TRAIN_49_SCENES).
HARD_5_SCENES: tuple[str, ...] = (
    "clipgt-074e5ee3-d209-438e-8de4-40032539c331",
    "clipgt-288829f8-8808-46dc-a7e0-29ed1f7fddbc",
    "clipgt-3ffad395-dabb-484e-aefa-ab29f411d12c",
    "clipgt-4a863a41-f6b3-4323-9a54-848d8c3d15a9",
    "clipgt-5e7775f9-b58f-425a-b8fb-31c41317c991",
)

# Canonical 5 internal validation scenes for Wave 4 (strictly disjoint from HARD_5_SCENES and all protected eval splits).
INTERNAL_VAL_5_SCENES: tuple[str, ...] = (
    "clipgt-0ee89cab-e4a5-4010-b6e7-dd3cfd1f73f2",
    "clipgt-0fd06bc3-1899-4b45-9278-c5c018b3968d",
    "clipgt-3057d8e3-04f2-4c81-97a0-ee7fd5c7ed0d",
    "clipgt-51e7f59e-a539-4c67-9c10-6c236b72487f",
    "clipgt-637fd51a-7f9f-4f13-bc3c-1fd1540c4a50",
)

# Canonical 44 Wave 4 training & DAgger scenes (exact complement of INTERNAL_VAL_5_SCENES inside FROZEN_TRAIN_49_SCENES).
TRAIN_44_SCENES: tuple[str, ...] = tuple(
    s for s in FROZEN_TRAIN_49_SCENES if s not in set(INTERNAL_VAL_5_SCENES)
)


def resolve_alpasim_dir() -> Path:
    env = os.environ.get("G55_ALPASIM_DIR")
    if env and (Path(env) / "nurec_splits_v1.json").is_file():
        return Path(env)
    for cand in (
        Path(__file__).resolve().parents[2] / "manifests",
        Path(__file__).resolve().parents[4] / "software" / "alpasim",
        Path("/opt/alpasim"),
        Path("/opt/alpasim"),
    ):
        if (cand / "nurec_splits_v1.json").is_file():
            return cand
    raise FileNotFoundError("Could not locate manifests/nurec_splits_v1.json or software/alpasim/nurec_splits_v1.json")


def scene_list_sha256(scene_ids: Iterable[str]) -> str:
    canonical = "\n".join(sorted(set(scene_ids)))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_protected_splits(alpasim_dir: Path | None = None) -> dict[str, frozenset[str]]:
    """Return every protected eval/exam/val split individually for explicit auditing."""
    adir = alpasim_dir or resolve_alpasim_dir()
    sp = json.loads((adir / "nurec_splits_v1.json").read_text(encoding="utf-8"))["splits"]
    dev_clean = sorted(set(sp["dev"]) - set(sp["m0_20"]))
    if len(dev_clean) != 127:
        raise RuntimeError(f"Expected 127 dev_clean scenes, got {len(dev_clean)}")

    dv2_raw = json.loads((adir / "nurec_curated_train_decision_v2.json").read_text(encoding="utf-8"))
    dv2 = dv2_raw["scene_ids"] if isinstance(dv2_raw, dict) and "scene_ids" in dv2_raw else dv2_raw
    if dv2 and isinstance(dv2[0], dict):
        dv2 = [x["scene_id"] for x in dv2]

    return {
        "m0_20": frozenset(sp["m0_20"]),
        "dev_60_rem": frozenset(dev_clean[67:107]),
        "dev_sel": frozenset(dev_clean[107:127]),
        "decision_v2": frozenset(dv2),
        "val": frozenset(sp["val"]),
        "vault": frozenset(sp["vault"]),
        "val_247": frozenset(VAL_247_SCENES),
    }


def load_all_forbidden_training_ids(alpasim_dir: Path | None = None) -> frozenset[str]:
    """Union of ALL protected eval/exam/val splits (must NEVER enter training or DAgger)."""
    splits = load_protected_splits(alpasim_dir)
    out: set[str] = set()
    for s in splits.values():
        out |= set(s)
    return frozenset(out)


def assert_clean_training_scenes(
    scene_ids: Iterable[str],
    *,
    label: str = "training",
    alpasim_dir: Path | None = None,
) -> list[str]:
    """Fail closed if `scene_ids` is empty or overlaps ANY protected split."""
    uniq = sorted({s.strip() for s in scene_ids if s and s.strip()})
    if not uniq:
        raise RuntimeError(f"SPLIT GUARD FAIL ({label}): empty scene list")
    protected = load_protected_splits(alpasim_dir)
    s_set = set(uniq)
    violations: list[str] = []
    for name, fset in protected.items():
        ov = sorted(s_set & fset)
        if ov:
            violations.append(f"{name}={len(ov)} ({ov[:3]})")
    if violations:
        raise RuntimeError(f"SPLIT GUARD FAIL ({label}): overlap with protected splits: {', '.join(violations)}")
    return uniq


def assert_frozen_pool_49(
    scene_ids: Iterable[str],
    *,
    exact: bool = True,
    label: str = "pool49",
    alpasim_dir: Path | None = None,
) -> list[str]:
    """Fail closed unless `scene_ids` is clean AND equals (or is a subset of) `FROZEN_TRAIN_49_SCENES`."""
    uniq = assert_clean_training_scenes(scene_ids, label=label, alpasim_dir=alpasim_dir)
    s_set = set(uniq)
    f49 = set(FROZEN_TRAIN_49_SCENES)
    extra = sorted(s_set - f49)
    if extra:
        raise RuntimeError(f"POOL49 GUARD FAIL ({label}): scenes outside FROZEN_TRAIN_49_SCENES: {extra[:5]}")
    if exact and s_set != f49:
        missing = sorted(f49 - s_set)
        raise RuntimeError(f"POOL49 GUARD FAIL ({label}): missing {len(missing)} scenes from FROZEN_TRAIN_49: {missing[:5]}")
    return uniq


def assert_train_44_subset(
    scene_ids: Iterable[str],
    *,
    exact: bool = False,
    label: str = "train44",
    alpasim_dir: Path | None = None,
) -> list[str]:
    """Fail closed unless `scene_ids` is clean AND strictly inside `TRAIN_44_SCENES` (disjoint from INTERNAL_VAL_5)."""
    uniq = assert_clean_training_scenes(scene_ids, label=label, alpasim_dir=alpasim_dir)
    s_set = set(uniq)
    iv5 = set(INTERNAL_VAL_5_SCENES)
    t44 = set(TRAIN_44_SCENES)
    if not iv5.isdisjoint(set(HARD_5_SCENES)):
        raise RuntimeError("INTERNAL_VAL_5_SCENES must not overlap HARD_5_SCENES")
    if not (iv5.isdisjoint(t44) and (iv5 | t44) == set(FROZEN_TRAIN_49_SCENES)):
        raise RuntimeError("INTERNAL_VAL_5_SCENES and TRAIN_44_SCENES must partition FROZEN_TRAIN_49_SCENES")
    ov_iv = sorted(s_set & iv5)
    if ov_iv:
        raise RuntimeError(f"TRAIN44 GUARD FAIL ({label}): overlaps INTERNAL_VAL_5_SCENES: {ov_iv}")
    extra = sorted(s_set - t44)
    if extra:
        raise RuntimeError(f"TRAIN44 GUARD FAIL ({label}): scenes outside TRAIN_44_SCENES: {extra[:5]}")
    if exact and s_set != t44:
        missing = sorted(t44 - s_set)
        raise RuntimeError(f"TRAIN44 GUARD FAIL ({label}): missing {len(missing)} scenes from TRAIN_44: {missing[:5]}")
    return uniq


def write_frozen_train_manifest(out_path: Path, alpasim_dir: Path | None = None) -> dict[str, object]:
    """Verify and write the frozen 49-scene disjoint training manifest with SHA-256."""
    adir = alpasim_dir or resolve_alpasim_dir()
    sp = json.loads((adir / "nurec_splits_v1.json").read_text(encoding="utf-8"))["splits"]
    dev_clean_67 = frozenset(sorted(set(sp["dev"]) - set(sp["m0_20"]))[:67])
    clean = assert_clean_training_scenes(FROZEN_TRAIN_49_SCENES, label="frozen_train_49", alpasim_dir=adir)
    if len(clean) != 49:
        raise RuntimeError(f"Expected 49 frozen train scenes, got {len(clean)}")
    if not set(clean).issubset(dev_clean_67):
        raise RuntimeError("FROZEN_TRAIN_49_SCENES must be a strict subset of dev_clean[0:67]")
    top15 = assert_clean_training_scenes(TOP15_CANDIDATE_SCENES, label="top15_candidates", alpasim_dir=adir)
    if not set(top15).issubset(set(clean)):
        raise RuntimeError("TOP15_CANDIDATE_SCENES must be a subset of FROZEN_TRAIN_49_SCENES")

    payload = {
        "schema": "g55.homotopy_train_manifest.v1",
        "n_train_49": len(clean),
        "train_49_sha256": scene_list_sha256(clean),
        "train_49_scenes": clean,
        "top15_candidates": list(TOP15_CANDIDATE_SCENES),
        "val_247_sha256": scene_list_sha256(VAL_247_SCENES),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
