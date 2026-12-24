#!/bin/bash
# Parameterized, GPU-locked healthy-NVMe AlpaSim runner for Vision-to-Policy Homotopy.
# Fixes DeepSeek Catch #9: parameterized scenes, unique port/compose per GPU, flock per GPU,
# explicit USE_TELE camera spec, kick spec, dump dir, and exact scene-count verification.
#
# Usage:
#   run_homotopy_alpasim.sh <gpu_id> <run_name> <scenes_csv> <mode>
# Extra env knobs:
#   HOMOTOPY_ALPHA (1.0), HOMOTOPY_BLEND_MODE (slerp), HOMOTOPY_EXT_MODE (matched),
#   HOMOTOPY_DTYPE (fp32), HOMOTOPY_USE_TELE (0|1), HOMOTOPY_KICK_SPEC (""),
#   HOMOTOPY_CKPT (""), HOMOTOPY_DUMP_DIR (""), HOMOTOPY_DUMP_IMAGES (1),
#   HOMOTOPY_REPLAY_DIR (""), HOMOTOPY_DERANGED_DIR (""), HOMOTOPY_SELF_BLEND_KIND (norm_scale),
#   HOMOTOPY_SELF_BLEND_SCALE (0.71), HOMOTOPY_OUT_ROOT (/data/homotopy_20261218/runs)
set -euo pipefail

GPU_ID="${1:?gpu_id (0 or 1)}"
RUN_NAME="${2:?run_name}"
SCENES_CSV="${3:?comma-separated clipgt scene ids}"
MODE="${4:?homotopy driver mode}"

OUT_ROOT="${HOMOTOPY_OUT_ROOT:-/data/vision_graft_bench/runs}"
CODE_ROOT="${HOMOTOPY_CODE_ROOT:-/data/vision_graft_bench/code}"
ROOT=/data/alpasim
REPO="${HOMOTOPY_REPO:-$HOME/git/g55}"
ALP="$REPO/software/alpasim"
MANIFEST_DIR="${G55_ALPASIM_DIR:-$CODE_ROOT/manifests}"
if [ ! -f "$MANIFEST_DIR/nurec_splits_v1.json" ] || [ ! -f "$MANIFEST_DIR/nurec_curated_train_decision_v2.json" ]; then
  echo "REFUSED: pinned split manifests missing under MANIFEST_DIR=$MANIFEST_DIR (silent fallback disabled)" >&2
  exit 1
fi
OUT="$OUT_ROOT/$RUN_NAME"

# Fail-closed exam/split guard: verify pinned split manifest SHA-256 digests, validate strict canonical clipgt-<uuid>
# scene IDs (rejecting quotes/whitespace/Hydra syntax), refuse val, vault, dev_sel, and decision_v2 unless explicitly
# unlocked for a locked one-shot exam BEFORE lock/mkdir, and emit ONLY the validated canonical CSV!
SCENES_CSV=$(python3 - "$MANIFEST_DIR" "$SCENES_CSV" "$RUN_NAME" "$MODE" "$OUT_ROOT" "${HOMOTOPY_LOCK_DIR:-$OUT_ROOT}" "$GPU_ID" <<'PY'
import hashlib, json, math, os, re, sys
from pathlib import Path
mdir = Path(sys.argv[1])
run_name_arg = sys.argv[3]
mode_raw = sys.argv[4]
out_root_raw = sys.argv[5]
lock_dir_raw = sys.argv[6]
gpu_id_raw = sys.argv[7]
PINNED_MANIFESTS = {
    "nurec_splits_v1.json": "5bab344f0438dfa4a8ac642741217e358600f64cda3278950a6cd69b0b62f8d6",
    "nurec_curated_train_decision_v2.json": "c8b071fff68bac248349699632ab6351f097258d89fff0cad794fc1b9e2d30ed",
}
for mname, want_sha in PINNED_MANIFESTS.items():
    mp = mdir / mname
    if not mp.is_file():
        raise SystemExit(f"REFUSED: missing pinned manifest {mp}")
    got_sha = hashlib.sha256(mp.read_bytes()).hexdigest()
    if got_sha != want_sha:
        raise SystemExit(f"REFUSED: pinned manifest SHA-256 mismatch for {mp}: got {got_sha} != {want_sha}")
raw_tokens = [x for x in sys.argv[2].split(",")]
if not raw_tokens:
    raise SystemExit("REFUSED: empty SCENES_CSV")
canon_re = re.compile(r"\Aclipgt-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z")
bad = [tok for tok in raw_tokens if not canon_re.fullmatch(tok)]
if bad:
    raise SystemExit(f"REFUSED: noncanonical scene ID(s) in SCENES_CSV (quotes/whitespace/syntax forbidden): {bad[:5]!r}")
if len(set(raw_tokens)) != len(raw_tokens):
    raise SystemExit("REFUSED: duplicate scene IDs in SCENES_CSV")
scenes = set(raw_tokens)
sp_raw = json.loads((mdir / "nurec_splits_v1.json").read_text())
sp = sp_raw["splits"] if "splits" in sp_raw else sp_raw
allow_final_raw = os.environ.get("HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT", "")
allow_final = allow_final_raw.strip()
if allow_final == "val":
    if allow_final_raw != "val":
        raise SystemExit(f"REFUSED: noncanonical HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT={allow_final_raw!r}")
    # Bind sealed val-147 launches strictly to the 18 registered Milestone 3 arms, canonical g0/g1 shards,
    # canonical output/lock/dump/replay/deranged roots, and EXACT raw launch parameters (zero whitespace tolerance!).
    CANON_OUT_ROOT = "/data/vision_graft_bench/runs"
    CANON_CKPT_DIR = "/data/vision_graft_bench/ckpts"
    CANON_DUMP_BASE = "/data/alpasim/vision_graft_bench/dumps"
    CANON_DER_BANK = "/data/alpasim/vision_graft_bench/banks/mv_dev60_10hz_ext_bank"
    KICK_S = "t0=30,dur=8,dlat=1.5,alt_sign=1"
    DER_SHA = "8aeb004ba4c315a98d311ebe3b7cdf6da7543b9a7628a9572c3ca9375fd9de59"
    MV_SHAS = {
        "s7": (
            "7290cda337d1f2d554f09122db865aacf0eef747e459af4b282a313c65fcf409",
            f"{CANON_CKPT_DIR}/7290cda337d1f2d5_wild_mv962_6m_lswft_s7_16k_final.pt",
            "homotopy_20261218/wild_v3_out/wild_mv962_6m_lswft_s7_16k_final.pt",
        ),
        "s42": (
            "6a820ab3f10eeaa4c530b21757d6996e7b52d25e4da79bf77405e8ff88021eae",
            f"{CANON_CKPT_DIR}/6a820ab3f10eeaa4_wild_mv962_6m_lswft_s42_16k_final.pt",
            "homotopy_20261218/wild_v2_out/wild_mv962_6m_lswft_s42_16k_final.pt",
        ),
        "s1337": (
            "e1068a7a02f6d330145b0ed1027ac3143ccc94b32eab6582286c7a0895efbcf5",
            f"{CANON_CKPT_DIR}/e1068a7a02f6d330_vgb_mv962_6m_lswft_s1337_16k_final.pt",
            "vision_graft_bench/wave_a_out/vgb_mv962_6m_lswft_s1337_16k_final.pt",
        ),
    }
    RAW_SHAS = {
        "s7": (
            "e7814e001523d3f06a4649471ef883bcb7670ce6f2011890c48221fa73f687ff",
            f"{CANON_CKPT_DIR}/e7814e001523d3f0_vgb_raw962_6m_lswft_s7_16k_final.pt",
            "vision_graft_bench/wave_b_out/vgb_raw962_6m_lswft_s7_16k_final.pt",
        ),
        "s42": (
            "c0d0b0c49661095c3385d0495c2b3dd06631f572225410c6bd38d091c25f94d2",
            f"{CANON_CKPT_DIR}/c0d0b0c49661095c_vgb_raw962_6m_lswft_s42_16k_final.pt",
            "vision_graft_bench/wave_b_out/vgb_raw962_6m_lswft_s42_16k_final.pt",
        ),
        "s1337": (
            "6a22d456865c70839ce433ea80f5a362dc724de0f2626e74a4c2c6af865f2401",
            f"{CANON_CKPT_DIR}/6a22d456865c7083_vgb_raw962_6m_lswft_s1337_16k_final.pt",
            "vision_graft_bench/wave_b_out/vgb_raw962_6m_lswft_s1337_16k_final.pt",
        ),
    }
    # Tuple: (mode, alpha, ext_mode, rig_canon, use_tele, ckpt_sha, ckpt_path, gcs_ckpt, der_dir, der_sha, kick_spec, dump_ext, replay_dir)
    REG_VAL = {
        "m3_10hz_val_nom_native": ("stock_torch_fp32", 0.0, "matched", "modelview", "0", "", "", "", "", "", "", "0", ""),
        "m3_10hz_val_kick_native_live": ("stock_torch_fp32", 0.0, "matched", "modelview", "0", "", "", "", "", "", KICK_S, "0", ""),
        "m3_10hz_val_kick_native_replay": ("iface_time_replay", 1.0, "matched", "modelview", "0", "", "", "", "", "", KICK_S, "0", f"{CANON_DUMP_BASE}/m3_10hz_val_nom_native"),
    }
    for s, (sha, cpath, gcs) in MV_SHAS.items():
        REG_VAL[f"m3_10hz_val_nom_mv962_{s}"] = ("bridge_eval", 1.0, "matched", "modelview", "0", sha, cpath, gcs, "", "", "", "1", "")
        REG_VAL[f"m3_10hz_val_der_mv962_{s}"] = ("bridge_eval", 1.0, "deranged", "modelview", "0", sha, cpath, gcs, CANON_DER_BANK, DER_SHA, "", "0", "")
        REG_VAL[f"m3_10hz_val_kick_mv962_{s}_live"] = ("bridge_eval", 1.0, "matched", "modelview", "0", sha, cpath, gcs, "", "", KICK_S, "0", "")
        REG_VAL[f"m3_10hz_val_kick_mv962_{s}_replay"] = ("bridge_eval", 1.0, "replay", "modelview", "0", sha, cpath, gcs, "", "", KICK_S, "0", f"{CANON_DUMP_BASE}/m3_10hz_val_nom_mv962_{s}")
    for s, (sha, cpath, gcs) in RAW_SHAS.items():
        REG_VAL[f"m3_10hz_val_nom_raw962_{s}"] = ("bridge_eval", 1.0, "matched", "none", "1", sha, cpath, gcs, "", "", "", "0", "")
    m_rn = re.fullmatch(r"val_(m3_10hz_val_[a-z0-9_]+)_(g0|g1)", run_name_arg)
    if not m_rn or m_rn.group(1) not in REG_VAL:
        raise SystemExit(
            f"REFUSED: sealed val-147 RUN_NAME={run_name_arg!r} is not one of the 36 registered Milestone 3 canonical shards"
        )
    arm_pref, shard_half = m_rn.group(1), m_rn.group(2)
    want_gpu = "0" if shard_half == "g0" else "1"
    if gpu_id_raw != want_gpu:
        raise SystemExit(
            f"REFUSED: sealed val-147 shard {run_name_arg!r} requires exact canonical GPU_ID={want_gpu!r}, got {gpu_id_raw!r}"
        )
    if out_root_raw != CANON_OUT_ROOT:
        raise SystemExit(f"REFUSED: sealed val-147 requires exact canonical HOMOTOPY_OUT_ROOT={CANON_OUT_ROOT!r}, got {out_root_raw!r}")
    if os.path.realpath(out_root_raw) != CANON_OUT_ROOT:
        raise SystemExit(f"REFUSED: sealed val-147 HOMOTOPY_OUT_ROOT must not resolve through a symlink ({os.path.realpath(out_root_raw)!r} != {CANON_OUT_ROOT!r})")
    if lock_dir_raw != CANON_OUT_ROOT:
        raise SystemExit(f"REFUSED: sealed val-147 requires exact canonical HOMOTOPY_LOCK_DIR={CANON_OUT_ROOT!r}, got {lock_dir_raw!r}")
    if os.path.realpath(lock_dir_raw) != CANON_OUT_ROOT:
        raise SystemExit(f"REFUSED: sealed val-147 HOMOTOPY_LOCK_DIR must not resolve through a symlink ({os.path.realpath(lock_dir_raw)!r} != {CANON_OUT_ROOT!r})")
    want_out_dir = f"{CANON_OUT_ROOT}/{run_name_arg}"
    if os.path.realpath(want_out_dir) != want_out_dir:
        raise SystemExit(f"REFUSED: sealed val-147 shard directory must not resolve through a symlink ({os.path.realpath(want_out_dir)!r} != {want_out_dir!r})")
    hex64_re = re.compile(r"\A[0-9a-f]{64}\Z")
    for env_k in ("HOMOTOPY_EXPECTED_CODE_SHA256", "HOMOTOPY_EXPECTED_MANIFESTS_SHA256", "HOMOTOPY_EXPECTED_SNAPSHOT_SHA256"):
        ev_v = os.environ.get(env_k, "")
        if not hex64_re.fullmatch(ev_v):
            raise SystemExit(f"REFUSED: sealed val-147 launch requires exact 64-hex {env_k}, got {ev_v!r}")
    val_sorted = sorted(sp["val"])
    mid = (len(val_sorted) + 1) // 2
    want_half = set(val_sorted[:mid] if shard_half == "g0" else val_sorted[mid:])
    if scenes != want_half:
        raise SystemExit(
            f"REFUSED: sealed val-147 shard {run_name_arg!r} scenes do not match canonical {shard_half} assignment ({len(want_half)} scenes)"
        )
    exp_mode, exp_alpha, exp_ext, exp_rc, exp_tele, exp_ckpt, exp_ckpt_path, exp_gcs_ckpt, exp_der_dir, exp_der, exp_kick, exp_dext, exp_rep_dir = REG_VAL[arm_pref]
    got_ext = os.environ.get("HOMOTOPY_EXT_MODE", "matched")
    got_rc = os.environ.get("HOMOTOPY_RIG_CANON", "none")
    got_tele = os.environ.get("HOMOTOPY_USE_TELE", "0")
    got_cad = os.environ.get("HOMOTOPY_CADENCE", "dual_phase")
    got_kick = os.environ.get("HOMOTOPY_KICK_SPEC", "")
    got_dtype = os.environ.get("HOMOTOPY_DTYPE", "fp32")
    got_warm = os.environ.get("HOMOTOPY_WARMUP", "zero")
    got_dimg = os.environ.get("HOMOTOPY_DUMP_IMAGES", "1")
    got_dext = os.environ.get("HOMOTOPY_DUMP_EXT", "0")
    got_dspec = os.environ.get("HOMOTOPY_DUMP_EXT_SPEC", "")
    got_extra = os.environ.get("HOMOTOPY_EXTRA_CKPTS", "")
    got_alpha_raw = os.environ.get("HOMOTOPY_ALPHA", "1.0")
    allowed_alpha_strs = ("0", "0.0") if exp_alpha == 0.0 else ("1", "1.0")
    if got_alpha_raw not in allowed_alpha_strs:
        raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} HOMOTOPY_ALPHA={got_alpha_raw!r} not in exact {allowed_alpha_strs!r}")
    if got_extra != "":
        raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} forbids HOMOTOPY_EXTRA_CKPTS={got_extra!r}")
    if got_dimg != "0" or got_dext != exp_dext or got_dspec != "":
        raise SystemExit(
            f"REFUSED: sealed val-147 shard {run_name_arg!r} capture flags mismatch: "
            f"dump_images={got_dimg!r} dump_ext={got_dext!r} (want {exp_dext!r}) dump_ext_spec={got_dspec!r}"
        )
    if (mode_raw, got_ext, got_rc, got_tele, got_cad, got_kick, got_dtype, got_warm) != (
        exp_mode, exp_ext, exp_rc, exp_tele, "dual_phase", exp_kick, "fp32", "zero"
    ):
        raise SystemExit(
            f"REFUSED: sealed val-147 shard {run_name_arg!r} parameters mismatch registered Milestone 3 arm spec: "
            f"got={(mode_raw, got_ext, got_rc, got_tele, got_cad, got_kick, got_dtype, got_warm)!r} != "
            f"expected={(exp_mode, exp_ext, exp_rc, exp_tele, 'dual_phase', exp_kick, 'fp32', 'zero')!r}"
        )
    want_dump_dir = f"{CANON_DUMP_BASE}/{arm_pref}"
    got_dump_dir = os.environ.get("HOMOTOPY_DUMP_DIR", "")
    if got_dump_dir != want_dump_dir:
        raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} requires exact canonical HOMOTOPY_DUMP_DIR={want_dump_dir!r}, got {got_dump_dir!r}")
    if os.path.realpath(got_dump_dir) != want_dump_dir:
        raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} HOMOTOPY_DUMP_DIR must not resolve through a symlink ({os.path.realpath(got_dump_dir)!r} != {want_dump_dir!r})")
    got_rep_dir = os.environ.get("HOMOTOPY_REPLAY_DIR", "")
    if got_rep_dir != exp_rep_dir:
        raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} requires exact canonical HOMOTOPY_REPLAY_DIR={exp_rep_dir!r}, got {got_rep_dir!r}")
    if exp_rep_dir and os.path.realpath(got_rep_dir) != exp_rep_dir:
        raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} HOMOTOPY_REPLAY_DIR must not resolve through a symlink ({os.path.realpath(got_rep_dir)!r} != {exp_rep_dir!r})")
    got_der_dir = os.environ.get("HOMOTOPY_DERANGED_DIR", "")
    if got_der_dir != exp_der_dir:
        raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} requires exact canonical HOMOTOPY_DERANGED_DIR={exp_der_dir!r}, got {got_der_dir!r}")
    if exp_der_dir and os.path.realpath(got_der_dir) != exp_der_dir:
        raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} HOMOTOPY_DERANGED_DIR must not resolve through a symlink ({os.path.realpath(got_der_dir)!r} != {exp_der_dir!r})")
    got_exp_ckpt = os.environ.get("HOMOTOPY_EXPECTED_CKPT_SHA256", "")
    got_ckpt_path = os.environ.get("HOMOTOPY_CKPT", "")
    got_gcs_ckpt = os.environ.get("HOMOTOPY_GCS_CKPT", "")
    if exp_ckpt:
        if got_exp_ckpt != exp_ckpt:
            raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} requires exact pinned HOMOTOPY_EXPECTED_CKPT_SHA256={exp_ckpt!r}, got {got_exp_ckpt!r}")
        if got_ckpt_path != exp_ckpt_path:
            raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} requires exact canonical HOMOTOPY_CKPT={exp_ckpt_path!r}, got {got_ckpt_path!r}")
        if os.path.realpath(got_ckpt_path) != exp_ckpt_path:
            raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} HOMOTOPY_CKPT must not resolve through a symlink ({os.path.realpath(got_ckpt_path)!r} != {exp_ckpt_path!r})")
        if got_gcs_ckpt != exp_gcs_ckpt:
            raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} requires exact canonical HOMOTOPY_GCS_CKPT={exp_gcs_ckpt!r}, got {got_gcs_ckpt!r}")
    else:
        if got_ckpt_path != "" or got_exp_ckpt != "" or got_gcs_ckpt != "":
            raise SystemExit(f"REFUSED: sealed val-147 non-bridge shard {run_name_arg!r} forbids HOMOTOPY_CKPT/EXPECTED_CKPT/GCS_CKPT")
    got_exp_der = os.environ.get("HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256", "")
    if exp_der and got_exp_der != exp_der:
        raise SystemExit(f"REFUSED: sealed val-147 shard {run_name_arg!r} requires exact pinned HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256={exp_der!r}, got {got_exp_der!r}")
    if not exp_der and got_exp_der != "":
        raise SystemExit(f"REFUSED: sealed val-147 non-deranged shard {run_name_arg!r} forbids HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256")
for forbidden in ("val", "vault"):
    fset = set(sp[forbidden])
    if not fset:
        raise SystemExit(f"Protected split '{forbidden}' loaded empty!")
    if allow_final == forbidden:
        continue
    hit = sorted(scenes & fset)
    if hit:
        raise SystemExit(f"REFUSED: run_homotopy_alpasim.sh forbids protected split '{forbidden}': {hit[:5]}")
# Guard canonical sorted dev_sel (`dev_clean[107:127]`, matching split_guard.py!)
dev_clean = sorted(set(sp["dev"]) - set(sp["m0_20"]))
if len(dev_clean) != 127:
    raise SystemExit(f"Unexpected dev_clean len: {len(dev_clean)}")
dev_sel = set(dev_clean[107:127])
if scenes & dev_sel and allow_final != "dev_sel":
    raise SystemExit(f"REFUSED: run_homotopy_alpasim.sh forbids protected split 'dev_sel': {sorted(scenes & dev_sel)[:5]}")
if os.environ.get("HOMOTOPY_ALLOW_DECISION_V2", "0") != "1" and allow_final != "decision_v2":
    dv2_p = mdir / "nurec_curated_train_decision_v2.json"
    if not dv2_p.is_file():
        raise SystemExit(f"Missing decision_v2 manifest: {dv2_p}")
    dv2_raw = json.loads(dv2_p.read_text())
    if isinstance(dv2_raw, dict):
        dv2_list = dv2_raw.get("scene_ids") or dv2_raw.get("scenes") or []
    else:
        dv2_list = dv2_raw
    if dv2_list and isinstance(dv2_list[0], dict):
        dv2_list = [x["scene_id"] for x in dv2_list]
    dv2 = set(dv2_list)
    if len(dv2) < 300:
        raise SystemExit(f"decision_v2 manifest loaded unexpectedly small ({len(dv2)})")
    if scenes & dv2:
        raise SystemExit(f"REFUSED: run_homotopy_alpasim.sh forbids protected split 'decision_v2' without HOMOTOPY_ALLOW_DECISION_V2=1: {sorted(scenes & dv2)[:5]}")
print(",".join(sorted(scenes)))
PY
)
N_EXPECTED=$(python3 -c 'import sys; print(len(sys.argv[1].split(",")))' "$SCENES_CSV")

# Acquire per-shard non-blocking exclusive lock FIRST (prevents concurrent cross-GPU races on the same RUN_NAME),
# then acquire per-GPU exclusive lock so parallel waves never collide on the same card.
LOCK_DIR="${HOMOTOPY_LOCK_DIR:-$OUT_ROOT}"
mkdir -p "$LOCK_DIR" "$OUT"
SHARD_LOCK_FILE="$LOCK_DIR/.shard_${RUN_NAME}.lock"
LOCK_FILE="$LOCK_DIR/.gpu${GPU_ID}.lock"
if [ "${_HOMOTOPY_LOCK_PID:-}" != "$$" ]; then
  exec python3 - "$0" "$SHARD_LOCK_FILE" "$LOCK_FILE" "$RUN_NAME" "$@" <<'PY'
import fcntl, os, stat, sys
script_path, shard_lp, gpu_lp, run_name = sys.argv[1:5]
orig_args = sys.argv[5:]
def _open_nofollow_reg(lp: str) -> int:
    try:
        fd = os.open(lp, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o644)
    except OSError as exc:
        raise SystemExit(f"REFUSED: lock file {lp!r} must be a regular non-symlink file ({exc})")
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        raise SystemExit(f"REFUSED: lock file {lp!r} is not a regular file")
    return fd
fd_shard = _open_nofollow_reg(shard_lp)
try:
    fcntl.flock(fd_shard, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    os.close(fd_shard)
    raise SystemExit(f"REFUSED: concurrent invocation already holds exclusive lock for shard {run_name} ({shard_lp})")
fd_gpu = _open_nofollow_reg(gpu_lp)
fcntl.flock(fd_gpu, fcntl.LOCK_EX)
# Move locked FDs out of 8/9 if needed, then dup2 onto canonical inheritable FDs 8 and 9 and exec bash in the SAME PID.
if fd_shard in (8, 9):
    nfd = fcntl.fcntl(fd_shard, fcntl.F_DUPFD, 10)
    os.close(fd_shard)
    fd_shard = nfd
if fd_gpu in (8, 9):
    nfd = fcntl.fcntl(fd_gpu, fcntl.F_DUPFD, 10)
    os.close(fd_gpu)
    fd_gpu = nfd
os.dup2(fd_shard, 8)
os.close(fd_shard)
os.dup2(fd_gpu, 9)
os.close(fd_gpu)
os.set_inheritable(8, True)
os.set_inheritable(9, True)
os.environ["_HOMOTOPY_LOCK_PID"] = str(os.getpid())
os.execv("/bin/bash", ["/bin/bash", script_path, *orig_args])
PY
fi
# Unconditionally verify inherited kernel lock descriptors fd=8 (shard) & fd=9 (gpu) so forged _HOMOTOPY_LOCK_PID can NEVER bypass locks!
python3 - "$SHARD_LOCK_FILE" "$LOCK_FILE" "$RUN_NAME" <<'PY'
import fcntl, os, stat, sys
shard_lp, gpu_lp, run_name = sys.argv[1:4]
def _verify_fd_lock(fd: int, lp: str, nonblock: bool, label: str) -> None:
    try:
        st_fd = os.fstat(fd)
    except OSError as exc:
        raise SystemExit(f"REFUSED: missing or closed {label} lock descriptor fd={fd} ({exc})")
    if not stat.S_ISREG(st_fd.st_mode):
        raise SystemExit(f"REFUSED: {label} lock descriptor fd={fd} is not a regular file")
    try:
        st_p = os.lstat(lp)
    except OSError as exc:
        raise SystemExit(f"REFUSED: {label} lock file missing at {lp!r} ({exc})")
    if stat.S_ISLNK(st_p.st_mode) or not stat.S_ISREG(st_p.st_mode):
        raise SystemExit(f"REFUSED: lock file {lp!r} must be a regular non-symlink file")
    if (st_fd.st_dev, st_fd.st_ino) != (st_p.st_dev, st_p.st_ino):
        raise SystemExit(f"REFUSED: {label} lock descriptor fd={fd} does not match canonical lock file {lp!r}")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblock else 0))
    except BlockingIOError:
        raise SystemExit(f"REFUSED: concurrent invocation already holds exclusive lock for shard {run_name} ({lp})")
_verify_fd_lock(8, shard_lp, True, "shard")
_verify_fd_lock(9, gpu_lp, False, "gpu")
PY
unset _HOMOTOPY_LOCK_PID
_canon_path() {
  local p="${1:-}"
  [ -z "$p" ] && return 0
  python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$p"
}
OP_ONNX_PATH="$(_canon_path "${OP_ONNX:-/data/springbok/model.onnx}")"
OP_SLICES_PATH="$(_canon_path "${OP_SLICES:-/data/springbok/slices.json}")"
POLICY_PT_PATH="$(_canon_path "${POLICY_PT:-/data/springbok/model.swft_policy_torch.pt}")"
RAW_HOMOTOPY_CKPT="${HOMOTOPY_CKPT:-}"
RAW_HOMOTOPY_DERANGED_DIR="${HOMOTOPY_DERANGED_DIR:-}"
RAW_HOMOTOPY_REPLAY_DIR="${HOMOTOPY_REPLAY_DIR:-}"
RAW_HOMOTOPY_DUMP_DIR="${HOMOTOPY_DUMP_DIR:-}"
HOMOTOPY_CKPT="$(_canon_path "$RAW_HOMOTOPY_CKPT")"
if [ -n "${HOMOTOPY_EXTRA_CKPTS:-}" ]; then
  HOMOTOPY_EXTRA_CKPTS=$(python3 - "$HOMOTOPY_EXTRA_CKPTS" <<'PY'
import os, sys
xs = [os.path.realpath(x.strip()) for x in sys.argv[1].split(",") if x.strip()]
print(",".join(xs))
PY
)
fi
HOMOTOPY_DERANGED_DIR="$(_canon_path "$RAW_HOMOTOPY_DERANGED_DIR")"
HOMOTOPY_REPLAY_DIR="$(_canon_path "$RAW_HOMOTOPY_REPLAY_DIR")"
HOMOTOPY_DUMP_DIR="$(_canon_path "$RAW_HOMOTOPY_DUMP_DIR")"
if [ "${HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT:-}" = "val" ]; then
  if [ "$HOMOTOPY_CKPT" != "$RAW_HOMOTOPY_CKPT" ] || [ "$HOMOTOPY_DERANGED_DIR" != "$RAW_HOMOTOPY_DERANGED_DIR" ] || [ "$HOMOTOPY_REPLAY_DIR" != "$RAW_HOMOTOPY_REPLAY_DIR" ] || [ "$HOMOTOPY_DUMP_DIR" != "$RAW_HOMOTOPY_DUMP_DIR" ]; then
    echo "REFUSED: sealed val-147 canonical path resolved through a symlink after lock acquisition" >&2
    exit 1
  fi
fi
if [ -n "$HOMOTOPY_DUMP_DIR" ] && [ -n "$HOMOTOPY_REPLAY_DIR" ] && [ "$HOMOTOPY_DUMP_DIR" = "$HOMOTOPY_REPLAY_DIR" ]; then
  echo "REFUSED: HOMOTOPY_DUMP_DIR and HOMOTOPY_REPLAY_DIR resolve to the same physical path ($HOMOTOPY_DUMP_DIR)" >&2
  exit 1
fi
export HOMOTOPY_CKPT HOMOTOPY_EXTRA_CKPTS HOMOTOPY_DERANGED_DIR HOMOTOPY_REPLAY_DIR HOMOTOPY_DUMP_DIR
HF_HOME_DIR="$(_canon_path "${HF_HOME:-/scratch/hf_cache}")"
HF_HUB_CACHE_DIR="$(_canon_path "${HF_HUB_CACHE:-/scratch/hf_cache/hub}")"

# Compute complete provenance metadata (hashes ALL experiments/**/*.{py,sh} + pinned manifests + resolved external OpenPilot files + pinned V-JEPA 2 weights!)
META_JSON=$(HF_HUB_CACHE="$HF_HUB_CACHE_DIR" MANIFEST_DIR="$MANIFEST_DIR" ALP_DIR="$ALP" REPO_DIR="$REPO" OP_ONNX="$OP_ONNX_PATH" OP_SLICES="$OP_SLICES_PATH" POLICY_PT="$POLICY_PT_PATH" META_OUT_ROOT="$OUT_ROOT" META_GPU_ID="$GPU_ID" python3 - "$CODE_ROOT" "$RUN_NAME" "$MODE" "$SCENES_CSV" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
code_root, run_name, mode, scenes_csv = sys.argv[1:5]
h = hashlib.sha256()
exp_root = Path(code_root) / "experiments"
if exp_root.is_dir():
    for fp in sorted(list(exp_root.rglob("*.py")) + list(exp_root.rglob("*.sh"))):
        if "__pycache__" in fp.parts:
            continue
        rel = fp.relative_to(exp_root).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(fp.read_bytes())
alp_dir = Path(os.environ["ALP_DIR"])
repo_dir = Path(os.environ["REPO_DIR"])
op_files = [
    ("openpilot_driver/driver.py", alp_dir / "openpilot_driver" / "driver.py"),
    ("openpilot_driver/policy.py", alp_dir / "openpilot_driver" / "policy.py"),
    ("openpilot_driver/views.py", alp_dir / "openpilot_driver" / "views.py"),
    ("openpilot_model/op011.py", repo_dir / "software" / "openpilot_model" / "op011.py"),
]
h_op = hashlib.sha256()
for label, op_p in op_files:
    rp = op_p.resolve()
    if not rp.is_file():
        raise SystemExit(f"REFUSED: missing external OpenPilot file for provenance digest: {op_p} (resolved={rp})")
    h_op.update(label.encode("utf-8"))
    h_op.update(rp.read_bytes())
openpilot_code_sha = h_op.hexdigest()
def _fsha(p_str: str) -> str:
    if not p_str or not Path(p_str).is_file():
        return ""
    ch = hashlib.sha256()
    with open(p_str, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            ch.update(chunk)
    return ch.hexdigest()
ckpt = os.environ.get("HOMOTOPY_CKPT", "").strip()
ckpt_sha = _fsha(ckpt)
extra_ckpts = [x.strip() for x in os.environ.get("HOMOTOPY_EXTRA_CKPTS", "").split(",") if x.strip()]
req_scenes = sorted({x.strip() for x in scenes_csv.split(",") if x.strip()})
def _dir_content_sha(
    d_str: str,
    scene_list: list[str] | None = None,
    *,
    label: str = "directory",
    strict_complete: bool = False,
    require_readonly_dir: bool = False,
    require_readonly_files: bool = False,
) -> str:
    if not d_str:
        return ""
    import stat as _stat_dir
    base = Path(d_str)
    if strict_complete and base.is_symlink():
        raise SystemExit(f"REFUSED: required {label} directory must not be a symlink: {d_str!r}")
    if not base.is_dir():
        if strict_complete:
            raise SystemExit(f"REFUSED: missing required {label} directory: {d_str!r}")
        return ""
    if strict_complete and require_readonly_dir:
        st_b = os.lstat(base)
        if not _stat_dir.S_ISDIR(st_b.st_mode) or (st_b.st_mode & (_stat_dir.S_IWUSR | _stat_dir.S_IWGRP | _stat_dir.S_IWOTH)):
            raise SystemExit(f"REFUSED: required {label} directory {d_str!r} is not frozen read-only ({oct(st_b.st_mode)})")
    dh = hashlib.sha256()
    if scene_list is not None:
        files = [base / f"{s}.pt" for s in scene_list]
    else:
        files = sorted(base.glob("*.pt"))
        if strict_complete and not files:
            raise SystemExit(f"REFUSED: required {label} directory contains no *.pt files: {d_str!r}")
    missing: list[str] = []
    for fp in files:
        if strict_complete and fp.is_symlink():
            raise SystemExit(f"REFUSED: required {label} file must not be a symlink: {fp}")
        if not fp.is_file() or fp.stat().st_size == 0:
            missing.append(fp.name)
            if not strict_complete:
                dh.update(fp.name.encode("utf-8"))
                dh.update(b"MISSING")
            continue
        if strict_complete:
            st_f = os.lstat(fp)
            if not _stat_dir.S_ISREG(st_f.st_mode):
                raise SystemExit(f"REFUSED: required {label} file is not a regular file: {fp}")
            if require_readonly_files and (st_f.st_mode & (_stat_dir.S_IWUSR | _stat_dir.S_IWGRP | _stat_dir.S_IWOTH)):
                raise SystemExit(f"REFUSED: required {label} file {fp} is not frozen read-only ({oct(st_f.st_mode)})")
        dh.update(fp.name.encode("utf-8"))
        dh.update(_fsha(str(fp)).encode("utf-8"))
    if strict_complete and missing:
        raise SystemExit(f"REFUSED: missing or empty required {label} file(s) under {d_str!r}: {missing[:5]} (total_missing={len(missing)})")
    return dh.hexdigest()
deranged_dir = os.environ.get("HOMOTOPY_DERANGED_DIR", "").strip()
self_blend_kind = os.environ.get("HOMOTOPY_SELF_BLEND_KIND", "norm_scale").strip().lower()
if not deranged_dir and (mode == "iface_deranged" or (mode == "iface_self_blend" and self_blend_kind == "cross_scene")):
    deranged_dir = "/data/world_bottleneck/stage1_20261215/cache"
replay_dir = os.environ.get("HOMOTOPY_REPLAY_DIR", "").strip()
dump_dir = os.environ.get("HOMOTOPY_DUMP_DIR", "").strip()
allow_final_pre = os.environ.get("HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT", "")
strict_inputs = allow_final_pre == "val"
ext_mode_cur = os.environ.get("HOMOTOPY_EXT_MODE", "matched")
needs_replay_in = mode in ("iface_time_replay", "iface_identity_z") or ext_mode_cur == "replay"
needs_der_in = mode == "iface_deranged" or ext_mode_cur == "deranged"
if strict_inputs and mode in ("bridge_eval", "branch_k_lora"):
    if not ckpt or not Path(ckpt).is_file() or Path(ckpt).stat().st_size == 0 or not ckpt_sha:
        raise SystemExit(f"REFUSED: sealed val-147 bridge launch missing required checkpoint file: {ckpt!r}")
if strict_inputs and needs_replay_in and not replay_dir:
    raise SystemExit(f"REFUSED: sealed val-147 replay launch missing required HOMOTOPY_REPLAY_DIR")
if strict_inputs and needs_der_in and not deranged_dir:
    raise SystemExit(f"REFUSED: sealed val-147 deranged launch missing required HOMOTOPY_DERANGED_DIR")
deranged_dir_sha = _dir_content_sha(deranged_dir, label="deranged_dir", strict_complete=(strict_inputs and needs_der_in), require_readonly_dir=True, require_readonly_files=True) if deranged_dir else ""
replay_dir_sha = _dir_content_sha(replay_dir, req_scenes, label="replay_dir", strict_complete=(strict_inputs and needs_replay_in), require_readonly_files=False) if replay_dir else ""
VJEPA2_REV = "4aa02df83918538fc21cfaf576382fa20e489a80"
VJEPA2_SHA = "35aeab96e8513d9cc60ee08c1642dd121c86452c926ce3599b3317896a320396"
PINNED_MANIFESTS = {
    "mv962_train_scenes.txt": "1c7b6a71c0f8e02087cb95001cac904f1f6b4ee678141ff379f86fc6d4050806",
    "native_dev60_pass48_scenes.txt": "77646e2ade40359f1d9aa169a057d06c17d31749a19d72e8753d6daa74f78d24",
    "nurec_curated_train_decision_v2.json": "c8b071fff68bac248349699632ab6351f097258d89fff0cad794fc1b9e2d30ed",
    "nurec_splits_v1.json": "5bab344f0438dfa4a8ac642741217e358600f64cda3278950a6cd69b0b62f8d6",
}
mdir_p = Path(os.environ["MANIFEST_DIR"])
h_man = hashlib.sha256()
for mname, mwant in sorted(PINNED_MANIFESTS.items()):
    mp = mdir_p / mname
    if not mp.is_file():
        raise SystemExit(f"REFUSED: missing pinned manifest {mp}")
    raw_m = mp.read_bytes()
    if hashlib.sha256(raw_m).hexdigest() != mwant:
        raise SystemExit(f"REFUSED: pinned manifest SHA-256 mismatch for {mp}")
    h_man.update(mname.encode("utf-8"))
    h_man.update(raw_m)
manifests_sha = h_man.hexdigest()
code_sha = h.hexdigest()
h_snap = hashlib.sha256()
h_snap.update(b"code:")
h_snap.update(code_sha.encode("utf-8"))
h_snap.update(b"manifests:")
h_snap.update(manifests_sha.encode("utf-8"))
scr_root = Path(code_root) / "scripts"
if not scr_root.is_dir():
    raise SystemExit(f"REFUSED: missing scripts directory under CODE_ROOT={code_root}")
for sfp in sorted(list(scr_root.rglob("*.py")) + list(scr_root.rglob("*.sh"))):
    if "__pycache__" in sfp.parts:
        continue
    h_snap.update(sfp.relative_to(scr_root).as_posix().encode("utf-8"))
    h_snap.update(sfp.read_bytes())
snapshot_sha = h_snap.hexdigest()
enc_rev = ""
enc_w_sha = ""
enc_dtype = ""
need_enc = mode in ("bridge_eval", "branch_k_lora") or bool(os.environ.get("HOMOTOPY_DUMP_EXT_SPEC", "").strip())
if need_enc:
    w_p = (Path(os.environ.get("HF_HUB_CACHE", "/scratch/hf_cache/hub")) / "models--facebook--vjepa2-vitl-fpc16-256-ssv2" / "snapshots" / VJEPA2_REV / "model.safetensors").resolve()
    if not w_p.is_file():
        raise SystemExit(f"REFUSED: pinned V-JEPA 2 weights missing at {w_p}")
    got_w = _fsha(str(w_p))
    if got_w != VJEPA2_SHA:
        raise SystemExit(f"REFUSED: pinned V-JEPA 2 weights SHA mismatch: got {got_w} != {VJEPA2_SHA}")
    enc_rev = VJEPA2_REV
    enc_w_sha = got_w
    enc_dtype = "fp16"
meta = {
    "run_name": run_name,
    "gpu_id": os.environ.get("META_GPU_ID", ""),
    "mode": mode,
    "alpha": float(os.environ.get("HOMOTOPY_ALPHA", "1.0")),
    "blend_mode": os.environ.get("HOMOTOPY_BLEND_MODE", "slerp"),
    "ext_mode": os.environ.get("HOMOTOPY_EXT_MODE", "matched"),
    "cadence": os.environ.get("HOMOTOPY_CADENCE", "dual_phase"),
    "flow_steps": int(os.environ.get("HOMOTOPY_FLOW_STEPS", "4")),
    "flow_sigma": float(os.environ.get("HOMOTOPY_FLOW_SIGMA", "0.0")),
    "flow_k": int(os.environ.get("HOMOTOPY_FLOW_K", "1")),
    "rig_canon": os.environ.get("HOMOTOPY_RIG_CANON", "none"),
    "dtype": os.environ.get("HOMOTOPY_DTYPE", "fp32"),
    "use_tele": os.environ.get("HOMOTOPY_USE_TELE", "0") == "1",
    "warmup": os.environ.get("HOMOTOPY_WARMUP", "zero"),
    "native_delay_ticks": int(os.environ.get("HOMOTOPY_NATIVE_DELAY_TICKS", "0")),
    "kick_spec": os.environ.get("HOMOTOPY_KICK_SPEC", ""),
    "deranged_dir": deranged_dir,
    "deranged_dir_sha256": deranged_dir_sha,
    "replay_dir": replay_dir,
    "replay_dir_sha256": replay_dir_sha,
    "dump_dir": dump_dir,
    "dump_dir_sha256": "",
    "results_summary_sha256": "",
    "dump_images": os.environ.get("HOMOTOPY_DUMP_IMAGES", "1") == "1",
    "dump_ext": os.environ.get("HOMOTOPY_DUMP_EXT", "0") == "1",
    "dump_ext_spec": os.environ.get("HOMOTOPY_DUMP_EXT_SPEC", "").strip(),
    "self_blend_kind": self_blend_kind,
    "self_blend_scale": float(os.environ.get("HOMOTOPY_SELF_BLEND_SCALE", "0.71")),
    "ckpt_path": ckpt,
    "gcs_ckpt": os.environ.get("HOMOTOPY_GCS_CKPT", ""),
    "ckpt_sha256": ckpt_sha,
    "extra_ckpts_sha256": [_fsha(p) for p in extra_ckpts],
    "policy_pt_sha256": _fsha(os.environ.get("POLICY_PT", "/data/springbok/model.swft_policy_torch.pt")),
    "onnx_sha256": _fsha(os.environ.get("OP_ONNX", "/data/springbok/model.onnx")),
    "slices_sha256": _fsha(os.environ.get("OP_SLICES", "/data/springbok/slices.json")),
    "encoder_revision": enc_rev,
    "encoder_weights_sha256": enc_w_sha,
    "encoder_dtype": enc_dtype,
    "code_sha256": code_sha,
    "manifests_sha256": manifests_sha,
    "snapshot_sha256": snapshot_sha,
    "openpilot_code_sha256": openpilot_code_sha,
    "scenes": req_scenes,
}
allow_final_meta = os.environ.get("HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT", "").strip()
exp_code = os.environ.get("HOMOTOPY_EXPECTED_CODE_SHA256", "").strip()
if meta["cadence"] not in ("dual_phase", "single_phase"):
    raise SystemExit(f"REFUSED: invalid HOMOTOPY_CADENCE={meta['cadence']!r} (expected 'dual_phase' or 'single_phase')")
if allow_final_meta == "val" and not exp_code:
    raise SystemExit("REFUSED: sealed val-147 requires non-empty HOMOTOPY_EXPECTED_CODE_SHA256")
if exp_code and meta["code_sha256"] != exp_code:
    raise SystemExit(f"REFUSED: code_sha256 mismatch before launch: got {meta['code_sha256']} != expected {exp_code}")
exp_man = os.environ.get("HOMOTOPY_EXPECTED_MANIFESTS_SHA256", "").strip()
if allow_final_meta == "val" and not exp_man:
    raise SystemExit("REFUSED: sealed val-147 requires non-empty HOMOTOPY_EXPECTED_MANIFESTS_SHA256")
if exp_man and meta["manifests_sha256"] != exp_man:
    raise SystemExit(f"REFUSED: manifests_sha256 mismatch before launch: got {meta['manifests_sha256']} != expected {exp_man}")
exp_snap = os.environ.get("HOMOTOPY_EXPECTED_SNAPSHOT_SHA256", "").strip()
if allow_final_meta == "val" and not exp_snap:
    raise SystemExit("REFUSED: sealed val-147 requires non-empty HOMOTOPY_EXPECTED_SNAPSHOT_SHA256")
if exp_snap and meta["snapshot_sha256"] != exp_snap:
    raise SystemExit(f"REFUSED: snapshot_sha256 mismatch before launch: got {meta['snapshot_sha256']} != expected {exp_snap}")
exp_op = os.environ.get("HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256", "").strip()
if allow_final_meta == "val" and not exp_op:
    raise SystemExit("REFUSED: sealed val-147 requires non-empty HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256")
if exp_op and meta["openpilot_code_sha256"] != exp_op:
    raise SystemExit(f"REFUSED: openpilot_code_sha256 mismatch before launch: got {meta['openpilot_code_sha256']} != expected {exp_op}")
if allow_final_meta == "val":
    import ast as _ast_g2, re as _re_g2
    g2_p = Path(code_root) / "results" / "gate2_cpu_invariants.json"
    if not g2_p.is_file():
        raise SystemExit(f"REFUSED: sealed val-147 requires Gate 2 approval artifact at {g2_p}")
    g2 = json.loads(g2_p.read_text(encoding="utf-8"))
    g2_rc = g2.get("pytest_returncode")
    if type(g2_rc) is not int or g2_rc != 0:
        raise SystemExit(f"REFUSED: Gate 2 artifact {g2_p} did not pass (pytest_returncode={g2_rc!r})")
    _hex64_lo = _re_g2.compile(r"\A[0-9a-f]{64}\Z")
    for g2_k in ("code_sha256", "manifests_sha256", "snapshot_sha256", "openpilot_code_sha256"):
        g2_v = g2.get(g2_k)
        if not isinstance(g2_v, str) or not _hex64_lo.fullmatch(g2_v) or g2_v != meta[g2_k]:
            raise SystemExit(f"REFUSED: Gate 2 artifact {g2_p} {g2_k}={g2_v!r} != live {meta[g2_k]!r}")
    tf_p = Path(code_root) / "experiments" / "vision_bridge_bench" / "tests" / "test_homotopy_invariants.py"
    if not tf_p.is_file():
        raise SystemExit(f"REFUSED: missing Gate 2 test suite at {tf_p}")
    tree = _ast_g2.parse(tf_p.read_text(encoding="utf-8"), filename=str(tf_p))
    exp_tests = {n.name for n in tree.body if isinstance(n, (_ast_g2.FunctionDef, _ast_g2.AsyncFunctionDef)) and n.name.startswith("test_")}
    got_tests = g2.get("pytest_test_names")
    got_cnt = g2.get("pytest_tests_executed")
    if (
        not isinstance(got_tests, list)
        or not all(isinstance(x, str) and x for x in got_tests)
        or len(got_tests) != len(set(got_tests))
        or set(got_tests) != exp_tests
        or type(got_cnt) is not int
        or got_cnt != len(exp_tests)
    ):
        raise SystemExit(f"REFUSED: Gate 2 artifact {g2_p} missing full-suite test evidence (expected {len(exp_tests)} tests)")
    # Require immutable read-only complete 18-arm upfront preflight receipt BEFORE consuming any sealed val-147 scene!
    import stat as _stat_pf
    pf_p = Path(os.environ["META_OUT_ROOT"]) / f".m3_val147_preflight_{meta['snapshot_sha256'][:16]}.json"
    if pf_p.is_symlink() or not os.path.lexists(pf_p) or os.path.realpath(str(pf_p)) != os.path.abspath(str(pf_p)):
        raise SystemExit(
            f"REFUSED: sealed val-147 requires completed upfront 18-arm preflight receipt at {pf_p} "
            f"(run eval_cube_alpasim.py --preflight-val147 first)"
        )
    st_pf = os.lstat(pf_p)
    if not _stat_pf.S_ISREG(st_pf.st_mode) or (st_pf.st_mode & (_stat_pf.S_IWUSR | _stat_pf.S_IWGRP | _stat_pf.S_IWOTH)):
        raise SystemExit(f"REFUSED: sealed val-147 preflight receipt {pf_p} must be a read-only regular file ({oct(st_pf.st_mode)})")
    pf_rec = json.loads(pf_p.read_text(encoding="utf-8"))
    if pf_rec.get("preflight_ok") is not True:
        raise SystemExit(f"REFUSED: sealed val-147 preflight receipt {pf_p} has preflight_ok={pf_rec.get('preflight_ok')!r}")
    for pf_k, pf_want in (
        ("code_sha256", meta["code_sha256"]),
        ("manifests_sha256", meta["manifests_sha256"]),
        ("snapshot_sha256", meta["snapshot_sha256"]),
        ("openpilot_code_sha256", meta["openpilot_code_sha256"]),
        ("deranged_bank_sha256", "8aeb004ba4c315a98d311ebe3b7cdf6da7543b9a7628a9572c3ca9375fd9de59"),
    ):
        if pf_rec.get(pf_k) != pf_want:
            raise SystemExit(f"REFUSED: sealed val-147 preflight receipt {pf_p} {pf_k}={pf_rec.get(pf_k)!r} != {pf_want!r}")
    for pf_nk, pf_nwant in (("n_ckpts_verified", 6), ("n_val_usdzs_verified", 147), ("n_registered_arms", 18)):
        if type(pf_rec.get(pf_nk)) is not int or pf_rec.get(pf_nk) != pf_nwant:
            raise SystemExit(f"REFUSED: sealed val-147 preflight receipt {pf_p} {pf_nk}={pf_rec.get(pf_nk)!r} != {pf_nwant}")
    # Authenticate sealed replay inputs against the completed, fully frozen nominal shard BEFORE stamping .sealed_exam!
    if needs_replay_in:
        import stat as _stat_rep
        PINNED_ONNX_NOM = "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"
        PINNED_SLICES_NOM = "9ef1c9ddf8eb143c05b91973a0f13dc157a24987640928d57ac5c870efa61d52"
        def _strict_eq_rep(a, b):
            if type(a) is not type(b):
                return False
            if isinstance(a, list):
                return len(a) == len(b) and all(_strict_eq_rep(x, y) for x, y in zip(a, b))
            if isinstance(a, dict):
                return a.keys() == b.keys() and all(_strict_eq_rep(a[k], b[k]) for k in a)
            return a == b
        shard_half = run_name.rsplit("_", 1)[-1]
        nom_arm_name = Path(replay_dir).name
        exp_nom_run_name = f"val_{nom_arm_name}_{shard_half}"
        nom_dir = Path(os.environ["META_OUT_ROOT"]) / exp_nom_run_name
        nom_meta_p = nom_dir / "run_meta.json"
        if nom_dir.is_symlink() or (nom_dir.exists() and os.path.realpath(str(nom_dir)) != str(nom_dir)):
            raise SystemExit(f"REFUSED: paired nominal shard directory must not resolve through a symlink: {nom_dir}")
        if not nom_meta_p.is_file():
            raise SystemExit(
                f"REFUSED: sealed replay launch requires completed nominal shard metadata at {nom_meta_p} before launch"
            )
        if os.path.realpath(str(nom_dir)) != str(nom_dir):
            raise SystemExit(f"REFUSED: paired nominal shard directory must not resolve through a symlink: {nom_dir}")
        for sub_nd in (nom_dir / "sim", nom_dir / "sim" / "aggregate", nom_dir / "sim" / "rollouts"):
            if sub_nd.is_symlink() or not sub_nd.is_dir() or os.path.realpath(str(sub_nd)) != str(sub_nd):
                raise SystemExit(f"REFUSED: paired nominal shard subdir missing or resolves through a symlink: {sub_nd}")
        for req_nom_f in (nom_dir / ".sealed_exam", nom_meta_p, nom_dir / "driver.log", nom_dir / "alpasim_wizard.log"):
            if req_nom_f.is_symlink() or not req_nom_f.is_file():
                raise SystemExit(f"REFUSED: paired nominal shard missing or symlinked sealed artifact {req_nom_f}")
            st_nf = os.lstat(req_nom_f)
            if not _stat_rep.S_ISREG(st_nf.st_mode) or (st_nf.st_mode & (_stat_rep.S_IWUSR | _stat_rep.S_IWGRP | _stat_rep.S_IWOTH)):
                raise SystemExit(f"REFUSED: paired nominal shard artifact {req_nom_f} is not frozen read-only ({oct(st_nf.st_mode)})")
        if (nom_dir / "run_meta.json.pending").exists() or (nom_dir / "run_meta.json.pending").is_symlink():
            raise SystemExit(f"REFUSED: paired nominal shard has stale run_meta.json.pending in {nom_dir}")
        nom_roll_dir = nom_dir / "sim" / "rollouts"
        def _walk_err_rep(exc):
            raise SystemExit(f"REFUSED: unreadable paired nominal rollout directory during residual check: {exc}")
        for _rd, _ds, _fs in os.walk(nom_roll_dir, followlinks=False, onerror=_walk_err_rep):
            for _nm in _ds + _fs:
                _ep = Path(_rd) / _nm
                if _ep.is_symlink():
                    raise SystemExit(f"REFUSED: paired nominal shard contains symlink inside sim/rollouts ({_ep})")
                if _nm == "rollout.asl":
                    raise SystemExit(f"REFUSED: paired nominal shard has uncleaned transient rollout.asl ({_ep})")
        nom_m = json.loads(nom_meta_p.read_text(encoding="utf-8"))
        nom_res_p = nom_dir / "sim" / "aggregate" / "results-summary.json"
        if nom_res_p.is_symlink() or not nom_res_p.is_file():
            raise SystemExit(f"REFUSED: paired nominal shard missing results-summary.json at {nom_res_p}")
        nom_res_raw = nom_res_p.read_bytes()
        nom_res_sha = hashlib.sha256(nom_res_raw).hexdigest()
        if nom_m.get("results_summary_sha256") != nom_res_sha:
            raise SystemExit(f"REFUSED: paired nominal shard results_summary_sha256 mismatch at {nom_res_p}")
        nom_res_data = json.loads(nom_res_raw.decode("utf-8"))
        nom_rollouts = nom_res_data.get("rollouts")
        if not isinstance(nom_rollouts, list):
            raise SystemExit(f"REFUSED: paired nominal shard results-summary.json missing rollouts list at {nom_res_p}")
        nom_got_scenes = [str(x.get("clipgt_id", "")) for x in nom_rollouts if isinstance(x, dict)]
        if len(nom_got_scenes) != len(nom_rollouts) or len(nom_got_scenes) != len(set(nom_got_scenes)) or sorted(nom_got_scenes) != req_scenes:
            raise SystemExit(
                f"REFUSED: paired nominal shard results-summary.json rollouts mismatch requested scenes ({len(nom_got_scenes)} vs {len(req_scenes)}) at {nom_res_p}"
            )
        is_nat_nom = nom_arm_name == "m3_10hz_val_nom_native"
        exp_nom_fields = {
            "run_name": exp_nom_run_name,
            "gpu_id": meta["gpu_id"],
            "mode": "stock_torch_fp32" if is_nat_nom else "bridge_eval",
            "alpha": 0.0 if is_nat_nom else 1.0,
            "blend_mode": meta["blend_mode"],
            "ext_mode": "matched",
            "cadence": "dual_phase",
            "flow_steps": meta["flow_steps"],
            "flow_sigma": meta["flow_sigma"],
            "flow_k": meta["flow_k"],
            "rig_canon": "modelview",
            "dtype": "fp32",
            "use_tele": False,
            "warmup": "zero",
            "kick_spec": "",
            "deranged_dir": "",
            "deranged_dir_sha256": "",
            "replay_dir": "",
            "replay_dir_sha256": "",
            "dump_dir": replay_dir,
            "dump_images": False,
            "dump_ext": False if is_nat_nom else True,
            "dump_ext_spec": "",
            "self_blend_kind": meta["self_blend_kind"],
            "self_blend_scale": meta["self_blend_scale"],
            "ckpt_path": "" if is_nat_nom else meta["ckpt_path"],
            "gcs_ckpt": "" if is_nat_nom else meta["gcs_ckpt"],
            "ckpt_sha256": "" if is_nat_nom else meta["ckpt_sha256"],
            "extra_ckpts_sha256": [],
            "onnx_sha256": PINNED_ONNX_NOM if is_nat_nom else meta["onnx_sha256"],
            "slices_sha256": PINNED_SLICES_NOM if is_nat_nom else meta["slices_sha256"],
            "encoder_revision": "" if is_nat_nom else meta["encoder_revision"],
            "encoder_weights_sha256": "" if is_nat_nom else meta["encoder_weights_sha256"],
            "encoder_dtype": "" if is_nat_nom else meta["encoder_dtype"],
            "policy_pt_sha256": meta["policy_pt_sha256"],
            "code_sha256": meta["code_sha256"],
            "manifests_sha256": meta["manifests_sha256"],
            "snapshot_sha256": meta["snapshot_sha256"],
            "openpilot_code_sha256": meta["openpilot_code_sha256"],
            "scenes": req_scenes,
        }
        for fk, want_v in exp_nom_fields.items():
            if fk not in nom_m or not _strict_eq_rep(nom_m[fk], want_v):
                raise SystemExit(
                    f"REFUSED: sealed replay nominal shard {nom_meta_p} {fk}={nom_m.get(fk)!r} != expected {want_v!r}"
                )
        for sid_rf in req_scenes:
            rf_p = Path(replay_dir) / f"{sid_rf}.pt"
            if rf_p.is_symlink() or not rf_p.is_file():
                raise SystemExit(f"REFUSED: paired nominal replay dump missing or symlinked: {rf_p}")
            st_rf = os.lstat(rf_p)
            if not _stat_rep.S_ISREG(st_rf.st_mode) or (st_rf.st_mode & (_stat_rep.S_IWUSR | _stat_rep.S_IWGRP | _stat_rep.S_IWOTH)):
                raise SystemExit(f"REFUSED: paired nominal replay dump {rf_p} is not frozen read-only ({oct(st_rf.st_mode)})")
        want_nom_dsha = nom_m.get("dump_dir_sha256")
        if not isinstance(want_nom_dsha, str) or not _hex64_lo.fullmatch(want_nom_dsha) or replay_dir_sha != want_nom_dsha:
            raise SystemExit(
                f"REFUSED: sealed replay_dir_sha256={replay_dir_sha!r} != authenticated nominal dump_dir_sha256={want_nom_dsha!r} ({nom_meta_p})"
            )
exp_ckpt = os.environ.get("HOMOTOPY_EXPECTED_CKPT_SHA256", "").strip().lower()
if exp_ckpt and meta["ckpt_sha256"].lower() != exp_ckpt:
    raise SystemExit(f"REFUSED: ckpt_sha256 mismatch before launch: got {meta['ckpt_sha256']} != expected {exp_ckpt}")
exp_der = os.environ.get("HOMOTOPY_EXPECTED_DERANGED_DIR_SHA256", "").strip().lower()
if exp_der and meta["deranged_dir_sha256"].lower() != exp_der:
    raise SystemExit(
        f"REFUSED: deranged_dir_sha256 mismatch before launch: got {meta['deranged_dir_sha256']} != expected {exp_der}"
    )
print(json.dumps(meta, sort_keys=True))
PY
)

IS_SEALED_EXAM=0
if [ -n "${HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT:-}" ]; then
  IS_SEALED_EXAM=1
  if [ "${HOMOTOPY_FORCE:-0}" = "1" ]; then
    echo "REFUSED: HOMOTOPY_FORCE=1 is forbidden on sealed one-shot exam split (${HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT})" >&2
    exit 1
  fi
fi

# Persistent sealed-output protection (independent of current invocation's flags!):
# Any existing shard marked with .sealed_exam OR containing run_meta.json with sealed split scenes
# MUST NEVER be deleted, truncated, or overwritten by a non-sealed invocation reusing RUN_NAME.
if [ "$IS_SEALED_EXAM" = "0" ]; then
  if [ -e "$OUT/.sealed_exam" ]; then
    echo "REFUSED: $OUT contains persistent sealed exam sentinel (.sealed_exam); non-sealed invocation refused" >&2
    exit 1
  fi
  if [ -f "$OUT/run_meta.json" ]; then
    python3 - "$MANIFEST_DIR" "$OUT/run_meta.json" <<'PY'
import json, sys
from pathlib import Path
mdir = Path(sys.argv[1])
old_m = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
old_scenes = set(str(x) for x in old_m.get("scenes", []))
if old_scenes:
    sp_raw = json.loads((mdir / "nurec_splits_v1.json").read_text(encoding="utf-8"))
    sp = sp_raw["splits"] if "splits" in sp_raw else sp_raw
    dev_clean = sorted(set(sp["dev"]) - set(sp["m0_20"]))
    dev_sel = set(dev_clean[107:127])
    dv2_raw = json.loads((mdir / "nurec_curated_train_decision_v2.json").read_text(encoding="utf-8"))
    dv2_list = dv2_raw.get("scene_ids") or dv2_raw.get("scenes") or [] if isinstance(dv2_raw, dict) else dv2_raw
    if dv2_list and isinstance(dv2_list[0], dict):
        dv2_list = [x["scene_id"] for x in dv2_list]
    sealed = set(sp["val"]) | set(sp["vault"]) | dev_sel | set(dv2_list)
    hit = sorted(old_scenes & sealed)
    if hit:
        raise SystemExit(
            f"REFUSED: {sys.argv[2]} belongs to sealed exam evidence ({hit[:3]}); non-sealed invocation refused"
        )
PY
  fi
fi

if [ -f "$OUT/sim/aggregate/results-summary.json" ] && [ -f "$OUT/run_meta.json" ] && [ "${HOMOTOPY_FORCE:-0}" != "1" ]; then
  if python3 - "$OUT/sim/aggregate/results-summary.json" "$OUT/run_meta.json" "$N_EXPECTED" "$META_JSON" "$OUT" "$IS_SEALED_EXAM" <<'PY' 2>/dev/null
import hashlib, json, os, stat, sys
from pathlib import Path
PINNED_POLICY_PT_SHA = "169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8"
PINNED_ONNX_SHA = "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"
PINNED_SLICES_SHA = "9ef1c9ddf8eb143c05b91973a0f13dc157a24987640928d57ac5c870efa61d52"
res_p = Path(sys.argv[1])
meta_p = Path(sys.argv[2])
out_d = Path(sys.argv[5])
is_sealed = sys.argv[6] == "1"
d = json.load(open(res_p))
old_m = json.load(open(meta_p))
new_m = json.loads(sys.argv[4])
got_scenes = sorted(x["clipgt_id"] for x in d["rollouts"])
if not (len(got_scenes) == len(set(got_scenes)) == int(sys.argv[3])):
    raise SystemExit("duplicate or wrong rollout count")
if got_scenes != sorted(new_m["scenes"]):
    raise SystemExit("rollout scene IDs do not match requested scenes")
if old_m.get("policy_pt_sha256") != PINNED_POLICY_PT_SHA or new_m.get("policy_pt_sha256") != PINNED_POLICY_PT_SHA:
    raise SystemExit("policy_pt_sha256 does not match pinned Springbok policy")
if new_m.get("mode") in ("stock_onnx", "stock_torch_fp32"):
    if old_m.get("onnx_sha256") != PINNED_ONNX_SHA or old_m.get("slices_sha256") != PINNED_SLICES_SHA:
        raise SystemExit("onnx/slices SHA does not match pinned Springbok native model")
def _strict_eq(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_eq(a[k], b[k]) for k in a)
    return a == b
for k in ("run_name", "gpu_id", "mode", "alpha", "blend_mode", "ext_mode", "cadence", "flow_steps", "flow_sigma", "flow_k", "rig_canon", "dtype", "use_tele", "warmup", "kick_spec", "deranged_dir", "deranged_dir_sha256", "replay_dir", "replay_dir_sha256", "dump_dir", "dump_images", "dump_ext", "dump_ext_spec", "self_blend_kind", "self_blend_scale", "ckpt_path", "gcs_ckpt", "ckpt_sha256", "extra_ckpts_sha256", "policy_pt_sha256", "onnx_sha256", "slices_sha256", "encoder_revision", "encoder_weights_sha256", "encoder_dtype", "code_sha256", "manifests_sha256", "snapshot_sha256", "openpilot_code_sha256", "scenes"):
    if k not in old_m or not _strict_eq(old_m[k], new_m[k]):
        raise SystemExit(f"mismatch on {k}")
if is_sealed:
    if res_p.is_symlink() or not res_p.is_file():
        raise SystemExit("sealed results-summary.json missing or symlinked")
    for req_f in (out_d / ".sealed_exam", meta_p, out_d / "driver.log", out_d / "alpasim_wizard.log"):
        if req_f.is_symlink() or not req_f.is_file():
            raise SystemExit(f"sealed artifact missing or symlinked: {req_f}")
        st = os.lstat(req_f)
        if not stat.S_ISREG(st.st_mode) or (st.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)):
            raise SystemExit(f"sealed artifact not frozen read-only: {req_f}")
    if (out_d / "run_meta.json.pending").exists() or (out_d / "run_meta.json.pending").is_symlink():
        raise SystemExit("stale run_meta.json.pending present in sealed shard")
    roll_d = out_d / "sim" / "rollouts"
    for sub_od in (out_d / "sim", out_d / "sim" / "aggregate", roll_d):
        if sub_od.is_symlink() or not sub_od.is_dir() or os.path.realpath(str(sub_od)) != str(sub_od):
            raise SystemExit(f"sealed subdir missing or symlinked: {sub_od}")
    def _walk_err_skip(exc):
        raise SystemExit(f"unreadable sealed rollout dir: {exc}")
    for _rd, _ds, _fs in os.walk(roll_d, followlinks=False, onerror=_walk_err_skip):
        for _nm in _ds + _fs:
            _ep = Path(_rd) / _nm
            if _ep.is_symlink():
                raise SystemExit(f"unexpected symlink inside sealed sim/rollouts: {_ep}")
            if _nm == "rollout.asl":
                raise SystemExit(f"uncleaned transient rollout.asl present: {_ep}")
cur_res_sha = hashlib.sha256(res_p.read_bytes()).hexdigest()
if not (old_m.get("results_summary_sha256") and old_m.get("results_summary_sha256") == cur_res_sha):
    raise SystemExit("results_summary_sha256 mismatch")
if new_m.get("dump_dir"):
    dd = Path(new_m["dump_dir"])
    dh = hashlib.sha256()
    for sid in new_m["scenes"]:
        fp = dd / f"{sid}.pt"
        if fp.is_symlink() or not fp.is_file():
            raise SystemExit(f"missing or symlinked dump file for {sid}")
        if is_sealed:
            st_d = os.lstat(fp)
            if not stat.S_ISREG(st_d.st_mode) or (st_d.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)):
                raise SystemExit(f"sealed dump not frozen read-only for {sid}")
        dh.update(fp.name.encode("utf-8"))
        ch = hashlib.sha256()
        with fp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                ch.update(chunk)
        dh.update(ch.hexdigest().encode("utf-8"))
    cur_dump_sha = dh.hexdigest()
    if not (old_m.get("dump_dir_sha256") and old_m.get("dump_dir_sha256") == cur_dump_sha):
        raise SystemExit("dump content hash mismatch")
PY
  then
    echo "[SKIP] $RUN_NAME already complete with matching run_meta.json ($N_EXPECTED scenes)"
    exit 0
  elif [ "$IS_SEALED_EXAM" = "1" ]; then
    echo "REFUSED: conflicting prior sealed exam artifacts exist under $OUT (one-shot exam refuses overwrite/deletion)" >&2
    exit 1
  fi
fi

if [ "$IS_SEALED_EXAM" = "1" ]; then
  # Sealed one-shot exam MUST fail closed if $OUT is unreadable, symlinked, or contains ANY pre-existing
  # file/dir (including driver.log, alpasim_wizard.log, run_meta.json, run_meta.json.pending, or sim/).
  python3 - "$OUT" <<'PY'
import os, sys
from pathlib import Path
out_p = Path(sys.argv[1])
if out_p.is_symlink() or os.path.realpath(str(out_p)) != os.path.abspath(str(out_p)):
    raise SystemExit(f"REFUSED: sealed exam shard directory resolves through a symlink: {out_p}")
try:
    entries = list(os.scandir(out_p))
except OSError as exc:
    raise SystemExit(f"REFUSED: cannot inspect sealed exam shard directory {out_p} before launch ({exc})")
if entries:
    raise SystemExit(f"REFUSED: partial or conflicting sealed exam artifacts already exist under {out_p} (refusing deletion/truncation)")
PY
  if [ -n "${HOMOTOPY_DUMP_DIR:-}" ]; then
    python3 - "$HOMOTOPY_DUMP_DIR" "$SCENES_CSV" <<'PY'
import os, sys
from pathlib import Path
dd = Path(sys.argv[1])
if dd.is_symlink() or (os.path.lexists(dd) and os.path.realpath(str(dd)) != os.path.abspath(str(dd))):
    raise SystemExit(f"REFUSED: sealed exam dump directory must not resolve through a symlink: {dd}")
if os.path.lexists(dd) and not dd.is_dir():
    raise SystemExit(f"REFUSED: sealed exam dump path exists as a non-directory: {dd}")
for anc in dd.parents:
    if os.path.lexists(anc) and not anc.is_dir():
        raise SystemExit(f"REFUSED: sealed exam dump ancestor is not a directory: {anc}")
if dd.is_dir():
    existing = [sid for sid in sorted({x.strip() for x in sys.argv[2].split(",") if x.strip()}) if os.path.lexists(dd / f"{sid}.pt")]
    if existing:
        raise SystemExit(
            f"REFUSED: conflicting sealed exam dump files already exist under {dd} (refusing deletion): {existing[:5]}"
        )
    probe_dir = dd
else:
    probe_dir = next((anc for anc in dd.parents if os.path.lexists(anc)), None)
    if probe_dir is None or not probe_dir.is_dir():
        raise SystemExit(f"REFUSED: sealed exam dump directory has no usable existing ancestor: {dd}")
probe_p = probe_dir / f".preflight_write_probe.{os.getpid()}"
try:
    pfd = os.open(str(probe_p), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    os.close(pfd)
    os.unlink(str(probe_p))
except OSError as exc:
    raise SystemExit(f"REFUSED: sealed exam dump destination {probe_dir} is not writable before launch ({exc})")
PY
  fi
else
  # Non-sealed dev runs: invalidate stale outputs AND stale scene dumps BEFORE starting a replacement evaluation;
  # only publish run_meta.json AFTER rollout and fresh dump verification pass.
  rm -f "$OUT/run_meta.json" "$OUT/run_meta.json.pending" "$OUT/sim/aggregate/results-summary.json"
  if [ -n "${HOMOTOPY_DUMP_DIR:-}" ]; then
    python3 - "$HOMOTOPY_DUMP_DIR" "$SCENES_CSV" <<'PY'
import sys
from pathlib import Path
dd = Path(sys.argv[1])
if dd.is_dir():
    for sid in {x.strip() for x in sys.argv[2].split(",") if x.strip()}:
        fp = dd / f"{sid}.pt"
        if fp.is_file():
            fp.unlink()
PY
  fi
fi

# Enforce pinned frozen Springbok policy (+ ONNX/slices for Native modes) BEFORE stamping .sealed_exam
# or writing run_meta.json.pending (prevents a bad weight preflight from permanently locking a clean sealed shard)!
python3 - "$META_JSON" <<'PY'
import json, sys
PINNED_POLICY_PT_SHA = "169bda3e8d8fdfae495d64e65118dcd5a0d8f8f488e45e47505e919be009fbc8"
PINNED_ONNX_SHA = "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"
PINNED_SLICES_SHA = "9ef1c9ddf8eb143c05b91973a0f13dc157a24987640928d57ac5c870efa61d52"
meta = json.loads(sys.argv[1])
if meta.get("policy_pt_sha256") != PINNED_POLICY_PT_SHA:
    raise SystemExit(
        f"REFUSED: policy_pt_sha256={meta.get('policy_pt_sha256')!r} != pinned Springbok policy {PINNED_POLICY_PT_SHA!r}"
    )
if meta.get("mode") in ("stock_onnx", "stock_torch_fp32"):
    if meta.get("onnx_sha256") != PINNED_ONNX_SHA:
        raise SystemExit(f"REFUSED: onnx_sha256={meta.get('onnx_sha256')!r} != pinned {PINNED_ONNX_SHA!r}")
    if meta.get("slices_sha256") != PINNED_SLICES_SHA:
        raise SystemExit(f"REFUSED: slices_sha256={meta.get('slices_sha256')!r} != pinned {PINNED_SLICES_SHA!r}")
PY

if [ "$IS_SEALED_EXAM" = "1" ]; then
  # Atomically stamp persistent read-only .sealed_exam sentinel (O_CREAT | O_EXCL) ONLY AFTER all preflight checks pass!
  python3 - "$OUT/.sealed_exam" "$HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT" "$RUN_NAME" "$SCENES_CSV" <<'PY'
import json, os, sys
from pathlib import Path
sp = Path(sys.argv[1])
payload = (json.dumps({"sealed_split": sys.argv[2], "run_name": sys.argv[3], "n_scenes": len(sys.argv[4].split(","))}, sort_keys=True) + "\n").encode("utf-8")
fd = os.open(str(sp), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
with os.fdopen(fd, "wb") as fh:
    fh.write(payload)
    fh.flush()
    os.fsync(fh.fileno())
PY
fi
printf '%s\n' "$META_JSON" > "$OUT/run_meta.json.pending"

source "$ROOT/env.sh"
PORT=$((6910 + GPU_ID * 100))
BASEPORT=$((63000 + GPU_ID * 1000))
COMPOSE_PROJECT_NAME="homotopy_g${GPU_ID}"
SCENES="[$SCENES_CSV]"

pids=()
cleanup() {
  for f in "$OUT/sim/docker-compose.yaml"; do
    [ -f "$f" ] && COMPOSE_PROJECT_NAME="$COMPOSE_PROJECT_NAME" docker compose -f "$f" down --remove-orphans >/dev/null 2>&1 || true
  done
  for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "=== $(date -u +%FT%TZ) START $RUN_NAME (GPU=$GPU_ID n=$N_EXPECTED mode=$MODE alpha=${HOMOTOPY_ALPHA:-1.0} tele=${HOMOTOPY_USE_TELE:-0} kick=${HOMOTOPY_KICK_SPEC:-none}) ==="

(
  cd "$ALP" && \
  CUDA_VISIBLE_DEVICES="$GPU_ID" \
  G55_ALPASIM_DIR="$MANIFEST_DIR" \
  TMPDIR="/data/vision_graft_bench/tmp_g${GPU_ID}" \
  PYTHONPATH="$CODE_ROOT:$ALP:$ROOT/alpasim/src/grpc:$REPO/software/openpilot_model" \
  ALPASIM_DRIVER_PORT="$PORT" \
  HF_HOME="$HF_HOME_DIR" \
  HF_HUB_CACHE="$HF_HUB_CACHE_DIR" \
  TORCH_HOME="$HF_HOME_DIR/torch" \
  OP_ONNX="$OP_ONNX_PATH" \
  OP_SLICES="$OP_SLICES_PATH" \
  POLICY_PT="$POLICY_PT_PATH" \
  HOMOTOPY_MODE="$MODE" \
  HOMOTOPY_ALPHA="${HOMOTOPY_ALPHA:-1.0}" \
  HOMOTOPY_BLEND_MODE="${HOMOTOPY_BLEND_MODE:-slerp}" \
  HOMOTOPY_EXT_MODE="${HOMOTOPY_EXT_MODE:-matched}" \
  HOMOTOPY_DTYPE="${HOMOTOPY_DTYPE:-fp32}" \
  HOMOTOPY_USE_TELE="${HOMOTOPY_USE_TELE:-0}" \
  HOMOTOPY_WARMUP="${HOMOTOPY_WARMUP:-zero}" \
  HOMOTOPY_NATIVE_DELAY_TICKS="${HOMOTOPY_NATIVE_DELAY_TICKS:-0}" \
  HOMOTOPY_KICK_SPEC="${HOMOTOPY_KICK_SPEC:-}" \
  HOMOTOPY_CKPT="${HOMOTOPY_CKPT:-}" \
  HOMOTOPY_EXTRA_CKPTS="${HOMOTOPY_EXTRA_CKPTS:-}" \
  HOMOTOPY_EXPECTED_CKPT_SHA256="${HOMOTOPY_EXPECTED_CKPT_SHA256:-}" \
  HOMOTOPY_EXPECTED_CODE_SHA256="${HOMOTOPY_EXPECTED_CODE_SHA256:-}" \
  HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256="${HOMOTOPY_EXPECTED_OPENPILOT_CODE_SHA256:-}" \
  HOMOTOPY_CADENCE="${HOMOTOPY_CADENCE:-dual_phase}" \
  HOMOTOPY_FLOW_STEPS="${HOMOTOPY_FLOW_STEPS:-4}" \
  HOMOTOPY_FLOW_SIGMA="${HOMOTOPY_FLOW_SIGMA:-0.0}" \
  HOMOTOPY_FLOW_K="${HOMOTOPY_FLOW_K:-1}" \
  HOMOTOPY_RIG_CANON="${HOMOTOPY_RIG_CANON:-none}" \
  HOMOTOPY_DUMP_DIR="${HOMOTOPY_DUMP_DIR:-}" \
  HOMOTOPY_SEALED_DUMP_EXCLUSIVE="$IS_SEALED_EXAM" \
  HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT="${HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT:-}" \
  HOMOTOPY_DUMP_IMAGES="${HOMOTOPY_DUMP_IMAGES:-1}" \
  HOMOTOPY_DUMP_EXT="${HOMOTOPY_DUMP_EXT:-0}" \
  HOMOTOPY_DUMP_EXT_SPEC="${HOMOTOPY_DUMP_EXT_SPEC:-}" \
  HOMOTOPY_REPLAY_DIR="${HOMOTOPY_REPLAY_DIR:-}" \
  HOMOTOPY_DERANGED_DIR="${HOMOTOPY_DERANGED_DIR:-}" \
  HOMOTOPY_SELF_BLEND_KIND="${HOMOTOPY_SELF_BLEND_KIND:-norm_scale}" \
  HOMOTOPY_SELF_BLEND_SCALE="${HOMOTOPY_SELF_BLEND_SCALE:-0.71}" \
  exec /scratch/agents/alpamayo2-edge/.venv/bin/python -u -m experiments.vision_bridge_bench.homotopy_driver
) > "$OUT/driver.log" 2>&1 &
pids+=($!)

for i in $(seq 90); do
  if grep -q "listening on" "$OUT/driver.log" 2>/dev/null; then
    break
  fi
  if ! kill -0 "${pids[0]}" 2>/dev/null; then
    echo "Driver exited early! Tail of $OUT/driver.log:"
    tail -n 50 "$OUT/driver.log"
    exit 1
  fi
  sleep 2
done
grep -q "listening on" "$OUT/driver.log" || { echo "Driver timed out"; tail -n 50 "$OUT/driver.log"; exit 1; }

EXTRA_CAM_ARGS=()
if [ "${HOMOTOPY_USE_TELE:-0}" = "1" ]; then
  EXTRA_CAM_ARGS+=("runtime.simulation_config.cameras=[{height:1080,width:1900,logical_id:camera_front_wide_120fov,frame_interval_us:100000,shutter_duration_us:30000},{height:360,width:640,logical_id:camera_front_tele_30fov,frame_interval_us:100000,shutter_duration_us:30000}]")
fi

mkdir -p "/data/vision_graft_bench/tmp_g${GPU_ID}"
cd "$ROOT/alpasim"
WIZARD_ARGS=(
  +e2e_challenge=g55 +nurec_scenes=curated_val scenes.test_suite_id=null
  "scenes.scene_ids=$SCENES"
  "${EXTRA_CAM_ARGS[@]}"
  runtime.simulation_config.n_rollouts=1
  runtime.endpoints.driver.n_concurrent_rollouts=1
  defines.nre_cache_size=2
  eval.video.render_video=false
  wizard.log_dir="$OUT/sim"
  wizard.baseport="$BASEPORT"
  "services.renderer.gpus=[$GPU_ID]"
  "services.physics.gpus=[$GPU_ID]"
  "services.trafficsim.gpus=[$GPU_ID]"
)
if [ "$IS_SEALED_EXAM" = "1" ]; then
  if ! ALPASIM_DRIVER_HOST=localhost ALPASIM_DRIVER_PORT="$PORT" \
    COMPOSE_PROJECT_NAME="$COMPOSE_PROJECT_NAME" \
    TMPDIR="/data/vision_graft_bench/tmp_g${GPU_ID}" \
    uv run alpasim_wizard "${WIZARD_ARGS[@]}" > "$OUT/alpasim_wizard.log" 2>&1; then
    echo "ERROR: alpasim_wizard failed for sealed shard $RUN_NAME (output captured in $OUT/alpasim_wizard.log)" >&2
    exit 1
  fi
else
  ALPASIM_DRIVER_HOST=localhost ALPASIM_DRIVER_PORT="$PORT" \
  COMPOSE_PROJECT_NAME="$COMPOSE_PROJECT_NAME" \
  TMPDIR="/data/vision_graft_bench/tmp_g${GPU_ID}" \
  uv run alpasim_wizard "${WIZARD_ARGS[@]}"
fi

# Stop background driver process cleanly BEFORE post-run hashing and freezing driver.log so no late writes occur.
for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
wait 2>/dev/null || true
pids=()

IS_SEALED_EXAM="$IS_SEALED_EXAM" python3 - "$OUT/sim/aggregate/results-summary.json" "$RUN_NAME" "$N_EXPECTED" "$META_JSON" <<'PY'
import json, os, stat, sys
from pathlib import Path
res_p = Path(sys.argv[1])
agg_d = res_p.parent
sim_d = agg_d.parent
out_d = sim_d.parent
for lbl, xp in (("shard dir", out_d), ("sim dir", sim_d), ("aggregate dir", agg_d), ("results-summary.json", res_p)):
    if xp.is_symlink() or (os.path.lexists(xp) and os.path.realpath(str(xp)) != os.path.abspath(str(xp))):
        raise SystemExit(f"Post-run verification failed: {lbl} resolves through a symlink ({xp})")
if not res_p.is_file() or not stat.S_ISREG(os.lstat(res_p).st_mode):
    raise SystemExit(f"Post-run verification failed: missing or non-regular {res_p}")
d = json.load(open(res_p))
rs = d["rollouts"]
got_scenes = sorted(x["clipgt_id"] for x in rs)
meta = json.loads(sys.argv[4])
exp_scenes = sorted(meta["scenes"])
if not (len(got_scenes) == len(set(got_scenes)) == int(sys.argv[3])):
    raise SystemExit(f"Expected {sys.argv[3]} unique scenes, got {len(got_scenes)}")
if got_scenes != exp_scenes:
    raise SystemExit(f"Scene ID mismatch! missing={set(exp_scenes)-set(got_scenes)}, extra={set(got_scenes)-set(exp_scenes)}")
if os.environ.get("IS_SEALED_EXAM", "0") == "1":
    print(f"HOMOTOPY_SEALED_COMPLETE [{sys.argv[2]}]: n={len(got_scenes)} scenes verified (metrics suppressed until full exam adjudication)")
else:
    m = d["metrics_results"][0]
    n_pass = sum(1 for x in rs if x.get("passed"))
    mean_score = sum(float(x.get("score", 0.0)) for x in rs) / max(1, len(rs))
    print(
        f"HOMOTOPY_RESULT [{sys.argv[2]}]: n={len(got_scenes)} "
        f"PASS={n_pass}/{len(rs)} ({n_pass/len(rs):.3f}) score={mean_score:.3f} "
        f"surv={1.0 - m['offroad_or_collision_at_fault']:.3f} "
        f"offroad={m['offroad']:.3f} coll_af={m['collision_at_fault']:.3f} "
        f"lcor={m.get('left_corridor_laterally', 0.0):.3f} "
        f"prog={m['progress']:.3f} lat_gt={m['lateral_dist_to_gt_trajectory']:.3f}m "
        f"rpc_ms={m['driver_drive_rpc_duration_mean_s']*1e3:.1f}"
    )
PY

# Hash realized results-summary.json + dump files, re-verify immutable code, pinned manifests, OpenPilot, policy, ONNX/slices, checkpoint & encoder digests, and atomically publish run_meta.json ONLY after verification passes.
HF_HUB_CACHE="$HF_HUB_CACHE_DIR" MANIFEST_DIR="$MANIFEST_DIR" OP_ONNX="$OP_ONNX_PATH" OP_SLICES="$OP_SLICES_PATH" POLICY_PT="$POLICY_PT_PATH" ALP_DIR="$ALP" REPO_DIR="$REPO" CODE_ROOT_DIR="$CODE_ROOT" python3 - "$OUT/run_meta.json.pending" "$OUT/sim/aggregate/results-summary.json" "$META_JSON" <<'PY'
import hashlib, json, os, stat, sys
from pathlib import Path
p = Path(sys.argv[1])
res_p = Path(sys.argv[2])
preflight_meta = json.loads(sys.argv[3])
agg_d = res_p.parent
sim_d = agg_d.parent
out_d = sim_d.parent
for lbl, xp in (("shard dir", out_d), ("sim dir", sim_d), ("aggregate dir", agg_d), ("results-summary.json", res_p), ("run_meta.json.pending", p)):
    if xp.is_symlink() or (os.path.lexists(xp) and os.path.realpath(str(xp)) != os.path.abspath(str(xp))):
        raise SystemExit(f"Post-run verification failed: {lbl} resolves through a symlink ({xp})")
if not res_p.is_file() or not stat.S_ISREG(os.lstat(res_p).st_mode):
    raise SystemExit(f"Post-run verification failed: missing or non-regular {res_p}")
if not p.is_file() or not stat.S_ISREG(os.lstat(p).st_mode):
    raise SystemExit(f"Post-run verification failed: missing or non-regular {p}")
raw_pending = p.read_text(encoding="utf-8")
if raw_pending.strip() != json.dumps(preflight_meta, sort_keys=True):
    raise SystemExit("Post-run verification failed: run_meta.json.pending diverged from preflight metadata")
meta = json.loads(raw_pending)
exp_root = Path(os.environ["CODE_ROOT_DIR"]) / "experiments"
h_post = hashlib.sha256()
for fp in sorted(list(exp_root.rglob("*.py")) + list(exp_root.rglob("*.sh"))):
    if "__pycache__" in fp.parts:
        continue
    h_post.update(fp.relative_to(exp_root).as_posix().encode("utf-8"))
    h_post.update(fp.read_bytes())
if h_post.hexdigest() != meta["code_sha256"]:
    raise SystemExit(f"Post-run code_sha256 mutation detected: {h_post.hexdigest()} != {meta['code_sha256']}")
mdir_post = Path(os.environ["MANIFEST_DIR"])
h_man_post = hashlib.sha256()
for mname in ("mv962_train_scenes.txt", "native_dev60_pass48_scenes.txt", "nurec_curated_train_decision_v2.json", "nurec_splits_v1.json"):
    mp = mdir_post / mname
    if not mp.is_file():
        raise SystemExit(f"Post-run verification failed: missing manifest {mp}")
    h_man_post.update(mname.encode("utf-8"))
    h_man_post.update(mp.read_bytes())
if h_man_post.hexdigest() != meta["manifests_sha256"]:
    raise SystemExit(f"Post-run manifests_sha256 mutation detected: {h_man_post.hexdigest()} != {meta['manifests_sha256']}")
h_snap_post = hashlib.sha256()
h_snap_post.update(b"code:")
h_snap_post.update(h_post.hexdigest().encode("utf-8"))
h_snap_post.update(b"manifests:")
h_snap_post.update(h_man_post.hexdigest().encode("utf-8"))
scr_post = Path(os.environ["CODE_ROOT_DIR"]) / "scripts"
for sfp in sorted(list(scr_post.rglob("*.py")) + list(scr_post.rglob("*.sh"))):
    if "__pycache__" in sfp.parts:
        continue
    h_snap_post.update(sfp.relative_to(scr_post).as_posix().encode("utf-8"))
    h_snap_post.update(sfp.read_bytes())
if h_snap_post.hexdigest() != meta["snapshot_sha256"]:
    raise SystemExit(f"Post-run snapshot_sha256 mutation detected: {h_snap_post.hexdigest()} != {meta['snapshot_sha256']}")
alp_dir = Path(os.environ["ALP_DIR"])
repo_dir = Path(os.environ["REPO_DIR"])
h_op_post = hashlib.sha256()
for label, op_p in [
    ("openpilot_driver/driver.py", alp_dir / "openpilot_driver" / "driver.py"),
    ("openpilot_driver/policy.py", alp_dir / "openpilot_driver" / "policy.py"),
    ("openpilot_driver/views.py", alp_dir / "openpilot_driver" / "views.py"),
    ("openpilot_model/op011.py", repo_dir / "software" / "openpilot_model" / "op011.py"),
]:
    h_op_post.update(label.encode("utf-8"))
    h_op_post.update(op_p.resolve().read_bytes())
if h_op_post.hexdigest() != meta["openpilot_code_sha256"]:
    raise SystemExit(f"Post-run openpilot_code_sha256 mutation detected: {h_op_post.hexdigest()} != {meta['openpilot_code_sha256']}")
pol_p = Path(os.environ["POLICY_PT"])
if not pol_p.is_file():
    raise SystemExit(f"Post-run verification failed: missing policy {pol_p}")
h_pol = hashlib.sha256()
with pol_p.open("rb") as fh:
    for chunk in iter(lambda: fh.read(4 << 20), b""):
        h_pol.update(chunk)
if h_pol.hexdigest() != meta["policy_pt_sha256"]:
    raise SystemExit(f"Post-run policy_pt_sha256 mutation detected: {h_pol.hexdigest()} != {meta['policy_pt_sha256']}")
if meta.get("mode") in ("stock_onnx", "stock_torch_fp32"):
    for env_k, meta_k in (("OP_ONNX", "onnx_sha256"), ("OP_SLICES", "slices_sha256")):
        op_fp = Path(os.environ[env_k])
        if not op_fp.is_file():
            raise SystemExit(f"Post-run verification failed: missing {meta_k} file {op_fp}")
        h_nat = hashlib.sha256()
        with op_fp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(4 << 20), b""):
                h_nat.update(chunk)
        if h_nat.hexdigest() != meta[meta_k]:
            raise SystemExit(f"Post-run {meta_k} mutation detected: {h_nat.hexdigest()} != {meta[meta_k]}")
is_sealed_post = os.environ.get("HOMOTOPY_ALLOW_FINAL_EXAM_SPLIT", "") == "val"
if meta.get("replay_dir"):
    rdir_p = Path(meta["replay_dir"])
    if is_sealed_post and (rdir_p.is_symlink() or os.path.realpath(str(rdir_p)) != os.path.abspath(str(rdir_p))):
        raise SystemExit(f"Post-run verification failed: replay_dir resolves through a symlink ({rdir_p})")
    rh = hashlib.sha256()
    for sid in sorted(meta["scenes"]):
        rfp = rdir_p / f"{sid}.pt"
        if is_sealed_post and (rfp.is_symlink() or os.path.realpath(str(rfp)) != os.path.abspath(str(rfp))):
            raise SystemExit(f"Post-run verification failed: replay file is a symlink ({rfp})")
        if not rfp.is_file() or (is_sealed_post and not stat.S_ISREG(os.lstat(rfp).st_mode)):
            raise SystemExit(f"Post-run verification failed: missing or non-regular replay file {rfp}")
        rh.update(rfp.name.encode("utf-8"))
        ch_r = hashlib.sha256()
        with rfp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                ch_r.update(chunk)
        rh.update(ch_r.hexdigest().encode("utf-8"))
    if rh.hexdigest() != meta["replay_dir_sha256"]:
        raise SystemExit(f"Post-run replay_dir_sha256 mutation detected: {rh.hexdigest()} != {meta['replay_dir_sha256']}")
if meta.get("deranged_dir"):
    ddir_p = Path(meta["deranged_dir"])
    if is_sealed_post and (ddir_p.is_symlink() or os.path.realpath(str(ddir_p)) != os.path.abspath(str(ddir_p))):
        raise SystemExit(f"Post-run verification failed: deranged_dir resolves through a symlink ({ddir_p})")
    if not ddir_p.is_dir():
        raise SystemExit(f"Post-run verification failed: missing deranged_dir {ddir_p}")
    if is_sealed_post:
        st_dd = os.lstat(ddir_p)
        if st_dd.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            raise SystemExit(f"Post-run verification failed: deranged_dir {ddir_p} became writable ({oct(st_dd.st_mode)})")
    dh_der = hashlib.sha256()
    for dfp in sorted(ddir_p.glob("*.pt")):
        if is_sealed_post:
            if dfp.is_symlink() or os.path.realpath(str(dfp)) != os.path.abspath(str(dfp)):
                raise SystemExit(f"Post-run verification failed: deranged donor resolves through a symlink ({dfp})")
            st_df = os.lstat(dfp)
            if not stat.S_ISREG(st_df.st_mode) or (st_df.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)):
                raise SystemExit(f"Post-run verification failed: deranged donor {dfp} is not a read-only regular file ({oct(st_df.st_mode)})")
        dh_der.update(dfp.name.encode("utf-8"))
        ch_d = hashlib.sha256()
        with dfp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                ch_d.update(chunk)
        dh_der.update(ch_d.hexdigest().encode("utf-8"))
    if dh_der.hexdigest() != meta["deranged_dir_sha256"]:
        raise SystemExit(f"Post-run deranged_dir_sha256 mutation detected: {dh_der.hexdigest()} != {meta['deranged_dir_sha256']}")
if meta.get("ckpt_path"):
    cp = Path(meta["ckpt_path"])
    if is_sealed_post and (cp.is_symlink() or os.path.realpath(str(cp)) != os.path.abspath(str(cp))):
        raise SystemExit(f"Post-run verification failed: ckpt resolves through a symlink ({cp})")
    if not cp.is_file() or (is_sealed_post and not stat.S_ISREG(os.lstat(cp).st_mode)):
        raise SystemExit(f"Post-run verification failed: missing or non-regular ckpt {cp}")
    h_ck = hashlib.sha256()
    with cp.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h_ck.update(chunk)
    if h_ck.hexdigest() != meta["ckpt_sha256"]:
        raise SystemExit(f"Post-run ckpt_sha256 mutation detected: {h_ck.hexdigest()} != {meta['ckpt_sha256']}")
if meta.get("encoder_weights_sha256"):
    ew_p = (Path(os.environ.get("HF_HUB_CACHE", "/scratch/hf_cache/hub")) / "models--facebook--vjepa2-vitl-fpc16-256-ssv2" / "snapshots" / meta["encoder_revision"] / "model.safetensors").resolve()
    if not ew_p.is_file():
        raise SystemExit(f"Post-run verification failed: missing V-JEPA 2 weights {ew_p}")
    h_ew = hashlib.sha256()
    with ew_p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h_ew.update(chunk)
    if h_ew.hexdigest() != meta["encoder_weights_sha256"]:
        raise SystemExit(f"Post-run encoder_weights_sha256 mutation detected: {h_ew.hexdigest()} != {meta['encoder_weights_sha256']}")
meta["results_summary_sha256"] = hashlib.sha256(res_p.read_bytes()).hexdigest()
if meta.get("dump_dir"):
    dd = Path(meta["dump_dir"])
    if dd.is_symlink() or os.path.realpath(str(dd)) != os.path.abspath(str(dd)):
        raise SystemExit(f"Post-run verification failed: dump_dir resolves through a symlink ({dd})")
    dh = hashlib.sha256()
    for sid in sorted(meta["scenes"]):
        fp = dd / f"{sid}.pt"
        if fp.is_symlink() or not fp.is_file() or not stat.S_ISREG(os.lstat(fp).st_mode):
            raise SystemExit(f"Post-run verification failed: missing or symlinked dump file {fp}")
        dh.update(fp.name.encode("utf-8"))
        ch = hashlib.sha256()
        with fp.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                ch.update(chunk)
        dh.update(ch.hexdigest().encode("utf-8"))
    meta["dump_dir_sha256"] = dh.hexdigest()
p.write_text(json.dumps(meta, sort_keys=True) + "\n", encoding="utf-8")
PY
if [ "$IS_SEALED_EXAM" = "1" ]; then
  # Freeze ALL host-owned (drose) sealed artifacts strictly read-only (0444) BEFORE publishing run_meta.json!
  # Container-written (root-owned) results-summary.json & metrics.parquet remain permanently untouched and sealed via results_summary_sha256.
  python3 - "$OUT" "${HOMOTOPY_DUMP_DIR:-}" "$SCENES_CSV" <<'PY'
import os, stat, sys
from pathlib import Path
out_d = Path(sys.argv[1])
dump_s = sys.argv[2]
scenes = sorted({x.strip() for x in sys.argv[3].split(",") if x.strip()})
req_files = [
    out_d / ".sealed_exam",
    out_d / "driver.log",
    out_d / "alpasim_wizard.log",
    out_d / "run_meta.json.pending",
]
if dump_s:
    dd = Path(dump_s)
    for sid in scenes:
        req_files.append(dd / f"{sid}.pt")
for fp in req_files:
    if fp.is_symlink() or not fp.is_file():
        raise SystemExit(f"Post-run freeze failed: missing or symlinked sealed artifact {fp}")
    os.chmod(fp, 0o444)
    st = os.lstat(fp)
    if not stat.S_ISREG(st.st_mode) or (st.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)):
        raise SystemExit(f"Post-run freeze failed: sealed artifact {fp} remained writable ({oct(st.st_mode)})")
PY
fi
# Preregistered transient raw-frame log cleanup: prune ONLY AlpaSim's ~60-96 MB/scene raw-JPEG rollout.asl traces
# strictly AFTER results-summary.json, run_meta.json.pending, and all per-tick .pt telemetry dumps are SHA-256 verified
# and host-owned sealed outputs are frozen read-only, and strictly BEFORE atomically publishing run_meta.json (fail-closed!).
python3 - "$OUT/sim/rollouts" "$IS_SEALED_EXAM" <<'PY'
import os, stat, sys
from pathlib import Path
roll_d = Path(sys.argv[1])
sim_d = roll_d.parent
out_d = sim_d.parent
is_sealed = sys.argv[2] == "1"
for anc_label, anc_p in (("shard dir", out_d), ("sim dir", sim_d), ("rollouts dir", roll_d)):
    if os.path.islink(anc_p) or (os.path.lexists(anc_p) and os.path.realpath(str(anc_p)) != os.path.abspath(str(anc_p))):
        raise SystemExit(f"Post-run transient cleanup failed: {anc_label} resolves through a symlink ({anc_p})")
if not roll_d.is_dir():
    if is_sealed:
        raise SystemExit(f"Post-run transient cleanup failed: missing required rollouts directory ({roll_d})")
    raise SystemExit(0)
# Prune depth-3 regular rollout.asl files only; reject any symlinked rollout dir or symlink/non-regular rollout.asl!
for scene_entry in sorted(roll_d.iterdir()):
    if scene_entry.is_symlink():
        raise SystemExit(f"Post-run transient cleanup failed: symlink inside sim/rollouts at {scene_entry}")
    if not scene_entry.is_dir():
        continue
    for run_entry in sorted(scene_entry.iterdir()):
        if run_entry.is_symlink():
            raise SystemExit(f"Post-run transient cleanup failed: symlink inside sim/rollouts at {run_entry}")
        if not run_entry.is_dir():
            continue
        asl_p = run_entry / "rollout.asl"
        if os.path.lexists(asl_p):
            st = os.lstat(asl_p)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise SystemExit(f"Post-run transient cleanup failed: non-regular or symlink rollout.asl at {asl_p}")
            asl_p.unlink()
# Fail-closed residual check across the entire sim/rollouts tree (rejecting ANY symlink, residual rollout.asl, or unreadable subtree!)
def _walk_err_clean(exc):
    raise SystemExit(f"Post-run transient cleanup failed: unreadable rollout directory ({exc})")
for root_d, dirs, files in os.walk(roll_d, followlinks=False, onerror=_walk_err_clean):
    for nm in dirs + files:
        ep = Path(root_d) / nm
        if ep.is_symlink():
            raise SystemExit(f"Post-run transient cleanup failed: unexpected symlink inside sim/rollouts at {ep}")
        if nm == "rollout.asl":
            raise SystemExit(f"Post-run transient cleanup failed: rollout.asl still present at {ep}")
PY
mv "$OUT/run_meta.json.pending" "$OUT/run_meta.json"
if [ "$IS_SEALED_EXAM" = "1" ]; then
  python3 - "$OUT/run_meta.json" <<'PY'
import os, stat, sys
from pathlib import Path
fp = Path(sys.argv[1])
st = os.lstat(fp)
if not stat.S_ISREG(st.st_mode) or (st.st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)):
    raise SystemExit(f"Post-publish verification failed: {fp} is not a read-only regular file ({oct(st.st_mode)})")
PY
fi
