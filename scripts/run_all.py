"""End-to-end ASHRAE GEPIII pipeline orchestrator with YAML validation & checkpoints.

Usage:
    python -m scripts.run_all --profile smoke
    python -m scripts.run_all --profile full --resume
    python -m scripts.run_all --profile full --from-step task_D --to-step predict --resume
    python -m scripts.run_all --profile smoke --skip-report --dry-run

Ordered DAG:
    prepare -> task_A -> task_B -> task_C -> task_D -> evaluate -> train -> predict -> generate_report

Each phase executes in an isolated subprocess (`sys.executable -m scripts.<step>`)
so macOS reclaims all RSS between phases. Never modifies `results/historical/`.
Saves atomic status checkpoint `artifacts/manifests/run_all_<profile>.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from src.pipeline import (
    DEFAULT_MAX_CHUNK_SIZE,
    resolve_path,
    resolve_threads,
)
from src.utils import (
    PROJECT_ROOT,
    THREAD_ENV_VARS,
    assert_not_protected_path,
    atomic_write_json,
    config_hash,
    load_config,
    utc_now_iso,
)

PIPELINE_STEPS: tuple[str, ...] = (
    "prepare",
    "task_A",
    "task_B",
    "task_C",
    "task_D",
    "evaluate",
    "train",
    "predict",
    "generate_report",
)

REQUIRED_CONFIG_SECTIONS: tuple[str, ...] = (
    "profile",
    "resources",
    "paths",
    "data",
    "cv",
    "models",
)


def validate_yaml_config(cfg: dict[str, Any], expected_profile: str) -> None:
    """Validate YAML configuration contract and safety bounds before launching any step."""
    missing_sec = [k for k in REQUIRED_CONFIG_SECTIONS if k not in cfg]
    if missing_sec:
        raise ValueError(f"Profile YAML missing required sections: {missing_sec}.")
    if str(cfg["profile"]) != expected_profile:
        raise ValueError(
            f"YAML profile mismatch: file declares {cfg['profile']!r}, expected {expected_profile!r}."
        )

    res = cfg["resources"]
    n_jobs = int(res.get("n_jobs", 0))
    max_t = int(res.get("threads_max_exclusive", 8))
    if n_jobs < 1 or n_jobs > max_t:
        raise ValueError(f"Invalid resources.n_jobs={n_jobs}; expected 1..{max_t}.")

    chunk_sz = int(res.get("test_chunk_size", 0))
    if chunk_sz < 1 or chunk_sz > DEFAULT_MAX_CHUNK_SIZE:
        raise ValueError(
            f"Invalid resources.test_chunk_size={chunk_sz:,}; max allowed is {DEFAULT_MAX_CHUNK_SIZE:,}."
        )

    cache_cap = float(res.get("cache_max_gib", 0.0))
    if cache_cap <= 0.0 or cache_cap > 25.0:
        raise ValueError(f"Invalid resources.cache_max_gib={cache_cap}; must be in (0, 25.0].")

    soft_rss = float(res.get("soft_rss_gib", 6.5))
    hard_rss = float(res.get("hard_rss_gib", 9.5))
    if not (0.5 <= soft_rss <= hard_rss <= 14.0):
        raise ValueError(
            f"Invalid RSS budget soft={soft_rss}, hard={hard_rss} for 16 GiB RAM host."
        )

    # Ensure no writable output path points inside protected read-only directories.
    writable_keys = (
        "cache_dir",
        "processed_dir",
        "artifacts_dir",
        "manifests_dir",
        "models_dir",
        "preprocessors_dir",
        "results_dir",
        "reports_dir",
        "outputs_dir",
        "submission_path",
        "logs_dir",
    )
    paths_cfg = cfg["paths"]
    for pk in writable_keys:
        if pk in paths_cfg and paths_cfg[pk]:
            assert_not_protected_path(resolve_path(paths_cfg[pk]))

    if expected_profile != "full":
        sub_p = Path(str(paths_cfg.get("submission_path", "")))
        if sub_p.name == "submission.csv":
            raise ValueError(
                f"Non-full profile '{expected_profile}' must NOT target canonical outputs/submission.csv!"
            )


def _snapshot_historical_dir() -> dict[str, tuple[int, int]]:
    """Capture `(size_bytes, mtime_ns)` of `results/historical/` to enforce immutability."""
    hist_dir = PROJECT_ROOT / "results" / "historical"
    if not hist_dir.exists():
        return {}
    snap: dict[str, tuple[int, int]] = {}
    for p in sorted(hist_dir.rglob("*")):
        if p.is_file():
            st = p.stat()
            snap[p.relative_to(hist_dir).as_posix()] = (int(st.st_size), int(st.st_mtime_ns))
    return snap


def _build_step_command(
    step: str,
    profile: str,
    *,
    resume: bool,
    force: bool,
    threads: int | None,
) -> list[str]:
    cmd = [sys.executable, "-m", f"scripts.{step}", "--profile", profile]
    if step == "prepare":
        if force:
            cmd.append("--force")
    elif step == "task_A":
        cmd.extend(["--exps", "A00,A09"])
        if resume and not force:
            cmd.append("--resume")
    elif step == "task_B":
        cmd.extend(["--exps", "B00,B01,B03a,B05"])
        if resume and not force:
            cmd.append("--resume")
    elif step == "task_C":
        if resume and not force:
            cmd.append("--resume")
        if force:
            cmd.append("--force")
        if threads is not None:
            cmd.extend(["--threads", str(int(threads))])
    elif step in ("task_D", "evaluate", "train", "predict"):
        if resume and not force:
            cmd.append("--resume")
        if force:
            cmd.append("--force")
        if threads is not None:
            cmd.extend(["--threads", str(int(threads))])
    elif step == "generate_report":
        pass
    return cmd


def _load_existing_checkpoint(path: Path, expected_cfg_hash: str) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("config_hash") == expected_cfg_hash and isinstance(doc.get("steps"), dict):
            return doc
    except Exception:
        pass
    return {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orchestrate full ASHRAE GEPIII pipeline end-to-end."
    )
    parser.add_argument(
        "--profile",
        required=True,
        choices=["smoke", "standard", "full"],
        help="Execution profile (selects configs/<profile>.yaml).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from compatible checkpoint, passing --resume to supported steps.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force re-running all selected steps even if previously marked PASS.",
    )
    parser.add_argument(
        "--from-step",
        choices=list(PIPELINE_STEPS),
        default=PIPELINE_STEPS[0],
        help=f"First pipeline step to execute (default: {PIPELINE_STEPS[0]}).",
    )
    parser.add_argument(
        "--to-step",
        choices=list(PIPELINE_STEPS),
        default=PIPELINE_STEPS[-1],
        help=f"Last pipeline step to execute inclusive (default: {PIPELINE_STEPS[-1]}).",
    )
    parser.add_argument(
        "--skip-report",
        action="store_true",
        default=False,
        help="Skip final `generate_report` step.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU thread cap propagated to subprocess env vars & supported CLIs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Validate YAML config and print planned step commands without executing them.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    start_idx = PIPELINE_STEPS.index(args.from_step)
    end_idx = PIPELINE_STEPS.index(args.to_step)
    if start_idx > end_idx:
        raise ValueError(
            f"--from-step '{args.from_step}' occurs after --to-step '{args.to_step}'."
        )

    cfg = load_config(args.profile)
    validate_yaml_config(cfg, args.profile)
    prof = str(cfg["profile"])
    cfg_sha = config_hash(cfg)
    n_threads = resolve_threads(cfg, args.threads)

    selected_steps = list(PIPELINE_STEPS[start_idx : end_idx + 1])
    manifest_dir = resolve_path(cfg["paths"].get("manifests_dir", "artifacts/manifests"))
    ckpt_path = manifest_dir / f"run_all_{prof}.json"

    prev_doc = (
        _load_existing_checkpoint(ckpt_path, cfg_sha)
        if (args.resume and not args.force)
        else {}
    )
    prev_steps: dict[str, Any] = prev_doc.get("steps", {})

    state: dict[str, Any] = {
        "schema_version": "1.0",
        "profile": prof,
        "config_hash": cfg_sha,
        "threads": n_threads,
        "from_step": args.from_step,
        "to_step": args.to_step,
        "skip_report": bool(args.skip_report),
        "resume": bool(args.resume),
        "force": bool(args.force),
        "status": "DRY_RUN" if args.dry_run else "RUNNING",
        "started_at_utc": utc_now_iso(),
        "updated_at_utc": utc_now_iso(),
        "total_duration_sec": 0.0,
        "steps": {},
    }

    for st in PIPELINE_STEPS:
        if st not in selected_steps:
            state["steps"][st] = prev_steps.get(
                st, {"status": "SKIPPED", "reason": "outside_step_range"}
            )
        elif st == "generate_report" and args.skip_report:
            state["steps"][st] = {"status": "SKIPPED", "reason": "skip_report_flag"}
        elif (
            args.resume
            and not args.force
            and prev_steps.get(st, {}).get("status") == "PASS"
        ):
            rec = dict(prev_steps[st])
            rec["resumed_skip"] = True
            state["steps"][st] = rec
        else:
            state["steps"][st] = {"status": "PENDING"}

    if args.dry_run:
        print(f"[run_all] DRY RUN OK | profile={prof} | threads={n_threads} | cfg_hash={cfg_sha[:12]}")
        for st in selected_steps:
            if st == "generate_report" and args.skip_report:
                print(f"  - {st}: SKIP (--skip-report)")
                continue
            cmd = _build_step_command(
                st, prof, resume=args.resume, force=args.force, threads=n_threads
            )
            script_exists = (PROJECT_ROOT / "scripts" / f"{st}.py").is_file()
            tag = "OK" if script_exists else "MISSING_SCRIPT"
            print(f"  - {st} [{tag}]: {' '.join(cmd)}")
        return 0

    atomic_write_json(ckpt_path, state)

    env = os.environ.copy()
    for var in THREAD_ENV_VARS:
        env[var] = str(n_threads)
    env["MPLBACKEND"] = "Agg"

    hist_before = _snapshot_historical_dir()
    t_total = time.perf_counter()

    for st in selected_steps:
        if st == "generate_report" and args.skip_report:
            print(f"[run_all] Skipping '{st}' (--skip-report).", flush=True)
            continue
        if state["steps"][st].get("status") == "PASS" and state["steps"][st].get("resumed_skip"):
            print(f"[run_all] Resume HIT: '{st}' already PASS.", flush=True)
            continue

        script_file = PROJECT_ROOT / "scripts" / f"{st}.py"
        if not script_file.is_file():
            err_msg = f"Required pipeline script missing: {script_file}"
            state["steps"][st] = {
                "status": "FAIL",
                "exit_code": 2,
                "error": err_msg,
                "updated_at_utc": utc_now_iso(),
            }
            state["status"] = "FAIL"
            state["failed_step"] = st
            state["total_duration_sec"] = round(time.perf_counter() - t_total, 3)
            state["updated_at_utc"] = utc_now_iso()
            atomic_write_json(ckpt_path, state)
            print(f"[run_all] FAIL: {err_msg}", file=sys.stderr, flush=True)
            return 2

        cmd = _build_step_command(
            st, prof, resume=args.resume, force=args.force, threads=n_threads
        )
        t_step = time.perf_counter()
        step_start_iso = utc_now_iso()
        state["steps"][st] = {
            "status": "RUNNING",
            "command": cmd,
            "started_at_utc": step_start_iso,
        }
        state["updated_at_utc"] = step_start_iso
        atomic_write_json(ckpt_path, state)

        print(f"\n[run_all] >>> STEP '{st}': {' '.join(cmd)}", flush=True)
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), env=env, check=False)
        dt_step = round(time.perf_counter() - t_step, 3)
        end_iso = utc_now_iso()

        # Verify `results/historical/` was NEVER altered by the subprocess.
        hist_after = _snapshot_historical_dir()
        if hist_after != hist_before:
            err_msg = f"Protected directory results/historical/ changed during step '{st}'!"
            state["steps"][st] = {
                "status": "FAIL",
                "command": cmd,
                "exit_code": int(proc.returncode) or 3,
                "error": err_msg,
                "started_at_utc": step_start_iso,
                "finished_at_utc": end_iso,
                "duration_sec": dt_step,
            }
            state["status"] = "FAIL"
            state["failed_step"] = st
            state["total_duration_sec"] = round(time.perf_counter() - t_total, 3)
            state["updated_at_utc"] = end_iso
            atomic_write_json(ckpt_path, state)
            print(f"[run_all] CRITICAL FAIL: {err_msg}", file=sys.stderr, flush=True)
            return 3

        if proc.returncode != 0:
            state["steps"][st] = {
                "status": "FAIL",
                "command": cmd,
                "exit_code": int(proc.returncode),
                "started_at_utc": step_start_iso,
                "finished_at_utc": end_iso,
                "duration_sec": dt_step,
            }
            state["status"] = "FAIL"
            state["failed_step"] = st
            state["total_duration_sec"] = round(time.perf_counter() - t_total, 3)
            state["updated_at_utc"] = end_iso
            atomic_write_json(ckpt_path, state)
            print(
                f"[run_all] FAIL on step '{st}' (exit_code={proc.returncode}, {dt_step:.1f}s). "
                f"Checkpoint saved to {ckpt_path}.",
                file=sys.stderr,
                flush=True,
            )
            return int(proc.returncode)

        state["steps"][st] = {
            "status": "PASS",
            "command": cmd,
            "exit_code": 0,
            "started_at_utc": step_start_iso,
            "finished_at_utc": end_iso,
            "duration_sec": dt_step,
        }
        state["total_duration_sec"] = round(time.perf_counter() - t_total, 3)
        state["updated_at_utc"] = end_iso
        atomic_write_json(ckpt_path, state)
        print(f"[run_all] <<< STEP '{st}' PASS ({dt_step:.1f}s)", flush=True)

    state["status"] = "PASS"
    state["total_duration_sec"] = round(time.perf_counter() - t_total, 3)
    state["updated_at_utc"] = utc_now_iso()
    atomic_write_json(ckpt_path, state)
    print(
        f"\n[run_all] ALL SELECTED STEPS PASS | profile={prof} | "
        f"total={state['total_duration_sec']:.1f}s | checkpoint={ckpt_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
