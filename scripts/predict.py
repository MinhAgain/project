"""Chunked test inference & streaming submission validator (`DEC-009`, `DEC-010`).

Usage:
    python -m scripts.predict --profile smoke
    python -m scripts.predict --profile full --chunk-size 1000000 --resume
    python -m scripts.predict --profile full --validate-only

Contract & safety guarantees:
    - Refuses to generate a full Kaggle submission unless `sorted(C.METERS) == [0, 1, 2, 3]`
      (all 4 meters required, `PROJECT_CONTRACT.md` §5 L280 & `DEC-009`).
    - Computes weather preparation + rolling features on the full continuous 2016–2018
      timeline BEFORE test chunking (`DEC-017`).
    - Rejects any `NaN`/`inf` prediction with `ValueError` (never silently writes `0`).
    - Inverts log1p via `np.clip(np.expm1(pred_log), 0.0, None)` (NO arbitrary upper clip).
    - Non-full profiles write `outputs/submission_<profile>.csv` (never overwrites
      `outputs/submission.csv`).
    - NEVER submits or uploads to Kaggle (`kaggle_status: "NOT SUBMITTED"`, `DEC-010`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from src import config as C
from src.pipeline import (
    ALL_REQUIRED_METERS,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_CHUNK_SIZE,
    pipeline_code_fingerprint,
    predict_chunked,
    resolve_path,
    resolve_test_source,
    resolve_threads,
    scoped_submission_path,
    train_full_all_meters,
    validate_submission_streaming,
)
from src.utils import (
    apply_thread_caps,
    atomic_write_json,
    config_hash,
    dataset_fingerprint,
    format_memory_info,
    get_peak_ram_gib,
    heavy_job_lock,
    load_config,
    write_manifest,
)

KAGGLE_STATUS_LOCKED = "NOT SUBMITTED"


def _check_all_four_meters(profile: str, cfg: dict[str, Any]) -> None:
    """Enforce contract rule: full submission requires all 4 meters [0, 1, 2, 3]."""
    contract_meters = sorted(set(int(m) for m in C.METERS))
    cfg_meters = sorted(set(int(m) for m in cfg.get("data", {}).get("meters", [])))
    if len(contract_meters) != 4 or contract_meters != list(ALL_REQUIRED_METERS):
        raise RuntimeError(
            f"Cannot generate valid ASHRAE submission: src.config.METERS={C.METERS} "
            f"(must contain all 4 meters [0, 1, 2, 3], per PROJECT_CONTRACT.md L280 / DEC-009)."
        )
    if profile == "full" and cfg_meters != list(ALL_REQUIRED_METERS):
        raise RuntimeError(
            f"Cannot generate full submission: profile config data.meters={cfg_meters} "
            f"(must be [0, 1, 2, 3])."
        )


def _are_frozen_artifacts_present(cfg: dict[str, Any]) -> bool:
    models_root = resolve_path(cfg["paths"]["models_dir"])
    for m in ALL_REQUIRED_METERS:
        if not (models_root / f"m{m}" / "meter_meta.json").is_file():
            return False
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run chunked test prediction and streaming submission validation."
    )
    parser.add_argument(
        "--profile",
        required=True,
        choices=["smoke", "standard", "full"],
        help="Execution profile (smoke writes outputs/submission_smoke.csv; full writes outputs/submission.csv).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Streaming test chunk size (default: {DEFAULT_CHUNK_SIZE:,}, max: {DEFAULT_MAX_CHUNK_SIZE:,}).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional explicit output submission CSV path override.",
    )
    parser.add_argument(
        "--test-path",
        default=None,
        help="Optional explicit test CSV/Parquet path override.",
    )
    parser.add_argument(
        "--sample-sub",
        default=None,
        help="Optional sample_submission.csv path (auto-used on full when using raw test.csv).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume verified atomic chunk checkpoints under data/cache/<profile>/pred_chunks/.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Recompute all test chunks ignoring saved checkpoints.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        default=False,
        help="Skip inference and only stream-validate the existing submission file.",
    )
    parser.add_argument(
        "--train-if-missing",
        action="store_true",
        default=False,
        help="Contract fallback (DEC-009): train full 2016 models if frozen artifacts are absent.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU thread cap (clamped to profile threads_max_exclusive).",
    )
    parser.add_argument(
        "--lock",
        action="store_true",
        default=False,
        help="Force acquiring logs/.heavy_job.lock even on smoke profile.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.chunk_size < 1 or args.chunk_size > DEFAULT_MAX_CHUNK_SIZE:
        raise ValueError(
            f"--chunk-size must be in [1, {DEFAULT_MAX_CHUNK_SIZE:,}], got {args.chunk_size:,}."
        )

    cfg = load_config(args.profile)
    prof = str(cfg["profile"])
    _check_all_four_meters(prof, cfg)

    n_threads = resolve_threads(cfg, args.threads)
    apply_thread_caps(n_threads)

    use_lock = bool(
        args.lock
        or (cfg.get("resources", {}).get("require_heavy_lock", True) and not args.validate_only)
    )
    lock_path = resolve_path(cfg["paths"].get("lock_path", "logs/.heavy_job.lock"))
    raw_dir = resolve_path(cfg["paths"].get("raw_dir", "data/raw"))
    manifest_dir = resolve_path(cfg["paths"].get("manifests_dir", "artifacts/manifests"))

    sub_path = scoped_submission_path(cfg, prof, override=args.output)
    test_path = resolve_test_source(cfg, prof, override=args.test_path)

    sample_sub_path: Path | None = None
    if args.sample_sub is not None:
        sample_sub_path = resolve_path(args.sample_sub)
    elif prof == "full" and args.test_path is None:
        cand_sample = raw_dir / "sample_submission.csv"
        if cand_sample.is_file():
            sample_sub_path = cand_sample

    pred_res: dict[str, Any] | None = None
    with heavy_job_lock(
        owner="ml-eng",
        task_id=f"predict:{prof}",
        lock_path=lock_path,
        enabled=use_lock,
    ):
        if not args.validate_only:
            if args.train_if_missing and not _are_frozen_artifacts_present(cfg):
                print(
                    f"[scripts.predict] Frozen artifacts missing for '{prof}'; "
                    "running fallback full-2016 training (--train-if-missing)...",
                    flush=True,
                )
                train_full_all_meters(
                    cfg,
                    meters=list(ALL_REQUIRED_METERS),
                    threads=n_threads,
                    resume=args.resume,
                    force=args.force,
                    verbose=True,
                )

            print(
                f"[scripts.predict] Starting chunked inference | profile={prof} | "
                f"chunk_size={args.chunk_size:,} | threads={n_threads} | {format_memory_info()}",
                flush=True,
            )
            pred_res = predict_chunked(
                cfg,
                chunk_size=args.chunk_size,
                output_path=sub_path,
                test_path=test_path,
                resume=args.resume,
                force=args.force,
                verbose=True,
            )

        print(
            f"[scripts.predict] Streaming validation on {sub_path} vs {test_path.name}...",
            flush=True,
        )
        val_report = validate_submission_streaming(
            sub_path,
            test_path,
            sample_sub_path=sample_sub_path,
            chunk_size=args.chunk_size,
            require_all_four_meters=True,
            raise_on_error=False,
        )

    status = "PASS" if val_report["valid"] else "FAIL"
    ds_fp = dataset_fingerprint(raw_dir) if raw_dir.exists() else None
    code_fp = pipeline_code_fingerprint()
    cfg_sha = config_hash(cfg)

    manifest_path = manifest_dir / f"submission_{prof}.json"
    write_manifest(
        exp_id="submission",
        phase="phase_06_submission",
        description=f"Chunked inference & streaming validation for {prof} submission",
        profile=prof,
        status=status,
        reference_id="train",
        dataset_fp=ds_fp,
        code_version=code_fp,
        cfg_hash=cfg_sha,
        feature_schema=None,
        seed=int(cfg.get("resources", {}).get("seed", C.SEED)),
        threads=n_threads,
        folds=None,
        meters=list(ALL_REQUIRED_METERS),
        rows={
            "submission": val_report["rows_submission"],
            "test": val_report["rows_test"],
            "sample_submission": val_report["rows_sample_sub"],
        },
        rmsle_masked=None,
        rmsle_all_rows=None,
        rmsle_by_meter={str(m): None for m in ALL_REQUIRED_METERS},
        rmsle_by_fold={str(k): None for k in range(C.N_FOLDS)},
        pooled_oof_rmsle=None,
        delta_vs_ref=None,
        runtime_sec=(
            (pred_res["runtime_sec"] if pred_res else 0.0) + float(val_report["runtime_sec"])
        ),
        peak_ram_gib=get_peak_ram_gib(),
        params={
            "kaggle_status": KAGGLE_STATUS_LOCKED,
            "validate_only": bool(args.validate_only),
            "chunk_size": int(args.chunk_size),
            "prediction": pred_res,
            "validation": val_report,
        },
        decision="validated_not_submitted" if val_report["valid"] else "validation_failed",
        artifact_paths={
            "submission_csv": str(sub_path),
            "test_source": str(test_path),
            **({"sample_submission_csv": str(sample_sub_path)} if sample_sub_path else {}),
        },
        protocol_tag="chunked_test_inference_expm1_clip0",
        notes=(
            "Automated Kaggle upload is strictly forbidden (DEC-010). "
            "Upload manually via Kaggle UI/CLI only if desired by Product Owner."
        ),
        output_path=manifest_path,
    )

    # Expose explicit top-level `kaggle_status`, `sha256`, `size_bytes`, and `validation` fields.
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    doc["kaggle_status"] = KAGGLE_STATUS_LOCKED
    doc["submission_path"] = str(sub_path)
    doc["rows_submission"] = val_report["rows_submission"]
    doc["size_bytes"] = val_report["size_bytes"]
    doc["sha256"] = val_report["sha256"]
    doc["validation"] = val_report
    atomic_write_json(manifest_path, doc)

    if not val_report["valid"]:
        print(
            f"[scripts.predict] VALIDATION FAILED ({len(val_report['errors'])} error(s)): "
            + " | ".join(val_report["errors"][:5]),
            file=sys.stderr,
            flush=True,
        )
        return 1

    print(
        f"[scripts.predict] PASS | profile={prof} | rows={val_report['rows_submission']:,} | "
        f"size={val_report['size_mib']:.2f} MiB | sha256={val_report['sha256'][:16]}... | "
        f"kaggle_status={KAGGLE_STATUS_LOCKED} | manifest={manifest_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
