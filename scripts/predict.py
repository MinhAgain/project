"""Chunked test inference & streaming submission validator (`DEC-009`, `DEC-010`).

Usage:
    python -m scripts.predict --profile smoke
    python -m scripts.predict --profile full --chunk-size 1000000 --resume
    python -m scripts.predict --profile full --validate-only
    python -m scripts.predict --profile full --validate-only --write-validation-report /path/to/report.json

Contract & safety guarantees:
    - Refuses to generate a full Kaggle submission unless `sorted(C.METERS) == [0, 1, 2, 3]`
      (all 4 meters required, `PROJECT_CONTRACT.md` §5 L280 & `DEC-009`).
    - Computes weather preparation + rolling features on the full continuous 2016–2018
      timeline BEFORE test chunking (`DEC-017`).
    - Rejects any `NaN`/`inf` prediction with `ValueError` (never silently writes `0`).
    - Inverts log1p via `np.clip(np.expm1(pred_log), 0.0, None)` (NO arbitrary upper clip).
    - Non-full profiles write `outputs/submission_<profile>.csv` (never overwrites
      `outputs/submission.csv`).
    - `--validate-only` is strictly read-only by default (never creates/modifies
      `artifacts/manifests/submission_<profile>.json` or `logs/.heavy_job.lock`
      unless `--lock` is passed). Use `--write-validation-report <new_path>` to
      emit a standalone validation JSON report without touching canonical manifests.
    - NEVER submits or uploads to Kaggle (`kaggle_status: "NOT SUBMITTED"`, `DEC-010`).
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import sys
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src import config as C
from src import utils as _utils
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
    PROTECTED_DIRS,
    _sanitize_for_json,
    apply_thread_caps,
    atomic_write_json,
    config_hash,
    dataset_fingerprint,
    format_memory_info,
    get_peak_ram_gib,
    heavy_job_lock,
    load_config,
    utc_now_iso,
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


def _is_within(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def _is_submission_manifest_name(name: str) -> bool:
    lowered = name.lower()
    return lowered.startswith("submission_") and lowered.endswith(".json")


def _same_file_safe(path_a: Path, path_b: Path) -> bool:
    try:
        return os.path.samefile(path_a, path_b)
    except OSError:
        return False


def _validate_report_output_path(
    raw_target: str,
    *,
    manifest_dir: Path,
    manifest_path: Path,
    protected_files: Sequence[tuple[str, Path | None]],
) -> tuple[Path, Path]:
    """Validate `--write-validation-report` target path strictly before writing.

    Returns `(uncollapsed_target, canonical_target)` anchored to CWD for relative
    paths (after `~` expansion). Refuses empty/directory paths, protected project
    directories, canonical or `submission_*.json` manifest targets/aliases
    (lexical, symlink-resolved, or hardlink), existing files inside `manifest_dir`,
    submission/test/sample/lock files, symlinks (including dangling ones), and any
    pre-existing path collision.
    """
    if not raw_target or not raw_target.strip() or "\x00" in raw_target:
        raise ValueError("--write-validation-report must be a non-empty valid file path.")

    seps = {os.sep, "/"}
    if os.altsep:
        seps.add(os.altsep)
    if raw_target[-1] in seps:
        raise ValueError(
            f"--write-validation-report must be a file path, not a directory: {raw_target!r}."
        )
    normalized_sep = raw_target
    for sep in seps:
        normalized_sep = normalized_sep.replace(sep, "/")
    leaf_token = normalized_sep.rsplit("/", 1)[-1]
    if leaf_token in ("", ".", ".."):
        raise ValueError(
            f"--write-validation-report must point to a file, not a directory entry: {raw_target!r}."
        )

    expanded = Path(raw_target).expanduser()
    uncollapsed = expanded if expanded.is_absolute() else (Path.cwd() / expanded)
    lex_target = Path(os.path.abspath(str(uncollapsed)))
    canon_parent = Path(os.path.realpath(str(uncollapsed.parent)))
    canon_target = Path(os.path.realpath(str(uncollapsed)))
    candidates = (lex_target, canon_target, canon_parent / uncollapsed.name)

    # 1. Refuse protected project directories (raw/historical/original A & B).
    ancestors_and_self = (uncollapsed, *uncollapsed.parents)
    for rel in PROTECTED_DIRS:
        prot_raw = _utils.PROJECT_ROOT / rel
        prot_variants = (
            Path(os.path.abspath(str(prot_raw))),
            Path(os.path.realpath(str(prot_raw))),
        )
        in_protected = any(
            _is_within(cand, pv) for cand in candidates for pv in prot_variants
        ) or (
            prot_raw.exists()
            and any(_same_file_safe(anc, prot_raw) for anc in ancestors_and_self)
        )
        if in_protected:
            raise PermissionError(
                f"Refusing to write validation report into protected directory '{rel}': {raw_target}."
            )

    # 2. Refuse canonical profile manifest, manifest directory, any submission_*.json
    #    inside manifest_dir, or any alias/hardlink matching an existing manifest file.
    lex_manifest_dir = Path(os.path.abspath(str(manifest_dir)))
    canon_manifest_dir = Path(os.path.realpath(str(manifest_dir)))
    manifest_dir_variants = (lex_manifest_dir, canon_manifest_dir)
    manifest_file_variants = (
        Path(os.path.abspath(str(manifest_path))),
        Path(os.path.realpath(str(manifest_path))),
    )

    if any(cand in manifest_file_variants for cand in candidates) or _same_file_safe(
        uncollapsed, manifest_path
    ):
        raise PermissionError(
            f"Refusing to write validation report to canonical submission manifest or alias: {manifest_path}."
        )

    if any(cand in manifest_dir_variants for cand in candidates):
        raise ValueError(
            f"Refusing to write validation report to manifests directory: {manifest_dir}."
        )

    in_manifest_dir = any(
        _is_within(cand, mdv) for cand in candidates for mdv in manifest_dir_variants
    ) or (
        manifest_dir.is_dir()
        and any(_same_file_safe(anc, manifest_dir) for anc in ancestors_and_self)
    )
    if in_manifest_dir:
        if any(_is_submission_manifest_name(p.name) for p in (*candidates, uncollapsed)):
            raise PermissionError(
                f"Refusing to write validation report to submission manifest path inside {manifest_dir}: {uncollapsed.name}."
            )
        if os.path.lexists(uncollapsed) or any(os.path.lexists(cand) for cand in candidates):
            raise PermissionError(
                f"Refusing to overwrite existing manifest file inside {manifest_dir}: {uncollapsed}."
            )

    if os.path.exists(uncollapsed) and manifest_dir.is_dir():
        try:
            for entry in manifest_dir.iterdir():
                if _same_file_safe(uncollapsed, entry):
                    raise PermissionError(
                        f"Refusing to write validation report aliasing existing manifest file: {entry}."
                    )
        except OSError as exc:
            raise PermissionError(
                f"Unable to verify manifest directory isolation for {manifest_dir}: {exc}"
            ) from exc

    # 3. Refuse aliasing submission CSV, test source, sample_submission CSV, or lock file.
    for label, ref_path in protected_files:
        if ref_path is None:
            continue
        ref_variants = (
            Path(os.path.abspath(str(ref_path))),
            Path(os.path.realpath(str(ref_path))),
        )
        if any(cand in ref_variants for cand in candidates) or _same_file_safe(
            uncollapsed, ref_path
        ):
            raise PermissionError(
                f"Refusing to write validation report over {label}: {ref_path}."
            )

    # 4. Refuse symlinks (including dangling symlinks).
    if uncollapsed.is_symlink() or lex_target.is_symlink():
        raise PermissionError(
            f"Refusing to write validation report to a symlink: {raw_target}."
        )

    # 5. Refuse existing directories and non-directory (or broken symlink) ancestors.
    if uncollapsed.is_dir() or canon_target.is_dir():
        raise ValueError(
            f"Refusing to write validation report to an existing directory: {raw_target}."
        )
    for ancestor in uncollapsed.parents:
        if os.path.lexists(ancestor):
            if not ancestor.is_dir():
                raise ValueError(
                    f"Refusing to write validation report: parent component is not a directory ({ancestor})."
                )
            break

    # 6. Refuse overwriting any pre-existing file/entry unconditionally.
    if os.path.lexists(uncollapsed) or os.path.lexists(canon_target):
        raise FileExistsError(
            f"Refusing to overwrite existing file at --write-validation-report: {uncollapsed}. "
            "Choose a new, non-existent file path."
        )

    return uncollapsed, canon_parent / uncollapsed.name


def _write_validation_report_exclusive(
    payload: Mapping[str, Any],
    *,
    revalidate: Callable[[], tuple[Path, Path]],
) -> Path:
    """Serialize strict RFC-8259 JSON and place it atomically without overwriting."""
    uncollapsed, canon_target = revalidate()
    clean = _sanitize_for_json(payload)
    text = json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    data = text.encode("utf-8")

    uncollapsed.parent.mkdir(parents=True, exist_ok=True)
    uncollapsed, canon_target = revalidate()
    canon_parent = canon_target.parent
    tmp_path = canon_parent / f".{canon_target.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:12]}"
    created_tmp = False
    try:
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        created_tmp = True
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if (
            uncollapsed.is_symlink()
            or Path(os.path.realpath(str(uncollapsed.parent))) != canon_parent
        ):
            raise PermissionError(
                f"Refusing to write validation report: target path changed during write ({uncollapsed})."
            )
        try:
            os.link(tmp_path, canon_target)
        except FileExistsError as exc:
            raise FileExistsError(
                f"Refusing to overwrite existing file at --write-validation-report: {uncollapsed}. "
                "Choose a new, non-existent file path."
            ) from exc
        except OSError as exc:
            if exc.errno not in {errno.EPERM, errno.EOPNOTSUPP, errno.ENOTSUP, errno.EXDEV}:
                raise
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
            try:
                dest_fd = os.open(canon_target, flags, 0o644)
            except FileExistsError as exists_exc:
                raise FileExistsError(
                    f"Refusing to overwrite existing file at --write-validation-report: {uncollapsed}. "
                    "Choose a new, non-existent file path."
                ) from exists_exc
            with os.fdopen(dest_fd, "wb") as dest_fh:
                dest_fh.write(data)
                dest_fh.flush()
                os.fsync(dest_fh.fileno())
    finally:
        if created_tmp:
            tmp_path.unlink(missing_ok=True)
    return uncollapsed


def _safe_dataset_fingerprint(raw_dir: Path) -> dict[str, Any] | None:
    """Return raw dataset fingerprint when all canonical raw CSVs exist, else None."""
    if not raw_dir.is_dir():
        return None
    try:
        return dataset_fingerprint(raw_dir)
    except FileNotFoundError:
        return None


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
        help=(
            "Skip inference and only stream-validate the existing submission file "
            "(strictly read-only by default; does not modify canonical manifests or "
            "acquire logs/.heavy_job.lock unless --lock is explicitly passed)."
        ),
    )
    parser.add_argument(
        "--write-validation-report",
        type=str,
        default=None,
        help=(
            "Optional path to write a standalone strict JSON validation report "
            "(requires --validate-only; must be a new, non-existent file path — "
            "refuses symlinks, directories, hardlinks, existing files, protected "
            "directories, input/submission paths, and manifest aliases)."
        ),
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
        help="Force acquiring logs/.heavy_job.lock even on smoke profile or with --validate-only.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.write_validation_report is not None and not args.validate_only:
        print(
            "[scripts.predict] ERROR: --write-validation-report can only be used together with --validate-only.",
            file=sys.stderr,
            flush=True,
        )
        return 2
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
    manifest_path = manifest_dir / f"submission_{prof}.json"

    sub_path = scoped_submission_path(cfg, prof, override=args.output)
    sample_sub_path: Path | None = None
    if args.sample_sub is not None:
        sample_sub_path = resolve_path(args.sample_sub)
    elif prof == "full" and args.test_path is None:
        cand_sample = raw_dir / "sample_submission.csv"
        if cand_sample.is_file():
            sample_sub_path = cand_sample

    try:
        test_path = resolve_test_source(cfg, prof, override=args.test_path)
    except FileNotFoundError as exc:
        if args.validate_only:
            if args.write_validation_report is not None:
                fallback_test = resolve_path(args.test_path) if args.test_path is not None else None
                try:
                    _validate_report_output_path(
                        args.write_validation_report,
                        manifest_dir=manifest_dir,
                        manifest_path=manifest_path,
                        protected_files=(
                            ("submission CSV", sub_path),
                            ("test source", fallback_test),
                            ("sample submission CSV", sample_sub_path),
                            ("heavy job lock", lock_path),
                        ),
                    )
                except (ValueError, PermissionError, FileExistsError) as path_exc:
                    print(f"[scripts.predict] ERROR: {path_exc}", file=sys.stderr, flush=True)
                    return 2
            print(f"[scripts.predict] ERROR: {exc}", file=sys.stderr, flush=True)
            return 1
        raise

    protected_report_files: tuple[tuple[str, Path | None], ...] = (
        ("submission CSV", sub_path),
        ("test source", test_path),
        ("sample submission CSV", sample_sub_path),
        ("heavy job lock", lock_path),
    )

    if args.validate_only and args.write_validation_report is not None:
        try:
            _validate_report_output_path(
                args.write_validation_report,
                manifest_dir=manifest_dir,
                manifest_path=manifest_path,
                protected_files=protected_report_files,
            )
        except (ValueError, PermissionError, FileExistsError) as exc:
            print(f"[scripts.predict] ERROR: {exc}", file=sys.stderr, flush=True)
            return 2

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
        try:
            val_report = validate_submission_streaming(
                sub_path,
                test_path,
                sample_sub_path=sample_sub_path,
                chunk_size=args.chunk_size,
                require_all_four_meters=True,
                raise_on_error=False,
            )
        except FileNotFoundError as exc:
            if args.validate_only:
                print(f"[scripts.predict] ERROR: {exc}", file=sys.stderr, flush=True)
                return 1
            raise

    status = "PASS" if val_report["valid"] else "FAIL"

    if args.validate_only:
        written_report: Path | None = None
        if args.write_validation_report is not None:
            ds_fp = _safe_dataset_fingerprint(raw_dir)
            code_fp = pipeline_code_fingerprint()
            cfg_sha = config_hash(cfg)
            report_doc: dict[str, Any] = {
                "report_type": "submission_validation_report",
                "generated_at_utc": utc_now_iso(),
                "read_only_manifest_preserved": True,
                "profile": prof,
                "valid": bool(val_report["valid"]),
                "status": status,
                "kaggle_status": KAGGLE_STATUS_LOCKED,
                "validate_only": True,
                "submission_path": str(sub_path),
                "test_source": str(test_path),
                **({"sample_submission_csv": str(sample_sub_path)} if sample_sub_path else {}),
                "rows_submission": val_report["rows_submission"],
                "size_bytes": val_report["size_bytes"],
                "sha256": val_report["sha256"],
                "code_version": code_fp,
                "config_hash": cfg_sha,
                "dataset_fingerprint": ds_fp,
                "runtime_sec": float(val_report["runtime_sec"]),
                "peak_ram_gib": get_peak_ram_gib(),
                "validation": val_report,
            }
            try:
                written_report = _write_validation_report_exclusive(
                    report_doc,
                    revalidate=lambda: _validate_report_output_path(
                        args.write_validation_report,
                        manifest_dir=manifest_dir,
                        manifest_path=manifest_path,
                        protected_files=protected_report_files,
                    ),
                )
            except (ValueError, PermissionError, FileExistsError, OSError) as exc:
                print(f"[scripts.predict] ERROR: {exc}", file=sys.stderr, flush=True)
                return 2

        mode_summary = (
            f"report={written_report}" if written_report is not None else "read_only=True"
        )
        if not val_report["valid"]:
            print(
                f"[scripts.predict] VALIDATION FAILED ({len(val_report['errors'])} error(s)) | "
                f"{mode_summary}: " + " | ".join(val_report["errors"][:5]),
                file=sys.stderr,
                flush=True,
            )
            return 1

        print(
            f"[scripts.predict] PASS | profile={prof} | rows={val_report['rows_submission']:,} | "
            f"size={val_report['size_mib']:.2f} MiB | sha256={val_report['sha256'][:16]}... | "
            f"kaggle_status={KAGGLE_STATUS_LOCKED} | {mode_summary}",
            flush=True,
        )
        return 0

    ds_fp = dataset_fingerprint(raw_dir) if raw_dir.exists() else None
    code_fp = pipeline_code_fingerprint()
    cfg_sha = config_hash(cfg)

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
