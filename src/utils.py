"""Shared utilities: config loading, RAM telemetry, atomic I/O, locking,
fingerprinting, thread caps, and experiment manifests (Master Prompt §11).
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata as importlib_metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import socket
import sys
from typing import Any, Iterator, Mapping, Sequence
import uuid
import warnings

import numpy as np
import pandas as pd
import psutil
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = PROJECT_ROOT / "configs"
DEFAULT_LOCK_PATH = PROJECT_ROOT / "logs" / ".heavy_job.lock"
DEFAULT_MANIFEST_DIR = PROJECT_ROOT / "artifacts" / "manifests"
DEFAULT_AUDIT_JSON = PROJECT_ROOT / "logs" / "workers" / "data-eng" / "wave0_data_env_audit.json"

PROTECTED_DIRS = (
    "ashrae-energy-prediction (2)",
    "task_A",
    "task_B",
    "results/historical",
)

RAW_CSV_FILENAMES = (
    "building_metadata.csv",
    "weather_train.csv",
    "weather_test.csv",
    "train.csv",
    "test.csv",
    "sample_submission.csv",
)

DEFAULT_TRACKED_PACKAGES = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "lightgbm",
    "catboost",
    "optuna",
    "pyarrow",
    "joblib",
    "matplotlib",
    "seaborn",
    "pytest",
    "psutil",
    "pyyaml",
    "holidays",
)

VALID_MANIFEST_STATUSES = frozenset(
    {"PENDING", "RUNNING", "PASS", "FAIL", "BLOCKED", "NOT RUN"}
)

MANIFEST_REQUIRED_FIELDS = (
    "exp_id",
    "phase",
    "description",
    "reference_id",
    "dataset_fingerprint",
    "code_version",
    "config_hash",
    "feature_schema",
    "package_versions",
    "os_arch",
    "seed",
    "threads",
    "folds",
    "meters",
    "rows",
    "profile",
    "status",
    "rmsle_masked",
    "rmsle_all_rows",
    "rmsle_by_meter",
    "rmsle_by_fold",
    "pooled_oof_rmsle",
    "delta_vs_ref",
    "runtime_sec",
    "peak_ram_gib",
    "params",
    "decision",
    "artifact_paths",
    "protocol_tag",
)

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


class HeavyJobLockError(RuntimeError):
    """Raised when another live HEAVY job already holds the lock file."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def assert_not_protected_path(path: str | Path) -> None:
    """Prevent accidental writes into raw/historical/original A/B directories."""
    resolved = Path(path).resolve()
    for rel in PROTECTED_DIRS:
        protected = (PROJECT_ROOT / rel).resolve()
        if resolved == protected or protected in resolved.parents:
            raise PermissionError(
                f"Refusing to write into protected path {resolved} (inside {rel})."
            )


# ---------------------------------------------------------------------------
# Config YAML loader & profile resolver
# ---------------------------------------------------------------------------

def resolve_profile_path(profile_or_path: str | Path) -> Path:
    """Resolve a profile name ('smoke', 'standard', 'full') or YAML file path."""
    candidate = Path(profile_or_path)
    if candidate.suffix in {".yaml", ".yml"} or candidate.exists():
        if not candidate.exists():
            raise FileNotFoundError(f"Config file not found: {candidate}")
        return candidate.resolve()
    by_name = DEFAULT_CONFIG_DIR / f"{profile_or_path}.yaml"
    if not by_name.exists():
        available = sorted(p.stem for p in DEFAULT_CONFIG_DIR.glob("*.yaml"))
        raise FileNotFoundError(
            f"Unknown profile {profile_or_path!r}. Expected YAML path or one of: {available}"
        )
    return by_name.resolve()


def load_config(profile_or_path: str | Path) -> dict[str, Any]:
    """Load and validate a profile YAML configuration."""
    cfg_path = resolve_profile_path(profile_or_path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {cfg_path} did not parse to a mapping.")
    required_top = ("profile", "resources", "paths", "data", "cv", "models")
    missing = [k for k in required_top if k not in cfg]
    if missing:
        raise ValueError(f"Config {cfg_path} missing required top-level keys: {missing}")
    cfg["_config_path"] = str(cfg_path)
    return cfg


# ---------------------------------------------------------------------------
# Cross-platform hardware, RAM telemetry & thread caps
# ---------------------------------------------------------------------------

def get_rss_gib() -> float:
    """Current process resident set size (GiB)."""
    return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0**3)


def get_peak_ram_gib() -> float:
    """Peak RSS (GiB) handling macOS (bytes) vs Linux (KiB) `ru_maxrss` units."""
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return raw / (1024.0**3)
    return raw / (1024.0**2)


def get_memory_info() -> dict[str, float]:
    """Cross-platform system and process memory telemetry (GiB)."""
    vm = psutil.virtual_memory()
    return {
        "system_total_gib": round(float(vm.total) / (1024.0**3), 4),
        "system_available_gib": round(float(vm.available) / (1024.0**3), 4),
        "system_used_pct": round(float(vm.percent), 2),
        "process_rss_gib": round(get_rss_gib(), 4),
        "process_peak_rss_gib": round(get_peak_ram_gib(), 4),
    }


def format_memory_info() -> str:
    """Concise one-line RAM summary suitable for logs."""
    info = get_memory_info()
    return (
        f"RSS={info['process_rss_gib']:.2f}GiB "
        f"(peak={info['process_peak_rss_gib']:.2f}GiB) | "
        f"SysAvail={info['system_available_gib']:.2f}/{info['system_total_gib']:.2f}GiB "
        f"({info['system_used_pct']:.1f}% used)"
    )


def get_hardware_summary() -> dict[str, Any]:
    """Structured OS, architecture, Python, CPU, and RAM metadata."""
    vm = psutil.virtual_memory()
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.mac_ver()[0] if sys.platform == "darwin" else platform.version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "total_ram_gib": round(float(vm.total) / (1024.0**3), 4),
    }


def get_package_versions(
    packages: Sequence[str] = DEFAULT_TRACKED_PACKAGES,
) -> dict[str, str | None]:
    """Return installed versions for tracked packages (`None` if absent)."""
    out: dict[str, str | None] = {}
    for pkg in packages:
        try:
            out[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            out[pkg] = None
    return out


def apply_thread_caps(n_threads: int) -> dict[str, str]:
    """Apply OpenMP/BLAS thread environment caps safely."""
    n = int(n_threads)
    if n < 1:
        raise ValueError(f"n_threads must be >= 1, got {n}")
    val = str(n)
    applied: dict[str, str] = {}
    for var in THREAD_ENV_VARS:
        os.environ[var] = val
        applied[var] = val
    return applied


def check_memory_budget(
    soft_gib: float = 6.5,
    hard_gib: float = 9.5,
    *,
    context: str = "",
    raise_on_hard: bool = True,
) -> dict[str, Any]:
    """Check current process RSS against soft/hard GiB ceilings."""
    info = get_memory_info()
    rss = info["process_rss_gib"]
    label = f" [{context}]" if context else ""
    status = "OK"
    if rss >= float(hard_gib):
        status = "HARD_EXCEEDED"
        msg = (
            f"Process RSS {rss:.2f} GiB exceeded hard ceiling {hard_gib:.2f} GiB"
            f"{label} ({format_memory_info()})"
        )
        if raise_on_hard:
            raise MemoryError(msg)
        warnings.warn(msg, ResourceWarning, stacklevel=2)
    elif rss >= float(soft_gib):
        status = "SOFT_EXCEEDED"
        warnings.warn(
            f"Process RSS {rss:.2f} GiB exceeded soft budget {soft_gib:.2f} GiB"
            f"{label} ({format_memory_info()})",
            ResourceWarning,
            stacklevel=2,
        )
    return {"status": status, "soft_gib": float(soft_gib), "hard_gib": float(hard_gib), **info}


def release_memory() -> int:
    """Trigger garbage collection and return count of collected objects."""
    return gc.collect()


# ---------------------------------------------------------------------------
# Atomic file writers (.tmp.<pid>.<token> + os.replace)
# ---------------------------------------------------------------------------

def _make_tmp_path(target: Path) -> Path:
    token = uuid.uuid4().hex[:8]
    return target.parent / f".{target.name}.tmp.{os.getpid()}.{token}"


def _sanitize_for_json(obj: Any) -> Any:
    """Convert numpy/Path objects and map NaN/Inf strictly to None (JSON null)."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_json(x) for x in obj.tolist()]
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_for_json(x) for x in obj]
    return str(obj)


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    target = Path(path)
    assert_not_protected_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _make_tmp_path(target)
    try:
        with tmp.open("w", encoding=encoding) as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(path: str | Path, payload: Any, indent: int = 2) -> Path:
    clean = _sanitize_for_json(payload)
    text = json.dumps(clean, indent=indent, ensure_ascii=False, allow_nan=False) + "\n"
    return atomic_write_text(path, text, encoding="utf-8")


def atomic_write_csv(
    path: str | Path,
    df: pd.DataFrame,
    *,
    index: bool = False,
    **to_csv_kwargs: Any,
) -> Path:
    target = Path(path)
    assert_not_protected_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _make_tmp_path(target)
    try:
        df.to_csv(tmp, index=index, **to_csv_kwargs)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_parquet(
    path: str | Path,
    df: pd.DataFrame,
    *,
    compression: str = "snappy",
    index: bool = False,
) -> Path:
    target = Path(path)
    assert_not_protected_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _make_tmp_path(target)
    try:
        df.to_parquet(tmp, engine="pyarrow", compression=compression, index=index)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_npy(path: str | Path, arr: np.ndarray) -> Path:
    target = Path(path)
    assert_not_protected_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _make_tmp_path(target)
    try:
        with tmp.open("wb") as fh:
            np.save(fh, arr)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return target


# ---------------------------------------------------------------------------
# Single-HEAVY-job PID file lock (never kills live user processes)
# ---------------------------------------------------------------------------

def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        if not psutil.pid_exists(pid):
            return False
        proc = psutil.Process(pid)
        return proc.status() != psutil.STATUS_ZOMBIE
    except (psutil.NoSuchProcess, ProcessLookupError):
        return False
    except (psutil.AccessDenied, PermissionError):
        # Process exists but belongs to another user/context -> treat as LIVE
        return True


class HeavyJobLock:
    """Exclusive PID lock preventing concurrent HEAVY jobs on 16 GiB RAM."""

    def __init__(
        self,
        lock_path: str | Path = DEFAULT_LOCK_PATH,
        *,
        owner: str = "unknown",
        task_id: str = "heavy-job",
    ) -> None:
        self.lock_path = Path(lock_path)
        self.owner = str(owner)
        self.task_id = str(task_id)
        self.pid = os.getpid()
        self._token = uuid.uuid4().hex
        self._acquired = False

    def _read_existing(self) -> dict[str, Any]:
        try:
            return json.loads(self.lock_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _try_create_exclusive(self) -> bool:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "owner": self.owner,
            "pid": self.pid,
            "task_id": self.task_id,
            "token": self._token,
            "hostname": socket.gethostname(),
            "acquired_at_utc": utc_now_iso(),
        }
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        try:
            fd = os.open(str(self.lock_path), flags, 0o644)
        except FileExistsError:
            return False
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
        except BaseException:
            self.lock_path.unlink(missing_ok=True)
            raise
        return True

    def acquire(self) -> "HeavyJobLock":
        if self._acquired:
            return self
        for attempt in range(2):
            if self._try_create_exclusive():
                self._acquired = True
                return self
            info = self._read_existing()
            other_pid = info.get("pid")
            other_host = info.get("hostname")
            same_host = (other_host is None) or (other_host == socket.gethostname())
            if isinstance(other_pid, int) and same_host and not _is_pid_alive(other_pid):
                if attempt == 0:
                    warnings.warn(
                        f"Removing stale HEAVY job lock at {self.lock_path} "
                        f"(dead PID={other_pid}, owner={info.get('owner')}, "
                        f"task={info.get('task_id')}).",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self.lock_path.unlink(missing_ok=True)
                    continue
            raise HeavyJobLockError(
                f"Cannot acquire HEAVY job lock {self.lock_path}: held by live process "
                f"pid={other_pid}, owner={info.get('owner')!r}, task={info.get('task_id')!r}, "
                f"acquired_at={info.get('acquired_at_utc')!r}. Refusing concurrent HEAVY execution."
            )
        raise HeavyJobLockError(f"Failed to acquire lock {self.lock_path} after stale cleanup.")

    def release(self) -> None:
        if not self._acquired:
            return
        try:
            info = self._read_existing()
            if info.get("pid") == self.pid and info.get("token") == self._token:
                self.lock_path.unlink(missing_ok=True)
        finally:
            self._acquired = False

    def __enter__(self) -> "HeavyJobLock":
        return self.acquire()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


@contextmanager
def heavy_job_lock(
    owner: str,
    task_id: str,
    lock_path: str | Path = DEFAULT_LOCK_PATH,
    enabled: bool = True,
) -> Iterator[HeavyJobLock | None]:
    """Context manager wrapper around `HeavyJobLock` (no-op when `enabled=False`)."""
    if not enabled:
        yield None
        return
    lock = HeavyJobLock(lock_path=lock_path, owner=owner, task_id=task_id)
    with lock:
        yield lock


# ---------------------------------------------------------------------------
# Deterministic fingerprinting
# ---------------------------------------------------------------------------

def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Stream SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def config_hash(cfg: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 hash of a config mapping (ignores private `_` keys)."""
    filtered = {k: v for k, v in cfg.items() if not str(k).startswith("_")}
    canonical = json.dumps(
        _sanitize_for_json(filtered),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def code_fingerprint(
    src_dir: str | Path | None = None,
    *,
    only_files: Sequence[str] | None = None,
    extra_files: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Hash `src/*.py` (and optional extra files) deterministically."""
    base_dir = Path(src_dir) if src_dir is not None else (PROJECT_ROOT / "src")
    file_hashes: dict[str, str] = {}
    if only_files is not None:
        paths = [base_dir / name for name in sorted(only_files)]
    else:
        paths = sorted(base_dir.glob("*.py"))
    for p in paths:
        if p.exists() and p.is_file():
            file_hashes[p.name] = file_sha256(p)
    if extra_files:
        for ep in sorted(Path(x) for x in extra_files):
            if ep.exists() and ep.is_file():
                try:
                    key = str(ep.resolve().relative_to(PROJECT_ROOT))
                except ValueError:
                    key = str(ep)
                file_hashes[key] = file_sha256(ep)
    combined = hashlib.sha256(
        json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {"combined_sha256": combined, "files": file_hashes}


def dataset_fingerprint(
    data_dir: str | Path | None = None,
    *,
    audit_json: str | Path | None = DEFAULT_AUDIT_JSON,
    filenames: Sequence[str] = RAW_CSV_FILENAMES,
    force_rehash: bool = False,
) -> dict[str, Any]:
    """Return verified dataset fingerprint dict.

    Uses cached SHA-256s from Wave 0 audit JSON when every file exists and its
    exact byte size matches; otherwise streams SHA-256 directly.
    """
    ddir = Path(data_dir) if data_dir is not None else (PROJECT_ROOT / "data" / "raw")
    cached_files: dict[str, dict[str, Any]] = {}
    source = "computed"
    if not force_rehash and audit_json is not None:
        aj = Path(audit_json)
        if aj.exists():
            try:
                raw = json.loads(aj.read_text(encoding="utf-8"))
                cached_files = raw.get("dataset", {}).get("files", {})
            except Exception:
                cached_files = {}

    entries: dict[str, dict[str, Any]] = {}
    all_from_cache = bool(cached_files)
    for fn in sorted(filenames):
        fp = ddir / fn
        if not fp.exists():
            raise FileNotFoundError(f"Expected raw dataset file missing: {fp}")
        st = fp.stat()
        c_entry = cached_files.get(fn)
        if (
            c_entry is not None
            and int(c_entry.get("size_bytes", -1)) == int(st.st_size)
            and isinstance(c_entry.get("sha256"), str)
            and len(c_entry["sha256"]) == 64
        ):
            sha = c_entry["sha256"]
            verified_via = "wave0_audit_cache_size_matched"
        else:
            sha = file_sha256(fp)
            verified_via = "sha256_stream"
            all_from_cache = False
        entries[fn] = {
            "size_bytes": int(st.st_size),
            "sha256": sha,
            "verified_via": verified_via,
        }

    if all_from_cache:
        source = "wave0_audit_cache_size_matched"

    combined_payload = {fn: {"size_bytes": v["size_bytes"], "sha256": v["sha256"]} for fn, v in entries.items()}
    combined = hashlib.sha256(
        json.dumps(combined_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "combined_sha256": combined,
        "source": source,
        "data_dir": str(ddir),
        "files": entries,
    }


# ---------------------------------------------------------------------------
# Experiment manifest writer (Master Prompt §11)
# ---------------------------------------------------------------------------

def write_manifest(
    *,
    exp_id: str,
    phase: str,
    description: str,
    profile: str,
    status: str,
    reference_id: str | None = None,
    dataset_fp: dict[str, Any] | str | None = None,
    code_version: dict[str, Any] | str | None = None,
    cfg_hash: str | None = None,
    feature_schema: dict[str, Any] | list[str] | None = None,
    package_versions: dict[str, str | None] | None = None,
    os_arch: dict[str, Any] | str | None = None,
    seed: int = 42,
    threads: int | None = None,
    folds: Sequence[int] | int | None = None,
    meters: Sequence[int] | None = None,
    rows: dict[str, Any] | int | None = None,
    rmsle_masked: float | None = None,
    rmsle_all_rows: float | None = None,
    rmsle_by_meter: dict[str, float | None] | None = None,
    rmsle_by_fold: dict[str, float | None] | None = None,
    pooled_oof_rmsle: float | None = None,
    delta_vs_ref: float | None = None,
    runtime_sec: float | None = None,
    peak_ram_gib: float | None = None,
    params: dict[str, Any] | None = None,
    decision: str | None = None,
    artifact_paths: dict[str, str] | list[str] | None = None,
    protocol_tag: str = "reference_cv",
    notes: str | None = None,
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    output_path: str | Path | None = None,
) -> Path:
    """Atomically write an experiment manifest honoring Master Prompt §11.

    Missing metrics are ALWAYS written as JSON `null` (`None`), never `0`.
    """
    if status not in VALID_MANIFEST_STATUSES:
        raise ValueError(
            f"Invalid manifest status {status!r}; must be in {sorted(VALID_MANIFEST_STATUSES)}"
        )

    now = utc_now_iso()
    target = (
        Path(output_path)
        if output_path is not None
        else Path(manifest_dir) / f"{exp_id}_{profile}.json"
    )

    created_at = now
    if target.exists():
        try:
            prev = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(prev.get("created_at_utc"), str):
                created_at = prev["created_at_utc"]
        except Exception:
            pass

    payload = {
        "schema_version": "1.0",
        "exp_id": str(exp_id),
        "phase": str(phase),
        "description": str(description),
        "reference_id": reference_id,
        "dataset_fingerprint": dataset_fp,
        "code_version": code_version if code_version is not None else code_fingerprint(),
        "config_hash": cfg_hash,
        "feature_schema": feature_schema,
        "package_versions": package_versions if package_versions is not None else get_package_versions(),
        "os_arch": os_arch if os_arch is not None else get_hardware_summary(),
        "seed": int(seed),
        "threads": int(threads) if threads is not None else None,
        "folds": list(folds) if isinstance(folds, (list, tuple)) else folds,
        "meters": [int(m) for m in meters] if meters is not None else None,
        "rows": rows,
        "profile": str(profile),
        "status": str(status),
        "rmsle_masked": rmsle_masked,
        "rmsle_all_rows": rmsle_all_rows,
        "rmsle_by_meter": rmsle_by_meter,
        "rmsle_by_fold": rmsle_by_fold,
        "pooled_oof_rmsle": pooled_oof_rmsle,
        "delta_vs_ref": delta_vs_ref,
        "runtime_sec": round(float(runtime_sec), 3) if runtime_sec is not None else None,
        "peak_ram_gib": round(float(peak_ram_gib), 4) if peak_ram_gib is not None else None,
        "params": params,
        "decision": decision,
        "artifact_paths": artifact_paths if artifact_paths is not None else {},
        "protocol_tag": str(protocol_tag),
        "notes": notes,
        "created_at_utc": created_at,
        "updated_at_utc": now,
    }
    return atomic_write_json(target, payload)
