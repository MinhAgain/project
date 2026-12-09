"""End-to-end ASHRAE GEPIII training, chunked inference, and streaming validation.

Shared by `scripts/task_D.py`, `scripts/evaluate.py`, `scripts/train.py`, and
`scripts/predict.py`. Enforces:
- Full continuous 2016–2018 weather preparation (`prepare_weather` ->
  `add_weather_features`) STRICTLY BEFORE any test chunking (`DEC-017`).
- Explicit single-pass leakage-proof `FeatureBuilder` workflow
  (`fit_transform_train` -> `freeze_for_inference` -> `transform_inference`,
  `DEC-007`) with `is_frozen_` assertions on save and reload.
- Profile-scoped outputs (`full` writes canonical files; `smoke`/`standard`
  write `*_smoke.*` / `*_standard.*` so they never overwrite full artifacts,
  `DEC-005`).
- Fixed full-2016 iteration scaling (`round(mean_best_iter * scale_factor)`,
  default `1.15`, `DEC-009`) with zero validation/test label usage.
- Deterministic 256-row reload parity verification (`max_abs_diff <= 1e-6`).
- Atomic chunk checkpoints (`pred_chunks/chunk_XXXX.csv` + `.meta.json`) and
  atomic submission assembly (`outputs/submission.csv` for `full`).
- Strict non-finite rejection via `assert_finite_predictions` (never silent `0`).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config as C
from src.cleaning import make_clean_mask
from src.common import build_base
from src.data import prepare_building, prepare_weather
from src.features import DEFAULT_BASE_TEMP_C, FeatureBuilder, add_weather_features
from src.models import (
    DEFAULT_THREADS,
    MODEL_REGISTRY,
    assert_finite_predictions,
    validate_weights,
)
from src.utils import (
    PROJECT_ROOT,
    assert_not_protected_path,
    atomic_write_json,
    check_memory_budget,
    code_fingerprint,
    config_hash,
    dataset_fingerprint,
    file_sha256,
    get_peak_ram_gib,
    release_memory,
    utc_now_iso,
    write_manifest,
)

SELECTED_FEATURES_SCHEMA_VERSION = "1.0"
DEFAULT_FULL_ITER_SCALE = 1.15
DEFAULT_MAX_CHUNK_SIZE = 2_000_000
DEFAULT_CHUNK_SIZE = 1_000_000
RELOAD_PARITY_ROWS = 256
RELOAD_PARITY_TOL = 1e-6
SUBMISSION_HEADER = "row_id,meter_reading"
ALL_REQUIRED_METERS = (0, 1, 2, 3)

_MODEL_CODE_FILES: tuple[str, ...] = (
    "src/config.py",
    "src/common.py",
    "src/data.py",
    "src/cleaning.py",
    "src/features.py",
    "src/models.py",
    "src/utils.py",
    "src/evaluation.py",
    "src/pipeline.py",
)

_PRIMARY_USE_CODES: dict[str, int] = {name: i for i, name in enumerate(C.PRIMARY_USES)}


# ---------------------------------------------------------------------------
# Path, scoping, and atomic joblib helpers
# ---------------------------------------------------------------------------


def resolve_path(path_like: str | Path) -> Path:
    """Resolve relative paths against `PROJECT_ROOT`."""
    p = Path(path_like)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def scoped_result_path(
    results_dir: str | Path, stem: str, profile: str, ext: str = ".csv"
) -> Path:
    """Return canonical path for `full` and `*_profile` path for non-full profiles."""
    rdir = resolve_path(results_dir)
    if not ext.startswith("."):
        ext = f".{ext}"
    fname = f"{stem}{ext}" if profile == "full" else f"{stem}_{profile}{ext}"
    out = rdir / fname
    assert_not_protected_path(out)
    return out


def scoped_submission_path(
    cfg: Mapping[str, Any],
    profile: str,
    override: str | Path | None = None,
) -> Path:
    """Resolve submission CSV path ensuring non-full never overwrites `submission.csv`."""
    if override is not None:
        out = resolve_path(override)
    else:
        cfg_sub = cfg.get("paths", {}).get("submission_path")
        if cfg_sub:
            out = resolve_path(cfg_sub)
        else:
            out_dir = resolve_path(cfg.get("paths", {}).get("outputs_dir", "outputs"))
            fname = "submission.csv" if profile == "full" else f"submission_{profile}.csv"
            out = out_dir / fname
    if profile != "full" and override is None and out.name == "submission.csv":
        out = out.with_name(f"submission_{profile}.csv")
    assert_not_protected_path(out)
    return out


def parse_meters_arg(
    raw: str | Sequence[int] | None, cfg: Mapping[str, Any] | None = None
) -> list[int]:
    """Parse and validate requested meter IDs (`subset of [0, 1, 2, 3]`)."""
    if raw is None:
        default_m = (cfg or {}).get("data", {}).get("meters", list(C.METERS))
        meters = [int(m) for m in default_m]
    elif isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            raise ValueError("Empty --meters argument.")
        meters = [int(p) for p in parts]
    else:
        meters = [int(m) for m in raw]
    invalid = [m for m in meters if m not in ALL_REQUIRED_METERS]
    if invalid:
        raise ValueError(f"Invalid meter IDs {invalid}; expected subset of [0, 1, 2, 3].")
    return sorted(set(meters))


def resolve_threads(cfg: Mapping[str, Any], override: int | None = None) -> int:
    """Resolve safe CPU thread cap respecting Apple M1 Pro exclusive maximum."""
    res = cfg.get("resources", {})
    max_cap = int(res.get("threads_max_exclusive", 8))
    default_t = int(res.get("n_jobs", res.get("threads_default", DEFAULT_THREADS)))
    chosen = default_t if override is None else int(override)
    if chosen < 1:
        raise ValueError(f"threads must be >= 1, got {chosen}.")
    if chosen > max_cap:
        print(
            f"[WARN] Requested threads={chosen} exceeds config cap={max_cap}; clamping to {max_cap}.",
            flush=True,
        )
        chosen = max_cap
    return chosen


def atomic_joblib_dump(payload: Any, path: str | Path, compress: int = 0) -> Path:
    """Atomically write joblib file via `<target>.tmp.<pid>` + `fsync` + `os.replace`."""
    target = Path(path)
    assert_not_protected_path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f"{target.name}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as fh:
            joblib.dump(payload, fh, compress=compress)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def pipeline_code_fingerprint() -> dict[str, Any]:
    """Return combined SHA-256 fingerprint of core pipeline modules."""
    existing = [Path(p).name for p in _MODEL_CODE_FILES if (PROJECT_ROOT / p).is_file()]
    fp = code_fingerprint(only_files=existing)
    if not fp.get("files"):
        raise RuntimeError(
            f"pipeline_code_fingerprint hashed 0 files from {_MODEL_CODE_FILES}."
        )
    return fp


def short_sha256(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest of a JSON-serializable object."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _canonicalize_ts(series: pd.Series) -> pd.Series:
    ts = pd.to_datetime(series)
    if getattr(ts.dt, "tz", None) is not None:
        raise ValueError("Expected tz-naive timestamps; found tz-aware Series.")
    return ts.dt.as_unit("ns")


# ---------------------------------------------------------------------------
# Selected features, best params, and ensemble weights resolvers
# ---------------------------------------------------------------------------


def _valid_feature_builder_param_names() -> set[str]:
    sig = inspect.signature(FeatureBuilder.__init__)
    return {name for name in sig.parameters if name != "self"}


def load_selected_features(
    profile: str = "full",
    *,
    results_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load selected `FeatureBuilder` kwargs and provenance metadata.

    Canonical `results/selected_features.json` (or `selected_features_<profile>.json`)
    schema (matches `scripts/task_C.py`; `"feature_kwargs"` also accepted as alias):
        {
          "schema_version": "1.0",
          "profile": "full",
          "selected_exp_id": "C07",
          "feature_builder_kwargs": {
            "use_expanded_meta": true,
            "use_calendar": true,
            "use_physical_weather": true,
            "use_rolling_weather": true,
            "use_operating_schedule": true,
            "use_target_stats": true,
            "smoothing_m": 10.0,
            "smoothing_m_hour": 20.0,
            "smoothing_m_dow": 20.0,
            "smoothing_m_how": 30.0,
            "smoothing_m_site": 10.0,
            "base_temp_c": 18.3
          },
          "accepted_groups": ["C01", ...],
          "rejected_groups": [],
          "feature_count": 67,
          "feature_names": [...],
          "categorical_cols": [...]
        }

    Lookup order:
      - `profile == "full"`: `results/selected_features.json`
      - `profile != "full"`: `results/selected_features_<profile>.json`,
        then `results/selected_features.json` if present.
      - Fallback: default `FeatureBuilder()` constructor kwargs (all 6 groups `True`).
    """
    rdir = resolve_path(results_dir) if results_dir is not None else (PROJECT_ROOT / "results")
    valid_names = _valid_feature_builder_param_names()

    candidates: list[Path] = []
    if profile != "full":
        candidates.append(rdir / f"selected_features_{profile}.json")
    candidates.append(rdir / "selected_features.json")

    chosen_path = next((p for p in candidates if p.is_file()), None)
    if chosen_path is None:
        default_fb = FeatureBuilder()
        schema = default_fb.get_schema()
        default_kwargs: dict[str, Any] = {
            **schema["groups"],
            **schema["smoothing"],
            "base_temp_c": schema["base_temp_c"],
        }
        return default_kwargs, {
            "source": "default_FeatureBuilder",
            "path": None,
            "selected_exp_id": "DEFAULT",
            "schema_version": SELECTED_FEATURES_SCHEMA_VERSION,
            "n_features": schema["n_features"],
        }

    payload = json.loads(chosen_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {chosen_path}, got {type(payload).__name__}.")

    raw_kwargs: dict[str, Any] = {}
    if isinstance(payload.get("feature_builder_kwargs"), Mapping):
        raw_kwargs.update(payload["feature_builder_kwargs"])
    elif isinstance(payload.get("feature_kwargs"), Mapping):
        raw_kwargs.update(payload["feature_kwargs"])
    elif isinstance(payload.get("kwargs"), Mapping):
        raw_kwargs.update(payload["kwargs"])
    elif isinstance(payload.get("groups"), Mapping):
        raw_kwargs.update(payload["groups"])
        if isinstance(payload.get("smoothing"), Mapping):
            raw_kwargs.update(payload["smoothing"])
        if "base_temp_c" in payload:
            raw_kwargs["base_temp_c"] = payload["base_temp_c"]
    elif isinstance(payload.get("selected_exp_id"), str) and (
        payload["selected_exp_id"] in FeatureBuilder.EXPERIMENT_CONFIGS
    ):
        raw_kwargs.update(FeatureBuilder.EXPERIMENT_CONFIGS[payload["selected_exp_id"]])
    else:
        # Allow flat dicts containing direct FeatureBuilder kwarg keys.
        raw_kwargs.update({k: v for k, v in payload.items() if k in valid_names})

    unknown = sorted(set(raw_kwargs) - valid_names)
    if unknown:
        raise ValueError(
            f"Unknown FeatureBuilder kwargs in {chosen_path}: {unknown}. "
            f"Valid keys: {sorted(valid_names)}."
        )

    # Validate kwargs instantiate cleanly without side effects.
    probe = FeatureBuilder(**raw_kwargs)
    schema = probe.get_schema()
    normalized_kwargs: dict[str, Any] = {
        **schema["groups"],
        **schema["smoothing"],
        "base_temp_c": schema["base_temp_c"],
    }
    if "allow_auto_train_match" in raw_kwargs:
        normalized_kwargs["allow_auto_train_match"] = bool(raw_kwargs["allow_auto_train_match"])

    meta = {
        "source": "file",
        "path": str(chosen_path),
        "selected_exp_id": payload.get("selected_exp_id"),
        "schema_version": payload.get("schema_version", "1.0"),
        "profile_in_file": payload.get("profile"),
        "accepted_groups": payload.get("accepted_groups"),
        "rejected_groups": payload.get("rejected_groups"),
        "n_features": schema["n_features"],
        "file_sha256": file_sha256(chosen_path),
    }
    return normalized_kwargs, meta


def resolve_selected_feature_kwargs(
    profile: str = "full",
    *,
    results_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return validated kwargs dict for `FeatureBuilder(**kwargs)`."""
    kwargs, _ = load_selected_features(profile, results_dir=results_dir)
    return kwargs


def make_feature_builder_factory(
    feature_kwargs: Mapping[str, Any],
) -> Callable[[], FeatureBuilder]:
    """Return 0-arg factory producing fresh `FeatureBuilder(**feature_kwargs)`."""
    kw = dict(feature_kwargs)

    def _factory() -> FeatureBuilder:
        return FeatureBuilder(**kw)

    return _factory


def load_best_params(
    profile: str = "full",
    *,
    results_dir: str | Path | None = None,
    override_path: str | Path | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """Load `best_params.json` (profile-scoped for non-full) if available."""
    if override_path is not None:
        p = resolve_path(override_path)
        if not p.is_file():
            raise FileNotFoundError(f"Specified best_params file not found: {p}")
        return json.loads(p.read_text(encoding="utf-8")), p

    rdir = resolve_path(results_dir) if results_dir is not None else (PROJECT_ROOT / "results")
    target = scoped_result_path(rdir, "best_params", profile, ".json")
    if target.is_file():
        return json.loads(target.read_text(encoding="utf-8")), target
    return {}, None


def load_ensemble_weights(
    profile: str = "full",
    *,
    results_dir: str | Path | None = None,
    override_path: str | Path | None = None,
) -> tuple[dict[str, Any], Path | None]:
    """Load `ensemble_weights.json` (profile-scoped for non-full) if available."""
    if override_path is not None:
        p = resolve_path(override_path)
        if not p.is_file():
            raise FileNotFoundError(f"Specified ensemble_weights file not found: {p}")
        return json.loads(p.read_text(encoding="utf-8")), p

    rdir = resolve_path(results_dir) if results_dir is not None else (PROJECT_ROOT / "results")
    target = scoped_result_path(rdir, "ensemble_weights", profile, ".json")
    if target.is_file():
        return json.loads(target.read_text(encoding="utf-8")), target
    return {}, None


def compute_final_iterations(
    cv_best_iters: Sequence[int | float | None] | None,
    *,
    fallback_iters: int,
    scale_factor: float = DEFAULT_FULL_ITER_SCALE,
    min_iters: int = 10,
    max_iters: int = 5000,
) -> dict[str, Any]:
    """Derive fixed full-2016 tree count from CV fold best iterations (`DEC-009`).

    Rule: `clip(round(mean(valid_fold_best_iters) * scale_factor), min_iters, max_iters)`.
    Default `scale_factor = 1.15` (documented conservative factor inside `DEC-009`
    range `[1.0, 1.15]`, because full 2016 has 12 vs 9 train months).
    """
    if scale_factor <= 0.0 or not math.isfinite(scale_factor):
        raise ValueError(f"scale_factor must be finite and > 0, got {scale_factor}.")
    valid = [
        int(round(float(v)))
        for v in (cv_best_iters or [])
        if v is not None and math.isfinite(float(v)) and float(v) > 0.0
    ]
    if not valid:
        final_n = max(int(min_iters), min(int(max_iters), int(fallback_iters)))
        return {
            "final_iterations": final_n,
            "rule": "fallback_config_iterations",
            "cv_best_iters": [],
            "mean_best_iter": None,
            "scale_factor": float(scale_factor),
            "min_iters": int(min_iters),
            "max_iters": int(max_iters),
            "used_fallback": True,
        }

    mean_it = float(np.mean(valid))
    scaled = int(round(mean_it * float(scale_factor)))
    final_n = max(int(min_iters), min(int(max_iters), scaled))
    return {
        "final_iterations": final_n,
        "rule": f"round(mean_cv_best_iter * {scale_factor:.2f}) clamped to [{min_iters}, {max_iters}]",
        "cv_best_iters": valid,
        "mean_best_iter": round(mean_it, 3),
        "scale_factor": float(scale_factor),
        "min_iters": int(min_iters),
        "max_iters": int(max_iters),
        "used_fallback": False,
    }


# ---------------------------------------------------------------------------
# Cache verification & full-timeline weather/building loaders
# ---------------------------------------------------------------------------


def verify_cache_manifest(
    cache_dir: str | Path,
    cfg: Mapping[str, Any],
    *,
    raw_dir: str | Path | None = None,
    require_train_meters: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Verify `data/cache/<profile>/manifest.json` integrity and dataset fingerprint."""
    cdir = resolve_path(cache_dir)
    mpath = cdir / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(
            f"Cache manifest missing at {mpath}. Run `python -m scripts.prepare --profile "
            f"{cfg.get('profile', 'unknown')}` first."
        )
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS":
        raise RuntimeError(
            f"Cache manifest at {mpath} has status={manifest.get('status')!r} (expected 'PASS')."
        )
    expected_profile = str(cfg.get("profile", ""))
    if expected_profile and manifest.get("profile") != expected_profile:
        raise ValueError(
            f"Cache profile mismatch at {mpath}: got {manifest.get('profile')!r}, "
            f"expected {expected_profile!r}."
        )

    rdir = resolve_path(raw_dir or cfg.get("paths", {}).get("raw_dir", "data/raw"))
    if rdir.exists():
        ds_fp = dataset_fingerprint(rdir)
        cached_ds = manifest.get("dataset_fingerprint")
        if isinstance(cached_ds, dict):
            cached_sha = cached_ds.get("combined_sha256")
        else:
            cached_sha = cached_ds
        if cached_sha and cached_sha != ds_fp["combined_sha256"]:
            raise RuntimeError(
                f"Dataset fingerprint mismatch for cache {cdir}: "
                f"cached={cached_sha[:12]}, current={ds_fp['combined_sha256'][:12]}. "
                f"Rebuild cache via `scripts.prepare --force`."
            )

    if require_train_meters is not None:
        for m in require_train_meters:
            tp = cdir / f"train_base_a09_m{int(m)}.parquet"
            if not tp.is_file():
                raise FileNotFoundError(f"Missing cached meter parquet: {tp}")

    return manifest


def load_prepared_tables(
    cfg: Mapping[str, Any],
    *,
    use_cache: bool = True,
    include_weather_features: bool = True,
    base_temp_c: float = DEFAULT_BASE_TEMP_C,
    raw_mode: bool = False,
    verify_fingerprint: bool = True,
    verbose: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load building + full continuous 2016–2018 weather tables (optionally with Task C features).

    IMPORTANT (`DEC-017`): `add_weather_features` ALWAYS executes on the full
    continuous 2016–2018 weather timeline BEFORE any test chunking.
    """
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    raw_dir = resolve_path(cfg["paths"].get("raw_dir", "data/raw"))
    cache_manifest: dict[str, Any] | None = None

    b_name = "building_raw.parquet" if raw_mode else "building_prepared.parquet"
    w_name = "weather_raw.parquet" if raw_mode else "weather_prepared.parquet"
    b_pq = cache_dir / b_name
    w_pq = cache_dir / w_name

    source = "raw_csv"
    if use_cache and b_pq.is_file() and w_pq.is_file():
        if verify_fingerprint:
            cache_manifest = verify_cache_manifest(cache_dir, cfg, raw_dir=raw_dir)
        building_df = pd.read_parquet(b_pq)
        weather_df = pd.read_parquet(w_pq)
        source = "cache_parquet"
    else:
        building_raw = pd.read_csv(raw_dir / "building_metadata.csv")
        weather_raw = pd.concat(
            [
                pd.read_csv(raw_dir / "weather_train.csv", parse_dates=["timestamp"]),
                pd.read_csv(raw_dir / "weather_test.csv", parse_dates=["timestamp"]),
            ],
            ignore_index=True,
        )
        if raw_mode:
            building_df = building_raw
            weather_df = weather_raw
        else:
            weather_df = prepare_weather(weather_raw, verbose=verbose)
            building_df = prepare_building(building_raw, add_missing_flags=False)
        del building_raw, weather_raw

    weather_df = weather_df.copy()
    weather_df["timestamp"] = _canonicalize_ts(weather_df["timestamp"])
    weather_df["site_id"] = weather_df["site_id"].astype("int8")

    # Guard against duplicate raw (site_id, timestamp) rows if ever present.
    dup_count = int(weather_df.duplicated(subset=["site_id", "timestamp"]).sum())
    if dup_count > 0:
        if not raw_mode:
            raise RuntimeError(
                f"Prepared weather table contains {dup_count} duplicate (site_id, timestamp) rows!"
            )
        weather_df = weather_df.drop_duplicates(
            subset=["site_id", "timestamp"], keep="first"
        ).reset_index(drop=True)

    building_df = building_df.copy()
    building_df["building_id"] = building_df["building_id"].astype("int16")
    building_df["site_id"] = building_df["site_id"].astype("int8")
    if building_df["square_feet"].notna().all():
        building_df["square_feet"] = building_df["square_feet"].astype("int32")

    ts_min = weather_df["timestamp"].min()
    ts_max = weather_df["timestamp"].max()

    if include_weather_features:
        # Must cover continuous full timeline (train 2016 + test 2017-2018) before test chunking.
        weather_df = add_weather_features(
            weather_df,
            base_temp_c=float(base_temp_c),
            include_physical=True,
            include_rolling=True,
        )
        weather_df["site_id"] = weather_df["site_id"].astype("int8")
        weather_df["timestamp"] = _canonicalize_ts(weather_df["timestamp"])

    meta = {
        "source": source,
        "raw_mode": bool(raw_mode),
        "include_weather_features": bool(include_weather_features),
        "base_temp_c": float(base_temp_c),
        "weather_rows": int(len(weather_df)),
        "weather_cols": int(weather_df.shape[1]),
        "weather_sites": int(weather_df["site_id"].nunique()),
        "weather_ts_min": str(ts_min),
        "weather_ts_max": str(ts_max),
        "weather_duplicates_dropped": dup_count,
        "building_rows": int(len(building_df)),
        "cache_fingerprint": cache_manifest.get("fingerprint") if cache_manifest else None,
    }
    return building_df, weather_df, meta


def attach_weather_features_to_base(
    base_df: pd.DataFrame, weather_feat: pd.DataFrame
) -> pd.DataFrame:
    """Left-join derived weather feature columns onto cached `train_base_a09_m{m}`."""
    extra_cols = [
        c
        for c in weather_feat.columns
        if c not in ("site_id", "timestamp") and c not in base_df.columns
    ]
    if not extra_cols:
        return base_df

    n_orig = len(base_df)
    w_sub = weather_feat[["site_id", "timestamp", *extra_cols]]
    out = base_df.merge(w_sub, on=["site_id", "timestamp"], how="left", validate="m:1")
    if len(out) != n_orig:
        raise RuntimeError(
            f"Weather feature merge changed row count: {n_orig} -> {len(out)}."
        )
    return out


def load_meter_train_frame(
    cfg: Mapping[str, Any],
    meter: int,
    *,
    building_df: pd.DataFrame | None = None,
    weather_feat: pd.DataFrame | None = None,
    include_weather_features: bool = True,
    base_temp_c: float = DEFAULT_BASE_TEMP_C,
    raw_mode: bool = False,
) -> pd.DataFrame:
    """Load full 2016 training frame for a single meter with optional derived weather features."""
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    pq_path = cache_dir / f"train_base_a09_m{int(meter)}.parquet"
    if not pq_path.is_file():
        raise FileNotFoundError(
            f"Missing cached meter parquet: {pq_path}. "
            f"Run `python -m scripts.prepare --profile {cfg['profile']}` first."
        )

    if raw_mode:
        if building_df is None or weather_feat is None:
            building_df, weather_feat, _ = load_prepared_tables(
                cfg,
                include_weather_features=include_weather_features,
                base_temp_c=base_temp_c,
                raw_mode=True,
            )
        keys = pd.read_parquet(
            pq_path, columns=["building_id", "meter", "timestamp", "meter_reading"]
        )
        keys["timestamp"] = _canonicalize_ts(keys["timestamp"])
        out = build_base(keys, building_df, weather_feat)
        del keys
        out["building_id"] = out["building_id"].astype("int16")
        out["meter"] = out["meter"].astype("int8")
        out["site_id"] = out["site_id"].astype("int8")
        out["meter_reading"] = out["meter_reading"].astype("float64")
        return out

    df = pd.read_parquet(pq_path)
    df["timestamp"] = _canonicalize_ts(df["timestamp"])
    df["building_id"] = df["building_id"].astype("int16")
    df["meter"] = df["meter"].astype("int8")
    df["site_id"] = df["site_id"].astype("int8")
    df["meter_reading"] = df["meter_reading"].astype("float64")

    if include_weather_features:
        if weather_feat is None:
            _, weather_feat, _ = load_prepared_tables(
                cfg,
                include_weather_features=True,
                base_temp_c=base_temp_c,
                raw_mode=False,
            )
        df = attach_weather_features_to_base(df, weather_feat)
    return df


def make_meter_loader(
    cfg: Mapping[str, Any],
    *,
    building_df: pd.DataFrame | None = None,
    weather_feat: pd.DataFrame | None = None,
    include_weather_features: bool = True,
    base_temp_c: float = DEFAULT_BASE_TEMP_C,
    raw_mode: bool = False,
) -> Callable[[int], pd.DataFrame]:
    """Create a low-RAM per-meter loader callable compatible with `run_cv_extended`."""
    def _load(meter: int) -> pd.DataFrame:
        return load_meter_train_frame(
            cfg,
            int(meter),
            building_df=building_df,
            weather_feat=weather_feat,
            include_weather_features=include_weather_features,
            base_temp_c=base_temp_c,
            raw_mode=raw_mode,
        )

    return _load


# ---------------------------------------------------------------------------
# Model specification builder from best_params + ensemble_weights
# ---------------------------------------------------------------------------


def infer_model_type(name: str, entry: Mapping[str, Any] | None = None) -> str:
    """Map an experiment/component key (`D01`, `D04`, `lgbm`, ...) to registry key."""
    if entry and isinstance(entry.get("model_type"), str):
        mt = entry["model_type"].lower()
        if mt in ("lgbm", "catboost", "ridge"):
            return mt
    low = name.lower()
    if low in ("d01", "d04") or "lgbm" in low:
        return "lgbm"
    if low in ("d02", "d05") or "catboost" in low or low == "cb":
        return "catboost"
    if low in ("d03", "d03b") or "ridge" in low:
        return "ridge"
    raise ValueError(f"Cannot infer model_type for component '{name}'.")


def resolve_meter_components(
    meter: int,
    cfg: Mapping[str, Any],
    best_params: Mapping[str, Any] | None,
    ensemble_weights: Mapping[str, Any] | None,
    *,
    threads: int,
    iter_scale: float = DEFAULT_FULL_ITER_SCALE,
) -> list[dict[str, Any]]:
    """Resolve active (`weight > 0`) full-train component configs for `meter`."""
    m_key = str(int(meter))
    m_models_cfg = cfg.get("models", {})
    ew_by_meter = (ensemble_weights or {}).get("by_meter", {})
    bp_by_exp = (best_params or {}).get("experiments", {})
    bp_by_type = (best_params or {}).get("by_model_type", {})

    raw_weights: dict[str, float] = {}
    comp_meta_map: dict[str, Mapping[str, Any]] = {}
    if m_key in ew_by_meter:
        m_info = ew_by_meter[m_key]
        raw_weights = {
            str(k): float(v)
            for k, v in (m_info.get("selected_weights") or m_info.get("weights") or {}).items()
        }
        comp_meta_map = m_info.get("component_meta", {}) or {}
    else:
        # Safe fallback when training before evaluate.py has written ensemble_weights.json.
        default_key = "D04" if "D04" in bp_by_exp else ("D01" if "D01" in bp_by_exp else "lgbm")
        raw_weights = {default_key: 1.0}

    if not raw_weights:
        raise ValueError(f"Empty component weights resolved for meter={meter}.")

    names = list(raw_weights.keys())
    w_arr = validate_weights([raw_weights[n] for n in names], len(names))

    specs: list[dict[str, Any]] = []
    for name, w_val in zip(names, w_arr):
        wf = float(w_val)
        if wf <= 0.0:
            continue
        c_meta = comp_meta_map.get(name, {})
        model_type = infer_model_type(name, c_meta)
        source_exp = str(c_meta.get("source_exp") or name)

        # Resolve hyperparameters: experiment-level per-meter > model_type per-meter > YAML defaults.
        exp_m = (bp_by_exp.get(source_exp, {}).get("by_meter", {}) or {}).get(m_key, {})
        type_m = (bp_by_type.get(model_type, {}).get("by_meter", {}) or {}).get(m_key, {})
        tuned_params = dict(exp_m.get("params") or type_m.get("params") or {})
        cv_best_iters = exp_m.get("best_iterations") or type_m.get("best_iterations")

        if model_type == "lgbm":
            y_def = dict(m_models_cfg.get("lgbm", {}))
            params = {
                "n_estimators": int(y_def.get("n_estimators", 2000)),
                "learning_rate": float(y_def.get("learning_rate", 0.05)),
                "num_leaves": int(y_def.get("num_leaves", 63)),
                **tuned_params,
            }
            fallback_it = int(params.get("n_estimators", y_def.get("n_estimators", 2000)))
            max_cap = max(fallback_it, int(round(fallback_it * max(1.25, iter_scale))))
            iter_info = compute_final_iterations(
                cv_best_iters,
                fallback_iters=fallback_it,
                scale_factor=iter_scale,
                min_iters=min(10, fallback_it),
                max_iters=min(5000, max_cap),
            )
            params["n_estimators"] = int(iter_info["final_iterations"])
            params["n_jobs"] = int(threads)
            params["random_state"] = int(cfg.get("resources", {}).get("seed", C.SEED))
            params["early_stopping_rounds"] = None
            params["verbose"] = -1
        elif model_type == "catboost":
            y_def = dict(m_models_cfg.get("catboost", {}))
            params = {
                "iterations": int(y_def.get("iterations", 1500)),
                "learning_rate": float(y_def.get("learning_rate", 0.06)),
                "depth": int(y_def.get("depth", 7)),
                **tuned_params,
            }
            fallback_it = int(params.get("iterations", y_def.get("iterations", 1500)))
            max_cap = max(fallback_it, int(round(fallback_it * max(1.25, iter_scale))))
            iter_info = compute_final_iterations(
                cv_best_iters,
                fallback_iters=fallback_it,
                scale_factor=iter_scale,
                min_iters=min(10, fallback_it),
                max_iters=min(5000, max_cap),
            )
            params["iterations"] = int(iter_info["final_iterations"])
            params["thread_count"] = int(threads)
            params["random_seed"] = int(cfg.get("resources", {}).get("seed", C.SEED))
            params["early_stopping_rounds"] = None
            params["allow_writing_files"] = False
            params["verbose"] = 0
        else:  # ridge
            y_def = dict(m_models_cfg.get("ridge", {}))
            params = {
                "alpha": float(y_def.get("alpha", 10.0)),
                **tuned_params,
            }
            params["random_state"] = int(cfg.get("resources", {}).get("seed", C.SEED))
            params["predict_chunk_size"] = int(
                cfg.get("resources", {}).get("test_chunk_size", DEFAULT_CHUNK_SIZE)
            )
            iter_info = {
                "final_iterations": None,
                "rule": "not_applicable_linear_model",
                "cv_best_iters": [],
                "mean_best_iter": None,
                "scale_factor": None,
                "used_fallback": False,
            }

        # Filter cleanly against constructor signature (moving extra kwargs if needed).
        cls_obj = MODEL_REGISTRY[model_type]
        valid_kw = set(inspect.signature(cls_obj.__init__).parameters) - {"self"}
        filtered = {k: v for k, v in params.items() if k in valid_kw}

        specs.append(
            {
                "name": name,
                "source_exp": source_exp,
                "model_type": model_type,
                "weight": wf,
                "params": filtered,
                "iteration_info": iter_info,
            }
        )

    # Re-verify active weights sum to 1.0 within strict tolerance.
    validate_weights([s["weight"] for s in specs], len(specs))
    return specs


# ---------------------------------------------------------------------------
# Full-2016 training & reload parity verification
# ---------------------------------------------------------------------------


def _deterministic_parity_indices(n_rows: int, k: int = RELOAD_PARITY_ROWS) -> np.ndarray:
    if n_rows <= 0:
        raise ValueError("Cannot build parity slice from empty DataFrame.")
    if n_rows <= k:
        return np.arange(n_rows, dtype=np.int64)
    return np.linspace(0, n_rows - 1, num=k, dtype=np.int64)


def train_full_meter(
    cfg: Mapping[str, Any],
    meter: int,
    *,
    feature_kwargs: Mapping[str, Any],
    component_specs: Sequence[Mapping[str, Any]],
    weather_feat: pd.DataFrame | None = None,
    dataset_fp_sha: str,
    code_fp_sha: str,
    cfg_sha: str,
    resume: bool = False,
    force: bool = False,
    parity_rows: int = RELOAD_PARITY_ROWS,
    parity_tol: float = RELOAD_PARITY_TOL,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train frozen preprocessor + active component models on full cleaned 2016 data for 1 meter."""
    t0 = time.perf_counter()
    m_int = int(meter)
    profile = str(cfg["profile"])
    models_dir = resolve_path(cfg["paths"]["models_dir"]) / f"m{m_int}"
    prep_dir = resolve_path(cfg["paths"]["preprocessors_dir"]) / f"m{m_int}"
    assert_not_protected_path(models_dir)
    assert_not_protected_path(prep_dir)

    meta_path = models_dir / "meter_meta.json"
    fb_path = prep_dir / "feature_builder.joblib"
    schema_path = prep_dir / "feature_schema.json"

    train_fp = short_sha256(
        {
            "profile": profile,
            "meter": m_int,
            "dataset_fp": dataset_fp_sha,
            "code_fp": code_fp_sha,
            "cfg_sha": cfg_sha,
            "feature_kwargs": dict(feature_kwargs),
            "component_specs": [
                {
                    "name": s["name"],
                    "model_type": s["model_type"],
                    "weight": float(s["weight"]),
                    "params": dict(s["params"]),
                }
                for s in component_specs
            ],
        }
    )

    if resume and not force and meta_path.is_file() and fb_path.is_file() and schema_path.is_file():
        try:
            prev = json.loads(meta_path.read_text(encoding="utf-8"))
            all_present = all(
                resolve_path(c["artifact_path"]).is_file()
                for c in prev.get("components", [])
            )
            if (
                prev.get("status") == "PASS"
                and prev.get("train_fingerprint") == train_fp
                and all_present
            ):
                if verbose:
                    print(
                        f"  [TRAIN m{m_int}] Resume HIT (fp={train_fp[:12]}), skipping refit.",
                        flush=True,
                    )
                prev["resumed"] = True
                return prev
        except Exception:
            pass

    models_dir.mkdir(parents=True, exist_ok=True)
    prep_dir.mkdir(parents=True, exist_ok=True)

    need_weather_feats = bool(
        feature_kwargs.get("use_rolling_weather", True)
        or feature_kwargs.get("use_physical_weather", True)
    )
    base_temp_c = float(feature_kwargs.get("base_temp_c", DEFAULT_BASE_TEMP_C))

    mdf = load_meter_train_frame(
        cfg,
        m_int,
        weather_feat=weather_feat,
        include_weather_features=need_weather_feats,
        base_temp_c=base_temp_c,
        raw_mode=False,
    )
    n_raw = int(len(mdf))
    if n_raw == 0:
        raise RuntimeError(f"Meter {m_int} has 0 training rows in profile '{profile}'.")

    # Apply locked B05 cleaning strictly (`DEC-013`: use_hampel=False).
    keep_mask = np.asarray(
        make_clean_mask(
            mdf,
            use_site0_error=True,
            use_flatline=False,
            use_site_zero_outage=True,
            use_hampel=False,
        ),
        dtype=bool,
    )
    if keep_mask.shape != (n_raw,):
        raise RuntimeError(f"make_clean_mask returned invalid shape {keep_mask.shape} for m{m_int}.")
    n_kept = int(np.count_nonzero(keep_mask))
    n_removed = n_raw - n_kept
    removed_pct = round(100.0 * n_removed / n_raw, 4)

    tr_clean = mdf.loc[keep_mask].reset_index(drop=True)
    del mdf, keep_mask
    release_memory()

    y_log = np.log1p(tr_clean["meter_reading"].to_numpy(dtype=np.float64))
    assert_finite_predictions(y_log, context=f"train_full_meter[m{m_int}].y_log")

    # Deterministic 256-row parity slice WITHOUT target column (proves zero target usage).
    p_idx = _deterministic_parity_indices(len(tr_clean), k=parity_rows)
    parity_raw = tr_clean.iloc[p_idx].drop(columns=["meter_reading"]).reset_index(drop=True)

    # Leakage-proof fit -> inner OOF train matrix -> freeze for inference (`DEC-007`).
    fb = FeatureBuilder(**dict(feature_kwargs))
    X_tr = fb.fit_transform_train(tr_clean)
    fb.freeze_for_inference()
    if not fb.is_frozen_:
        raise RuntimeError(f"FeatureBuilder for meter={m_int} failed to freeze (is_frozen_=False)!")
    if getattr(fb, "_inner_oof_maps_", None) is not None or getattr(fb, "_fit_key_digest_", None) is not None:
        raise RuntimeError(f"Frozen FeatureBuilder for meter={m_int} still retains inner OOF state!")

    cat_cols = list(fb.categorical_cols)
    schema = fb.get_schema()
    X_parity_mem = fb.transform_inference(parity_raw)

    del tr_clean
    release_memory()

    # Atomically save frozen preprocessor & schema, then verify reloaded preprocessor.
    atomic_joblib_dump(fb, fb_path)
    atomic_write_json(schema_path, schema)
    fb_sha = file_sha256(fb_path)

    fb_reloaded: FeatureBuilder = joblib.load(fb_path)
    if not getattr(fb_reloaded, "is_frozen_", False):
        raise RuntimeError(f"Reloaded FeatureBuilder at {fb_path} is NOT frozen!")
    if getattr(fb_reloaded, "_inner_oof_maps_", None) is not None:
        raise RuntimeError(f"Reloaded FeatureBuilder at {fb_path} contains _inner_oof_maps_!")

    X_parity_rel = fb_reloaded.transform_inference(parity_raw)
    if list(X_parity_mem.columns) != list(X_parity_rel.columns):
        raise RuntimeError(f"FeatureBuilder reload schema mismatch on meter={m_int}!")
    fb_max_diff = 0.0
    for col in X_parity_mem.columns:
        a = X_parity_mem[col].to_numpy(dtype=np.float64)
        b = X_parity_rel[col].to_numpy(dtype=np.float64)
        nan_match = np.array_equal(np.isnan(a), np.isnan(b))
        if not nan_match:
            raise RuntimeError(f"FeatureBuilder reload NaN mismatch in col '{col}' (meter={m_int})!")
        fin = np.isfinite(a)
        if np.any(fin):
            fb_max_diff = max(fb_max_diff, float(np.max(np.abs(a[fin] - b[fin]))))
    if fb_max_diff > parity_tol:
        raise RuntimeError(
            f"FeatureBuilder reload parity failed on meter={m_int}: max_abs_diff={fb_max_diff:.3e} > {parity_tol:.1e}"
        )

    soft_rss = float(cfg.get("resources", {}).get("soft_rss_gib", 6.5))
    hard_rss = float(cfg.get("resources", {}).get("hard_rss_gib", 9.5))

    # Train active components sequentially (zero early stopping, zero val/test leakage).
    comp_records: list[dict[str, Any]] = []
    blend_mem = np.zeros(len(parity_raw), dtype=np.float64)
    blend_rel = np.zeros(len(parity_raw), dtype=np.float64)

    for spec in component_specs:
        c_name = str(spec["name"])
        m_type = str(spec["model_type"])
        weight = float(spec["weight"])
        params = dict(spec["params"])
        safe_name = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in c_name)
        art_path = models_dir / f"{safe_name}.artifact"

        cls_obj = MODEL_REGISTRY[m_type]
        model_obj = cls_obj(**params)
        t_c = time.perf_counter()
        model_obj.fit(X_tr, y_log, cat_cols, X_val=None, y_val=None)
        fit_sec = float(time.perf_counter() - t_c)

        if bool(getattr(model_obj, "used_early_stopping_", False)):
            raise RuntimeError(
                f"Full-2016 training for meter={m_int} component='{c_name}' must NOT use early stopping!"
            )

        pred_mem = assert_finite_predictions(
            model_obj.predict(X_parity_mem),
            context=f"parity_mem[m{m_int}:{c_name}]",
        )
        model_obj.save(art_path)
        art_sha = file_sha256(art_path)
        del model_obj
        release_memory()

        reloaded_model = cls_obj.load(art_path)
        pred_rel = assert_finite_predictions(
            reloaded_model.predict(X_parity_rel),
            context=f"parity_rel[m{m_int}:{c_name}]",
        )
        del reloaded_model
        release_memory()

        max_diff = float(np.max(np.abs(pred_mem - pred_rel)))
        if max_diff > parity_tol:
            raise RuntimeError(
                f"Reload parity check FAILED on meter={m_int} component='{c_name}': "
                f"max_abs_diff={max_diff:.3e} > tol={parity_tol:.1e}."
            )

        blend_mem += weight * pred_mem
        blend_rel += weight * pred_rel

        rel_art = (
            str(art_path.relative_to(PROJECT_ROOT))
            if art_path.is_relative_to(PROJECT_ROOT)
            else str(art_path)
        )
        comp_records.append(
            {
                "name": c_name,
                "source_exp": str(spec.get("source_exp", c_name)),
                "model_type": m_type,
                "weight": weight,
                "params": params,
                "iteration_info": spec.get("iteration_info"),
                "fit_time_sec": round(fit_sec, 3),
                "artifact_path": rel_art,
                "artifact_size_bytes": int(art_path.stat().st_size),
                "artifact_sha256": art_sha,
                "reload_parity_max_abs_diff": max_diff,
            }
        )
        if verbose:
            it_disp = spec.get("iteration_info", {}).get("final_iterations")
            print(
                f"  [TRAIN m{m_int}] {c_name} ({m_type}, w={weight:.4f}, iters={it_disp}) | "
                f"fit={fit_sec:.1f}s | parity_diff={max_diff:.3e}",
                flush=True,
            )
        check_memory_budget(soft_rss, hard_rss, context=f"train_m{m_int}_{c_name}")

    blend_diff = float(np.max(np.abs(blend_mem - blend_rel)))
    if blend_diff > parity_tol:
        raise RuntimeError(
            f"Blended reload parity FAILED on meter={m_int}: "
            f"max_abs_diff={blend_diff:.3e} > tol={parity_tol:.1e}."
        )

    del X_tr, y_log, parity_raw, X_parity_mem, X_parity_rel, fb, fb_reloaded
    release_memory()

    rel_fb = str(fb_path.relative_to(PROJECT_ROOT)) if fb_path.is_relative_to(PROJECT_ROOT) else str(fb_path)
    rel_schema = str(schema_path.relative_to(PROJECT_ROOT)) if schema_path.is_relative_to(PROJECT_ROOT) else str(schema_path)

    meter_meta = {
        "schema_version": "1.0",
        "status": "PASS",
        "resumed": False,
        "profile": profile,
        "meter": m_int,
        "train_fingerprint": train_fp,
        "dataset_fingerprint": dataset_fp_sha,
        "code_fingerprint": code_fp_sha,
        "config_hash": cfg_sha,
        "rows": {
            "raw": n_raw,
            "kept": n_kept,
            "removed": n_removed,
            "removed_pct": removed_pct,
        },
        "cleaning": {
            "rule": "B05",
            "use_site0_error": True,
            "use_flatline": False,
            "use_site_zero_outage": True,
            "use_hampel": False,
        },
        "feature_kwargs": dict(feature_kwargs),
        "n_features": int(schema["n_features"]),
        "categorical_cols": list(schema["categorical_cols"]),
        "preprocessor_path": rel_fb,
        "preprocessor_sha256": fb_sha,
        "preprocessor_frozen": True,
        "feature_schema_path": rel_schema,
        "preprocessor_parity_max_abs_diff": fb_max_diff,
        "parity_rows": int(len(p_idx)),
        "parity_tol": float(parity_tol),
        "blend_reload_parity_max_abs_diff": blend_diff,
        "components": comp_records,
        "runtime_sec": round(float(time.perf_counter() - t0), 3),
        "peak_ram_gib": round(get_peak_ram_gib(), 4),
        "updated_at_utc": utc_now_iso(),
    }
    atomic_write_json(meta_path, meter_meta)
    return meter_meta


def train_full_all_meters(
    cfg: Mapping[str, Any],
    *,
    meters: Sequence[int] | None = None,
    threads: int | None = None,
    iter_scale: float = DEFAULT_FULL_ITER_SCALE,
    resume: bool = False,
    force: bool = False,
    best_params_path: str | Path | None = None,
    ensemble_weights_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train frozen preprocessors & full-2016 models across all requested meters."""
    t_all = time.perf_counter()
    profile = str(cfg["profile"])
    meter_list = parse_meters_arg(meters, cfg)
    n_threads = resolve_threads(cfg, threads)
    results_dir = resolve_path(cfg["paths"].get("results_dir", "results"))
    raw_dir = resolve_path(cfg["paths"].get("raw_dir", "data/raw"))
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    manifest_dir = resolve_path(cfg["paths"].get("manifests_dir", "artifacts/manifests"))

    verify_cache_manifest(cache_dir, cfg, raw_dir=raw_dir, require_train_meters=meter_list)
    ds_fp = dataset_fingerprint(raw_dir)
    code_fp = pipeline_code_fingerprint()
    cfg_sha = config_hash(cfg)

    feature_kwargs, feat_meta = load_selected_features(profile, results_dir=results_dir)
    best_params, bp_path = load_best_params(
        profile, results_dir=results_dir, override_path=best_params_path
    )
    ens_weights, ew_path = load_ensemble_weights(
        profile, results_dir=results_dir, override_path=ensemble_weights_path
    )

    need_wf = bool(
        feature_kwargs.get("use_rolling_weather", True)
        or feature_kwargs.get("use_physical_weather", True)
    )
    base_temp_c = float(feature_kwargs.get("base_temp_c", DEFAULT_BASE_TEMP_C))
    _, weather_feat, w_meta = load_prepared_tables(
        cfg,
        use_cache=True,
        include_weather_features=need_wf,
        base_temp_c=base_temp_c,
        raw_mode=False,
        verbose=verbose,
    )

    if verbose:
        print(
            f"[TRAIN] profile={profile} | meters={meter_list} | threads={n_threads} | "
            f"iter_scale={iter_scale:.2f} | features={feat_meta['n_features']} "
            f"(src={feat_meta['source']})",
            flush=True,
        )

    per_meter: dict[str, dict[str, Any]] = {}
    total_raw = 0
    total_kept = 0
    for m in meter_list:
        comp_specs = resolve_meter_components(
            m,
            cfg,
            best_params,
            ens_weights,
            threads=n_threads,
            iter_scale=iter_scale,
        )
        m_meta = train_full_meter(
            cfg,
            m,
            feature_kwargs=feature_kwargs,
            component_specs=comp_specs,
            weather_feat=weather_feat,
            dataset_fp_sha=ds_fp["combined_sha256"],
            code_fp_sha=code_fp["combined_sha256"],
            cfg_sha=cfg_sha,
            resume=resume,
            force=force,
            verbose=verbose,
        )
        per_meter[str(m)] = m_meta
        total_raw += int(m_meta["rows"]["raw"])
        total_kept += int(m_meta["rows"]["kept"])

    del weather_feat
    release_memory()

    runtime_sec = float(time.perf_counter() - t_all)
    total_removed = total_raw - total_kept
    manifest_out = manifest_dir / f"train_{profile}.json"

    artifact_paths: dict[str, str] = {
        "models_dir": str(cfg["paths"]["models_dir"]),
        "preprocessors_dir": str(cfg["paths"]["preprocessors_dir"]),
    }
    for m_str, mm in per_meter.items():
        artifact_paths[f"m{m_str}_preprocessor"] = mm["preprocessor_path"]
        artifact_paths[f"m{m_str}_schema"] = mm["feature_schema_path"]
        for comp in mm["components"]:
            artifact_paths[f"m{m_str}_{comp['name']}"] = comp["artifact_path"]

    write_manifest(
        exp_id="train",
        phase="phase_05_full_train",
        description=f"Full-2016 cleaned per-meter training & frozen artifact generation ({profile})",
        profile=profile,
        status="PASS",
        reference_id="D06",
        dataset_fp=ds_fp,
        code_version=code_fp,
        cfg_hash=cfg_sha,
        feature_schema={
            "selected_meta": feat_meta,
            "feature_kwargs": feature_kwargs,
            "n_features": feat_meta["n_features"],
        },
        seed=int(cfg.get("resources", {}).get("seed", C.SEED)),
        threads=n_threads,
        folds=None,
        meters=meter_list,
        rows={
            "total_raw": total_raw,
            "total_kept": total_kept,
            "total_removed": total_removed,
            "removed_pct": round(100.0 * total_removed / total_raw, 4) if total_raw > 0 else 0.0,
            "by_meter": {k: v["rows"] for k, v in per_meter.items()},
        },
        rmsle_masked=None,
        rmsle_all_rows=None,
        rmsle_by_meter={str(m): None for m in ALL_REQUIRED_METERS},
        rmsle_by_fold={str(k): None for k in range(C.N_FOLDS)},
        pooled_oof_rmsle=None,
        delta_vs_ref=None,
        runtime_sec=runtime_sec,
        peak_ram_gib=get_peak_ram_gib(),
        params={
            "iter_scale_factor": float(iter_scale),
            "best_params_path": str(bp_path) if bp_path else None,
            "ensemble_weights_path": str(ew_path) if ew_path else None,
            "weather_table": w_meta,
            "by_meter": per_meter,
        },
        decision="frozen_for_inference",
        artifact_paths=artifact_paths,
        protocol_tag="full_2016_train_no_early_stopping",
        notes=(
            f"Fixed full-2016 iterations scaled by {iter_scale:.2f}x mean CV best_iteration (DEC-009). "
            f"Zero validation/test label usage. Reload parity verified on {RELOAD_PARITY_ROWS} rows "
            f"(tol={RELOAD_PARITY_TOL:.1e})."
        ),
        output_path=manifest_out,
    )

    return {
        "status": "PASS",
        "profile": profile,
        "meters": meter_list,
        "total_raw": total_raw,
        "total_kept": total_kept,
        "total_removed": total_removed,
        "removed_pct": round(100.0 * total_removed / total_raw, 4) if total_raw > 0 else 0.0,
        "runtime_sec": round(runtime_sec, 3),
        "peak_ram_gib": round(get_peak_ram_gib(), 4),
        "manifest_path": str(manifest_out),
        "by_meter": per_meter,
    }


# ---------------------------------------------------------------------------
# Chunked test streaming & inference (`predict_chunked`)
# ---------------------------------------------------------------------------


def resolve_test_source(
    cfg: Mapping[str, Any],
    profile: str,
    override: str | Path | None = None,
) -> Path:
    """Resolve test file (`test_subset.parquet` for smoke; raw `test.csv` for full/standard)."""
    if override is not None:
        p = resolve_path(override)
        if not p.is_file():
            raise FileNotFoundError(f"Test source not found: {p}")
        return p

    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    if profile == "smoke":
        subset_pq = cache_dir / "test_subset.parquet"
        if subset_pq.is_file():
            return subset_pq
    raw_test = resolve_path(cfg["paths"].get("raw_dir", "data/raw")) / "test.csv"
    if not raw_test.is_file():
        raise FileNotFoundError(f"Raw test.csv not found: {raw_test}")
    return raw_test


def _iter_test_chunks(test_path: Path, chunk_size: int) -> Iterator[pd.DataFrame]:
    """Yield `(row_id, building_id, meter, timestamp)` DataFrames of at most `chunk_size` rows."""
    if test_path.suffix.lower() == ".parquet":
        pf = pq.ParquetFile(test_path)
        cols = ["row_id", "building_id", "meter", "timestamp"]
        for batch in pf.iter_batches(batch_size=chunk_size, columns=cols):
            df = batch.to_pandas()
            df["row_id"] = df["row_id"].astype("int64")
            df["building_id"] = df["building_id"].astype("int16")
            df["meter"] = df["meter"].astype("int8")
            df["timestamp"] = _canonicalize_ts(df["timestamp"])
            yield df
        return

    reader = pd.read_csv(
        test_path,
        usecols=["row_id", "building_id", "meter", "timestamp"],
        dtype={"row_id": "int64", "building_id": "int16", "meter": "int8"},
        parse_dates=["timestamp"],
        chunksize=chunk_size,
    )
    for chunk in reader:
        chunk["timestamp"] = _canonicalize_ts(chunk["timestamp"])
        yield chunk.reset_index(drop=True)


def _row_id_digest(row_ids: np.ndarray) -> str:
    arr = np.ascontiguousarray(row_ids, dtype=np.int64)
    return hashlib.blake2b(arr.tobytes(), digest_size=16).hexdigest()


def _load_frozen_meter_bundles(
    cfg: Mapping[str, Any],
    meters: Sequence[int],
    ensemble_weights_override: Mapping[str, Any] | None = None,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Reload frozen `FeatureBuilder`s and trained model artifacts for all requested meters."""
    models_root = resolve_path(cfg["paths"]["models_dir"])
    bundles: dict[int, dict[str, Any]] = {}
    fp_info: dict[str, Any] = {}

    ew_by_meter = (ensemble_weights_override or {}).get("by_meter", {})

    for m in sorted(set(int(x) for x in meters)):
        meta_path = models_root / f"m{m}" / "meter_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Trained meter metadata missing: {meta_path}. "
                f"Run `python -m scripts.train --profile {cfg['profile']}` first."
            )
        m_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if m_meta.get("status") != "PASS":
            raise RuntimeError(f"Meter {m} artifact status is {m_meta.get('status')!r}, expected PASS.")

        fb_path = resolve_path(m_meta["preprocessor_path"])
        if not fb_path.is_file():
            raise FileNotFoundError(f"Frozen FeatureBuilder missing: {fb_path}")
        fb: FeatureBuilder = joblib.load(fb_path)
        if not getattr(fb, "is_frozen_", False):
            raise RuntimeError(f"FeatureBuilder at {fb_path} is not frozen for inference!")
        if getattr(fb, "_inner_oof_maps_", None) is not None:
            raise RuntimeError(f"FeatureBuilder at {fb_path} retains _inner_oof_maps_!")

        # Optionally apply frozen ensemble_weights.json weights if names match.
        override_w_map = None
        if str(m) in ew_by_meter:
            cand_w = ew_by_meter[str(m)].get("selected_weights") or ew_by_meter[str(m)].get("weights")
            if isinstance(cand_w, Mapping):
                override_w_map = {str(k): float(v) for k, v in cand_w.items()}

        loaded_comps: list[dict[str, Any]] = []
        for comp in m_meta["components"]:
            c_name = str(comp["name"])
            m_type = str(comp["model_type"])
            art_path = resolve_path(comp["artifact_path"])
            if not art_path.is_file():
                raise FileNotFoundError(f"Model artifact missing: {art_path}")
            w_val = (
                float(override_w_map[c_name])
                if (override_w_map is not None and c_name in override_w_map)
                else float(comp["weight"])
            )
            if w_val <= 0.0:
                continue
            cls_obj = MODEL_REGISTRY[m_type]
            loaded_comps.append(
                {
                    "name": c_name,
                    "model_type": m_type,
                    "weight": w_val,
                    "model": cls_obj.load(art_path),
                    "artifact_sha256": file_sha256(art_path),
                }
            )

        if not loaded_comps:
            raise RuntimeError(f"Meter {m} has zero active loaded component models!")
        validate_weights([c["weight"] for c in loaded_comps], len(loaded_comps))

        bundles[m] = {
            "meta": m_meta,
            "fb": fb,
            "components": loaded_comps,
            "feature_kwargs": m_meta.get("feature_kwargs", {}),
        }
        fp_info[str(m)] = {
            "train_fingerprint": m_meta.get("train_fingerprint"),
            "preprocessor_sha256": file_sha256(fb_path),
            "components": [
                {"name": c["name"], "weight": c["weight"], "sha256": c["artifact_sha256"]}
                for c in loaded_comps
            ],
        }

    return bundles, fp_info


def _write_chunk_csv_atomic(
    chunk_path: Path, row_ids: np.ndarray, preds: np.ndarray
) -> str:
    """Atomically write headerless `row_id,meter_reading` chunk CSV and return SHA-256."""
    assert_not_protected_path(chunk_path)
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = chunk_path.parent / f"{chunk_path.name}.tmp.{os.getpid()}"
    out_df = pd.DataFrame({"row_id": row_ids, "meter_reading": preds})
    try:
        out_df.to_csv(
            tmp_path,
            index=False,
            header=False,
            float_format="%.6f",
            lineterminator="\n",
        )
        with open(tmp_path, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp_path, chunk_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return file_sha256(chunk_path)


def predict_chunked(
    cfg: Mapping[str, Any],
    *,
    chunk_size: int | None = None,
    output_path: str | Path | None = None,
    test_path: str | Path | None = None,
    resume: bool = True,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Stream test predictions in bounded-RAM chunks with atomic checkpointing & assembly."""
    t0 = time.perf_counter()
    profile = str(cfg["profile"])
    csize = int(
        chunk_size
        if chunk_size is not None
        else cfg.get("resources", {}).get("test_chunk_size", DEFAULT_CHUNK_SIZE)
    )
    if csize < 1 or csize > DEFAULT_MAX_CHUNK_SIZE:
        raise ValueError(
            f"chunk_size must be in [1, {DEFAULT_MAX_CHUNK_SIZE:,}], got {csize:,}."
        )

    sub_out = scoped_submission_path(cfg, profile, override=output_path)
    src_test = resolve_test_source(cfg, profile, override=test_path)
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    results_dir = resolve_path(cfg["paths"].get("results_dir", "results"))
    chunks_dir = cache_dir / "pred_chunks"
    assert_not_protected_path(chunks_dir)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    meters = parse_meters_arg(None, cfg)
    ens_weights, ew_path = load_ensemble_weights(profile, results_dir=results_dir)
    bundles, bundle_fp = _load_frozen_meter_bundles(
        cfg, meters, ensemble_weights_override=ens_weights or None
    )

    # Full continuous 2016-2018 weather + rolling features BEFORE any test chunking (`DEC-017`).
    need_wf = any(
        bool(
            b["feature_kwargs"].get("use_rolling_weather", True)
            or b["feature_kwargs"].get("use_physical_weather", True)
        )
        for b in bundles.values()
    )
    base_temps = {
        float(b["feature_kwargs"].get("base_temp_c", DEFAULT_BASE_TEMP_C))
        for b in bundles.values()
    }
    if len(base_temps) != 1:
        raise ValueError(f"Inconsistent base_temp_c across meters: {sorted(base_temps)}")
    base_temp_c = next(iter(base_temps))

    building_df, weather_feat, w_meta = load_prepared_tables(
        cfg,
        use_cache=True,
        include_weather_features=need_wf,
        base_temp_c=base_temp_c,
        raw_mode=False,
        verbose=verbose,
    )
    building_df["primary_use_code"] = (
        building_df["primary_use"].map(_PRIMARY_USE_CODES).fillna(-1).astype("int8")
    )

    test_stat = src_test.stat()
    pred_fp = short_sha256(
        {
            "profile": profile,
            "test_path": str(src_test),
            "test_size_bytes": int(test_stat.st_size),
            "chunk_size": csize,
            "weather_meta": {
                "rows": w_meta["weather_rows"],
                "cols": w_meta["weather_cols"],
                "ts_min": w_meta["weather_ts_min"],
                "ts_max": w_meta["weather_ts_max"],
                "cache_fp": w_meta["cache_fingerprint"],
                "base_temp_c": base_temp_c,
            },
            "bundles": bundle_fp,
            "code_fp": pipeline_code_fingerprint()["combined_sha256"],
        }
    )

    soft_rss = float(cfg.get("resources", {}).get("soft_rss_gib", 6.5))
    hard_rss = float(cfg.get("resources", {}).get("hard_rss_gib", 9.5))

    if verbose:
        print(
            f"[PREDICT] profile={profile} | test={src_test.name} | chunk_size={csize:,} | "
            f"out={sub_out} | fp={pred_fp[:12]}",
            flush=True,
        )

    chunk_files: list[Path] = []
    chunks_meta: list[dict[str, Any]] = []
    total_rows = 0
    resumed_chunks = 0

    for idx, chunk in enumerate(_iter_test_chunks(src_test, csize)):
        t_ck = time.perf_counter()
        n_ck = int(len(chunk))
        if n_ck == 0:
            continue
        if "meter_reading" in chunk.columns:
            raise ValueError(f"Test chunk {idx} unexpectedly contains 'meter_reading' column!")

        row_ids = chunk["row_id"].to_numpy(dtype=np.int64, copy=False)
        rid_hash = _row_id_digest(row_ids)
        first_rid = int(row_ids[0])
        last_rid = int(row_ids[-1])

        ck_csv = chunks_dir / f"chunk_{idx:04d}.csv"
        ck_meta_path = chunks_dir / f"chunk_{idx:04d}.meta.json"

        reused = False
        if resume and not force and ck_csv.is_file() and ck_meta_path.is_file():
            try:
                cm = json.loads(ck_meta_path.read_text(encoding="utf-8"))
                if (
                    cm.get("fingerprint") == pred_fp
                    and int(cm.get("n_rows", -1)) == n_ck
                    and int(cm.get("first_row_id", -1)) == first_rid
                    and int(cm.get("last_row_id", -1)) == last_rid
                    and cm.get("row_id_digest") == rid_hash
                    and file_sha256(ck_csv) == cm.get("csv_sha256")
                ):
                    reused = True
                    resumed_chunks += 1
                    chunks_meta.append(cm)
            except Exception:
                reused = False

        if not reused:
            joined = chunk.merge(building_df, on="building_id", how="left", validate="m:1")
            joined = joined.merge(
                weather_feat, on=["site_id", "timestamp"], how="left", validate="m:1"
            )
            if len(joined) != n_ck:
                raise RuntimeError(
                    f"Chunk {idx}: merge changed row count ({n_ck} -> {len(joined)})."
                )
            if not np.array_equal(joined["row_id"].to_numpy(dtype=np.int64), row_ids):
                raise RuntimeError(f"Chunk {idx}: merge altered row_id ordering!")

            meter_col = joined["meter"].to_numpy(dtype=np.int8, copy=False)
            pred_log_all = np.full(n_ck, np.nan, dtype=np.float64)
            covered = np.zeros(n_ck, dtype=np.int8)

            present_meters = sorted(int(m) for m in np.unique(meter_col))
            missing_models = [m for m in present_meters if m not in bundles]
            if missing_models:
                raise RuntimeError(
                    f"Chunk {idx}: test rows contain meters {missing_models} with no loaded model!"
                )

            for m in present_meters:
                pos = np.flatnonzero(meter_col == m)
                if len(pos) == 0:
                    continue
                sub = joined.iloc[pos]
                bundle = bundles[m]
                fb: FeatureBuilder = bundle["fb"]
                X_sub = fb.transform_inference(sub)
                if getattr(fb, "last_transform_mode_", "inference") != "inference":
                    raise RuntimeError(
                        f"Chunk {idx} meter={m}: FeatureBuilder ran in mode "
                        f"{fb.last_transform_mode_!r} instead of 'inference'!"
                    )

                acc = np.zeros(len(pos), dtype=np.float64)
                for comp in bundle["components"]:
                    cp = assert_finite_predictions(
                        comp["model"].predict(X_sub),
                        context=f"predict[chunk={idx},m={m},{comp['name']}]",
                    )
                    if len(cp) != len(pos):
                        raise RuntimeError(
                            f"Chunk {idx} m={m} {comp['name']}: length mismatch {len(cp)} != {len(pos)}."
                        )
                    acc += float(comp["weight"]) * cp
                    del cp

                pred_log_all[pos] = assert_finite_predictions(
                    acc, context=f"predict_blend[chunk={idx},m={m}]"
                )
                covered[pos] += 1
                del sub, X_sub, acc

            if not np.all(covered == 1):
                raise RuntimeError(
                    f"Chunk {idx}: meter routing coverage failed "
                    f"(missing={int((covered == 0).sum())}, dup={int((covered > 1).sum())})."
                )

            assert_finite_predictions(pred_log_all, context=f"predict_log[chunk={idx}]")

            # Strict expm1 inversion + lower clip at 0.0 ONLY (NO arbitrary upper clip!).
            with np.errstate(over="ignore"):
                pred_raw = np.expm1(pred_log_all)
            pred_raw = assert_finite_predictions(
                pred_raw, context=f"predict_expm1[chunk={idx}]"
            )
            pred_orig = np.clip(pred_raw, 0.0, None)
            pred_orig = assert_finite_predictions(
                pred_orig, context=f"predict_final[chunk={idx}]"
            )

            ck_sha = _write_chunk_csv_atomic(ck_csv, row_ids, pred_orig)
            cm = {
                "chunk_idx": idx,
                "fingerprint": pred_fp,
                "n_rows": n_ck,
                "first_row_id": first_rid,
                "last_row_id": last_rid,
                "row_id_digest": rid_hash,
                "csv_file": ck_csv.name,
                "csv_size_bytes": int(ck_csv.stat().st_size),
                "csv_sha256": ck_sha,
                "min_pred": float(np.min(pred_orig)),
                "max_pred": float(np.max(pred_orig)),
                "zero_count": int(np.count_nonzero(pred_orig == 0.0)),
                "runtime_sec": round(float(time.perf_counter() - t_ck), 3),
            }
            atomic_write_json(ck_meta_path, cm)
            chunks_meta.append(cm)
            del joined, pred_log_all, pred_raw, pred_orig, covered

        chunk_files.append(ck_csv)
        total_rows += n_ck
        del chunk
        release_memory()
        check_memory_budget(soft_rss, hard_rss, context=f"predict_chunk_{idx:04d}")

        if verbose and ((idx + 1) % 5 == 0 or idx == 0 or not reused):
            tag = "HIT" if reused else f"{chunks_meta[-1]['runtime_sec']:.1f}s"
            print(
                f"  [PREDICT] chunk={idx:04d} rows={n_ck:,} cum={total_rows:,} ({tag})",
                flush=True,
            )

    if total_rows == 0 or not chunk_files:
        raise RuntimeError(f"Test source {src_test} produced 0 rows!")

    # Write chunk index manifest atomically before assembling.
    atomic_write_json(
        chunks_dir / "chunks_manifest.json",
        {
            "schema_version": "1.0",
            "profile": profile,
            "fingerprint": pred_fp,
            "test_source": str(src_test),
            "chunk_size": csize,
            "n_chunks": len(chunk_files),
            "total_rows": total_rows,
            "resumed_chunks": resumed_chunks,
            "ensemble_weights_path": str(ew_path) if ew_path else None,
            "chunks": chunks_meta,
            "updated_at_utc": utc_now_iso(),
        },
    )

    # Atomically assemble final submission CSV while streaming SHA-256.
    sub_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_sub = sub_out.parent / f"{sub_out.name}.tmp.{os.getpid()}"
    hasher = hashlib.sha256()
    header_bytes = f"{SUBMISSION_HEADER}\n".encode("utf-8")
    try:
        with open(tmp_sub, "wb") as out_fh:
            out_fh.write(header_bytes)
            hasher.update(header_bytes)
            for ck_csv in chunk_files:
                with open(ck_csv, "rb") as in_fh:
                    while True:
                        blk = in_fh.read(4 << 20)
                        if not blk:
                            break
                        out_fh.write(blk)
                        hasher.update(blk)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp_sub, sub_out)
    except BaseException:
        if tmp_sub.exists():
            tmp_sub.unlink(missing_ok=True)
        raise

    sub_sha = hasher.hexdigest()
    sub_size = int(sub_out.stat().st_size)
    runtime_sec = float(time.perf_counter() - t0)

    del bundles, building_df, weather_feat
    release_memory()

    return {
        "status": "PASS",
        "profile": profile,
        "submission_path": str(sub_out),
        "test_source": str(src_test),
        "chunk_size": csize,
        "n_chunks": len(chunk_files),
        "resumed_chunks": resumed_chunks,
        "total_rows": total_rows,
        "size_bytes": sub_size,
        "sha256": sub_sha,
        "prediction_fingerprint": pred_fp,
        "weather_meta": w_meta,
        "runtime_sec": round(runtime_sec, 3),
        "peak_ram_gib": round(get_peak_ram_gib(), 4),
    }


# ---------------------------------------------------------------------------
# Streaming submission validator (`validate_submission_streaming`)
# ---------------------------------------------------------------------------


def validate_submission_streaming(
    sub_path: str | Path,
    test_path: str | Path,
    sample_sub_path: str | Path | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    *,
    require_all_four_meters: bool = True,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Stream-validate a submission CSV against `test` (and optional `sample_submission`).

    Checks:
      - Exact header `row_id,meter_reading` (2 cols, no BOM/extra index)
      - Exact row count equal to `test` (and `sample_submission` if provided)
      - Exact `row_id` order, alignment, integer type, and uniqueness
      - Zero missing/blank/NaN/inf/negative `meter_reading` values
      - All 4 meters present (when `require_all_four_meters=True`) with exact
        per-meter stats (`count, min, median, mean, p99, max, zero_frac`)
      - Exact file byte size and SHA-256 checksum
    """
    if chunk_size < 1 or chunk_size > DEFAULT_MAX_CHUNK_SIZE:
        raise ValueError(
            f"chunk_size must be in [1, {DEFAULT_MAX_CHUNK_SIZE:,}], got {chunk_size:,}."
        )

    sp = resolve_path(sub_path)
    tp = resolve_path(test_path)
    ssp = resolve_path(sample_sub_path) if sample_sub_path is not None else None

    if not sp.is_file():
        raise FileNotFoundError(f"Submission file not found: {sp}")
    if not tp.is_file():
        raise FileNotFoundError(f"Test file not found: {tp}")
    if ssp is not None and not ssp.is_file():
        raise FileNotFoundError(f"sample_submission file not found: {ssp}")

    t0 = time.perf_counter()
    errors: list[str] = []

    # 1. Exact raw header verification (no BOM, no extra index col, no extra whitespace).
    with open(sp, "rb") as fh:
        raw_header = fh.readline()
    decoded_header = raw_header.decode("utf-8", errors="replace").rstrip("\r\n")
    if decoded_header != SUBMISSION_HEADER:
        errors.append(
            f"Invalid header: got {decoded_header!r}, expected {SUBMISSION_HEADER!r}."
        )

    # Prepare lockstep iterators.
    sub_iter = pd.read_csv(
        sp,
        dtype={"row_id": "object", "meter_reading": "object"},
        keep_default_na=True,
        na_filter=True,
        chunksize=chunk_size,
    )
    test_iter = _iter_test_chunks(tp, chunk_size)
    sample_iter = (
        pd.read_csv(ssp, usecols=["row_id"], dtype={"row_id": "int64"}, chunksize=chunk_size)
        if ssp is not None
        else None
    )

    total_sub_rows = 0
    total_test_rows = 0
    total_sample_rows = 0
    n_nan = 0
    n_inf = 0
    n_neg = 0
    n_bad_cols = 0
    n_row_id_mismatch = 0
    n_sample_id_mismatch = 0

    strictly_increasing = True
    prev_last_rid: int | None = None
    seen_rids_fallback: set[int] | None = None
    n_dup_rids = 0

    # Per-meter exact float64 accumulators + float32 value buffers for exact quantile summary.
    m_count: dict[int, int] = {}
    m_sum: dict[int, float] = {}
    m_min: dict[int, float] = {}
    m_max: dict[int, float] = {}
    m_zero: dict[int, int] = {}
    m_vals_f32: dict[int, list[np.ndarray]] = {}

    chunk_idx = 0
    while True:
        s_ck = next(sub_iter, None)
        t_ck = next(test_iter, None)
        sm_ck = next(sample_iter, None) if sample_iter is not None else None

        if s_ck is None and t_ck is None and sm_ck is None:
            break

        if s_ck is not None:
            total_sub_rows += len(s_ck)
        if t_ck is not None:
            total_test_rows += len(t_ck)
        if sm_ck is not None:
            total_sample_rows += len(sm_ck)

        if s_ck is None or t_ck is None:
            errors.append(
                f"Chunk {chunk_idx}: stream ended early "
                f"(sub={'EOF' if s_ck is None else len(s_ck)}, "
                f"test={'EOF' if t_ck is None else len(t_ck)})."
            )
            chunk_idx += 1
            continue

        if list(s_ck.columns) != ["row_id", "meter_reading"]:
            n_bad_cols += 1
            if len(errors) < 10:
                errors.append(f"Chunk {chunk_idx}: unexpected columns {list(s_ck.columns)}.")
            if "row_id" not in s_ck.columns or "meter_reading" not in s_ck.columns:
                chunk_idx += 1
                continue

        if len(s_ck) != len(t_ck):
            errors.append(
                f"Chunk {chunk_idx}: row count mismatch sub={len(s_ck)} vs test={len(t_ck)}."
            )
            chunk_idx += 1
            continue

        if sample_iter is not None:
            if sm_ck is None or len(sm_ck) != len(s_ck):
                errors.append(
                    f"Chunk {chunk_idx}: sample_submission chunk length mismatch "
                    f"({None if sm_ck is None else len(sm_ck)} vs {len(s_ck)})."
                )

        # Parse row_id strictly as integer strings (reject NaN, floats like "0.0", sci-notation).
        raw_rid = s_ck["row_id"]
        if raw_rid.isna().any():
            errors.append(f"Chunk {chunk_idx}: missing row_id entries.")
            chunk_idx += 1
            continue
        rid_str = raw_rid.astype(str).str.strip()
        if not bool(rid_str.str.fullmatch(r"[+-]?\d+").all()):
            errors.append(
                f"Chunk {chunk_idx}: non-integer or float-formatted row_id entries."
            )
            chunk_idx += 1
            continue
        try:
            s_rids = rid_str.astype("int64").to_numpy()
        except (ValueError, TypeError, OverflowError):
            errors.append(f"Chunk {chunk_idx}: row_id values overflow or fail int64 parsing.")
            chunk_idx += 1
            continue
        t_rids = t_ck["row_id"].to_numpy(dtype=np.int64)

        mism = int(np.count_nonzero(s_rids != t_rids))
        if mism > 0:
            n_row_id_mismatch += mism
            if len(errors) < 10:
                errors.append(f"Chunk {chunk_idx}: {mism:,} row_id mismatches vs test.")

        if sm_ck is not None and len(sm_ck) == len(s_rids):
            sm_mism = int(np.count_nonzero(s_rids != sm_ck["row_id"].to_numpy(dtype=np.int64)))
            if sm_mism > 0:
                n_sample_id_mismatch += sm_mism
                if len(errors) < 10:
                    errors.append(
                        f"Chunk {chunk_idx}: {sm_mism:,} row_id mismatches vs sample_submission."
                    )

        # Uniqueness check (fast O(n) monotonic check; falls back to set only if unsorted).
        if len(s_rids) > 0:
            if strictly_increasing:
                inc_ok = bool(np.all(s_rids[1:] > s_rids[:-1])) and (
                    prev_last_rid is None or int(s_rids[0]) > prev_last_rid
                )
                if not inc_ok:
                    strictly_increasing = False
                    seen_rids_fallback = set()
            if not strictly_increasing and seen_rids_fallback is not None:
                before = len(seen_rids_fallback)
                vals_list = s_rids.tolist()
                seen_rids_fallback.update(vals_list)
                n_dup_rids += len(vals_list) - (len(seen_rids_fallback) - before)
            prev_last_rid = int(s_rids[-1])

        # Parse meter_reading strictly as float64.
        mr_num = pd.to_numeric(s_ck["meter_reading"], errors="coerce").to_numpy(dtype=np.float64)
        ck_nan = int(np.isnan(mr_num).sum())
        ck_inf = int(np.isinf(mr_num).sum())
        fin_mask = np.isfinite(mr_num)
        ck_neg = int(np.count_nonzero(mr_num[fin_mask] < 0.0))
        n_nan += ck_nan
        n_inf += ck_inf
        n_neg += ck_neg

        if ck_nan or ck_inf or ck_neg:
            if len(errors) < 10:
                errors.append(
                    f"Chunk {chunk_idx}: invalid meter_reading "
                    f"(nan={ck_nan}, inf={ck_inf}, neg={ck_neg})."
                )

        # Per-meter distribution statistics using aligned test `meter` column.
        meters_arr = t_ck["meter"].to_numpy(dtype=np.int8)
        for m in np.unique(meters_arr):
            mi = int(m)
            sel = (meters_arr == m) & fin_mask
            vals = mr_num[sel]
            cnt = int(len(vals))
            if cnt == 0:
                continue
            m_count[mi] = m_count.get(mi, 0) + cnt
            m_sum[mi] = m_sum.get(mi, 0.0) + float(np.sum(vals))
            vmin = float(np.min(vals))
            vmax = float(np.max(vals))
            m_min[mi] = vmin if mi not in m_min else min(m_min[mi], vmin)
            m_max[mi] = vmax if mi not in m_max else max(m_max[mi], vmax)
            m_zero[mi] = m_zero.get(mi, 0) + int(np.count_nonzero(vals == 0.0))
            m_vals_f32.setdefault(mi, []).append(vals.astype(np.float32, copy=True))

        chunk_idx += 1

    # Also detect duplicates across chunk boundary if fallback was triggered mid-stream.
    if not strictly_increasing and n_dup_rids == 0 and total_sub_rows > 0:
        # Re-check uniqueness via streaming if earlier chunks occurred before unsortedness.
        all_rids = pd.read_csv(sp, usecols=["row_id"], dtype={"row_id": "int64"})["row_id"]
        n_dup_rids = int(all_rids.duplicated().sum())
        del all_rids

    if total_sub_rows != total_test_rows:
        errors.append(
            f"Total row count mismatch: sub={total_sub_rows:,} vs test={total_test_rows:,}."
        )
    if sample_iter is not None and total_sub_rows != total_sample_rows:
        errors.append(
            f"Total row count mismatch: sub={total_sub_rows:,} vs sample_sub={total_sample_rows:,}."
        )
    if n_dup_rids > 0:
        errors.append(f"Found {n_dup_rids:,} duplicate row_id values.")

    present_meters = sorted(m_count.keys())
    if require_all_four_meters and present_meters != list(ALL_REQUIRED_METERS):
        errors.append(
            f"Expected all 4 meters {list(ALL_REQUIRED_METERS)}, found {present_meters}."
        )

    per_meter_stats: dict[str, dict[str, Any]] = {}
    for mi in sorted(m_count.keys()):
        cnt = m_count[mi]
        cat_arr = np.concatenate(m_vals_f32.pop(mi))
        med = float(np.quantile(cat_arr, 0.50))
        p99 = float(np.quantile(cat_arr, 0.99))
        del cat_arr
        per_meter_stats[str(mi)] = {
            "count": cnt,
            "min": m_min[mi],
            "median": med,
            "mean": m_sum[mi] / float(cnt),
            "p99": p99,
            "max": m_max[mi],
            "zero_count": m_zero[mi],
            "zero_frac": round(m_zero[mi] / float(cnt), 6),
            "quantile_dtype": "float32",
        }
    release_memory()

    size_bytes = int(sp.stat().st_size)
    sha256_hex = file_sha256(sp)
    is_valid = len(errors) == 0

    report = {
        "valid": is_valid,
        "status": "PASS" if is_valid else "FAIL",
        "submission_path": str(sp),
        "test_path": str(tp),
        "sample_sub_path": str(ssp) if ssp is not None else None,
        "header": decoded_header,
        "header_ok": decoded_header == SUBMISSION_HEADER,
        "rows_submission": total_sub_rows,
        "rows_test": total_test_rows,
        "rows_sample_sub": total_sample_rows if ssp is not None else None,
        "row_id_strictly_increasing": strictly_increasing,
        "row_id_duplicates": n_dup_rids,
        "row_id_mismatches_vs_test": n_row_id_mismatch,
        "row_id_mismatches_vs_sample": n_sample_id_mismatch if ssp is not None else None,
        "bad_column_chunks": n_bad_cols,
        "nan_count": n_nan,
        "inf_count": n_inf,
        "negative_count": n_neg,
        "meters_present": present_meters,
        "all_four_meters_present": present_meters == list(ALL_REQUIRED_METERS),
        "per_meter_stats": per_meter_stats,
        "size_bytes": size_bytes,
        "size_mib": round(size_bytes / (1024.0 ** 2), 3),
        "sha256": sha256_hex,
        "errors": errors,
        "runtime_sec": round(float(time.perf_counter() - t0), 3),
        "peak_ram_gib": round(get_peak_ram_gib(), 4),
    }

    if not is_valid and raise_on_error:
        raise ValueError(
            f"Submission validation FAILED for {sp} ({len(errors)} issue(s)): "
            + " | ".join(errors[:5])
        )
    return report


__all__ = [
    "ALL_REQUIRED_METERS",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_FULL_ITER_SCALE",
    "DEFAULT_MAX_CHUNK_SIZE",
    "RELOAD_PARITY_ROWS",
    "RELOAD_PARITY_TOL",
    "SELECTED_FEATURES_SCHEMA_VERSION",
    "SUBMISSION_HEADER",
    "attach_weather_features_to_base",
    "atomic_joblib_dump",
    "compute_final_iterations",
    "infer_model_type",
    "load_best_params",
    "load_ensemble_weights",
    "load_meter_train_frame",
    "load_prepared_tables",
    "load_selected_features",
    "make_feature_builder_factory",
    "make_meter_loader",
    "parse_meters_arg",
    "pipeline_code_fingerprint",
    "predict_chunked",
    "resolve_meter_components",
    "resolve_path",
    "resolve_selected_feature_kwargs",
    "resolve_test_source",
    "resolve_threads",
    "scoped_result_path",
    "scoped_submission_path",
    "short_sha256",
    "train_full_all_meters",
    "train_full_meter",
    "validate_submission_streaming",
    "verify_cache_manifest",
]
