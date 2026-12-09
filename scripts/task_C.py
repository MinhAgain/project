"""Task C controlled single-factor feature ablation runner (low-RAM per-meter CV).

Usage:
    python -m scripts.task_C --profile smoke
    python -m scripts.task_C --profile full --exps C00,C01,C02,C03,C04,C05,C06,C07 --resume
    python -m scripts.task_C --profile full --exps C07 --c07-groups C01,C02,C03,C06 --resume
    python -m scripts.task_C --profile full --exps none --export-schema

Ablation design (strict 1-to-1 controlled comparisons vs `C00`, `DEC-004`):
    - `C00`: A09 + B05 (`make_clean_mask`) + `FeatureBuilder(**EXPERIMENT_CONFIGS["C00"])`
             (7-col `BasicFeatures` parity; matches `task_B` `B05` anchor).
    - `C01`..`C06`: Each toggles ONE feature group on top of `C00`:
        - `C01`: `use_expanded_meta=True` (incl. 4 Task A `*_missing` flags, `DEC-020`)
        - `C02`: `use_calendar=True` (`month`, `dayofyear`, `is_weekend`, `hour_of_week`, 8 sin/cos)
        - `C03`: `use_physical_weather=True` (7 physical cols @ `base_temp_c=18.3 C`)
        - `C04`: `use_rolling_weather=True` (11 strictly trailing per-site rolling cols, `DEC-017`)
        - `C05`: `use_operating_schedule=True` (8 verifiable schedule flags, NO holidays, `DEC-019`)
        - `C06`: `use_target_stats=True` (7 LOMO empirical-Bayes `log1p` target stats, `DEC-007`)
    - `C07`: Combined accepted groups dynamically built from `C01`..`C06` rows whose
             `DEC-004` decision vs `C00` is `accept` (or explicit `--c07-groups` override).
             Evaluated vs `C00` (contract `ablation_C.csv`) AND transparently compared
             against the best accepted individual group when selecting `selected_features.json`.

Weather timeline & RAM note (`DEC-017`, Apple M1 Pro 16 GiB):
    - `add_weather_features(weather_prepared)` ALWAYS executes on the full continuous
      2016–2018 hourly weather grid (`data/cache/<profile>/weather_prepared.parquet`) and
      caches `data/cache/<profile>/weather_features.parquet` (keyed by fingerprint).
    - Per meter, only the minimal required columns of `train_base_a09_m{m}.parquet` are read
      (never loading the `primary_use` string column), and only the extra derived `float32`
      weather columns needed by the active experiment are merged on `["site_id", "timestamp"]`
      (`validate="m:1"`, right table pre-sliced to the meter's `[min_ts, max_ts]` window after
      full-grid rolling was computed). Intermediates are released after every meter/fold.

LightGBM threading note (`DEC-003`):
    - In LightGBM `4.7.0` on macOS ARM64, `src.common.BasicModel` leaves `n_jobs=None`,
      which calls `lightgbm.sklearn._LGBMCpuCount(only_physical_cores=True)` -> `10` cores
      (ignoring `OMP_NUM_THREADS=6`). Keeping `src/common.py` verbatim, this script uses a
      thread-capped wrapper with identical hyperparameters (`n_estimators=300` on `full`,
      `learning_rate=0.05`, `num_leaves=63`, `random_state=SEED`, `verbose=-1`, `n_jobs=threads`),
      matching `scripts/task_B.py` (`B05` parity).

Writes (profile-scoped for non-full so smoke/standard NEVER overwrite full):
    - full:      results/ablation_C.csv (7 cols), results/ablation_C_details.csv,
                 results/selected_features.json, artifacts/manifests/C0X_full.json,
                 artifacts/manifests/feature_schema_full.json
    - non-full:  results/ablation_C_<profile>.csv, results/ablation_C_<profile>_details.csv,
                 results/selected_features_<profile>.json,
                 artifacts/manifests/C0X_<profile>.json,
                 artifacts/manifests/feature_schema_<profile>.json
Never modifies `results/historical/`, `task_A/`, `task_B/`, `src/config.py`, or `src/common.py`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from src import config as C
from src.cleaning import make_clean_mask
from src.evaluation import evaluate_decision, run_cv_extended, upsert_ablation_row
from src.features import (
    DEFAULT_BASE_TEMP_C,
    EXPERIMENT_CONFIGS,
    PHYSICAL_WEATHER_COLS,
    ROLLING_WEATHER_COLS,
    WEATHER_MISSING_FLAG_COLS,
    FeatureBuilder,
    add_weather_features,
)
from src.utils import (
    PROJECT_ROOT,
    apply_thread_caps,
    assert_not_protected_path,
    atomic_write_json,
    atomic_write_parquet,
    check_memory_budget,
    code_fingerprint,
    config_hash,
    dataset_fingerprint,
    file_sha256,
    format_memory_info,
    heavy_job_lock,
    load_config,
    release_memory,
    utc_now_iso,
    write_manifest,
)

# ---------------------------------------------------------------------------
# Experiment definitions & schemas
# ---------------------------------------------------------------------------

SINGLE_GROUP_EXPS: tuple[str, ...] = ("C01", "C02", "C03", "C04", "C05", "C06")
ALL_TASK_C_EXPS: tuple[str, ...] = ("C00", *SINGLE_GROUP_EXPS, "C07")

GROUP_FLAG_BY_EXP: dict[str, str] = {
    "C01": "use_expanded_meta",
    "C02": "use_calendar",
    "C03": "use_physical_weather",
    "C04": "use_rolling_weather",
    "C05": "use_operating_schedule",
    "C06": "use_target_stats",
}

EXP_DESCRIPTIONS: dict[str, str] = {
    "C00": "Baseline: A09 + B05 + FeatureBuilder(C00 = BasicFeatures 7 cols) + BasicModel",
    "C01": "Single-group +C01 vs C00: expanded meta, raw weather & 4 Task A *_missing flags (DEC-020)",
    "C02": "Single-group +C02 vs C00: calendar & cyclic time features (hour/dow/doy/month, how)",
    "C03": "Single-group +C03 vs C00: physical weather (RH, BoM AT, DPD, HDD/CDD @ 18.3 C, wind)",
    "C04": "Single-group +C04 vs C00: strictly trailing per-site rolling weather 24h/72h (DEC-017)",
    "C05": "Single-group +C05 vs C00: verifiable operating-schedule flags, no holidays (DEC-019)",
    "C06": "Single-group +C06 vs C00: LOMO empirical-Bayes log1p target stats (DEC-007)",
}

BASE_REQUIRED_PARQUET_COLS: tuple[str, ...] = (
    "building_id",
    "site_id",
    "meter",
    "timestamp",
    "meter_reading",
    "primary_use_code",
    "square_feet",
    "air_temperature",
    "dew_temperature",
)

EXPANDED_META_PARQUET_COLS: tuple[str, ...] = (
    "year_built",
    "floor_count",
    "cloud_coverage",
    "precip_depth_1_hr",
    "sea_level_pressure",
    "wind_speed",
    "wind_direction",
    *WEATHER_MISSING_FLAG_COLS,
)

DEFAULT_FB_EXTRA_KWARGS: dict[str, Any] = {
    "smoothing_m": 10.0,
    "smoothing_m_hour": 20.0,
    "smoothing_m_dow": 20.0,
    "smoothing_m_how": 30.0,
    "smoothing_m_site": 10.0,
    "base_temp_c": DEFAULT_BASE_TEMP_C,
    "allow_auto_train_match": True,
}

DETAILS_COLUMNS: list[str] = [
    "exp_id",
    "description",
    "reference_exp_id",
    "active_groups",
    "feature_count",
    "rmsle",
    "rmsle_all_rows",
    "pooled_oof_rmsle",
    "rmsle_meter0",
    "rmsle_meter1",
    "rmsle_meter2",
    "rmsle_meter3",
    "rmsle_fold0",
    "rmsle_fold1",
    "rmsle_fold2",
    "rmsle_fold3",
    "delta_vs_base",
    "meters_improved",
    "meters_not_worse",
    "meters_compared",
    "significant_0005",
    "decision",
    "best_single_exp_id",
    "delta_vs_best_single",
    "decision_vs_best_single",
    "removed_pct_all",
    "removed_pct_meter0",
    "removed_pct_meter1",
    "removed_pct_meter2",
    "removed_pct_meter3",
    "runtime_sec",
    "runtime_min",
    "peak_ram_gib",
    "profile",
    "protocol_tag",
    "feature_builder_kwargs_json",
    "manifest_path",
]

TASK_C_CODE_FILES: tuple[str, ...] = (
    "config.py",
    "common.py",
    "data.py",
    "cleaning.py",
    "features.py",
    "evaluation.py",
    "utils.py",
)

WEATHER_CACHE_CODE_FILES: tuple[str, ...] = ("config.py", "features.py")

THREADING_NOTE = (
    "LightGBM 4.7.0 LGBMModel._process_n_jobs(None) ignores OMP_NUM_THREADS and uses "
    "_LGBMCpuCount(only_physical_cores=True)=10 on M1 Pro; explicit n_jobs wrapper enforces "
    "thread cap while keeping exact BasicModel hyperparams (n_estimators=300 on full, "
    "lr=0.05, num_leaves=63, random_state=42) and keeping src/common.py verbatim."
)


# ---------------------------------------------------------------------------
# Helpers: model wrapper, parsing, paths, JSON/CSV reading
# ---------------------------------------------------------------------------


def _make_basic_model_factory(n_estimators: int, n_jobs: int):
    """Return a 0-arg model factory matching `common.BasicModel` with explicit `n_jobs`."""

    class _ThreadCappedBasicModel:
        def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None):
            import lightgbm as lgb

            self.model = lgb.LGBMRegressor(
                n_estimators=int(n_estimators),
                learning_rate=0.05,
                num_leaves=63,
                random_state=C.SEED,
                n_jobs=int(n_jobs),
                verbose=-1,
            )
            self.model.fit(X, y_log, categorical_feature=categorical_cols)
            return self

        def predict(self, X):
            return self.model.predict(X)

    return _ThreadCappedBasicModel


def _make_feature_builder_factory(fb_kwargs: Mapping[str, Any]):
    frozen_kwargs = dict(fb_kwargs)

    def _factory() -> FeatureBuilder:
        return FeatureBuilder(**frozen_kwargs)

    return _factory


def _full_fb_kwargs(group_flags: Mapping[str, bool]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        flag: bool(group_flags.get(flag, False)) for flag in GROUP_FLAG_BY_EXP.values()
    }
    kwargs.update(DEFAULT_FB_EXTRA_KWARGS)
    return kwargs


def _active_groups_from_kwargs(fb_kwargs: Mapping[str, Any]) -> list[str]:
    return [exp for exp, flag in GROUP_FLAG_BY_EXP.items() if bool(fb_kwargs.get(flag, False))]


def _parse_exp_list(raw_exps: str) -> list[str]:
    cleaned = raw_exps.strip()
    if not cleaned or cleaned.lower() == "none":
        return []
    if cleaned.lower() == "all":
        return list(ALL_TASK_C_EXPS)
    items: list[str] = []
    seen: set[str] = set()
    for tok in cleaned.replace(" ", ",").split(","):
        t = tok.strip().upper()
        if not t:
            continue
        if t not in ALL_TASK_C_EXPS:
            raise ValueError(
                f"Unknown Task C exp_id {t!r}. Valid IDs: {list(ALL_TASK_C_EXPS)} (or 'all'/'none')."
            )
        if t not in seen:
            items.append(t)
            seen.add(t)
    return items


def _parse_c07_groups(raw_groups: str | None) -> list[str] | None:
    if raw_groups is None:
        return None
    cleaned = raw_groups.strip()
    if not cleaned or cleaned.lower() == "none":
        return []
    if cleaned.lower() == "all":
        return list(SINGLE_GROUP_EXPS)
    items: list[str] = []
    seen: set[str] = set()
    for tok in cleaned.replace(" ", ",").split(","):
        t = tok.strip().upper()
        if not t:
            continue
        if t not in SINGLE_GROUP_EXPS:
            raise ValueError(
                f"Invalid --c07-groups entry {t!r}. Allowed: {list(SINGLE_GROUP_EXPS)} (or 'all'/'none')."
            )
        if t not in seen:
            items.append(t)
            seen.add(t)
    return sorted(items, key=SINGLE_GROUP_EXPS.index)


def _parse_meters(raw_meters: str | None, default_meters: Sequence[int]) -> list[int]:
    if raw_meters is None or not raw_meters.strip():
        return sorted({int(m) for m in default_meters})
    out: set[int] = set()
    for tok in raw_meters.replace(" ", ",").split(","):
        if not tok.strip():
            continue
        try:
            m = int(tok.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid meter value {tok!r}; expected integer in 0..3.") from exc
        if m not in (0, 1, 2, 3):
            raise ValueError(f"Meter must be in {{0, 1, 2, 3}}, got {m}.")
        out.add(m)
    if not out:
        raise ValueError("--meters must specify at least one meter in {0, 1, 2, 3}.")
    return sorted(out)


def _output_paths(
    results_dir: Path, manifests_dir: Path, profile: str
) -> dict[str, Path]:
    if profile == "full":
        return {
            "main_csv": results_dir / "ablation_C.csv",
            "details_csv": results_dir / "ablation_C_details.csv",
            "selected_json": results_dir / "selected_features.json",
            "schema_json": manifests_dir / "feature_schema_full.json",
            "task_b_details_csv": results_dir / "ablation_B_details.csv",
        }
    return {
        "main_csv": results_dir / f"ablation_C_{profile}.csv",
        "details_csv": results_dir / f"ablation_C_{profile}_details.csv",
        "selected_json": results_dir / f"selected_features_{profile}.json",
        "schema_json": manifests_dir / f"feature_schema_{profile}.json",
        "task_b_details_csv": results_dir / f"ablation_B_{profile}_details.csv",
    }


def _safe_float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if np.isfinite(fval) else None


def _rel_str(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def _load_details_map(details_csv: Path) -> dict[str, dict[str, Any]]:
    if not details_csv.exists() or details_csv.stat().st_size == 0:
        return {}
    df = pd.read_csv(details_csv)
    if "exp_id" not in df.columns:
        return {}
    out: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        eid = str(row["exp_id"]).strip()
        if eid:
            out[eid] = row.to_dict()
    return out


def _extract_meter_scores(row: Mapping[str, Any]) -> dict[str, float | None]:
    return {str(m): _safe_float_or_none(row.get(f"rmsle_meter{m}")) for m in range(4)}


def _load_b05_anchor_rmsle(task_b_details_csv: Path) -> float | None:
    rows = _load_details_map(task_b_details_csv)
    b05 = rows.get("B05")
    if not b05:
        return None
    return _safe_float_or_none(b05.get("rmsle"))


def _clear_experiment_checkpoints(ckpt_dir: Path) -> int:
    assert_not_protected_path(ckpt_dir)
    if not ckpt_dir.exists():
        return 0
    removed = 0
    for pattern in ("oof_m*_f*.npy", "meta_m*_f*.json"):
        for fpath in ckpt_dir.glob(pattern):
            fpath.unlink(missing_ok=True)
            removed += 1
    return removed


# ---------------------------------------------------------------------------
# Full-timeline weather feature cache & low-RAM per-meter loader
# ---------------------------------------------------------------------------


def ensure_weather_features_cache(
    cache_dir: Path,
    *,
    base_temp_c: float = DEFAULT_BASE_TEMP_C,
    compression: str = "snappy",
    force: bool = False,
    verbose: bool = True,
) -> tuple[Path, str]:
    """Compute or load `weather_features.parquet` on the full 2016–2018 hourly grid.

    Guaranteed to run `add_weather_features()` across the complete contiguous
    `weather_prepared.parquet` timeline before any per-meter slicing/merging.
    """
    weather_prep_path = cache_dir / "weather_prepared.parquet"
    if not weather_prep_path.exists():
        raise FileNotFoundError(
            f"Prepared weather parquet missing: {weather_prep_path}. "
            "Run `python -m scripts.prepare --profile <profile>` first."
        )

    wf_path = cache_dir / "weather_features.parquet"
    wf_meta_path = cache_dir / "weather_features.meta.json"
    w_prep_sha = file_sha256(weather_prep_path)
    wf_code_fp = code_fingerprint(only_files=list(WEATHER_CACHE_CODE_FILES))["combined_sha256"]
    expected_fp = hashlib.sha256(
        json.dumps(
            {
                "weather_prepared_sha256": w_prep_sha,
                "features_code_sha256": wf_code_fp,
                "base_temp_c": float(base_temp_c),
                "include_physical": True,
                "include_rolling": True,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    expected_cols = list(PHYSICAL_WEATHER_COLS) + list(ROLLING_WEATHER_COLS)
    if not force and wf_path.exists() and wf_meta_path.exists():
        try:
            meta = json.loads(wf_meta_path.read_text(encoding="utf-8"))
            if meta.get("fingerprint") == expected_fp:
                import pyarrow.parquet as pq

                schema_names = set(pq.read_schema(wf_path).names)
                if {"site_id", "timestamp", *expected_cols}.issubset(schema_names):
                    if verbose:
                        print(
                            f"[task_C] Weather features cache HIT: {_rel_str(wf_path)} "
                            f"(fp={expected_fp[:12]}, rows={meta.get('n_rows')})",
                            flush=True,
                        )
                    return wf_path, expected_fp
        except Exception:
            pass

    if verbose:
        print(
            f"[task_C] Building full-grid weather features from {_rel_str(weather_prep_path)} "
            f"(base_temp_c={base_temp_c})...",
            flush=True,
        )
    weather_prep = pd.read_parquet(weather_prep_path, engine="pyarrow")
    n_rows = len(weather_prep)
    wf_df = add_weather_features(
        weather_prep,
        base_temp_c=float(base_temp_c),
        include_physical=True,
        include_rolling=True,
    )
    del weather_prep

    if len(wf_df) != n_rows:
        raise RuntimeError(
            f"add_weather_features changed row count: {len(wf_df)} != {n_rows}."
        )
    for col in expected_cols:
        if wf_df[col].dtype != np.float32:
            wf_df[col] = wf_df[col].astype(np.float32)
        if np.isinf(wf_df[col].to_numpy(copy=False)).any():
            raise ValueError(f"Derived weather feature column {col!r} contains +/-inf.")

    # Check unique (site_id, timestamp) keys on the full hourly grid
    if wf_df.duplicated(subset=["site_id", "timestamp"]).any():
        raise ValueError("weather_features contains duplicate (site_id, timestamp) keys.")

    ts_min = str(wf_df["timestamp"].min()) if n_rows > 0 else None
    ts_max = str(wf_df["timestamp"].max()) if n_rows > 0 else None
    n_sites = int(wf_df["site_id"].nunique()) if n_rows > 0 else 0

    atomic_write_parquet(wf_path, wf_df, compression=compression, index=False)
    wf_sha = file_sha256(wf_path)
    atomic_write_json(
        wf_meta_path,
        {
            "fingerprint": expected_fp,
            "weather_features_sha256": wf_sha,
            "weather_prepared_sha256": w_prep_sha,
            "features_code_sha256": wf_code_fp,
            "base_temp_c": float(base_temp_c),
            "n_rows": int(n_rows),
            "n_sites": n_sites,
            "timestamp_min": ts_min,
            "timestamp_max": ts_max,
            "physical_cols": list(PHYSICAL_WEATHER_COLS),
            "rolling_cols": list(ROLLING_WEATHER_COLS),
            "generated_at_utc": utc_now_iso(),
        },
    )
    del wf_df
    release_memory()

    if verbose:
        size_mb = wf_path.stat().st_size / (1024**2)
        print(
            f"[task_C] Cached {_rel_str(wf_path)} ({n_rows:,} rows, {n_sites} sites, "
            f"{size_mb:.2f} MiB, {ts_min} -> {ts_max}, fp={expected_fp[:12]}).",
            flush=True,
        )
    return wf_path, expected_fp


def _needed_columns_for_experiment(
    fb_kwargs: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    """Return `(base_parquet_cols, extra_weather_cols)` minimizing RSS per experiment."""
    base_cols = list(BASE_REQUIRED_PARQUET_COLS)
    if bool(fb_kwargs.get("use_expanded_meta", False)):
        base_cols.extend(EXPANDED_META_PARQUET_COLS)

    extra_weather_cols: list[str] = []
    if bool(fb_kwargs.get("use_physical_weather", False)):
        extra_weather_cols.extend(PHYSICAL_WEATHER_COLS)
    if bool(fb_kwargs.get("use_rolling_weather", False)):
        extra_weather_cols.extend(ROLLING_WEATHER_COLS)
    return base_cols, extra_weather_cols


def _make_meter_loader(
    meter_parquets: Mapping[int, Path],
    fb_kwargs: Mapping[str, Any],
    weather_features_path: Path | None,
    *,
    exp_id: str,
    soft_rss_gib: float,
    hard_rss_gib: float,
):
    """Build per-meter Parquet loader reading ONLY needed columns + m:1 weather merge."""
    base_cols, extra_weather_cols = _needed_columns_for_experiment(fb_kwargs)
    if extra_weather_cols and weather_features_path is None:
        raise RuntimeError(
            f"Experiment {exp_id} requires weather features {extra_weather_cols}, "
            "but weather_features_path was not prepared."
        )

    def _load_meter(meter: int) -> pd.DataFrame:
        p = meter_parquets[meter]
        if not p.exists():
            raise FileNotFoundError(
                f"Cached meter parquet missing: {p}. Run `scripts.prepare` first."
            )
        import pyarrow.parquet as pq

        avail_cols = set(pq.read_schema(p).names)
        read_cols = [c for c in base_cols if c in avail_cols]
        missing_core = [c for c in BASE_REQUIRED_PARQUET_COLS if c not in avail_cols]
        if missing_core:
            raise ValueError(f"Cached parquet {p} missing core column(s): {missing_core}.")

        mdf = pd.read_parquet(p, columns=read_cols, engine="pyarrow")
        n_before = len(mdf)
        if n_before == 0 or not extra_weather_cols:
            return mdf

        # Drop any pre-existing derived columns to avoid _x/_y suffixes
        overlap = [c for c in extra_weather_cols if c in mdf.columns]
        if overlap:
            mdf = mdf.drop(columns=overlap)

        first_bldg = mdf["building_id"].iloc[0]
        last_bldg = mdf["building_id"].iloc[-1]
        first_ts = mdf["timestamp"].iloc[0]
        last_ts = mdf["timestamp"].iloc[-1]
        ts_min = mdf["timestamp"].min()
        ts_max = mdf["timestamp"].max()

        assert weather_features_path is not None
        wf_cols = ["site_id", "timestamp", *extra_weather_cols]
        wf_sub = pd.read_parquet(weather_features_path, columns=wf_cols, engine="pyarrow")
        # Full 2016-2018 rolling windows are already materialized in weather_features.parquet;
        # slicing the lookup table to [ts_min, ts_max] cuts right-hand RAM ~3x with 0 value change.
        wf_sub = wf_sub[
            (wf_sub["timestamp"] >= ts_min) & (wf_sub["timestamp"] <= ts_max)
        ].copy()
        if wf_sub["site_id"].dtype != mdf["site_id"].dtype:
            wf_sub["site_id"] = wf_sub["site_id"].astype(mdf["site_id"].dtype)
        if wf_sub["timestamp"].dtype != mdf["timestamp"].dtype:
            wf_sub["timestamp"] = pd.to_datetime(wf_sub["timestamp"]).dt.as_unit("ns")

        merged = mdf.merge(
            wf_sub,
            on=["site_id", "timestamp"],
            how="left",
            sort=False,
            validate="m:1",
        )
        del mdf, wf_sub

        if len(merged) != n_before:
            raise RuntimeError(
                f"Weather merge altered row count for {exp_id} meter={meter}: "
                f"{len(merged)} != {n_before}."
            )
        if (
            merged["building_id"].iloc[0] != first_bldg
            or merged["building_id"].iloc[-1] != last_bldg
            or merged["timestamp"].iloc[0] != first_ts
            or merged["timestamp"].iloc[-1] != last_ts
        ):
            raise RuntimeError(
                f"Weather merge violated row order preservation for {exp_id} meter={meter}."
            )

        for col in extra_weather_cols:
            if merged[col].dtype != np.float32:
                merged[col] = merged[col].astype(np.float32)

        release_memory()
        check_memory_budget(
            soft_gib=soft_rss_gib,
            hard_gib=hard_rss_gib,
            context=f"task_C:{exp_id}:m{meter}:after_weather_merge",
        )
        return merged

    return _load_meter


# ---------------------------------------------------------------------------
# Dynamic C07 resolution, final selection & schema export
# ---------------------------------------------------------------------------


def resolve_c07_config(
    details_map: Mapping[str, Mapping[str, Any]],
    *,
    c07_groups_override: list[str] | None = None,
) -> tuple[dict[str, Any], list[str], list[str], str]:
    """Determine `C07` FeatureBuilder kwargs from accepted `C01`..`C06` rows or override."""
    if c07_groups_override is not None:
        chosen = list(c07_groups_override)
        rejected = [e for e in SINGLE_GROUP_EXPS if e not in chosen]
        flags = {GROUP_FLAG_BY_EXP[e]: (e in chosen) for e in SINGLE_GROUP_EXPS}
        label = ",".join(chosen) if chosen else "NONE"
        desc = f"Combined override groups [{label}] vs C00 (explicit --c07-groups)"
        return _full_fb_kwargs(flags), chosen, rejected, desc

    missing = [e for e in SINGLE_GROUP_EXPS if e not in details_map]
    if missing:
        raise ValueError(
            f"Cannot build dynamic C07: missing single-group result(s) {missing} in details CSV. "
            "Run C00..C06 first or pass `--c07-groups C01,C02,...` explicitly."
        )

    pending = [
        e
        for e in SINGLE_GROUP_EXPS
        if str(details_map[e].get("decision", "")).strip().lower() == "pending_ref"
    ]
    if pending:
        raise ValueError(
            f"Cannot build dynamic C07: single-group result(s) {pending} have decision='pending_ref'. "
            "Run C00 first and re-evaluate those experiments."
        )

    accepted = [
        e
        for e in SINGLE_GROUP_EXPS
        if str(details_map[e].get("decision", "")).strip().lower() == "accept"
    ]
    rejected = [e for e in SINGLE_GROUP_EXPS if e not in accepted]
    flags = {GROUP_FLAG_BY_EXP[e]: (e in accepted) for e in SINGLE_GROUP_EXPS}
    label = ",".join(accepted) if accepted else "NONE(C00_equiv)"
    desc = f"Combined accepted groups [{label}] vs C00 (dynamic DEC-004 selection)"
    return _full_fb_kwargs(flags), accepted, rejected, desc


def _find_best_accepted_single(
    details_map: Mapping[str, Mapping[str, Any]],
) -> tuple[str | None, float | None, dict[str, float | None] | None]:
    best_id: str | None = None
    best_rmsle: float | None = None
    best_meters: dict[str, float | None] | None = None
    for eid in SINGLE_GROUP_EXPS:
        row = details_map.get(eid)
        if not row:
            continue
        if str(row.get("decision", "")).strip().lower() != "accept":
            continue
        r = _safe_float_or_none(row.get("rmsle"))
        if r is None:
            continue
        if best_rmsle is None or r < best_rmsle:
            best_id = eid
            best_rmsle = r
            best_meters = _extract_meter_scores(row)
    return best_id, best_rmsle, best_meters


def _recover_exp_fb_kwargs(
    exp_id: str,
    details_map: Mapping[str, Mapping[str, Any]],
    in_memory_kwargs: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if in_memory_kwargs and exp_id in in_memory_kwargs:
        return dict(in_memory_kwargs[exp_id])
    row = details_map.get(exp_id)
    if row:
        raw_json = row.get("feature_builder_kwargs_json")
        if isinstance(raw_json, str) and raw_json.strip():
            parsed = json.loads(raw_json)
            if isinstance(parsed, dict):
                return parsed
    if exp_id in EXPERIMENT_CONFIGS:
        return _full_fb_kwargs(EXPERIMENT_CONFIGS[exp_id])
    raise ValueError(f"Cannot recover FeatureBuilder kwargs for {exp_id!r}.")


def select_final_feature_config(
    details_map: Mapping[str, Mapping[str, Any]],
    *,
    profile: str,
    code_version: str,
    dataset_fp: str,
    sig_tol: float = 0.0005,
    in_memory_kwargs: Mapping[str, dict[str, Any]] | None = None,
    c07_override_applied: bool = False,
) -> dict[str, Any]:
    """Select final feature configuration cleanly adhering to `DEC-004`."""
    accepted_groups = [
        e
        for e in SINGLE_GROUP_EXPS
        if e in details_map
        and str(details_map[e].get("decision", "")).strip().lower() == "accept"
    ]
    rejected_groups = [
        e
        for e in SINGLE_GROUP_EXPS
        if e in details_map
        and str(details_map[e].get("decision", "")).strip().lower() == "reject"
    ]
    pending_groups = [
        e
        for e in SINGLE_GROUP_EXPS
        if e not in accepted_groups and e not in rejected_groups
    ]

    best_single_id, best_single_rmsle, best_single_meters = _find_best_accepted_single(
        details_map
    )
    c07_row = details_map.get("C07")
    c07_vs_best: dict[str, Any] | None = None
    c07_groups_used: list[str] | None = None

    if c07_row is not None:
        c07_kwargs = _recover_exp_fb_kwargs("C07", details_map, in_memory_kwargs)
        c07_groups_used = _active_groups_from_kwargs(c07_kwargs)
        c07_rmsle = _safe_float_or_none(c07_row.get("rmsle"))
        c07_meters = _extract_meter_scores(c07_row)
        c07_dec_vs_c00 = str(c07_row.get("decision", "")).strip().lower()
        if best_single_id is not None and best_single_rmsle is not None:
            cmp_res = evaluate_decision(
                c07_rmsle,
                best_single_rmsle,
                c07_meters,
                best_single_meters,
                sig_tol=sig_tol,
                is_baseline=False,
            )
            c07_vs_best = {
                "best_single_exp_id": best_single_id,
                "best_single_rmsle": best_single_rmsle,
                "c07_rmsle": c07_rmsle,
                "delta_vs_best_single": _safe_float_or_none(cmp_res["delta_vs_ref"]),
                "meters_not_worse": int(cmp_res["meters_not_worse"]),
                "meters_compared": int(cmp_res["meters_compared"]),
                "significant_0005": cmp_res["significant_0005"],
                "decision": cmp_res["decision"],
            }
        else:
            c07_vs_best = {
                "best_single_exp_id": None,
                "best_single_rmsle": None,
                "c07_rmsle": c07_rmsle,
                "delta_vs_best_single": None,
                "meters_not_worse": None,
                "meters_compared": None,
                "significant_0005": None,
                "decision": "no_accepted_single",
            }
    else:
        c07_dec_vs_c00 = ""

    # Selection decision (transparent, strict DEC-004):
    if c07_row is not None and c07_dec_vs_c00 == "accept":
        if best_single_id is None:
            selected_exp_id = "C07"
            reason = "C07 accepted vs C00 (no accepted single group present)."
        elif c07_groups_used == [best_single_id]:
            selected_exp_id = "C07"
            reason = (
                f"C07 contains the sole accepted group [{best_single_id}] and is accepted vs C00."
            )
        elif c07_vs_best is not None and c07_vs_best["decision"] == "accept":
            selected_exp_id = "C07"
            reason = (
                f"C07 accepted vs C00 AND accepted vs best single group {best_single_id} "
                f"(delta={c07_vs_best['delta_vs_best_single']:+.6f}, "
                f"{c07_vs_best['meters_not_worse']}/{c07_vs_best['meters_compared']} meters <=0)."
            )
        else:
            selected_exp_id = best_single_id
            d_txt = (
                f"{c07_vs_best['delta_vs_best_single']:+.6f}"
                if c07_vs_best and c07_vs_best["delta_vs_best_single"] is not None
                else "null"
            )
            nw_txt = (
                f"{c07_vs_best['meters_not_worse']}/{c07_vs_best['meters_compared']}"
                if c07_vs_best and c07_vs_best["meters_not_worse"] is not None
                else "0/0"
            )
            reason = (
                f"C07 was NOT accepted over best single group {best_single_id} under DEC-004 "
                f"(delta_vs_best_single={d_txt}, meters_not_worse={nw_txt}); "
                f"recording best accepted config {best_single_id}."
            )
    elif best_single_id is not None:
        selected_exp_id = best_single_id
        if c07_row is not None:
            reason = (
                f"C07 rejected vs C00 (decision={c07_dec_vs_c00}); "
                f"selecting best accepted single group {best_single_id}."
            )
        else:
            reason = f"C07 not yet evaluated; selecting best accepted single group {best_single_id}."
    else:
        selected_exp_id = "C00"
        reason = "No candidate group accepted vs C00 under DEC-004; retaining C00 baseline."

    sel_kwargs = _recover_exp_fb_kwargs(selected_exp_id, details_map, in_memory_kwargs)
    fb_proto = FeatureBuilder(**sel_kwargs)
    sel_row = details_map.get(selected_exp_id, {})
    rmsle_by_meter = {
        str(m): _safe_float_or_none(sel_row.get(f"rmsle_meter{m}")) for m in range(4)
    }

    return {
        "selected_exp_id": selected_exp_id,
        "profile": profile,
        "reference_exp_id": "C00",
        "feature_builder_kwargs": sel_kwargs,
        "accepted_groups": accepted_groups,
        "rejected_groups": rejected_groups,
        "requires_weather_features": bool(
            sel_kwargs.get("use_physical_weather", False)
            or sel_kwargs.get("use_rolling_weather", False)
        ),
        "feature_count": int(len(fb_proto.feature_names_)),
        "feature_names": list(fb_proto.feature_names_),
        "categorical_cols": list(fb_proto.categorical_cols),
        "rmsle_masked": _safe_float_or_none(sel_row.get("rmsle")),
        "rmsle_all_rows": _safe_float_or_none(sel_row.get("rmsle_all_rows")),
        "rmsle_by_meter": rmsle_by_meter,
        "generated_at_utc": utc_now_iso(),
        "code_version": str(code_version),
        "dataset_fingerprint": str(dataset_fp),
        # Supplementary transparent provenance fields
        "pending_groups": pending_groups,
        "c07_groups_used": c07_groups_used,
        "c07_override_applied": bool(c07_override_applied),
        "c07_vs_best_single": c07_vs_best,
        "selection_reason": reason,
    }


def export_feature_schema(
    schema_json_path: Path,
    *,
    profile: str,
    code_version: str,
    dataset_fp: str | None,
    selected_payload: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write `feature_schema_<profile>.json` covering `C00`..`C07` & selection."""
    configs_schema: dict[str, Any] = {}
    for eid in ALL_TASK_C_EXPS:
        fb = FeatureBuilder.from_experiment(eid)
        configs_schema[eid] = fb.get_schema()

    selected_schema = None
    if selected_payload is not None and "feature_builder_kwargs" in selected_payload:
        fb_sel = FeatureBuilder(**selected_payload["feature_builder_kwargs"])
        selected_schema = {
            "selected_exp_id": selected_payload.get("selected_exp_id"),
            "requires_weather_features": selected_payload.get("requires_weather_features"),
            "schema": fb_sel.get_schema(),
        }

    payload = {
        "profile": profile,
        "generated_at_utc": utc_now_iso(),
        "code_version": str(code_version),
        "dataset_fingerprint": dataset_fp,
        "default_base_temp_c": float(DEFAULT_BASE_TEMP_C),
        "weather_derived_cols": {
            "physical": list(PHYSICAL_WEATHER_COLS),
            "rolling": list(ROLLING_WEATHER_COLS),
            "canonical_missing_flags": list(WEATHER_MISSING_FLAG_COLS),
        },
        "experiment_schemas": configs_schema,
        "selected": selected_schema,
    }
    return atomic_write_json(schema_json_path, payload)


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run_task_c(
    profile_or_path: str | Path,
    *,
    exps: list[str],
    c07_groups: list[str] | None = None,
    resume: bool = False,
    force: bool = False,
    threads: int | None = None,
    meters: Sequence[int] | None = None,
    export_schema: bool = False,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    cfg = load_config(profile_or_path)
    profile = str(cfg["profile"])
    res_cfg = cfg["resources"]
    paths_cfg = cfg["paths"]

    n_threads = (
        int(threads)
        if threads is not None
        else int(res_cfg.get("n_jobs", res_cfg["threads_default"]))
    )
    apply_thread_caps(n_threads)

    cache_dir = (PROJECT_ROOT / paths_cfg["cache_dir"]).resolve()
    raw_dir = (PROJECT_ROOT / paths_cfg["raw_dir"]).resolve()
    results_dir = (PROJECT_ROOT / paths_cfg["results_dir"]).resolve()
    manifests_dir = (PROJECT_ROOT / paths_cfg["manifests_dir"]).resolve()

    default_meters = [int(m) for m in cfg["data"].get("meters", C.METERS)]
    active_meters = sorted({int(m) for m in meters}) if meters is not None else default_meters
    n_estimators = int(cfg["models"].get("basic_n_estimators", 300))
    sig_tol = float(cfg["cv"].get("sig_tol", 0.0005))
    soft_gib = float(res_cfg.get("soft_rss_gib", 6.5))
    hard_gib = float(res_cfg.get("hard_rss_gib", 9.5))
    compression = str(cfg["data"].get("parquet_compression", "snappy"))

    out_paths = _output_paths(results_dir, manifests_dir, profile)
    main_csv = out_paths["main_csv"]
    details_csv = out_paths["details_csv"]
    selected_json = out_paths["selected_json"]
    schema_json = out_paths["schema_json"]

    code_fp = code_fingerprint(
        only_files=list(TASK_C_CODE_FILES),
        extra_files=[PROJECT_ROOT / "scripts" / "task_C.py"],
    )
    cfg_h = config_hash(cfg)

    # Pure schema-export mode (`--exps none --export-schema`) needs no HEAVY lock or cache
    if not exps:
        if export_schema:
            existing_sel = (
                json.loads(selected_json.read_text(encoding="utf-8"))
                if selected_json.exists()
                else None
            )
            data_fp_str = (
                dataset_fingerprint(raw_dir)["combined_sha256"]
                if raw_dir.exists()
                else None
            )
            written = export_feature_schema(
                schema_json,
                profile=profile,
                code_version=code_fp["combined_sha256"],
                dataset_fp=data_fp_str,
                selected_payload=existing_sel,
            )
            if verbose:
                print(f"[task_C:{profile}] Exported feature schema to {_rel_str(written)}.", flush=True)
        elif verbose:
            print(f"[task_C:{profile}] No experiments requested; nothing to run.", flush=True)
        return []

    if not (cache_dir / "manifest.json").exists():
        raise FileNotFoundError(
            f"Prepared cache missing at {cache_dir}. "
            f"Run `python -m scripts.prepare --profile {profile}` first."
        )

    data_fp = dataset_fingerprint(raw_dir)
    meter_parquets = {m: cache_dir / f"train_base_a09_m{m}.parquet" for m in active_meters}
    model_factory = _make_basic_model_factory(n_estimators=n_estimators, n_jobs=n_threads)

    effective_resume = bool(resume) and not bool(force)
    lock_enabled = bool(res_cfg.get("require_heavy_lock", profile in {"standard", "full"}))
    lock_path = PROJECT_ROOT / paths_cfg.get("lock_path", "logs/.heavy_job.lock")

    if verbose:
        print(
            f"[task_C:{profile}] exps={exps} | meters={active_meters} | "
            f"n_estimators={n_estimators} | threads={n_threads} | "
            f"resume={effective_resume} | force={force} | lock={lock_enabled}",
            flush=True,
        )

    summaries: list[dict[str, Any]] = []
    in_memory_kwargs: dict[str, dict[str, Any]] = {}
    wf_path: Path | None = None
    wf_fp: str | None = None

    with heavy_job_lock(
        owner="scripts.task_C",
        task_id=f"task_C_{profile}_{','.join(exps)}",
        lock_path=lock_path,
        enabled=lock_enabled,
    ):
        for exp_id in exps:
            details_map = _load_details_map(details_csv)
            c07_accepted: list[str] | None = None
            c07_rejected: list[str] | None = None

            if exp_id == "C07":
                fb_kwargs, c07_accepted, c07_rejected, desc = resolve_c07_config(
                    details_map, c07_groups_override=c07_groups
                )
            else:
                fb_kwargs = _full_fb_kwargs(EXPERIMENT_CONFIGS[exp_id])
                desc = EXP_DESCRIPTIONS[exp_id]

            in_memory_kwargs[exp_id] = dict(fb_kwargs)
            active_groups = _active_groups_from_kwargs(fb_kwargs)
            needs_weather = bool(
                fb_kwargs["use_physical_weather"] or fb_kwargs["use_rolling_weather"]
            )
            if needs_weather and wf_path is None:
                wf_path, wf_fp = ensure_weather_features_cache(
                    cache_dir,
                    base_temp_c=float(fb_kwargs["base_temp_c"]),
                    compression=compression,
                    force=force,
                    verbose=verbose,
                )

            fb_proto = FeatureBuilder(**fb_kwargs)
            exp_fp = hashlib.sha256(
                json.dumps(
                    {
                        "exp_id": exp_id,
                        "profile": profile,
                        "meters": active_meters,
                        "clean_rule": "B05",
                        "n_estimators": n_estimators,
                        "seed": C.SEED,
                        "feature_builder_kwargs": fb_kwargs,
                        "weather_features_fp": wf_fp if needs_weather else None,
                        "dataset": data_fp["combined_sha256"],
                        "code": code_fp["combined_sha256"],
                        "config": cfg_h,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()

            ckpt_dir = cache_dir / "checkpoints" / "task_C" / exp_id
            if force:
                n_cleared = _clear_experiment_checkpoints(ckpt_dir)
                if verbose and n_cleared > 0:
                    print(
                        f"  [task_C:{profile}] --force cleared {n_cleared} checkpoint file(s) "
                        f"in {_rel_str(ckpt_dir)}",
                        flush=True,
                    )

            if verbose:
                print(
                    f"\n=== [task_C:{profile}] {exp_id}: {desc} "
                    f"(n_features={len(fb_proto.feature_names_)}, groups={active_groups or ['BASE']}, "
                    f"n_estimators={n_estimators}, threads={n_threads}) | {format_memory_info()} ===",
                    flush=True,
                )

            meter_loader = _make_meter_loader(
                meter_parquets,
                fb_kwargs,
                wf_path if needs_weather else None,
                exp_id=exp_id,
                soft_rss_gib=soft_gib,
                hard_rss_gib=hard_gib,
            )

            cv_res = run_cv_extended(
                meter_loader,
                clean_fn=make_clean_mask,
                features_factory=_make_feature_builder_factory(fb_kwargs),
                model_factory=model_factory,
                checkpoint_dir=ckpt_dir,
                resume=effective_resume,
                fingerprint=exp_fp,
                soft_rss_gib=soft_gib,
                hard_rss_gib=hard_gib,
                meter_list=active_meters,
                protocol_tag="reference_cv",
                verbose=verbose,
            )

            scores = cv_res["scores"]
            csum = cv_res["cleaning_summary"]

            # Strict 1-to-1 evaluation vs C00 (DEC-004)
            c00_row = details_map.get("C00")
            ref_rmsle = None if (exp_id == "C00" or not c00_row) else _safe_float_or_none(c00_row.get("rmsle"))
            ref_meters = None if (exp_id == "C00" or not c00_row) else _extract_meter_scores(c00_row)
            dec = evaluate_decision(
                scores["rmsle_masked"],
                ref_rmsle,
                scores["rmsle_by_meter"],
                ref_meters,
                sig_tol=sig_tol,
                is_baseline=(exp_id == "C00"),
            )
            meters_improved = sum(
                1 for d in dec["meter_deltas"].values() if d < 0.0
            )

            # Transparent C07 comparison vs best accepted single group
            best_single_id: str | None = None
            delta_vs_best_single: float | None = None
            decision_vs_best_single: str | None = None
            if exp_id == "C07":
                bs_id, bs_rmsle, bs_meters = _find_best_accepted_single(details_map)
                best_single_id = bs_id
                if bs_id is not None and bs_rmsle is not None:
                    cmp_best = evaluate_decision(
                        scores["rmsle_masked"],
                        bs_rmsle,
                        scores["rmsle_by_meter"],
                        bs_meters,
                        sig_tol=sig_tol,
                        is_baseline=False,
                    )
                    delta_vs_best_single = _safe_float_or_none(cmp_best["delta_vs_ref"])
                    decision_vs_best_single = str(cmp_best["decision"])

            # Optional B05 parity note for C00
            extra_notes = [THREADING_NOTE]
            b05_anchor_delta: float | None = None
            if exp_id == "C00":
                b05_rmsle = _load_b05_anchor_rmsle(out_paths["task_b_details_csv"])
                if b05_rmsle is not None and scores["rmsle_masked"] is not None:
                    b05_anchor_delta = float(scores["rmsle_masked"]) - b05_rmsle
                    extra_notes.append(
                        f"C00 vs task_B B05 anchor delta = {b05_anchor_delta:+.6f} "
                        f"(B05={b05_rmsle:.6f})."
                    )
            if exp_id == "C07":
                extra_notes.append(
                    f"C07 active_groups={active_groups}, "
                    f"override={c07_groups is not None}, "
                    f"best_single={best_single_id}, "
                    f"delta_vs_best_single={delta_vs_best_single}, "
                    f"decision_vs_best_single={decision_vs_best_single}."
                )

            feat_cols = cv_res["feature_cols"] or list(fb_proto.feature_names_)
            cat_cols = cv_res["categorical_cols"] or list(fb_proto.categorical_cols)

            manifest_path = write_manifest(
                exp_id=exp_id,
                phase="Phase 02 - Task C Feature Engineering",
                description=desc,
                reference_id=None if exp_id == "C00" else "C00",
                dataset_fp=data_fp["combined_sha256"],
                code_version=code_fp,
                cfg_hash=cfg_h,
                feature_schema={
                    "builder": "FeatureBuilder",
                    "feature_count": int(len(feat_cols)),
                    "columns": feat_cols,
                    "categorical_cols": cat_cols,
                    "schema": fb_proto.get_schema(),
                },
                seed=C.SEED,
                threads=n_threads,
                folds=list(range(C.N_FOLDS)),
                meters=active_meters,
                rows={**scores["rows"], "cleaning_summary": csum},
                profile=profile,
                status="PASS",
                rmsle_masked=scores["rmsle_masked"],
                rmsle_all_rows=scores["rmsle_all_rows"],
                rmsle_by_meter=scores["rmsle_by_meter"],
                rmsle_by_fold=scores["rmsle_by_fold"],
                pooled_oof_rmsle=scores["pooled_oof_rmsle"],
                delta_vs_ref=dec["delta_vs_ref"],
                runtime_sec=cv_res["runtime_sec"],
                peak_ram_gib=cv_res["peak_ram_gib"],
                params={
                    "clean_rule": "B05",
                    "model_wrapper": "ThreadCappedBasicModel",
                    "n_estimators": n_estimators,
                    "learning_rate": 0.05,
                    "num_leaves": 63,
                    "feature_builder_kwargs": fb_kwargs,
                    "active_groups": active_groups,
                    "requires_weather_features": needs_weather,
                    "weather_features_fp": wf_fp if needs_weather else None,
                    "meters_improved": meters_improved,
                    "meters_not_worse": dec["meters_not_worse"],
                    "meters_compared": dec["meters_compared"],
                    "meter_deltas_vs_c00": dec["meter_deltas"],
                    "significant_0005": dec["significant_0005"],
                    "c00_minus_b05_delta": b05_anchor_delta,
                    "c07_accepted_groups": c07_accepted,
                    "c07_rejected_groups": c07_rejected,
                    "c07_override_applied": bool(c07_groups is not None) if exp_id == "C07" else None,
                    "best_single_exp_id": best_single_id,
                    "delta_vs_best_single": delta_vs_best_single,
                    "decision_vs_best_single": decision_vs_best_single,
                },
                decision=dec["decision"],
                artifact_paths={
                    "ablation_csv": _rel_str(main_csv),
                    "details_csv": _rel_str(details_csv),
                    "selected_features_json": _rel_str(selected_json),
                    "feature_schema_json": _rel_str(schema_json),
                    "weather_features_parquet": _rel_str(wf_path) if (needs_weather and wf_path) else None,
                    "checkpoint_dir": _rel_str(ckpt_dir),
                },
                protocol_tag="reference_cv",
                notes=" ".join(extra_notes),
                manifest_dir=manifests_dir,
            )

            rmsle_m = _safe_float_or_none(scores["rmsle_masked"])
            rmsle_a = _safe_float_or_none(scores["rmsle_all_rows"])
            delta_val = _safe_float_or_none(dec["delta_vs_ref"])

            contract_row = {
                "exp_id": exp_id,
                "description": desc,
                "rmsle": round(rmsle_m, 6) if rmsle_m is not None else float("nan"),
                "rmsle_all_rows": round(rmsle_a, 6) if rmsle_a is not None else float("nan"),
                "delta_vs_base": round(delta_val, 6) if delta_val is not None else float("nan"),
                "decision": dec["decision"],
                "runtime_min": round(float(cv_res["runtime_min"]), 3),
            }
            details_row = {
                "exp_id": exp_id,
                "description": desc,
                "reference_exp_id": "" if exp_id == "C00" else "C00",
                "active_groups": ",".join(active_groups) if active_groups else "BASE",
                "feature_count": int(len(feat_cols)),
                "rmsle": contract_row["rmsle"],
                "rmsle_all_rows": contract_row["rmsle_all_rows"],
                "pooled_oof_rmsle": _safe_float_or_none(scores["pooled_oof_rmsle"]),
                "rmsle_meter0": scores["rmsle_by_meter"].get("0"),
                "rmsle_meter1": scores["rmsle_by_meter"].get("1"),
                "rmsle_meter2": scores["rmsle_by_meter"].get("2"),
                "rmsle_meter3": scores["rmsle_by_meter"].get("3"),
                "rmsle_fold0": scores["rmsle_by_fold"].get("0"),
                "rmsle_fold1": scores["rmsle_by_fold"].get("1"),
                "rmsle_fold2": scores["rmsle_by_fold"].get("2"),
                "rmsle_fold3": scores["rmsle_by_fold"].get("3"),
                "delta_vs_base": contract_row["delta_vs_base"],
                "meters_improved": int(meters_improved),
                "meters_not_worse": int(dec["meters_not_worse"]),
                "meters_compared": int(dec["meters_compared"]),
                "significant_0005": dec["significant_0005"],
                "decision": dec["decision"],
                "best_single_exp_id": best_single_id,
                "delta_vs_best_single": (
                    round(delta_vs_best_single, 6) if delta_vs_best_single is not None else float("nan")
                ),
                "decision_vs_best_single": decision_vs_best_single,
                "removed_pct_all": csum["removed_pct_all"],
                "removed_pct_meter0": csum.get("removed_pct_meter0"),
                "removed_pct_meter1": csum.get("removed_pct_meter1"),
                "removed_pct_meter2": csum.get("removed_pct_meter2"),
                "removed_pct_meter3": csum.get("removed_pct_meter3"),
                "runtime_sec": round(float(cv_res["runtime_sec"]), 3),
                "runtime_min": contract_row["runtime_min"],
                "peak_ram_gib": cv_res["peak_ram_gib"],
                "profile": profile,
                "protocol_tag": "reference_cv",
                "feature_builder_kwargs_json": json.dumps(
                    fb_kwargs, sort_keys=True, separators=(",", ":")
                ),
                "manifest_path": _rel_str(manifest_path),
            }
            upsert_ablation_row(
                main_csv,
                contract_row,
                details_csv_path=details_csv,
                details_dict=details_row,
                details_columns=DETAILS_COLUMNS,
            )

            if verbose:
                d_str = f"{delta_val:+.6f}" if delta_val is not None else "null"
                r_str = f"{rmsle_m:.6f}" if rmsle_m is not None else "null"
                a_str = f"{rmsle_a:.6f}" if rmsle_a is not None else "null"
                extra = ""
                if exp_id == "C07" and best_single_id is not None and delta_vs_best_single is not None:
                    extra = (
                        f" | vs_best_single({best_single_id})="
                        f"{delta_vs_best_single:+.6f} [{decision_vs_best_single}]"
                    )
                if b05_anchor_delta is not None:
                    extra += f" | C00-B05={b05_anchor_delta:+.6f}"
                print(
                    f"  => {exp_id} [{profile}] feats={len(feat_cols)} rmsle={r_str} "
                    f"(all={a_str}) delta={d_str} decision={dec['decision']} "
                    f"(improved={meters_improved}, <=0={dec['meters_not_worse']}/{dec['meters_compared']}, "
                    f"sig_0005={dec['significant_0005']}) peak_ram={cv_res['peak_ram_gib']:.3f} GiB"
                    f"{extra}",
                    flush=True,
                )

            summaries.append(details_row)
            del cv_res
            release_memory()

        # Refresh canonical selected_features JSON + feature schema manifest
        final_details = _load_details_map(details_csv)
        selected_payload = select_final_feature_config(
            final_details,
            profile=profile,
            code_version=code_fp["combined_sha256"],
            dataset_fp=data_fp["combined_sha256"],
            sig_tol=sig_tol,
            in_memory_kwargs=in_memory_kwargs,
            c07_override_applied=(c07_groups is not None and "C07" in exps),
        )
        atomic_write_json(selected_json, selected_payload)
        export_feature_schema(
            schema_json,
            profile=profile,
            code_version=code_fp["combined_sha256"],
            dataset_fp=data_fp["combined_sha256"],
            selected_payload=selected_payload,
        )
        if verbose:
            print(
                f"\n[task_C:{profile}] Selected features -> {selected_payload['selected_exp_id']} "
                f"({selected_payload['feature_count']} cols, "
                f"accepted={selected_payload['accepted_groups']}, "
                f"rejected={selected_payload['rejected_groups']}, "
                f"requires_weather_features={selected_payload['requires_weather_features']}) "
                f"| reason: {selected_payload['selection_reason']}\n"
                f"  wrote {_rel_str(selected_json)} & {_rel_str(schema_json)}",
                flush=True,
            )

    return summaries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Controlled Task C single-factor feature ablation runner "
            "(A09 + B05 + FeatureBuilder C00..C07 + thread-capped BasicModel)."
        )
    )
    parser.add_argument(
        "--profile",
        default="smoke",
        help="Profile name in {smoke,standard,full} or path to a profile YAML config.",
    )
    parser.add_argument(
        "--exps",
        default="C00,C01,C02,C03,C04,C05,C06,C07",
        help=(
            "Comma-separated experiment IDs from C00..C07, 'all', or 'none' "
            "(use 'none' with --export-schema for pure schema export)."
        ),
    )
    parser.add_argument(
        "--c07-groups",
        default=None,
        help=(
            "Optional comma-separated group IDs (subset of C01..C06, 'all', or 'none') "
            "to override dynamic accepted-group assembly for C07."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from valid fingerprint-matched per-(exp,meter,fold) checkpoints.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild weather_features.parquet and clear/rerun requested checkpoints (overrides --resume).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override OpenMP/LightGBM thread count (defaults to config resources.n_jobs, e.g. 6 on full).",
    )
    parser.add_argument(
        "--meters",
        default=None,
        help="Optional comma-separated meter subset in {0,1,2,3} (defaults to config data.meters).",
    )
    parser.add_argument(
        "--export-schema",
        action="store_true",
        help="Export artifacts/manifests/feature_schema_<profile>.json (works standalone with --exps none).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce stdout logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    exp_list = _parse_exp_list(args.exps)
    c07_override = _parse_c07_groups(args.c07_groups)
    meters_list = _parse_meters(args.meters, C.METERS) if args.meters is not None else None
    run_task_c(
        args.profile,
        exps=exp_list,
        c07_groups=c07_override,
        resume=args.resume,
        force=args.force,
        threads=args.threads,
        meters=meters_list,
        export_schema=args.export_schema,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
