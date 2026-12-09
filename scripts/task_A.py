"""Task A controlled reproduction & ablation runner (low-RAM per-meter CV).

Usage:
    python -m scripts.task_A --profile smoke --exps A00,A09
    python -m scripts.task_A --profile full --exps A00,A09 --resume
    python -m scripts.task_A --profile full --exps all --resume

Writes:
    - full profile:    results/ablation_A.csv + results/ablation_A_details.csv
    - other profiles:  results/ablation_A_<profile>.csv + results/ablation_A_<profile>_details.csv
    - manifests:       artifacts/manifests/<exp_id>_<profile>.json
Never modifies `results/historical/` or `task_A/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src import config as C
from src.common import BasicFeatures, build_base
from src.data import _canonicalize_timestamp_ns, prepare_building, prepare_weather
from src.evaluation import evaluate_decision, run_cv_extended, upsert_ablation_row
from src.utils import (
    PROJECT_ROOT,
    apply_thread_caps,
    code_fingerprint,
    config_hash,
    dataset_fingerprint,
    format_memory_info,
    heavy_job_lock,
    load_config,
    release_memory,
    write_manifest,
)

# Exact historical Task A experiment matrix (from task_A/scripts/task_A.py)
EXPERIMENTS: dict[str, dict[str, Any]] = {
    "A00": {
        "description": "Baseline: raw data + AFeatures + BasicModel",
        "weather_kwargs": None,
        "building_kwargs": None,
    },
    "A01": {
        "description": "Weather: timezone alignment only (offset = 14 - peak_utc)",
        "weather_kwargs": dict(
            align_tz=True, build_grid=True, interpolate=False, add_missing_flags=False, verbose=False
        ),
        "building_kwargs": None,
    },
    "A02": {
        "description": "Weather: full hourly grid + per-site interpolation only (no tz align)",
        "weather_kwargs": dict(
            align_tz=False, build_grid=True, interpolate=True, add_missing_flags=False, verbose=False
        ),
        "building_kwargs": None,
    },
    "A03": {
        "description": "Weather: add *_missing flags (>=5% missing) only (no tz align, no interp)",
        "weather_kwargs": dict(
            align_tz=False, build_grid=True, interpolate=False, add_missing_flags=True, verbose=False
        ),
        "building_kwargs": None,
    },
    "A04": {
        "description": "Building: year_built/floor_count unknown_group categories only",
        "weather_kwargs": None,
        "building_kwargs": dict(strategy="unknown_group", add_missing_flags=False),
    },
    "A05": {
        "description": "Building: year_built/floor_count KNNImputer only",
        "weather_kwargs": None,
        "building_kwargs": dict(strategy="knn", add_missing_flags=False),
    },
    "A06": {
        "description": "Building: year_built/floor_count IterativeImputer (MICE) only",
        "weather_kwargs": None,
        "building_kwargs": dict(strategy="iterative", add_missing_flags=False),
    },
    "A07": {
        "description": "Combined: timezone align + hourly grid + interpolation (no missing flags)",
        "weather_kwargs": dict(
            align_tz=True, build_grid=True, interpolate=True, add_missing_flags=False, verbose=False
        ),
        "building_kwargs": dict(strategy="keep_nan", add_missing_flags=False),
    },
    "A08": {
        "description": "Combined: timezone align + hourly grid + interpolation + *_missing flags",
        "weather_kwargs": dict(
            align_tz=True, build_grid=True, interpolate=True, add_missing_flags=True, verbose=False
        ),
        "building_kwargs": dict(strategy="keep_nan", add_missing_flags=False),
    },
    "A09": {
        "description": "Final combo: A08 weather + building IterativeImputer (MICE)",
        "weather_kwargs": dict(
            align_tz=True, build_grid=True, interpolate=True, add_missing_flags=True, verbose=False
        ),
        "building_kwargs": dict(strategy="iterative", add_missing_flags=False),
    },
}

DETAILS_COLUMNS = [
    "exp_id",
    "description",
    "profile",
    "protocol_tag",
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
    "meters_not_worse",
    "significant_0005",
    "decision",
    "n_features",
    "runtime_min",
    "peak_ram_gib",
    "manifest_path",
]


class AFeatures(BasicFeatures):
    """Exact Task A feature builder matching historical `task_A/scripts/task_A.py`."""

    EXTRA_BUILDING_COLS = ["year_built", "floor_count"]
    EXTRA_WEATHER_COLS = [
        "cloud_coverage",
        "precip_depth_1_hr",
        "sea_level_pressure",
        "wind_direction",
        "wind_speed",
    ]

    def __init__(self) -> None:
        self.categorical_cols = list(BasicFeatures.categorical_cols)
        self._extra_cat_cols: list[str] = []

    def fit(self, df: pd.DataFrame) -> "AFeatures":
        super().fit(df)
        self._extra_cat_cols = sorted(c for c in df.columns if c.endswith("_group"))
        self.categorical_cols = list(BasicFeatures.categorical_cols) + self._extra_cat_cols
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = super().transform(df)
        X["building_id"] = X["building_id"].astype("int16")
        X["square_feet"] = X["square_feet"].astype("int32")
        X["hour"] = X["hour"].astype("int8")
        X["dayofweek"] = X["dayofweek"].astype("int8")

        for col in self.EXTRA_BUILDING_COLS + self.EXTRA_WEATHER_COLS:
            if col in df.columns:
                X[col] = df[col].astype("float32")

        for col in sorted(c for c in df.columns if c.endswith("_missing")):
            X[col] = df[col].astype("int8")

        for col in self._extra_cat_cols:
            if col in df.columns:
                X[col] = df[col].astype("int16")
        return X


def _make_basic_model_factory(n_estimators: int, n_jobs: int):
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


def _parse_exp_list(raw_exps: str) -> list[str]:
    if raw_exps.strip().lower() == "all":
        return list(EXPERIMENTS.keys())
    items = [tok.strip() for tok in raw_exps.replace(" ", ",").split(",") if tok.strip()]
    unknown = [e for e in items if e not in EXPERIMENTS]
    if unknown:
        raise ValueError(f"Unknown Task A exp_id(s): {unknown}. Valid: {list(EXPERIMENTS)}")
    return items


def _output_paths(results_dir: Path, profile: str) -> tuple[Path, Path]:
    if profile == "full":
        return results_dir / "ablation_A.csv", results_dir / "ablation_A_details.csv"
    return (
        results_dir / f"ablation_A_{profile}.csv",
        results_dir / f"ablation_A_{profile}_details.csv",
    )


def _load_a00_reference(details_path: Path) -> tuple[float, dict[str, float]] | tuple[None, None]:
    if not details_path.exists() or details_path.stat().st_size == 0:
        return None, None
    df = pd.read_csv(details_path)
    sub = df[df["exp_id"].astype(str) == "A00"]
    if sub.empty:
        return None, None
    row = sub.iloc[0]
    m_scores = {
        str(m): float(row[f"rmsle_meter{m}"])
        for m in range(4)
        if f"rmsle_meter{m}" in row and pd.notna(row[f"rmsle_meter{m}"])
    }
    return float(row["rmsle"]), m_scores


def run_task_a(
    profile_or_path: str | Path,
    *,
    exps: list[str],
    resume: bool = False,
    threads: int | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    cfg = load_config(profile_or_path)
    profile = str(cfg["profile"])
    res_cfg = cfg["resources"]
    paths_cfg = cfg["paths"]

    n_threads = int(threads) if threads is not None else int(res_cfg.get("n_jobs", res_cfg["threads_default"]))
    apply_thread_caps(n_threads)

    cache_dir = (PROJECT_ROOT / paths_cfg["cache_dir"]).resolve()
    raw_dir = (PROJECT_ROOT / paths_cfg["raw_dir"]).resolve()
    results_dir = (PROJECT_ROOT / paths_cfg["results_dir"]).resolve()
    manifests_dir = (PROJECT_ROOT / paths_cfg["manifests_dir"]).resolve()
    meters = [int(m) for m in cfg["data"].get("meters", C.METERS)]
    n_estimators = int(cfg["models"].get("basic_n_estimators", 300))
    sig_tol = float(cfg["cv"].get("sig_tol", 0.0005))
    soft_gib = float(res_cfg.get("soft_rss_gib", 6.5))
    hard_gib = float(res_cfg.get("hard_rss_gib", 9.5))

    main_csv, details_csv = _output_paths(results_dir, profile)

    # Ensure cache exists
    if not (cache_dir / "manifest.json").exists():
        raise FileNotFoundError(
            f"Prepared cache missing at {cache_dir}. Run `python -m scripts.prepare --profile {profile}` first."
        )

    data_fp = dataset_fingerprint(raw_dir)
    code_fp = code_fingerprint(
        only_files=["config.py", "common.py", "data.py", "evaluation.py", "utils.py"],
        extra_files=[PROJECT_ROOT / "scripts" / "task_A.py"],
    )
    cfg_h = config_hash(cfg)

    lock_enabled = bool(res_cfg.get("require_heavy_lock", profile in {"standard", "full"}))
    lock_path = PROJECT_ROOT / paths_cfg.get("lock_path", "logs/.heavy_job.lock")

    summaries: list[dict[str, Any]] = []
    with heavy_job_lock(
        owner="scripts.task_A",
        task_id=f"task_A_{profile}_{','.join(exps)}",
        lock_path=lock_path,
        enabled=lock_enabled,
    ):
        weather_raw = pd.read_parquet(cache_dir / "weather_raw.parquet")
        building_raw = pd.read_parquet(cache_dir / "building_raw.parquet")
        weather_raw["timestamp"] = _canonicalize_timestamp_ns(weather_raw["timestamp"])
        weather_raw["site_id"] = weather_raw["site_id"].astype("int8")
        building_raw["building_id"] = building_raw["building_id"].astype("int16")
        building_raw["site_id"] = building_raw["site_id"].astype("int8")
        building_raw["square_feet"] = building_raw["square_feet"].astype("int32")

        model_factory = _make_basic_model_factory(n_estimators=n_estimators, n_jobs=n_threads)

        for exp_id in exps:
            spec = EXPERIMENTS[exp_id]
            desc = spec["description"]
            w_kw = spec["weather_kwargs"]
            b_kw = spec["building_kwargs"]

            exp_fp = hashlib.sha256(
                json.dumps(
                    {
                        "exp_id": exp_id,
                        "profile": profile,
                        "weather_kwargs": w_kw,
                        "building_kwargs": b_kw,
                        "n_estimators": n_estimators,
                        "seed": C.SEED,
                        "dataset": data_fp["combined_sha256"],
                        "code": code_fp["combined_sha256"],
                        "config": cfg_h,
                    },
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()

            if verbose:
                print(
                    f"\n=== [task_A:{profile}] {exp_id}: {desc} "
                    f"(n_estimators={n_estimators}, threads={n_threads}) | {format_memory_info()} ===",
                    flush=True,
                )

            if exp_id == "A09":
                # Fast path: use cached A09 per-meter Parquets directly
                loader: Any = {m: cache_dir / f"train_base_a09_m{m}.parquet" for m in meters}
                w_use = None
                b_use = None
            else:
                w_full = weather_raw if w_kw is None else prepare_weather(weather_raw, **w_kw)
                w_use = w_full[w_full["timestamp"] <= pd.Timestamp("2016-12-31 23:00:00")].copy()
                w_use["site_id"] = w_use["site_id"].astype("int8")
                b_use = building_raw if b_kw is None else prepare_building(building_raw, **b_kw)
                b_use["building_id"] = b_use["building_id"].astype("int16")
                b_use["site_id"] = b_use["site_id"].astype("int8")
                b_use["square_feet"] = b_use["square_feet"].astype("int32")
                if w_kw is not None:
                    del w_full

                def _make_loader(b_tbl: pd.DataFrame, w_tbl: pd.DataFrame):
                    def _load(m: int) -> pd.DataFrame:
                        keys = pd.read_parquet(
                            cache_dir / f"train_base_a09_m{m}.parquet",
                            columns=["building_id", "meter", "timestamp", "meter_reading"],
                        )
                        keys["timestamp"] = _canonicalize_timestamp_ns(keys["timestamp"])
                        out = build_base(keys, b_tbl, w_tbl)
                        out["building_id"] = out["building_id"].astype("int16")
                        out["meter"] = out["meter"].astype("int8")
                        out["site_id"] = out["site_id"].astype("int8")
                        out["square_feet"] = out["square_feet"].astype("int32")
                        return out

                    return _load

                loader = _make_loader(b_use, w_use)

            ckpt_dir = cache_dir / "checkpoints" / "task_A" / exp_id
            cv_res = run_cv_extended(
                loader,
                clean_fn=None,
                features_factory=AFeatures,
                model_factory=model_factory,
                checkpoint_dir=ckpt_dir,
                resume=resume,
                fingerprint=exp_fp,
                soft_rss_gib=soft_gib,
                hard_rss_gib=hard_gib,
                meter_list=meters,
                protocol_tag="reference_cv",
                verbose=verbose,
            )

            scores = cv_res["scores"]
            ref_rmsle, ref_meters = (None, None) if exp_id == "A00" else _load_a00_reference(details_csv)
            dec = evaluate_decision(
                scores["rmsle_masked"],
                ref_rmsle,
                scores["rmsle_by_meter"],
                ref_meters,
                sig_tol=sig_tol,
                is_baseline=(exp_id == "A00"),
            )

            manifest_path = write_manifest(
                exp_id=exp_id,
                phase="Phase 01 - Task A Integration",
                description=desc,
                reference_id=None if exp_id == "A00" else "A00",
                dataset_fp=data_fp["combined_sha256"],
                code_version=code_fp,
                cfg_hash=cfg_h,
                feature_schema={
                    "builder": "AFeatures",
                    "columns": cv_res["feature_cols"],
                    "categorical_cols": cv_res["categorical_cols"],
                },
                seed=C.SEED,
                threads=n_threads,
                folds=list(range(C.N_FOLDS)),
                meters=meters,
                rows=scores["rows"],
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
                    "weather_kwargs": w_kw,
                    "building_kwargs": b_kw,
                    "n_estimators": n_estimators,
                    "learning_rate": 0.05,
                    "num_leaves": 63,
                    "significant_0005": dec["significant_0005"],
                    "meters_not_worse": dec["meters_not_worse"],
                },
                decision=dec["decision"],
                artifact_paths={
                    "ablation_csv": str(main_csv.relative_to(PROJECT_ROOT)),
                    "details_csv": str(details_csv.relative_to(PROJECT_ROOT)),
                    "checkpoint_dir": str(ckpt_dir.relative_to(PROJECT_ROOT)),
                },
                protocol_tag="reference_cv",
                notes="Controlled reproduction using AFeatures (14-18 cols). Do not add Task A delta directly to Task B (which uses 7-col BasicFeatures).",
                manifest_dir=manifests_dir,
            )

            delta_val = dec["delta_vs_ref"]
            contract_row = {
                "exp_id": exp_id,
                "description": desc,
                "rmsle": round(float(scores["rmsle_masked"]), 6),
                "rmsle_all_rows": round(float(scores["rmsle_all_rows"]), 6),
                "delta_vs_base": round(float(delta_val), 6) if delta_val is not None else float("nan"),
                "decision": dec["decision"],
                "runtime_min": round(float(cv_res["runtime_min"]), 3),
            }
            details_row = {
                "exp_id": exp_id,
                "description": desc,
                "profile": profile,
                "protocol_tag": "reference_cv",
                "rmsle": contract_row["rmsle"],
                "rmsle_all_rows": contract_row["rmsle_all_rows"],
                "pooled_oof_rmsle": contract_row["rmsle"],
                "rmsle_meter0": scores["rmsle_by_meter"].get("0"),
                "rmsle_meter1": scores["rmsle_by_meter"].get("1"),
                "rmsle_meter2": scores["rmsle_by_meter"].get("2"),
                "rmsle_meter3": scores["rmsle_by_meter"].get("3"),
                "rmsle_fold0": scores["rmsle_by_fold"].get("0"),
                "rmsle_fold1": scores["rmsle_by_fold"].get("1"),
                "rmsle_fold2": scores["rmsle_by_fold"].get("2"),
                "rmsle_fold3": scores["rmsle_by_fold"].get("3"),
                "delta_vs_base": contract_row["delta_vs_base"],
                "meters_not_worse": dec["meters_not_worse"],
                "significant_0005": dec["significant_0005"],
                "decision": dec["decision"],
                "n_features": len(cv_res["feature_cols"]),
                "runtime_min": contract_row["runtime_min"],
                "peak_ram_gib": cv_res["peak_ram_gib"],
                "manifest_path": str(manifest_path.relative_to(PROJECT_ROOT)),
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
                print(
                    f"  => {exp_id} [{profile}] rmsle={contract_row['rmsle']:.6f} "
                    f"(all={contract_row['rmsle_all_rows']:.6f}) delta={d_str} "
                    f"decision={dec['decision']} ({dec['meters_not_worse']}/{dec['meters_compared']} meters <=0) "
                    f"time={contract_row['runtime_min']:.2f}m",
                    flush=True,
                )

            summaries.append(details_row)
            del w_use, b_use, loader, cv_res
            release_memory()

    return summaries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Controlled Task A ablation runner.")
    parser.add_argument("--profile", default="smoke", help="Profile name or YAML path.")
    parser.add_argument(
        "--exps",
        default="A00,A09",
        help="Comma-separated experiment IDs (e.g. A00,A09) or 'all'.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from per-(meter,fold) checkpoints.")
    parser.add_argument("--threads", type=int, default=None, help="Override OpenMP/LightGBM thread count.")
    parser.add_argument("--quiet", action="store_true", help="Reduce stdout logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    exp_list = _parse_exp_list(args.exps)
    run_task_a(
        args.profile,
        exps=exp_list,
        resume=args.resume,
        threads=args.threads,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
