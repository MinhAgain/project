"""Task B controlled reproduction & cleaning ablation runner (low-RAM per-meter CV).

Usage:
    python -m scripts.task_B --profile smoke --exps B00,B01,B03a,B05
    python -m scripts.task_B --profile full --exps B00,B01,B03a,B05 --resume
    python -m scripts.task_B --profile full --exps all --resume

Protocol note (`B00` vs `C00`):
    - `B00` = A09 prepared data + NO cleaning + 7-col `BasicFeatures` + `BasicModel` (LightGBM).
    - `B05` = A09 prepared data + B05 cleaning (B01 + B03a) + 7-col `BasicFeatures` + `BasicModel`.
    - Therefore `C00` (Task C starting baseline) is equivalent to **`B05`** (`A09 + B05 + BasicFeatures`),
      NOT `B00` (which has no cleaning) and NOT `A09` (which used 18-col `AFeatures`).

Writes:
    - full profile:    results/ablation_B.csv + results/ablation_B_details.csv
    - other profiles:  results/ablation_B_<profile>.csv + results/ablation_B_<profile>_details.csv
    - manifests:       artifacts/manifests/<exp_id>_<profile>.json
Never modifies `results/historical/` or `task_B/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src import config as C
from src.cleaning import ABLATION_REGISTRY, get_ablation_clean_fn
from src.common import BasicFeatures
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

ALL_TASK_B_EXPS = ["B00"] + list(ABLATION_REGISTRY.keys())

B00_VS_C00_NOTE = (
    "B00=A09+no_clean+BasicFeatures(7 cols); B05=A09+B05(B01+B03a)+BasicFeatures == C00 anchor; "
    "do not confuse B00 with A09 (which used AFeatures 18 cols)."
)

# Superset preserving all 17 historical `ablation_B_details.csv` columns + rich metadata
DETAILS_COLUMNS = [
    "exp_id",
    "description",
    "rmsle",
    "rmsle_all_rows",
    "rmsle_meter0",
    "rmsle_meter1",
    "rmsle_meter2",
    "rmsle_meter3",
    "delta_vs_base",
    "meters_not_worse",
    "removed_pct_all",
    "removed_pct_meter0",
    "removed_pct_meter1",
    "removed_pct_meter2",
    "removed_pct_meter3",
    "decision",
    "runtime_min",
    # Extended provenance columns
    "pooled_oof_rmsle",
    "rmsle_fold0",
    "rmsle_fold1",
    "rmsle_fold2",
    "rmsle_fold3",
    "significant_0005",
    "profile",
    "protocol_tag",
    "peak_ram_gib",
    "b00_vs_c00_relation",
    "manifest_path",
]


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


def get_experiment_config(
    exp_id: str,
) -> tuple[str, Callable[[pd.DataFrame], np.ndarray] | None]:
    if exp_id == "B00":
        return "Baseline: Task A prepared data (A09) + BasicFeatures + BasicModel (no cleaning)", None
    return get_ablation_clean_fn(exp_id)


def _parse_exp_list(raw_exps: str) -> list[str]:
    if raw_exps.strip().lower() == "all":
        return list(ALL_TASK_B_EXPS)
    items = [tok.strip() for tok in raw_exps.replace(" ", ",").split(",") if tok.strip()]
    unknown = [e for e in items if e not in ALL_TASK_B_EXPS]
    if unknown:
        raise ValueError(f"Unknown Task B exp_id(s): {unknown}. Valid: {ALL_TASK_B_EXPS}")
    return items


def _output_paths(results_dir: Path, profile: str) -> tuple[Path, Path]:
    if profile == "full":
        return results_dir / "ablation_B.csv", results_dir / "ablation_B_details.csv"
    return (
        results_dir / f"ablation_B_{profile}.csv",
        results_dir / f"ablation_B_{profile}_details.csv",
    )


def _load_b00_reference(details_path: Path) -> tuple[float, dict[str, float]] | tuple[None, None]:
    if not details_path.exists() or details_path.stat().st_size == 0:
        return None, None
    df = pd.read_csv(details_path)
    sub = df[df["exp_id"].astype(str) == "B00"]
    if sub.empty:
        return None, None
    row = sub.iloc[0]
    m_scores = {
        str(m): float(row[f"rmsle_meter{m}"])
        for m in range(4)
        if f"rmsle_meter{m}" in row and pd.notna(row[f"rmsle_meter{m}"])
    }
    return float(row["rmsle"]), m_scores


def run_task_b(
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

    if not (cache_dir / "manifest.json").exists():
        raise FileNotFoundError(
            f"Prepared cache missing at {cache_dir}. Run `python -m scripts.prepare --profile {profile}` first."
        )

    data_fp = dataset_fingerprint(raw_dir)
    code_fp = code_fingerprint(
        only_files=["config.py", "common.py", "data.py", "cleaning.py", "evaluation.py", "utils.py"],
        extra_files=[PROJECT_ROOT / "scripts" / "task_B.py"],
    )
    cfg_h = config_hash(cfg)

    lock_enabled = bool(res_cfg.get("require_heavy_lock", profile in {"standard", "full"}))
    lock_path = PROJECT_ROOT / paths_cfg.get("lock_path", "logs/.heavy_job.lock")

    meter_parquets = {m: cache_dir / f"train_base_a09_m{m}.parquet" for m in meters}
    model_factory = _make_basic_model_factory(n_estimators=n_estimators, n_jobs=n_threads)

    # Load only the columns needed by BasicFeatures + cleaning rules to cut RSS sharply
    needed_cols = [
        "building_id",
        "site_id",
        "meter",
        "timestamp",
        "meter_reading",
        "primary_use_code",
        "square_feet",
        "air_temperature",
        "dew_temperature",
    ]

    def _load_meter(m: int) -> pd.DataFrame:
        return pd.read_parquet(meter_parquets[m], columns=needed_cols, engine="pyarrow")

    if verbose:
        print(f"[task_B:{profile}] Note (B00 vs C00): {B00_VS_C00_NOTE}", flush=True)

    summaries: list[dict[str, Any]] = []
    with heavy_job_lock(
        owner="scripts.task_B",
        task_id=f"task_B_{profile}_{','.join(exps)}",
        lock_path=lock_path,
        enabled=lock_enabled,
    ):
        for exp_id in exps:
            desc, clean_fn = get_experiment_config(exp_id)
            exp_fp = hashlib.sha256(
                json.dumps(
                    {
                        "exp_id": exp_id,
                        "profile": profile,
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
                    f"\n=== [task_B:{profile}] {exp_id}: {desc} "
                    f"(n_estimators={n_estimators}, threads={n_threads}) | {format_memory_info()} ===",
                    flush=True,
                )

            ckpt_dir = cache_dir / "checkpoints" / "task_B" / exp_id
            cv_res = run_cv_extended(
                _load_meter,
                clean_fn=clean_fn,
                features_factory=BasicFeatures,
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
            csum = cv_res["cleaning_summary"]
            ref_rmsle, ref_meters = (None, None) if exp_id == "B00" else _load_b00_reference(details_csv)
            dec = evaluate_decision(
                scores["rmsle_masked"],
                ref_rmsle,
                scores["rmsle_by_meter"],
                ref_meters,
                sig_tol=sig_tol,
                is_baseline=(exp_id == "B00"),
            )

            rel_tag = (
                "B00_uncleaned_baseline_not_C00"
                if exp_id == "B00"
                else ("equals_C00_integrated_baseline" if exp_id == "B05" else "candidate_vs_B00")
            )

            manifest_path = write_manifest(
                exp_id=exp_id,
                phase="Phase 01 - Task B Integration",
                description=desc,
                reference_id=None if exp_id == "B00" else "B00",
                dataset_fp=data_fp["combined_sha256"],
                code_version=code_fp,
                cfg_hash=cfg_h,
                feature_schema={
                    "builder": "BasicFeatures",
                    "columns": cv_res["feature_cols"],
                    "categorical_cols": cv_res["categorical_cols"],
                },
                seed=C.SEED,
                threads=n_threads,
                folds=list(range(C.N_FOLDS)),
                meters=meters,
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
                    "clean_rule": exp_id,
                    "n_estimators": n_estimators,
                    "learning_rate": 0.05,
                    "num_leaves": 63,
                    "significant_0005": dec["significant_0005"],
                    "meters_not_worse": dec["meters_not_worse"],
                    "b00_vs_c00_relation": rel_tag,
                },
                decision=dec["decision"],
                artifact_paths={
                    "ablation_csv": str(main_csv.relative_to(PROJECT_ROOT)),
                    "details_csv": str(details_csv.relative_to(PROJECT_ROOT)),
                    "checkpoint_dir": str(ckpt_dir.relative_to(PROJECT_ROOT)),
                },
                protocol_tag="reference_cv",
                notes=B00_VS_C00_NOTE,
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
                "rmsle": contract_row["rmsle"],
                "rmsle_all_rows": contract_row["rmsle_all_rows"],
                "rmsle_meter0": scores["rmsle_by_meter"].get("0"),
                "rmsle_meter1": scores["rmsle_by_meter"].get("1"),
                "rmsle_meter2": scores["rmsle_by_meter"].get("2"),
                "rmsle_meter3": scores["rmsle_by_meter"].get("3"),
                "delta_vs_base": contract_row["delta_vs_base"],
                "meters_not_worse": dec["meters_not_worse"],
                "removed_pct_all": csum["removed_pct_all"],
                "removed_pct_meter0": csum.get("removed_pct_meter0"),
                "removed_pct_meter1": csum.get("removed_pct_meter1"),
                "removed_pct_meter2": csum.get("removed_pct_meter2"),
                "removed_pct_meter3": csum.get("removed_pct_meter3"),
                "decision": dec["decision"],
                "runtime_min": contract_row["runtime_min"],
                "pooled_oof_rmsle": contract_row["rmsle"],
                "rmsle_fold0": scores["rmsle_by_fold"].get("0"),
                "rmsle_fold1": scores["rmsle_by_fold"].get("1"),
                "rmsle_fold2": scores["rmsle_by_fold"].get("2"),
                "rmsle_fold3": scores["rmsle_by_fold"].get("3"),
                "significant_0005": dec["significant_0005"],
                "profile": profile,
                "protocol_tag": "reference_cv",
                "peak_ram_gib": cv_res["peak_ram_gib"],
                "b00_vs_c00_relation": rel_tag,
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
                    f"removed={csum['removed_pct_all']:.2f}% decision={dec['decision']} "
                    f"({dec['meters_not_worse']}/{dec['meters_compared']} meters <=0, "
                    f"sig_0005={dec['significant_0005']}) rel={rel_tag}",
                    flush=True,
                )

            summaries.append(details_row)
            del cv_res
            release_memory()

    return summaries


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Controlled Task B cleaning ablation runner.")
    parser.add_argument("--profile", default="smoke", help="Profile name or YAML path.")
    parser.add_argument(
        "--exps",
        default="B00,B01,B03a,B05",
        help="Comma-separated experiment IDs (e.g. B00,B01,B03a,B05) or 'all'.",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from per-(meter,fold) checkpoints.")
    parser.add_argument("--threads", type=int, default=None, help="Override OpenMP/LightGBM thread count.")
    parser.add_argument("--quiet", action="store_true", help="Reduce stdout logging.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    exp_list = _parse_exp_list(args.exps)
    run_task_b(
        args.profile,
        exps=exp_list,
        resume=args.resume,
        threads=args.threads,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
