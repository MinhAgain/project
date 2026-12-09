"""Task D model comparison & Optuna hyperparameter tuning runner.

Usage:
    python -m scripts.task_D --profile smoke --exps D00,D01,D02,D03,D04,D05
    python -m scripts.task_D --profile standard --exps D04,D05 --trials 12 --tune-only --resume
    python -m scripts.task_D --profile full --exps D00,D01,D02,D03 --resume
    python -m scripts.task_D --profile full --exps D04,D05 --eval-params results/best_params_standard.json --resume

Experiments:
    D00 : BasicModel (fixed trees, no early stopping) + selected Task C [reference_cv]
    D01 : LGBMModel default (outer-val ES) + selected Task C            [selection_cv]
    D02 : CatBoostModel default (outer-val ES) + selected Task C        [selection_cv]
    D03 : RidgeModel sparse (B05 clean, NO Hampel, DEC-013)             [reference_cv]
    D03b: Optional controlled Ridge + Hampel comparison (explicit only) [reference_cv]
    D04 : Optuna-tuned LGBMModel per meter + 4-fold CV confirm          [selection_cv]
    D05 : Optuna-tuned CatBoostModel per meter + 4-fold CV confirm      [selection_cv]

Writes:
    - OOF arrays:     data/cache/<profile>/oof/<exp_id>_m{m}_oof.npy
    - Best iters:     data/cache/<profile>/oof/<exp_id>_best_iterations.json
    - Optuna SQLite:  data/cache/optuna/<profile>/{lgbm,catboost}_m{m}.db
    - Trial history:  artifacts/manifests/optuna_{lgbm,catboost}_m{m}_<profile>.json
    - Best params:    results/best_params[_<profile>].json
    - Ablation CSVs:  results/ablation_D[_<profile>].csv (+ _details.csv)
    - Manifests:      artifacts/manifests/<exp_id>_<profile>.json
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src import config as C
from src.cleaning import make_clean_mask
from src.common import eval_mask, fold_id, rmsle_from_log
from src.evaluation import evaluate_decision, run_cv_extended, upsert_ablation_row
from src.features import DEFAULT_BASE_TEMP_C, FeatureBuilder
from src.models import (
    CatBoostModel,
    LGBMModel,
    RidgeModel,
    assert_finite_predictions,
)
from src.pipeline import (
    load_best_params,
    load_meter_train_frame,
    load_prepared_tables,
    load_selected_features,
    make_feature_builder_factory,
    make_meter_loader,
    parse_meters_arg,
    pipeline_code_fingerprint,
    resolve_path,
    resolve_threads,
    scoped_result_path,
    short_sha256,
    verify_cache_manifest,
)
from src.utils import (
    PROJECT_ROOT,
    apply_thread_caps,
    assert_not_protected_path,
    atomic_write_json,
    atomic_write_npy,
    check_memory_budget,
    config_hash,
    dataset_fingerprint,
    format_memory_info,
    get_peak_ram_gib,
    heavy_job_lock,
    load_config,
    release_memory,
    utc_now_iso,
    write_manifest,
)

DEFAULT_TASK_D_EXPS: tuple[str, ...] = ("D00", "D01", "D02", "D03", "D04", "D05")
ALLOWED_TASK_D_EXPS: tuple[str, ...] = ("D00", "D01", "D02", "D03", "D03b", "D04", "D05")

EXP_DESCRIPTIONS: dict[str, str] = {
    "D00": "Baseline: BasicModel (fixed trees, no ES) + A09 + B05 + selected Task C",
    "D01": "LGBMModel default (outer-val early stopping) + A09 + B05 + selected Task C",
    "D02": "CatBoostModel default (CPU, native int32 cats, outer-val ES) + selected Task C",
    "D03": "RidgeModel sparse (OHE csr, B05 clean, NO Hampel, DEC-013) + selected Task C",
    "D03b": "Controlled ablation: RidgeModel sparse + Hampel (use_hampel=True, DEC-013)",
    "D04": "Optuna-tuned LGBMModel per meter (4-fold CV confirmation, outer-val ES)",
    "D05": "Optuna-tuned CatBoostModel per meter (4-fold CV confirmation, outer-val ES)",
}

EXP_MODEL_TYPES: dict[str, str] = {
    "D00": "basic_lgbm",
    "D01": "lgbm",
    "D02": "catboost",
    "D03": "ridge",
    "D03b": "ridge",
    "D04": "lgbm",
    "D05": "catboost",
}

DETAILS_COLUMNS: list[str] = [
    "exp_id",
    "model_type",
    "description",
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
    "runtime_min",
    "runtime_sec",
    "n_features",
    "removed_pct_all",
    "rows_total",
    "rows_masked_kept",
    "mean_best_iter_m0",
    "mean_best_iter_m1",
    "mean_best_iter_m2",
    "mean_best_iter_m3",
    "used_early_stopping",
    "protocol_tag",
    "profile",
    "peak_ram_gib",
    "manifest_path",
]


def _b05_clean_fn(df: pd.DataFrame) -> np.ndarray:
    """Locked B05 cleaning (DEC-013: strictly NO Hampel)."""
    return make_clean_mask(
        df,
        use_site0_error=True,
        use_flatline=False,
        use_site_zero_outage=True,
        use_hampel=False,
    )


def _b05_hampel_clean_fn(df: pd.DataFrame) -> np.ndarray:
    """Separate controlled B05 + Hampel cleaning (ONLY for explicit `D03b`, DEC-013)."""
    return make_clean_mask(
        df,
        use_site0_error=True,
        use_flatline=False,
        use_site_zero_outage=True,
        use_hampel=True,
    )


def _make_basic_model_factory(n_estimators: int, n_jobs: int, seed: int) -> type:
    """Thread-capped equivalent of verbatim `common.BasicModel` (no early stopping)."""

    class _ThreadCappedBasicModel:
        def __init__(self) -> None:
            self.model = None
            self.used_early_stopping_ = False
            self.best_iteration_ = None

        def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None):
            _ = (X_val, y_val)
            import lightgbm as lgb

            self.model = lgb.LGBMRegressor(
                n_estimators=int(n_estimators),
                learning_rate=0.05,
                num_leaves=63,
                random_state=int(seed),
                n_jobs=int(n_jobs),
                verbose=-1,
            )
            cat_arg = list(categorical_cols) if categorical_cols else []
            self.model.fit(X, y_log, categorical_feature=cat_arg)
            self.best_iteration_ = int(n_estimators)
            self.used_early_stopping_ = False
            return self

        def predict(self, X):
            preds = self.model.predict(X, num_threads=int(n_jobs))
            return assert_finite_predictions(preds, context="BasicModel.predict")

    return _ThreadCappedBasicModel


def _parse_exps(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(DEFAULT_TASK_D_EXPS)
    items = [x.strip() for x in raw.split(",") if x.strip()]
    if not items:
        raise ValueError("Empty --exps list.")
    bad = [x for x in items if x not in ALLOWED_TASK_D_EXPS]
    if bad:
        raise ValueError(
            f"Unknown Task D experiments {bad}. Allowed: {list(ALLOWED_TASK_D_EXPS)}."
        )
    return list(dict.fromkeys(items))


def _parse_folds(raw: str) -> list[int]:
    items = sorted(set(int(x.strip()) for x in raw.split(",") if x.strip()))
    if not items or any(k < 0 or k >= C.N_FOLDS for k in items):
        raise ValueError(f"Invalid --tune-folds={raw!r}; expected subset of 0..{C.N_FOLDS - 1}.")
    return items


def _load_d00_reference(
    details_path: Path,
) -> tuple[float | None, dict[str, float | None] | None]:
    if not details_path.is_file() or details_path.stat().st_size == 0:
        return None, None
    df = pd.read_csv(details_path)
    sub = df[df["exp_id"].astype(str) == "D00"]
    if sub.empty:
        return None, None
    row = sub.iloc[0]
    ref_rmsle = float(row["rmsle"]) if pd.notna(row["rmsle"]) else None
    ref_m: dict[str, float | None] = {}
    for m in range(4):
        col = f"rmsle_meter{m}"
        ref_m[str(m)] = float(row[col]) if (col in row and pd.notna(row[col])) else None
    return ref_rmsle, ref_m


def _assemble_and_save_meter_oofs(
    exp_id: str,
    cfg: dict[str, Any],
    meters: list[int],
    ckpt_dir: Path,
    oof_dir: Path,
    cv_res: dict[str, Any],
    fingerprint: str,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Assemble full per-meter `oof/<exp_id>_m{m}_oof.npy` from fold checkpoints & verify parity."""
    assert_not_protected_path(oof_dir)
    oof_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])

    oof_paths: dict[str, str] = {}
    best_iters_by_meter: dict[str, dict[str, Any]] = {}
    fold_details = cv_res.get("fold_details", [])

    for m in meters:
        pq_path = cache_dir / f"train_base_a09_m{m}.parquet"
        meta_cols = pd.read_parquet(
            pq_path, columns=["site_id", "meter", "timestamp", "meter_reading"]
        )
        n_m = len(meta_cols)
        ts = pd.to_datetime(meta_cols["timestamp"]).dt.as_unit("ns")
        folds_m = fold_id(ts)
        keep_m = eval_mask(meta_cols.assign(timestamp=ts))
        y_m = np.log1p(meta_cols["meter_reading"].to_numpy(dtype=np.float64))

        oof_m = np.full(n_m, np.nan, dtype=np.float64)
        covered = np.zeros(n_m, dtype=np.int8)
        fold_iters: list[int | None] = []

        for k in range(C.N_FOLDS):
            va = np.where(folds_m == k)[0]
            if len(va) == 0:
                fold_iters.append(None)
                continue
            f_oof = ckpt_dir / f"oof_m{m}_f{k}.npy"
            if not f_oof.is_file():
                raise FileNotFoundError(
                    f"[{exp_id}] Expected fold OOF checkpoint missing: {f_oof}"
                )
            arr = assert_finite_predictions(
                np.load(f_oof), context=f"{exp_id}.oof_m{m}_f{k}"
            )
            if len(arr) != len(va):
                raise RuntimeError(
                    f"[{exp_id}] Checkpoint length mismatch m={m} f={k}: {len(arr)} != {len(va)}."
                )
            if (arr < 0.0).any():
                raise ValueError(f"[{exp_id}] Negative OOF predictions in m={m} f={k}.")
            oof_m[va] = arr
            covered[va] += 1

            fd_match = [
                d for d in fold_details if int(d["meter"]) == m and int(d["fold"]) == k
            ]
            bi = fd_match[0].get("best_iteration") if fd_match else None
            fold_iters.append(int(bi) if bi is not None else None)

        if not np.all(covered == 1):
            raise RuntimeError(
                f"[{exp_id}] Incomplete OOF coverage on meter={m}: "
                f"missing={int((covered == 0).sum())}, dup={int((covered > 1).sum())}."
            )
        assert_finite_predictions(oof_m, context=f"{exp_id}.oof_m{m}")

        # Verify exact parity with `run_cv_extended` reported per-meter score.
        reported_m = cv_res["scores"].get("rmsle_by_meter", {}).get(str(m))
        recomp_m = rmsle_from_log(y_m[keep_m], oof_m[keep_m]) if np.any(keep_m) else None
        if reported_m is not None and recomp_m is not None:
            if abs(float(reported_m) - float(recomp_m)) > 1e-10:
                raise RuntimeError(
                    f"[{exp_id}] OOF assembly RMSLE mismatch on m={m}: "
                    f"assembled={recomp_m:.12f} vs cv={reported_m:.12f}."
                )

        out_npy = oof_dir / f"{exp_id}_m{m}_oof.npy"
        atomic_write_npy(out_npy, oof_m)
        rel_npy = (
            str(out_npy.relative_to(PROJECT_ROOT))
            if out_npy.is_relative_to(PROJECT_ROOT)
            else str(out_npy)
        )
        oof_paths[str(m)] = rel_npy

        valid_bi = [b for b in fold_iters if b is not None and b > 0]
        best_iters_by_meter[str(m)] = {
            "n_rows": n_m,
            "n_masked_kept": int(np.count_nonzero(keep_m)),
            "rmsle_masked": recomp_m,
            "rmsle_all_rows": rmsle_from_log(y_m, oof_m),
            "fold_best_iterations": fold_iters,
            "mean_best_iteration": round(float(np.mean(valid_bi)), 3) if valid_bi else None,
            "oof_path": rel_npy,
        }
        del meta_cols, ts, folds_m, keep_m, y_m, oof_m, covered
        release_memory()

    bi_payload = {
        "schema_version": "1.0",
        "exp_id": exp_id,
        "model_type": EXP_MODEL_TYPES[exp_id],
        "profile": str(cfg["profile"]),
        "protocol_tag": cv_res["protocol_tag"],
        "fingerprint": fingerprint,
        "scores": {
            "rmsle_masked": cv_res["scores"]["rmsle_masked"],
            "rmsle_all_rows": cv_res["scores"]["rmsle_all_rows"],
            "pooled_oof_rmsle": cv_res["scores"]["pooled_oof_rmsle"],
            "rmsle_by_meter": cv_res["scores"]["rmsle_by_meter"],
            "rmsle_by_fold": cv_res["scores"]["rmsle_by_fold"],
        },
        "n_features": len(cv_res.get("feature_cols", [])),
        "runtime_sec": cv_res["runtime_sec"],
        "peak_ram_gib": cv_res["peak_ram_gib"],
        "by_meter": best_iters_by_meter,
        "updated_at_utc": utc_now_iso(),
    }
    bi_path = oof_dir / f"{exp_id}_best_iterations.json"
    atomic_write_json(bi_path, bi_payload)
    oof_paths["best_iterations_json"] = (
        str(bi_path.relative_to(PROJECT_ROOT))
        if bi_path.is_relative_to(PROJECT_ROOT)
        else str(bi_path)
    )
    return oof_paths, best_iters_by_meter


# ---------------------------------------------------------------------------
# Optuna tuning helpers (zero nested parallelism, persistent SQLite)
# ---------------------------------------------------------------------------


def _parse_meter_num_spec(
    raw: str | None, *, cast: type = int
) -> dict[int, Any] | None:
    """Parse either a single scalar (`'3000'`) or per-meter map (`'0:800,1:1000'`)."""
    if raw is None or not str(raw).strip():
        return None
    txt = str(raw).strip()
    if ":" not in txt:
        val = cast(txt)
        return {m: val for m in range(4)}
    out: dict[int, Any] = {}
    for part in txt.split(","):
        part = part.strip()
        if not part:
            continue
        mk, mv = part.split(":", 1)
        mi = int(mk.strip())
        if mi not in (0, 1, 2, 3):
            raise ValueError(f"Invalid meter key {mi} in spec {raw!r}.")
        out[mi] = cast(mv.strip())
    return out


def _suggest_lgbm_params(
    trial: Any,
    cfg: dict[str, Any],
    *,
    max_iters_override: int | None = None,
    es_rounds_override: int | None = None,
) -> dict[str, Any]:
    y_lgb = cfg.get("models", {}).get("lgbm", {})
    max_trees = int(
        max_iters_override if max_iters_override is not None else y_lgb.get("n_estimators", 2000)
    )
    es_rounds = int(
        es_rounds_override
        if es_rounds_override is not None
        else y_lgb.get("early_stopping_rounds", 50)
    )
    return {
        "n_estimators": max_trees,
        "early_stopping_rounds": es_rounds,
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.08, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 63, 255, step=16),
        "max_depth": trial.suggest_categorical("max_depth", [-1, 10, 12, 16]),
        "min_child_samples": trial.suggest_int("min_child_samples", 30, 180, step=10),
        "subsample": trial.suggest_float("subsample", 0.70, 0.95, step=0.05),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.55, 0.95, step=0.05),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 15.0, log=True),
    }


def _pack_catboost_extra_params(
    raw_params: dict[str, Any], meter: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split CatBoost `extra_params` (`rsm`, `border_count`, `max_ctr_complexity`) cleanly."""
    clean = dict(raw_params)
    extra = dict(clean.pop("extra_params", None) or {})
    if "rsm" in clean:
        extra["rsm"] = float(clean.pop("rsm"))
    if "max_ctr_complexity" in clean:
        extra["max_ctr_complexity"] = int(clean.pop("max_ctr_complexity"))
    elif "max_ctr_complexity" not in extra:
        extra["max_ctr_complexity"] = 1
    if "border_count" in clean:
        extra["border_count"] = int(clean.pop("border_count"))
    else:
        extra.setdefault("border_count", 128)
    if int(meter) == 0:
        extra["max_ctr_complexity"] = 1
    return clean, extra


def _suggest_catboost_params(
    trial: Any,
    cfg: dict[str, Any],
    *,
    meter: int = 0,
    max_iters_override: int | None = None,
    es_rounds_override: int | None = None,
) -> dict[str, Any]:
    y_cb = cfg.get("models", {}).get("catboost", {})
    max_iters = int(
        max_iters_override if max_iters_override is not None else y_cb.get("iterations", 1500)
    )
    es_rounds = int(
        es_rounds_override
        if es_rounds_override is not None
        else y_cb.get("early_stopping_rounds", 50)
    )
    rsm = trial.suggest_float("rsm", 0.70, 0.90, step=0.05)
    ctr_c = (
        1
        if int(meter) == 0
        else int(trial.suggest_categorical("max_ctr_complexity", [1, 2]))
    )
    return {
        "iterations": max_iters,
        "early_stopping_rounds": es_rounds,
        "learning_rate": trial.suggest_float("learning_rate", 0.06, 0.14, log=True),
        "depth": trial.suggest_int("depth", 6, 8),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.2, 3.0, log=True),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.2),
        "extra_params": {
            "rsm": float(rsm),
            "border_count": 128,
            "max_ctr_complexity": ctr_c,
        },
    }


def _export_optuna_history(
    study: Any,
    *,
    model_type: str,
    meter: int,
    profile: str,
    db_path: Path,
    out_path: Path,
    tune_folds: list[int],
    runtime_sec: float,
) -> dict[str, Any]:
    import optuna

    trials_out: list[dict[str, Any]] = []
    n_complete = 0
    n_pruned = 0
    n_fail = 0
    for tr in study.trials:
        st_name = tr.state.name
        if tr.state == optuna.trial.TrialState.COMPLETE:
            n_complete += 1
        elif tr.state == optuna.trial.TrialState.PRUNED:
            n_pruned += 1
        elif tr.state == optuna.trial.TrialState.FAIL:
            n_fail += 1
        trials_out.append(
            {
                "number": int(tr.number),
                "state": st_name,
                "value": float(tr.value) if (tr.value is not None and math.isfinite(tr.value)) else None,
                "params": dict(tr.params),
                "duration_sec": (
                    round(tr.duration.total_seconds(), 3) if tr.duration is not None else None
                ),
                "user_attrs": dict(tr.user_attrs),
            }
        )

    best_info: dict[str, Any] = {
        "best_trial_number": None,
        "best_value": None,
        "best_params": None,
        "best_fold_iterations": None,
    }
    if n_complete > 0:
        bt = study.best_trial
        best_info = {
            "best_trial_number": int(bt.number),
            "best_value": float(bt.value),
            "best_params": dict(bt.params),
            "best_fold_iterations": bt.user_attrs.get("fold_best_iterations"),
        }

    payload = {
        "schema_version": "1.0",
        "model_type": model_type,
        "meter": int(meter),
        "profile": profile,
        "study_name": study.study_name,
        "storage_db": str(db_path),
        "protocol_tag": "selection_cv_optuna",
        "tune_folds": tune_folds,
        "counts": {
            "total": len(trials_out),
            "complete": n_complete,
            "pruned": n_pruned,
            "fail": n_fail,
        },
        **best_info,
        "runtime_sec": round(runtime_sec, 3),
        "peak_ram_gib": round(get_peak_ram_gib(), 4),
        "trials": trials_out,
        "updated_at_utc": utc_now_iso(),
    }
    atomic_write_json(out_path, payload)
    return payload


def _tune_meter_optuna(
    model_type: str,
    meter: int,
    cfg: dict[str, Any],
    *,
    feature_kwargs: dict[str, Any],
    weather_feat: pd.DataFrame | None,
    n_trials: int,
    timeout_sec: int,
    threads: int,
    tune_folds: list[int],
    resume: bool,
    force: bool,
    tune_max_iters: int | None = None,
    tune_es_rounds: int | None = None,
    verbose: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """Run sequential single-worker Optuna study with persistent SQLite for `(model_type, meter)`."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    profile = str(cfg["profile"])
    seed = int(cfg.get("resources", {}).get("seed", C.SEED))
    soft_rss = float(cfg.get("resources", {}).get("soft_rss_gib", 6.5))
    hard_rss = float(cfg.get("resources", {}).get("hard_rss_gib", 9.5))

    db_dir = resolve_path(cfg["paths"]["cache_dir"]) / "optuna"
    assert_not_protected_path(db_dir)
    db_dir.mkdir(parents=True, exist_ok=True)
    db_path = db_dir / f"{model_type}_m{meter}.db"
    if force and db_path.exists():
        db_path.unlink()

    study_name = f"ashrae_{profile}_{model_type}_m{meter}"
    storage_url = f"sqlite:///{db_path.as_posix()}"

    sampler = optuna.samplers.TPESampler(seed=seed + int(meter))
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=bool(resume and not force),
    )

    # Seed Trial 0 with a strong, known-good baseline when starting a fresh study.
    if len(study.trials) == 0:
        if model_type == "lgbm":
            study.enqueue_trial(
                {
                    "learning_rate": 0.05,
                    "num_leaves": 63,
                    "max_depth": -1,
                    "min_child_samples": 50,
                    "subsample": 0.80,
                    "colsample_bytree": 0.80,
                    "reg_alpha": 0.1,
                    "reg_lambda": 1.0,
                }
            )
        else:
            seed_cb: dict[str, Any] = {
                "learning_rate": 0.10,
                "depth": 7,
                "l2_leaf_reg": 5.0,
                "random_strength": 1.0,
                "bagging_temperature": 0.5,
                "rsm": 0.80,
            }
            if int(meter) != 0:
                seed_cb["max_ctr_complexity"] = 1
            study.enqueue_trial(seed_cb)

    existing_finished = sum(1 for tr in study.trials if tr.state.is_finished())
    existing_complete = sum(
        1 for tr in study.trials if tr.state == optuna.trial.TrialState.COMPLETE
    )
    remaining = (
        max(0, int(n_trials) - existing_finished)
        if (resume and not force)
        else int(n_trials)
    )

    manifest_dir = resolve_path(cfg["paths"].get("manifests_dir", "artifacts/manifests"))
    hist_path = manifest_dir / f"optuna_{model_type}_m{meter}_{profile}.json"

    t0 = time.perf_counter()
    if remaining == 0 and existing_complete > 0:
        if verbose:
            print(
                f"  [OPTUNA {model_type} m{meter}] Resume HIT "
                f"({existing_finished}/{n_trials} finished, {existing_complete} COMPLETE, "
                f"best={study.best_value:.6f}).",
                flush=True,
            )
    else:
        need_wf = bool(
            feature_kwargs.get("use_rolling_weather", True)
            or feature_kwargs.get("use_physical_weather", True)
        )
        base_temp_c = float(feature_kwargs.get("base_temp_c", DEFAULT_BASE_TEMP_C))
        mdf = load_meter_train_frame(
            cfg,
            meter,
            weather_feat=weather_feat,
            include_weather_features=need_wf,
            base_temp_c=base_temp_c,
            raw_mode=False,
        )
        y_m = np.log1p(mdf["meter_reading"].to_numpy(dtype=np.float64))
        folds_m = fold_id(mdf["timestamp"])
        keep_m = eval_mask(mdf)

        # Precompute cleaned train/val index arrays per fold once (tiny int64 indices only).
        fold_splits: list[tuple[int, np.ndarray, np.ndarray]] = []
        for k in tune_folds:
            tr_idx = np.where(folds_m != k)[0]
            va_idx = np.where(folds_m == k)[0]
            if len(tr_idx) == 0 or len(va_idx) == 0:
                continue
            cmask = np.asarray(
                _b05_clean_fn(mdf.iloc[tr_idx].reset_index(drop=True)), dtype=bool
            )
            fold_splits.append((k, tr_idx[cmask], va_idx))

        if not fold_splits:
            raise RuntimeError(f"No valid CV folds available for tuning {model_type} m{meter}.")

        def objective(trial: optuna.Trial) -> float:
            t_tr0 = time.perf_counter()
            try:
                if model_type == "lgbm":
                    params = _suggest_lgbm_params(
                        trial,
                        cfg,
                        max_iters_override=tune_max_iters,
                        es_rounds_override=tune_es_rounds,
                    )
                else:
                    params = _suggest_catboost_params(
                        trial,
                        cfg,
                        meter=meter,
                        max_iters_override=tune_max_iters,
                        es_rounds_override=tune_es_rounds,
                    )

                sse_tot = 0.0
                n_tot = 0
                fold_iters: list[int | None] = []

                for step, (k, tr_idx, va_idx) in enumerate(fold_splits):
                    fb = FeatureBuilder(**feature_kwargs)
                    X_tr = fb.fit_transform_train(mdf.iloc[tr_idx])
                    fb.freeze_for_inference()
                    X_va = fb.transform_inference(mdf.iloc[va_idx])
                    cat_cols = list(fb.categorical_cols)

                    if model_type == "lgbm":
                        model = LGBMModel(
                            **params, n_jobs=int(threads), random_state=seed, verbose=-1
                        )
                    else:
                        model = CatBoostModel(
                            **params,
                            thread_count=int(threads),
                            random_seed=seed,
                            allow_writing_files=False,
                            verbose=0,
                        )

                    model.fit(X_tr, y_m[tr_idx], cat_cols, X_val=X_va, y_val=y_m[va_idx])
                    pred_va = np.clip(
                        assert_finite_predictions(
                            model.predict(X_va),
                            context=f"optuna[{model_type},m{meter},t{trial.number},f{k}]",
                        ),
                        0.0,
                        None,
                    )
                    fold_iters.append(model.best_iteration_)

                    vk = keep_m[va_idx]
                    diff = y_m[va_idx][vk] - pred_va[vk]
                    sse_tot += float(np.dot(diff, diff))
                    n_tot += int(np.count_nonzero(vk))

                    del fb, X_tr, X_va, model, pred_va
                    release_memory()
                    check_memory_budget(
                        soft_rss, hard_rss, context=f"optuna_{model_type}_m{meter}_t{trial.number}"
                    )

                    if n_tot > 0:
                        running_rmse = float(np.sqrt(sse_tot / float(n_tot)))
                        trial.report(running_rmse, step=step)
                        if len(fold_splits) > 1 and trial.should_prune():
                            trial.set_user_attr("fold_best_iterations", fold_iters)
                            if verbose:
                                print(
                                    f"    [t{trial.number}] PRUNED at step={step} "
                                    f"running_rmse={running_rmse:.6f} ({time.perf_counter()-t_tr0:.1f}s)",
                                    flush=True,
                                )
                            raise optuna.TrialPruned()

                trial.set_user_attr("fold_best_iterations", fold_iters)
                if n_tot == 0:
                    raise RuntimeError("Zero masked validation rows in Optuna trial.")
                score = float(np.sqrt(sse_tot / float(n_tot)))
                if not math.isfinite(score):
                    raise ValueError(f"Non-finite Optuna trial score: {score}")
                if verbose:
                    print(
                        f"    [t{trial.number}] COMPLETE rmsle={score:.6f} "
                        f"iters={fold_iters} ({time.perf_counter()-t_tr0:.1f}s, "
                        f"peak={get_peak_ram_gib():.2f}GiB)",
                        flush=True,
                    )
                return score
            except optuna.TrialPruned:
                raise
            except Exception as exc:
                trial.set_user_attr("error", f"{type(exc).__name__}: {exc}")
                if verbose:
                    print(
                        f"    [t{trial.number}] FAIL {type(exc).__name__}: {exc}",
                        flush=True,
                    )
                raise

        if verbose:
            print(
                f"  [OPTUNA {model_type} m{meter}] Running up to {remaining} trial(s) "
                f"(target={n_trials}, timeout={timeout_sec}s, folds={tune_folds}, threads={threads})...",
                flush=True,
            )

        # Strictly n_jobs=1 in Optuna (NO nested parallelism with GBDT thread pool!).
        study.optimize(
            objective,
            n_trials=remaining,
            timeout=int(timeout_sec) if timeout_sec > 0 else None,
            n_jobs=1,
            gc_after_trial=True,
            catch=(Exception,),
        )
        del mdf, y_m, folds_m, keep_m, fold_splits
        release_memory()

    dt = float(time.perf_counter() - t0)
    history = _export_optuna_history(
        study,
        model_type=model_type,
        meter=meter,
        profile=profile,
        db_path=db_path,
        out_path=hist_path,
        tune_folds=tune_folds,
        runtime_sec=dt,
    )

    if history["counts"]["complete"] == 0 or not history["best_params"]:
        raise RuntimeError(
            f"Optuna study '{study_name}' produced 0 COMPLETE trials "
            f"(fail={history['counts']['fail']}, pruned={history['counts']['pruned']}). "
            f"See {hist_path}."
        )

    # Merge tuned params with fixed ceiling settings (n_estimators/iterations, ES rounds).
    if model_type == "lgbm":
        y_def = cfg.get("models", {}).get("lgbm", {})
        resolved = {
            "n_estimators": int(y_def.get("n_estimators", 2000)),
            "early_stopping_rounds": int(y_def.get("early_stopping_rounds", 50)),
            "subsample_freq": 1,
            **history["best_params"],
        }
    else:
        y_def = cfg.get("models", {}).get("catboost", {})
        clean_cb, extra_cb = _pack_catboost_extra_params(history["best_params"], meter)
        resolved = {
            "iterations": int(y_def.get("iterations", 1500)),
            "early_stopping_rounds": int(y_def.get("early_stopping_rounds", 50)),
            "allow_writing_files": False,
            **clean_cb,
            "extra_params": extra_cb,
        }

    if verbose:
        print(
            f"  [OPTUNA {model_type} m{meter}] Done in {dt:.1f}s | "
            f"complete={history['counts']['complete']} pruned={history['counts']['pruned']} "
            f"fail={history['counts']['fail']} | best={history['best_value']:.6f}",
            flush=True,
        )
    return resolved, history, hist_path


def _update_best_params_file(
    path: Path,
    profile: str,
    exp_id: str,
    model_type: str,
    per_meter_entries: dict[str, dict[str, Any]],
    *,
    is_tuned: bool,
    source_note: str | None = None,
) -> Path:
    """Atomically upsert experiment & model-type entries into `best_params[_<profile>].json`."""
    if path.is_file():
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            doc = {}
    else:
        doc = {}

    doc.setdefault("schema_version", "1.0")
    doc["profile"] = profile
    doc.setdefault("experiments", {})
    doc.setdefault("by_model_type", {})

    exp_block = doc["experiments"].setdefault(
        exp_id, {"model_type": model_type, "is_tuned": is_tuned, "by_meter": {}}
    )
    exp_block["model_type"] = model_type
    exp_block["is_tuned"] = bool(is_tuned)
    if source_note:
        exp_block["source_note"] = source_note
    exp_block.setdefault("by_meter", {})
    for m_str, entry in per_meter_entries.items():
        prev = dict(exp_block["by_meter"].get(m_str, {}))
        prev.update({k: v for k, v in entry.items() if v is not None})
        exp_block["by_meter"][m_str] = prev

    # Keep `by_model_type` updated (tuned experiments take precedence over default baselines).
    if model_type in ("lgbm", "catboost", "ridge"):
        t_block = doc["by_model_type"].setdefault(model_type, {"source_exp": exp_id, "by_meter": {}})
        prev_is_tuned = bool(t_block.get("is_tuned", False))
        if is_tuned or not prev_is_tuned:
            t_block["source_exp"] = exp_id
            t_block["is_tuned"] = bool(is_tuned)
            t_block.setdefault("by_meter", {})
            for m_str, entry in per_meter_entries.items():
                prev = dict(t_block["by_meter"].get(m_str, {}))
                prev.update({k: v for k, v in entry.items() if v is not None})
                t_block["by_meter"][m_str] = prev

    doc["updated_at_utc"] = utc_now_iso()
    return atomic_write_json(path, doc)


def _extract_eval_params_for_exp(
    ext_doc: dict[str, Any],
    exp_id: str,
    model_type: str,
    meters: list[int],
    cfg: dict[str, Any],
    *,
    eval_iters_map: dict[int, int] | None = None,
) -> dict[int, dict[str, Any]]:
    """Extract per-meter tuned hyperparameters from an external `--eval-params` JSON."""
    exp_m = (ext_doc.get("experiments", {}).get(exp_id, {}) or {}).get("by_meter", {}) or {}
    type_m = (ext_doc.get("by_model_type", {}).get(model_type, {}) or {}).get("by_meter", {}) or {}
    y_def = dict(cfg.get("models", {}).get(model_type, {}))

    out: dict[int, dict[str, Any]] = {}
    for m in meters:
        mk = str(m)
        raw = (exp_m.get(mk, {}) or {}).get("params") or (type_m.get(mk, {}) or {}).get("params")
        if not raw:
            raise ValueError(
                f"External --eval-params lacks params for {exp_id} ({model_type}) meter={m}."
            )
        merged = dict(raw)
        override_it = eval_iters_map.get(m) if eval_iters_map else None
        # Apply target profile's ceiling tree budget & early stopping rounds (e.g. standard -> full).
        if model_type == "lgbm":
            merged["n_estimators"] = int(
                override_it
                if override_it is not None
                else y_def.get("n_estimators", merged.get("n_estimators", 2000))
            )
            merged["early_stopping_rounds"] = int(
                y_def.get("early_stopping_rounds", merged.get("early_stopping_rounds", 50))
            )
        elif model_type == "catboost":
            clean_cb, extra_cb = _pack_catboost_extra_params(merged, m)
            clean_cb["iterations"] = int(
                override_it
                if override_it is not None
                else y_def.get("iterations", clean_cb.get("iterations", 1500))
            )
            clean_cb["early_stopping_rounds"] = int(
                y_def.get("early_stopping_rounds", clean_cb.get("early_stopping_rounds", 50))
            )
            clean_cb["allow_writing_files"] = False
            clean_cb["extra_params"] = extra_cb
            merged = clean_cb
        out[m] = merged
    return out


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------


def run_task_d(
    profile: str,
    *,
    exps: list[str],
    meters: list[int] | None = None,
    trials_override: int | None = None,
    timeout_min_override: float | None = None,
    tune_folds: list[int] | None = None,
    resume: bool = True,
    force: bool = False,
    threads_override: int | None = None,
    tune_only: bool = False,
    eval_params_path: str | None = None,
    force_lock: bool = False,
    lgbm_n_estimators: int | None = None,
    ridge_alpha: float | None = None,
    cb_iterations: int | None = None,
    cb_lr: float | None = None,
    cb_depth: int | None = None,
    cb_border_count: int | None = None,
    cb_max_ctr_complexity: int | None = None,
    tune_max_iters: int | None = None,
    tune_es_rounds: int | None = None,
    timeout_by_meter_min: dict[int, float] | None = None,
    eval_iters_map: dict[int, int] | None = None,
) -> dict[str, Any]:
    cfg = load_config(profile)
    prof = str(cfg["profile"])
    n_threads = resolve_threads(cfg, threads_override)
    apply_thread_caps(n_threads)

    use_lock = bool(cfg.get("resources", {}).get("require_heavy_lock", True)) or bool(force_lock)
    lock_path = resolve_path(cfg["paths"].get("lock_path", "logs/.heavy_job.lock"))

    meter_list = parse_meters_arg(meters, cfg)
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    raw_dir = resolve_path(cfg["paths"].get("raw_dir", "data/raw"))
    results_dir = resolve_path(cfg["paths"].get("results_dir", "results"))
    manifest_dir = resolve_path(cfg["paths"].get("manifests_dir", "artifacts/manifests"))
    oof_dir = cache_dir / "oof"

    ablation_csv = scoped_result_path(results_dir, "ablation_D", prof, ".csv")
    details_csv = scoped_result_path(results_dir, "ablation_D_details", prof, ".csv")
    best_params_json = scoped_result_path(results_dir, "best_params", prof, ".json")

    seed = int(cfg.get("resources", {}).get("seed", C.SEED))
    sig_tol = float(cfg.get("cv", {}).get("sig_tol", 0.0005))
    soft_rss = float(cfg.get("resources", {}).get("soft_rss_gib", 6.5))
    hard_rss = float(cfg.get("resources", {}).get("hard_rss_gib", 9.5))

    opt_cfg = cfg.get("models", {}).get("optuna", {})
    n_trials = int(trials_override if trials_override is not None else opt_cfg.get("n_trials", 10))
    timeout_sec = int(
        round(float(timeout_min_override) * 60.0)
        if timeout_min_override is not None
        else int(opt_cfg.get("timeout_per_meter_sec", 600))
    )
    t_folds = tune_folds if tune_folds is not None else list(range(C.N_FOLDS))

    ext_params_doc: dict[str, Any] | None = None
    if eval_params_path is not None:
        ext_params_doc, _ = load_best_params(prof, override_path=eval_params_path)

    with heavy_job_lock(
        owner="ml-eng",
        task_id=f"task_D:{prof}:{','.join(exps)}",
        lock_path=lock_path,
        enabled=use_lock,
    ):
        verify_cache_manifest(cache_dir, cfg, raw_dir=raw_dir, require_train_meters=meter_list)
        ds_fp = dataset_fingerprint(raw_dir)
        code_fp = pipeline_code_fingerprint()
        cfg_sha = config_hash(cfg)

        feature_kwargs, feat_meta = load_selected_features(prof, results_dir=results_dir)
        fb_factory = make_feature_builder_factory(feature_kwargs)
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
        )
        loader = make_meter_loader(
            cfg,
            weather_feat=weather_feat,
            include_weather_features=need_wf,
            base_temp_c=base_temp_c,
            raw_mode=False,
        )

        print(
            f"[TASK D] profile={prof} | exps={exps} | meters={meter_list} | "
            f"threads={n_threads} | features={feat_meta['n_features']} "
            f"(src={feat_meta['source']}, exp={feat_meta.get('selected_exp_id')}) | "
            f"{format_memory_info()}",
            flush=True,
        )

        ref_rmsle, ref_meters = _load_d00_reference(details_csv)
        summary: dict[str, Any] = {}

        for exp_id in exps:
            m_type = EXP_MODEL_TYPES[exp_id]
            desc = EXP_DESCRIPTIONS[exp_id]
            clean_fn = _b05_hampel_clean_fn if exp_id == "D03b" else _b05_clean_fn
            per_meter_params: dict[int, dict[str, Any]] = {}
            optuna_artifacts: dict[str, str] = {}
            source_note: str | None = None

            if exp_id == "D00":
                n_est = int(cfg.get("models", {}).get("basic_n_estimators", 300))
                model_factory: Callable[..., Any] = _make_basic_model_factory(
                    n_estimators=n_est, n_jobs=n_threads, seed=seed
                )
                protocol_tag = "reference_cv"
                used_es = False
                for m in meter_list:
                    per_meter_params[m] = {"n_estimators": n_est, "learning_rate": 0.05, "num_leaves": 63}
            elif exp_id == "D01":
                y_lgb = dict(cfg.get("models", {}).get("lgbm", {}))
                base_p = {
                    "n_estimators": int(
                        lgbm_n_estimators
                        if lgbm_n_estimators is not None
                        else y_lgb.get("n_estimators", 2000)
                    ),
                    "learning_rate": float(y_lgb.get("learning_rate", 0.05)),
                    "num_leaves": int(y_lgb.get("num_leaves", 63)),
                    "min_child_samples": 50,
                    "subsample": 0.8,
                    "subsample_freq": 1,
                    "colsample_bytree": 0.8,
                    "reg_alpha": 0.1,
                    "reg_lambda": 1.0,
                    "early_stopping_rounds": int(y_lgb.get("early_stopping_rounds", 50)),
                }
                for m in meter_list:
                    per_meter_params[m] = dict(base_p)

                def _lgb_factory(meter: int | None = None, _p=base_p) -> LGBMModel:
                    return LGBMModel(
                        **_p, n_jobs=n_threads, random_state=seed, verbose=-1, meter=meter
                    )

                model_factory = _lgb_factory
                protocol_tag = "selection_cv"
                used_es = True
            elif exp_id == "D02":
                y_cb = dict(cfg.get("models", {}).get("catboost", {}))
                cb_extra: dict[str, Any] = {}
                if cb_border_count is not None:
                    cb_extra["border_count"] = int(cb_border_count)
                if cb_max_ctr_complexity is not None:
                    cb_extra["max_ctr_complexity"] = int(cb_max_ctr_complexity)
                base_p = {
                    "iterations": int(
                        cb_iterations
                        if cb_iterations is not None
                        else y_cb.get("iterations", 1500)
                    ),
                    "learning_rate": float(
                        cb_lr if cb_lr is not None else y_cb.get("learning_rate", 0.06)
                    ),
                    "depth": int(
                        cb_depth if cb_depth is not None else y_cb.get("depth", 7)
                    ),
                    "l2_leaf_reg": 5.0,
                    "random_strength": 1.0,
                    "bagging_temperature": 0.5,
                    "early_stopping_rounds": int(y_cb.get("early_stopping_rounds", 50)),
                    "allow_writing_files": False,
                    **({"extra_params": cb_extra} if cb_extra else {}),
                }
                for m in meter_list:
                    per_meter_params[m] = dict(base_p)

                def _cb_factory(meter: int | None = None, _p=base_p) -> CatBoostModel:
                    return CatBoostModel(
                        **_p, thread_count=n_threads, random_seed=seed, verbose=0, meter=meter
                    )

                model_factory = _cb_factory
                protocol_tag = "selection_cv"
                used_es = True
            elif exp_id in ("D03", "D03b"):
                y_r = dict(cfg.get("models", {}).get("ridge", {}))
                alpha = float(
                    ridge_alpha if ridge_alpha is not None else y_r.get("alpha", 10.0)
                )
                chunk_sz = int(cfg.get("resources", {}).get("test_chunk_size", 1_000_000))
                base_p = {
                    "alpha": alpha,
                    "solver": "lsqr",
                    "max_iter": 1000,
                    "tol": 1e-4,
                    "predict_chunk_size": chunk_sz,
                }
                for m in meter_list:
                    per_meter_params[m] = dict(base_p)

                def _ridge_factory(meter: int | None = None, _p=base_p) -> RidgeModel:
                    return RidgeModel(**_p, random_state=seed, meter=meter)

                model_factory = _ridge_factory
                protocol_tag = "reference_cv"
                used_es = False
            elif exp_id in ("D04", "D05"):
                opt_type = "lgbm" if exp_id == "D04" else "catboost"
                if ext_params_doc is not None:
                    per_meter_params = _extract_eval_params_for_exp(
                        ext_params_doc,
                        exp_id,
                        opt_type,
                        meter_list,
                        cfg,
                        eval_iters_map=eval_iters_map,
                    )
                    source_note = f"loaded_from:{eval_params_path}"
                else:
                    tune_entries: dict[str, dict[str, Any]] = {}
                    all_histories: dict[str, Any] = {}
                    for m in meter_list:
                        m_timeout_sec = (
                            int(round(float(timeout_by_meter_min[m]) * 60.0))
                            if (timeout_by_meter_min and m in timeout_by_meter_min)
                            else timeout_sec
                        )
                        tuned_p, hist, hpath = _tune_meter_optuna(
                            opt_type,
                            m,
                            cfg,
                            feature_kwargs=feature_kwargs,
                            weather_feat=weather_feat,
                            n_trials=n_trials,
                            timeout_sec=m_timeout_sec,
                            threads=n_threads,
                            tune_folds=t_folds,
                            resume=resume,
                            force=force,
                            tune_max_iters=tune_max_iters,
                            tune_es_rounds=tune_es_rounds,
                            verbose=True,
                        )
                        per_meter_params[m] = tuned_p
                        all_histories[str(m)] = hist
                        optuna_artifacts[f"optuna_m{m}"] = str(hpath)
                        tune_entries[str(m)] = {
                            "params": tuned_p,
                            "optuna_best_value": hist["best_value"],
                            "optuna_best_trial": hist["best_trial_number"],
                            "optuna_counts": hist["counts"],
                            "best_iterations": hist.get("best_fold_iterations"),
                        }
                    agg_counts = {
                        k: sum(int(h["counts"][k]) for h in all_histories.values())
                        for k in ("total", "complete", "pruned", "fail")
                    }
                    combined_trials_path = (
                        manifest_dir / f"optuna_{opt_type}_{prof}_trials.json"
                    )
                    atomic_write_json(
                        combined_trials_path,
                        {
                            "schema_version": "1.0",
                            "exp_id": exp_id,
                            "model_type": opt_type,
                            "profile": prof,
                            "feature_schema": {
                                "source": feat_meta.get("path"),
                                "selected_exp_id": feat_meta.get("selected_exp_id"),
                                "n_features": feat_meta.get("n_features"),
                            },
                            "tune_folds": t_folds,
                            "target_trials_per_meter": int(n_trials),
                            "tune_max_iters": tune_max_iters,
                            "tune_es_rounds": tune_es_rounds,
                            "counts_total": agg_counts,
                            "by_meter": all_histories,
                            "updated_at_utc": utc_now_iso(),
                        },
                    )
                    optuna_artifacts["optuna_combined_trials"] = str(combined_trials_path)
                    source_note = f"optuna_{prof}_trials{n_trials}_folds{''.join(map(str, t_folds))}"
                    _update_best_params_file(
                        best_params_json,
                        prof,
                        exp_id,
                        opt_type,
                        tune_entries,
                        is_tuned=True,
                        source_note=source_note,
                    )
                    if tune_only:
                        summary[exp_id] = {
                            "status": "TUNED_ONLY",
                            "counts_total": agg_counts,
                            "best_params_path": str(best_params_json),
                            "combined_trials_path": str(combined_trials_path),
                            "optuna_artifacts": optuna_artifacts,
                        }
                        continue

                if opt_type == "lgbm":
                    def _tuned_lgb(meter: int | None = None, _pm=dict(per_meter_params)) -> LGBMModel:
                        assert meter is not None
                        return LGBMModel(
                            **_pm[int(meter)],
                            n_jobs=n_threads,
                            random_state=seed,
                            verbose=-1,
                            meter=int(meter),
                        )

                    model_factory = _tuned_lgb
                else:
                    def _tuned_cb(meter: int | None = None, _pm=dict(per_meter_params)) -> CatBoostModel:
                        assert meter is not None
                        return CatBoostModel(
                            **_pm[int(meter)],
                            thread_count=n_threads,
                            random_seed=seed,
                            verbose=0,
                            meter=int(meter),
                        )

                    model_factory = _tuned_cb
                protocol_tag = "selection_cv"
                used_es = True
            else:
                raise ValueError(f"Unhandled exp_id={exp_id!r}")

            if tune_only and exp_id not in ("D04", "D05"):
                print(f"  [{exp_id}] Skipping non-Optuna experiment under --tune-only.", flush=True)
                continue

            exp_fp = short_sha256(
                {
                    "exp_id": exp_id,
                    "profile": prof,
                    "dataset_fp": ds_fp["combined_sha256"],
                    "code_fp": code_fp["combined_sha256"],
                    "cfg_sha": cfg_sha,
                    "feature_kwargs": feature_kwargs,
                    "cleaning": "B05_hampel" if exp_id == "D03b" else "B05",
                    "per_meter_params": {str(k): v for k, v in per_meter_params.items()},
                }
            )
            ckpt_dir = cache_dir / "checkpoints" / "task_D" / exp_id
            print(
                f"\n--- Running {exp_id} ({protocol_tag}) | fp={exp_fp[:12]} ---",
                flush=True,
            )
            cv_res = run_cv_extended(
                loader,
                clean_fn=clean_fn,
                features_factory=fb_factory,
                model_factory=model_factory,
                checkpoint_dir=ckpt_dir,
                resume=bool(resume and not force),
                soft_rss_gib=soft_rss,
                hard_rss_gib=hard_rss,
                meter_list=meter_list,
                protocol_tag=protocol_tag,
                fingerprint=exp_fp,
                verbose=True,
            )

            oof_paths, bi_by_meter = _assemble_and_save_meter_oofs(
                exp_id, cfg, meter_list, ckpt_dir, oof_dir, cv_res, exp_fp
            )

            scores = cv_res["scores"]
            rm = scores["rmsle_masked"]
            ra = scores["rmsle_all_rows"]
            by_m = scores["rmsle_by_meter"]
            by_f = scores["rmsle_by_fold"]

            is_base = exp_id == "D00"
            if is_base:
                ref_rmsle = rm
                ref_meters = dict(by_m)
            dec = evaluate_decision(
                rm,
                ref_rmsle,
                by_m,
                ref_meters,
                sig_tol=sig_tol,
                is_baseline=is_base,
            )

            # Save best_params entry with confirmed CV fold best iterations (used by scripts/train.py).
            if m_type in ("lgbm", "catboost", "ridge"):
                bp_entries = {
                    str(m): {
                        "params": per_meter_params[m],
                        "best_iterations": bi_by_meter[str(m)]["fold_best_iterations"],
                        "mean_best_iteration": bi_by_meter[str(m)]["mean_best_iteration"],
                        "cv_rmsle_masked": by_m.get(str(m)),
                    }
                    for m in meter_list
                }
                _update_best_params_file(
                    best_params_json,
                    prof,
                    exp_id,
                    m_type,
                    bp_entries,
                    is_tuned=(exp_id in ("D04", "D05")),
                    source_note=source_note,
                )

            manifest_path = manifest_dir / f"{exp_id}_{prof}.json"
            artifact_paths = {
                "ablation_csv": str(ablation_csv),
                "details_csv": str(details_csv),
                "best_params_json": str(best_params_json),
                **{f"oof_m{k}" if k.isdigit() else k: v for k, v in oof_paths.items()},
                **optuna_artifacts,
            }
            write_manifest(
                exp_id=exp_id,
                phase="phase_04_task_D",
                description=desc,
                profile=prof,
                status="PASS",
                reference_id="D00" if not is_base else None,
                dataset_fp=ds_fp,
                code_version=code_fp,
                cfg_hash=cfg_sha,
                feature_schema={
                    "selected_meta": feat_meta,
                    "feature_kwargs": feature_kwargs,
                    "n_features": len(cv_res["feature_cols"]),
                    "feature_cols": cv_res["feature_cols"],
                    "categorical_cols": cv_res["categorical_cols"],
                },
                seed=seed,
                threads=n_threads,
                folds=list(range(C.N_FOLDS)),
                meters=meter_list,
                rows=scores["rows"],
                rmsle_masked=rm,
                rmsle_all_rows=ra,
                rmsle_by_meter=by_m,
                rmsle_by_fold=by_f,
                pooled_oof_rmsle=scores["pooled_oof_rmsle"],
                delta_vs_ref=dec["delta_vs_ref"],
                runtime_sec=cv_res["runtime_sec"],
                peak_ram_gib=cv_res["peak_ram_gib"],
                params={
                    "model_type": m_type,
                    "used_early_stopping": used_es,
                    "cleaning": "B05_hampel" if exp_id == "D03b" else "B05",
                    "source_note": source_note,
                    "weather_meta": w_meta,
                    "per_meter_params": {str(k): v for k, v in per_meter_params.items()},
                    "best_iterations_by_meter": bi_by_meter,
                    "decision_detail": dec,
                    "cleaning_summary": cv_res["cleaning_summary"],
                    "fold_details": cv_res["fold_details"],
                },
                decision=dec["decision"],
                artifact_paths=artifact_paths,
                protocol_tag=protocol_tag,
                notes=(
                    "Outer-validation early stopping used -> selection_cv (optimistic bias, DEC-006)."
                    if used_es
                    else "No outer-validation early stopping (reference_cv)."
                ),
                output_path=manifest_path,
            )

            contract_row = {
                "exp_id": exp_id,
                "description": desc,
                "rmsle": round(float(rm), 6) if rm is not None else np.nan,
                "rmsle_all_rows": round(float(ra), 6) if ra is not None else np.nan,
                "delta_vs_base": (
                    round(float(dec["delta_vs_ref"]), 6)
                    if dec["delta_vs_ref"] is not None
                    else np.nan
                ),
                "decision": dec["decision"],
                "runtime_min": round(float(cv_res["runtime_min"]), 4),
            }
            details_row = {
                "exp_id": exp_id,
                "model_type": m_type,
                "description": desc,
                "rmsle": rm,
                "rmsle_all_rows": ra,
                "pooled_oof_rmsle": scores["pooled_oof_rmsle"],
                "rmsle_meter0": by_m.get("0"),
                "rmsle_meter1": by_m.get("1"),
                "rmsle_meter2": by_m.get("2"),
                "rmsle_meter3": by_m.get("3"),
                "rmsle_fold0": by_f.get("0"),
                "rmsle_fold1": by_f.get("1"),
                "rmsle_fold2": by_f.get("2"),
                "rmsle_fold3": by_f.get("3"),
                "delta_vs_base": dec["delta_vs_ref"],
                "meters_not_worse": dec["meters_not_worse"],
                "significant_0005": dec["significant_0005"],
                "decision": dec["decision"],
                "runtime_min": cv_res["runtime_min"],
                "runtime_sec": cv_res["runtime_sec"],
                "n_features": len(cv_res["feature_cols"]),
                "removed_pct_all": cv_res["cleaning_summary"]["removed_pct_all"],
                "rows_total": scores["rows"]["total"],
                "rows_masked_kept": scores["rows"]["masked_kept"],
                "mean_best_iter_m0": bi_by_meter.get("0", {}).get("mean_best_iteration"),
                "mean_best_iter_m1": bi_by_meter.get("1", {}).get("mean_best_iteration"),
                "mean_best_iter_m2": bi_by_meter.get("2", {}).get("mean_best_iteration"),
                "mean_best_iter_m3": bi_by_meter.get("3", {}).get("mean_best_iteration"),
                "used_early_stopping": used_es,
                "protocol_tag": protocol_tag,
                "profile": prof,
                "peak_ram_gib": cv_res["peak_ram_gib"],
                "manifest_path": str(manifest_path),
            }
            upsert_ablation_row(
                ablation_csv,
                contract_row,
                details_csv_path=details_csv,
                details_dict=details_row,
                details_columns=DETAILS_COLUMNS,
            )

            print(
                f"  [{exp_id}] rmsle={rm:.6f} | all_rows={ra:.6f} | "
                f"delta={dec['delta_vs_ref'] if dec['delta_vs_ref'] is not None else float('nan'):+.6f} | "
                f"decision={dec['decision']} | {cv_res['runtime_sec']:.1f}s | "
                f"peak_ram={cv_res['peak_ram_gib']:.2f} GiB",
                flush=True,
            )
            summary[exp_id] = {
                "status": "PASS",
                "rmsle_masked": rm,
                "rmsle_all_rows": ra,
                "delta_vs_base": dec["delta_vs_ref"],
                "decision": dec["decision"],
                "protocol_tag": protocol_tag,
                "manifest_path": str(manifest_path),
            }
            release_memory()

        del weather_feat
        release_memory()

    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Task D model comparison & Optuna hyperparameter tuning runner."
    )
    parser.add_argument(
        "--profile",
        required=True,
        choices=["smoke", "standard", "full"],
        help="Execution profile (selects configs/<profile>.yaml and output scoping).",
    )
    parser.add_argument(
        "--exps",
        default=",".join(DEFAULT_TASK_D_EXPS),
        help=(
            "Comma-separated experiments from {D00,D01,D02,D03,D03b,D04,D05} or 'all' "
            "(default: D00,D01,D02,D03,D04,D05). D03b requires explicit selection (DEC-013)."
        ),
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Optuna target trial count per meter for D04/D05 (overrides YAML).",
    )
    parser.add_argument(
        "--timeout-min",
        type=float,
        default=None,
        help="Optuna timeout per meter in minutes for D04/D05 (overrides YAML).",
    )
    parser.add_argument(
        "--tune-folds",
        default="0,1,2,3",
        help="Comma-separated CV folds used inside Optuna objective (default: 0,1,2,3).",
    )
    parser.add_argument(
        "--meters",
        default=None,
        help="Comma-separated meter IDs subset of 0,1,2,3 (default: profile config).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume compatible fold checkpoints and existing Optuna SQLite studies.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Ignore checkpoints and rebuild Optuna studies from scratch.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU thread cap for GBDT models (clamped to profile threads_max_exclusive).",
    )
    parser.add_argument(
        "--tune-only",
        action="store_true",
        default=False,
        help="Run Optuna tuning (D04/D05) and export best_params without confirmation CV.",
    )
    parser.add_argument(
        "--eval-params",
        default=None,
        help="Path to pre-tuned best_params JSON (e.g. standard) to confirm directly via CV.",
    )
    parser.add_argument(
        "--lock",
        action="store_true",
        default=False,
        help="Force acquiring logs/.heavy_job.lock even on smoke profile.",
    )
    parser.add_argument(
        "--lgbm-n-estimators",
        type=int,
        default=None,
        help="Optional override for D01 LGBMModel n_estimators.",
    )
    parser.add_argument(
        "--ridge-alpha",
        type=float,
        default=None,
        help="Optional override for D03/D03b RidgeModel alpha.",
    )
    parser.add_argument(
        "--cb-iterations",
        type=int,
        default=None,
        help="Optional override for D02 CatBoostModel iterations.",
    )
    parser.add_argument(
        "--cb-lr",
        type=float,
        default=None,
        help="Optional override for D02 CatBoostModel learning_rate.",
    )
    parser.add_argument(
        "--cb-depth",
        type=int,
        default=None,
        help="Optional override for D02 CatBoostModel depth.",
    )
    parser.add_argument(
        "--cb-border-count",
        type=int,
        default=None,
        help="Optional CatBoost CPU border_count passed via extra_params for D02.",
    )
    parser.add_argument(
        "--cb-max-ctr-complexity",
        type=int,
        default=None,
        help="Optional CatBoost CPU max_ctr_complexity passed via extra_params for D02.",
    )
    parser.add_argument(
        "--tune-max-iters",
        type=int,
        default=None,
        help="Optional n_estimators/iterations ceiling during Optuna screening (D04/D05).",
    )
    parser.add_argument(
        "--tune-es-rounds",
        type=int,
        default=None,
        help="Optional early_stopping_rounds during Optuna screening (D04/D05).",
    )
    parser.add_argument(
        "--timeout-by-meter",
        default=None,
        help="Optional per-meter Optuna timeout in minutes (e.g. '0:10,1:7,2:6,3:6').",
    )
    parser.add_argument(
        "--eval-iters",
        default=None,
        help="Optional scalar or per-meter ceiling for --eval-params (e.g. '3000' or '0:800,1:1000,2:1000,3:1000').",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.tune_only and args.eval_params is not None:
        raise ValueError("Cannot combine --tune-only with --eval-params.")
    exps = _parse_exps(args.exps)
    t_folds = _parse_folds(args.tune_folds)
    meters = parse_meters_arg(args.meters) if args.meters is not None else None
    timeout_map = _parse_meter_num_spec(args.timeout_by_meter, cast=float)
    eval_iters_map = _parse_meter_num_spec(args.eval_iters, cast=int)
    run_task_d(
        args.profile,
        exps=exps,
        meters=meters,
        trials_override=args.trials,
        timeout_min_override=args.timeout_min,
        tune_folds=t_folds,
        resume=args.resume,
        force=args.force,
        threads_override=args.threads,
        tune_only=args.tune_only,
        eval_params_path=args.eval_params,
        force_lock=args.lock,
        lgbm_n_estimators=args.lgbm_n_estimators,
        ridge_alpha=args.ridge_alpha,
        cb_iterations=args.cb_iterations,
        cb_lr=args.cb_lr,
        cb_depth=args.cb_depth,
        cb_border_count=args.cb_border_count,
        cb_max_ctr_complexity=args.cb_max_ctr_complexity,
        tune_max_iters=args.tune_max_iters,
        tune_es_rounds=args.tune_es_rounds,
        timeout_by_meter_min=timeout_map,
        eval_iters_map=eval_iters_map,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
