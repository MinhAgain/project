"""Phase 04/05 evaluation: OOF ensemble blending (D06), pipeline ablations,
diagnostic temporal holdout (T1-9 -> T10-12), and residual/error analysis.

Usage:
    python -m scripts.evaluate --profile smoke --candidates D01,D02,D03,D04,D05
    python -m scripts.evaluate --profile full --candidates D01,D02,D03,D04,D05 --resume
    python -m scripts.evaluate --profile full --skip-ablations --skip-temporal

Protocol honesty (`DEC-006`, `DEC-011`, `DEC-024`):
    - `optimize_blend_weights` on full OOF is ALWAYS tagged `selection_cv` (optimistic).
    - `cross_fitted_blend_weights` evaluates fold-wise out-of-fold simplex weights —
      cross-fitted at the ensemble-weighting layer (layer 8) over `selection_cv` base OOFs;
      it removes same-OOF weight-fit optimism ONLY and is NOT fully nested independent CV
      (upstream layers 1–7 remain non-nested; see `DEC-024`).
    - Selection gate (`DEC-006`/`DEC-024`): if blending does not strictly improve over the best single
      candidate for a meter on cross-fitted OOF RMSLE, the single best model is selected.
    - Pipeline ablations (`NO_A`, `NO_B`, `NO_C`, `NO_D`) are Conditional LOCO sensitivity
      checks (non-causal; fixed tuned hyperparameters/mean weights and protocol differences
      documented in `DEC-024`), NOT causal component attributions.
    - Temporal evaluation (`T1-9 -> T10-12`) is explicitly labeled `DIAGNOSTIC`
      (`diagnostic_temporal_holdout`) whenever features/params/weights used full-2016 CV.
"""

from __future__ import annotations

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from src import config as C
from src.cleaning import make_clean_mask
from src.common import BasicFeatures, eval_mask, fold_id
from src.evaluation import (
    evaluate_decision,
    run_cv_extended,
    run_temporal_eval,
    upsert_ablation_row,
)
from src.features import DEFAULT_BASE_TEMP_C
from src.models import (
    MODEL_REGISTRY,
    EnsembleModel,
    assert_finite_predictions,
    cross_fitted_blend_weights,
    optimize_blend_weights,
    validate_weights,
)
from src.pipeline import (
    infer_model_type,
    load_best_params,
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
    apply_thread_caps,
    assert_not_protected_path,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_npy,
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

DEFAULT_CANDIDATES: tuple[str, ...] = ("D01", "D02", "D03", "D04", "D05")
QUANTILE_PROBS: tuple[float, ...] = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)

D_DETAILS_COLUMNS: list[str] = [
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
    "delta_vs_best_single",
    "meters_not_worse",
    "significant_0005",
    "decision",
    "runtime_min",
    "runtime_sec",
    "n_features",
    "rows_total",
    "rows_masked_kept",
    "used_early_stopping",
    "protocol_tag",
    "profile",
    "peak_ram_gib",
    "manifest_path",
]

PIPE_DETAILS_COLUMNS: list[str] = [
    "exp_id",
    "component_removed",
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
    "decision",
    "runtime_min",
    "runtime_sec",
    "n_features",
    "removed_pct_all",
    "confounders",
    "protocol_tag",
    "profile",
    "peak_ram_gib",
    "manifest_path",
]

CV_RESULTS_COLUMNS: list[str] = [
    "exp_id",
    "model_type",
    "description",
    "rmsle_masked",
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
    "rows_total",
    "rows_masked_kept",
    "rows_masked_excluded",
    "runtime_sec",
    "n_features",
    "peak_ram_gib",
    "protocol_tag",
    "profile",
]


def _b05_clean_fn(df: pd.DataFrame) -> np.ndarray:
    return make_clean_mask(
        df,
        use_site0_error=True,
        use_flatline=False,
        use_site_zero_outage=True,
        use_hampel=False,
    )


def _rmse(sse: float, count: int) -> float | None:
    if count <= 0:
        return None
    return float(np.sqrt(max(0.0, sse / float(count))))


def _make_basic_model_factory(n_estimators: int, n_jobs: int, seed: int) -> type:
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
            self.model.fit(
                X, y_log, categorical_feature=list(categorical_cols) if categorical_cols else []
            )
            self.best_iteration_ = int(n_estimators)
            return self

        def predict(self, X):
            return assert_finite_predictions(
                self.model.predict(X, num_threads=int(n_jobs)), context="BasicModel.predict"
            )

    return _ThreadCappedBasicModel


def _load_oof_meta(oof_dir: Path, exp_id: str) -> dict[str, Any]:
    p = oof_dir / f"{exp_id}_best_iterations.json"
    if p.is_file():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _load_verified_meter_oof(
    oof_dir: Path, exp_id: str, meter: int, expected_len: int
) -> np.ndarray:
    p = oof_dir / f"{exp_id}_m{meter}_oof.npy"
    if not p.is_file():
        raise FileNotFoundError(f"Missing OOF array: {p}")
    arr = assert_finite_predictions(np.load(p), context=f"oof[{exp_id},m{meter}]")
    if len(arr) != expected_len:
        raise ValueError(
            f"OOF length mismatch for {exp_id} meter={meter}: got {len(arr):,}, "
            f"expected {expected_len:,}."
        )
    if np.any(arr < 0.0):
        raise ValueError(
            f"Negative OOF log1p prediction detected in {p} (min={float(arr.min()):.6g})."
        )
    return arr


def _make_empty_accum(meters: list[int]) -> dict[str, Any]:
    return {
        "sse_m": 0.0,
        "n_m": 0,
        "sse_a": 0.0,
        "n_a": 0,
        "m_sse_m": {m: 0.0 for m in meters},
        "m_n_m": {m: 0 for m in meters},
        "m_sse_a": {m: 0.0 for m in meters},
        "m_n_a": {m: 0 for m in meters},
        "f_sse_m": {k: 0.0 for k in range(C.N_FOLDS)},
        "f_n_m": {k: 0 for k in range(C.N_FOLDS)},
    }


def _update_accum(
    acc: dict[str, Any],
    meter: int,
    y_m: np.ndarray,
    pred_m: np.ndarray,
    keep_m: np.ndarray,
    folds_m: np.ndarray,
) -> None:
    diff = pred_m - y_m
    sq = diff * diff
    sse_a = float(np.sum(sq))
    n_a = int(len(y_m))
    sq_k = sq[keep_m]
    sse_m = float(np.sum(sq_k))
    n_m = int(np.count_nonzero(keep_m))

    acc["sse_m"] += sse_m
    acc["n_m"] += n_m
    acc["sse_a"] += sse_a
    acc["n_a"] += n_a
    acc["m_sse_m"][meter] += sse_m
    acc["m_n_m"][meter] += n_m
    acc["m_sse_a"][meter] += sse_a
    acc["m_n_a"][meter] += n_a

    for k in range(C.N_FOLDS):
        fk = (folds_m == k) & keep_m
        cnt_f = int(np.count_nonzero(fk))
        if cnt_f > 0:
            acc["f_sse_m"][k] += float(np.sum(sq[fk]))
            acc["f_n_m"][k] += cnt_f


def _finalize_accum(acc: dict[str, Any]) -> dict[str, Any]:
    rm = _rmse(acc["sse_m"], acc["n_m"])
    ra = _rmse(acc["sse_a"], acc["n_a"])
    by_m = {str(m): _rmse(acc["m_sse_m"].get(m, 0.0), acc["m_n_m"].get(m, 0)) for m in range(4)}
    by_f = {str(k): _rmse(acc["f_sse_m"][k], acc["f_n_m"][k]) for k in range(C.N_FOLDS)}
    return {
        "rmsle_masked": rm,
        "rmsle_all_rows": ra,
        "pooled_oof_rmsle": rm,
        "rmsle_by_meter": by_m,
        "rmsle_by_fold": by_f,
        "rows_total": int(acc["n_a"]),
        "rows_masked_kept": int(acc["n_m"]),
        "rows_masked_excluded": int(acc["n_a"] - acc["n_m"]),
    }


# ---------------------------------------------------------------------------
# Step 1: Ensemble blending & cv_results.csv (`D06`)
# ---------------------------------------------------------------------------


def _prune_simplex_weights(
    w_dict: dict[str, float], threshold: float
) -> dict[str, float]:
    """Zero weights `< threshold` and renormalize onto the unit simplex (`DEC-022`)."""
    names = list(w_dict.keys())
    if threshold <= 0.0:
        out = {k: float(w_dict[k]) for k in names}
        validate_weights([out[k] for k in names], len(names), tol=1e-9)
        return out
    kept = {k: (float(w_dict[k]) if float(w_dict[k]) >= threshold else 0.0) for k in names}
    total = float(sum(kept.values()))
    if total <= 0.0:
        best_k = max(names, key=lambda k: float(w_dict[k]))
        kept = {k: (1.0 if k == best_k else 0.0) for k in names}
        total = 1.0
    out = {k: (kept[k] / total if kept[k] > 0.0 else 0.0) for k in names}
    validate_weights([out[k] for k in names], len(names), tol=1e-9)
    return out


def evaluate_blends(
    cfg: dict[str, Any],
    *,
    candidates: list[str],
    meters: list[int],
    ds_fp: dict[str, Any],
    code_fp: dict[str, Any],
    cfg_sha: str,
    feat_meta: dict[str, Any],
    n_threads: int,
    weight_prune_threshold: float = 0.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate single candidates, equal, `selection_cv`, and cross-fitted OOF blends."""
    t0 = time.perf_counter()
    prof = str(cfg["profile"])
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    oof_dir = cache_dir / "oof"
    results_dir = resolve_path(cfg["paths"].get("results_dir", "results"))
    manifest_dir = resolve_path(cfg["paths"].get("manifests_dir", "artifacts/manifests"))
    sig_tol = float(cfg.get("cv", {}).get("sig_tol", 0.0005))
    seed = int(cfg.get("resources", {}).get("seed", C.SEED))

    # Determine which candidates exist across all active meters.
    available: list[str] = []
    missing_cands: dict[str, list[int]] = {}
    for c in candidates:
        miss = [m for m in meters if not (oof_dir / f"{c}_m{m}_oof.npy").is_file()]
        if miss:
            missing_cands[c] = miss
        else:
            available.append(c)

    if not available:
        raise FileNotFoundError(
            f"No complete candidate OOF arrays found in {oof_dir} for candidates={candidates}, "
            f"meters={meters}. Missing: {missing_cands}. Run `scripts.task_D` first."
        )
    if missing_cands:
        print(
            f"  [EVAL] Note: skipping incomplete candidates {missing_cands}; "
            f"evaluating complete candidates={available}.",
            flush=True,
        )

    has_d00 = all((oof_dir / f"D00_m{m}_oof.npy").is_file() for m in meters)
    meta_cache = {c: _load_oof_meta(oof_dir, c) for c in (["D00"] if has_d00 else []) + available}

    cand_accums = {c: _make_empty_accum(meters) for c in available}
    d00_accum = _make_empty_accum(meters) if has_d00 else None
    eq_accum = _make_empty_accum(meters)
    selcv_accum = _make_empty_accum(meters)
    cf_accum = _make_empty_accum(meters)
    final_accum = _make_empty_accum(meters)

    by_meter_weights: dict[str, Any] = {}
    d06_oof_paths: dict[str, str] = {}

    for m in meters:
        pq_path = cache_dir / f"train_base_a09_m{m}.parquet"
        meta_df = pd.read_parquet(
            pq_path, columns=["site_id", "meter", "timestamp", "meter_reading"]
        )
        n_m = len(meta_df)
        ts = pd.to_datetime(meta_df["timestamp"]).dt.as_unit("ns")
        folds_m = fold_id(ts)
        keep_m = eval_mask(meta_df.assign(timestamp=ts))
        y_m = np.log1p(meta_df["meter_reading"].to_numpy(dtype=np.float64))

        if d00_accum is not None:
            p_d00 = _load_verified_meter_oof(oof_dir, "D00", m, n_m)
            _update_accum(d00_accum, m, y_m, p_d00, keep_m, folds_m)
            del p_d00

        oof_dict: dict[str, np.ndarray] = {}
        single_scores: dict[str, float] = {}
        for c in available:
            arr = _load_verified_meter_oof(oof_dir, c, m, n_m)
            oof_dict[c] = arr
            _update_accum(cand_accums[c], m, y_m, arr, keep_m, folds_m)
            diff_k = arr[keep_m] - y_m[keep_m]
            single_scores[c] = float(np.sqrt(np.mean(diff_k * diff_k)))

        best_single_exp = min(available, key=lambda k: single_scores[k])
        best_single_rmsle = single_scores[best_single_exp]

        # 1) Equal-weight blend
        k_cands = len(available)
        eq_w = {c: 1.0 / k_cands for c in available}
        pred_eq = np.zeros(n_m, dtype=np.float64)
        for c, w in eq_w.items():
            pred_eq += w * oof_dict[c]
        pred_eq = np.clip(assert_finite_predictions(pred_eq, f"eq_blend_m{m}"), 0.0, None)
        _update_accum(eq_accum, m, y_m, pred_eq, keep_m, folds_m)
        eq_rmsle = float(np.sqrt(np.mean((pred_eq[keep_m] - y_m[keep_m]) ** 2)))
        del pred_eq

        # 2) Same-OOF optimized blend (`selection_cv` — optimistic!)
        raw_selcv_w, raw_selcv_rmsle = optimize_blend_weights(oof_dict, y_m, mask=keep_m)
        selcv_w = _prune_simplex_weights(raw_selcv_w, float(weight_prune_threshold))
        pred_selcv = np.zeros(n_m, dtype=np.float64)
        for c, w in selcv_w.items():
            if w > 0.0:
                pred_selcv += w * oof_dict[c]
        pred_selcv = np.clip(assert_finite_predictions(pred_selcv, f"selcv_m{m}"), 0.0, None)
        selcv_rmsle = float(np.sqrt(np.mean((pred_selcv[keep_m] - y_m[keep_m]) ** 2)))
        _update_accum(selcv_accum, m, y_m, pred_selcv, keep_m, folds_m)

        # 3) Cross-fitted blend weights at the ensemble-weighting layer (layer 8)
        #    over selection_cv base OOFs — NOT fully nested independent CV (REV-02 / DEC-024).
        raw_cf_pred, raw_cf_per_fold_w, raw_cf_mean_w = cross_fitted_blend_weights(
            oof_dict, y_m, folds_m, mask=keep_m
        )
        raw_cf_pred = np.clip(assert_finite_predictions(raw_cf_pred, f"cf_raw_m{m}"), 0.0, None)
        raw_cf_rmsle = float(np.sqrt(np.mean((raw_cf_pred[keep_m] - y_m[keep_m]) ** 2)))

        if float(weight_prune_threshold) > 0.0:
            cf_per_fold_w = {
                int(k): _prune_simplex_weights(fw, float(weight_prune_threshold))
                for k, fw in raw_cf_per_fold_w.items()
            }
            cf_pred = np.zeros(n_m, dtype=np.float64)
            for k, fw in cf_per_fold_w.items():
                idx = np.flatnonzero(folds_m == k)
                if len(idx) == 0:
                    continue
                acc_k = np.zeros(len(idx), dtype=np.float64)
                for c, w in fw.items():
                    if w > 0.0:
                        acc_k += w * oof_dict[c][idx]
                cf_pred[idx] = acc_k
            cf_pred = np.clip(assert_finite_predictions(cf_pred, f"cf_blend_m{m}"), 0.0, None)
            u_folds = sorted(cf_per_fold_w.keys())
            avg_w = {
                c: float(np.mean([cf_per_fold_w[k][c] for k in u_folds]))
                for c in available
            }
            cf_mean_w = _prune_simplex_weights(avg_w, float(weight_prune_threshold))
        else:
            cf_per_fold_w = raw_cf_per_fold_w
            cf_mean_w = raw_cf_mean_w
            cf_pred = raw_cf_pred
        del raw_cf_pred

        _update_accum(cf_accum, m, y_m, cf_pred, keep_m, folds_m)
        cf_rmsle = float(np.sqrt(np.mean((cf_pred[keep_m] - y_m[keep_m]) ** 2)))

        # Selection policy (DEC-006/DEC-024): pick single best if cross-fitted blend does not improve.
        if k_cands >= 2 and cf_rmsle < best_single_rmsle:
            selected_mode = "cross_fitted_mean_blend"
            selected_w = dict(cf_mean_w)
            selected_oof = cf_pred
            selected_rmsle = cf_rmsle
        else:
            selected_mode = "single_best"
            selected_w = {c: (1.0 if c == best_single_exp else 0.0) for c in available}
            selected_oof = oof_dict[best_single_exp].copy()
            selected_rmsle = best_single_rmsle

        validate_weights([selected_w[c] for c in available], len(available), tol=1e-9)
        _update_accum(final_accum, m, y_m, selected_oof, keep_m, folds_m)

        # Save atomic OOF arrays for D06 (selected) and D06_selcv (transparent reference).
        p_d06 = oof_dir / f"D06_m{m}_oof.npy"
        p_sel = oof_dir / f"D06_selcv_m{m}_oof.npy"
        atomic_write_npy(p_d06, selected_oof)
        atomic_write_npy(p_sel, pred_selcv)
        d06_oof_paths[f"oof_m{m}"] = str(p_d06)
        d06_oof_paths[f"oof_selcv_m{m}"] = str(p_sel)

        comp_meta = {
            c: {
                "source_exp": c,
                "model_type": infer_model_type(c, meta_cache.get(c)),
            }
            for c in available
        }
        by_meter_weights[str(m)] = {
            "n_rows": n_m,
            "n_masked_kept": int(np.count_nonzero(keep_m)),
            "candidates": available,
            "component_meta": comp_meta,
            "single_candidate_rmsle": single_scores,
            "best_single_exp": best_single_exp,
            "best_single_rmsle": best_single_rmsle,
            "equal_weights": eq_w,
            "equal_blend_rmsle": eq_rmsle,
            "selection_cv_weights": selcv_w,
            "selection_cv_rmsle": selcv_rmsle,
            "selection_cv_note": "Optimistic same-OOF weight fit (DEC-006).",
            "cross_fitted_per_fold_weights": {str(k): v for k, v in cf_per_fold_w.items()},
            "cross_fitted_mean_weights": cf_mean_w,
            "cross_fitted_rmsle": cf_rmsle,
            "raw_unpruned_weights": {
                "selection_cv": raw_selcv_w,
                "selection_cv_rmsle": raw_selcv_rmsle,
                "cross_fitted_per_fold": {str(k): v for k, v in raw_cf_per_fold_w.items()},
                "cross_fitted_mean": raw_cf_mean_w,
                "cross_fitted_rmsle": raw_cf_rmsle,
            },
            "pruned_weights": {
                "prune_threshold": float(weight_prune_threshold),
                "decision_ref": "DEC-022" if float(weight_prune_threshold) > 0.0 else None,
                "selection_cv": selcv_w,
                "cross_fitted_per_fold": {str(k): v for k, v in cf_per_fold_w.items()},
                "cross_fitted_mean": cf_mean_w,
                "selected_weights": selected_w,
                "selected_active_weights": {k: v for k, v in selected_w.items() if v > 0.0},
            },
            "delta_cf_vs_best_single": cf_rmsle - best_single_rmsle,
            "delta_selcv_vs_best_single": selcv_rmsle - best_single_rmsle,
            "selected_mode": selected_mode,
            "selected_weights": selected_w,
            "selected_active_weights": {k: v for k, v in selected_w.items() if v > 0.0},
            "selected_oof_rmsle": selected_rmsle,
        }
        print(
            f"  [BLEND m{m}] best_single={best_single_exp}({best_single_rmsle:.6f}) | "
            f"eq={eq_rmsle:.6f} | sel_cv={selcv_rmsle:.6f} | cf={cf_rmsle:.6f} | "
            f"selected={selected_mode} {by_meter_weights[str(m)]['selected_active_weights']}",
            flush=True,
        )
        del meta_df, ts, folds_m, keep_m, y_m, oof_dict, pred_selcv, cf_pred, selected_oof
        release_memory()

    cand_stats = {c: _finalize_accum(cand_accums[c]) for c in available}
    d00_stats = _finalize_accum(d00_accum) if d00_accum is not None else None
    eq_stats = _finalize_accum(eq_accum)
    selcv_stats = _finalize_accum(selcv_accum)
    cf_stats = _finalize_accum(cf_accum)
    final_stats = _finalize_accum(final_accum)

    best_single_global_exp = min(available, key=lambda c: float(cand_stats[c]["rmsle_masked"]))
    best_single_global_rmsle = float(cand_stats[best_single_global_exp]["rmsle_masked"])

    dt = float(time.perf_counter() - t0)
    ew_path = scoped_result_path(results_dir, "ensemble_weights", prof, ".json")
    ew_payload = {
        "schema_version": "1.0",
        "profile": prof,
        "candidates": available,
        "missing_candidates": missing_cands,
        "prune_threshold": float(weight_prune_threshold),
        "decision_ref": "DEC-022" if float(weight_prune_threshold) > 0.0 else None,
        "total_active_components": sum(
            len(v["selected_active_weights"]) for v in by_meter_weights.values()
        ),
        "selection_rule": (
            "Per meter: select cross_fitted_mean_blend iff cross_fitted_rmsle < best_single_rmsle; "
            "otherwise select single_best (weight=1.0). Both raw unpruned and threshold-pruned "
            f"(thr={float(weight_prune_threshold):g}) simplex weights are stored alongside "
            "selection_cv (optimistic same-OOF) and cross_fitted (cross-fitted at the "
            "ensemble-weighting layer over selection_cv base OOFs — NOT fully nested independent CV) "
            "weights (DEC-006, DEC-022, DEC-024)."
        ),
        "pooled_summary": {
            "d00_baseline": d00_stats,
            "best_single_global_exp": best_single_global_exp,
            "best_single_global": cand_stats[best_single_global_exp],
            "equal_blend": eq_stats,
            "selection_cv_blend": selcv_stats,
            "cross_fitted_blend": cf_stats,
            "selected_final_d06": final_stats,
        },
        "by_meter": by_meter_weights,
        "runtime_sec": round(dt, 3),
        "updated_at_utc": utc_now_iso(),
    }
    atomic_write_json(ew_path, ew_payload)

    # Upsert D06 into ablation_D[_<profile>].csv (+ _details.csv)
    ablation_csv = scoped_result_path(results_dir, "ablation_D", prof, ".csv")
    details_csv = scoped_result_path(results_dir, "ablation_D_details", prof, ".csv")
    ref_rmsle = d00_stats["rmsle_masked"] if d00_stats is not None else None
    ref_meters = d00_stats["rmsle_by_meter"] if d00_stats is not None else None
    if ref_rmsle is None and details_csv.is_file():
        prev_df = pd.read_csv(details_csv)
        sub0 = prev_df[prev_df["exp_id"].astype(str) == "D00"]
        if not sub0.empty:
            r0 = sub0.iloc[0]
            ref_rmsle = float(r0["rmsle"]) if pd.notna(r0["rmsle"]) else None
            ref_meters = {
                str(m): (float(r0[f"rmsle_meter{m}"]) if pd.notna(r0.get(f"rmsle_meter{m}")) else None)
                for m in range(4)
            }

    dec = evaluate_decision(
        final_stats["rmsle_masked"],
        ref_rmsle,
        final_stats["rmsle_by_meter"],
        ref_meters,
        sig_tol=sig_tol,
        is_baseline=False,
    )
    delta_vs_best_single = (
        float(final_stats["rmsle_masked"]) - best_single_global_rmsle
        if final_stats["rmsle_masked"] is not None
        else None
    )
    d06_desc = (
        f"Per-meter selected ensemble / best-single (cross-fitted OOF gate over {','.join(available)}; "
        + (f"prune_thr={float(weight_prune_threshold):g} DEC-022; " if float(weight_prune_threshold) > 0.0 else "")
        + f"sel_cv={selcv_stats['rmsle_masked']:.6f})"
    )
    d06_manifest = manifest_dir / f"D06_{prof}.json"
    write_manifest(
        exp_id="D06",
        phase="phase_04_ensemble",
        description=d06_desc,
        profile=prof,
        status="PASS",
        reference_id="D00" if ref_rmsle is not None else best_single_global_exp,
        dataset_fp=ds_fp,
        code_version=code_fp,
        cfg_hash=cfg_sha,
        feature_schema={"selected_meta": feat_meta, "n_features": feat_meta["n_features"]},
        seed=seed,
        threads=n_threads,
        folds=list(range(C.N_FOLDS)),
        meters=meters,
        rows={
            "total": final_stats["rows_total"],
            "masked_kept": final_stats["rows_masked_kept"],
            "masked_excluded": final_stats["rows_masked_excluded"],
        },
        rmsle_masked=final_stats["rmsle_masked"],
        rmsle_all_rows=final_stats["rmsle_all_rows"],
        rmsle_by_meter=final_stats["rmsle_by_meter"],
        rmsle_by_fold=final_stats["rmsle_by_fold"],
        pooled_oof_rmsle=final_stats["pooled_oof_rmsle"],
        delta_vs_ref=dec["delta_vs_ref"],
        runtime_sec=dt,
        peak_ram_gib=get_peak_ram_gib(),
        params={
            "candidates": available,
            "prune_threshold": float(weight_prune_threshold),
            "decision_ref": "DEC-022" if float(weight_prune_threshold) > 0.0 else None,
            "total_active_components": ew_payload["total_active_components"],
            "best_single_global_exp": best_single_global_exp,
            "best_single_global_rmsle": best_single_global_rmsle,
            "delta_vs_best_single": delta_vs_best_single,
            "equal_blend_rmsle": eq_stats["rmsle_masked"],
            "selection_cv_blend_rmsle": selcv_stats["rmsle_masked"],
            "cross_fitted_blend_rmsle": cf_stats["rmsle_masked"],
            "by_meter_selection": {
                k: {
                    "selected_mode": v["selected_mode"],
                    "selected_active_weights": v["selected_active_weights"],
                    "best_single_exp": v["best_single_exp"],
                    "best_single_rmsle": v["best_single_rmsle"],
                    "cross_fitted_rmsle": v["cross_fitted_rmsle"],
                    "selection_cv_rmsle": v["selection_cv_rmsle"],
                }
                for k, v in by_meter_weights.items()
            },
            "decision_detail": dec,
        },
        decision=dec["decision"],
        artifact_paths={
            "ensemble_weights_json": str(ew_path),
            "ablation_csv": str(ablation_csv),
            "details_csv": str(details_csv),
            **d06_oof_paths,
        },
        protocol_tag="selection_cv_cross_fitted_weights",
        notes=(
            "Blend weights are cross-fitted at the ensemble-weighting layer (layer 8) across folds "
            "to remove same-OOF weight optimism, over selection_cv base OOFs (upstream layers 1-7 "
            "remain non-nested; NOT fully nested independent CV — DEC-006, DEC-024)."
        ),
        output_path=d06_manifest,
    )

    upsert_ablation_row(
        ablation_csv,
        {
            "exp_id": "D06",
            "description": d06_desc,
            "rmsle": round(float(final_stats["rmsle_masked"]), 6),
            "rmsle_all_rows": round(float(final_stats["rmsle_all_rows"]), 6),
            "delta_vs_base": (
                round(float(dec["delta_vs_ref"]), 6)
                if dec["delta_vs_ref"] is not None
                else np.nan
            ),
            "decision": dec["decision"],
            "runtime_min": round(dt / 60.0, 4),
        },
        details_csv_path=details_csv,
        details_dict={
            "exp_id": "D06",
            "model_type": "ensemble",
            "description": d06_desc,
            "rmsle": final_stats["rmsle_masked"],
            "rmsle_all_rows": final_stats["rmsle_all_rows"],
            "pooled_oof_rmsle": final_stats["pooled_oof_rmsle"],
            "rmsle_meter0": final_stats["rmsle_by_meter"].get("0"),
            "rmsle_meter1": final_stats["rmsle_by_meter"].get("1"),
            "rmsle_meter2": final_stats["rmsle_by_meter"].get("2"),
            "rmsle_meter3": final_stats["rmsle_by_meter"].get("3"),
            "rmsle_fold0": final_stats["rmsle_by_fold"].get("0"),
            "rmsle_fold1": final_stats["rmsle_by_fold"].get("1"),
            "rmsle_fold2": final_stats["rmsle_by_fold"].get("2"),
            "rmsle_fold3": final_stats["rmsle_by_fold"].get("3"),
            "delta_vs_base": dec["delta_vs_ref"],
            "delta_vs_best_single": delta_vs_best_single,
            "meters_not_worse": dec["meters_not_worse"],
            "significant_0005": dec["significant_0005"],
            "decision": dec["decision"],
            "runtime_min": round(dt / 60.0, 4),
            "runtime_sec": round(dt, 3),
            "n_features": feat_meta["n_features"],
            "rows_total": final_stats["rows_total"],
            "rows_masked_kept": final_stats["rows_masked_kept"],
            "used_early_stopping": True,
            "protocol_tag": "selection_cv_cross_fitted_weights",
            "profile": prof,
            "peak_ram_gib": round(get_peak_ram_gib(), 4),
            "manifest_path": str(d06_manifest),
        },
        details_columns=D_DETAILS_COLUMNS,
    )

    # Write consolidated `results/cv_results[_<profile>].csv`
    cv_rows: list[dict[str, Any]] = []

    def _to_cv_row(
        eid: str, mtype: str, desc_s: str, st: dict[str, Any], ptag: str, meta_d: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        md = meta_d or {}
        return {
            "exp_id": eid,
            "model_type": mtype,
            "description": desc_s,
            "rmsle_masked": st["rmsle_masked"],
            "rmsle_all_rows": st["rmsle_all_rows"],
            "pooled_oof_rmsle": st["pooled_oof_rmsle"],
            "rmsle_meter0": st["rmsle_by_meter"].get("0"),
            "rmsle_meter1": st["rmsle_by_meter"].get("1"),
            "rmsle_meter2": st["rmsle_by_meter"].get("2"),
            "rmsle_meter3": st["rmsle_by_meter"].get("3"),
            "rmsle_fold0": st["rmsle_by_fold"].get("0"),
            "rmsle_fold1": st["rmsle_by_fold"].get("1"),
            "rmsle_fold2": st["rmsle_by_fold"].get("2"),
            "rmsle_fold3": st["rmsle_by_fold"].get("3"),
            "rows_total": st["rows_total"],
            "rows_masked_kept": st["rows_masked_kept"],
            "rows_masked_excluded": st["rows_masked_excluded"],
            "runtime_sec": md.get("runtime_sec"),
            "n_features": md.get("n_features", feat_meta["n_features"]),
            "peak_ram_gib": md.get("peak_ram_gib"),
            "protocol_tag": ptag,
            "profile": prof,
        }

    if d00_stats is not None:
        m0 = meta_cache.get("D00", {})
        cv_rows.append(
            _to_cv_row(
                "D00",
                "basic_lgbm",
                "BasicModel baseline + selected Task C",
                d00_stats,
                m0.get("protocol_tag", "reference_cv"),
                m0,
            )
        )
    for c in available:
        mc = meta_cache.get(c, {})
        cv_rows.append(
            _to_cv_row(
                c,
                infer_model_type(c, mc),
                f"Task D candidate {c}",
                cand_stats[c],
                mc.get("protocol_tag", "selection_cv"),
                mc,
            )
        )
    cv_rows.append(
        _to_cv_row(
            "D06_EQUAL",
            "ensemble",
            f"Equal-weight log1p blend ({','.join(available)})",
            eq_stats,
            "selection_cv_equal_weights",
            {"runtime_sec": round(dt, 3), "peak_ram_gib": round(get_peak_ram_gib(), 4)},
        )
    )
    cv_rows.append(
        _to_cv_row(
            "D06_SELCV",
            "ensemble",
            f"Same-OOF SLSQP blend (optimistic, {','.join(available)})",
            selcv_stats,
            "selection_cv",
            {"runtime_sec": round(dt, 3), "peak_ram_gib": round(get_peak_ram_gib(), 4)},
        )
    )
    cv_rows.append(
        _to_cv_row(
            "D06_CF",
            "ensemble",
            f"Cross-fitted SLSQP blend ({','.join(available)})",
            cf_stats,
            "cross_fitted_blend_over_selection_cv_oof",
            {"runtime_sec": round(dt, 3), "peak_ram_gib": round(get_peak_ram_gib(), 4)},
        )
    )
    cv_rows.append(
        _to_cv_row(
            "D06",
            "ensemble",
            d06_desc,
            final_stats,
            "selection_cv_cross_fitted_weights",
            {"runtime_sec": round(dt, 3), "peak_ram_gib": round(get_peak_ram_gib(), 4)},
        )
    )
    cv_csv = scoped_result_path(results_dir, "cv_results", prof, ".csv")
    atomic_write_csv(cv_csv, pd.DataFrame(cv_rows)[CV_RESULTS_COLUMNS], index=False)

    return ew_payload, {
        "final_stats": final_stats,
        "d00_stats": d00_stats,
        "ensemble_weights_path": str(ew_path),
        "cv_results_path": str(cv_csv),
        "d06_manifest_path": str(d06_manifest),
    }


# ---------------------------------------------------------------------------
# Selected meter-aware model factory (for pipeline ablations & temporal eval)
# ---------------------------------------------------------------------------


def _build_selected_cv_model_factory(
    cfg: dict[str, Any],
    ew_payload: dict[str, Any],
    best_params: dict[str, Any],
    *,
    threads: int,
    use_fixed_cv_iters: bool = False,
) -> tuple[Callable[[int], Any], dict[str, dict[str, Any]]]:
    """Build meter-aware factory mirroring the selected D06 model/ensemble.

    When `use_fixed_cv_iters=True`, GBDT components use fixed `round(mean_best_iteration)`
    from CV with `early_stopping_rounds=None` (avoids peeking at validation labels
    during `T1-9 -> T10-12` temporal holdout training).
    """
    seed = int(cfg.get("resources", {}).get("seed", C.SEED))
    m_cfg = cfg.get("models", {})
    chunk_sz = int(cfg.get("resources", {}).get("test_chunk_size", 1_000_000))
    bp_exps = best_params.get("experiments", {}) or {}
    bp_types = best_params.get("by_model_type", {}) or {}
    resolved_iters_log: dict[str, dict[str, Any]] = {}

    def _make_single(name: str, m_type: str, meter: int) -> Any:
        mk = str(meter)
        exp_entry = (bp_exps.get(name, {}).get("by_meter", {}) or {}).get(mk, {}) or {}
        type_entry = (bp_types.get(m_type, {}).get("by_meter", {}) or {}).get(mk, {}) or {}
        tuned = exp_entry.get("params") or type_entry.get("params") or {}
        mean_bi = exp_entry.get("mean_best_iteration") or type_entry.get("mean_best_iteration")
        if mean_bi is None:
            raw_bi = exp_entry.get("best_iterations") or type_entry.get("best_iterations") or []
            valid_bi = [float(v) for v in raw_bi if v is not None and float(v) > 0]
            mean_bi = float(np.mean(valid_bi)) if valid_bi else None

        y_def = dict(m_cfg.get(m_type, {}))
        params = {**y_def, **tuned}
        if m_type == "lgbm":
            if use_fixed_cv_iters and mean_bi is not None:
                params["n_estimators"] = max(10, int(round(float(mean_bi))))
                params["early_stopping_rounds"] = None
            params["n_jobs"] = int(threads)
            params["random_state"] = seed
            params["verbose"] = -1
            resolved_iters_log.setdefault(mk, {})[name] = {
                "model_type": m_type,
                "n_estimators": int(params["n_estimators"]),
                "early_stopping_rounds": params.get("early_stopping_rounds"),
            }
        elif m_type == "catboost":
            if use_fixed_cv_iters and mean_bi is not None:
                params["iterations"] = max(10, int(round(float(mean_bi))))
                params["early_stopping_rounds"] = None
            params["thread_count"] = int(threads)
            params["random_seed"] = seed
            params["allow_writing_files"] = False
            params["verbose"] = 0
            resolved_iters_log.setdefault(mk, {})[name] = {
                "model_type": m_type,
                "iterations": int(params["iterations"]),
                "early_stopping_rounds": params.get("early_stopping_rounds"),
            }
        else:
            params["random_state"] = seed
            params["predict_chunk_size"] = chunk_sz
            resolved_iters_log.setdefault(mk, {})[name] = {
                "model_type": m_type,
                "alpha": float(params.get("alpha", 10.0)),
            }

        cls_obj = MODEL_REGISTRY[m_type]
        valid_kw = set(inspect.signature(cls_obj.__init__).parameters) - {"self"}
        return cls_obj(**{k: v for k, v in params.items() if k in valid_kw}, meter=meter)

    def _factory(meter: int = 0) -> Any:
        m_info = (ew_payload.get("by_meter", {}) or {}).get(str(int(meter)), {})
        active = {
            str(k): float(v)
            for k, v in (m_info.get("selected_weights") or {}).items()
            if float(v) > 0.0
        }
        c_meta = m_info.get("component_meta", {}) or {}
        if not active:
            return _make_single("D01", "lgbm", int(meter))
        if len(active) == 1:
            cname = next(iter(active))
            return _make_single(cname, infer_model_type(cname, c_meta.get(cname)), int(meter))
        names = list(active.keys())
        weights = [active[n] for n in names]
        specs = [
            (n, lambda _n=n, _mt=infer_model_type(n, c_meta.get(n)), _m=int(meter): _make_single(_n, _mt, _m))
            for n in names
        ]
        return EnsembleModel(
            model_specs=specs,
            weights=weights,
            skip_zero_weight=True,
            clip_non_negative=True,
            meter=int(meter),
        )

    return _factory, resolved_iters_log


# ---------------------------------------------------------------------------
# Step 2: Conditional Leave-One-Component-Out (Conditional LOCO) pipeline ablations
# REV-03 / DEC-024: Non-causal conditional sensitivity checks under 7 protocol differences
# between FINAL and NO_A/B/C/D (cf_per_fold_w vs fixed mean selected_weights, pre- vs
# post-blend clip >= 0, unmasked outer-val ES on NO_A/B/C vs fixed 300-tree D00 no-ES on
# NO_D, row-count rolling spanning 3,848 missing hours + isna() 52-col fallback in NO_A,
# Site 0 memorization with clean_fn=None in NO_B, 52-col tuned HPs transferred to 7 cols
# in NO_C, and best_iteration=None ensemble checkpoint metadata). Do NOT interpret deltas
# as causal component contributions.
# ---------------------------------------------------------------------------


def run_pipeline_ablations(
    cfg: dict[str, Any],
    *,
    ew_payload: dict[str, Any],
    blend_info: dict[str, Any],
    best_params: dict[str, Any],
    feature_kwargs: dict[str, Any],
    feat_meta: dict[str, Any],
    meters: list[int],
    n_threads: int,
    resume: bool,
    force: bool,
    ds_fp: dict[str, Any],
    code_fp: dict[str, Any],
    cfg_sha: str,
) -> Path:
    prof = str(cfg["profile"])
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    results_dir = resolve_path(cfg["paths"].get("results_dir", "results"))
    manifest_dir = resolve_path(cfg["paths"].get("manifests_dir", "artifacts/manifests"))
    seed = int(cfg.get("resources", {}).get("seed", C.SEED))
    soft_rss = float(cfg.get("resources", {}).get("soft_rss_gib", 6.5))
    hard_rss = float(cfg.get("resources", {}).get("hard_rss_gib", 9.5))

    pipe_csv = scoped_result_path(results_dir, "ablation_pipeline", prof, ".csv")
    pipe_det = scoped_result_path(results_dir, "ablation_pipeline_details", prof, ".csv")

    final_st = blend_info["final_stats"]
    final_rmsle = float(final_st["rmsle_masked"])

    def _record_pipe_row(
        eid: str,
        removed: str,
        desc: str,
        st: dict[str, Any],
        runtime_sec: float,
        n_feat: int,
        rem_pct: float | None,
        confounders: str,
        ptag: str,
        is_base: bool = False,
    ) -> None:
        rm = float(st["rmsle_masked"])
        ra = float(st["rmsle_all_rows"])
        delta = 0.0 if is_base else (rm - final_rmsle)
        decision = "baseline" if is_base else ("component_helpful" if delta > 0.0 else "component_neutral_or_hurt")
        mpath = manifest_dir / f"ablation_pipeline_{eid}_{prof}.json"
        write_manifest(
            exp_id=f"ablation_pipeline_{eid}",
            phase="phase_05_pipeline_ablation",
            description=desc,
            profile=prof,
            status="PASS",
            reference_id=None if is_base else "ablation_pipeline_FINAL",
            dataset_fp=ds_fp,
            code_version=code_fp,
            cfg_hash=cfg_sha,
            feature_schema={"n_features": n_feat},
            seed=seed,
            threads=n_threads,
            folds=list(range(C.N_FOLDS)),
            meters=meters,
            rows=st.get("rows", {"total": st.get("rows_total"), "masked_kept": st.get("rows_masked_kept")}),
            rmsle_masked=rm,
            rmsle_all_rows=ra,
            rmsle_by_meter=st["rmsle_by_meter"],
            rmsle_by_fold=st["rmsle_by_fold"],
            pooled_oof_rmsle=rm,
            delta_vs_ref=delta,
            runtime_sec=runtime_sec,
            peak_ram_gib=get_peak_ram_gib(),
            params={"component_removed": removed, "confounders": confounders},
            decision=decision,
            artifact_paths={"ablation_pipeline_csv": str(pipe_csv), "details_csv": str(pipe_det)},
            protocol_tag=ptag,
            notes=confounders,
            output_path=mpath,
        )
        upsert_ablation_row(
            pipe_csv,
            {
                "exp_id": eid,
                "description": desc,
                "rmsle": round(rm, 6),
                "rmsle_all_rows": round(ra, 6),
                "delta_vs_base": round(delta, 6),
                "decision": decision,
                "runtime_min": round(runtime_sec / 60.0, 4),
            },
            details_csv_path=pipe_det,
            details_dict={
                "exp_id": eid,
                "component_removed": removed,
                "description": desc,
                "rmsle": rm,
                "rmsle_all_rows": ra,
                "pooled_oof_rmsle": rm,
                "rmsle_meter0": st["rmsle_by_meter"].get("0"),
                "rmsle_meter1": st["rmsle_by_meter"].get("1"),
                "rmsle_meter2": st["rmsle_by_meter"].get("2"),
                "rmsle_meter3": st["rmsle_by_meter"].get("3"),
                "rmsle_fold0": st["rmsle_by_fold"].get("0"),
                "rmsle_fold1": st["rmsle_by_fold"].get("1"),
                "rmsle_fold2": st["rmsle_by_fold"].get("2"),
                "rmsle_fold3": st["rmsle_by_fold"].get("3"),
                "delta_vs_base": delta,
                "decision": decision,
                "runtime_min": round(runtime_sec / 60.0, 4),
                "runtime_sec": round(runtime_sec, 3),
                "n_features": n_feat,
                "removed_pct_all": rem_pct,
                "confounders": confounders,
                "protocol_tag": ptag,
                "profile": prof,
                "peak_ram_gib": round(get_peak_ram_gib(), 4),
                "manifest_path": str(mpath),
            },
            details_columns=PIPE_DETAILS_COLUMNS,
        )

    _record_pipe_row(
        "FINAL",
        "none",
        "Full integrated pipeline: A09 + B05 + selected Task C + selected Task D (D06)",
        final_st,
        float(ew_payload.get("runtime_sec", 0.0)),
        int(feat_meta["n_features"]),
        None,
        "Reference integrated pipeline (delta_vs_base > 0 for NO_X means removing X worsens RMSLE).",
        "selection_cv_cross_fitted_weights",
        is_base=True,
    )

    need_wf = bool(
        feature_kwargs.get("use_rolling_weather", True)
        or feature_kwargs.get("use_physical_weather", True)
    )
    base_temp_c = float(feature_kwargs.get("base_temp_c", DEFAULT_BASE_TEMP_C))
    fb_factory = make_feature_builder_factory(feature_kwargs)
    sel_model_factory, _ = _build_selected_cv_model_factory(
        cfg, ew_payload, best_params, threads=n_threads, use_fixed_cv_iters=False
    )

    # Prepared weather loader (shared by NO_C, NO_B, NO_D fallback)
    _, weather_prep_feat, _ = load_prepared_tables(
        cfg, include_weather_features=need_wf, base_temp_c=base_temp_c, raw_mode=False
    )
    prep_loader = make_meter_loader(
        cfg,
        weather_feat=weather_prep_feat,
        include_weather_features=need_wf,
        base_temp_c=base_temp_c,
        raw_mode=False,
    )

    fp_base = {
        "profile": prof,
        "dataset_fp": ds_fp["combined_sha256"],
        "code_fp": code_fp["combined_sha256"],
        "cfg_sha": cfg_sha,
        "feature_kwargs": feature_kwargs,
        "selected_weights": {
            k: v["selected_weights"] for k, v in ew_payload["by_meter"].items()
        },
    }

    # Record NO_D immediately if D00 OOF is already verified (0 retrain!).
    if blend_info["d00_stats"] is not None:
        d00_meta = _load_oof_meta(cache_dir / "oof", "D00")
        _record_pipe_row(
            "NO_D",
            "Task D (tuning/ensemble)",
            "Conditional LOCO NO_D: A09 + B05 + selected Task C + BasicModel (reused D00 OOF)",
            blend_info["d00_stats"],
            float(d00_meta.get("runtime_sec") or 0.0),
            int(d00_meta.get("n_features") or feat_meta["n_features"]),
            None,
            "BasicModel uses fixed 300 trees with no early stopping (reference_cv); Task D FINAL uses outer-val ES & cross-fitted weights.",
            "reference_cv",
        )

    prep_specs = [
        (
            "NO_C",
            "Task C (features)",
            "Conditional LOCO NO_C: A09 + B05 + BasicFeatures (7 cols) + selected pruned D06",
            prep_loader,
            _b05_clean_fn,
            BasicFeatures,
            sel_model_factory,
            "Reverts to 7-col BasicFeatures; Task D hyperparams/weights were tuned on 52-col C07 features.",
            "selection_cv_ablation",
        ),
        (
            "NO_B",
            "Task B (cleaning)",
            "Conditional LOCO NO_B: A09 + NO cleaning + selected Task C (52 cols) + selected pruned D06",
            prep_loader,
            None,
            fb_factory,
            sel_model_factory,
            "Retains Site 0 M0 <2016-05-21 zero errors & site-wide outage zeros in train; eval_mask unchanged; Task D params tuned on B05.",
            "selection_cv_ablation",
        ),
    ]

    for eid, rem_label, desc, ldr, cfn, fbf, mf, conf, ptag in prep_specs:
        print(f"\n--- Pipeline ablation {eid} (drop {rem_label}) ---", flush=True)
        fp = short_sha256({**fp_base, "pipe_id": eid})
        res = run_cv_extended(
            ldr,
            clean_fn=cfn,
            features_factory=fbf,
            model_factory=mf,
            checkpoint_dir=cache_dir / "checkpoints" / "evaluate" / eid,
            resume=bool(resume and not force),
            soft_rss_gib=soft_rss,
            hard_rss_gib=hard_rss,
            meter_list=meters,
            protocol_tag=ptag,
            fingerprint=fp,
            verbose=True,
        )
        _record_pipe_row(
            eid,
            rem_label,
            desc,
            res["scores"],
            float(res["runtime_sec"]),
            len(res["feature_cols"]),
            res["cleaning_summary"]["removed_pct_all"],
            conf,
            ptag,
        )
        release_memory()

    # NO_D fallback if D00 OOF was missing
    if blend_info["d00_stats"] is None:
        print("\n--- Pipeline ablation NO_D (drop Task D -> BasicModel) ---", flush=True)
        n_est = int(cfg.get("models", {}).get("basic_n_estimators", 300))
        res_d = run_cv_extended(
            prep_loader,
            clean_fn=_b05_clean_fn,
            features_factory=fb_factory,
            model_factory=_make_basic_model_factory(n_est, n_threads, seed),
            checkpoint_dir=cache_dir / "checkpoints" / "evaluate" / "NO_D",
            resume=bool(resume and not force),
            soft_rss_gib=soft_rss,
            hard_rss_gib=hard_rss,
            meter_list=meters,
            protocol_tag="reference_cv",
            fingerprint=short_sha256({**fp_base, "pipe_id": "NO_D", "n_est": n_est}),
            verbose=True,
        )
        _record_pipe_row(
            "NO_D",
            "Task D (tuning/ensemble)",
            "Conditional LOCO NO_D: A09 + B05 + selected Task C + BasicModel",
            res_d["scores"],
            float(res_d["runtime_sec"]),
            len(res_d["feature_cols"]),
            res_d["cleaning_summary"]["removed_pct_all"],
            "BasicModel uses fixed tree count with no early stopping (reference_cv).",
            "reference_cv",
        )

    del weather_prep_feat
    release_memory()

    # NO_A: load raw weather/building only when running NO_A to minimize RSS.
    print("\n--- Pipeline ablation NO_A (drop Task A data prep) ---", flush=True)
    b_raw, w_raw_feat, w_raw_meta = load_prepared_tables(
        cfg, include_weather_features=need_wf, base_temp_c=base_temp_c, raw_mode=True
    )
    raw_loader = make_meter_loader(
        cfg,
        building_df=b_raw,
        weather_feat=w_raw_feat,
        include_weather_features=need_wf,
        base_temp_c=base_temp_c,
        raw_mode=True,
    )
    no_a_conf = (
        f"Raw weather omits timezone shift, hourly grid, & bidirectional interpolation "
        f"(dups_dropped={w_raw_meta['weather_duplicates_dropped']}); building_raw omits MICE "
        "imputation of year_built/floor_count; Task C physical/rolling weather features are "
        "computed on raw weather rows and missing *_missing cols trigger FeatureBuilder isna() "
        "int8 fallback (src/features.py immutable); Task D hyperparams/weights were tuned on A09."
    )
    res_a = run_cv_extended(
        raw_loader,
        clean_fn=_b05_clean_fn,
        features_factory=fb_factory,
        model_factory=sel_model_factory,
        checkpoint_dir=cache_dir / "checkpoints" / "evaluate" / "NO_A",
        resume=bool(resume and not force),
        soft_rss_gib=soft_rss,
        hard_rss_gib=hard_rss,
        meter_list=meters,
        protocol_tag="selection_cv_ablation",
        fingerprint=short_sha256({**fp_base, "pipe_id": "NO_A"}),
        verbose=True,
    )
    _record_pipe_row(
        "NO_A",
        "Task A (data prep)",
        "Conditional LOCO NO_A: raw weather/building + B05 + selected Task C + selected pruned D06",
        res_a["scores"],
        float(res_a["runtime_sec"]),
        len(res_a["feature_cols"]),
        res_a["cleaning_summary"]["removed_pct_all"],
        no_a_conf,
        "selection_cv_ablation",
    )
    del b_raw, w_raw_feat
    release_memory()
    return pipe_csv


# ---------------------------------------------------------------------------
# Step 3: Diagnostic temporal holdout (T1-9 -> T10-12, DEC-011)
# ---------------------------------------------------------------------------


def run_diagnostic_temporal(
    cfg: dict[str, Any],
    *,
    ew_payload: dict[str, Any],
    best_params: dict[str, Any],
    feature_kwargs: dict[str, Any],
    feat_meta: dict[str, Any],
    meters: list[int],
    n_threads: int,
    ds_fp: dict[str, Any],
    code_fp: dict[str, Any],
    cfg_sha: str,
    use_fixed_cv_iters: bool = True,
) -> tuple[Path, Path]:
    prof = str(cfg["profile"])
    results_dir = resolve_path(cfg["paths"].get("results_dir", "results"))
    manifest_dir = resolve_path(cfg["paths"].get("manifests_dir", "artifacts/manifests"))
    seed = int(cfg.get("resources", {}).get("seed", C.SEED))
    soft_rss = float(cfg.get("resources", {}).get("soft_rss_gib", 6.5))
    hard_rss = float(cfg.get("resources", {}).get("hard_rss_gib", 9.5))

    need_wf = bool(
        feature_kwargs.get("use_rolling_weather", True)
        or feature_kwargs.get("use_physical_weather", True)
    )
    base_temp_c = float(feature_kwargs.get("base_temp_c", DEFAULT_BASE_TEMP_C))
    _, weather_feat, _ = load_prepared_tables(
        cfg, include_weather_features=need_wf, base_temp_c=base_temp_c, raw_mode=False
    )
    loader = make_meter_loader(
        cfg,
        weather_feat=weather_feat,
        include_weather_features=need_wf,
        base_temp_c=base_temp_c,
        raw_mode=False,
    )
    sel_model_factory, iters_log = _build_selected_cv_model_factory(
        cfg,
        ew_payload,
        best_params,
        threads=n_threads,
        use_fixed_cv_iters=bool(use_fixed_cv_iters),
    )

    print(
        f"\n--- Diagnostic temporal holdout: T1-9 -> T10-12 "
        f"(DEC-011, fixed_cv_iters={bool(use_fixed_cv_iters)}) ---",
        flush=True,
    )
    t_res = run_temporal_eval(
        loader,
        clean_fn=_b05_clean_fn,
        features_factory=make_feature_builder_factory(feature_kwargs),
        model_factory=sel_model_factory,
        meter_list=meters,
        train_months=(1, 2, 3, 4, 5, 6, 7, 8, 9),
        val_months=(10, 11, 12),
        protocol_tag="diagnostic_temporal_holdout",
        soft_rss_gib=soft_rss,
        hard_rss_gib=hard_rss,
        verbose=True,
    )
    del weather_feat
    release_memory()

    note = (
        "DIAGNOSTIC (non-independent) temporal holdout per DEC-011: features, hyperparameters, "
        "ensemble weights, mean CV iteration counts, and historical A/B heuristics inspected full 2016 CV. "
        + (
            "Stopping protocol: fixed round(mean_cv_best_iter) (scale=1.0, early_stopping_rounds=None) "
            "so T10-12 labels are NOT peeked at during tree training. "
            if use_fixed_cv_iters
            else "Stopping protocol: outer-validation early stopping on T10-12 (optimistic). "
        )
        + "eval_mask retains 100% of T10-12 rows (Site 0 M0 error ends 2016-05-21)."
    )
    t_payload = {
        "schema_version": "1.0",
        "label": "DIAGNOSTIC",
        "independent": False,
        "used_early_stopping_on_val": not bool(use_fixed_cv_iters),
        "use_fixed_cv_iters": bool(use_fixed_cv_iters),
        "resolved_component_iters": iters_log,
        "profile": prof,
        **t_res,
        "meter0_only_summary": {
            "rmsle_masked": t_res["rmsle_meter0"],
            "rmsle_all_rows": t_res["rmsle_all_rows_by_meter"].get("0"),
            "rows": t_res["rows"]["by_meter"].get("0"),
        },
        "note": note,
        "updated_at_utc": utc_now_iso(),
    }
    json_out = scoped_result_path(results_dir, "temporal_eval", prof, ".json")
    csv_out = scoped_result_path(results_dir, "temporal_eval", prof, ".csv")
    atomic_write_json(json_out, t_payload)

    rows_csv: list[dict[str, Any]] = [
        {
            "slice": "ALL_METERS_POOLED",
            "meter": "all",
            "train_months": "1-9",
            "val_months": "10-12",
            "rmsle_masked": t_res["rmsle_masked"],
            "rmsle_all_rows": t_res["rmsle_all_rows"],
            "n_tr_raw": sum(v["n_tr_raw"] for v in t_res["rows"]["by_meter"].values()),
            "n_tr_kept": sum(v["n_tr_kept"] for v in t_res["rows"]["by_meter"].values()),
            "n_va": t_res["rows"]["val_total"],
            "n_va_masked": t_res["rows"]["val_masked_kept"],
            "label": "DIAGNOSTIC",
            "protocol_tag": t_res["protocol_tag"],
            "profile": prof,
            "runtime_sec": t_res["runtime_sec"],
            "peak_ram_gib": t_res["peak_ram_gib"],
        }
    ]
    for m in meters:
        mk = str(m)
        mr = t_res["rows"]["by_meter"].get(mk, {})
        rows_csv.append(
            {
                "slice": f"METER_{m}" + ("_CONTRACT_REF" if m == 0 else ""),
                "meter": m,
                "train_months": "1-9",
                "val_months": "10-12",
                "rmsle_masked": t_res["rmsle_by_meter"].get(mk),
                "rmsle_all_rows": t_res["rmsle_all_rows_by_meter"].get(mk),
                "n_tr_raw": mr.get("n_tr_raw"),
                "n_tr_kept": mr.get("n_tr_kept"),
                "n_va": mr.get("n_va"),
                "n_va_masked": mr.get("n_va_masked"),
                "label": "DIAGNOSTIC",
                "protocol_tag": t_res["protocol_tag"],
                "profile": prof,
                "runtime_sec": t_res["runtime_sec"],
                "peak_ram_gib": t_res["peak_ram_gib"],
            }
        )
    atomic_write_csv(csv_out, pd.DataFrame(rows_csv), index=False)

    write_manifest(
        exp_id="temporal_eval",
        phase="phase_05_temporal_eval",
        description="DIAGNOSTIC temporal holdout T1-9 -> T10-12 (all 4 meters + M0 summary)",
        profile=prof,
        status="PASS",
        reference_id="D06",
        dataset_fp=ds_fp,
        code_version=code_fp,
        cfg_hash=cfg_sha,
        feature_schema={"selected_meta": feat_meta, "n_features": feat_meta["n_features"]},
        seed=seed,
        threads=n_threads,
        folds=None,
        meters=meters,
        rows=t_res["rows"],
        rmsle_masked=t_res["rmsle_masked"],
        rmsle_all_rows=t_res["rmsle_all_rows"],
        rmsle_by_meter=t_res["rmsle_by_meter"],
        rmsle_by_fold=None,
        pooled_oof_rmsle=t_res["rmsle_masked"],
        delta_vs_ref=None,
        runtime_sec=t_res["runtime_sec"],
        peak_ram_gib=t_res["peak_ram_gib"],
        params={
            "train_months": list(range(1, 10)),
            "val_months": [10, 11, 12],
            "label": "DIAGNOSTIC",
            "used_early_stopping_on_val": not bool(use_fixed_cv_iters),
            "use_fixed_cv_iters": bool(use_fixed_cv_iters),
            "resolved_component_iters": iters_log,
        },
        decision="diagnostic_only",
        artifact_paths={"temporal_eval_csv": str(csv_out), "temporal_eval_json": str(json_out)},
        protocol_tag="diagnostic_temporal_holdout",
        notes=note,
        output_path=manifest_dir / f"temporal_eval_{prof}.json",
    )
    return csv_out, json_out


# ---------------------------------------------------------------------------
# Step 4: Streaming residual / error analysis (no cherry-picking)
# ---------------------------------------------------------------------------


def _merge_group_stats(
    store: dict[Any, list[float]], df_grp: pd.DataFrame, key_cols: list[str]
) -> None:
    for row in df_grp.itertuples(index=False):
        key = row[0] if len(key_cols) == 1 else tuple(row[: len(key_cols)])
        off = len(key_cols)
        cnt, sse, sae, sum_err, sum_y, sum_p = (
            float(row[off]),
            float(row[off + 1]),
            float(row[off + 2]),
            float(row[off + 3]),
            float(row[off + 4]),
            float(row[off + 5]),
        )
        if key not in store:
            store[key] = [cnt, sse, sae, sum_err, sum_y, sum_p]
        else:
            acc = store[key]
            acc[0] += cnt
            acc[1] += sse
            acc[2] += sae
            acc[3] += sum_err
            acc[4] += sum_y
            acc[5] += sum_p


def _stats_dict_to_df(store: dict[Any, list[float]], key_cols: list[str]) -> pd.DataFrame:
    rows = []
    for key, (cnt, sse, sae, sum_err, sum_y, sum_p) in store.items():
        n = int(cnt)
        if n <= 0:
            continue
        rec: dict[str, Any] = {}
        if len(key_cols) == 1:
            rec[key_cols[0]] = key
        else:
            for c, kv in zip(key_cols, key):
                rec[c] = kv
        rec["n_rows"] = n
        rec["rmsle"] = float(np.sqrt(max(0.0, sse / n)))
        rec["mae_log"] = float(sae / n)
        rec["bias_log"] = float(sum_err / n)
        rec["mean_y_log"] = float(sum_y / n)
        rec["mean_pred_log"] = float(sum_p / n)
        rows.append(rec)
    return pd.DataFrame(rows)


def run_error_analysis(
    cfg: dict[str, Any],
    *,
    meters: list[int],
    oof_exp_id: str = "D06",
) -> dict[str, Any]:
    """Compute masked residual breakdowns by meter, site, primary_use, month, and building."""
    t0 = time.perf_counter()
    prof = str(cfg["profile"])
    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    oof_dir = cache_dir / "oof"
    results_dir = resolve_path(cfg["paths"].get("results_dir", "results"))

    site_acc: dict[Any, list[float]] = {}
    use_acc: dict[Any, list[float]] = {}
    month_acc: dict[Any, list[float]] = {}
    meter_acc: dict[Any, list[float]] = {}
    bldg_acc: dict[Any, list[float]] = {}

    signed_bufs: list[np.ndarray] = []
    excluded_count = 0
    excluded_sse = 0.0

    for m in meters:
        pq_path = cache_dir / f"train_base_a09_m{m}.parquet"
        mdf = pd.read_parquet(
            pq_path,
            columns=["building_id", "site_id", "meter", "primary_use", "timestamp", "meter_reading"],
        )
        n_m = len(mdf)
        ts = pd.to_datetime(mdf["timestamp"]).dt.as_unit("ns")
        keep = eval_mask(mdf.assign(timestamp=ts))
        y_log = np.log1p(mdf["meter_reading"].to_numpy(dtype=np.float64))
        pred_log = _load_verified_meter_oof(oof_dir, oof_exp_id, m, n_m)
        err = pred_log - y_log

        if np.any(~keep):
            exc = err[~keep]
            excluded_count += int(len(exc))
            excluded_sse += float(np.dot(exc, exc))

        ek = err[keep]
        yk = y_log[keep]
        pk = pred_log[keep]
        signed_bufs.append(ek.astype(np.float32, copy=True))

        work = pd.DataFrame(
            {
                "meter": np.full(len(ek), m, dtype=np.int8),
                "site_id": mdf["site_id"].to_numpy()[keep],
                "building_id": mdf["building_id"].to_numpy()[keep],
                "primary_use": mdf["primary_use"].astype(str).to_numpy()[keep],
                "month": ts.dt.month.to_numpy(dtype=np.int8)[keep],
                "sq": ek * ek,
                "ae": np.abs(ek),
                "err": ek,
                "y": yk,
                "p": pk,
            }
        )
        agg_spec = dict(
            cnt=("err", "size"),
            sse=("sq", "sum"),
            sae=("ae", "sum"),
            sum_err=("err", "sum"),
            sum_y=("y", "sum"),
            sum_p=("p", "sum"),
        )
        _merge_group_stats(meter_acc, work.groupby(["meter"], as_index=False).agg(**agg_spec), ["meter"])
        _merge_group_stats(site_acc, work.groupby(["site_id"], as_index=False).agg(**agg_spec), ["site_id"])
        _merge_group_stats(
            use_acc, work.groupby(["primary_use"], as_index=False).agg(**agg_spec), ["primary_use"]
        )
        _merge_group_stats(month_acc, work.groupby(["month"], as_index=False).agg(**agg_spec), ["month"])
        _merge_group_stats(
            bldg_acc,
            work.groupby(["building_id", "site_id", "primary_use", "meter"], as_index=False).agg(**agg_spec),
            ["building_id", "site_id", "primary_use", "meter"],
        )
        del mdf, ts, keep, y_log, pred_log, err, ek, yk, pk, work
        release_memory()

    df_meter = _stats_dict_to_df(meter_acc, ["meter"]).sort_values("meter").reset_index(drop=True)
    df_site = _stats_dict_to_df(site_acc, ["site_id"]).sort_values("site_id").reset_index(drop=True)
    df_use = _stats_dict_to_df(use_acc, ["primary_use"]).sort_values("rmsle", ascending=False).reset_index(drop=True)
    df_month = _stats_dict_to_df(month_acc, ["month"]).sort_values("month").reset_index(drop=True)
    df_bldg = _stats_dict_to_df(
        bldg_acc, ["building_id", "site_id", "primary_use", "meter"]
    ).sort_values("rmsle", ascending=False).reset_index(drop=True)

    p_meter = scoped_result_path(results_dir, "error_by_meter", prof, ".csv")
    p_site = scoped_result_path(results_dir, "error_by_site", prof, ".csv")
    p_use = scoped_result_path(results_dir, "error_by_primary_use", prof, ".csv")
    p_month = scoped_result_path(results_dir, "error_by_month", prof, ".csv")
    atomic_write_csv(p_meter, df_meter, index=False)
    atomic_write_csv(p_site, df_site, index=False)
    atomic_write_csv(p_use, df_use, index=False)
    atomic_write_csv(p_month, df_month, index=False)

    # Quantile residuals (float32 pooled residual buffer)
    all_signed = np.concatenate(signed_bufs) if signed_bufs else np.empty(0, dtype=np.float32)
    del signed_bufs
    q_signed = {
        f"p{int(round(q * 100)):02d}": (float(np.quantile(all_signed, q)) if len(all_signed) else None)
        for q in QUANTILE_PROBS
    }
    all_abs = np.abs(all_signed)
    q_abs = {
        f"p{int(round(q * 100)):02d}": (float(np.quantile(all_abs, q)) if len(all_abs) else None)
        for q in QUANTILE_PROBS
    }
    total_kept = int(len(all_signed))
    del all_signed, all_abs
    release_memory()

    # Non-cherry-picked building groups: top 20 worst, 10 representative median, 10 best.
    df_sorted_asc = df_bldg.sort_values("rmsle", ascending=True).reset_index(drop=True)
    n_series = len(df_sorted_asc)
    mid = n_series // 2
    half_win = 5
    lo = max(0, mid - half_win)
    hi = min(n_series, lo + 10)
    median_buildings = df_sorted_asc.iloc[lo:hi].to_dict(orient="records")
    worst_buildings = df_bldg.head(20).to_dict(orient="records")
    best_buildings = df_sorted_asc.head(10).to_dict(orient="records")

    json_path = resolve_path(results_dir) / f"error_analysis_{prof}.json"
    assert_not_protected_path(json_path)
    payload = {
        "schema_version": "1.0",
        "profile": prof,
        "oof_exp_id": oof_exp_id,
        "total_masked_rows": total_kept,
        "excluded_site0_m0_rows": excluded_count,
        "excluded_site0_m0_rmsle": _rmse(excluded_sse, excluded_count),
        "n_building_meter_series": n_series,
        "residual_quantiles_signed_log": q_signed,
        "residual_quantiles_abs_log": q_abs,
        "quantile_dtype": "float32",
        "top_20_worst_series": worst_buildings,
        "representative_10_median_series": median_buildings,
        "top_10_best_series": best_buildings,
        "csv_paths": {
            "by_meter": str(p_meter),
            "by_site": str(p_site),
            "by_primary_use": str(p_use),
            "by_month": str(p_month),
        },
        "runtime_sec": round(float(time.perf_counter() - t0), 3),
        "peak_ram_gib": round(get_peak_ram_gib(), 4),
        "updated_at_utc": utc_now_iso(),
    }
    atomic_write_json(json_path, payload)
    print(
        f"  [ERROR] Wrote {json_path.name} + 4 breakdown CSVs "
        f"({total_kept:,} masked rows, {n_series:,} building-meter series).",
        flush=True,
    )
    return {"error_analysis_json": str(json_path), **payload["csv_paths"]}


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate OOF blends (D06), pipeline ablations, temporal holdout, and errors."
    )
    parser.add_argument(
        "--profile",
        required=True,
        choices=["smoke", "standard", "full"],
        help="Execution profile.",
    )
    parser.add_argument(
        "--candidates",
        default=",".join(DEFAULT_CANDIDATES),
        help="Comma-separated Task D candidate OOF IDs to blend (default: D01,D02,D03,D04,D05).",
    )
    parser.add_argument(
        "--meters",
        default=None,
        help="Optional comma-separated meter subset (default: profile config).",
    )
    parser.add_argument(
        "--skip-ablations",
        action="store_true",
        default=False,
        help="Skip conditional leave-one-component-out (LOCO) pipeline ablations (NO_A, NO_B, NO_C, NO_D).",
    )
    parser.add_argument(
        "--skip-temporal",
        action="store_true",
        default=False,
        help="Skip diagnostic temporal holdout (T1-9 -> T10-12).",
    )
    parser.add_argument(
        "--skip-error-analysis",
        action="store_true",
        default=False,
        help="Skip residual/error breakdown JSON and CSVs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume compatible pipeline ablation fold checkpoints.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Recompute pipeline ablations ignoring saved checkpoints.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU thread cap for ablation & temporal runs.",
    )
    parser.add_argument(
        "--lock",
        action="store_true",
        default=False,
        help="Force acquiring logs/.heavy_job.lock.",
    )
    parser.add_argument(
        "--weight-prune-threshold",
        type=float,
        default=0.0,
        help="Prune simplex weights below threshold and renormalize (e.g. 0.005 per DEC-022; default: 0.0).",
    )
    parser.add_argument(
        "--temporal-use-val-es",
        action="store_true",
        default=False,
        help="Use T10-12 early stopping in temporal eval instead of fixed round(mean_cv_best_iter).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.profile)
    prof = str(cfg["profile"])
    n_threads = resolve_threads(cfg, args.threads)
    apply_thread_caps(n_threads)

    candidates = [x.strip() for x in args.candidates.split(",") if x.strip()]
    if not candidates:
        raise ValueError("Empty --candidates argument.")
    meters = parse_meters_arg(args.meters, cfg)

    runs_heavy_models = (not args.skip_ablations) or (not args.skip_temporal)
    use_lock = bool(
        args.lock or (cfg.get("resources", {}).get("require_heavy_lock", True) and runs_heavy_models)
    )
    lock_path = resolve_path(cfg["paths"].get("lock_path", "logs/.heavy_job.lock"))

    cache_dir = resolve_path(cfg["paths"]["cache_dir"])
    raw_dir = resolve_path(cfg["paths"].get("raw_dir", "data/raw"))
    results_dir = resolve_path(cfg["paths"].get("results_dir", "results"))

    with heavy_job_lock(
        owner="ml-eng",
        task_id=f"evaluate:{prof}",
        lock_path=lock_path,
        enabled=use_lock,
    ):
        verify_cache_manifest(cache_dir, cfg, raw_dir=raw_dir, require_train_meters=meters)
        ds_fp = dataset_fingerprint(raw_dir)
        code_fp = pipeline_code_fingerprint()
        cfg_sha = config_hash(cfg)
        feature_kwargs, feat_meta = load_selected_features(prof, results_dir=results_dir)
        best_params, _ = load_best_params(prof, results_dir=results_dir)

        print(
            f"[EVAL] profile={prof} | candidates={candidates} | meters={meters} | "
            f"threads={n_threads} | {format_memory_info()}",
            flush=True,
        )

        ew_payload, blend_info = evaluate_blends(
            cfg,
            candidates=candidates,
            meters=meters,
            ds_fp=ds_fp,
            code_fp=code_fp,
            cfg_sha=cfg_sha,
            feat_meta=feat_meta,
            n_threads=n_threads,
            weight_prune_threshold=float(args.weight_prune_threshold),
        )

        if not args.skip_ablations:
            run_pipeline_ablations(
                cfg,
                ew_payload=ew_payload,
                blend_info=blend_info,
                best_params=best_params,
                feature_kwargs=feature_kwargs,
                feat_meta=feat_meta,
                meters=meters,
                n_threads=n_threads,
                resume=args.resume,
                force=args.force,
                ds_fp=ds_fp,
                code_fp=code_fp,
                cfg_sha=cfg_sha,
            )

        if not args.skip_temporal:
            run_diagnostic_temporal(
                cfg,
                ew_payload=ew_payload,
                best_params=best_params,
                feature_kwargs=feature_kwargs,
                feat_meta=feat_meta,
                meters=meters,
                n_threads=n_threads,
                ds_fp=ds_fp,
                code_fp=code_fp,
                cfg_sha=cfg_sha,
                use_fixed_cv_iters=not bool(args.temporal_use_val_es),
            )

        if not args.skip_error_analysis:
            run_error_analysis(cfg, meters=meters, oof_exp_id="D06")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
