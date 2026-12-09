"""Extended CV, temporal holdout, decision rule, and ablation CSV helpers.

Preserves exact mathematical parity with verbatim `src/common.py:run_cv` while
adding low-RAM per-meter iteration, single validation transform, explicit
leakage-proof FeatureBuilder train/inference calls, atomic per-(meter, fold)
checkpoint/resume, and companion detailed metrics tables.
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config as C
from src.common import BasicFeatures, BasicModel, eval_mask, fold_id, rmsle_from_log
from src.utils import (
    assert_not_protected_path,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_npy,
    check_memory_budget,
    format_memory_info,
    get_peak_ram_gib,
    release_memory,
)

CONTRACT_ABLATION_COLUMNS = [
    "exp_id",
    "description",
    "rmsle",
    "rmsle_all_rows",
    "delta_vs_base",
    "decision",
    "runtime_min",
]

VALID_TEMPORAL_TAGS = frozenset(
    {"diagnostic_temporal_holdout", "honest_temporal_holdout"}
)


def _instantiate_model_for_meter(model_factory: Callable[..., Any], meter: int) -> Any:
    """Instantiate model factory with meter awareness while keeping 0-arg support."""
    if hasattr(model_factory, "for_meter") and callable(getattr(model_factory, "for_meter")):
        return model_factory.for_meter(meter)
    try:
        sig = inspect.signature(model_factory)
        params = sig.parameters
        if "meter" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            return model_factory(meter=meter)
    except (TypeError, ValueError):
        pass
    return model_factory()


def _instantiate_features_for_meter(features_factory: Callable[..., Any], meter: int) -> Any:
    """Instantiate FeatureBuilder with optional meter kwarg, defaulting to 0-arg."""
    try:
        sig = inspect.signature(features_factory)
        if "meter" in sig.parameters:
            return features_factory(meter=meter)
    except (TypeError, ValueError):
        pass
    return features_factory()


def _fit_and_transform_fold(
    fb: Any,
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Call explicit cross-fit train/inference API when available, else contract API.

    Transforms `va_df` strictly ONCE per (meter, fold).
    """
    if hasattr(fb, "fit_transform_train") and hasattr(fb, "transform_inference"):
        X_tr = fb.fit_transform_train(tr_df)
        if hasattr(fb, "freeze_for_inference"):
            fb.freeze_for_inference()
        X_va = fb.transform_inference(va_df)
    else:
        fb = fb.fit(tr_df)
        X_tr = fb.transform(tr_df)
        X_va = fb.transform(va_df)
    cat_cols = list(getattr(fb, "categorical_cols", []))
    return X_tr, X_va, cat_cols


def _validate_predictions(pred_raw: Any, expected_len: int, label: str) -> np.ndarray:
    """Validate prediction shape and finiteness; NEVER silently replace NaN/Inf with 0."""
    arr = np.asarray(pred_raw, dtype=np.float64).reshape(-1)
    if arr.shape != (expected_len,):
        raise ValueError(
            f"Model prediction shape mismatch for {label}: got {arr.shape}, expected ({expected_len},)."
        )
    if not np.isfinite(arr).all():
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        raise ValueError(
            f"Non-finite model predictions for {label}: {n_nan} NaN, {n_inf} Inf. "
            "Refusing to silently zero-fill."
        )
    return np.clip(arr, 0.0, None)


def _rmse_from_sse(sse: float, count: int) -> float | None:
    if count <= 0:
        return None
    return float(math.sqrt(sse / count))


def compute_cv_metrics(
    y_log: np.ndarray | pd.Series,
    oof_log: np.ndarray | pd.Series,
    base: pd.DataFrame,
) -> dict[str, Any]:
    """Compute masked, all-rows, pooled OOF, per-meter, and per-fold RMSLE metrics.

    Matches `src.common.run_cv` exactly on `rmsle`, `rmsle_all_rows`, and `rmsle_meter{m}`.
    Missing meters/folds are reported as `None` (JSON `null`), never `0`.
    """
    y = np.asarray(y_log, dtype=np.float64)
    oof = np.asarray(oof_log, dtype=np.float64)
    n = len(base)
    if len(y) != n or len(oof) != n:
        raise ValueError(
            f"Length mismatch: len(base)={n}, len(y_log)={len(y)}, len(oof_log)={len(oof)}."
        )
    if n == 0:
        raise ValueError("Cannot compute CV metrics on empty DataFrame.")
    if not np.isfinite(oof).all():
        raise ValueError(
            f"oof_log contains {int((~np.isfinite(oof)).sum())} non-finite value(s)."
        )
    if not np.isfinite(y).all():
        raise ValueError(
            f"y_log contains {int((~np.isfinite(y)).sum())} non-finite value(s)."
        )

    keep = eval_mask(base)
    meters_arr = base["meter"].to_numpy()
    folds_arr = fold_id(base["timestamp"])

    rmsle_masked = rmsle_from_log(y[keep], oof[keep]) if keep.any() else None
    rmsle_all = rmsle_from_log(y, oof)

    out: dict[str, Any] = {
        "rmsle": rmsle_masked,
        "rmsle_masked": rmsle_masked,
        "rmsle_all_rows": rmsle_all,
        "pooled_oof_rmsle": rmsle_masked,
    }

    rmsle_by_meter: dict[str, float | None] = {}
    rmsle_all_by_meter: dict[str, float | None] = {}
    rows_by_meter: dict[str, dict[str, int]] = {}
    present_meters = sorted(int(m) for m in np.unique(meters_arr))
    for m in sorted(set(C.METERS) | set(present_meters)):
        is_m = meters_arr == m
        sel_m = keep & is_m
        cnt_all = int(is_m.sum())
        cnt_kept = int(sel_m.sum())
        val_masked = rmsle_from_log(y[sel_m], oof[sel_m]) if cnt_kept > 0 else None
        val_all = rmsle_from_log(y[is_m], oof[is_m]) if cnt_all > 0 else None
        rmsle_by_meter[str(m)] = val_masked
        rmsle_all_by_meter[str(m)] = val_all
        rows_by_meter[str(m)] = {
            "total": cnt_all,
            "masked_kept": cnt_kept,
            "masked_excluded": cnt_all - cnt_kept,
        }
        if cnt_kept > 0:
            out[f"rmsle_meter{m}"] = val_masked

    rmsle_by_fold: dict[str, float | None] = {}
    rmsle_all_by_fold: dict[str, float | None] = {}
    rows_by_fold: dict[str, dict[str, int]] = {}
    for k in range(C.N_FOLDS):
        is_f = folds_arr == k
        sel_f = keep & is_f
        cnt_all = int(is_f.sum())
        cnt_kept = int(sel_f.sum())
        rmsle_by_fold[str(k)] = rmsle_from_log(y[sel_f], oof[sel_f]) if cnt_kept > 0 else None
        rmsle_all_by_fold[str(k)] = rmsle_from_log(y[is_f], oof[is_f]) if cnt_all > 0 else None
        rows_by_fold[str(k)] = {
            "total": cnt_all,
            "masked_kept": cnt_kept,
            "masked_excluded": cnt_all - cnt_kept,
        }

    out["rmsle_by_meter"] = rmsle_by_meter
    out["rmsle_all_rows_by_meter"] = rmsle_all_by_meter
    out["rmsle_by_fold"] = rmsle_by_fold
    out["rmsle_all_rows_by_fold"] = rmsle_all_by_fold
    out["rows"] = {
        "total": int(n),
        "masked_kept": int(keep.sum()),
        "masked_excluded": int((~keep).sum()),
        "by_meter": rows_by_meter,
        "by_fold": rows_by_fold,
    }
    return out


def _resolve_meter_iterator(
    base_or_meter_loader: pd.DataFrame | Mapping[int, str | Path] | Callable[[int], pd.DataFrame],
    meter_list: Sequence[int] | None,
) -> tuple[bool, list[int], Callable[[int], tuple[pd.DataFrame, np.ndarray | None]]]:
    """Normalize DataFrame, meter->parquet map, or callable loader."""
    if isinstance(base_or_meter_loader, pd.DataFrame):
        base = base_or_meter_loader.reset_index(drop=True)
        present = sorted(int(m) for m in base["meter"].unique())
        meters = sorted(int(m) for m in meter_list) if meter_list is not None else present

        def _load_from_df(m: int) -> tuple[pd.DataFrame, np.ndarray | None]:
            idx = np.flatnonzero(base["meter"].to_numpy() == m)
            return base.iloc[idx].reset_index(drop=True), idx

        return True, meters, _load_from_df

    if isinstance(base_or_meter_loader, Mapping):
        avail = sorted(int(k) for k in base_or_meter_loader.keys())
        meters = sorted(int(m) for m in meter_list) if meter_list is not None else avail

        def _load_from_map(m: int) -> tuple[pd.DataFrame, np.ndarray | None]:
            p = Path(base_or_meter_loader[m])
            if not p.exists():
                raise FileNotFoundError(f"Cached meter {m} parquet missing: {p}")
            return pd.read_parquet(p, engine="pyarrow"), None

        return False, meters, _load_from_map

    if callable(base_or_meter_loader):
        meters = sorted(int(m) for m in meter_list) if meter_list is not None else list(C.METERS)

        def _load_from_fn(m: int) -> tuple[pd.DataFrame, np.ndarray | None]:
            return base_or_meter_loader(m), None

        return False, meters, _load_from_fn

    raise TypeError(
        "base_or_meter_loader must be a DataFrame, dict[int, Path], or callable(meter)->DataFrame."
    )


def _extract_best_iteration(model_obj: Any) -> int | None:
    for attr in ("best_iteration_", "best_iteration"):
        val = getattr(model_obj, attr, None)
        if isinstance(val, (int, np.integer)) and int(val) > 0:
            return int(val)
    inner = getattr(model_obj, "model", None)
    if inner is not None:
        for attr in ("best_iteration_", "best_iteration"):
            val = getattr(inner, attr, None)
            if isinstance(val, (int, np.integer)) and int(val) > 0:
                return int(val)
        if hasattr(inner, "get_best_iteration"):
            try:
                v = inner.get_best_iteration()
                if v is not None and int(v) > 0:
                    return int(v)
            except Exception:
                pass
    return None


def run_cv_extended(
    base_or_meter_loader: pd.DataFrame | Mapping[int, str | Path] | Callable[[int], pd.DataFrame],
    clean_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    features_factory: Callable[..., Any] = BasicFeatures,
    model_factory: Callable[..., Any] = BasicModel,
    checkpoint_dir: str | Path | None = None,
    resume: bool = False,
    soft_rss_gib: float = 6.5,
    hard_rss_gib: float = 9.5,
    meter_list: Sequence[int] | None = None,
    return_models: bool = False,
    record_oof_path: str | Path | None = None,
    protocol_tag: str = "reference_cv",
    fingerprint: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Low-RAM, checkpointable 4-fold monthly CV engine with `common.run_cv` parity."""
    t_start = time.perf_counter()
    is_df_input, meters, load_meter = _resolve_meter_iterator(base_or_meter_loader, meter_list)

    ckpt_path = Path(checkpoint_dir) if checkpoint_dir is not None else None
    if ckpt_path is not None:
        assert_not_protected_path(ckpt_path)
        ckpt_path.mkdir(parents=True, exist_ok=True)

    oof_global: np.ndarray | None = None
    y_global: np.ndarray | None = None
    if is_df_input:
        assert isinstance(base_or_meter_loader, pd.DataFrame)
        n_total = len(base_or_meter_loader)
        oof_global = np.full(n_total, np.nan, dtype=np.float64)
        y_global = np.log1p(base_or_meter_loader["meter_reading"].to_numpy(dtype=np.float64))

    oof_pq_writer: pq.ParquetWriter | None = None
    oof_pq_tmp: Path | None = None
    oof_out = Path(record_oof_path) if record_oof_path is not None else None
    if oof_out is not None:
        assert_not_protected_path(oof_out)
        oof_out.parent.mkdir(parents=True, exist_ok=True)
        if oof_out.suffix == ".parquet":
            oof_pq_tmp = oof_out.parent / f".{oof_out.name}.tmp.{int(time.time()*1000)}"

    # Exact pooled SSE accumulators (mathematically equivalent to pooling all rows)
    total_sse_masked = 0.0
    total_n_masked = 0
    total_sse_all = 0.0
    total_n_all = 0
    meter_sse_masked: dict[int, float] = {m: 0.0 for m in meters}
    meter_n_masked: dict[int, int] = {m: 0 for m in meters}
    meter_sse_all: dict[int, float] = {m: 0.0 for m in meters}
    meter_n_all: dict[int, int] = {m: 0 for m in meters}
    fold_sse_masked: dict[int, float] = {k: 0.0 for k in range(C.N_FOLDS)}
    fold_n_masked: dict[int, int] = {k: 0 for k in range(C.N_FOLDS)}
    fold_sse_all: dict[int, float] = {k: 0.0 for k in range(C.N_FOLDS)}
    fold_n_all: dict[int, int] = {k: 0 for k in range(C.N_FOLDS)}

    clean_seen: dict[int, int] = {m: 0 for m in meters}
    clean_removed: dict[int, int] = {m: 0 for m in meters}
    fold_details: list[dict[str, Any]] = []
    models_out: dict[tuple[int, int], Any] = {}
    feature_cols: list[str] | None = None
    categorical_cols: list[str] | None = None

    try:
        for meter in meters:
            mdf, global_idx = load_meter(meter)
            n_m = len(mdf)
            if n_m == 0:
                if verbose:
                    print(f"  [CV] meter={meter}: 0 rows, skipping.", flush=True)
                continue

            mdf = mdf.reset_index(drop=True)
            y_m = np.log1p(mdf["meter_reading"].to_numpy(dtype=np.float64))
            folds_m = fold_id(mdf["timestamp"])
            keep_m = eval_mask(mdf)
            oof_m = np.full(n_m, np.nan, dtype=np.float64)
            covered_m = np.zeros(n_m, dtype=np.int8)

            for k in range(C.N_FOLDS):
                tr = np.where(folds_m != k)[0]
                va = np.where(folds_m == k)[0]
                if len(va) == 0:
                    continue

                if (covered_m[va] != 0).any():
                    raise RuntimeError(f"Overlapping validation indices in meter={meter}, fold={k}!")
                covered_m[va] += 1

                label = f"meter={meter},fold={k}"
                oof_ckpt_file = ckpt_path / f"oof_m{meter}_f{k}.npy" if ckpt_path else None
                meta_ckpt_file = ckpt_path / f"meta_m{meter}_f{k}.json" if ckpt_path else None

                resumed_ok = False
                if (
                    resume
                    and not return_models
                    and oof_ckpt_file is not None
                    and meta_ckpt_file is not None
                    and oof_ckpt_file.exists()
                    and meta_ckpt_file.exists()
                ):
                    try:
                        meta = json.loads(meta_ckpt_file.read_text(encoding="utf-8"))
                        fp_ok = (fingerprint is None) or (meta.get("fingerprint") == fingerprint)
                        if fp_ok and int(meta.get("n_va", -1)) == len(va):
                            loaded = np.load(oof_ckpt_file)
                            oof_va = _validate_predictions(loaded, len(va), f"{label} [ckpt]")
                            oof_m[va] = oof_va
                            n_tr_raw = int(meta["n_tr_raw"])
                            n_tr_removed = int(meta["n_tr_removed"])
                            n_tr_kept = int(meta["n_tr_kept"])
                            dt_fold = float(meta.get("runtime_sec", 0.0))
                            best_iter = meta.get("best_iteration")
                            if feature_cols is None and meta.get("feature_cols"):
                                feature_cols = list(meta["feature_cols"])
                                categorical_cols = list(meta.get("categorical_cols", []))
                            resumed_ok = True
                            if verbose:
                                print(
                                    f"  [CV] {label} | RESUMED ckpt | n_va={len(va):,} | "
                                    f"rmsle_masked={meta.get('rmsle_masked')}",
                                    flush=True,
                                )
                    except Exception:
                        resumed_ok = False

                if not resumed_ok:
                    t_fold = time.perf_counter()
                    n_tr_raw = len(tr)
                    if clean_fn is not None:
                        mask = np.asarray(
                            clean_fn(mdf.iloc[tr].reset_index(drop=True)), dtype=bool
                        )
                        if mask.shape != (n_tr_raw,):
                            raise ValueError(
                                f"clean_fn returned wrong shape {mask.shape} != ({n_tr_raw},) for {label}."
                            )
                        tr = tr[mask]
                    n_tr_kept = len(tr)
                    n_tr_removed = n_tr_raw - n_tr_kept

                    tr_df = mdf.iloc[tr]
                    va_df = mdf.iloc[va]

                    fb = _instantiate_features_for_meter(features_factory, meter)
                    X_tr, X_va, cat_cols = _fit_and_transform_fold(fb, tr_df, va_df)
                    if len(X_va) != len(va):
                        raise ValueError(
                            f"FeatureBuilder changed validation row count for {label}: "
                            f"{len(X_va)} != {len(va)}."
                        )
                    if feature_cols is None:
                        feature_cols = list(X_tr.columns)
                        categorical_cols = list(cat_cols)

                    model_obj = _instantiate_model_for_meter(model_factory, meter)
                    model_obj.fit(X_tr, y_m[tr], cat_cols, X_val=X_va, y_val=y_m[va])
                    pred_raw = model_obj.predict(X_va)
                    oof_va = _validate_predictions(pred_raw, len(va), label)
                    oof_m[va] = oof_va
                    best_iter = _extract_best_iteration(model_obj)
                    dt_fold = time.perf_counter() - t_fold

                    if return_models:
                        models_out[(meter, k)] = model_obj

                    # Per-fold stats for checkpoint
                    diff_all = y_m[va] - oof_va
                    va_keep = keep_m[va]
                    sse_f_all = float(np.sum(diff_all * diff_all))
                    sse_f_mask = float(np.sum(diff_all[va_keep] * diff_all[va_keep]))
                    n_f_mask = int(va_keep.sum())

                    if oof_ckpt_file is not None and meta_ckpt_file is not None:
                        atomic_write_npy(oof_ckpt_file, oof_va)
                        atomic_write_json(
                            meta_ckpt_file,
                            {
                                "fingerprint": fingerprint,
                                "meter": meter,
                                "fold": k,
                                "n_tr_raw": n_tr_raw,
                                "n_tr_kept": n_tr_kept,
                                "n_tr_removed": n_tr_removed,
                                "n_va": len(va),
                                "n_va_masked": n_f_mask,
                                "rmsle_masked": _rmse_from_sse(sse_f_mask, n_f_mask),
                                "rmsle_all_rows": _rmse_from_sse(sse_f_all, len(va)),
                                "best_iteration": best_iter,
                                "feature_cols": list(X_tr.columns),
                                "categorical_cols": list(cat_cols),
                                "runtime_sec": round(dt_fold, 3),
                            },
                        )

                    if verbose:
                        pct_rem = (100.0 * n_tr_removed / n_tr_raw) if n_tr_raw > 0 else 0.0
                        r_m = _rmse_from_sse(sse_f_mask, n_f_mask)
                        r_str = f"{r_m:.6f}" if r_m is not None else "null"
                        print(
                            f"  [CV] {label} | tr={n_tr_kept:,}/{n_tr_raw:,} "
                            f"(-{pct_rem:.2f}%) | va={len(va):,} | "
                            f"rmsle={r_str} | {dt_fold:.1f}s | {format_memory_info()}",
                            flush=True,
                        )

                    del tr_df, va_df, X_tr, X_va, fb, pred_raw
                    if not return_models:
                        del model_obj
                    release_memory()
                    check_memory_budget(
                        soft_rss_gib, hard_rss_gib, context=label, raise_on_hard=True
                    )

                # Accumulate exact SSEs & cleaning totals
                diff_va = y_m[va] - oof_m[va]
                va_keep = keep_m[va]
                sse_all = float(np.sum(diff_va * diff_va))
                sse_msk = float(np.sum(diff_va[va_keep] * diff_va[va_keep]))
                cnt_all = len(va)
                cnt_msk = int(va_keep.sum())

                total_sse_all += sse_all
                total_n_all += cnt_all
                total_sse_masked += sse_msk
                total_n_masked += cnt_msk
                meter_sse_all[meter] += sse_all
                meter_n_all[meter] += cnt_all
                meter_sse_masked[meter] += sse_msk
                meter_n_masked[meter] += cnt_msk
                fold_sse_all[k] += sse_all
                fold_n_all[k] += cnt_all
                fold_sse_masked[k] += sse_msk
                fold_n_masked[k] += cnt_msk

                clean_seen[meter] += n_tr_raw
                clean_removed[meter] += n_tr_removed
                fold_details.append(
                    {
                        "meter": meter,
                        "fold": k,
                        "resumed": resumed_ok,
                        "n_tr_raw": n_tr_raw,
                        "n_tr_kept": n_tr_kept,
                        "n_tr_removed": n_tr_removed,
                        "removed_pct": round(100.0 * n_tr_removed / n_tr_raw, 4) if n_tr_raw > 0 else 0.0,
                        "n_va": cnt_all,
                        "n_va_masked": cnt_msk,
                        "rmsle_masked": _rmse_from_sse(sse_msk, cnt_msk),
                        "rmsle_all_rows": _rmse_from_sse(sse_all, cnt_all),
                        "best_iteration": best_iter,
                        "runtime_sec": round(dt_fold, 3),
                    }
                )

            # Assert 100% disjoint full validation coverage for this meter
            if not (covered_m == 1).all():
                raise RuntimeError(
                    f"OOF coverage violation on meter={meter}: "
                    f"missing={int((covered_m == 0).sum())}, dup={int((covered_m > 1).sum())}."
                )
            if not np.isfinite(oof_m).all():
                raise ValueError(f"Non-finite OOF predictions detected on meter={meter}.")
            if (oof_m < 0.0).any():
                raise ValueError(f"Negative OOF predictions detected on meter={meter}.")

            if is_df_input and oof_global is not None and global_idx is not None:
                oof_global[global_idx] = oof_m

            if oof_pq_tmp is not None:
                tbl = pa.Table.from_pandas(
                    pd.DataFrame(
                        {
                            "building_id": mdf["building_id"].to_numpy(dtype=np.int16),
                            "site_id": mdf["site_id"].to_numpy(dtype=np.int8),
                            "meter": mdf["meter"].to_numpy(dtype=np.int8),
                            "timestamp": pd.to_datetime(mdf["timestamp"]).dt.as_unit("ns"),
                            "y_log": y_m.astype(np.float64),
                            "oof_log": oof_m.astype(np.float64),
                            "eval_keep": keep_m.astype(bool),
                        }
                    ),
                    preserve_index=False,
                )
                if oof_pq_writer is None:
                    oof_pq_writer = pq.ParquetWriter(oof_pq_tmp, tbl.schema, compression="snappy")
                oof_pq_writer.write_table(tbl)
                del tbl

            del mdf, y_m, folds_m, keep_m, oof_m, covered_m
            release_memory()

        if oof_pq_writer is not None and oof_pq_tmp is not None and oof_out is not None:
            oof_pq_writer.close()
            oof_pq_writer = None
            oof_pq_tmp.replace(oof_out)

        if oof_out is not None and oof_out.suffix == ".npy":
            if oof_global is None:
                raise ValueError("record_oof_path='.npy' requires DataFrame input; use '.parquet' for loaders.")
            atomic_write_npy(oof_out, oof_global)
    except BaseException:
        if oof_pq_writer is not None:
            oof_pq_writer.close()
        if oof_pq_tmp is not None and oof_pq_tmp.exists():
            oof_pq_tmp.unlink(missing_ok=True)
        raise

    if is_df_input and oof_global is not None and y_global is not None:
        assert isinstance(base_or_meter_loader, pd.DataFrame)
        if meter_list is None:
            scores = compute_cv_metrics(y_global, oof_global, base_or_meter_loader)
        else:
            sel_rows = base_or_meter_loader["meter"].isin(meters).to_numpy()
            scores = compute_cv_metrics(
                y_global[sel_rows], oof_global[sel_rows], base_or_meter_loader.loc[sel_rows]
            )
    else:
        rmsle_masked = _rmse_from_sse(total_sse_masked, total_n_masked)
        rmsle_all = _rmse_from_sse(total_sse_all, total_n_all)
        all_meters_keys = sorted(set(C.METERS) | set(meters))
        rmsle_by_meter: dict[str, float | None] = {}
        rmsle_all_by_meter: dict[str, float | None] = {}
        rows_by_meter: dict[str, dict[str, int]] = {}
        scores = {
            "rmsle": rmsle_masked,
            "rmsle_masked": rmsle_masked,
            "rmsle_all_rows": rmsle_all,
            "pooled_oof_rmsle": rmsle_masked,
        }
        for m in all_meters_keys:
            cnt_a = meter_n_all.get(m, 0)
            cnt_k = meter_n_masked.get(m, 0)
            vm = _rmse_from_sse(meter_sse_masked.get(m, 0.0), cnt_k)
            va_s = _rmse_from_sse(meter_sse_all.get(m, 0.0), cnt_a)
            rmsle_by_meter[str(m)] = vm
            rmsle_all_by_meter[str(m)] = va_s
            rows_by_meter[str(m)] = {
                "total": cnt_a,
                "masked_kept": cnt_k,
                "masked_excluded": cnt_a - cnt_k,
            }
            if cnt_k > 0:
                scores[f"rmsle_meter{m}"] = vm

        scores["rmsle_by_meter"] = rmsle_by_meter
        scores["rmsle_all_rows_by_meter"] = rmsle_all_by_meter
        scores["rmsle_by_fold"] = {
            str(k): _rmse_from_sse(fold_sse_masked[k], fold_n_masked[k]) for k in range(C.N_FOLDS)
        }
        scores["rmsle_all_rows_by_fold"] = {
            str(k): _rmse_from_sse(fold_sse_all[k], fold_n_all[k]) for k in range(C.N_FOLDS)
        }
        scores["rows"] = {
            "total": total_n_all,
            "masked_kept": total_n_masked,
            "masked_excluded": total_n_all - total_n_masked,
            "by_meter": rows_by_meter,
            "by_fold": {
                str(k): {
                    "total": fold_n_all[k],
                    "masked_kept": fold_n_masked[k],
                    "masked_excluded": fold_n_all[k] - fold_n_masked[k],
                }
                for k in range(C.N_FOLDS)
            },
        }

    tot_seen = sum(clean_seen.values())
    tot_rem = sum(clean_removed.values())
    cleaning_summary: dict[str, Any] = {
        "removed_pct_all": round(100.0 * tot_rem / tot_seen, 4) if tot_seen > 0 else 0.0,
        "total_seen_across_folds": tot_seen,
        "total_removed_across_folds": tot_rem,
    }
    for m in sorted(set(C.METERS) | set(meters)):
        s_m = clean_seen.get(m, 0)
        r_m = clean_removed.get(m, 0)
        cleaning_summary[f"removed_pct_meter{m}"] = (
            round(100.0 * r_m / s_m, 4) if s_m > 0 else None
        )

    runtime_sec = time.perf_counter() - t_start
    result: dict[str, Any] = {
        "scores": scores,
        "oof": oof_global,
        "cleaning_summary": cleaning_summary,
        "fold_details": fold_details,
        "feature_cols": feature_cols or [],
        "categorical_cols": categorical_cols or [],
        "runtime_sec": round(runtime_sec, 3),
        "runtime_min": round(runtime_sec / 60.0, 4),
        "peak_ram_gib": round(get_peak_ram_gib(), 4),
        "protocol_tag": protocol_tag,
    }
    if return_models:
        result["models"] = models_out
    return result


def run_temporal_eval(
    base_or_meter_loader: pd.DataFrame | Mapping[int, str | Path] | Callable[[int], pd.DataFrame],
    *,
    clean_fn: Callable[[pd.DataFrame], np.ndarray] | None = None,
    features_factory: Callable[..., Any] = BasicFeatures,
    model_factory: Callable[..., Any] = BasicModel,
    meter_list: Sequence[int] | None = None,
    train_months: Sequence[int] = (1, 2, 3, 4, 5, 6, 7, 8, 9),
    val_months: Sequence[int] = (10, 11, 12),
    protocol_tag: str = "diagnostic_temporal_holdout",
    soft_rss_gib: float = 6.5,
    hard_rss_gib: float = 9.5,
    verbose: bool = True,
) -> dict[str, Any]:
    """Temporal holdout evaluation (default: train months 1..9 -> val months 10..12).

    `protocol_tag` must explicitly distinguish `'diagnostic_temporal_holdout'`
    (when features/params/weights were chosen using full-2016 CV) vs
    `'honest_temporal_holdout'`.
    """
    if protocol_tag not in VALID_TEMPORAL_TAGS:
        raise ValueError(
            f"protocol_tag must be one of {sorted(VALID_TEMPORAL_TAGS)}, got {protocol_tag!r}."
        )
    tr_set = set(int(m) for m in train_months)
    va_set = set(int(m) for m in val_months)
    if tr_set & va_set:
        raise ValueError(f"train_months and val_months overlap: {sorted(tr_set & va_set)}")

    t_start = time.perf_counter()
    _, meters, load_meter = _resolve_meter_iterator(base_or_meter_loader, meter_list)

    tot_sse_m = 0.0
    tot_n_m = 0
    tot_sse_a = 0.0
    tot_n_a = 0
    by_meter: dict[str, float | None] = {str(m): None for m in sorted(set(C.METERS) | set(meters))}
    by_meter_all: dict[str, float | None] = {str(m): None for m in sorted(set(C.METERS) | set(meters))}
    meter_rows: dict[str, dict[str, int]] = {}

    for meter in meters:
        mdf, _ = load_meter(meter)
        if len(mdf) == 0:
            continue
        mdf = mdf.reset_index(drop=True)
        months = pd.to_datetime(mdf["timestamp"]).dt.month.to_numpy()
        tr = np.where(np.isin(months, list(tr_set)))[0]
        va = np.where(np.isin(months, list(va_set)))[0]
        if len(tr) == 0 or len(va) == 0:
            continue

        n_tr_raw = len(tr)
        if clean_fn is not None:
            mask = np.asarray(clean_fn(mdf.iloc[tr].reset_index(drop=True)), dtype=bool)
            if mask.shape != (n_tr_raw,):
                raise ValueError(f"clean_fn shape mismatch on temporal meter={meter}.")
            tr = tr[mask]

        y_m = np.log1p(mdf["meter_reading"].to_numpy(dtype=np.float64))
        keep_m = eval_mask(mdf)

        fb = _instantiate_features_for_meter(features_factory, meter)
        X_tr, X_va, cat_cols = _fit_and_transform_fold(fb, mdf.iloc[tr], mdf.iloc[va])
        model_obj = _instantiate_model_for_meter(model_factory, meter)
        model_obj.fit(X_tr, y_m[tr], cat_cols, X_val=X_va, y_val=y_m[va])
        pred_va = _validate_predictions(model_obj.predict(X_va), len(va), f"temporal_m{meter}")

        diff = y_m[va] - pred_va
        vk = keep_m[va]
        sse_a = float(np.sum(diff * diff))
        sse_m = float(np.sum(diff[vk] * diff[vk]))
        na = len(va)
        nm = int(vk.sum())
        tot_sse_a += sse_a
        tot_n_a += na
        tot_sse_m += sse_m
        tot_n_m += nm
        by_meter[str(meter)] = _rmse_from_sse(sse_m, nm)
        by_meter_all[str(meter)] = _rmse_from_sse(sse_a, na)
        meter_rows[str(meter)] = {
            "n_tr_raw": n_tr_raw,
            "n_tr_kept": len(tr),
            "n_tr_removed": n_tr_raw - len(tr),
            "n_va": na,
            "n_va_masked": nm,
        }
        if verbose:
            print(
                f"  [TEMPORAL:{protocol_tag}] meter={meter} | tr={len(tr):,}/{n_tr_raw:,} | "
                f"va={na:,} | rmsle={by_meter[str(meter)]:.6f}",
                flush=True,
            )
        del mdf, X_tr, X_va, fb, model_obj, pred_va
        release_memory()
        check_memory_budget(soft_rss_gib, hard_rss_gib, context=f"temporal_m{meter}")

    runtime_sec = time.perf_counter() - t_start
    return {
        "protocol_tag": protocol_tag,
        "train_months": sorted(tr_set),
        "val_months": sorted(va_set),
        "rmsle": _rmse_from_sse(tot_sse_m, tot_n_m),
        "rmsle_masked": _rmse_from_sse(tot_sse_m, tot_n_m),
        "rmsle_all_rows": _rmse_from_sse(tot_sse_a, tot_n_a),
        "rmsle_meter0": by_meter.get("0"),
        "rmsle_by_meter": by_meter,
        "rmsle_all_rows_by_meter": by_meter_all,
        "rows": {"val_total": tot_n_a, "val_masked_kept": tot_n_m, "by_meter": meter_rows},
        "runtime_sec": round(runtime_sec, 3),
        "peak_ram_gib": round(get_peak_ram_gib(), 4),
    }


def evaluate_decision(
    rmsle: float | None,
    ref_rmsle: float | None,
    meter_scores: Mapping[str | int, float | None],
    ref_meter_scores: Mapping[str | int, float | None] | None,
    *,
    sig_tol: float = 0.0005,
    is_baseline: bool = False,
) -> dict[str, Any]:
    """Evaluate ACCEPT/REJECT using strict contract rule (DEC-004).

    Rule: `delta < 0` AND majority of compared meters non-worsening (`m_delta <= 0.0`;
    for 4 meters this requires `>= 3/4`). Also returns `significant_0005` flag.
    """
    if is_baseline:
        return {
            "decision": "baseline",
            "delta_vs_ref": 0.0,
            "meters_not_worse": sum(1 for v in meter_scores.values() if v is not None),
            "meters_compared": sum(1 for v in meter_scores.values() if v is not None),
            "required_not_worse": 3,
            "significant_0005": False,
            "meter_deltas": {str(k): 0.0 for k, v in meter_scores.items() if v is not None},
        }
    if rmsle is None or ref_rmsle is None or ref_meter_scores is None:
        return {
            "decision": "pending_ref",
            "delta_vs_ref": None,
            "meters_not_worse": 0,
            "meters_compared": 0,
            "required_not_worse": 3,
            "significant_0005": None,
            "meter_deltas": {},
        }

    norm_cur = {str(k).replace("rmsle_meter", ""): v for k, v in meter_scores.items() if v is not None}
    norm_ref = {str(k).replace("rmsle_meter", ""): v for k, v in ref_meter_scores.items() if v is not None}
    common = sorted(set(norm_cur) & set(norm_ref))
    meter_deltas = {m: float(norm_cur[m]) - float(norm_ref[m]) for m in common}
    meters_not_worse = sum(1 for d in meter_deltas.values() if d <= 0.0)
    required = 3 if len(common) == 4 else (len(common) // 2 + 1)
    delta = float(rmsle) - float(ref_rmsle)
    accepted = (delta < 0.0) and (len(common) > 0) and (meters_not_worse >= required)
    return {
        "decision": "accept" if accepted else "reject",
        "delta_vs_ref": delta,
        "meters_not_worse": meters_not_worse,
        "meters_compared": len(common),
        "required_not_worse": required,
        "significant_0005": bool(abs(delta) >= float(sig_tol)),
        "meter_deltas": meter_deltas,
    }


def _upsert_dataframe_csv(
    csv_path: Path,
    row_dict: Mapping[str, Any],
    columns: list[str] | None = None,
) -> Path:
    assert_not_protected_path(csv_path)
    exp_id = str(row_dict["exp_id"])
    new_row = pd.DataFrame([dict(row_dict)])
    if csv_path.exists() and csv_path.stat().st_size > 0:
        old_df = pd.read_csv(csv_path)
        old_df = old_df[old_df["exp_id"].astype(str) != exp_id]
        merged = pd.concat([old_df, new_row], ignore_index=True)
    else:
        merged = new_row

    if columns is not None:
        for c in columns:
            if c not in merged.columns:
                merged[c] = np.nan
        merged = merged[columns]
    merged = merged.sort_values("exp_id", kind="stable").reset_index(drop=True)
    return atomic_write_csv(csv_path, merged, index=False)


def upsert_ablation_row(
    csv_path: str | Path,
    row_dict: Mapping[str, Any],
    *,
    details_csv_path: str | Path | None = None,
    details_dict: Mapping[str, Any] | None = None,
    details_columns: list[str] | None = None,
) -> tuple[Path, Path | None]:
    """Atomically upsert exact 7-column contract ablation CSV + optional details CSV."""
    missing = [c for c in CONTRACT_ABLATION_COLUMNS if c not in row_dict]
    if missing:
        raise ValueError(f"row_dict missing required contract columns: {missing}")

    contract_row = {c: row_dict[c] for c in CONTRACT_ABLATION_COLUMNS}
    main_out = _upsert_dataframe_csv(
        Path(csv_path), contract_row, columns=CONTRACT_ABLATION_COLUMNS
    )

    det_out: Path | None = None
    if details_csv_path is not None and details_dict is not None:
        det_path = Path(details_csv_path)
        if details_columns is not None:
            cols = list(details_columns)
            for k in details_dict.keys():
                if k not in cols:
                    cols.append(k)
        else:
            cols = None
        det_out = _upsert_dataframe_csv(det_path, details_dict, columns=cols)

    return main_out, det_out
