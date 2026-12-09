"""ASHRAE GEPIII model wrappers, validation helpers, and OOF blending utilities.

Implements the Task D contract (`PROJECT_CONTRACT.md` §5) and architecture decisions:
- `DEC-006`: Explicit early-stopping metadata (`used_early_stopping_`, `best_iteration_`)
  and cross-fitted simplex blend weights (`cross_fitted_blend_weights`) alongside
  multi-start OOF weight optimization (`optimize_blend_weights`).
- `DEC-008`: `RidgeModel` with train-fit sparse preprocessing (no dense OHE, no
  `.toarray()`) and exact contract alias `Ridge = RidgeModel`.
- `DEC-013`: No silent per-model Hampel filtering in `RidgeModel`.
- `DEC-018`: Both 0-arg constructors (`Model()`) for verbatim `common.run_cv` and
  meter-aware instantiation (`Model(meter=m)` / `Model.for_meter(m)`) without
  injecting a constant `meter` column into `X`.

Hardware policy: CPU-only (macOS Apple M1 Pro ARM64, 16 GiB RAM), default thread
cap `6`, zero nested parallelism, chunked inference for `RidgeModel` and blend
utilities, and atomic persistence (`<target>.tmp.<pid>` + `os.replace`).
"""

from __future__ import annotations

import gc
import importlib
import inspect
import json
import os
import shutil
import tarfile
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from sklearn.linear_model import Ridge as SklearnRidge
from sklearn.preprocessing import OneHotEncoder

from src import config as C

DEFAULT_THREADS: int = 6
DEFAULT_CHUNK_SIZE: int = 1_000_000
_INT32_MAX: int = int(np.iinfo(np.int32).max)
_INT32_MIN: int = int(np.iinfo(np.int32).min)
_ARCHIVE_SUFFIXES: frozenset[str] = frozenset(
    {".tar", ".bundle", ".ens", ".pkl", ".joblib", ".bin"}
)


# ---------------------------------------------------------------------------
# Internal atomic persistence & validation utilities
# ---------------------------------------------------------------------------


def _atomic_tmp_path(target: Path) -> Path:
    """Return sibling staging path `<target>.tmp.<pid>` for atomic replacement."""
    return target.parent / f"{target.name}.tmp.{os.getpid()}"


def _atomic_joblib_dump(payload: Any, path: str | Path, compress: int = 0) -> Path:
    """Atomically write a joblib payload to `path` via `<target>.tmp.<pid>` + `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _atomic_tmp_path(target)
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


def _atomic_write_json(payload: Any, path: str | Path) -> Path:
    """Atomically write UTF-8 JSON to `path` with flush + fsync."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _atomic_tmp_path(target)
    try:
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _lookup_meter_entry(
    mapping: Mapping[Any, Any] | None, meter: int | None
) -> Any | None:
    """Lookup `meter` in a dict keyed by `int` or stringified `int`."""
    if mapping is None or meter is None:
        return None
    m_int = int(meter)
    if m_int in mapping:
        return mapping[m_int]
    m_str = str(m_int)
    if m_str in mapping:
        return mapping[m_str]
    return None


def _ensure_dataframe(
    X: pd.DataFrame,
    feature_names: list[str] | None = None,
    *,
    allow_empty: bool = False,
    context: str = "",
) -> pd.DataFrame:
    """Validate DataFrame input and strictly align column names/order without copying."""
    prefix = f"[{context}] " if context else ""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"{prefix}Expected pandas DataFrame, got {type(X).__name__}.")

    cols = list(X.columns)
    if len(cols) == 0:
        raise ValueError(f"{prefix}Input DataFrame has zero columns.")
    if len(set(cols)) != len(cols):
        seen: set[Any] = set()
        dups = [c for c in cols if (c in seen or seen.add(c))]
        raise ValueError(f"{prefix}Input DataFrame has duplicate columns: {dups[:10]}.")
    if not allow_empty and len(X) == 0:
        raise ValueError(f"{prefix}Input DataFrame has zero rows.")

    if feature_names is None:
        return X

    if cols == feature_names:
        return X

    col_set = set(cols)
    expected_set = set(feature_names)
    missing = [c for c in feature_names if c not in col_set]
    extra = [c for c in cols if c not in expected_set]
    if missing or extra:
        parts = []
        if missing:
            parts.append(f"missing={missing[:10]}")
        if extra:
            parts.append(f"unexpected={extra[:10]}")
        raise ValueError(
            f"{prefix}Feature column mismatch ({', '.join(parts)}). "
            f"Expected {len(feature_names)} columns, got {len(cols)}."
        )
    # Exact same column set in a different order -> reindex column order only.
    return X[feature_names]


def _normalize_categorical_cols(
    categorical_cols: Sequence[str] | None, feature_names: list[str], context: str = ""
) -> list[str]:
    """Return deduplicated list of categorical column names validated against `feature_names`."""
    if categorical_cols is None:
        return []
    if isinstance(categorical_cols, (str, bytes)):
        raise TypeError(
            f"[{context}] categorical_cols must be a sequence of column names, not str/bytes."
        )
    out = list(dict.fromkeys(str(c) for c in categorical_cols))
    feat_set = set(feature_names)
    missing = [c for c in out if c not in feat_set]
    if missing:
        raise ValueError(
            f"[{context}] categorical_cols not found in X: {missing[:10]}."
        )
    return out


def _validate_target(
    y_log: Any, expected_len: int, *, context: str = "", name: str = "y_log"
) -> np.ndarray:
    """Validate 1D finite float64 target array with matching row count."""
    prefix = f"[{context}] " if context else ""
    try:
        arr = np.asarray(y_log, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{prefix}{name} could not be converted to float64 array.") from exc

    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(f"{prefix}{name} must be 1D, got shape {arr.shape}.")
    if len(arr) != expected_len:
        raise ValueError(
            f"{prefix}Length mismatch: len(X)={expected_len} != len({name})={len(arr)}."
        )
    if len(arr) == 0:
        raise ValueError(f"{prefix}{name} must not be empty.")
    if not np.all(np.isfinite(arr)):
        n_nan = int(np.isnan(arr).sum())
        n_posinf = int(np.isposinf(arr).sum())
        n_neginf = int(np.isneginf(arr).sum())
        raise ValueError(
            f"{prefix}{name} contains non-finite values "
            f"(nan={n_nan}, +inf={n_posinf}, -inf={n_neginf})."
        )
    return arr


def _validate_val_pair(X_val: Any, y_val: Any, context: str) -> bool:
    """Ensure `X_val` and `y_val` are either both provided or both None."""
    if (X_val is None) != (y_val is None):
        raise ValueError(
            f"[{context}] X_val and y_val must both be provided or both be None."
        )
    return X_val is not None


def _series_to_float32_array(series: pd.Series) -> np.ndarray:
    """Convert Series to float32 numpy array, avoiding copy when already float32."""
    if isinstance(series.dtype, pd.api.extensions.ExtensionDtype):
        return series.to_numpy(dtype=np.float32, na_value=np.nan)
    return series.to_numpy(dtype=np.float32, copy=False)


def _choose_high_int32_sentinel(valid_ints: np.ndarray) -> int:
    """Pick a non-negative int32 sentinel that avoids colliding with small unseen codes."""
    if valid_ints.size == 0:
        return _INT32_MAX
    max_v = int(valid_ints.max())
    if max_v < _INT32_MAX:
        return _INT32_MAX
    used = set(np.unique(valid_ints).tolist())
    candidate = _INT32_MAX - 1
    while candidate >= 0 and candidate in used:
        candidate -= 1
    if candidate < 0:
        raise ValueError("Cannot allocate unused non-negative int32 categorical sentinel.")
    return candidate


def _prepare_int_categoricals(
    X: pd.DataFrame,
    cat_cols: list[str],
    sentinels: dict[str, int] | None,
    *,
    fit: bool,
    force_int32: bool,
    high_sentinel: bool,
    context: str,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Cast categorical columns to non-negative integer codes without mutating `X`.

    Performs zero copy when columns already satisfy integer non-negative requirements.
    """
    if not cat_cols:
        return X, {} if fit else (sentinels or {})

    out_sentinels: dict[str, int] = {} if fit else dict(sentinels or {})
    replacements: dict[str, np.ndarray] = {}

    for col in cat_cols:
        s = X[col]
        dtype = s.dtype

        if (
            not isinstance(dtype, pd.api.extensions.ExtensionDtype)
            and np.issubdtype(dtype, np.integer)
        ):
            vals = s.to_numpy(copy=False)
            min_v = int(vals.min()) if vals.size > 0 else 0
            max_v = int(vals.max()) if vals.size > 0 else 0
            if max_v > _INT32_MAX:
                raise ValueError(
                    f"[{context}] Categorical column '{col}' exceeds int32 max ({max_v})."
                )
            has_neg = min_v < 0
            if fit:
                if has_neg:
                    good = vals[vals >= 0]
                    if high_sentinel:
                        sent = _choose_high_int32_sentinel(good)
                    else:
                        sent = int(good.max()) + 1 if good.size > 0 else 0
                else:
                    if high_sentinel:
                        sent = _choose_high_int32_sentinel(vals)
                    else:
                        if max_v >= _INT32_MAX:
                            sent = _choose_high_int32_sentinel(vals)
                        else:
                            sent = max_v + 1
                out_sentinels[col] = int(sent)
            else:
                if col not in out_sentinels:
                    raise RuntimeError(
                        f"[{context}] Missing fitted sentinel for categorical column '{col}'."
                    )
                sent = out_sentinels[col]

            if has_neg:
                arr = vals.astype(np.int32, copy=True)
                arr[vals < 0] = np.int32(sent)
                replacements[col] = arr
            elif force_int32 and vals.dtype != np.int32:
                replacements[col] = vals.astype(np.int32, copy=False)
            continue

        # Float, nullable integer, boolean, or non-integer categorical column.
        if isinstance(dtype, pd.CategoricalDtype):
            raw_vals = s.to_numpy()
            try:
                fvals = raw_vals.astype(np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"[{context}] Categorical column '{col}' must hold integer codes, "
                    f"got non-numeric category dtype."
                ) from exc
        else:
            try:
                if isinstance(dtype, pd.api.extensions.ExtensionDtype):
                    fvals = s.to_numpy(dtype=np.float64, na_value=np.nan)
                else:
                    fvals = s.to_numpy(dtype=np.float64, copy=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"[{context}] Categorical column '{col}' must hold numeric integer codes."
                ) from exc

        if np.any(np.isinf(fvals)):
            raise ValueError(
                f"[{context}] Categorical column '{col}' contains +/-inf values."
            )

        is_nan = np.isnan(fvals)
        is_bad = is_nan | (fvals < 0.0)
        good_f = fvals[~is_bad]
        if good_f.size > 0:
            if not np.all(np.floor(good_f) == good_f):
                raise ValueError(
                    f"[{context}] Categorical column '{col}' contains non-integer float values."
                )
            max_f = float(good_f.max())
            if max_f > float(_INT32_MAX):
                raise ValueError(
                    f"[{context}] Categorical column '{col}' exceeds int32 max ({max_f})."
                )

        if fit:
            good_i = good_f.astype(np.int64)
            if high_sentinel:
                sent = _choose_high_int32_sentinel(good_i)
            else:
                if good_i.size == 0:
                    sent = 0
                elif int(good_i.max()) >= _INT32_MAX:
                    sent = _choose_high_int32_sentinel(good_i)
                else:
                    sent = int(good_i.max()) + 1
            out_sentinels[col] = int(sent)
        else:
            if col not in out_sentinels:
                raise RuntimeError(
                    f"[{context}] Missing fitted sentinel for categorical column '{col}'."
                )
            sent = out_sentinels[col]

        arr = np.empty(len(fvals), dtype=np.int32)
        arr[is_bad] = np.int32(sent)
        if good_f.size > 0:
            arr[~is_bad] = good_f.astype(np.int32)
        replacements[col] = arr

    if not replacements:
        return X, out_sentinels

    # Shallow copy shares untouched numeric columns without mutating caller's DataFrame.
    out_df = X.copy(deep=False)
    for col, arr in replacements.items():
        out_df[col] = arr
    return out_df, out_sentinels


def _validate_positive_threads(n_threads: int, name: str) -> int:
    val = int(n_threads)
    if val < 1:
        raise ValueError(f"{name} must be >= 1, got {n_threads}.")
    return val


# ---------------------------------------------------------------------------
# 1. Shared validation & OOF blend optimization helpers
# ---------------------------------------------------------------------------


def assert_finite_predictions(preds: np.ndarray, context: str = "") -> np.ndarray:
    """Convert predictions to 1D float64 array and raise ValueError on any NaN/inf.

    Never silently replaces non-finite predictions with 0.
    """
    prefix = f"[{context}] " if context else ""
    try:
        arr = np.asarray(preds, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{prefix}Predictions could not be converted to float64 array."
        ) from exc

    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.ravel()
    if arr.ndim != 1:
        raise ValueError(f"{prefix}Expected 1D predictions, got shape {arr.shape}.")

    if arr.size > 0 and not np.all(np.isfinite(arr)):
        n_nan = int(np.isnan(arr).sum())
        n_posinf = int(np.isposinf(arr).sum())
        n_neginf = int(np.isneginf(arr).sum())
        bad_idx = np.flatnonzero(~np.isfinite(arr))[:5].tolist()
        raise ValueError(
            f"{prefix}Non-finite predictions detected: "
            f"nan={n_nan}, +inf={n_posinf}, -inf={n_neginf} "
            f"(first indices={bad_idx})."
        )
    return arr


def validate_weights(
    weights: Sequence[float] | np.ndarray, n_models: int, tol: float = 1e-6
) -> np.ndarray:
    """Validate simplex blend weights (`len == n_models`, finite, `w >= 0`, `|sum - 1| <= tol`)."""
    if int(n_models) < 1:
        raise ValueError(f"n_models must be >= 1, got {n_models}.")
    if tol < 0.0 or not np.isfinite(tol):
        raise ValueError(f"tol must be finite and >= 0, got {tol}.")
    if weights is None:
        raise ValueError("weights must not be None.")

    try:
        w = np.asarray(weights, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("weights could not be converted to a numeric array.") from exc

    if w.ndim != 1:
        raise ValueError(f"weights must be 1D, got shape {w.shape}.")
    if len(w) != int(n_models):
        raise ValueError(
            f"weights length mismatch: expected {n_models}, got {len(w)}."
        )
    if not np.all(np.isfinite(w)):
        raise ValueError(f"weights contain non-finite values: {w.tolist()}.")
    if np.any(w < 0.0):
        raise ValueError(f"weights must all be >= 0, got {w.tolist()}.")
    total = float(np.sum(w))
    if abs(total - 1.0) > tol:
        raise ValueError(
            f"weights must sum to 1.0 within tol={tol:g}, got sum={total:.12g}."
        )
    # Normalize signed zero (-0.0 -> 0.0) without altering magnitudes.
    return np.where(w == 0.0, 0.0, w)


def _validate_oof_inputs(
    oof_dict: Mapping[str, np.ndarray],
    y_log: np.ndarray,
    mask: np.ndarray | None,
    *,
    context: str,
) -> tuple[list[str], list[np.ndarray], np.ndarray, np.ndarray | None, int]:
    """Validate shapes and optional mask for OOF blend functions without huge copies."""
    if not isinstance(oof_dict, Mapping) or len(oof_dict) == 0:
        raise ValueError(f"[{context}] oof_dict must be a non-empty mapping.")

    y_arr = np.asarray(y_log, dtype=np.float64)
    if y_arr.ndim != 1 or len(y_arr) == 0:
        raise ValueError(
            f"[{context}] y_log must be a non-empty 1D array, got shape {y_arr.shape}."
        )
    n_total = len(y_arr)

    names: list[str] = []
    arrays: list[np.ndarray] = []
    for key, val in oof_dict.items():
        arr = np.asarray(val)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr.ravel()
        if arr.ndim != 1 or len(arr) != n_total:
            raise ValueError(
                f"[{context}] OOF array for '{key}' has shape {arr.shape}, "
                f"expected ({n_total},)."
            )
        names.append(str(key))
        arrays.append(arr)

    mask_arr: np.ndarray | None = None
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.ndim != 1 or len(mask_arr) != n_total:
            raise ValueError(
                f"[{context}] mask must be 1D boolean of length {n_total}, "
                f"got shape {mask_arr.shape}."
            )
        n_active = int(np.count_nonzero(mask_arr))
        if n_active == 0:
            raise ValueError(f"[{context}] mask selects zero active rows.")
    else:
        n_active = n_total

    return names, arrays, y_arr, mask_arr, n_active


def _project_simplex_weights(w: np.ndarray) -> np.ndarray:
    """Clip tiny numerical negatives and renormalize onto the unit simplex."""
    w_proj = np.clip(np.asarray(w, dtype=np.float64), 0.0, None)
    s = float(np.sum(w_proj))
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError(f"Cannot normalize degenerate weight vector: {w.tolist()}.")
    w_proj /= s
    return np.where(w_proj == 0.0, 0.0, w_proj)


def _chunked_residual_gram(
    arrays: list[np.ndarray],
    names: list[str],
    y_arr: np.ndarray,
    mask_arr: np.ndarray | None,
    n_active: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    context: str = "optimize_blend_weights",
) -> np.ndarray:
    """Compute residual Gram matrix `Q = (1/n) E^T E` in bounded-RAM chunks.

    Since `sum(w) == 1`, `P @ w - y == (P - y[:, None]) @ w == E @ w`, so
    `MSE(w) = w^T Q w` without subtracting large `y^2` terms.
    """
    m = len(arrays)
    n_total = len(y_arr)
    gram_sum = np.zeros((m, m), dtype=np.float64)

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        if mask_arr is not None:
            sel = mask_arr[start:end]
            if not np.any(sel):
                continue
            y_c = np.asarray(y_arr[start:end][sel], dtype=np.float64)
            assert_finite_predictions(y_c, context=f"{context}.y_log[{start}:{end}]")
            n_c = len(y_c)
            err = np.empty((n_c, m), dtype=np.float64)
            for j, (name, arr) in enumerate(zip(names, arrays)):
                p_c = assert_finite_predictions(
                    arr[start:end][sel], context=f"{context}.oof[{name}][{start}:{end}]"
                )
                err[:, j] = p_c - y_c
        else:
            y_c = np.asarray(y_arr[start:end], dtype=np.float64)
            assert_finite_predictions(y_c, context=f"{context}.y_log[{start}:{end}]")
            n_c = len(y_c)
            err = np.empty((n_c, m), dtype=np.float64)
            for j, (name, arr) in enumerate(zip(names, arrays)):
                p_c = assert_finite_predictions(
                    arr[start:end], context=f"{context}.oof[{name}][{start}:{end}]"
                )
                err[:, j] = p_c - y_c

        gram_sum += err.T @ err

    q_mat = gram_sum / float(n_active)
    # Enforce exact symmetry after floating-point accumulation.
    q_mat = 0.5 * (q_mat + q_mat.T)
    return q_mat


def _chunked_blend_rmsle(
    arrays: list[np.ndarray],
    y_arr: np.ndarray,
    weights: np.ndarray,
    mask_arr: np.ndarray | None,
    n_active: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> float:
    """Compute exact chunked RMSLE in log1p space for a candidate simplex vector."""
    n_total = len(y_arr)
    sse = 0.0
    nz = [(j, float(weights[j])) for j in range(len(arrays)) if weights[j] > 0.0]

    for start in range(0, n_total, chunk_size):
        end = min(start + chunk_size, n_total)
        if mask_arr is not None:
            sel = mask_arr[start:end]
            if not np.any(sel):
                continue
            y_c = y_arr[start:end][sel]
            pred = np.zeros(len(y_c), dtype=np.float64)
            for j, wj in nz:
                pred += wj * np.asarray(arrays[j][start:end][sel], dtype=np.float64)
        else:
            y_c = y_arr[start:end]
            pred = np.zeros(len(y_c), dtype=np.float64)
            for j, wj in nz:
                pred += wj * np.asarray(arrays[j][start:end], dtype=np.float64)
        diff = pred - y_c
        sse += float(np.dot(diff, diff))

    return float(np.sqrt(max(0.0, sse / float(n_active))))


def optimize_blend_weights(
    oof_dict: dict[str, np.ndarray],
    y_log: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[dict[str, float], float]:
    """Find simplex weights minimizing log1p-space RMSLE via deterministic multi-start SLSQP.

    Starts from equal weights and every single-model vertex, and evaluates all
    vertices directly as candidates so the returned blend RMSLE is guaranteed to
    be `<=` the best single model.

    Note (`DEC-006`): When called on full OOF predictions, label the resulting
    score as `selection_cv` (same-OOF optimism); use `cross_fitted_blend_weights`
    for out-of-fold weight evaluation.
    """
    names, arrays, y_arr, mask_arr, n_active = _validate_oof_inputs(
        oof_dict, y_log, mask, context="optimize_blend_weights"
    )
    m = len(names)
    q_mat = _chunked_residual_gram(
        arrays, names, y_arr, mask_arr, n_active, context="optimize_blend_weights"
    )

    if m == 1:
        w_best = np.array([1.0], dtype=np.float64)
        best_rmsle = _chunked_blend_rmsle(arrays, y_arr, w_best, mask_arr, n_active)
        return {names[0]: 1.0}, best_rmsle

    # Normalize quadratic scale for better SLSQP numerical conditioning.
    scale = float(np.max(np.diag(q_mat)))
    if scale <= 0.0:
        # All models have identically zero error on active rows.
        w_eq = np.full(m, 1.0 / m, dtype=np.float64)
        w_eq = _project_simplex_weights(w_eq)
        return {n: float(w_eq[i]) for i, n in enumerate(names)}, 0.0

    q_scaled = q_mat / scale

    def obj(w: np.ndarray) -> float:
        return float(w @ (q_scaled @ w))

    def jac(w: np.ndarray) -> np.ndarray:
        return 2.0 * (q_scaled @ w)

    ones = np.ones(m, dtype=np.float64)
    constraints = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: ones},)
    bounds = [(0.0, 1.0)] * m

    # Baseline candidates: every single-model vertex + equal weights (exact tie-break order).
    starts: list[np.ndarray] = [np.full(m, 1.0 / m, dtype=np.float64)]
    candidates: list[np.ndarray] = []
    for i in range(m):
        e_i = np.zeros(m, dtype=np.float64)
        e_i[i] = 1.0
        starts.append(e_i)
        candidates.append(e_i)
    candidates.append(starts[0].copy())

    for x0 in starts:
        res = minimize(
            obj,
            x0,
            method="SLSQP",
            jac=jac,
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-13, "maxiter": 500, "disp": False},
        )
        if res.x is not None and np.all(np.isfinite(res.x)):
            cand = np.clip(res.x, 0.0, None)
            if float(np.sum(cand)) > 0.0:
                candidates.append(_project_simplex_weights(cand))

    # Pick lowest quadratic objective first, then confirm against single-model vertices
    # using exact chunked RMSLE so numerical rounding can never pick a worse point.
    best_w = candidates[0]
    best_q = max(0.0, float(best_w @ (q_mat @ best_w)))
    for cand in candidates[1:]:
        q_val = max(0.0, float(cand @ (q_mat @ cand)))
        if q_val < best_q - 1e-18:
            best_q = q_val
            best_w = cand

    best_w = _project_simplex_weights(best_w)
    best_rmsle = _chunked_blend_rmsle(arrays, y_arr, best_w, mask_arr, n_active)

    # Guarantee best_rmsle <= every single-model vertex under exact evaluation.
    for i in range(m):
        e_i = np.zeros(m, dtype=np.float64)
        e_i[i] = 1.0
        r_i = _chunked_blend_rmsle(arrays, y_arr, e_i, mask_arr, n_active)
        if r_i < best_rmsle:
            best_rmsle = r_i
            best_w = e_i

    best_w = validate_weights(best_w, m, tol=1e-9)
    return {name: float(best_w[i]) for i, name in enumerate(names)}, float(best_rmsle)


def cross_fitted_blend_weights(
    oof_dict: dict[str, np.ndarray],
    y_log: np.ndarray,
    folds: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[int, dict[str, float]], dict[str, float]]:
    """Cross-fit simplex blend weights across folds to avoid same-OOF weight optimism.

    For each unique fold `k`, fits weights strictly on `(folds != k)` (and `mask`
    when provided) and applies them to `(folds == k)`. Returns
    `(cf_oof, per_fold_weights, mean_weights)`.
    """
    names, arrays, y_arr, mask_arr, _ = _validate_oof_inputs(
        oof_dict, y_log, mask, context="cross_fitted_blend_weights"
    )
    n_total = len(y_arr)

    folds_arr = np.asarray(folds)
    if folds_arr.ndim != 1 or len(folds_arr) != n_total:
        raise ValueError(
            f"[cross_fitted_blend_weights] folds must be 1D of length {n_total}, "
            f"got shape {folds_arr.shape}."
        )
    if np.issubdtype(folds_arr.dtype, np.floating) and not np.all(np.isfinite(folds_arr)):
        raise ValueError("[cross_fitted_blend_weights] folds contains non-finite values.")

    unique_folds = sorted(int(f) for f in np.unique(folds_arr))
    if len(unique_folds) < 2:
        raise ValueError(
            f"[cross_fitted_blend_weights] Need at least 2 distinct folds, got {unique_folds}."
        )

    cf_oof = np.full(n_total, np.nan, dtype=np.float64)
    per_fold_weights: dict[int, dict[str, float]] = {}

    for k in unique_folds:
        is_val = folds_arr == k
        tr_mask = (~is_val) if mask_arr is None else ((~is_val) & mask_arr)
        if not np.any(tr_mask):
            raise ValueError(
                f"[cross_fitted_blend_weights] Fold {k} has zero active training rows."
            )

        w_k_dict, _ = optimize_blend_weights(oof_dict, y_arr, mask=tr_mask)
        per_fold_weights[k] = w_k_dict

        val_idx = np.flatnonzero(is_val)
        pred_k = np.zeros(len(val_idx), dtype=np.float64)
        for name, arr in zip(names, arrays):
            wj = float(w_k_dict[name])
            if wj == 0.0:
                continue
            p_slice = np.asarray(arr[val_idx], dtype=np.float64)
            if mask_arr is None:
                assert_finite_predictions(
                    p_slice, context=f"cross_fitted_blend_weights.fold{k}[{name}]"
                )
            else:
                val_active = mask_arr[val_idx]
                if np.any(val_active):
                    assert_finite_predictions(
                        p_slice[val_active],
                        context=f"cross_fitted_blend_weights.fold{k}[{name}]",
                    )
            pred_k += wj * p_slice

        if mask_arr is None:
            assert_finite_predictions(
                pred_k, context=f"cross_fitted_blend_weights.fold{k}.pred"
            )
        else:
            val_active = mask_arr[val_idx]
            if np.any(val_active):
                assert_finite_predictions(
                    pred_k[val_active],
                    context=f"cross_fitted_blend_weights.fold{k}.pred",
                )

        cf_oof[val_idx] = pred_k

    # Mean weights across folds, projected cleanly onto the unit simplex.
    w_mat = np.array(
        [[per_fold_weights[k][name] for name in names] for k in unique_folds],
        dtype=np.float64,
    )
    mean_w = validate_weights(_project_simplex_weights(np.mean(w_mat, axis=0)), len(names), tol=1e-9)
    mean_weights = {name: float(mean_w[i]) for i, name in enumerate(names)}
    return cf_oof, per_fold_weights, mean_weights


# ---------------------------------------------------------------------------
# 2. LGBMModel
# ---------------------------------------------------------------------------


class LGBMModel:
    """LightGBM regressor wrapper conforming to the ASHRAE GEPIII contract."""

    DEFAULT_PARAMS_BY_METER: dict[int, dict[str, Any]] = {}

    def __init__(
        self,
        n_estimators: int = 2000,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        max_depth: int = -1,
        min_child_samples: int = 50,
        subsample: float = 0.8,
        subsample_freq: int = 1,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        n_jobs: int = DEFAULT_THREADS,
        random_state: int = C.SEED,
        early_stopping_rounds: int | None = 50,
        verbose: int = -1,
        extra_params: dict[str, Any] | None = None,
        meter: int | None = None,
        params_by_meter: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self.meter = int(meter) if meter is not None else None
        self.params_by_meter = (
            {int(k): dict(v) for k, v in params_by_meter.items()}
            if params_by_meter is not None
            else None
        )

        cfg: dict[str, Any] = {
            "n_estimators": int(n_estimators),
            "learning_rate": float(learning_rate),
            "num_leaves": int(num_leaves),
            "max_depth": int(max_depth),
            "min_child_samples": int(min_child_samples),
            "subsample": float(subsample),
            "subsample_freq": int(subsample_freq),
            "colsample_bytree": float(colsample_bytree),
            "reg_alpha": float(reg_alpha),
            "reg_lambda": float(reg_lambda),
            "n_jobs": _validate_positive_threads(n_jobs, "n_jobs"),
            "random_state": int(random_state),
            "early_stopping_rounds": (
                int(early_stopping_rounds) if early_stopping_rounds is not None else None
            ),
            "verbose": int(verbose),
            "extra_params": dict(extra_params) if extra_params is not None else None,
        }

        meter_table = (
            self.params_by_meter
            if self.params_by_meter is not None
            else self.DEFAULT_PARAMS_BY_METER
        )
        meter_override = _lookup_meter_entry(meter_table, self.meter)
        if meter_override:
            for k, v in meter_override.items():
                if k == "extra_params" and v is not None:
                    merged_extra = dict(cfg["extra_params"] or {})
                    merged_extra.update(v)
                    cfg["extra_params"] = merged_extra
                elif k in cfg:
                    cfg[k] = v
                else:
                    raise ValueError(f"[LGBMModel] Unknown per-meter parameter: '{k}'.")
            cfg["n_jobs"] = _validate_positive_threads(cfg["n_jobs"], "n_jobs")

        for k, v in cfg.items():
            setattr(self, k, v)

        # Fitted state
        self.model_: Any = None
        self.feature_names_: list[str] = []
        self.categorical_cols_: list[str] = []
        self._cat_sentinels_: dict[str, int] = {}
        self.best_iteration_: int | None = None
        self.used_early_stopping_: bool = False
        self.fit_time_sec_: float | None = None

    @classmethod
    def for_meter(
        cls,
        meter: int,
        params_by_meter: Mapping[int, Mapping[str, Any]] | None = None,
        **overrides: Any,
    ) -> LGBMModel:
        """Instantiate with per-meter params (`DEC-018`); explicit `overrides` take precedence."""
        table = params_by_meter if params_by_meter is not None else cls.DEFAULT_PARAMS_BY_METER
        base = dict(_lookup_meter_entry(table, meter) or {})
        extra_base = dict(base.pop("extra_params", None) or {})
        extra_over = dict(overrides.pop("extra_params", None) or {})
        merged = {**base, **overrides}
        if extra_base or extra_over:
            merged["extra_params"] = {**extra_base, **extra_over}
        return cls(meter=int(meter), params_by_meter={}, **merged)

    def _get_init_params(self) -> dict[str, Any]:
        return {
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "num_leaves": int(self.num_leaves),
            "max_depth": int(self.max_depth),
            "min_child_samples": int(self.min_child_samples),
            "subsample": float(self.subsample),
            "subsample_freq": int(self.subsample_freq),
            "colsample_bytree": float(self.colsample_bytree),
            "reg_alpha": float(self.reg_alpha),
            "reg_lambda": float(self.reg_lambda),
            "n_jobs": int(self.n_jobs),
            "random_state": int(self.random_state),
            "early_stopping_rounds": (
                int(self.early_stopping_rounds)
                if self.early_stopping_rounds is not None
                else None
            ),
            "verbose": int(self.verbose),
            "extra_params": (
                dict(self.extra_params) if self.extra_params is not None else None
            ),
            "meter": self.meter,
        }

    def fit(
        self,
        X: pd.DataFrame,
        y_log: np.ndarray | pd.Series,
        categorical_cols: Sequence[str] | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | pd.Series | None = None,
    ) -> LGBMModel:
        """Fit LightGBM regressor on `y_log` (log1p scale)."""
        import lightgbm as lgb

        t0 = time.perf_counter()
        X_df = _ensure_dataframe(X, context="LGBMModel.fit")
        y_arr = _validate_target(y_log, len(X_df), context="LGBMModel.fit")
        has_val = _validate_val_pair(X_val, y_val, context="LGBMModel.fit")

        feature_names = list(X_df.columns)
        cat_cols = _normalize_categorical_cols(
            categorical_cols, feature_names, context="LGBMModel.fit"
        )
        X_tr, sentinels = _prepare_int_categoricals(
            X_df,
            cat_cols,
            None,
            fit=True,
            force_int32=False,
            high_sentinel=False,
            context="LGBMModel.fit",
        )

        use_es = (
            has_val
            and self.early_stopping_rounds is not None
            and int(self.early_stopping_rounds) > 0
        )

        fit_kwargs: dict[str, Any] = {}
        if cat_cols:
            fit_kwargs["categorical_feature"] = cat_cols
        else:
            fit_kwargs["categorical_feature"] = []

        if use_es:
            X_val_df = _ensure_dataframe(
                X_val, feature_names=feature_names, context="LGBMModel.fit(X_val)"
            )
            y_val_arr = _validate_target(
                y_val, len(X_val_df), context="LGBMModel.fit(y_val)", name="y_val"
            )
            X_va, _ = _prepare_int_categoricals(
                X_val_df,
                cat_cols,
                sentinels,
                fit=False,
                force_int32=False,
                high_sentinel=False,
                context="LGBMModel.fit(X_val)",
            )
            fit_params = inspect.signature(lgb.LGBMRegressor.fit).parameters
            if "eval_X" in fit_params and "eval_y" in fit_params:
                fit_kwargs["eval_X"] = X_va
                fit_kwargs["eval_y"] = y_val_arr
            else:
                fit_kwargs["eval_set"] = [(X_va, y_val_arr)]
            fit_kwargs["eval_metric"] = "rmse"
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(int(self.early_stopping_rounds), verbose=False)
            ]

        params: dict[str, Any] = {
            "objective": "regression",
            "n_estimators": int(self.n_estimators),
            "learning_rate": float(self.learning_rate),
            "num_leaves": int(self.num_leaves),
            "max_depth": int(self.max_depth),
            "min_child_samples": int(self.min_child_samples),
            "subsample": float(self.subsample),
            "subsample_freq": int(self.subsample_freq),
            "colsample_bytree": float(self.colsample_bytree),
            "reg_alpha": float(self.reg_alpha),
            "reg_lambda": float(self.reg_lambda),
            "n_jobs": int(self.n_jobs),
            "random_state": int(self.random_state),
            "verbose": int(self.verbose),
        }
        if self.extra_params:
            params.update(self.extra_params)

        model = lgb.LGBMRegressor(**params)
        model.fit(X_tr, y_arr, **fit_kwargs)

        self.model_ = model
        self.feature_names_ = feature_names
        self.categorical_cols_ = cat_cols
        self._cat_sentinels_ = sentinels
        self.used_early_stopping_ = bool(use_es)
        if use_es:
            raw_best = getattr(model, "best_iteration_", None)
            self.best_iteration_ = (
                int(raw_best)
                if raw_best is not None and int(raw_best) > 0
                else int(model.booster_.current_iteration())
            )
        else:
            self.best_iteration_ = int(model.booster_.current_iteration())
        self.fit_time_sec_ = float(time.perf_counter() - t0)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict 1D log1p-scale targets; raises ValueError on NaN/inf."""
        if self.model_ is None:
            raise RuntimeError("LGBMModel must be fitted before calling predict().")

        X_df = _ensure_dataframe(
            X,
            feature_names=self.feature_names_,
            allow_empty=True,
            context="LGBMModel.predict",
        )
        if len(X_df) == 0:
            return np.empty(0, dtype=np.float64)

        X_prep, _ = _prepare_int_categoricals(
            X_df,
            self.categorical_cols_,
            self._cat_sentinels_,
            fit=False,
            force_int32=False,
            high_sentinel=False,
            context="LGBMModel.predict",
        )
        num_iter = self.best_iteration_ if self.used_early_stopping_ else None
        preds = self.model_.predict(
            X_prep, num_iteration=num_iter, num_threads=int(self.n_jobs)
        )
        return assert_finite_predictions(preds, context="LGBMModel.predict")

    def feature_importance(self, importance_type: str = "gain") -> pd.Series:
        """Return feature importances indexed by `feature_names_`."""
        if self.model_ is None:
            raise RuntimeError(
                "LGBMModel must be fitted before calling feature_importance()."
            )
        vals = self.model_.booster_.feature_importance(importance_type=importance_type)
        return pd.Series(
            np.asarray(vals, dtype=np.float64),
            index=self.feature_names_,
            name=f"importance_{importance_type}",
        )

    def save(self, path: str | Path) -> Path:
        """Atomically persist fitted LGBMModel via `<path>.tmp.<pid>` + `os.replace`."""
        if self.model_ is None:
            raise RuntimeError("LGBMModel must be fitted before calling save().")
        payload = {
            "format": "lgbm_model_v1",
            "init_params": self._get_init_params(),
            "state": {
                "feature_names_": list(self.feature_names_),
                "categorical_cols_": list(self.categorical_cols_),
                "_cat_sentinels_": dict(self._cat_sentinels_),
                "best_iteration_": self.best_iteration_,
                "used_early_stopping_": bool(self.used_early_stopping_),
                "fit_time_sec_": self.fit_time_sec_,
            },
            "model": self.model_,
        }
        return _atomic_joblib_dump(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> LGBMModel:
        """Reload a persisted `LGBMModel` with exact prediction parity."""
        payload = joblib.load(Path(path))
        if not isinstance(payload, dict) or payload.get("format") != "lgbm_model_v1":
            raise ValueError(f"[LGBMModel.load] Invalid artifact format at '{path}'.")
        obj = cls(params_by_meter={}, **payload["init_params"])
        state = payload["state"]
        obj.feature_names_ = list(state["feature_names_"])
        obj.categorical_cols_ = list(state["categorical_cols_"])
        obj._cat_sentinels_ = {str(k): int(v) for k, v in state["_cat_sentinels_"].items()}
        obj.best_iteration_ = state["best_iteration_"]
        obj.used_early_stopping_ = bool(state["used_early_stopping_"])
        obj.fit_time_sec_ = state["fit_time_sec_"]
        obj.model_ = payload["model"]
        return obj


# ---------------------------------------------------------------------------
# 3. CatBoostModel
# ---------------------------------------------------------------------------


class CatBoostModel:
    """CatBoost regressor wrapper (CPU-only, native int32 categoricals, no info spam)."""

    DEFAULT_PARAMS_BY_METER: dict[int, dict[str, Any]] = {}

    def __init__(
        self,
        iterations: int = 1500,
        learning_rate: float = 0.06,
        depth: int = 7,
        l2_leaf_reg: float = 5.0,
        random_strength: float = 1.0,
        bagging_temperature: float = 0.5,
        thread_count: int = DEFAULT_THREADS,
        random_seed: int = C.SEED,
        early_stopping_rounds: int | None = 50,
        loss_function: str = "RMSE",
        eval_metric: str = "RMSE",
        verbose: int = 0,
        allow_writing_files: bool = False,
        extra_params: dict[str, Any] | None = None,
        meter: int | None = None,
        params_by_meter: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self.meter = int(meter) if meter is not None else None
        self.params_by_meter = (
            {int(k): dict(v) for k, v in params_by_meter.items()}
            if params_by_meter is not None
            else None
        )

        cfg: dict[str, Any] = {
            "iterations": int(iterations),
            "learning_rate": float(learning_rate),
            "depth": int(depth),
            "l2_leaf_reg": float(l2_leaf_reg),
            "random_strength": float(random_strength),
            "bagging_temperature": float(bagging_temperature),
            "thread_count": _validate_positive_threads(thread_count, "thread_count"),
            "random_seed": int(random_seed),
            "early_stopping_rounds": (
                int(early_stopping_rounds) if early_stopping_rounds is not None else None
            ),
            "loss_function": str(loss_function),
            "eval_metric": str(eval_metric),
            "verbose": int(verbose),
            "allow_writing_files": bool(allow_writing_files),
            "extra_params": dict(extra_params) if extra_params is not None else None,
        }

        meter_table = (
            self.params_by_meter
            if self.params_by_meter is not None
            else self.DEFAULT_PARAMS_BY_METER
        )
        meter_override = _lookup_meter_entry(meter_table, self.meter)
        if meter_override:
            for k, v in meter_override.items():
                if k == "extra_params" and v is not None:
                    merged_extra = dict(cfg["extra_params"] or {})
                    merged_extra.update(v)
                    cfg["extra_params"] = merged_extra
                elif k in cfg:
                    cfg[k] = v
                else:
                    raise ValueError(f"[CatBoostModel] Unknown per-meter parameter: '{k}'.")
            cfg["thread_count"] = _validate_positive_threads(
                cfg["thread_count"], "thread_count"
            )

        for k, v in cfg.items():
            setattr(self, k, v)

        # Fitted state (`best_iteration_` is 1-based tree count for consistency with LGBM/DEC-009).
        self.model_: Any = None
        self.feature_names_: list[str] = []
        self.categorical_cols_: list[str] = []
        self._cat_sentinels_: dict[str, int] = {}
        self.best_iteration_: int | None = None
        self.best_iteration_zero_based_: int | None = None
        self.used_early_stopping_: bool = False
        self.fit_time_sec_: float | None = None

    @classmethod
    def for_meter(
        cls,
        meter: int,
        params_by_meter: Mapping[int, Mapping[str, Any]] | None = None,
        **overrides: Any,
    ) -> CatBoostModel:
        """Instantiate with per-meter params (`DEC-018`); explicit `overrides` take precedence."""
        table = params_by_meter if params_by_meter is not None else cls.DEFAULT_PARAMS_BY_METER
        base = dict(_lookup_meter_entry(table, meter) or {})
        extra_base = dict(base.pop("extra_params", None) or {})
        extra_over = dict(overrides.pop("extra_params", None) or {})
        merged = {**base, **overrides}
        if extra_base or extra_over:
            merged["extra_params"] = {**extra_base, **extra_over}
        return cls(meter=int(meter), params_by_meter={}, **merged)

    def _get_init_params(self) -> dict[str, Any]:
        return {
            "iterations": int(self.iterations),
            "learning_rate": float(self.learning_rate),
            "depth": int(self.depth),
            "l2_leaf_reg": float(self.l2_leaf_reg),
            "random_strength": float(self.random_strength),
            "bagging_temperature": float(self.bagging_temperature),
            "thread_count": int(self.thread_count),
            "random_seed": int(self.random_seed),
            "early_stopping_rounds": (
                int(self.early_stopping_rounds)
                if self.early_stopping_rounds is not None
                else None
            ),
            "loss_function": str(self.loss_function),
            "eval_metric": str(self.eval_metric),
            "verbose": int(self.verbose),
            "allow_writing_files": bool(self.allow_writing_files),
            "extra_params": (
                dict(self.extra_params) if self.extra_params is not None else None
            ),
            "meter": self.meter,
        }

    @staticmethod
    def _prepare_categoricals(
        X: pd.DataFrame,
        cat_cols: list[str],
        sentinels: dict[str, int] | None,
        *,
        fit: bool,
        context: str,
    ) -> tuple[pd.DataFrame, dict[str, int]]:
        """Cast `cat_cols` to non-negative int32 without mutating caller's DataFrame."""
        return _prepare_int_categoricals(
            X,
            cat_cols,
            sentinels,
            fit=fit,
            force_int32=True,
            high_sentinel=True,
            context=context,
        )

    def fit(
        self,
        X: pd.DataFrame,
        y_log: np.ndarray | pd.Series,
        categorical_cols: Sequence[str] | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | pd.Series | None = None,
    ) -> CatBoostModel:
        """Fit CatBoost regressor on `y_log` (log1p scale) on CPU."""
        from catboost import CatBoostRegressor

        t0 = time.perf_counter()
        X_df = _ensure_dataframe(X, context="CatBoostModel.fit")
        y_arr = _validate_target(y_log, len(X_df), context="CatBoostModel.fit")
        has_val = _validate_val_pair(X_val, y_val, context="CatBoostModel.fit")

        feature_names = list(X_df.columns)
        cat_cols = _normalize_categorical_cols(
            categorical_cols, feature_names, context="CatBoostModel.fit"
        )
        X_tr_cb, sentinels = self._prepare_categoricals(
            X_df, cat_cols, None, fit=True, context="CatBoostModel.fit"
        )

        use_es = (
            has_val
            and self.early_stopping_rounds is not None
            and int(self.early_stopping_rounds) > 0
        )

        params: dict[str, Any] = {
            "iterations": int(self.iterations),
            "learning_rate": float(self.learning_rate),
            "depth": int(self.depth),
            "l2_leaf_reg": float(self.l2_leaf_reg),
            "random_strength": float(self.random_strength),
            "bagging_temperature": float(self.bagging_temperature),
            "thread_count": int(self.thread_count),
            "random_seed": int(self.random_seed),
            "loss_function": str(self.loss_function),
            "eval_metric": str(self.eval_metric),
            "verbose": int(self.verbose),
            "allow_writing_files": bool(self.allow_writing_files),
            "task_type": "CPU",
        }
        if self.extra_params:
            params.update(self.extra_params)

        fit_kwargs: dict[str, Any] = {}
        if cat_cols:
            fit_kwargs["cat_features"] = cat_cols

        if use_es:
            X_val_df = _ensure_dataframe(
                X_val, feature_names=feature_names, context="CatBoostModel.fit(X_val)"
            )
            y_val_arr = _validate_target(
                y_val, len(X_val_df), context="CatBoostModel.fit(y_val)", name="y_val"
            )
            X_val_cb, _ = self._prepare_categoricals(
                X_val_df, cat_cols, sentinels, fit=False, context="CatBoostModel.fit(X_val)"
            )
            fit_kwargs["eval_set"] = (X_val_cb, y_val_arr)
            fit_kwargs["early_stopping_rounds"] = int(self.early_stopping_rounds)
            fit_kwargs["use_best_model"] = True

        model = CatBoostRegressor(**params)
        model.fit(X_tr_cb, y_arr, **fit_kwargs)

        self.model_ = model
        self.feature_names_ = feature_names
        self.categorical_cols_ = cat_cols
        self._cat_sentinels_ = sentinels
        self.used_early_stopping_ = bool(use_es)
        raw_best = model.get_best_iteration() if use_es else None
        self.best_iteration_zero_based_ = int(raw_best) if raw_best is not None else None
        # Store 1-based retained tree count (`get_best_iteration() + 1` under use_best_model).
        self.best_iteration_ = int(model.tree_count_)
        self.fit_time_sec_ = float(time.perf_counter() - t0)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict 1D log1p-scale targets with strict column ordering and finite check."""
        if self.model_ is None:
            raise RuntimeError("CatBoostModel must be fitted before calling predict().")

        X_df = _ensure_dataframe(
            X,
            feature_names=self.feature_names_,
            allow_empty=True,
            context="CatBoostModel.predict",
        )
        if len(X_df) == 0:
            return np.empty(0, dtype=np.float64)

        X_cb, _ = self._prepare_categoricals(
            X_df,
            self.categorical_cols_,
            self._cat_sentinels_,
            fit=False,
            context="CatBoostModel.predict",
        )
        preds = self.model_.predict(X_cb, thread_count=int(self.thread_count))
        return assert_finite_predictions(preds, context="CatBoostModel.predict")

    def feature_importance(self) -> pd.Series:
        """Return CatBoost feature importances (`PredictionValuesChange`) indexed by column."""
        if self.model_ is None:
            raise RuntimeError(
                "CatBoostModel must be fitted before calling feature_importance()."
            )
        vals = self.model_.get_feature_importance()
        return pd.Series(
            np.asarray(vals, dtype=np.float64),
            index=self.feature_names_,
            name="importance",
        )

    def save(self, path: str | Path) -> Path:
        """Atomically persist native CatBoost `.cbm` binary + metadata in one artifact."""
        if self.model_ is None:
            raise RuntimeError("CatBoostModel must be fitted before calling save().")
        with tempfile.TemporaryDirectory(prefix="cb_save_") as tmp_dir:
            cbm_path = Path(tmp_dir) / "model.cbm"
            self.model_.save_model(str(cbm_path), format="cbm")
            cbm_bytes = cbm_path.read_bytes()

        payload = {
            "format": "catboost_model_v1",
            "init_params": self._get_init_params(),
            "state": {
                "feature_names_": list(self.feature_names_),
                "categorical_cols_": list(self.categorical_cols_),
                "_cat_sentinels_": dict(self._cat_sentinels_),
                "best_iteration_": self.best_iteration_,
                "best_iteration_zero_based_": self.best_iteration_zero_based_,
                "used_early_stopping_": bool(self.used_early_stopping_),
                "fit_time_sec_": self.fit_time_sec_,
            },
            "cbm_bytes": cbm_bytes,
        }
        return _atomic_joblib_dump(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> CatBoostModel:
        """Reload a persisted `CatBoostModel` from native `.cbm` bytes with exact parity."""
        from catboost import CatBoostRegressor

        payload = joblib.load(Path(path))
        if not isinstance(payload, dict) or payload.get("format") != "catboost_model_v1":
            raise ValueError(f"[CatBoostModel.load] Invalid artifact format at '{path}'.")

        obj = cls(params_by_meter={}, **payload["init_params"])
        state = payload["state"]
        obj.feature_names_ = list(state["feature_names_"])
        obj.categorical_cols_ = list(state["categorical_cols_"])
        obj._cat_sentinels_ = {str(k): int(v) for k, v in state["_cat_sentinels_"].items()}
        obj.best_iteration_ = state["best_iteration_"]
        obj.best_iteration_zero_based_ = state["best_iteration_zero_based_"]
        obj.used_early_stopping_ = bool(state["used_early_stopping_"])
        obj.fit_time_sec_ = state["fit_time_sec_"]

        model = CatBoostRegressor(
            allow_writing_files=bool(obj.allow_writing_files),
            thread_count=int(obj.thread_count),
        )
        with tempfile.TemporaryDirectory(prefix="cb_load_") as tmp_dir:
            cbm_path = Path(tmp_dir) / "model.cbm"
            cbm_path.write_bytes(payload["cbm_bytes"])
            model.load_model(str(cbm_path), format="cbm")
        obj.model_ = model
        return obj


# ---------------------------------------------------------------------------
# 4. RidgeModel (+ contract alias `Ridge`)
# ---------------------------------------------------------------------------


class RidgeModel:
    """Sparse-preprocessed Ridge regression baseline (`DEC-008`, `DEC-013`).

    - Numeric features: train-fit `float32` median imputation (all-NaN -> `0.0`)
      and z-score scaling with `float64` chunked moment accumulation (zero-std ->
      scale `1.0`), converted directly to `scipy.sparse.csr_matrix` (`float32`).
    - Categorical features: train-fit `OneHotEncoder(handle_unknown='ignore',
      sparse_output=True, dtype=np.float32)` with explicit missing sentinel.
    - Strictly sparse design matrix (`scipy.sparse.hstack(..., format='csr')`).
      Never expands one-hot encodings to dense arrays and never applies Hampel filtering.
    """

    DEFAULT_PARAMS_BY_METER: dict[int, dict[str, Any]] = {}

    def __init__(
        self,
        alpha: float = 10.0,
        solver: str = "lsqr",
        max_iter: int = 1000,
        tol: float = 1e-4,
        fit_intercept: bool = True,
        random_state: int = C.SEED,
        predict_chunk_size: int = DEFAULT_CHUNK_SIZE,
        meter: int | None = None,
        params_by_meter: dict[int, dict[str, Any]] | None = None,
    ) -> None:
        self.meter = int(meter) if meter is not None else None
        self.params_by_meter = (
            {int(k): dict(v) for k, v in params_by_meter.items()}
            if params_by_meter is not None
            else None
        )

        cfg: dict[str, Any] = {
            "alpha": float(alpha),
            "solver": str(solver),
            "max_iter": int(max_iter),
            "tol": float(tol),
            "fit_intercept": bool(fit_intercept),
            "random_state": int(random_state),
            "predict_chunk_size": int(predict_chunk_size),
        }

        meter_table = (
            self.params_by_meter
            if self.params_by_meter is not None
            else self.DEFAULT_PARAMS_BY_METER
        )
        meter_override = _lookup_meter_entry(meter_table, self.meter)
        if meter_override:
            for k, v in meter_override.items():
                if k in cfg:
                    cfg[k] = v
                else:
                    raise ValueError(f"[RidgeModel] Unknown per-meter parameter: '{k}'.")

        if cfg["alpha"] < 0.0 or not np.isfinite(cfg["alpha"]):
            raise ValueError(f"[RidgeModel] alpha must be finite and >= 0, got {cfg['alpha']}.")
        if cfg["predict_chunk_size"] < 1:
            raise ValueError(
                f"[RidgeModel] predict_chunk_size must be >= 1, got {cfg['predict_chunk_size']}."
            )

        for k, v in cfg.items():
            setattr(self, k, v)

        # Fitted state
        self.model_: SklearnRidge | None = None
        self.ohe_: OneHotEncoder | None = None
        self.feature_names_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.numeric_cols_: list[str] = []
        self.num_medians_: np.ndarray = np.empty(0, dtype=np.float32)
        self.num_means_: np.ndarray = np.empty(0, dtype=np.float32)
        self.num_scales_: np.ndarray = np.empty(0, dtype=np.float32)
        self._cat_kinds_: dict[str, str] = {}
        self._cat_sentinels_: dict[str, int | str] = {}
        self.n_sparse_features_: int = 0
        self.best_iteration_: int | None = None
        self.used_early_stopping_: bool = False
        self.fit_time_sec_: float | None = None

    @classmethod
    def for_meter(
        cls,
        meter: int,
        params_by_meter: Mapping[int, Mapping[str, Any]] | None = None,
        **overrides: Any,
    ) -> RidgeModel:
        """Instantiate with per-meter params (`DEC-018`); explicit `overrides` take precedence."""
        table = params_by_meter if params_by_meter is not None else cls.DEFAULT_PARAMS_BY_METER
        base = dict(_lookup_meter_entry(table, meter) or {})
        merged = {**base, **overrides}
        return cls(meter=int(meter), params_by_meter={}, **merged)

    def _get_init_params(self) -> dict[str, Any]:
        return {
            "alpha": float(self.alpha),
            "solver": str(self.solver),
            "max_iter": int(self.max_iter),
            "tol": float(self.tol),
            "fit_intercept": bool(self.fit_intercept),
            "random_state": int(self.random_state),
            "predict_chunk_size": int(self.predict_chunk_size),
            "meter": self.meter,
        }

    def _fit_numeric_stats(
        self, X: pd.DataFrame, numeric_cols: list[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute train-only float32 medians, means, and std scales column by column."""
        n_num = len(numeric_cols)
        medians = np.zeros(n_num, dtype=np.float32)
        means = np.zeros(n_num, dtype=np.float32)
        scales = np.ones(n_num, dtype=np.float32)
        n_total = len(X)
        chunk = int(self.predict_chunk_size)

        for j, col in enumerate(numeric_cols):
            arr = _series_to_float32_array(X[col])
            if np.any(np.isinf(arr)):
                raise ValueError(
                    f"[RidgeModel.fit] Numeric column '{col}' contains +/-inf values."
                )
            nan_mask = np.isnan(arr)
            n_nan = int(np.count_nonzero(nan_mask))
            if n_nan == n_total:
                # All-NaN column -> median 0.0, mean 0.0, scale 1.0 (transforms to 0.0).
                medians[j] = np.float32(0.0)
                means[j] = np.float32(0.0)
                scales[j] = np.float32(1.0)
                continue

            valid = arr if n_nan == 0 else arr[~nan_mask]
            med_f64 = float(np.median(valid))
            if not np.isfinite(med_f64):
                med_f64 = float(np.median(valid.astype(np.float64)))
            med_f32 = np.float32(med_f64)
            med_ref = float(med_f32)

            # Two-pass shifted mean/variance in float64 chunks (imputed NaNs contribute 0 shift).
            sum_shift = 0.0
            for start in range(0, len(valid), chunk):
                blk = valid[start : start + chunk].astype(np.float64)
                sum_shift += float(np.sum(blk - med_ref))
            mean_shift = sum_shift / float(n_total)
            mean_f64 = med_ref + mean_shift

            ss_var = float(n_nan) * (mean_shift * mean_shift)
            for start in range(0, len(valid), chunk):
                blk = valid[start : start + chunk].astype(np.float64)
                diff = (blk - med_ref) - mean_shift
                ss_var += float(np.dot(diff, diff))
            var_f64 = max(0.0, ss_var / float(n_total))
            std_f64 = float(np.sqrt(var_f64))

            medians[j] = med_f32
            means[j] = np.float32(mean_f64)
            std_f32 = np.float32(std_f64)
            scales[j] = np.float32(1.0) if (not np.isfinite(std_f32) or std_f32 <= 0.0) else std_f32

        return medians, means, scales

    def _transform_numeric_chunk(self, X_chunk: pd.DataFrame) -> sparse.csr_matrix:
        """Impute and scale numeric columns for a slice and return float32 CSR matrix."""
        n_rows = len(X_chunk)
        n_num = len(self.numeric_cols_)
        buf = np.empty((n_rows, n_num), dtype=np.float32)

        for j, col in enumerate(self.numeric_cols_):
            arr = _series_to_float32_array(X_chunk[col])
            if np.any(np.isinf(arr)):
                raise ValueError(
                    f"[RidgeModel] Numeric column '{col}' contains +/-inf values."
                )
            col_buf = arr.astype(np.float32, copy=True)
            nan_mask = np.isnan(col_buf)
            if np.any(nan_mask):
                col_buf[nan_mask] = self.num_medians_[j]
            col_buf -= self.num_means_[j]
            col_buf /= self.num_scales_[j]
            buf[:, j] = col_buf

        return sparse.csr_matrix(buf, dtype=np.float32)

    @staticmethod
    def _encode_cat_column(
        series: pd.Series,
        col: str,
        *,
        fit: bool,
        kind: str | None = None,
        sentinel: int | str | None = None,
    ) -> tuple[np.ndarray, str, int | str]:
        """Replace missing values in a categorical column with an explicit sentinel."""
        dtype = series.dtype
        is_numeric = (
            not isinstance(dtype, pd.CategoricalDtype)
            and pd.api.types.is_numeric_dtype(dtype)
        )
        col_kind = ("num" if is_numeric else "obj") if fit else str(kind)

        if col_kind == "num":
            if (
                not isinstance(dtype, pd.api.extensions.ExtensionDtype)
                and np.issubdtype(dtype, np.integer)
            ):
                vals = series.to_numpy(copy=False)
                if fit:
                    min_v = int(vals.min()) if vals.size > 0 else 0
                    sent: int | str = -1 if min_v >= 0 else min_v - 1
                else:
                    sent = int(sentinel)  # type: ignore[arg-type]
                if vals.size > 0 and (
                    int(vals.min()) < _INT32_MIN or int(vals.max()) > _INT32_MAX
                    or int(sent) < _INT32_MIN or int(sent) > _INT32_MAX
                ):
                    return vals.astype(np.int64, copy=False), "num", sent
                return vals.astype(np.int32, copy=False), "num", sent

            if isinstance(dtype, pd.api.extensions.ExtensionDtype):
                fvals = series.to_numpy(dtype=np.float64, na_value=np.nan)
            else:
                fvals = series.to_numpy(dtype=np.float64, copy=False)
            if np.any(np.isinf(fvals)):
                raise ValueError(
                    f"[RidgeModel] Categorical column '{col}' contains +/-inf values."
                )
            nan_mask = np.isnan(fvals)
            valid = fvals[~nan_mask]
            if fit:
                if valid.size == 0:
                    sent = -1
                else:
                    min_f = float(valid.min())
                    sent = -1 if min_f >= 0.0 else int(np.floor(min_f)) - 1
            else:
                sent = int(sentinel)  # type: ignore[arg-type]

            if valid.size == 0 or np.all(np.floor(valid) == valid):
                needs_i64 = int(sent) < _INT32_MIN or int(sent) > _INT32_MAX or (
                    valid.size > 0
                    and (float(valid.min()) < _INT32_MIN or float(valid.max()) > _INT32_MAX)
                )
                out_dtype = np.int64 if needs_i64 else np.int32
                out = np.empty(len(fvals), dtype=out_dtype)
                out[nan_mask] = out_dtype(sent)
                if valid.size > 0:
                    out[~nan_mask] = valid.astype(out_dtype)
                return out, "num", sent

            # Non-integer float categorical values fallback safely via float64 sentinel.
            out_f = fvals.copy()
            out_f[nan_mask] = float(sent)
            return out_f, "num", sent

        # String / object / non-numeric categorical dtype
        sent_str = "__MISSING__" if fit else str(sentinel)
        raw = series.astype("object").to_numpy(copy=True)
        raw[pd.isna(raw)] = sent_str
        return raw, "obj", sent_str

    def _prepare_cat_frame(
        self, X_chunk: pd.DataFrame, *, fit: bool
    ) -> pd.DataFrame:
        """Prepare a shallow DataFrame of sentinel-encoded categorical columns."""
        cols_data: dict[str, np.ndarray] = {}
        if fit:
            self._cat_kinds_ = {}
            self._cat_sentinels_ = {}
        for col in self.categorical_cols_:
            arr, kind, sent = self._encode_cat_column(
                X_chunk[col],
                col,
                fit=fit,
                kind=None if fit else self._cat_kinds_[col],
                sentinel=None if fit else self._cat_sentinels_[col],
            )
            if fit:
                self._cat_kinds_[col] = kind
                self._cat_sentinels_[col] = sent
            cols_data[col] = arr
        return pd.DataFrame(cols_data, copy=False)

    def _transform_chunk(self, X_chunk: pd.DataFrame) -> sparse.csr_matrix:
        """Transform a single row slice into a float32 CSR matrix (never dense OHE)."""
        has_num = len(self.numeric_cols_) > 0
        has_cat = len(self.categorical_cols_) > 0

        if has_num and has_cat:
            num_csr = self._transform_numeric_chunk(X_chunk)
            cat_df = self._prepare_cat_frame(X_chunk, fit=False)
            assert self.ohe_ is not None
            cat_csr = self.ohe_.transform(cat_df)
            if not sparse.issparse(cat_csr):
                raise RuntimeError("[RidgeModel] Expected sparse OneHotEncoder output.")
            return sparse.hstack([num_csr, cat_csr], format="csr", dtype=np.float32)

        if has_num:
            return self._transform_numeric_chunk(X_chunk)

        assert self.ohe_ is not None
        cat_df = self._prepare_cat_frame(X_chunk, fit=False)
        cat_csr = self.ohe_.transform(cat_df)
        if not sparse.issparse(cat_csr):
            raise RuntimeError("[RidgeModel] Expected sparse OneHotEncoder output.")
        return cat_csr.tocsr().astype(np.float32, copy=False)

    def transform_features(self, X: pd.DataFrame) -> sparse.csr_matrix:
        """Transform aligned DataFrame `X` into the fitted sparse float32 CSR matrix."""
        if self.model_ is None and len(self.feature_names_) == 0:
            raise RuntimeError(
                "RidgeModel must be fitted before calling transform_features()."
            )
        X_df = _ensure_dataframe(
            X,
            feature_names=self.feature_names_,
            allow_empty=True,
            context="RidgeModel.transform_features",
        )
        n_rows = len(X_df)
        if n_rows == 0:
            return sparse.csr_matrix((0, self.n_sparse_features_), dtype=np.float32)

        chunk = int(self.predict_chunk_size)
        if n_rows <= chunk:
            return self._transform_chunk(X_df)

        blocks = [
            self._transform_chunk(X_df.iloc[start : min(start + chunk, n_rows)])
            for start in range(0, n_rows, chunk)
        ]
        return sparse.vstack(blocks, format="csr", dtype=np.float32)

    def fit(
        self,
        X: pd.DataFrame,
        y_log: np.ndarray | pd.Series,
        categorical_cols: Sequence[str] | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | pd.Series | None = None,
    ) -> RidgeModel:
        """Fit sparse Ridge regression strictly on train `X`, `y_log` (ignores `X_val`/`y_val`)."""
        _ = (X_val, y_val)  # Explicitly accepted and ignored per contract.
        t0 = time.perf_counter()

        X_df = _ensure_dataframe(X, context="RidgeModel.fit")
        y_arr = _validate_target(y_log, len(X_df), context="RidgeModel.fit")

        feature_names = list(X_df.columns)
        cat_cols = _normalize_categorical_cols(
            categorical_cols, feature_names, context="RidgeModel.fit"
        )
        cat_set = set(cat_cols)
        num_cols = [c for c in feature_names if c not in cat_set]

        self.feature_names_ = feature_names
        self.categorical_cols_ = cat_cols
        self.numeric_cols_ = num_cols

        if num_cols:
            medians, means, scales = self._fit_numeric_stats(X_df, num_cols)
            self.num_medians_ = medians
            self.num_means_ = means
            self.num_scales_ = scales
        else:
            self.num_medians_ = np.empty(0, dtype=np.float32)
            self.num_means_ = np.empty(0, dtype=np.float32)
            self.num_scales_ = np.empty(0, dtype=np.float32)

        if cat_cols:
            ohe = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=True,
                dtype=np.float32,
            )
            cat_fit_df = self._prepare_cat_frame(X_df, fit=True)
            ohe.fit(cat_fit_df)
            del cat_fit_df
            self.ohe_ = ohe
        else:
            self.ohe_ = None
            self._cat_kinds_ = {}
            self._cat_sentinels_ = {}

        X_sparse = self.transform_features(X_df)
        self.n_sparse_features_ = int(X_sparse.shape[1])

        estimator = SklearnRidge(
            alpha=float(self.alpha),
            fit_intercept=bool(self.fit_intercept),
            max_iter=int(self.max_iter),
            tol=float(self.tol),
            solver=str(self.solver),
            random_state=int(self.random_state),
        )
        estimator.fit(X_sparse, y_arr)
        del X_sparse

        self.model_ = estimator
        self.best_iteration_ = None
        self.used_early_stopping_ = False
        self.fit_time_sec_ = float(time.perf_counter() - t0)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Chunk-wise sparse prediction on log1p scale; raises ValueError on NaN/inf."""
        if self.model_ is None:
            raise RuntimeError("RidgeModel must be fitted before calling predict().")

        X_df = _ensure_dataframe(
            X,
            feature_names=self.feature_names_,
            allow_empty=True,
            context="RidgeModel.predict",
        )
        n_rows = len(X_df)
        if n_rows == 0:
            return np.empty(0, dtype=np.float64)

        chunk = int(self.predict_chunk_size)
        if n_rows <= chunk:
            X_csr = self._transform_chunk(X_df)
            preds = self.model_.predict(X_csr)
            return assert_finite_predictions(preds, context="RidgeModel.predict")

        preds = np.empty(n_rows, dtype=np.float64)
        for start in range(0, n_rows, chunk):
            end = min(start + chunk, n_rows)
            X_csr = self._transform_chunk(X_df.iloc[start:end])
            chunk_preds = self.model_.predict(X_csr)
            preds[start:end] = assert_finite_predictions(
                chunk_preds, context=f"RidgeModel.predict[{start}:{end}]"
            )
            del X_csr
        return assert_finite_predictions(preds, context="RidgeModel.predict")

    def save(self, path: str | Path) -> Path:
        """Atomically persist fitted `RidgeModel` via `<path>.tmp.<pid>` + `os.replace`."""
        if self.model_ is None:
            raise RuntimeError("RidgeModel must be fitted before calling save().")
        payload = {
            "format": "ridge_model_v1",
            "init_params": self._get_init_params(),
            "state": {
                "feature_names_": list(self.feature_names_),
                "categorical_cols_": list(self.categorical_cols_),
                "numeric_cols_": list(self.numeric_cols_),
                "num_medians_": self.num_medians_.copy(),
                "num_means_": self.num_means_.copy(),
                "num_scales_": self.num_scales_.copy(),
                "_cat_kinds_": dict(self._cat_kinds_),
                "_cat_sentinels_": dict(self._cat_sentinels_),
                "n_sparse_features_": int(self.n_sparse_features_),
                "best_iteration_": self.best_iteration_,
                "used_early_stopping_": bool(self.used_early_stopping_),
                "fit_time_sec_": self.fit_time_sec_,
            },
            "ohe": self.ohe_,
            "model": self.model_,
        }
        return _atomic_joblib_dump(payload, path)

    @classmethod
    def load(cls, path: str | Path) -> RidgeModel:
        """Reload a persisted `RidgeModel` with exact prediction parity."""
        payload = joblib.load(Path(path))
        if not isinstance(payload, dict) or payload.get("format") != "ridge_model_v1":
            raise ValueError(f"[RidgeModel.load] Invalid artifact format at '{path}'.")
        obj = cls(params_by_meter={}, **payload["init_params"])
        state = payload["state"]
        obj.feature_names_ = list(state["feature_names_"])
        obj.categorical_cols_ = list(state["categorical_cols_"])
        obj.numeric_cols_ = list(state["numeric_cols_"])
        obj.num_medians_ = np.asarray(state["num_medians_"], dtype=np.float32)
        obj.num_means_ = np.asarray(state["num_means_"], dtype=np.float32)
        obj.num_scales_ = np.asarray(state["num_scales_"], dtype=np.float32)
        obj._cat_kinds_ = dict(state["_cat_kinds_"])
        obj._cat_sentinels_ = dict(state["_cat_sentinels_"])
        obj.n_sparse_features_ = int(state["n_sparse_features_"])
        obj.best_iteration_ = state["best_iteration_"]
        obj.used_early_stopping_ = bool(state["used_early_stopping_"])
        obj.fit_time_sec_ = state["fit_time_sec_"]
        obj.ohe_ = payload["ohe"]
        obj.model_ = payload["model"]
        return obj


# Exact contract alias (`DEC-008`)
Ridge = RidgeModel


# ---------------------------------------------------------------------------
# 5. EnsembleModel
# ---------------------------------------------------------------------------


def _instantiate_component(
    spec: Any, meter: int | None, overrides: Mapping[str, Any] | None = None
) -> Any:
    """Instantiate a component factory or return a provided model instance."""
    if not callable(spec):
        if hasattr(spec, "fit") and hasattr(spec, "predict"):
            return spec
        raise TypeError(
            f"[EnsembleModel] Component spec must be callable or provide fit/predict, "
            f"got {type(spec).__name__}."
        )

    kw = dict(overrides or {})
    if meter is not None:
        if hasattr(spec, "for_meter") and callable(getattr(spec, "for_meter")):
            return spec.for_meter(meter, **kw)
        try:
            sig = inspect.signature(spec)
            params = sig.parameters
            if "meter" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            ):
                return spec(meter=meter, **kw)
        except (TypeError, ValueError):
            pass
    return spec(**kw) if kw else spec()


def _resolve_weights_input(
    weights: Sequence[float] | Mapping[str, float] | np.ndarray | None,
    names: list[str],
) -> np.ndarray:
    """Resolve `None`, dict, or sequence weights into a validated 1D simplex array."""
    n = len(names)
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
        return validate_weights(_project_simplex_weights(w), n)
    if isinstance(weights, Mapping):
        if set(weights.keys()) != set(names):
            raise ValueError(
                f"[EnsembleModel] Weight keys {sorted(weights.keys())} do not match "
                f"model names {sorted(names)}."
            )
        ordered = [weights[name] for name in names]
        return validate_weights(ordered, n)
    return validate_weights(weights, n)


def _resolve_component_class(entry: Mapping[str, Any]) -> type:
    """Resolve component class from `MODEL_REGISTRY` or module/qualname metadata."""
    reg_key = entry.get("registry_key")
    if reg_key and reg_key in MODEL_REGISTRY:
        return MODEL_REGISTRY[reg_key]
    class_name = entry.get("class_name")
    for cls_obj in MODEL_REGISTRY.values():
        if cls_obj.__name__ == class_name:
            return cls_obj
    module_name = entry.get("module")
    if module_name and class_name:
        mod = importlib.import_module(str(module_name))
        cls_obj = getattr(mod, str(class_name), None)
        if cls_obj is not None:
            return cls_obj
    raise ValueError(
        f"[EnsembleModel.load] Cannot resolve component class for manifest entry: {entry}."
    )


def _registry_key_for_instance(model_obj: Any) -> str | None:
    for key, cls_obj in MODEL_REGISTRY.items():
        if type(model_obj) is cls_obj:
            return key
    return None


class EnsembleModel:
    """Sequential weighted log1p-space ensemble with atomic component persistence."""

    DEFAULT_WEIGHTS_BY_METER: dict[int, Any] = {}
    DEFAULT_PARAMS_BY_METER: dict[int, dict[str, Any]] = {}

    def __init__(
        self,
        model_specs: Sequence[tuple[str, Any]] | None = None,
        weights: Sequence[float] | Mapping[str, float] | np.ndarray | None = None,
        skip_zero_weight: bool = False,
        clip_non_negative: bool = False,
        meter: int | None = None,
        weights_by_meter: Mapping[int, Any] | None = None,
        params_by_meter: Mapping[int, Mapping[str, Any]] | None = None,
    ) -> None:
        if model_specs is None:
            specs: list[tuple[str, Any]] = [
                ("lgbm", LGBMModel),
                ("catboost", CatBoostModel),
                ("ridge", RidgeModel),
            ]
        else:
            specs = list(model_specs)

        if len(specs) == 0:
            raise ValueError("[EnsembleModel] model_specs must be non-empty.")

        names: list[str] = []
        validated_specs: list[tuple[str, Any]] = []
        for item in specs:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError(
                    "[EnsembleModel] Each entry in model_specs must be a (name, factory_or_instance) tuple."
                )
            name, spec = item
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"[EnsembleModel] Model name must be a non-empty string, got {name!r}."
                )
            if not callable(spec) and not (hasattr(spec, "fit") and hasattr(spec, "predict")):
                raise TypeError(
                    f"[EnsembleModel] Component '{name}' must be callable or have fit/predict."
                )
            names.append(name)
            validated_specs.append((name, spec))

        if len(set(names)) != len(names):
            raise ValueError(f"[EnsembleModel] Duplicate model names in model_specs: {names}.")

        self.meter = int(meter) if meter is not None else None
        self.model_specs = validated_specs
        self.model_names_: list[str] = list(names)
        self.skip_zero_weight = bool(skip_zero_weight)
        self.clip_non_negative = bool(clip_non_negative)
        self.weights_by_meter = (
            {int(k): v for k, v in weights_by_meter.items()}
            if weights_by_meter is not None
            else None
        )
        self.params_by_meter = (
            {int(k): dict(v) for k, v in params_by_meter.items()}
            if params_by_meter is not None
            else None
        )

        # Resolve per-meter weights if configured (`DEC-018`)
        weight_table = (
            self.weights_by_meter
            if self.weights_by_meter is not None
            else self.DEFAULT_WEIGHTS_BY_METER
        )
        meter_weights = _lookup_meter_entry(weight_table, self.meter)
        chosen_weights = meter_weights if (weights is None and meter_weights is not None) else weights
        self.weights_: np.ndarray = _resolve_weights_input(chosen_weights, self.model_names_)
        self.weights_dict_: dict[str, float] = {
            name: float(self.weights_[i]) for i, name in enumerate(self.model_names_)
        }

        # Fitted state
        self.fitted_models_: dict[str, Any] = {}
        self.skipped_models_: list[str] = []
        self.feature_names_: list[str] = []
        self.categorical_cols_: list[str] = []
        self.used_early_stopping_: bool = False
        self.best_iteration_: int | None = None
        self.component_best_iterations_: dict[str, int | None] = {}
        self.component_fit_times_: dict[str, float] = {}
        self.fit_time_sec_: float | None = None
        self._is_fitted: bool = False

    @classmethod
    def for_meter(
        cls,
        meter: int,
        weights_by_meter: Mapping[int, Any] | None = None,
        params_by_meter: Mapping[int, Mapping[str, Any]] | None = None,
        **overrides: Any,
    ) -> EnsembleModel:
        """Instantiate an `EnsembleModel` with per-meter weights/params (`DEC-018`)."""
        w_table = (
            weights_by_meter
            if weights_by_meter is not None
            else cls.DEFAULT_WEIGHTS_BY_METER
        )
        p_table = (
            params_by_meter
            if params_by_meter is not None
            else cls.DEFAULT_PARAMS_BY_METER
        )
        return cls(
            meter=int(meter),
            weights_by_meter=w_table,
            params_by_meter=p_table,
            **overrides,
        )

    def set_weights(
        self, weights: Sequence[float] | Mapping[str, float] | np.ndarray
    ) -> EnsembleModel:
        """Update and validate blend weights; refuses nonzero weight for skipped components."""
        new_w = _resolve_weights_input(weights, self.model_names_)
        if self._is_fitted:
            for name, w_val in zip(self.model_names_, new_w):
                if w_val > 0.0 and name not in self.fitted_models_:
                    raise ValueError(
                        f"[EnsembleModel] Cannot assign weight {w_val} to skipped "
                        f"unfitted component '{name}'."
                    )
        self.weights_ = new_w
        self.weights_dict_ = {
            name: float(new_w[i]) for i, name in enumerate(self.model_names_)
        }
        return self

    def fit(
        self,
        X: pd.DataFrame,
        y_log: np.ndarray | pd.Series,
        categorical_cols: Sequence[str] | None = None,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | pd.Series | None = None,
    ) -> EnsembleModel:
        """Fit component models sequentially, invoking `gc.collect()` between components."""
        t0 = time.perf_counter()
        X_df = _ensure_dataframe(X, context="EnsembleModel.fit")
        y_arr = _validate_target(y_log, len(X_df), context="EnsembleModel.fit")
        has_val = _validate_val_pair(X_val, y_val, context="EnsembleModel.fit")

        feature_names = list(X_df.columns)
        cat_cols = _normalize_categorical_cols(
            categorical_cols, feature_names, context="EnsembleModel.fit"
        )
        X_val_df = None
        y_val_arr = None
        if has_val:
            X_val_df = _ensure_dataframe(
                X_val, feature_names=feature_names, context="EnsembleModel.fit(X_val)"
            )
            y_val_arr = _validate_target(
                y_val, len(X_val_df), context="EnsembleModel.fit(y_val)", name="y_val"
            )

        param_table = (
            self.params_by_meter
            if self.params_by_meter is not None
            else self.DEFAULT_PARAMS_BY_METER
        )
        meter_comp_params = _lookup_meter_entry(param_table, self.meter) or {}

        fitted: dict[str, Any] = {}
        skipped: list[str] = []
        comp_best: dict[str, int | None] = {}
        comp_times: dict[str, float] = {}
        used_es = False

        for (name, spec), w_val in zip(self.model_specs, self.weights_):
            if self.skip_zero_weight and float(w_val) == 0.0:
                skipped.append(name)
                continue

            comp_overrides = meter_comp_params.get(name) if isinstance(meter_comp_params, Mapping) else None
            comp = _instantiate_component(spec, self.meter, comp_overrides)
            t_comp = time.perf_counter()
            comp.fit(
                X_df,
                y_arr,
                cat_cols,
                X_val=X_val_df,
                y_val=y_val_arr,
            )
            comp_times[name] = float(time.perf_counter() - t_comp)
            fitted[name] = comp
            comp_best[name] = getattr(comp, "best_iteration_", None)
            if bool(getattr(comp, "used_early_stopping_", False)):
                used_es = True
            gc.collect()

        self.fitted_models_ = fitted
        self.skipped_models_ = skipped
        self.feature_names_ = feature_names
        self.categorical_cols_ = cat_cols
        self.used_early_stopping_ = used_es
        self.component_best_iterations_ = comp_best
        self.component_fit_times_ = comp_times
        self.fit_time_sec_ = float(time.perf_counter() - t0)
        self._is_fitted = True
        return self

    def predict_components(self, X: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return validated 1D log1p predictions for every fitted component model."""
        if not self._is_fitted:
            raise RuntimeError(
                "EnsembleModel must be fitted before calling predict_components()."
            )
        X_df = _ensure_dataframe(
            X,
            feature_names=self.feature_names_,
            allow_empty=True,
            context="EnsembleModel.predict_components",
        )
        out: dict[str, np.ndarray] = {}
        n_rows = len(X_df)
        for name in self.model_names_:
            if name not in self.fitted_models_:
                continue
            if n_rows == 0:
                out[name] = np.empty(0, dtype=np.float64)
                continue
            raw = self.fitted_models_[name].predict(X_df)
            pred = assert_finite_predictions(
                raw, context=f"EnsembleModel.predict_components[{name}]"
            )
            if len(pred) != n_rows:
                raise ValueError(
                    f"[EnsembleModel] Component '{name}' returned {len(pred)} rows, "
                    f"expected {n_rows}."
                )
            out[name] = pred
        return out

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Compute weighted log1p-space blend prediction; raises ValueError on NaN/inf."""
        if not self._is_fitted:
            raise RuntimeError("EnsembleModel must be fitted before calling predict().")

        X_df = _ensure_dataframe(
            X,
            feature_names=self.feature_names_,
            allow_empty=True,
            context="EnsembleModel.predict",
        )
        n_rows = len(X_df)
        if n_rows == 0:
            return np.empty(0, dtype=np.float64)

        acc = np.zeros(n_rows, dtype=np.float64)
        for name, w_val in zip(self.model_names_, self.weights_):
            wf = float(w_val)
            if wf == 0.0:
                continue
            if name not in self.fitted_models_:
                raise RuntimeError(
                    f"[EnsembleModel] Non-zero weight ({wf}) assigned to unfitted "
                    f"component '{name}'."
                )
            raw = self.fitted_models_[name].predict(X_df)
            pred = assert_finite_predictions(raw, context=f"EnsembleModel.predict[{name}]")
            if len(pred) != n_rows:
                raise ValueError(
                    f"[EnsembleModel] Component '{name}' returned {len(pred)} rows, "
                    f"expected {n_rows}."
                )
            acc += wf * pred
            del pred

        if self.clip_non_negative:
            np.clip(acc, 0.0, None, out=acc)
        return assert_finite_predictions(acc, context="EnsembleModel.predict")

    def _write_bundle_dir(self, staging_dir: Path) -> None:
        """Populate `staging_dir` with component artifacts (via own `.save`) and `manifest.json`."""
        staging_dir.mkdir(parents=True, exist_ok=True)
        comp_dir = staging_dir / "components"
        comp_dir.mkdir(parents=True, exist_ok=True)

        components_meta: list[dict[str, Any]] = []
        for idx, (name, w_val) in enumerate(zip(self.model_names_, self.weights_)):
            safe_name = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in name)
            is_fitted = name in self.fitted_models_
            entry: dict[str, Any] = {
                "name": name,
                "weight": float(w_val),
                "fitted": is_fitted,
                "artifact_file": None,
                "class_name": None,
                "module": None,
                "registry_key": None,
                "serialization": None,
            }
            if is_fitted:
                comp = self.fitted_models_[name]
                cls_obj = type(comp)
                entry["class_name"] = cls_obj.__name__
                entry["module"] = cls_obj.__module__
                entry["registry_key"] = _registry_key_for_instance(comp)
                if hasattr(comp, "save") and callable(comp.save):
                    rel_name = (
                        f"components/{idx:02d}_{safe_name}"
                        if isinstance(comp, EnsembleModel)
                        else f"components/{idx:02d}_{safe_name}.artifact"
                    )
                    comp.save(staging_dir / rel_name)
                    entry["artifact_file"] = rel_name
                    entry["serialization"] = "native_save"
                else:
                    rel_name = f"components/{idx:02d}_{safe_name}.joblib"
                    _atomic_joblib_dump(comp, staging_dir / rel_name)
                    entry["artifact_file"] = rel_name
                    entry["serialization"] = "joblib"
            components_meta.append(entry)

        manifest = {
            "format": "ensemble_model_v1",
            "model_names": list(self.model_names_),
            "weights": [float(w) for w in self.weights_],
            "weights_dict": dict(self.weights_dict_),
            "skip_zero_weight": bool(self.skip_zero_weight),
            "clip_non_negative": bool(self.clip_non_negative),
            "meter": self.meter,
            "skipped_models": list(self.skipped_models_),
            "feature_names": list(self.feature_names_),
            "categorical_cols": list(self.categorical_cols_),
            "used_early_stopping": bool(self.used_early_stopping_),
            "component_best_iterations": dict(self.component_best_iterations_),
            "component_fit_times": dict(self.component_fit_times_),
            "fit_time_sec": self.fit_time_sec_,
            "components": components_meta,
        }
        _atomic_write_json(manifest, staging_dir / "manifest.json")

    def save(self, path: str | Path) -> Path:
        """Atomically save ensemble as directory (default) or uncompressed tar bundle.

        Each fitted component is serialized with its own `.save()` method alongside
        a `manifest.json` storing names, weights, classes, and metadata.
        """
        if not self._is_fitted:
            raise RuntimeError("EnsembleModel must be fitted before calling save().")

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        as_archive = (not target.is_dir()) and (target.suffix.lower() in _ARCHIVE_SUFFIXES)

        if as_archive:
            tmp_file = _atomic_tmp_path(target)
            try:
                with tempfile.TemporaryDirectory(prefix="ens_stage_") as tmp_stage:
                    stage_path = Path(tmp_stage)
                    self._write_bundle_dir(stage_path)
                    with open(tmp_file, "wb") as fh:
                        with tarfile.open(fileobj=fh, mode="w") as tf:
                            for child in sorted(stage_path.rglob("*")):
                                tf.add(child, arcname=child.relative_to(stage_path).as_posix())
                        fh.flush()
                        os.fsync(fh.fileno())
                os.replace(tmp_file, target)
            except BaseException:
                if tmp_file.exists():
                    tmp_file.unlink(missing_ok=True)
                raise
            return target

        # Atomic directory staging & swap (with backup rollback if overwriting existing dir).
        tmp_dir = _atomic_tmp_path(target)
        backup_dir = target.parent / f"{target.name}.bak.{os.getpid()}"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)

        try:
            self._write_bundle_dir(tmp_dir)
            if target.exists():
                if not target.is_dir():
                    raise IsADirectoryError(
                        f"[EnsembleModel.save] Target '{target}' exists and is a file; "
                        f"use an archive suffix ({sorted(_ARCHIVE_SUFFIXES)}) or directory path."
                    )
                os.replace(target, backup_dir)
                try:
                    os.replace(tmp_dir, target)
                except BaseException:
                    os.replace(backup_dir, target)
                    raise
                shutil.rmtree(backup_dir, ignore_errors=True)
            else:
                os.replace(tmp_dir, target)
        except BaseException:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        return target

    @classmethod
    def _load_bundle_dir(cls, bundle_dir: Path) -> EnsembleModel:
        manifest_path = bundle_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"[EnsembleModel.load] Missing manifest.json in '{bundle_dir}'."
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format") != "ensemble_model_v1":
            raise ValueError(
                f"[EnsembleModel.load] Unsupported manifest format: {manifest.get('format')!r}."
            )

        fitted_models: dict[str, Any] = {}
        rebuilt_specs: list[tuple[str, Any]] = []
        for entry in manifest["components"]:
            name = str(entry["name"])
            if entry["fitted"]:
                art_path = bundle_dir / str(entry["artifact_file"])
                if entry.get("serialization") == "joblib":
                    comp = joblib.load(art_path)
                else:
                    comp_cls = _resolve_component_class(entry)
                    comp = comp_cls.load(art_path)
                fitted_models[name] = comp
                rebuilt_specs.append((name, type(comp)))
            else:
                # Skipped zero-weight component; keep placeholder callable class.
                rebuilt_specs.append((name, LGBMModel))

        obj = cls(
            model_specs=rebuilt_specs,
            weights=manifest["weights"],
            skip_zero_weight=bool(manifest["skip_zero_weight"]),
            clip_non_negative=bool(manifest["clip_non_negative"]),
            meter=manifest.get("meter"),
            weights_by_meter={},
            params_by_meter={},
        )
        obj.fitted_models_ = fitted_models
        obj.skipped_models_ = list(manifest.get("skipped_models", []))
        obj.feature_names_ = list(manifest["feature_names"])
        obj.categorical_cols_ = list(manifest["categorical_cols"])
        obj.used_early_stopping_ = bool(manifest["used_early_stopping"])
        obj.component_best_iterations_ = dict(manifest.get("component_best_iterations", {}))
        obj.component_fit_times_ = dict(manifest.get("component_fit_times", {}))
        obj.fit_time_sec_ = manifest.get("fit_time_sec")
        obj._is_fitted = True
        return obj

    @classmethod
    def load(cls, path: str | Path) -> EnsembleModel:
        """Reload an `EnsembleModel` from either a directory or tar archive bundle."""
        target = Path(path)
        if not target.exists():
            raise FileNotFoundError(f"[EnsembleModel.load] Artifact not found: '{target}'.")
        if target.is_dir():
            return cls._load_bundle_dir(target)
        if tarfile.is_tarfile(target):
            with tempfile.TemporaryDirectory(prefix="ens_load_") as tmp_dir:
                stage = Path(tmp_dir)
                with tarfile.open(target, mode="r") as tf:
                    tf.extractall(stage, filter="data")
                return cls._load_bundle_dir(stage)
        raise ValueError(
            f"[EnsembleModel.load] Unrecognized ensemble artifact at '{target}'."
        )


# ---------------------------------------------------------------------------
# 6. Model Registry
# ---------------------------------------------------------------------------


MODEL_REGISTRY: dict[str, type[Any]] = {
    "lgbm": LGBMModel,
    "catboost": CatBoostModel,
    "ridge": RidgeModel,
    "ensemble": EnsembleModel,
}

__all__ = [
    "DEFAULT_THREADS",
    "DEFAULT_CHUNK_SIZE",
    "assert_finite_predictions",
    "validate_weights",
    "optimize_blend_weights",
    "cross_fitted_blend_weights",
    "LGBMModel",
    "CatBoostModel",
    "RidgeModel",
    "Ridge",
    "EnsembleModel",
    "MODEL_REGISTRY",
]
