# W3-MODELS-IMPL — `src/models.py` Implementation Summary

- **Task ID:** `W3-MODELS-IMPL` | **Role:** `ml-eng` | **Gate:** `G4 prep` | **Resource class:** `LIGHT`
- **Artifacts written (strict allowlist):**
  - `src/models.py`
  - `logs/workers/ml-eng/w3_models_impl.md`
- **Environment:** `.venv` Python 3.12.4 arm64 — `numpy 1.26.4`, `pandas 2.2.3`, `scipy 1.17.1`, `scikit-learn 1.5.2`, `lightgbm 4.7.0`, `catboost 1.2.10`, `joblib 1.6.0`.

## 1. Implemented API (`src/models.py`)

| Symbol | Notes & Decisions |
|---|---|
| `assert_finite_predictions(preds, context="")` | 1D `float64` conversion; raises `ValueError` with NaN/`+inf`/`-inf` counts & first 5 bad indices (never silent `0`). |
| `validate_weights(weights, n_models, tol=1e-6)` | Enforces 1D finite `w`, `len == n_models`, all `w >= 0.0`, `abs(sum(w) - 1.0) <= tol`; normalizes `-0.0 -> 0.0`. |
| `optimize_blend_weights(oof_dict, y_log, mask=None)` | Bounded-RAM chunked residual Gram matrix (`Q = E^T E / n`, chunk `1_000_000`) + deterministic multi-start `SLSQP` (equal weights + all single-model vertices). Direct exact chunked RMSLE check guarantees `best_rmsle <= min(single_model_rmsle)`. |
| `cross_fitted_blend_weights(oof_dict, y_log, folds, mask=None)` | Fits simplex weights for each fold `k` strictly on `(folds != k)` (& `mask`), evaluates on `(folds == k)`, returns `(cf_oof, per_fold_weights, mean_weights)` (`DEC-006`). |
| `LGBMModel` | 0-arg defaults (`n_estimators=2000`, `n_jobs=6`, `early_stopping_rounds=50`, `random_state=42`, `verbose=-1`), `DEC-018` `meter`/`for_meter`. Uses `eval_X`/`eval_y` on LightGBM 4.7.0 (fallback `eval_set`) to avoid deprecation warnings. Early stopping enabled only when both `X_val`/`y_val` are given and `early_stopping_rounds > 0`. Zero-copy integer categorical passthrough when already non-negative integers; maps `NaN`/negative to compact non-negative `int32` sentinels without mutating caller DataFrame. Atomic `save`/`load` via `.tmp.<pid>` + `os.replace`. |
| `CatBoostModel` | 0-arg defaults (`iterations=1500`, `depth=7`, `thread_count=6`, `early_stopping_rounds=50`, `allow_writing_files=False`, CPU-only), `DEC-018` `meter`/`for_meter`. Non-mutating `int32` categorical preparation with high non-negative sentinel (`2_147_483_647` if unused) so unseen small integer categories never collide with missing codes. Records 1-based `best_iteration_` (`tree_count_`, consistent with `LGBMModel` & `DEC-009`) plus raw `best_iteration_zero_based_`. Atomic `save`/`load` embeds native `.cbm` binary bytes inside a single joblib artifact. |
| `RidgeModel` (`Ridge = RidgeModel`) | Exact contract alias (`DEC-008`); no Hampel filtering (`DEC-013`); zero `.toarray()`/`.todense()` calls. Train-fit `float32` column median (all-NaN → `0.0`) and z-score scale via two-pass shifted `float64` chunked moments (zero-std → `1.0`). Sparse `OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)` with missing sentinels (`-1` / `min-1` for numeric, `"__MISSING__"` for string/object). Combined via `scipy.sparse.hstack(..., format="csr", dtype=np.float32)`. Supports 0 numeric cols, 0 categorical cols, and chunked `fit`/`predict` (`predict_chunk_size=1_000_000`). Ignores `X_val`/`y_val`; `used_early_stopping_ = False`. Atomic `joblib` `save`/`load`. |
| `EnsembleModel` | 0-arg defaults `[("lgbm", LGBMModel), ("catboost", CatBoostModel), ("ridge", RidgeModel)]` with equal simplex weights (`DEC-018` `weights_by_meter`/`params_by_meter`/`for_meter`). Sequential `fit` with `gc.collect()` after every component; optional `skip_zero_weight` and `clip_non_negative`. Exposes `predict_components(X)`, `predict(X)`, and `set_weights(...)`. Atomic persistence as directory (default, rollback-safe overwrite) or uncompressed tar bundle (`.tar`/`.bundle`/`.ens`/`.pkl`/`.joblib`/`.bin`), delegating each component to its own `.save()`/`.load()` plus `manifest.json`. |
| `MODEL_REGISTRY` | `{"lgbm": LGBMModel, "catboost": CatBoostModel, "ridge": RidgeModel, "ensemble": EnsembleModel}`. |

## 2. Verification Evidence

Commands executed with `OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS=2`, `MPLBACKEND=Agg`, `n_jobs=2` / `thread_count=2`, and isolated `tempfile.TemporaryDirectory` (cleaned up automatically):

1. **Syntax check:** `.venv/bin/python -m py_compile src/models.py` → exit `0`.
2. **AST / static check:** `Ridge is RidgeModel` (`True`), `MODEL_REGISTRY` exact keys, **0** `.toarray()` / `.todense()` attribute calls.
3. **Synthetic end-to-end self-check (`n_tr=400, n_va=150, n_te=120`, with all-NaN numeric col, constant numeric col, partial-NaN numeric col, negative/NaN categoricals, unseen validation/test categories):**
   - **Warnings emitted:** `0`
   - **Reload `max_abs_diff`:**
     - `LGBMModel`: `0.000e+00` (`best_iteration_=61`, ES enabled)
     - `CatBoostModel`: `0.000e+00` (`best_iteration_=100`, ES enabled, native `.cbm`)
     - `RidgeModel`: `0.000e+00`
     - `EnsembleModel` (directory save + overwrite): `0.000e+00`
     - `EnsembleModel` (`.tar` archive bundle): `0.000e+00`
     - `EnsembleModel` (`skip_zero_weight=True`, catboost skipped): `0.000e+00`
   - **Ridge sparse & chunk parity:** `csr_matrix`, shape `(120, 23)`, `nnz=471`, `dtype=float32`; chunked (`predict_chunk_size=37`) vs unchunked (`1_000_000`) `max_abs_diff = 0.000e+00`; `0`-numeric, `0`-categorical, and string categorical edge cases passed.
   - **Caller DataFrame immutability:** `pd.testing.assert_frame_equal` passed on both `X_tr` and `X_va`.
   - **Strict column alignment & validation:** Column reorder invariance passed; missing column, unexpected `meter_reading` column, `NaN` target, `+inf` Ridge numeric input, and `NaN` component prediction all raised `ValueError`.
   - **Blend helpers:** Deterministic multi-start SLSQP `blend_rmsle = 0.290016 <= best_single = 0.398606`; vertex-optimal (`w=1.0`), single-model, duplicate-model, zero-error, and masked-NaN checks passed. Cross-fitted adversarial check (`+1e9` added to fold 0 `y_log`) confirmed fold 0 weights and `cf_oof[folds == 0]` are bit-for-bit invariant.
   - **Contract & extended CV hooks:** Verbatim `common.run_cv` passed (`ridge=1.0113`, `lgbm=0.9671`, `cb=0.9718`, `ens=0.9789` on synthetic 192-row frame); `src.evaluation._instantiate_model_for_meter` and `_extract_best_iteration` verified for all classes.
   - **No stray artifacts:** Clean working dir confirmed **0** files (no `catboost_info/` created) and **0** leftover `*.tmp.*` files.

## 3. Observations / Notes

- Pre-existing `catboost_info/` directory at workspace root has mtime `Dec 8 23:55` (predates this task, likely from Wave 0 env smoke check); left untouched per write allowlist.
- `src/models.py` includes `for_meter()` + `meter=`/`params_by_meter`/`weights_by_meter` per `DEC-018` so `src/evaluation.py:run_cv_extended` can route per-meter tuned hyperparameters seamlessly while verbatim `common.run_cv` continues calling 0-arg `Model()`.
