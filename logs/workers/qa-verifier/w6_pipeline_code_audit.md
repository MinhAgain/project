# Independent Pipeline Code Audit & Defect Report (`W6-QA-TESTS-PIPELINE`)

- **Task ID:** `W6-QA-TESTS-PIPELINE` | **Role:** `qa-verifier` (independent verifier)
- **Resource class:** `LIGHT` (`OMP_NUM_THREADS=2`, all tests strictly inside `tmp_path`; real `logs/.heavy_job.lock` untouched while `data-eng` runs `W1-PREP-AND-FULL-AB`)
- **Files audited:** `src/pipeline.py` (2,178L), `src/evaluation.py`, `src/utils.py`, `scripts/task_C.py`, `scripts/task_D.py`, `scripts/evaluate.py`, `scripts/train.py`, `scripts/predict.py`, `scripts/run_all.py`
- **Test file authored:** `tests/test_pipeline.py` (12 test functions / **22 parametrized cases**, **0 skipped**, zero assertions weakened)
- **Status:** **`FAIL` (pending fixes to `src/pipeline.py` by `ml-eng` + regression rerun)**

---

## 1. Pytest Execution Evidence

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 MPLBACKEND=Agg \
  .venv/bin/python -m pytest tests/test_pipeline.py -q -p no:cacheprovider --tb=line
```
- **Exit code:** **`1`**
- **Result:** **`18 passed, 4 failed, 0 skipped` in `7.38s`**
- **Failing tests (all caused by genuine defects in `src/pipeline.py` — zero test flakes):**
  1. `test_e2e_train_predict_chunked_vs_batch_parity_resume_and_frozen_fb` → `TypeError` at `src/pipeline.py:193` (`DEF-PIPE-01`)
  2. `test_predict_chunked_raises_on_non_finite_model_prediction[nan]` → `TypeError` at `src/pipeline.py:193` (`DEF-PIPE-01`)
  3. `test_predict_chunked_raises_on_non_finite_model_prediction[inf]` → `TypeError` at `src/pipeline.py:193` (`DEF-PIPE-01`)
  4. `test_validate_submission_streaming_rejects_all_corruptions[wrong_header]` → `KeyError: 'row_id'` at `src/pipeline.py:1976` (`DEF-PIPE-03`)
- **Passing tests (18 / 22):**
  - `HeavyJobLock` (exclusive live-PID block, wrong-token release protection, dead-PID stale recovery, clean unlink) — **PASS**
  - Atomic writes (`atomic_write_json`/`csv`/`parquet`, simulated `os.replace` rollback preserving target with 0 `.tmp.*` leftovers, `assert_not_protected_path` on 5 read-only paths) — **PASS**
  - `write_manifest` Master Prompt §11 fields & JSON `null` (never `0` / `NaN` / `Infinity`) — **PASS**
  - `compute_cv_metrics` exact parity vs manual formula, `eval_mask` isolation, pooled OOF != naive fold mean on imbalanced folds, non-finite `ValueError` — **PASS**
  - `evaluate_decision` strict `DEC-004` (`4/4`, `3/4` w/ `0.0` tie, `2/4` reject, `delta==0` reject, `delta>0` reject, `significant_0005` flag, baseline/pending) + 7-col `upsert_ablation_row` — **PASS**
  - `run_cv_extended` vs verbatim `common.run_cv` exact parity (`<=1e-12`), `--resume` (`0` fits on matching fingerprint), auto-invalidation (`16` fits on changed fingerprint), non-finite `ValueError` — **PASS**
  - `run_temporal_eval` strict `T1–9 -> T10–12` disjointness across all 4 meters + `M0` + `protocol_tag` — **PASS**
  - `validate_submission_streaming` on 9/10 corruptions (`extra_index_col`, `missing_row`, `extra_row`, `swapped_row_id_order`, cross-chunk `duplicate_row_id`, `nan_value`, `pos_inf_value`, `neg_inf_value`, `negative_value`) — **PASS**
  - `selected_features.json` interop (`scripts/task_C.py` dynamic `C07` schema → `pipeline.resolve_selected_feature_kwargs`, profile isolation, unknown-kwarg `ValueError`) — **PASS**
  - `scripts/run_all.py` YAML validation (`smoke`/`standard`/`full` + 6 invalid mutations) + subprocess `--profile smoke --skip-report --dry-run` (exit `0`) — **PASS**

### Deeper Diagnostic Probe (Uncovering Secondary Blocker Behind `DEF-PIPE-01`)
An isolated in-memory probe patching `DEF-PIPE-01` immediately exposed **`DEF-PIPE-02`** (`src/pipeline.py:1020`, reversed `atomic_write_json` arguments). Patching **both** `DEF-PIPE-01` and `DEF-PIPE-02` confirmed the entire remainder of the synthetic E2E pipeline passes cleanly:
- `train_full_all_meters`: `status=PASS`, `removed=288` (B05), frozen `FeatureBuilder` + reload parity PASS across all 4 meters.
- `predict_chunked` (single batch vs `chunk_size=29` across site timestamp inversions): `status=PASS`, `total_rows=160`, `n_chunks=6`, **`max_abs_diff = 0.0`**.
- Partial chunk resume (deleted last 2/6 chunks): `resumed_chunks=4`, **`sha_match = True`**.
- `validate_submission_streaming`: `status=PASS`, `all_four_meters_present=True`, `row_id_strictly_increasing=True`.

---

## 2. Defects Found (`src/pipeline.py` — Owner: `ml-eng`)

### `DEF-PIPE-01` — **`HIGH`** (Blocks ALL `task_D`, `evaluate`, `train`, `predict` runs)
- **Location:** `src/pipeline.py:190-194` (`pipeline_code_fingerprint`)
- **Minimal reproduction:**
  ```bash
  .venv/bin/python -c "from src.pipeline import pipeline_code_fingerprint; pipeline_code_fingerprint()"
  ```
- **Actual behavior:** Calls `code_fingerprint(existing)` where `existing` is a `list[str]` (`["src/config.py", ...]`). `src/utils.py:559` defines `code_fingerprint(src_dir=None, *, only_files=None, extra_files=None)`, so `Path(src_dir)` raises:
  `TypeError: argument should be a str or an os.PathLike object where __fspath__ returns a str, not 'list'`.
  Callers affected: `src/pipeline.py:1210`, `src/pipeline.py:1608`, `scripts/task_D.py:873`, `scripts/evaluate.py:1641`, `scripts/predict.py:237` (and `scripts/train.py` via `train_full_all_meters`).
- **Expected behavior / exact fix:** `utils.code_fingerprint` resolves `only_files` relative to `PROJECT_ROOT / "src"` (`src/utils.py:569`, so do **NOT** pass `"src/config.py"` or it will check `src/src/config.py` and silently hash `{}`!):
  ```python
  only = [Path(p).name for p in _MODEL_CODE_FILES if (PROJECT_ROOT / p).is_file()]
  return code_fingerprint(only_files=only)
  ```

### `DEF-PIPE-02` — **`HIGH`** (Blocks ALL `train_full_meter` / `scripts/train.py` runs)
- **Location:** `src/pipeline.py:1020` (`train_full_meter`)
- **Minimal reproduction:** Run `pipeline.train_full_all_meters(cfg)` after fixing `DEF-PIPE-01` (or inspect `src/pipeline.py:1020` vs `src/utils.py:337`).
- **Actual behavior:** Calls `atomic_write_json(schema, schema_path)` with **reversed arguments** (`dict` first, `Path` second — confused with `src/models.py:81` `_atomic_write_json(payload, path)`). Raises:
  `TypeError: argument should be a str or an os.PathLike object where __fspath__ returns a str, not 'dict'`.
- **Expected behavior / exact fix:** `atomic_write_json(schema_path, schema)`.
- **Repo-wide audit:** Checked every `atomic_write_{json,text,csv,parquet,npy}` call across all `src/*.py` and `scripts/*.py` (`prepare`, `task_A`, `task_B`, `task_C`, `task_D`, `evaluate`, `predict`, `run_all`, `generate_report`, `evaluation`, `pipeline`, `utils`). `src/pipeline.py:1020` is the **only** reversed call!

### `DEF-PIPE-03` — **`MEDIUM`** (`validate_submission_streaming` crashes with `KeyError` on wrong header)
- **Location:** `src/pipeline.py:1956-1976` (and `L2021`) (`validate_submission_streaming`)
- **Minimal reproduction:**
  ```bash
  OMP_NUM_THREADS=2 .venv/bin/python -m pytest tests/test_pipeline.py -k wrong_header -q -p no:cacheprovider
  ```
- **Actual behavior:** When a CSV has a wrong header missing `"row_id"` or `"meter_reading"` (e.g., `id,prediction`), L1956 appends the unexpected-columns error **without skipping column access**, so L1976 (`s_ck["row_id"]`) raises unhandled `KeyError: 'row_id'` even when `raise_on_error=False`.
- **Expected behavior / exact fix:** After L1959, if `"row_id" not in s_ck.columns or "meter_reading" not in s_ck.columns`, increment `chunk_idx += 1` and `continue` so `raise_on_error=True` raises clean `ValueError` and `raise_on_error=False` returns `{"valid": False, "status": "FAIL", "errors": [...]}`.

### `DEF-PIPE-04` — **`LOW`** (`_load_frozen_meter_bundles` zero-weight override fallback)
- **Location:** `src/pipeline.py:1452-1467` (`_load_frozen_meter_bundles`)
- **Actual behavior:** L1452 filters `override_w_map` to `if float(v) > 0.0`. If a trained meter bundle has components `[lgbm (0.5), ridge (0.5)]` and `ensemble_weights.json` is later updated to `{"lgbm": 1.0, "ridge": 0.0}`, `"ridge"` is omitted from `override_w_map`, so L1463 falls back to `float(comp["weight"]) == 0.5`, yielding `[1.0, 0.5]` and raising `ValueError` in `validate_weights` at L1481. (Fails loudly rather than silently producing wrong blends.)
- **Expected behavior / exact fix:** Keep zero entries in `override_w_map` (`{str(k): float(v) for k, v in cand_w.items()}`) so zeroed components receive `w_val = 0.0` and are skipped cleanly at L1466.

### `DEF-PIPE-05` — **`LOW`** (`validate_submission_streaming` float-formatted integer string `row_id`)
- **Location:** `src/pipeline.py:1981-1986` (`validate_submission_streaming`)
- **Actual behavior:** A CSV containing `"0.0"` in `row_id` passes `np.floor(rid_f) == rid_f` (L1982) and then throws unhandled `ValueError: invalid literal for int() with base 10: '0.0'` in `s_ck["row_id"].astype("int64")` (L1986) even when `raise_on_error=False`.
- **Expected behavior / exact fix:** Validate strict integer string pattern (or catch cast `ValueError` into `errors` + `continue`) so `raise_on_error=False` returns structured `FAIL` cleanly.

---

## 3. Additional Static Cross-File Checks (Clean)

- **AST keyword-argument audit** across all `src/*.py` & `scripts/*.py` for `write_manifest`, `check_memory_budget`, `evaluate_decision`, `upsert_ablation_row`, `run_cv_extended`, `run_temporal_eval`, `train_full_all_meters`, `predict_chunked`, `validate_submission_streaming`, `heavy_job_lock`: **`0` kwarg mismatches**.
- **`code_fingerprint` callers** in `scripts/{prepare,task_A,task_B,task_C}.py`: all properly use keyword `only_files=[...]` with bare filenames (only `src/pipeline.py:193` was wrong).
- **`DEC-006` / `DEC-009` / `DEC-010` / `DEC-011` / `DEC-013` compliance** in `scripts/{task_D,evaluate,train,predict}.py`: verified `D03` keeps Hampel OFF (`D03b` requires explicit selection), `predict.py` enforces all 4 meters & `kaggle_status = "NOT SUBMITTED"`, no upper clip on `expm1`, `evaluate.py` labels `T1–9 -> T10–12` as `DIAGNOSTIC` (`DEC-011`) and same-OOF weights / outer-val ES as `selection_cv` (`DEC-006`).
- **Minor note on test fix during authoring:** `test_atomic_writes_valid_output_and_no_tmp_leftovers` initially passed `object()` expecting `TypeError`, but `utils._sanitize_for_json` (`src/utils.py:317`) intentionally stringifies unknown types via `str(obj)`. Updated the test to monkeypatch `os.replace` raising `OSError`, which directly exercises the real temp-file unlink rollback path (`src/utils.py:330-333`).

---

## 4. Independent Regression Verification & Closure (`W6-QA-RETEST-PIPELINE`, after `#41`)

- **Source fix verified:** `src/pipeline.py` (`2,193` lines, `W3-FIX-PIPELINE` `#41`).
- **New targeted regression tests appended to `tests/test_pipeline.py` (0 existing tests modified/weakened):**
  - `test_zero_weight_override_and_code_fingerprint_regression` (`DEF-PIPE-01` 9/9 hashed files + `DEF-PIPE-04` explicit `0.0` weight override excludes `ridge` cleanly without falling back to `0.3`).
  - `test_validate_submission_streaming_float_row_id_regression[0.0|1e0]` (`DEF-PIPE-05` float/sci-formatted `row_id` returns structured `FAIL` with `raise_on_error=False` and clean `ValueError` with `raise_on_error=True`).
- **Defect closure table:**

| Defect ID | Severity | Verified Location (`src/pipeline.py`) | Status |
|---|---|---|---|
| `DEF-PIPE-01` | `HIGH` | `L190–198` (`only_files=[Path(p).name ...]` + non-empty guard, 9/9 `src/*.py` hashed) | **CLOSED / PASS** |
| `DEF-PIPE-02` | `HIGH` | `L1025` (`atomic_write_json(schema_path, schema)`) | **CLOSED / PASS** |
| `DEF-PIPE-03` | `MEDIUM` | `L1965–1967` (skip chunk cleanly when `row_id`/`meter_reading` absent) | **CLOSED / PASS** |
| `DEF-PIPE-04` | `LOW` | `L1457` (retain explicit `0.0` weights in `override_w_map`) | **CLOSED / PASS** |
| `DEF-PIPE-05` | `LOW` | `L1983–2001` (`fullmatch(r"[+-]?\d+")` + guarded `int64` cast) | **CLOSED / PASS** |

- **Full repository synthetic pytest execution:**
  ```bash
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 MPLBACKEND=Agg \
    .venv/bin/python -m pytest tests/ -q -p no:cacheprovider
  ```
  - **Exit code:** **`0`**
  - **Result:** **`118 passed, 0 failed, 0 skipped` in `22.99s`** (`test_data.py`: 28 | `test_cleaning.py`: 24 | `test_features.py`: 11 | `test_leakage.py`: 16 | `test_models.py`: 14 | `test_pipeline.py`: 25).
- **Updated verdict (`W6-QA-TESTS-PIPELINE` / pipeline code readiness):** **`PASS`** (`0` open defects; full `G9` awaits end-to-end smoke run + final manifests after Phase 02–05 full runs).
