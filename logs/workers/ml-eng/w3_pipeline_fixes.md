# W3-FIX-PIPELINE — Surgical Fixes for `DEF-PIPE-01`..`DEF-PIPE-05`

- **Task ID:** `W3-FIX-PIPELINE` | **Role:** `ml-eng` | **Gate:** `G9 prep` | **Resource class:** `LIGHT` (`OMP_NUM_THREADS=2`)
- **Reference audit:** Board `#35` / `logs/workers/qa-verifier/w6_pipeline_code_audit.md`
- **Modified files (strict allowlist):**
  - `src/pipeline.py` (`+31 / -16` lines; now `2,193` lines)
  - `logs/workers/ml-eng/w3_pipeline_fixes.md`
  - `tests/test_pipeline.py`: **untouched**

## Summary of Fixes (`5 / 5`)

| Defect ID | Severity | Location (`src/pipeline.py`) | Change |
|---|---|---|---|
| `DEF-PIPE-01` | `HIGH` | `pipeline_code_fingerprint` (`L190–199`) | Changed `code_fingerprint(existing)` → `code_fingerprint(only_files=[Path(p).name for p in _MODEL_CODE_FILES if (PROJECT_ROOT / p).is_file()])` (stripping `src/` prefix per `src/utils.py:569`) and added non-empty `fp.get("files")` guard (`RuntimeError` if 0 files hashed). |
| `DEF-PIPE-02` | `HIGH` | `train_full_meter` (`L1024`) | Fixed reversed arguments `atomic_write_json(schema, schema_path)` → `atomic_write_json(schema_path, schema)`. |
| `DEF-PIPE-04` | `LOW` | `_load_frozen_meter_bundles` (`L1456`) | Removed `if float(v) > 0.0` filter when constructing `override_w_map` so explicit `0.0` weight overrides zero out a trained component instead of falling back to `comp["weight"]`. |
| `DEF-PIPE-03` | `MEDIUM` | `validate_submission_streaming` (`L1960–1967`) | Added `if "row_id" not in s_ck.columns or "meter_reading" not in s_ck.columns: chunk_idx += 1; continue` after logging unexpected columns so wrong headers never raise unhandled `KeyError` when `raise_on_error=False`. |
| `DEF-PIPE-05` | `LOW` | `validate_submission_streaming` (`L1982–2000`) | Replaced float `pd.to_numeric`/`floor` check with strict integer string validation (`isna()` check + `str.strip().str.fullmatch(r"[+-]?\d+")` + `try/except (ValueError, TypeError, OverflowError)` around `.astype("int64")`), cleanly recording float-formatted IDs (e.g. `"0.0"`) as validation errors instead of unhandled `ValueError`. |

## Author Pre-Check Evidence (ready for independent `qa-verifier` re-run)

All executed with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 MPLBACKEND=Agg` (zero training, `logs/.heavy_job.lock` untouched):

1. `.venv/bin/python -m py_compile src/pipeline.py` → **exit `0`**.
2. `.venv/bin/python -m pytest tests/test_pipeline.py -q -p no:cacheprovider` → **exit `0` — `22 passed, 0 failed, 0 skipped` in `10.57s`**.
3. Targeted regression probes (auto-cleaned `tempfile.TemporaryDirectory`):
   - `DEF-PIPE-01`: `pipeline_code_fingerprint()` hashed **`9/9`** core `src/*.py` files (`combined_sha256` prefix `44e442cf9b7f`, len `64`).
   - `DEF-PIPE-03`: wrong header (`id,prediction`) with `raise_on_error=False` returned `valid=False` cleanly (no `KeyError`).
   - `DEF-PIPE-04`: `_load_frozen_meter_bundles` with `{"D01": 1.0, "D03": 0.0}` override loaded **only** `D01` (`weight=1.0`) and excluded zeroed `D03`.
   - `DEF-PIPE-05`: float-formatted `row_id` (`"0.0"`) with `raise_on_error=False` returned `valid=False` with clean `row_id` error message (no unhandled `ValueError`).
