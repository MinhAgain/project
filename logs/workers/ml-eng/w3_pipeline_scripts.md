# W3-SCRIPTS-PIPELINE — Core Pipeline & CLI Scripts Summary

- **Task ID:** `W3-SCRIPTS-PIPELINE` | **Role:** `ml-eng` | **Gate:** `G4–G8 prep` | **Resource class:** `LIGHT` (code-only, zero training/CV executed; `logs/.heavy_job.lock` untouched).
- **Files created (strict allowlist):**

| File | Lines (`wc -l`) | Role |
|---|---:|---|
| `src/pipeline.py` | 2,178 | Full-timeline weather+building loader (`prepare_weather` → `add_weather_features` on full 2016–2018 grid prior to test chunking), `resolve_selected_feature_kwargs`, `train_full_meter` / `train_full_all_meters` (frozen `FeatureBuilder` checks, `DEC-009` fixed-iteration scaling `round(mean_cv_best_iter * 1.15)`, 256-row reload parity `<= 1e-6`), `predict_chunked` (atomic `pred_chunks/chunk_XXXX.csv` + `.meta.json` checkpoints, `expm1` + `clip>=0` only, no upper clip, atomic submission assembly), `validate_submission_streaming` (exact header, row count, `row_id` alignment/uniqueness, 0 NaN/inf/neg, per-meter stats, SHA-256). |
| `scripts/task_D.py` | 1,389 | `D00–D05` (+ explicit-only `D03b` Ridge+Hampel per `DEC-013`). Sequential `n_jobs=1` Optuna with persistent SQLite under `data/cache/optuna/<profile>/{lgbm,catboost}_m{m}.db`, trial history JSON to `artifacts/manifests/`, `--tune-only` & `--eval-params PATH` support (enables `standard` screening → `full` CV confirmation). Atomic per-meter OOF arrays (`data/cache/<profile>/oof/<exp_id>_m{m}_oof.npy` + `<exp_id>_best_iterations.json`), `best_params[_<profile>].json`, 7-col `ablation_D[_<profile>].csv` + `_details.csv`, §11 manifests (`selection_cv` tagged on outer-val ES). |
| `scripts/evaluate.py` | 1,701 | Loads & verifies per-meter OOFs; computes single candidates, equal-weight blend, `optimize_blend_weights` (`selection_cv`, optimistic), and `cross_fitted_blend_weights` (unbiased fold-wise). Per Master Prompt §9, selects single best candidate for a meter whenever cross-fitted blend does not strictly improve (`cf_rmsle < best_single_rmsle`). Writes `ensemble_weights[_<profile>].json`, `D06` in `ablation_D` + `D06_m{m}_oof.npy` & `D06_selcv_m{m}_oof.npy`, `cv_results[_<profile>].csv`, Leave-One-Component-Out `ablation_pipeline[_<profile>].csv` (`FINAL/NO_A/NO_B/NO_C/NO_D` w/ confounders), `DIAGNOSTIC` temporal holdout `T1–9 → T10–12` (`DEC-011`, all 4 meters + `M0` summary → `temporal_eval[_<profile>].{csv,json}`), and streaming residual/error analysis (`error_analysis_<profile>.json` + `error_by_{meter,site,primary_use,month}[_<profile>].csv`, quantiles, top-20 worst / 10 median / 10 best building-meter series). |
| `scripts/train.py` | 140 | CLI wrapper around `train_full_all_meters` with `HeavyJobLock`, thread caps, `--iter-scale`, `--resume`, `--force`, reload parity verification. |
| `scripts/predict.py` | 321 | CLI wrapper enforcing `sorted(C.METERS) == [0, 1, 2, 3]` (`DEC-009`), `chunk_size <= 2_000_000`, `predict_chunked` (or `--validate-only`, optional `--train-if-missing`), `validate_submission_streaming`, and writing `artifacts/manifests/submission_<profile>.json` with `kaggle_status: "NOT SUBMITTED"` (`DEC-010`). |
| `scripts/run_all.py` | 441 | Subprocess orchestrator `prepare -> task_A -> task_B -> task_C -> task_D -> evaluate -> train -> predict -> generate_report`. Validates YAML schema/resource bounds & protected paths upfront, verifies `results/historical/` immutability snapshot after every step, writes atomic checkpoint `artifacts/manifests/run_all_<profile>.json`, supports `--resume`, `--from-step`, `--to-step`, `--skip-report`, `--dry-run`, exits non-zero on failure/missing required script. |

**Total:** `6,170` lines across 6 Python files (+ this log).

## Interoperability Catch (`selected_features.json` Schema)

Inspected `scripts/task_C.py` (line 871) and verified it writes `"feature_builder_kwargs"` for dynamic `C07` (which may exclude rejected groups, unlike static `EXPERIMENT_CONFIGS["C07"]`). Updated `src/pipeline.py:load_selected_features()` to prioritize **`"feature_builder_kwargs"`** first (with `"feature_kwargs"`, `"kwargs"`, `"groups"+"smoothing"`, `"selected_exp_id"`, and flat dicts supported as fallbacks), and updated `scripts/run_all.py` to forward `--force` and `--threads` to `task_C`.

Canonical schema expected in `results/selected_features.json` (and `results/selected_features_<profile>.json` for `smoke`/`standard`):

```json
{
  "selected_exp_id": "C07",
  "profile": "full",
  "feature_builder_kwargs": {
    "use_expanded_meta": true,
    "use_calendar": true,
    "use_physical_weather": true,
    "use_rolling_weather": true,
    "use_operating_schedule": true,
    "use_target_stats": true,
    "smoothing_m": 10.0,
    "smoothing_m_hour": 20.0,
    "smoothing_m_dow": 20.0,
    "smoothing_m_how": 30.0,
    "smoothing_m_site": 10.0,
    "base_temp_c": 18.3
  },
  "accepted_groups": ["C01", "C02", "C03", "C04", "C05", "C06"],
  "rejected_groups": [],
  "feature_count": 67,
  "feature_names": ["..."],
  "categorical_cols": ["building_id", "site_id", "primary_use_code"]
}
```

Lookup priority:
- `profile == "full"`: `results/selected_features.json` → default `FeatureBuilder()` kwargs.
- `profile != "full"`: `results/selected_features_<profile>.json` → `results/selected_features.json` → default `FeatureBuilder()` kwargs.

## Verification Results (LIGHT-only, `OMP_NUM_THREADS=2`, 0 training launched)

- `py_compile`: **PASS (6/6)** (`src/pipeline.py`, `scripts/{task_D,evaluate,train,predict,run_all}.py`).
- `import src.pipeline`: **PASS** (`34` exports in `__all__`).
- CLI `--help`: **PASS (5/5)** (`task_D`, `evaluate`, `train`, `predict`, `run_all`).
- CLI flag compatibility checked vs `scripts/{prepare,task_A,task_B,task_C}.py --help`: **PASS**.
- `scripts.run_all --dry-run` on `smoke`, `standard`, `full`: **PASS (3/3)** (validates YAML bounds, thread caps, chunk size `<= 2M`, cache cap `<= 25 GiB`, non-full submission scoping; notes `generate_report.py` pending `[MISSING_SCRIPT]`).
- AST checks across all 6 files: **0** unused imports (after removing unused `CatBoostModel`/`LGBMModel`/`RidgeModel` imports in `src/pipeline.py`), **0** duplicate top-level definitions.
- `resolve_selected_feature_kwargs` compatibility test with dynamic `task_C.py` `C07` payload (`use_physical_weather=False`, `use_target_stats=False`) + missing-file fallback: **PASS** (in `tempfile.TemporaryDirectory`, auto-cleaned).
