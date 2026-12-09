# W2-TASK-C-SCRIPT — `scripts/task_C.py` Implementation Summary

- **Task ID:** `W2-TASK-C-SCRIPT` (`#30`)
- **Role:** `feature-eng` | **Resource class:** `LIGHT` (CODE ONLY; zero CV/training launched while `data-eng` holds `logs/.heavy_job.lock`) | **Gate:** `G2` prep
- **Dependencies:** `W1-DATA-CORE` (`#21`), `W2-FEATURES-IMPL` (`#25`), `W2-QA-VERIFY-G3` (`#29`, PASS)
- **Deliverables written:**
  - `scripts/task_C.py` (`1,472` lines, LF endings)
  - `logs/workers/feature-eng/w2_task_c_script.md` (this file)
- **Untouched files respected:** `src/features.py` (already G3 PASS), `src/config.py`, `src/common.py`, `tests/`, `results/`, `data/`, `artifacts/`, and all other scripts/docs.

---

## 1. CLI Interface

```text
.venv/bin/python -m scripts.task_C \
  --profile {smoke,standard,full} \
  [--exps C00,C01,C02,C03,C04,C05,C06,C07 | all | none] \
  [--c07-groups C01,C02,... | all | none] \
  [--resume] \
  [--force] \
  [--threads N] \
  [--meters 0,1,2,3] \
  [--export-schema] \
  [--quiet]
```

- `--profile` accepts `smoke`, `standard`, `full`, or a custom YAML path via `src.utils.load_config`.
- `--exps none --export-schema` exports `artifacts/manifests/feature_schema_<profile>.json` without acquiring `logs/.heavy_job.lock` or executing CV.
- `--force` rebuilds `weather_features.parquet`, disables `--resume`, and clears existing `oof_m*_f*.npy` / `meta_m*_f*.json` files inside `data/cache/<profile>/checkpoints/task_C/<exp_id>/` (guarded by `assert_not_protected_path`).
- `heavy_job_lock` follows `cfg["resources"]["require_heavy_lock"]` (enabled on `standard`/`full`, disabled on `smoke`).

---

## 2. Controlled Single-Factor Ablation & Selection (`DEC-004`)

- **`C00` (baseline):** `A09` + `B05` (`make_clean_mask`) + `FeatureBuilder(**EXPERIMENT_CONFIGS["C00"])` (`BasicFeatures` 7-col parity) + thread-capped `BasicModel`. Logs optional `C00 - B05` delta if `ablation_B[_<profile>]_details.csv` is present.
- **`C01`..`C06`:** Strict **1-to-1** single-group toggles compared exclusively against **`C00`** via `src.evaluation.evaluate_decision` (`delta_rmsle < 0` AND `>= 3/4` meters with `delta_meter <= 0.0`, plus companion `significant_0005` flag and `meters_improved` count).
- **`C07`:** Dynamically combines all `C01`..`C06` experiments with `decision == "accept"` (normalized case-insensitively to match `evaluate_decision`'s lowercase `"accept"`/`"reject"`/`"baseline"`/`"pending_ref"`), or uses explicit `--c07-groups` override. Raises explicit `ValueError` if any `C01`..`C06` row is missing or `pending_ref` when `--c07-groups` is omitted.
- **Transparent `C07` vs best single group check:** `C07` is evaluated against `C00` in `ablation_C.csv` AND evaluated against the best accepted individual group in `C01`..`C06` (recorded in `details_csv`, manifest `params`, and `selected_features.json:c07_vs_best_single`). If `C07` combines `>=2` groups and is **not** accepted over the best single group under `DEC-004`, `selected_features.json` records the best accepted single group transparently with `selection_reason`. (If `C07` contains the sole accepted single group, it selects `C07` rather than failing `delta < 0` against itself.)

---

## 3. Full-Timeline Weather Cache & Low-RAM Merge Strategy

1. **`ensure_weather_features_cache`:** Loads `data/cache/<profile>/weather_prepared.parquet` and executes `add_weather_features(..., include_physical=True, include_rolling=True)` strictly on the **full continuous 2016–2018 hourly grid** (`DEC-017`). Writes `data/cache/<profile>/weather_features.parquet` + `weather_features.meta.json` atomically (`atomic_write_parquet` / `atomic_write_json`), keyed by SHA-256 of `(weather_prepared.parquet, src/{config,features}.py, base_temp_c=18.3)`. Validates exact row count, `float32` dtypes, zero `±inf`, and unique `(site_id, timestamp)` keys. Only triggered when a requested experiment enables `use_physical_weather` or `use_rolling_weather`.
2. **Minimal-column per-meter reads (`_make_meter_loader`):**
   - Never reads the `primary_use` string column (saves ~1 GiB RAM on Meter 0's 12M rows).
   - Reads only 9 core columns for `C00`/`C02`/`C03`/`C04`/`C05`/`C06`, adding the 11 compact `float32`/`int8` expanded metadata/raw weather/4 `*_missing` columns only when `use_expanded_meta=True` (`C01`/`C07`).
   - Merges **only** the extra derived `float32` columns needed (`PHYSICAL_WEATHER_COLS` for `C03`, `ROLLING_WEATHER_COLS` for `C04`, both for `C07`) from `weather_features.parquet`.
   - Pre-slices the right-hand lookup table to `[mdf.timestamp.min(), mdf.timestamp.max()]` (~140k rows vs 420k rows, ~3× smaller lookup RAM) **after** full-grid 2016–2018 rolling windows are already cached.
   - Merges with `how="left", sort=False, validate="m:1"`, asserts exact row count and O(1) boundary `(building_id, timestamp)` order preservation, enforces `float32`, immediately `del`s `mdf`/`wf_sub` + `release_memory()`, and calls `check_memory_budget(soft_gib=..., hard_gib=...)`.

---

## 4. Outputs & Canonical `selected_features.json` Schema

- **`full` profile:**
  - `results/ablation_C.csv` (strict 7 contract columns via `upsert_ablation_row`)
  - `results/ablation_C_details.csv` (37 columns incl. per-meter M0–M3, per-fold F0–F3, `pooled_oof_rmsle`, `feature_count`, `meters_improved`, `meters_not_worse`, `significant_0005`, `best_single_exp_id`, `delta_vs_best_single`, `decision_vs_best_single`, cleaning removal %, `runtime_sec`, `runtime_min`, `peak_ram_gib`, `protocol_tag`, `feature_builder_kwargs_json`, `manifest_path`)
  - `results/selected_features.json`
  - `artifacts/manifests/<exp_id>_full.json` & `artifacts/manifests/feature_schema_full.json`
- **`smoke` / `standard` (non-full):** profile-scoped `ablation_C_<profile>.csv`, `ablation_C_<profile>_details.csv`, `selected_features_<profile>.json`, `artifacts/manifests/<exp_id>_<profile>.json`, `artifacts/manifests/feature_schema_<profile>.json` (never overwrites full!).
- **Checkpoints:** `data/cache/<profile>/checkpoints/task_C/<exp_id>/` (`oof_m{m}_f{k}.npy` + `meta_m{m}_f{k}.json`), fingerprinted by `(exp_id, profile, meters, clean_rule, n_estimators, seed, feature_builder_kwargs, weather_features_fp, dataset_fp, code_fp, config_hash)`.
- **`selected_features.json` canonical keys (exact `#30` contract):** `selected_exp_id`, `profile`, `reference_exp_id`, `feature_builder_kwargs` (all 13 `FeatureBuilder` kwargs), `accepted_groups`, `rejected_groups`, `requires_weather_features`, `feature_count`, `feature_names`, `categorical_cols`, `rmsle_masked` (`float|null`), `rmsle_all_rows` (`float|null`), `rmsle_by_meter` (`{"0":..., "1":..., "2":..., "3":...}`), `generated_at_utc`, `code_version` (`str`), `dataset_fingerprint` (`str`), plus provenance (`pending_groups`, `c07_groups_used`, `c07_override_applied`, `c07_vs_best_single`, `selection_reason`).

---

## 5. LightGBM `BasicModel` Threading Finding (`DEC-003`)

Inspected installed `lightgbm==4.7.0` (`LGBMModel._process_n_jobs` & `lightgbm.sklearn._LGBMCpuCount`):
- `src.common.BasicModel` omits `n_jobs` (`None`).
- In LightGBM `4.7.0`, `_process_n_jobs(None)` calls `_LGBMCpuCount(only_physical_cores=True)`, which returns **`10`** on Apple M1 Pro **even with `OMP_NUM_THREADS=6`** set in the environment!
- Keeping `src/common.py` 100% verbatim (`DEC-003`), `scripts/task_C.py` uses `_ThreadCappedBasicModel` with explicit `n_jobs=n_threads` (`6` default on `full`, `2` on `smoke`) and identical hyperparameters (`n_estimators=300` on `full`, `learning_rate=0.05`, `num_leaves=63`, `random_state=42`, `verbose=-1`), matching `scripts/task_B.py` (`B05`).

---

## 6. Verification Executed (Code-Only)

- Signature audit against `src/utils.py` caught `check_memory_budget` parameter names (`soft_gib`/`hard_gib`, not `soft_rss_gib`/`hard_rss_gib`); patched at `scripts/task_C.py:638` before final verification.
- `OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -m py_compile scripts/task_C.py` → **PASS (exit 0)**.
- `OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -m scripts.task_C --help` → **PASS (exit 0)**, all flags displayed, all `src.*` imports verified.
- `wc -l scripts/task_C.py` → **`1472`**.
- Zero training/CV executed; zero writes to `results/`, `data/`, or `artifacts/`.
