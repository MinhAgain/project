# Wave 1 Data Core Integration (`W1-DATA-CORE`)

- **Task ID**: `W1-DATA-CORE` | **Role**: `data-eng` | **Gate**: `G0/G1` | **Resource class**: `LIGHT`
- **Dependencies**: `W0-ENV` (`#11`), `W0-AB-AUDIT` (`#5`), `W0-QA` (`#7`)
- **Constraint check**: Zero edits to `tests/`, `task_A/`, `task_B/`, `ashrae-energy-prediction (2)/`, `results/historical/`, `src/features.py`, `src/models.py`, or root `.md` docs. No full 20M-row training launched.

---

## 1. Files Created

| File | Lines | Purpose |
|---|---:|---|
| `src/__init__.py` | 1 | Package docstring |
| `src/config.py` | 13 | **100% verbatim** copy of `PROJECT_CONTRACT.md` L67–79 (`464` B, 0 byte diff) |
| `src/common.py` | 107 | **100% verbatim** copy of `PROJECT_CONTRACT.md` L84–190 (`4,054` B, 0 byte diff) |
| `src/data.py` | 623 | Port of `task_A/src/data.py` with surgical safety/portability guards (100% bit-exact parity) |
| `src/cleaning.py` | 687 | Port of `task_B/src/cleaning.py` with surgical safety/portability guards (exact `B05 = B01 + B03a`) |
| `src/utils.py` | 753 | Config loader, `psutil`/`ru_maxrss` RAM telemetry (macOS bytes vs Linux KiB), atomic I/O (`.tmp.<pid>.<tok>` + `os.replace`), `HeavyJobLock` PID lock (`logs/.heavy_job.lock`), SHA-256 fingerprinting, thread caps, memory budget checker, Master Prompt §11 `write_manifest` (`null`, never `0`), protected-path guard |
| `src/evaluation.py` | 900 | `compute_cv_metrics`, low-RAM checkpointable `run_cv_extended` (single val transform, explicit `fit_transform_train`/`freeze_for_inference`/`transform_inference` API + contract fallback, non-finite `ValueError`), `run_temporal_eval`, strict `evaluate_decision` (`DEC-004` + `significant_0005`), atomic 7-col `upsert_ablation_row` + companion `*_details.csv` |
| `configs/smoke.yaml` | 80 | Deterministic 4-site subset (`[0, 2, 8, 13]`, 8 bldgs/site = 32 bldgs, full 2016 hours, `test_subset` Jan–Feb 2017, 30 trees, 2 Optuna trials) |
| `configs/standard.yaml` | 74 | Deterministic stratified ~20% bldgs across all 16 sites (`>=6` bldgs/site where available, full 2016 hours, 500 trees, 12 Optuna trials) |
| `configs/full.yaml` | 71 | Full ASHRAE dataset (`20,216,100` train / `41,697,600` test, `snappy` Parquet, 6 default / 8 max threads, 6.5/9.5 GiB RSS, 1M chunk size, 2500 LGBM / 2000 CB, 20 Optuna trials) |
| `scripts/__init__.py` | 1 | Scripts package docstring |
| `scripts/prepare.py` | 610 | Streaming chunked Parquet builder (`weather/building` raw & A09 prepared, per-meter `train_base_a09_m{0..3}.parquet`, smoke `test_subset.parquet`) with SHA-256 fingerprint cache invalidation/resume |
| `scripts/task_A.py` | 522 | Controlled Task A reproduction (`A00..A09`, `AFeatures`, lazy per-meter loading, profile-scoped CSV outputs so smoke/standard never overwrite full `results/ablation_A.csv`, manifests, checkpoints) |
| `scripts/task_B.py` | 427 | Controlled Task B reproduction (`B00..B05b`, `BasicFeatures`, regenerates full 17-col historical `ablation_B_details.csv` schema + fold/provenance cols + explicit `B00_vs_C00` tagging) |

---

## 2. Surgical Fixes & Critical Upstream Bug Caught (`src/data.py` & `src/cleaning.py`)

### `src/data.py`
- Canonicalized `timestamp` to tz-naive `datetime64[ns]` (`_canonicalize_timestamp_ns`) and `pd.date_range(...).as_unit("ns")`.
- Added empty-DataFrame and all-NaN `air_temperature` guard in `estimate_site_offsets` (defaults `offset_hours=0` with `UserWarning` instead of crashing `idxmax()`).
- Added optional keyword-only `flag_cols` parameter to `prepare_weather` (defaults to `None`, preserving `>= 0.05` threshold parity).
- Cast weather value columns to `float64` (`na_value=np.nan`) before interpolation to handle `object` / nullable dtypes cleanly.
- Updated `plot_temperature_alignment` to use headless `FigureCanvasAgg` (without mutating global pyplot backend) and `.reindex(columns=np.arange(24))`.
- **Important catch — `scikit-learn 1.5.2` `IterativeImputer(keep_empty_features=True)` bug + `KNNImputer` stride tie-breaking**:
  - Initially passing `keep_empty_features=True` caused `IterativeImputer` in `scikit-learn 1.5.2` to **silently collapse to mean imputation** (`year_built=1968.0`, max diff `1.745` scaled across 755 `year_built` & 882 `floor_count` rows) even when ZERO columns were all-NaN!
  - Creating an intermediate C-contiguous `np.full` buffer flipped `KNNImputer` memory strides (`(8, 11592)` F-order → `(152, 8)` C-order), changing `argpartition` tie-breaking across 7 identical-distance `Parking` buildings (`sqft=387,638`, `d=1.4954116129`) on 5 rows (`building_id` `982, 1063, 1108, 1125, 1205`).
  - **Fix**: Filter to `active_cols` (columns with `>=1` non-NaN value) *before* `StandardScaler` and `IterativeImputer`/`KNNImputer`, keeping `keep_empty_features=False` and passing `scaled_active` directly into `np.hstack([scaled_active, use_dummies.to_numpy()])`. This eliminates all-NaN column-shift corruption on synthetic subsets **and** yields **100% bit-exact parity (`0` diff)** with `task_A/src/data.py` across all 4 strategies × 2 flag modes (8/8).

### `src/cleaning.py`
- Guarded `_timestamps_to_epoch_seconds` against timezone-aware `DatetimeTZDtype` and `NaT` (raises `ValueError`); supports `s`/`ms`/`us`/`ns` and strings consistently (shared by `rule_site0_error`).
- Changed `rule_site_zero_outage` indicator column from `int8` to `int32` and divided using `int64` counts (`agg_nz / agg_nb`), preventing `int8` overflow on sites with `>127` buildings.
- Added `sids.min() >= 0` and `meters.min() >= 0` guards before `uint64` composite bit-packing, cleanly falling back to `pd.MultiIndex.isin`.

---

## 3. Verification Results (Author Self-Checks)

*(Note: official independent Gate G1 sign-off belongs to `qa-verifier`.)*

| Check | Command / Scope | Result |
|---|---|---|
| Bytecode compilation | `.venv/bin/python -m py_compile` on all 11 created `.py` files | **PASS** (11/11) |
| CLI `--help` | `prepare`, `task_A`, `task_B` | **PASS** |
| Verbatim contract diff | `src/config.py` vs `PROJECT_CONTRACT.md` L67–79; `src/common.py` vs L84–190 | **PASS** (0 byte diff) |
| Real weather parity | `src.data.prepare_weather` & `estimate_site_offsets` vs `task_A/src/data.py` (`420,864 × 13`) | **PASS** (bit-exact, 0 diff, input immutable) |
| Real building parity | `src.data.prepare_building` vs `task_A/src/data.py` (`4 strategies × 2 flag modes = 8/8`) | **PASS** (bit-exact, 0 diff, input immutable) |
| Data edge guards | Empty DF, all-NaN `air_temperature`, all-NaN `floor_count`/both (`knn` & `iterative`), `datetime64[us]`, `flag_cols`, Agg plot | **PASS** |
| Cleaning synthetic + parity | `src.cleaning.run_synthetic_tests()` (5/5) + 280-bldg site parity + negative `site_id` fallback + `s/ms/us/ns` parity + `NaT`/tz-aware `ValueError` | **PASS** |
| Utils & `run_cv_extended` parity | Live `HeavyJobLock` block, stale dead-PID cleanup, protected-path `PermissionError`, manifest §11 fields & `null`-not-`0`, bit-exact `np.array_equal` OOF & `<1e-12` score parity vs verbatim `common.run_cv`, checkpoint resume hit + fingerprint invalidation rerun, `run_temporal_eval`, `NaN` pred `ValueError`, `evaluate_decision`, 7-col `upsert_ablation_row` | **PASS** |
| Synthetic pytest suite (author pre-check) | `.venv/bin/python -m pytest -p no:cacheprovider tests/test_data.py tests/test_cleaning.py -q` | **PASS** (`52 passed in 2.67s`, 0 skipped) |

---

## 4. `scripts.prepare --profile smoke` Output & Auto-Invalidation Test

- **Auto-invalidation verified live**: Initial build (`8b19bb1a12a7`, `45.52s`, `0.7618 GiB` peak RSS) was automatically detected as stale and rebuilt **without `--force`** after fixing `src/data.py` → new fingerprint **`ea38adbac1380664bff2a703c09c605d891c58494f93745d75db55ba643f5c94`** (`44.32s`, peak RSS **`0.8199 GiB`**, cache size **`0.0116 GiB` / ~11.9 MiB**).
- **Cache HIT verified**: Immediate rerun skipped rebuild cleanly in `<1s` (`Cache HIT (fingerprint=ea38adbac138)`).
- **Selected buildings**: **`32`** intact buildings across sites **`[0, 2, 8, 13]`** (all 8,784 hours of 2016 preserved, zero random row sampling).
  - Buildings per `(site_id, meter)`: Site 0 (`M0: 8, M1: 8`), Site 2 (`M0: 8, M1: 8, M3: 8`), Site 8 (`M0: 8`), Site 13 (`M0: 8, M1: 8, M2: 8`) — every meter `0..3` has **`>= 8`** buildings inside at least one site (`>= 5` required by B03a).
- **Train rows cached (`train_base_a09_m{0..3}.parquet`)**: **`608,203`** total
  - `M0`: `270,590` (`2,039,605` B) | `M1`: `197,186` (`1,388,772` B) | `M2`: `70,230` (`556,826` B) | `M3`: `70,197` (`378,962` B)
- **Test subset cached (`test_subset.parquet`, `2017-01-01` → `2017-02-28 23:00`)**: **`101,952`** total (`668,299` B)
  - `M0`: `45,312` | `M1`: `33,984` | `M2`: `11,328` | `M3`: `11,328`
- **Weather / building caches**: `weather_raw.parquet` (`417,016` rows), `weather_prepared.parquet` (`420,864` rows, 4 `*_missing` flags), `building_raw.parquet` (`1,449` rows), `building_prepared.parquet` (`1,449` rows; spot-checked `year_built[105:108] == [1963.0, 1959.0, 2005.0]`).
- **B05 diagnostic on smoke**: `M0` drops **`23,745 / 270,590` (`8.78%`)** — both `B01` (`23,745`) and `B03a` (`23,692`) actively trigger; `M1/M2/M3` drop `0` rows on this 32-building slice.

---

## 5. Readiness for Downstream Waves

- Ready for `qa-verifier` independent Gate G1 check on `src/{config,common,data,cleaning,utils,evaluation}.py` and `tests/test_{data,cleaning}.py`.
- `src/evaluation.py` and `src/utils.py` are now available for `feature-eng` (`scripts/task_C.py`) and `ml-eng` (`scripts/task_D.py`, `src/pipeline.py`, `scripts/{train,evaluate,predict}.py`).
- Ready for `prepare --profile full` (HEAVY lock) and controlled Phase 01 A/B reproduction + `C00` full baseline once scheduled by `@coordinator`.
