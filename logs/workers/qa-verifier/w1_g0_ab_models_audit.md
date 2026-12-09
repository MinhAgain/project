# Independent QA Audit — `W1-QA-G0-AND-MODELS` (G0, G1-code, G4-models-code)

- **Task ID:** `W1-QA-G0-AND-MODELS` | **Role:** `qa-verifier` (independent verifier)
- **Resource class:** `LIGHT` (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`, `MPLBACKEND=Agg`; tiny synthetic data only while `data-eng` holds the exclusive `HEAVY` lock)
- **Workspace:** `<REPO_ROOT>`
- **Artifacts authored by this task:** `tests/test_models.py` (532 lines), `logs/workers/qa-verifier/w1_g0_ab_models_audit.md`

---

## 1. Gate Recommendations Summary

| Scope | Recommended Verdict | Blocking Defects | Note |
|---|---|---|---|
| **G0** (Env, data inventory, safe workspace) | **PASS** | 0 (`CRITICAL`/`HIGH`/`MEDIUM`) | Local `.git` initialized with safe `.gitignore` (no commit yet). Coordinator signs off in `PROGRESS.md`. |
| **G1-code** (Verbatim contract + A/B code + `utils`/`evaluation` + unit tests) | **PASS** | 0 (`CRITICAL`/`HIGH`/`MEDIUM`) | Full **G1** awaits `W1-PREP-AND-FULL-AB` full 4-fold CV reproduction (`A00/A09/B00/B01/B03a/B05`). |
| **G4-models-code** (`src/models.py` audit + independent unit tests) | **PASS** | 0 (`CRITICAL`/`HIGH`/`MEDIUM`) | Full **G4** awaits Task D full 4-fold CV runs (`D00–D03`). |

---

## 2. Independent G0 Verification Evidence

### 2.1. Verbatim Shared Contract Files (`DEC-003`)
Compared `src/config.py` and `src/common.py` byte-for-byte against `PROJECT_CONTRACT.md` §3 (`lines 67–79` and `lines 84–190`):
- `src/config.py`: **`464 / 464` bytes — exact match (`0` byte diff)**.
- `src/common.py`: **`4,054 / 4,054` bytes — exact match (`0` byte diff)**.

### 2.2. Raw Data Symlinks & Exact Byte Sizes (vs `wave0_data_env_audit.json`)
All 6 files under `data/raw/` are valid relative symlinks (`../../ashrae-energy-prediction (2)/<file>.csv`) resolving cleanly with exact byte-size match (original mtimes untouched: `Oct 10 2019`):

| Symlink (`data/raw/`) | Expected Bytes (`#6`) | Actual Bytes | Match |
|---|---:|---:|:---:|
| `building_metadata.csv` | 45,527 | 45,527 | PASS |
| `weather_train.csv` | 7,450,075 | 7,450,075 | PASS |
| `weather_test.csv` | 14,787,908 | 14,787,908 | PASS |
| `train.csv` | 678,616,640 | 678,616,640 | PASS |
| `test.csv` | 1,462,461,085 | 1,462,461,085 | PASS |
| `sample_submission.csv` | 447,562,511 | 447,562,511 | PASS |

### 2.3. Originals & Read-Only Historical Copies (`results/historical/`)
- Original source mtimes untouched: `task_A/src/data.py` (`19,977 B`, `Dec 8 19:02`), `task_B/src/cleaning.py` (`29,184 B`, `Dec 8 22:33`).
- All 4 historical reference copies verified `mode=0o444` (read-only) and byte-identical to originals:
  - `results/historical/ablation_A_historical.csv` == `task_A/results/ablation_A.csv` (`0o444`, PASS)
  - `results/historical/ablation_B_historical.csv` == `task_B/results/ablation_B.csv` (`0o444`, PASS)
  - `results/historical/task_A_historical.md` == `task_A/reports/task_A.md` (`0o444`, PASS)
  - `results/historical/task_B_historical.md` == `task_B/reports/task_B.md` (`0o444`, PASS)

### 2.4. Git Status & `.gitignore` Safety (`git check-ignore`)
- `git rev-parse --is-inside-work-tree` → `true` (uncommitted initial workspace; **zero** raw/venv/cache/submission/model files exposed in `git status --short`).
- `git check-ignore -q` → **11 / 11 IGNORED**:
  `ashrae-energy-prediction (2)/`, `data/raw/`, `data/cache/`, `.venv/`, `artifacts/models/`, `outputs/submission.csv`, `catboost_info/`, `foo.zip`, `foo.parquet`, `.env`, `kaggle.json`.

### 2.5. Root Docs, Configs & Smoke Cache Inventory
Verified present and non-empty: `.gitignore` (`1,531 B`), `AGENTS.md` (`11,935 B`), `DECISIONS.md` (`16,807 B`), `MASTER_PLAN.md` (`19,178 B`), `PROGRESS.md` (`7,282 B`), `README.md` (`13,986 B`), `requirements.txt` (`988 B`), `requirements-lock.txt` (`1,522 B`), `configs/{smoke,standard,full}.yaml`, and `data/cache/smoke/` (`weather_{raw,prepared}.parquet`, `building_{raw,prepared}.parquet`, `train_base_a09_m{0..3}.parquet`, `test_subset.parquet`, `manifest.json`, `selected_buildings.json`).

---

## 3. Automated Pytest Execution Evidence (0 Failed, 0 Skipped)

1. **Task A/B & Shared Contract Suite:**
   ```bash
   OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 MPLBACKEND=Agg \
     .venv/bin/python -m pytest tests/test_data.py tests/test_cleaning.py -q -p no:cacheprovider
   ```
   - **Exit code:** `0`
   - **Result:** **`52 passed, 0 failed, 0 skipped` in `3.80s`** (`tests/test_data.py`: 28 cases; `tests/test_cleaning.py`: 24 cases).

2. **Task D Models & OOF Blending Suite (`tests/test_models.py` — 11 test functions / 14 parametrized cases):**
   ```bash
   OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 MPLBACKEND=Agg \
     .venv/bin/python -m pytest tests/test_models.py -q -p no:cacheprovider
   ```
   - **Exit code:** `0`
   - **Result:** **`14 passed, 0 failed, 0 skipped` in `3.90s`**.
   - **Coverage verified:** 0-arg constructors & `Ridge is RidgeModel` alias & `MODEL_REGISTRY` & thread-cap defaults (`6`); fit/predict log-scale shape, caller immutability, column reorder parity, column mismatch `ValueError`, empty predict, unfitted `RuntimeError` (all 4 model classes); early stopping flags/best iterations & mismatched `(X_val, None)` errors & LGBM/CatBoost `feature_importance`; `RidgeModel` monkeypatched anti-densification guard (forbidding `.toarray()`/`.todense()`), float32 `csr_matrix`, all-NaN/constant numeric cols, 0-numeric/0-categorical cols, unseen/negative/NaN categoricals, chunked vs unchunked parity, no silent Hampel (`DEC-013`); `CatBoostModel` zero `catboost_info/` files written in `tmp_path` cwd & non-negative integer sentinels; `assert_finite_predictions` rejects `NaN`/`+inf`/`-inf` with `ValueError`; atomic save/load round-trip parity (`max_abs_diff <= 1e-6`, zero `.tmp.*`/`.bak.*` leftovers) for LGBM, CatBoost `.cbm`, Ridge, EnsembleModel dir/overwrite/`.tar`/`skip_zero_weight=True`; `validate_weights` constraints; `optimize_blend_weights` simplex optimality (`<=` best single), determinism & mask isolation (`+1e9` on masked-out rows → `0.0` diff); `cross_fitted_blend_weights` adversarial `+1e9` target perturbation on every fold `k ∈ {0,1,2,3}` → **bitwise `0.0` diff** on fold `k` weights & predictions; `DEC-018` `for_meter()` routing & verbatim `common.run_cv` 4-meter compatibility.

---

## 4. Independent Code Audit (`src/{data,cleaning,utils,evaluation,models}.py`)

- **Verified fixes from Wave 0 audit (`#7`):**
  - `src/data.py`: `_canonicalize_timestamp_ns` handles tz-aware & `s/ms/us/ns` units; `estimate_site_offsets` guards empty input & all-NaN `air_temperature`; `_interpolate_circular_degrees` & linear interpolation coerce to `float64` safely; `_impute_building_metadata` filters to `active_cols` (avoiding the `sklearn 1.5.2` `IterativeImputer(keep_empty_features=True)` mean-collapse bug while protecting all-NaN subset cols and keeping bit-exact parity with `task_A/src/data.py`).
  - `src/cleaning.py`: `rule_site_zero_outage` uses `int32` (`z`) / `int64` sums (no `int8` overflow on `>127`-building sites) and guards `0 <= s_min and s_max < 256` & `0 <= m_min and m_max < 16` before `uint64` bit-packing; `rule_site0_error` uses epoch seconds via `_timestamps_to_epoch_seconds`.
  - `src/utils.py`: `get_peak_ram_gib()` properly divides `ru_maxrss` by `1024**3` on `darwin` (bytes) vs `1024**2` on Linux (KiB); zero Windows `ctypes.windll`; `HeavyJobLock` uses atomic `O_CREAT | O_EXCL`, safely detects & removes only stale same-host dead PIDs with token check on release, never kills user processes; `_sanitize_for_json` maps `NaN`/`Inf` to JSON `null`.
  - `src/evaluation.py`: `_fit_and_transform_fold` calls explicit `fit_transform_train` → `freeze_for_inference` → single `transform_inference(va_df)`; `_validate_predictions` raises `ValueError` on `NaN`/`Inf` (never zero-fills); `run_cv_extended` asserts disjoint full coverage (`covered_m == 1`), releases memory per `(meter, fold)`, uses atomic `.npy`/`.json`/Parquet temp-file replacement; `evaluate_decision` implements strict `DEC-004` (`delta < 0` and `>=3/4` meters `<= 0.0`) + separate `significant_0005` flag; `upsert_ablation_row` enforces exact 7-column contract schema.
  - `src/models.py`: Zero `.toarray()` / `.todense()` calls, zero silent zero-filling, zero Hampel inside `RidgeModel`, `allow_writing_files=False` by default in `CatBoostModel`, chunked residual Gram optimization avoiding large `E^T E` allocations, atomic writes with `fsync` + `os.replace` (and backup rollback on Ensemble directory overwrite, `tarfile.extractall(..., filter="data")` safe extraction).

### Defects & Observations (0 CRITICAL / 0 HIGH / 0 MEDIUM)

| Severity | Location | Finding | Repro / Expected |
|---|---|---|---|
| **LOW** | `src/data.py:9` | Stale docstring note says `keep_empty_features=True`, whereas L336–352 rightly uses `active_cols` filtering (`keep_empty_features=False`) due to the `sklearn 1.5.2` bug. | Read `src/data.py:9` vs `L330–352`. Update docstring note on next maintenance touch. |
| **LOW** | `src/evaluation.py:768` | `run_temporal_eval(..., verbose=True)` formats `f"{by_meter[str(meter)]:.6f}"` without checking `is None`. | Call `run_temporal_eval` on a synthetic subset where all `meter=0` validation rows are `< 2016-05-21` (`by_meter["0"] is None`) with `verbose=True` → `TypeError`. Expected: print `"null"` like L477. (Cannot trigger on `T10–12`.) |
| **INFO** | Root `catboost_info/`, `task_{A,B}/src/__pycache__/` | Pre-existing `catboost_info/` (Dec 8 23:55 env check) and `__pycache__/` (Dec 9 00:12 parity import). Source files untouched. | All ignored by `.gitignore`; ensure excluded from `G11` review ZIP. |
| **INFO** | `src/models.py:954` | `LGBMModel` uses `high_sentinel=False` (`max_v + 1`) vs `CatBoostModel` `high_sentinel=True` (`INT32_MAX`). | Intentional memory trade-off to avoid LightGBM categorical histogram bloat; safe with `FeatureBuilder`'s non-negative categorical encoding. |
