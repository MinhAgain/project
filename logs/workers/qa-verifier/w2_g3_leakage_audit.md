# Independent Leakage Verification Audit — Gate G3 (`W2-QA-VERIFY-G3`)

- **Task ID:** `W2-QA-VERIFY-G3` | **Role:** `qa-verifier` (independent from `feature-eng`)
- **Target module:** `src/features.py` (1,993 lines, unmodified by verifier)
- **Resource class:** `LIGHT` (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `VECLIB_MAXIMUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`, `MPLBACKEND=Agg`; synthetic data only while `data-eng` holds `logs/.heavy_job.lock`)
- **Test files executed (unmodified, zero assertions weakened/skipped):** `tests/test_features.py` (11 cases), `tests/test_leakage.py` (16 parametrized cases)

---

## 1. Independent Gate Verdict

| Gate / Scope | Verdict | Blocking Defects (`CRITICAL`/`HIGH`/`MEDIUM`) | Notes |
|---|---|---:|---|
| **G3 — Independent Leakage Verification** | **PASS** | **0** | All 27 pytest cases pass (0 failed, 0 skipped), AST check proves 0 `meter_reading` accesses outside `fit()`, bitwise `0.0` diff verified across inner LOMO, single-month fallback, single-timestamp degenerate, outer validation, rolling causality, site isolation, and `common.run_cv` ↔ `run_cv_extended` parity. |
| **G2-code — Feature functionality & schema** | **PASS** | **0** | Full **G2** awaits `scripts/task_C.py` full 4-fold CV ablation (`C00–C07`). |

---

## 2. Automated Verification Commands & Exact Evidence

### 2.1. Pytest (`tests/test_features.py` + `tests/test_leakage.py`)
```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 MPLBACKEND=Agg \
  .venv/bin/python -m pytest tests/test_features.py tests/test_leakage.py -q -p no:cacheprovider
```
- **Exit code:** `0`
- **Result:** **`27 passed, 0 failed, 0 skipped` in `4.37s`**
  - `tests/test_features.py`: **11 / 11 passed** (signature/defaults, Magnus-Tetens RH & Steadman BoM apparent temp & HDD/CDD at `18.3`/`20.0 °C` & wind sin/cos, exact trailing 24h/72h rolling & unsorted/custom-index order restoration, all-NaN site safety & chunk-vs-batch join invariance, 0-arg `FeatureBuilder()` & immutability, `C00` exact 7-col `BasicFeatures` parity, `C01–C07` toggles incl. canonical 4 Task A `*_missing` flags per `DEC-020` & zero holidays per `DEC-019` & all 7 finite `te_*` cols, smoothing shrinkage ordering, unseen/negative/NaN category fallback to non-negative integer codes, invalid mode rejection & `allow_auto_train_match=False`, `get_schema()` determinism & `joblib` save/reload parity).
  - `tests/test_leakage.py`: **16 / 16 passed** (outer val `+1e9`/random/dropped target → **bitwise `0.0` diff** & invariant inference maps; inner LOMO perturbation `1e9` constant & alternating `0/1e12` across 5 held-out months `[2,4,7,10,12]` → **bitwise `0.0` diff** with other months verified responsive; two-step `fit(tr) -> transform(tr)` auto LOMO → `0.0` diff; single-month fallback first & last day `1e9` → `0.0` diff; single-month building fallback → `0.0` diff; mode-detection invariance on equal-length 50/50 split / target present / target omitted / 2017 same-month test; verbatim `common.run_cv` 16-fold spy `["train_oof", "inference", "inference"]` on cleaned outer train only; `freeze_for_inference()` + `pickle`/`joblib` reload of unfrozen builder stripping inner maps & forcing `inference` even on exact train keys; weather rolling future `+999.0` perturbation → `0.0` diff at `t <= cutoff`; interleaved site-boundary isolation → `0.0` diff; forbidden column & behavioral `t-1` target lag checks; outer CV fold disjointness & cleaning isolation).

### 2.2. Integration Parity & Serialization Strip Check
Executed independent 4-meter, 12-month synthetic parity probe (`TinyLinearProbe` sensitive to `te_bldg_mean`, `te_bldg_hour_mean`, `te_bldg_std`, `te_bldg_log_count`, `air_temp_roll_mean_24h`):
- **`src.common.run_cv` (auto BLAKE2b digest path) vs `src.evaluation.run_cv_extended` (`fit_transform_train` → `freeze_for_inference` → single `transform_inference`):**
  - `max_oof_diff = 0.0` (`0.000e+00`)
  - `rmsle`: `0.780840565380` vs `0.780840565380` (`diff = 0.000e+00`)
  - `rmsle_all_rows`: `1.179745275826` vs `1.179745275826` (`diff = 0.000e+00`)
  - `rmsle_meter0..3`: all `diff = 0.000e+00` (`M0=1.071098030362`, `M1=0.675254103714`, `M2=0.674116557170`, `M3=0.675169549841`).
- **Degenerate single-timestamp DataFrame (`< 2` unique timestamps):** `1e9` perturbation → `single_ts max diff = 0.0` (single held-out block maps to empty mask → neutral `0.0` prior).
- **`__getstate__()` dictionary inspection:** confirmed **0 / 6** transient keys present (`_inner_oof_maps_`, `_inner_block_strategy_`, `_inner_block_keys_`, `_inner_block_edges_ns_`, `_fit_key_digest_`, `_fit_n_rows_`).
- **`EXPERIMENT_CONFIGS` verified column counts:**
  - `C00`: `7` cols (`['building_id', 'primary_use_code']`)
  - `C01`: `22` cols (`['building_id', 'site_id', 'primary_use_code']`, incl. 4 canonical `*_missing` flags)
  - `C02`: `19` cols | `C03`: `14` cols | `C04`: `18` cols | `C05`: `15` cols | `C06`: `14` cols | `C07`: `67` cols.

---

## 3. Static, AST & Line-Level Code Review Checklist

| Requirement | Status | Line-Level Evidence (`src/features.py`) |
|---|---|---|
| **Zero `meter_reading` access outside `fit()`** | **PASS** | Python AST scan over all `ast.Constant`/`ast.Name`/`ast.Attribute` nodes across 1,993 lines found executable references **ONLY** in `FeatureBuilder.fit` (`L1511`, `L1513`, `L1515`). Docstring mentions only at `L1`, `L693`, `L1613`. Zero references in `transform`, `_transform_resolved`, `transform_inference`, `_compute_key_digest`, `_compute_stat_map`, `_lookup_stat_map`, `add_weather_features`. |
| **Explicit `block_ids != b` cross-fitting (no `total - block` subtraction)** | **PASS** | `FeatureBuilder.fit` (`L1567–1583`) loops `for b in range(n_blocks): mask = (block_ids != b) & valid_y` and invokes `_compute_stat_map(..., mask, ...)`. `_compute_stat_map` (`L784–966`) slices `y_sub = y_log[mask]` strictly and computes **two-pass centered variance** `(y_sub - raw_mean) ** 2` for both `site_var` (`L828–844`) and `b_var` (`L894–911`) in `float64` (zero `sum_sq - block_sum_sq`). |
| **Single-month & single-timestamp fallback** | **PASS** | `_fit_inner_block_partition` (`L1427–1461`): `lomo_ym` by `year*12+(month-1)` when `>=2` distinct `(year, month)` blocks; deterministic contiguous `time_blocks` (`min(4, len(uniq_ts))`) when 1 month with `>=2` unique timestamps; `single_ts` (neutral `0.0` prior via empty `mask`) when `<2` unique timestamps. |
| **Never infer mode from target column; safe BLAKE2b digest** | **PASS** | `_compute_key_digest` (`L692–749`) computes chunked 32-byte `hashlib.blake2b` strictly over `(n_rows, has_meter, building_id, meter, ts_sec)` (with `NaT` `ValueError` guard at `L740`). `transform(..., mode="auto")` (`L1651–1663`) checks `not is_frozen_`, `allow_auto_train_match`, `len(df) == _fit_n_rows_`, and `hmac.compare_digest`. Invalid `mode` raises `ValueError` (`L1630`). `mode="train_oof"` when frozen or unmatched raises `ValueError` (`L1638–1649`). |
| **Serialization & freeze hardening** | **PASS** | `freeze_for_inference()` (`L1593–1606`), `__getstate__()` (`L1951–1965`), and `__setstate__()` (`L1967–1976`) strip all 6 transient inner-OOF/block/digest attributes and set `is_frozen_ = True`, `last_transform_mode_ = None`. |
| **Trailing per-site rolling weather (immutable, order-preserving)** | **PASS** | `add_weather_features` (`L1161–1231`) stably sorts by `(site_id, timestamp, original_pos)`, loops strictly per site slice (skipping `NaN` `site_id` `< 0`), uses `center=False` on all 24h/72h rolling windows (`L1187`, `L1199`, `L1206`, `L1211`) and strictly positive backward shifts (`shift(1)`, `shift(24)` at `L1196–1197`), restores exact input order via `orig_idx`, casts finite-or-NaN `float32` (no `inf`). |
| **`DEC-019` (no country holidays) & `DEC-020` (4 missing flags) & `C00` parity** | **PASS** | `OPERATING_SCHEDULE_COLS` (`L149–158`, `L1850–1873`) contains 8 verifiable schedule indicators and **0** holiday columns. `EXPANDED_META_COLS` (`L95–108`) expands `*WEATHER_MISSING_FLAG_COLS` (incl. `precip_depth_1_hr_missing`). `C00` produces exact 7 `BasicFeatures` columns. |
| **Epoch-hour weekday arithmetic** | **PASS** | `dow_i32 = (((epoch_hour // 24) + 3) % 7)` (`L1547`) maps 1970-01-01 (Thu) → `3` and 2016-01-01 (Fri) → `4`, matching pandas `.dt.dayofweek` (Mon=0..Sun=6). |

---

## 4. Non-Blocking Observations (`0 CRITICAL / 0 HIGH / 0 MEDIUM / 0 LOW`)

- **`INFO` (`src/features.py:892`):** `te_bldg_log_count = np.log1p(b_cnt)` uses unnormalized raw inner-block observation count (`8/9` in 4-fold CV LOMO and `11/12` in full-2016 LOMO vs `9/9` / `12/12` at inference — small constant shift of `~+0.118` in CV and `~+0.087` in full train). Zero leakage; keep in mind when interpreting `C06` ablation / feature importance.
- **`INFO` (`src/features.py:1187–1214`):** `add_weather_features` uses integer row-count rolling (`window=24`/`72`, `shift(1)`/`24`), which is exact on Task A's continuous hourly grid (`26,304h/site`, `build_grid=True`). Downstream scripts must always call `prepare_weather` (with `build_grid=True`) before `add_weather_features` (matching contract §7).
- **`INFO` (`DEC-017` reminder):** Although `add_weather_features` rolling is strictly trailing, `prepare_weather` interpolates missing weather covariates bidirectionally across 2016–2018 under the Kaggle transductive covariate assumption — never label predictions as online causal real-time forecasting.
