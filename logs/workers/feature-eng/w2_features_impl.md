# W2-FEATURES-IMPL — `src/features.py` Implementation Summary

- **Task ID:** `W2-FEATURES-IMPL` (`#19`)
- **Role:** `feature-eng` | **Resource class:** `LIGHT` (`2` threads) | **Gate:** `G2`/`G3`
- **Specs followed:** Locked Task C spec (`#16`), `PROJECT_CONTRACT.md` §5 (L247–263), `DECISIONS.md` (`DEC-007`, `DEC-017`, `DEC-019`, `DEC-020`)
- **Deliverables written:**
  - `src/features.py` (`1,993` lines, LF endings, `79,136` bytes — compiled cleanly)
  - `logs/workers/feature-eng/w2_features_impl.md` (this file)

---

## 1. Public API & Constants

- `add_weather_features(weather_prepared, *, base_temp_c=18.3, include_physical=True, include_rolling=True) -> pd.DataFrame`
- `FeatureBuilder` (0-arg default constructor; all 6 groups default `True`, to be frozen to accepted groups after full CV ablation):
  - Kwargs: `use_expanded_meta`, `use_calendar`, `use_physical_weather`, `use_rolling_weather`, `use_operating_schedule`, `use_target_stats`, `smoothing_m=10.0`, `smoothing_m_hour=20.0`, `smoothing_m_dow=20.0`, `smoothing_m_how=30.0`, `smoothing_m_site=10.0`, `base_temp_c=18.3`, `allow_auto_train_match=True`.
  - Methods: `fit`, `fit_transform_train`, `freeze_for_inference`, `transform_inference`, `transform(df, mode="auto")`, `get_schema()`, `from_experiment(exp_id, **overrides)`.
  - Attributes: `categorical_cols`, `feature_names_`, `last_transform_mode_`, `is_frozen_`, `inference_maps_`, `_unknown_bldg_code_`, `_unknown_site_code_`, `_unknown_use_code_` (`16`).
- `EXPERIMENT_CONFIGS` (module-level and `FeatureBuilder.EXPERIMENT_CONFIGS`): `C00`..`C07`.

---

## 2. Feature Counts per Experiment Config (`C00`–`C07`)

| Exp ID | Active Groups | Added Cols | Total Cols | `categorical_cols` |
|---|---|---:|---:|---|
| `C00` | Base only (matches `common.BasicFeatures` exact names & order) | 7 | **7** | `["building_id", "primary_use_code"]` |
| `C01` | Base + `use_expanded_meta` (incl. 4 canonical Task A `*_missing` flags, `DEC-020`) | +15 | **22** | `["building_id", "site_id", "primary_use_code"]` |
| `C02` | Base + `use_calendar` (`month`, `dayofyear`, `is_weekend`, `hour_of_week`, 8 cyclic sin/cos) | +12 | **19** | `["building_id", "primary_use_code"]` |
| `C03` | Base + `use_physical_weather` (7 physical cols; computed row-wise if absent) | +7 | **14** | `["building_id", "primary_use_code"]` |
| `C04` | Base + `use_rolling_weather` (11 trailing rolling cols; raises `ValueError` if absent) | +11 | **18** | `["building_id", "primary_use_code"]` |
| `C05` | Base + `use_operating_schedule` (8 verifiable schedule flags; zero country holidays, `DEC-019`) | +8 | **15** | `["building_id", "primary_use_code"]` |
| `C06` | Base + `use_target_stats` (7 empirical-Bayes `log1p` target-stat cols) | +7 | **14** | `["building_id", "primary_use_code"]` |
| `C07` | Base + all 6 groups enabled (initial `FeatureBuilder()` default) | +60 | **67** | `["building_id", "site_id", "primary_use_code"]` |

**Group column breakdown:**
- **Base (`7`):** `building_id` (`int16`), `primary_use_code` (`int8`), `square_feet` (`float32`), `air_temperature` (`float32`), `dew_temperature` (`float32`), `hour` (`int8`), `dayofweek` (`int8`).
- **`C01` (`+15`):** `site_id` (`int8`), `log_square_feet`, `year_built`, `building_age` (`2016.0 - year_built`), `floor_count`, `sqft_per_floor` (`NaN` when `floor_count <= 0`), `cloud_coverage`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_speed`, `wind_direction` (`float32`), plus `cloud_coverage_missing`, `precip_depth_1_hr_missing`, `sea_level_pressure_missing`, `wind_direction_missing` (`int8`).
- **`C02` (`+12`):** `month` (`int8`), `dayofyear` (`int16`), `is_weekend` (`int8`), `hour_of_week` (`int16`, `0..167`), `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`, `month_sin`, `month_cos` (`float32`, via precomputed L1-cache LUTs handling leap `366` and non-leap `365` years).
- **`C03` (`+7`, `float32`):** `relative_humidity` (Magnus-Tetens `a=17.625, b=243.04`, clamped `[0, 100]`, exact `100.0` at `T == Td`), `apparent_temperature` (Steadman 1994 BoM `°C`, `17.27 / 237.7`), `dew_point_depression`, `hdd_hourly`, `cdd_hourly` (`base_temp_c=18.3`), `wind_dir_sin`, `wind_dir_cos`.
- **`C04` (`+11`, `float32`):** `air_temp_roll_mean_24h`, `air_temp_roll_std_24h`, `air_temp_roll_min_24h`, `air_temp_roll_max_24h`, `air_temp_roll_mean_72h`, `air_temp_roll_std_72h`, `dew_temp_roll_mean_24h`, `dew_temp_roll_mean_72h`, `air_temp_diff_1h`, `air_temp_diff_24h`, `air_temp_range_24h`.
- **`C05` (`+8`, `int8`):** `is_business_hour`, `is_extended_work_hour`, `is_night`, `is_peak_cooling_hour`, `is_summer_break_season`, `is_winter_season`, `is_edu_summer` (`primary_use_code == 0`), `is_office_weekend` (`primary_use_code == 6`).
- **`C06` (`+7`, `float32`, always finite):** `te_bldg_mean`, `te_bldg_std`, `te_bldg_hour_mean`, `te_bldg_dow_mean`, `te_bldg_how_mean`, `te_site_hour_mean`, `te_bldg_log_count`.

---

## 3. Documented Implementation Notes

1. **Rolling std convention (`ddof=0`):** `air_temp_roll_std_24h` and `air_temp_roll_std_72h` use `window=24/72, min_periods=1, center=False` with `ddof=0` (and `np.maximum(..., 0.0)` preserving `NaN` when the whole window is `NaN`), so row 0 of each site with a valid temperature yields `0.0` (no spurious single-point `NaN` or `inf`). `air_temp_diff_1h` and `air_temp_diff_24h` use backward `shift(1)` / `shift(24)` strictly within each `site_id` slice (`NaN` where no past row exists). `NaN` `site_id` rows remain `NaN` and never mix with valid sites.
2. **Missing-flag fallback (`DEC-020`):** When one of the 4 canonical `*_missing` columns is absent on a raw/synthetic DataFrame, `C01` emits `df[base_col].isna().astype(int8)` if `base_col` exists, else `0` (`int8`).
3. **Zero-leakage cross-fitting (`DEC-007`):**
   - Primary strategy: `lomo_ym` by `(year, month)` when `>= 2` distinct months exist; fallback `time_blocks` (`min(4, n_unique_ts)` contiguous timestamp blocks) when single-month; fallback `single_ts` (neutral `0.0` prior) when `< 2` unique timestamps.
   - Every inner block map runs `_compute_stat_map` via explicit `mask = (block_ids != b) & valid_y` (never `total - block` subtraction). Both `site_var` and `bldg_var` use **two-pass centered squared residuals** `(y - raw_mean)^2` on `y_log[mask]`.
   - Hierarchy: `(bldg, slot) -> bldg -> site -> global_meter` (and `bldg_std -> site_std -> global_std`). Omitting `site_id` at inference when `use_expanded_meta=False` maps rows to unseen sentinel `n_site` (`global_meter` fallback).
   - No row-level `_train_block_ids_` stored; block IDs are recomputed from timestamps using compact `int32` month keys or `<=3` `int64` boundary timestamps.
4. **BLAKE2b digest & serialization hardening:**
   - `_compute_key_digest` hashes chunked (`500,000` rows/chunk) `(n_rows, has_meter, building_id, meter, timestamp_epoch_sec)` via 32-byte BLAKE2b (`hmac.compare_digest`), invariant across `datetime64[ns/us/ms/s]` and tz-aware UTC timestamps, never reading `meter_reading`.
   - `freeze_for_inference()` and `__getstate__()` strip `_inner_oof_maps_`, `_inner_block_strategy_`, `_inner_block_keys_`, `_inner_block_edges_ns_`, `_fit_key_digest_`, and `_fit_n_rows_`, setting `is_frozen_ = True` and `last_transform_mode_ = None` without mutating the original unfrozen instance during dump.
5. **Categorical encoding & mutation safety:**
   - `_IntCategoryEncoder` keeps identity codes (`id -> id`, `unknown = max_seen + 1`) when `max_seen <= 32766` (matching `BasicFeatures` values on ASHRAE `0..1448` and `0..15`), and switches to `searchsorted` dense encoding (`0..K-1`, `unknown = K`) for sparse synthetic IDs `> 32766`. Negative, `NaN`, gap, and non-integer float values map to the non-negative unknown sentinel (`primary_use_code` unknown = `16`).
   - `_series_to_clean_f32` returns owned arrays (`copy=True`) so mutating the returned feature DataFrame `X` never mutates the caller's input `df` under pandas 2.2 (`copy_on_write=False`).

---

## 4. Verification Results (`LIGHT`, `2` threads)

Commands run under `.venv/bin/python` (`Python 3.12.4`, `numpy 1.26.4`, `pandas 2.2.3`, `joblib 1.6.0`) with `OMP/OPENBLAS/MKL/VECLIB/NUMEXPR=2` and `MPLBACKEND=Agg`:

| Check | Result |
|---|---|
| `py_compile src/features.py` | **PASS** (exit 0) |
| Feature counts `C00`..`C07` & unique/forbidden-name audit | **PASS** (`{C00:7, C01:22, C02:19, C03:14, C04:18, C05:15, C06:14, C07:67}`, zero `meter_reading`/`row_id`/`timestamp`/`lag`/`holiday`) |
| AST check (`transform`, `transform_inference`, `_transform_resolved`, `_compute_key_digest`) | **PASS** (zero references to `meter_reading` outside docstrings) |
| Physical weather formulas (`T==Td -> 100.0`, `hdd/cdd` at `18.3`, BoM apparent temp, `-243.04` denom guard, `±inf -> NaN`, `sin²+cos²==1`, empty df) | **PASS** |
| Rolling weather (shuffled non-RangeIndex order restoration, `ddof=0` first-hour `0.0`, future `+999` & `+1e12` perturbation at `t>40`, site isolation, zero mutation) | **PASS** (`0.0` bitwise diff at `<= t` and on Site 1) |
| `C00` parity with `common.BasicFeatures` | **PASS** (exact column names, `categorical_cols`, and values) |
| `C01` missing-flag fallback & `floor_count==0 -> NaN` | **PASS** |
| `C03` on-the-fly computation & `C04` explicit `ValueError` | **PASS** |
| Inner LOMO perturbation (`+1e9`, `+1e15`, `NaN` on month 3, incl. single-month building `id=9`) | **PASS** (max diff **`0.0`**, bitwise equal; single-month bldg `te_bldg_log_count == 0.0`) |
| Single-month fallback perturbation (`+1e9` on block 0) & single-timestamp fallback | **PASS** (max diff **`0.0`**; single-ts neutral `0.0` prior) |
| Outer val perturbation (`+1e9`) & mode invariance (with/without `meter_reading`, equal `len(va) == len(tr)`) | **PASS** (max diff **`0.0`**, `last_transform_mode_ == "inference"`) |
| `datetime64[us]` digest invariance, `allow_auto_train_match=False`, empty `transform_inference` | **PASS** |
| Unseen / gap / negative / `NaN` / non-int float / huge sparse (`1_000_000`) IDs + omitted `site_id` fallback | **PASS** (all non-negative int codes; finite global prior fallback) |
| Output mutation isolation (overwriting every column of `X`) | **PASS** (caught pandas 2.2 lazy view during first optimization pass; restored `copy=True` in `_series_to_clean_f32` and re-verified clean) |
| `freeze_for_inference()`, `pickle`, `joblib` reload (`__getstate__` strip + `get_schema()` parity) | **PASS** (`is_frozen_ == True`, inner maps & digest stripped, `train_oof` raises `ValueError`, original unfrozen instance untouched) |
| Verbatim `common.run_cv` spy check (4 folds) | **PASS** (`["train_oof", "inference", "inference"] * 4`) |

### Timing & Memory Benchmark (Apple M1 Pro, 2 threads)

- **`add_weather_features` on full `420,864` rows** (`16` sites × `26,304` h): **`0.1719 s`**
- **`FeatureBuilder()` (`C07`, 67 cols, `1,449` buildings, `16` sites, 9 LOMO months) on `200,000` synthetic rows:**
  - `fit`: **`0.1799 s`**
  - `transform(mode="auto")` (`train_oof` + BLAKE2b hash): **`0.0649 s`** (linear est. `12M` rows ≈ `3.90 s`; `9M` fold train ≈ `2.92 s`)
  - `transform_inference` (median of 3 runs `[0.0337, 0.0375, 0.0382]`): **`0.0375 s`** (linear est. `1M` test chunk ≈ **`0.19 s`**, `3M` fold val ≈ **`0.56 s`**, `12M` rows ≈ **`2.25 s`**)
  - Output DataFrame size: **`39.67 MB`** (`208.0 B/row` → ~`198 MB` per `1M` test chunk)
  - Frozen `joblib` artifact size: **`1.13 MB`**
  - Benchmark process peak RSS (`ru_maxrss`): **`413.1 MB`**

Note: Independent `pytest tests/test_features.py tests/test_leakage.py` is left to `qa-verifier` per the independent verification rule (`G2`/`G3`).
