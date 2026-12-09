# Wave 0 Audit — Historical Task A & Task B Deliverables (`W0-AB-AUDIT`)

- **Role:** `research-eda` (Research & EDA) | **Gate:** `G0` | **Mode:** Read-only audit
- **Workspace:** `<REPO_ROOT>`
- **Scope audited:** `task_A/` (`src/data.py`, `scripts/task_A.py`, `results/ablation_A.csv`, `reports/task_A.md`, `reports/figures/*.png`), `task_B/` (`src/cleaning.py`, `scripts/task_B.py`, `results/ablation_B.csv`, `reports/task_B.md`, `reports/figures/*.png`), against `PROJECT_CONTRACT.md` (v1.0, 319 lines).
- **Hygiene:** Zero PNG/JPG files loaded into context; image metadata parsed from raw PNG `IHDR`/`pHYs` chunks via Python `struct`. Zero edits made outside `logs/workers/research-eda/`.

---

## 1. File Tree & Provenance Checksums

| Path | Bytes | Lines | Line Endings | SHA-256 (12-hex) | Notes |
|---|---:|---:|---|---|---|
| `task_A/src/data.py` | 19,977 | 493 | LF (`0/493` CRLF) | `b4a461137e11` | Core Task A module |
| `task_A/scripts/task_A.py` | 14,661 | 384 | LF (`0/384` CRLF) | `49d762738a76` | Ablation runner (`A00`–`A09`) |
| `task_A/results/ablation_A.csv` | 1,151 | 11 | **CRLF** (`11/11`) | `68bb46e5a685` | Windows-generated CSV (header + 10 rows) |
| `task_A/reports/task_A.md` | 21,094 | 175 | LF (`0/175` CRLF) | `5c11efd5a344` | All 7 contract report sections present |
| `task_A/.DS_Store` | 6,148 | — | binary | — | macOS Finder artifact |
| `task_B/src/cleaning.py` | 29,184 | 687 | LF (`0/687` CRLF) | `ab88ff251a1e` | Core Task B module + 5 synthetic tests |
| `task_B/scripts/task_B.py` | 12,610 | 340 | LF (`0/340` CRLF) | `ae684a020d73` | Ablation runner (`B00`–`B05`) |
| `task_B/results/ablation_B.csv` | 1,128 | 10 | **CRLF** (`10/10`) | `e007e42d2935` | Windows-generated CSV (header + 9 rows) |
| `task_B/reports/task_B.md` | 19,862 | 171 | LF (`0/171` CRLF) | `f4d673b89068` | All 7 contract report sections present |
| `task_B/.DS_Store` | 6,148 | — | binary | — | macOS Finder artifact |

*(No UTF-8 BOM in any `.py` file.)*

---

## 2. PNG Figure Inventory (`IHDR`/`pHYs` header inspection)

### `task_A/reports/figures/` — 4 PNGs, 813,291 B (794.2 KiB) total

| Filename | Bytes | Size (KiB) | Dimensions (W×H px) | Bit/Color | DPI | SHA-256 (12-hex) | Referenced in `task_A.md` |
|---|---:|---:|---|---|---|---:|---|
| `A_ablation_results.png` | 162,164 | 158.4 | `2320 × 856` | 8-bit RGBA | 150×150 | `7733f84877fa` | Embedded L124 |
| `A_building_missing_and_imputation.png` | 94,663 | 92.4 | `2391 × 765` | 8-bit RGBA | 150×150 | `c6383768b19a` | Embedded L66 |
| `A_timezone_alignment.png` | 327,663 | 320.0 | `2088 × 816` | 8-bit RGBA | 150×150 | `83f2ac778401` | Embedded L36 |
| `A_weather_missing_heatmap.png` | 228,801 | 223.4 | `2218 × 959` | 8-bit RGBA | 150×150 | `85c0277e1aed` | Embedded L58 |

### `task_B/reports/figures/` — 7 PNGs, 4,101,560 B (4,005.4 KiB) total

| Filename | Bytes | Size (KiB) | Dimensions (W×H px) | Bit/Color | DPI | SHA-256 (12-hex) | Referenced in `task_B.md` |
|---|---:|---:|---|---|---|---:|---|
| `B_ablation_and_removal.png` | 198,924 | 194.3 | `2301 × 883` | 8-bit RGBA | 150×150 | `c395da0be8ef` | Embedded L124 |
| `B_before_after_heatmap.png` | 1,825,873 | 1,783.1 | `2383 × 2684` | 8-bit RGBA | 150×150 | `ef6afaefb609` | Embedded L126 |
| `B_eda_heatmap_meter0.png` | 812,169 | 793.1 | `2150 × 1260` | 8-bit RGBA | 150×150 | `6887edd4d229` | Embedded L45 |
| `B_eda_heatmap_meter1.png` | 525,363 | 513.0 | `2151 × 1260` | 8-bit RGBA | 150×150 | `3aa30aac0d13` | Inline path L47 |
| `B_eda_heatmap_meter2.png` | 325,909 | 318.3 | `2148 × 960` | 8-bit RGBA | 150×150 | `c0c7418623f0` | Inline path L47 |
| `B_eda_heatmap_meter3.png` | 196,416 | 191.8 | `2148 × 960` | 8-bit RGBA | 150×150 | `4cc8c09d473e` | Inline path L47 |
| `B_eda_zero_seasonality.png` | 216,906 | 211.8 | `2222 × 765` | 8-bit RGBA | 150×150 | `f93d7db93336` | Embedded L24 |

All 11 PNG files are valid PNGs referenced in their respective markdown reports. Note `B_before_after_heatmap.png` is 1.83 MB (`2383×2684`).

---

## 3. Exact API Inventory: Imports, Constants, and Signatures

### 3.1 `task_A/src/data.py`

**Top-level imports:**
- `from __future__ import annotations` (L8)
- `from pathlib import Path` (L10)
- `import numpy as np` (L12)
- `import pandas as pd` (L13)
- `from sklearn.experimental import enable_iterative_imputer  # noqa: F401` (L14)
- `from sklearn.impute import IterativeImputer, KNNImputer` (L15)
- `from sklearn.preprocessing import StandardScaler` (L16)
- `from src import config as C` (L18)

**Function-local imports:**
- `import matplotlib.pyplot as plt` inside `plot_temperature_alignment` (L390)
- `from src.common import build_base` inside `run_self_checks` (L441)

**Constants:**
- `WEATHER_VALUE_COLS = ["air_temperature", "cloud_coverage", "dew_temperature", "precip_depth_1_hr", "sea_level_pressure", "wind_direction", "wind_speed"]` (L20–28)
- `WEATHER_BASE_COLS = ["site_id", "timestamp"] + WEATHER_VALUE_COLS` (L29)
- `BUILDING_BASE_COLS = ["site_id", "building_id", "primary_use", "square_feet", "year_built", "floor_count"]` (L30–37)
- `GRID_START = "2016-01-01 00:00:00"` (L39)
- `GRID_END = "2018-12-31 23:00:00"` (L40)
- `EXPECTED_HOURS_PER_SITE = 26304` (L41; `8784 + 8760 + 8760`)
- `PEAK_LOCAL_HOUR = 14` (L42)

**Functions (public and private):**

| Lines | Visibility | Exact Signature | Role |
|---|---|---|---|
| L45–73 | Public | `estimate_site_offsets(weather: pd.DataFrame) -> pd.DataFrame` | Returns columns `[site_id, peak_hour_utc, peak_mean_temp, offset_hours]` |
| L76–92 | Private | `_interpolate_circular_degrees(series: pd.Series) -> pd.Series` | Circular `(sin, cos)` linear interpolation on `[0, 360]` with antipodal fallback |
| L95–176 | **Contract** | `prepare_weather(weather: pd.DataFrame, *, align_tz: bool = True, build_grid: bool = True, interpolate: bool = True, add_missing_flags: bool = True, missing_flag_threshold: float = 0.05, verbose: bool = True) -> pd.DataFrame` | 1-arg callable; all extra params keyword-only with `A09` defaults |
| L179–202 | Private | `_encode_unknown_groups(df: pd.DataFrame) -> pd.DataFrame` | Adds `int8` `year_built_group` (`0..6`) and `floor_count_group` (`0..4`); mutates passed copy |
| L205–252 | Private | `_impute_building_metadata(df: pd.DataFrame, method: str) -> pd.DataFrame` | `StandardScaler` + `KNNImputer` or `IterativeImputer`, clip & `rint`, `float32` |
| L255–291 | **Contract** | `prepare_building(building: pd.DataFrame, *, strategy: str = "iterative", add_missing_flags: bool = False) -> pd.DataFrame` | 1-arg callable; `strategy ∈ {"keep_nan", "unknown_group", "knn", "iterative"}` |
| L294–351 | Public helper | `validate_weather(weather_prepared: pd.DataFrame, weather_raw: pd.DataFrame \| None = None, *, expect_full_grid: bool = True, expect_interpolated: bool = True) -> dict` | Asserts contract invariants; returns summary dict |
| L354–381 | Public helper | `validate_building(building_prepared: pd.DataFrame, building_raw: pd.DataFrame) -> dict` | Asserts row count, order, unique `building_id`, unchanged base cols |
| L384–436 | Public helper | `plot_temperature_alignment(weather_raw: pd.DataFrame, weather_aligned: pd.DataFrame, save_path: str \| Path) -> Path` | Saves 2-panel hourly temperature alignment plot (150 dpi) |
| L439–488 | Public CLI | `run_self_checks() -> None` | Invoked under `if __name__ == "__main__":` (reads real CSVs via `C.DATA_DIR`) |

### 3.2 `task_B/src/cleaning.py`

**Top-level imports (zero imports from `src.config` or `src.common`):**
- `from __future__ import annotations` (L14)
- `from functools import partial` (L16)
- `from typing import Callable` (L17)
- `import numpy as np` (L19)
- `import pandas as pd` (L20)

**Constants:**
- `SITE0_CUTOFF = pd.Timestamp("2016-05-21 00:00:00")` (L22)
- `ONE_HOUR_SEC = np.int64(3600)` (L23)
- `FLATLINE_STRICT` (L30–33): `{"pos_min_hours": {0: 72, 1: 72, 2: 72, 3: 72}, "zero_min_hours": {0: 168, 1: None, 2: None, 3: None}}`
- `FLATLINE_POS_ONLY_168H` (L35–38): `{"pos_min_hours": {0: 168, 1: 168, 2: 168, 3: 168}, "zero_min_hours": {0: None, 1: None, 2: None, 3: None}}`
- `SITE_ZERO_STRICT` (L42–46): `{"frac_thresholds": {0: 0.80, 1: 0.90, 2: 0.85, 3: 0.90}, "max_duration_hours": {0: None, 1: 168, 2: 168, 3: 168}, "min_buildings": 5}`
- `SITE_ZERO_TIGHT` (L47–51): `{"frac_thresholds": {0: 0.80, 1: 0.95, 2: 0.90, 3: 0.95}, "max_duration_hours": {0: None, 1: 120, 2: 120, 3: 120}, "min_buildings": 5}`
- `HAMPEL_STRICT` (L55–62): `{"window_hours": 169, "min_periods": 24, "k_by_meter": {0: 8.0, 1: 10.0, 2: 10.0, 3: 10.0}, "sigma_floor_by_meter": {0: 0.25, 1: 0.50, 2: 0.50, 3: 0.60}, "protect_seasonal_zeros": True, "upper_only": False}`
- `HAMPEL_EXTREME_UPPER` (L64–71): `{"window_hours": 169, "min_periods": 24, "k_by_meter": {0: 12.0, 1: 15.0, 2: 15.0, 3: 15.0}, "sigma_floor_by_meter": {0: 0.35, 1: 0.60, 2: 0.60, 3: 0.70}, "protect_seasonal_zeros": True, "upper_only": True}`
- `ABLATION_REGISTRY: dict[str, tuple[str, Callable[[pd.DataFrame], np.ndarray]]]` (L452–551): keys `B01`, `B02a`, `B02b`, `B03a`, `B03b`, `B04a`, `B04b`, `B05`, **`B05b`** (each maps to `(description, functools.partial(make_clean_mask, ...))`).

**Functions (public and private):**

| Lines | Visibility | Exact Signature | Role |
|---|---|---|---|
| L74–89 | Private | `_timestamps_to_epoch_seconds(ts_series: pd.Series) -> np.ndarray` | Unit-aware (`ns`/`us`/`ms`/`s` + fallback) conversion to `int64` epoch seconds |
| L92–102 | Public | `rule_site0_error(train_df: pd.DataFrame) -> np.ndarray` | Rule 1: drops Site 0 M0 `< 2016-05-21` |
| L105–165 | Public | `rule_flatline(train_df: pd.DataFrame, pos_min_hours: dict[int, int \| None], zero_min_hours: dict[int, int \| None]) -> np.ndarray` | Rule 2: constant-value runs broken on `dt != 3600s` or `NaN` |
| L168–271 | Public | `rule_site_zero_outage(train_df: pd.DataFrame, frac_thresholds: dict[int, float \| None], max_duration_hours: dict[int, int \| None], min_buildings: int = 5) -> np.ndarray` | Rule 3: simultaneous site-wide zero runs capped by `max_duration_hours` |
| L274–340 | Private | `_hampel_single_meter_2d(bids: np.ndarray, ts_sec: np.ndarray, vals: np.ndarray, window_hours: int, min_periods: int, k: float, sigma_floor: float, protect_zeros: bool, upper_only: bool = False) -> np.ndarray` | Dense `(n_hours × n_buildings)` `float32` rolling median/MAD + `DatetimeIndex` fallback |
| L343–388 | Public | `rule_hampel_log1p(train_df: pd.DataFrame, window_hours: int = 169, min_periods: int = 24, k_by_meter: dict[int, float \| None] \| None = None, sigma_floor_by_meter: dict[int, float] \| None = None, protect_seasonal_zeros: bool = True, upper_only: bool = False) -> np.ndarray` | Rule 4: per-meter wrapper around `_hampel_single_meter_2d` |
| L391–447 | **Contract** | `make_clean_mask(train_df: pd.DataFrame, *, use_site0_error: bool = True, use_flatline: bool = False, flatline_cfg: dict \| None = None, use_site_zero_outage: bool = True, site_zero_cfg: dict \| None = None, use_hampel: bool = False, hampel_cfg: dict \| None = None) -> np.ndarray` | 1-arg callable; default = `B05` (`B01 + B03a`) |
| L554–558 | Public helper | `get_ablation_clean_fn(exp_id: str) -> tuple[str, Callable[[pd.DataFrame], np.ndarray]]` | Lookup into `ABLATION_REGISTRY` |
| L561–683 | Public CLI | `run_synthetic_tests() -> None` | 5 synthetic unit tests run under `if __name__ == "__main__":` |

### 3.3 Brief Summary of Runner Scripts (`scripts/task_A.py`, `scripts/task_B.py`)

- **`task_A/scripts/task_A.py`:** Constants `RESULTS_CSV = Path("results/ablation_A.csv")`, `CSV_COLUMNS`, `A00_REF_SCORES` (hardcoded dict, L35–42), `EXPERIMENTS` (`A00`–`A09`, L144–207); class `AFeatures(BasicFeatures)` (L71–140, with class-level progress counters `_progress_exp`/`_progress_t0`/`_progress_count`); functions `get_ram_info()`, `downcast_for_ram(df, building, weather)`, `save_ablation_row(row, csv_path=RESULTS_CSV)`, `save_details_json(exp_id, payload, details_path)`, `decide(exp_id, scores, base_scores)`, `run_experiment(exp_id, smoke_rows=None, details_path=None)`, `main()` (`--exp`, `--smoke-rows`, `--details-path`).
- **`task_B/scripts/task_B.py`:** Constants `RESULTS_CSV = Path("results/ablation_B.csv")`, `DETAILS_CSV = Path("results/ablation_B_details.csv")`, `CSV_COLUMNS`, `DETAILS_COLUMNS` (17 cols), `MIN_SIGNIFICANT_DELTA = 0.0005` (L61); class `CleanTracker` (L100–145); functions `get_ram_info()`, `downcast_for_ram(df, building, weather)`, `get_experiment_config(exp_id)`, `load_b00_reference(details_path=DETAILS_CSV)`, `evaluate_decision(exp_id, scores, ref)`, `upsert_csv(row, csv_path, columns)`, `build_prepared_base(smoke_rows=None)`, `run_experiment(exp_id, smoke_rows=None)`, `main()` (`--exp`, `--smoke-rows`).

---

## 4. Dependencies on `src/config.py`, `src/common.py`, and Non-Contract Assumptions

### 4.1 Contract Symbols Used

| File | `src.config` symbols | `src.common` symbols | All in `PROJECT_CONTRACT.md`? |
|---|---|---|---|
| `task_A/src/data.py` | `PRIMARY_USES` (L223), `SEED` (L236), `DATA_DIR` (L443, L446, L484) | `build_base` (L441, local in `run_self_checks`) | Yes (L69–79, L103) |
| `task_A/scripts/task_A.py` | *(none directly)* | `BasicFeatures`, `BasicModel`, `build_base`, `load_raw`, `run_cv` (L20) | Yes (L93–190) |
| `task_B/src/cleaning.py` | *(none)* | *(none)* | Yes (self-contained) |
| `task_B/scripts/task_B.py` | *(none directly)* | `BasicFeatures`, `BasicModel`, `build_base`, `load_raw`, `run_cv` (L24) | Yes (L93–190) |

### 4.2 Non-Contract Assumptions, Missing Dependencies & Portability Issues

1. **Missing root `src/` & `data/raw/` path layout:** Both scripts assume execution via `python -m scripts.task_{A,B}` from a unified `project/` root containing `src/config.py`, `src/common.py`, `src/data.py`, `src/cleaning.py`, `data/raw/*.csv`, and writable `results/`. Currently, raw CSVs live in `ashrae-energy-prediction (2)/`, deliverables live in isolated `task_A/` and `task_B/` folders, and `src/config.py` / `src/common.py` do not yet exist at repo root.
2. **Unlisted third-party dependency `scikit-learn` (top-level import):** `PROJECT_CONTRACT.md` L59 lists only `numpy pandas lightgbm catboost optuna matplotlib`. `task_A/src/data.py` L14–16 imports `sklearn.experimental.enable_iterative_imputer`, `IterativeImputer`, `KNNImputer`, and `StandardScaler` at **module import time** — even calling `prepare_weather()` fails without `scikit-learn`.
3. **Windows-specific RAM helper (`ctypes.windll`):** Both `task_A/scripts/task_A.py` (L45–68) and `task_B/scripts/task_B.py` (L64–87) define `get_ram_info()` using `ctypes.windll.kernel32.GlobalMemoryStatusEx`. It is wrapped in `try ... except Exception: return "RAM info unavailable"`, so it **degrades safely without crashing on macOS**, though it prints no RAM stats unless replaced with `psutil`/macOS `vm_stat`.
4. **Cross-task non-contract helper/kwarg imports:**
   - `task_A/scripts/task_A.py` L21 imports `validate_building`, `validate_weather` from `src.data` (not in contract signature spec).
   - `task_B/scripts/task_B.py` L216 calls `prepare_weather(weather, verbose=False)` — `verbose` is an extension in Task A's `data.py`, not part of the 1-arg contract signature `prepare_weather(weather)`.
   - `task_B/scripts/task_B.py` L154 imports `get_ablation_clean_fn` from `src.cleaning` (not in contract).
5. **Hardcoded `A00_REF_SCORES` in `task_A.py` (L35–42):** `decide()` compares every experiment against hardcoded Windows `A00` numbers (`rmsle=1.011991`, etc.) instead of reading `results/ablation_A.csv`. Re-running `A00` on macOS/different LightGBM versions would silently compute deltas against stale baseline values.
6. **Hard dependency on missing `results/ablation_B_details.csv` in `task_B.py` (L28, L159–175):** `load_b00_reference()` reads `results/ablation_B_details.csv`. Because that file was not shipped, running `python -m scripts.task_B --exp B01` without first running `B00` yields `delta_vs_base=""` (`NaN`) and `decision="pending_b00"`.
7. **Hardcoded 4-meter / 16-fold assumptions:** `task_A.py` (`decide` L251 `range(4)`, log L113 `/16`) and `task_B.py` (`CleanTracker` L106–107 `range(4)`, L129 `/16`, `evaluate_decision` L188 `range(4)`, `run_experiment` L269 `rmsle_meter0..3`) will fail or mislog if `C.METERS` is changed to `[0]` (an option documented in `PROJECT_CONTRACT.md` L71) or `C.N_FOLDS != 4`.
8. **Extra columns mutated/added outside `BasicFeatures`:**
   - `task_A/scripts/task_A.py` adds `AFeatures` expecting `year_built`, `floor_count`, `cloud_coverage`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_direction`, `wind_speed`, dynamic `*_missing` (`int8`), and `*_group` (`int16`, categorical). If `add_missing_flags=True` were ever run with `build_grid=False`, missing weather timestamps after left-join in `build_base` would produce `NaN` in `*_missing` and crash `df[col].astype("int8")` at L134.
   - Both scripts mutate `base["primary_use"] = base["primary_use"].astype("category")` and call `downcast_for_ram(...)` in-place (`building_id`→`int16`, `meter`/`site_id`→`int8`, `square_feet`→`int32`). Safe for ASHRAE ranges (`building_id <= 1448`, `site_id <= 15`, `square_feet <= 875,000`), not in `common.py`.
   - `task_B/src/cleaning.py` assumes input columns `site_id`, `meter`, `timestamp`, `meter_reading` (and `building_id` for Rules 2 & 4) — all supplied by `common.build_base`.
9. **Decision rule divergence from contract:** `PROJECT_CONTRACT.md` L198 requires only *"rmsle giảm và đa số meter không xấu đi"*. `task_A.py` L254 uses `delta < 0 and meters_not_worse >= 3` (accepting tiny gains like `A04: -0.000025`, `A06: -0.000239`). `task_B.py` L61, L191 adds a stricter threshold `MIN_SIGNIFICANT_DELTA = 0.0005` (`delta <= -0.0005 and meters_not_worse >= 3`).
10. **Minor docstring typo in `task_B.py` L5:** Example shows `--exp B01 B02`, though `B02` does not exist in `ABLATION_REGISTRY` (only `B02a`, `B02b`).

---

## 5. Exact Historical Ablation Tables, Missing Files & Discrepancies

### 5.1 Task A: `task_A/results/ablation_A.csv` (verbatim numeric values + `.md` per-meter detail)

*Total historical runtime: `131.72` min across 10 runs (`~13.2` min/run).*

| `exp_id` | `description` | `rmsle` | `rmsle_all_rows` | `delta_vs_base` (CSV) | `decision` | `runtime_min` | M0* | M1* | M2* | M3* | OK* |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `A00` | Baseline: raw data + AFeatures + BasicModel | 1.011991 | 1.058076 | `0.0` | baseline | 14.0 | 0.738160 | 1.222274 | 1.364235 | 1.454837 | — |
| `A01` | Weather: timezone alignment only (offset = 14 - peak_utc) | 1.009999 | 1.056147 | `-0.001992` | reject | 12.92 | 0.738485 | 1.222967 | 1.355410 | 1.447273 | 2/4 |
| `A02` | Weather: full hourly grid + per-site interpolation only (no tz align) | 1.008969 | 1.055488 | `-0.003022` | accept | 13.6 | 0.736117 | 1.218205 | 1.359215 | 1.452789 | 4/4 |
| `A03` | Weather: add `*_missing` flags (>=5% missing) only (no tz align, no interp) | 1.011991 | 1.058076 | `0.0` | reject | 13.47 | 0.738160 | 1.222274 | 1.364235 | 1.454837 | 4/4 |
| `A04` | Building: year_built/floor_count unknown_group categories only | 1.011966 | 1.058326 | `-2.5e-05` | accept | 13.01 | 0.737979 | 1.222669 | 1.364087 | 1.454609 | 3/4 |
| `A05` | Building: year_built/floor_count KNNImputer only | 1.012162 | 1.059097 | `0.000171` | reject | 13.06 | 0.738581 | 1.222420 | 1.364438 | 1.453903 | 1/4 |
| `A06` | Building: year_built/floor_count IterativeImputer (MICE) only | 1.011752 | 1.057952 | `-0.000239` | accept | 13.31 | 0.737778 | 1.221920 | 1.364849 | 1.453763 | 3/4 |
| `A07` | Combined: timezone align + hourly grid + interpolation (no missing flags) | 1.007126 | 1.052798 | `-0.004865` | accept | 12.71 | 0.736238 | 1.218659 | 1.351989 | 1.445291 | 4/4 |
| `A08` | Combined: timezone align + hourly grid + interpolation + `*_missing` flags | 1.006845 | 1.052784 | `-0.005146` | accept | 12.36 | 0.736588 | 1.217327 | 1.351261 | 1.445735 | 4/4 |
| `A09` | Final combo: A08 weather + building IterativeImputer (MICE) | **1.006458** | **1.052719** | **`-0.005533`** | accept | 13.28 | **0.735594** | **1.217222** | 1.351878 | **1.445240** | 4/4 |

*\*M0–M3 and OK (`meters_not_worse`, using `<= base + 1e-6`) come from `task_A.md` L111–122 (no backing JSON shipped; only `A00` is also in `task_A.py:A00_REF_SCORES`).*

### 5.2 Task B: `task_B/results/ablation_B.csv` (verbatim numeric values + `.md` per-meter detail)

*Total historical runtime: `77.31` min across 9 runs (`~8.6` min/run).*

| `exp_id` | `description` | `rmsle` | `rmsle_all_rows` | `delta_vs_base` (CSV) | `decision` | `runtime_min` | M0* | M1* | M2* | M3* | OK* | Removed % (All; M0/M1/M2/M3)* |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| `B00` | Baseline: Task A prepared data + BasicFeatures + BasicModel (no cleaning) | 1.017312 | 1.06777 | `0.0` | baseline | 7.56 | 0.751874 | 1.222530 | 1.361955 | 1.451950 | — | 0.00% (0.00/0.00/0.00/0.00) |
| `B01` | Rule 1 only: Site 0 meter 0 error window (< 2016-05-21) | 0.951666 | 1.167404 | `-0.065646` | accept | 8.01 | 0.588268 | 1.222530 | 1.361955 | 1.451950 | 4/4 | 1.72% (2.89/0.00/0.00/0.00) |
| `B02a` | Rule 2 (strict): flatline pos>=72h all meters, zero>=168h M0 only | 0.987974 | 1.17434 | `-0.029338` | reject | 7.95 | 0.679305 | 1.225406 | 1.363327 | 1.454140 | 1/4 | 3.15% (4.72/0.65/0.45/2.19) |
| `B02b` | Rule 2 (pos-only 168h): flatline pos>=168h all meters, no zero removal | 1.022974 | 1.072944 | `0.005662` | reject | 9.49 | 0.763624 | 1.224234 | 1.362695 | 1.451414 | 1/4 | 0.77% (0.99/0.40/0.18/1.13) |
| `B03a` | Rule 3 (strict): site simultaneous zeros M0>=0.8, M1-3>=0.85-0.9 (<=168h) | **0.947184** | 1.164176 | **`-0.070128`** | accept | 8.37 | **0.584059** | **1.215302** | **1.357736** | **1.450178** | 4/4 | 2.13% (3.05/0.88/0.79/0.29) |
| `B03b` | Rule 3 (tight): site simultaneous zeros M0>=0.8, M1-3>=0.9-0.95 (<=120h) | 0.94758 | 1.164492 | `-0.069732` | accept | 8.61 | 0.584059 | 1.216110 | 1.358385 | 1.450696 | 4/4 | 2.10% (3.05/0.79/0.74/0.19) |
| `B04a` | Rule 4 (strict): Hampel 7d log1p (k=8 M0, k=10 M1-3, protect seasonal 0) | 1.019837 | 1.069765 | `0.002525` | reject | 8.58 | 0.753325 | 1.227570 | 1.364446 | 1.453737 | 0/4 | 0.33% (0.37/0.33/0.27/0.16) |
| `B04b` | Rule 4 (extreme upper): Hampel 7d log1p upper-only (k=12 M0, k=15 M1-3) | 1.017801 | 1.067892 | `0.000489` | reject | 10.3 | 0.752444 | 1.222773 | 1.362417 | 1.452988 | 0/4 | 0.01% (0.02/0.00/0.00/0.01) |
| `B05` | Combined accepted (B01 + B03a): Site 0 error + site simultaneous zeros (strict) | 0.947198 | 1.165051 | `-0.070114` | accept | 8.44 | 0.584096 | **1.215302** | **1.357736** | **1.450178** | 4/4 | 2.15% (3.09/0.88/0.79/0.29) |

*\*M0–M3, OK, and removal percentages come from `task_B.md` L89–99 because `ablation_B_details.csv` is missing.*

### 5.3 Missing Files & Unrun Experiments

1. **`task_B/results/ablation_B_details.csv` (MISSING — HIGH):** Referenced by `task_B/scripts/task_B.py` (`DETAILS_CSV`, `load_b00_reference()`). Holds 17 columns including per-meter RMSLE and `removed_pct_meter*`.
2. **Task A per-meter JSON (`--details-path`, MISSING — MEDIUM):** Optional auxiliary output in `task_A.py`; not shipped, so `A01`–`A09` per-meter scores in `task_A.md` lack a machine-readable file.
3. **Unrun registry entry `B05b`:** Defined in `task_B/src/cleaning.py` L540–550 (`B01 + B03b`), absent from `ablation_B.csv` and `task_B.md`.
4. **EDA & plotting scripts (MISSING — LOW):** Only `plot_temperature_alignment` exists in `task_A/src/data.py`. Scripts that generated the other 3 `A_*.png` and all 7 `B_*.png` figures were not bundled (contract does not strictly mandate them).
5. **Root shared modules (`src/config.py`, `src/common.py`)** are not shipped in `task_A/` or `task_B/` (must be reconstructed verbatim from `PROJECT_CONTRACT.md` §3).

### 5.4 CSV vs Markdown Reconciliation & Discrepancies

- **Primary CSV arithmetic (`delta_vs_base == round(rmsle - base, 6)`):** **0.0 discrepancy** on all 10 rows of `ablation_A.csv` and all 9 rows of `ablation_B.csv`.
- **Primary CSV vs `.md` table values:** **100% numeric match** on both tasks. Only cosmetic formatting differences: CSV uses CRLF, strips trailing zeros (`14.0`, `1.06777`), and prints `-2.5e-05` in scientific notation; `.md` uses LF, fixed decimal padding (`14.00`, `1.067770`, `-0.000025`), leading `+` signs, and Vietnamese decimal commas in prose (vs dots in numeric tables).
- **Per-meter decision logic verified:** Recomputing `sum(v <= base + 1e-6)` on all per-meter tables in `task_A.md` and `task_B.md` reproduces every reported `ok/4` count and every `accept`/`reject` decision (note `B01` counts `3` tied meters M1–M3 as "not worse" → `4/4`, labeled `Meter tốt` in `task_B.md` L89; `A03` ties `4/4` with `delta = 0.0` → `reject`).
- **Task A text vs code nuance (`A01`, `A03`):** `task_A.md` L77, L79 describe `A01` and `A03` as timezone-only / flag-only without noting that `EXPERIMENTS["A01"]` and `EXPERIMENTS["A03"]` both set **`build_grid=True`** (L153, L167). In `A03`, `build_grid=True` is crucial: it pushes `wind_direction` missingness from `4.47%` (raw) to `5.34%` (grid, crossing `>= 5%`) and prevents `NaN` in `*_missing` after left-merge.
- **Task B per-site removal table sums (`task_B.md` L104–122):** Verified exact: sum of 16 site row counts `= 433,987` = sum of 4 meter row counts (`372,241 + 36,741 + 21,343 + 3,662 = 433,987`); sum of meter totals `= 20,216,100`; overall `433,987 / 20,216,100 = 2.1467%` (`2.15%`), M0 `3.0863%` (`3.09%`), M1 `0.8785%` (`0.88%`), M2 `0.7879%` (`0.79%`), M3 `0.2897%` (`0.29%`).
- **Task B EDA counts vs `B05` table (`task_B.md` L37–39 vs L115, L121):** EDA cites M2 counts at `zero_frac >= 0.80` (Site 9 M2: `16,252`, total S9 `56,835`; Site 15 M2: `3,487`), whereas `B05` uses `SITE_ZERO_STRICT` with M2 `>= 0.85` (Site 9 total: `56,763`, diff `72`; Site 15 M2: `3,377`, diff `110`) — consistent once threshold difference is noted.
- **Task B fold-averaged vs full-2016 removal %:** `task_B.md` L99 (`CleanTracker` across 4 fold-train splits) and L122 (full contiguous 2016) match at 2 decimals (`2.15%`), though subtle differences can occur at 4 decimals due to month-gap run truncation in Rule 3 (see §7).

---

## 6. Deep Dive: Task A Technical Behavior (`task_A/src/data.py`)

1. **Timezone offsets (`estimate_site_offsets`, L45–73; shift L121–130):**
   - Computes `mean(air_temperature)` grouped by `(site_id, hour_utc)` over whatever `weather` DataFrame is passed (`load_raw` passes 2016–2018 combined; `task_A.md` L13 states 2016-only yields identical `peak_hour_utc` for all 16 sites).
   - Formula: `offset = ((14 - peak_utc + 12) % 24) - 12 ∈ [-12, 11]`, then `timestamp_local = timestamp_utc + pd.to_timedelta(offset, unit="h")`.
   - Resulting offsets: 3 zero-offset European sites (`1, 5, 12` = `0h`) and 13 negative-offset North American sites (`0, 8`: `-5h`; `3, 6, 7, 11, 14, 15`: `-6h`; `9, 13`: `-7h`; `4, 10`: `-8h`; `2`: `-9h`). Sum of `|offset| = 85` hours. Fixed year-round (no DST).
   - Calls `drop_duplicates(subset=["site_id", "timestamp"], keep="first")` both before (L119) and after (L130) shifting.
2. **Full hourly grid (`2016–2018`, L132–138):**
   - `pd.date_range("2016-01-01 00:00:00", "2018-12-31 23:00:00", freq="h")` → `26,304` hours/site (`8,784` leap-year 2016 + `8,760 × 2` for 2017–2018) × 16 sites = `420,864` rows. Uses lowercase `"h"` (pandas 2.2+/3.x compatible).
   - Left-merges shifted `df` onto `MultiIndex.from_product([sites, full_ts])` with `validate="1:1"`.
   - Output selects `ordered_cols = WEATHER_BASE_COLS + flag_cols` (drops any unrelated extra columns).
3. **Train/test boundary shifting & interpolation (L127–138, L152–170):**
   - Because `common.load_raw` concatenates `weather_train.csv` (2016) + `weather_test.csv` (2017–2018) before calling `prepare_weather`:
     - **Shifting:** `2016-01-01 00:00..(|offset|-1):00 UTC` shifts into `2015-12-31` (85 site-hours dropped by grid left-join). `2017-01-01 00:00..(|offset|-1):00 UTC` from `weather_test.csv` seamlessly fills `2016-12-31` late-evening local hours of train. At the end of test (`2018-12-31 (24+offset)..23:00` local), 85 trailing site-hours become `NaN` (no 2019 UTC data).
     - **Interpolation:** Single continuous per-site `interpolate(method="linear", limit_direction="both")` across all 26,304 hours — **bridges across the `2016-12-31` / `2017-01-01` train/test boundary and across CV fold boundaries** (exogenous weather only; zero target leakage). Leading `NaN`s at `2016-01-01 00:00` are backfilled; trailing `NaN`s at `2018-12-31` (including the 5–9h timezone tail) are forward-filled.
     - **Warning:** Never call `prepare_weather` on `weather_train` alone — it would still emit 26,304h/site and forward-fill all of 2017–2018 while losing `2016-12-31` evening hours.
4. **Circular wind direction (`_interpolate_circular_degrees`, L76–92):**
   - Early return if all-NaN or no-NaN.
   - Maps degrees → radians (`float64`), linearly interpolates `sin(rad)` and `cos(rad)` independently (`limit_direction="both"`), recovers `np.rad2deg(np.arctan2(sin_s, cos_s)) % 360.0`.
   - Degenerate antipodal case (`|sin_s| < 1e-9` and `|cos_s| < 1e-9`, exact 180° midpoint): masked and filled via `.ffill().bfill()`.
   - Preserves original observed readings verbatim via `series.where(series.notna(), deg)` (so exact `360.0` measurements remain `360.0`; NOAA calm `0.0` is treated as `0°`).
5. **Missing flags (`L143–149`):**
   - Computed **after** `align_tz` and `build_grid`, **before** `interpolate`.
   - Global threshold across all rows of `out`: `out[col].isna().mean() >= 0.05` (`missing_flag_threshold`).
   - Emits 4 `int8` columns on full ASHRAE data: `cloud_coverage_missing` (50.72%), `precip_depth_1_hr_missing` (35.58%), `sea_level_pressure_missing` (8.49%), `wind_direction_missing` (5.34%). (Note: 85 trailing timezone-shifted hours at end of 2018 also receive flag `1`, and all-missing site columns receive flag `1` on 100% of that site's rows.)
6. **All-missing site columns (`L78, L165–168, L322–335`):**
   - Per-site `s.isna().all()` guard leaves 100%-missing `(site_id, col)` pairs untouched as `NaN` (cast to `float32`).
   - The 6 pairs verified in `task_A.md` L48–50: `(7, cloud_coverage)`, `(11, cloud_coverage)`, `(1, precip_depth_1_hr)`, `(5, precip_depth_1_hr)`, `(12, precip_depth_1_hr)`, `(5, sea_level_pressure)`. Also validated against `weather_raw` in `validate_weather()`.
7. **`IterativeImputer` for building metadata (`_impute_building_metadata`, L205–252; `prepare_building`, L255–291):**
   - Default `strategy="iterative"`, `add_missing_flags=False`. Asserts `building_id` uniqueness and unchanged row count.
   - Fits on static 1,449-row metadata only (zero `meter_reading` leakage): 3 `StandardScaler`-scaled numeric cols `[log1p(square_feet), year_built, floor_count]` + 16 unscaled binary one-hot `primary_use` dummies (fixed categories `C.PRIMARY_USES`). **`site_id` is excluded** (8/16 sites are 100% missing `year_built`, 9/16 are 100% missing `floor_count`).
   - Runs `IterativeImputer(max_iter=20, random_state=C.SEED)` (default `BayesianRidge` estimator with L2 regularization).
   - Inverse-transforms the first 3 columns, applies `np.rint`, clips to observed `[yb_min, yb_max]` (`[1900, 2017]`) and `[fc_min, fc_max]` (`[1, 26]`), keeps original non-null observations verbatim via `np.where`, casts to `float32`.
   - Edge case: if a synthetic test passes an all-NaN `year_built` or `floor_count` column, sklearn's default `keep_empty_features=False` drops the column and breaks `X_imp[:, :3]`.

---

## 7. Deep Dive: Task B Technical Behavior (`task_B/src/cleaning.py`)

1. **`B01` — Site 0 Meter 0 error window (`rule_site0_error`, L92–102):**
   - Drops `(site_id == 0) & (meter == 0) & (timestamp < pd.Timestamp("2016-05-21 00:00:00"))`. Matches `common.eval_mask`.
   - Removes **all** `348,560` rows in that window (`1.724%` of train; `2.890%` of M0): both the `98.86%` zeros and the `1.14%` (`3,989`) non-zero commissioning/test readings. Site 0 M1 is untouched.
2. **`B03a` — Simultaneous site zero outage (`rule_site_zero_outage`, L168–271, `SITE_ZERO_STRICT`):**
   - Aggregates `(meter, site_id, ts_sec)` with `n_bldg = count` and `n_zero = sum(meter_reading == 0.0)`, `zero_frac = n_zero / n_bldg` (assumes no duplicate `(building_id, meter, timestamp)` rows).
   - Candidate outage site-hours require `n_bldg >= 5` and `zero_frac >= {0: 0.80, 1: 0.90, 2: 0.85, 3: 0.90}`.
   - Computes contiguous hourly run lengths of candidate site-hours per `(meter, site_id)` (breaking at `dt != 3600s`) and filters `run_len <= max_duration_hours[m]`: **no cap (`None`) for M0**, **`<= 168h` (7 days) for M1–M3** to avoid removing long seasonal winter/summer HVAC shutdowns.
   - Maps flagged site-hours back to input rows via bit-packed `uint64` key `(t_rel << 12) | (s << 4) | m` + `np.searchsorted` (when `t_span < 2^46`, `max(s) < 256`, `max(m) < 16`; note no `min >= 0` check), with `pd.MultiIndex.isin` fallback.
   - Final mask: `bad = in_flag & is_zero` — **preserves positive (`> 0`) readings** on non-failing buildings during partial site outages.
3. **`B05` combination (`make_clean_mask`, L391–447):**
   - Default config enables `use_site0_error=True` (`B01`) and `use_site_zero_outage=True` (`B03a`, `SITE_ZERO_STRICT`), with `use_flatline=False` and `use_hampel=False`.
   - Rules are evaluated **independently on the unmodified `train_df`** and intersected via `keep &= rule_i(train_df)`.
   - Chosen over `B03a` (`0.947184`) despite `+0.000014` (`<< 0.0005`) RMSLE difference because `B03a` only drops `== 0` rows and leaves `3,989` non-zero noisy readings inside Site 0 M0 `< 2016-05-21` (plus 7 hours with `zero_frac < 0.80` out of `3,384h` Jan 1–May 20). M1–M3 scores are identical between `B03a` and `B05`.
4. **Time-gap breaks (`dt != 1h`) and real-time rolling windows:**
   - `_timestamps_to_epoch_seconds` (L74–89) handles `ns`, `us`, `ms`, `s` resolutions explicitly (`pandas` 2.x/3.x safe).
   - `rule_flatline` (L134–141): sorts by `(meter, building_id, ts_sec)` via `np.lexsort`; breaks run whenever `meter` changes, `building_id` changes, `dt != 3600s` (including missing months between folds AND duplicate `dt == 0`), `val` changes, or either value is `NaN`.
   - `rule_site_zero_outage` (L225–229): breaks candidate outage runs whenever `meter` changes, `site_id` changes, or `dt != 3600s`.
     - **Fold-boundary caveat:** On a 4-fold monthly CV split (missing every 4th month), a long seasonal M1–M3 zero spell crossing a held-out month is split at the gap; a truncated boundary stub `<= 168h` can be flagged inside CV even though the full contiguous spell in 2016 (`scripts/predict.py`) exceeds `168h` and is kept. Likewise, a single 1-hour dip below `frac_threshold` inside a seasonal spell splits it into shorter runs.
   - `rule_hampel_log1p` / `_hampel_single_meter_2d` (L289–327): maps data onto a dense `(n_hours × n_buildings)` `float32` matrix with `NaN` for all missing hours/months, then applies centered rolling `169h` (`±3.5d`, `min_periods=24`) median and MAD. Non-hourly or `>30,000h` spans fall back to `DatetimeIndex` rolling `f"{window_hours}h"`. *(Note: comment at L301 mentions checking duplicate `(building, hour)` pairs, but no assertion is enforced — duplicates would overwrite in `mat`.)*
5. **Site 8 daily flatline protection:**
   - EDA (`task_B.md` L32) showed `91.86%` of Site 8 `meter 0` rows sit in exact **24-hour** constant positive steps (daily meter update behavior).
   - `FLATLINE_STRICT` sets `pos_min_hours[0] = 72` (and `FLATLINE_POS_ONLY_168H` sets `168`) to avoid dropping 24h steps. Moreover, Rule 2 is **disabled by default in `B05`** (`0.00%` removed at Site 8).
6. **Existing synthetic unit tests:**
   - **`task_B/src/cleaning.py` (`run_synthetic_tests`, L561–683): YES — 5 tests** invoked via `python -m src.cleaning`:
     - *Test 1:* Rule 1 cutoff (`2016-05-20 23:00` dropped, `2016-05-21 00:00` kept, M1/Site 1 kept) + `bool` dtype + input immutability (`assert_frame_equal`).
     - *Test 2:* Rule 2 missing-month gap break (40h Jan + 40h Mar kept), 80h stuck positive dropped, Site 8 24h daily steps kept, 200h zero dropped on M0 / kept on M1, shuffled row order preserved.
     - *Test 3:* Rule 3 Site 9 M0 48h outage (zeros dropped, 1 positive reading kept), Site 6 M1 200h winter spell (`>168h` kept), Site 15 M2 36h outage (`<=168h` dropped).
     - *Test 4:* Rule 4 Hampel across missing Feb (no bleed from Jan to Mar), `500k` spike dropped on M0 & M1, isolated `0.0` dropped on M0 / protected on M1.
     - *Test 5:* 1-arg `make_clean_mask(df)` contract signature + empty DataFrame edge case (`iloc[:0]`).
   - **`task_B/scripts/task_B.py`: NO synthetic tests** (only `--smoke-rows N` subsampling).
   - *Untested gaps to add in `tests/test_cleaning.py`:* Rule 3 missing-month truncation, `min_buildings < 5`, exact boundary `run_len == 168` vs `169`, `upper_only=True` (`HAMPEL_EXTREME_UPPER`), non-default pandas `Index`, `B05` non-zero commissioning rows in Site 0 `< 2016-05-21`, duplicate timestamps, `NaN` readings, and non-hourly Hampel fallback.

---

## 8. Why Historical Baselines Differ: `A00` vs `A09` vs `B00`

`A00` (`1.011991`) and `B00` (`1.017312`) are **NOT comparable on equal footing** — two factors changed simultaneously:

| Dimension | `A00` (Task A base) | `A09` (Task A final) | `B00` (Task B base) | `B00 − A00` | `B00 − A09` |
|---|---|---|---|---:|---:|
| Weather & Building | Raw (`load_raw`) | `prepare_weather` + `prepare_building` | `prepare_weather` + `prepare_building` | +Task A | Same |
| Feature class | `AFeatures` (**14 cols**) | `AFeatures` (**18 cols**: +4 `*_missing`) | `BasicFeatures` (**7 cols**) | −7 cols | −11 cols |
| Cleaning (`clean_fn`) | `None` | `None` | `None` | Same | Same |
| `rmsle` (`eval_mask`) | `1.011991` | `1.006458` | `1.017312` | **`+0.005321`** | **`+0.010854`** |
| `rmsle_all_rows` | `1.058076` | `1.052719` | `1.067770` | `+0.009694` | `+0.015051` |
| Meter 0 (Electric) | `0.738160` | `0.735594` | `0.751874` | `+0.013714` | `+0.016280` |
| Meter 1 (Chilled water) | `1.222274` | `1.217222` | `1.222530` | `+0.000256` | `+0.005308` |
| Meter 2 (Steam) | `1.364235` | `1.351878` | `1.361955` | `-0.002280` | `+0.010077` |
| Meter 3 (Hot water) | `1.454837` | `1.445240` | `1.451950` | `-0.002887` | `+0.006710` |
| Runtime (min) | `14.00` | `13.28` | `7.56` | −6.44 | −5.72 |

**Root causes:**
1. **Feature drop (`B00` vs `A09` = `+0.010854`):** On identical Task A prepared data, `B00` reverted from 18-col `AFeatures` to 7-col contract `BasicFeatures`, discarding `year_built`, `floor_count`, 5 weather columns (`cloud_coverage`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_direction`, `wind_speed`), and all 4 `*_missing` flags. This degraded all 4 meters (`M0 +0.016280`, `M1 +0.005308`, `M2 +0.010077`, `M3 +0.006710`) and roughly halved runtime.
2. **Task A data gain (`B00` vs `A00` = `+0.005321` net):** Even with only `air_temperature` and `dew_temperature` visible in `BasicFeatures`, Task A's timezone alignment + interpolation still improved heating meters in `B00` vs `A00` (`M2 −0.002280`, `M3 −0.002887`), while losing the 7 extra raw features dominated on `M0` (`+0.013714`) and `M1` (`+0.000256`).
3. **Downstream consequence (`B05` vs `A09`):** Without the 11 extra features, `B05` (`0.947198`) is actually worse than `A09` on `M2` (`+0.005858`) and `M3` (`+0.004938`) because the feature drop outweighs `B05`'s cleaning gain on M2/M3. Downstream `FeatureBuilder` (Task C) must include all Task A columns + `*_missing` flags.
4. **Missing true baseline:** Neither task ever logged **`raw data + BasicFeatures + BasicModel`** (no `AFeatures`, no `prepare_*`). Integrated ablation should record this anchor explicitly.

*(Minor secondary note: `AFeatures.transform` downcasts `hour`/`dayofweek` to `int8`, value-preserving; Windows hardware/LightGBM versions may also differ between the two teammates' machines.)*

---

## 9. Proposed Contract Changes in `task_A.md` and `task_B.md`

### From `task_A/reports/task_A.md` (L170–175)
1. **Include all Task A columns in Task C's `FeatureBuilder`:** Since `BasicFeatures` only uses 7 minimal columns, Task C should consume all 7 normalized weather columns, the 4 `*_missing` flags emitted by `prepare_weather`, and imputed `year_built`/`floor_count` from `prepare_building`. Retain `scripts/task_A.py` (`AFeatures`) to reproduce Task A's standalone ablation.
2. **Test `PEAK_LOCAL_HOUR = 15` during full integration (§7):** 9/16 North American sites peak around `15h` local time (Arizona Site 2 around `16h`; only European sites 1, 5, 12 peak at `14h`). Proposes a small ablation comparing `PEAK_LOCAL_HOUR = 14` (contract v1.0) vs `15` (or fold-train temperature–load correlation alignment) to check if `M0`/`M1` improve further.

### From `task_B/reports/task_B.md` (L165–171)
1. **Preserve `eval_mask` and never clean validation** inside `src/common.py` for fair cross-task comparison.
2. **Optional Hampel / extreme clipping specifically for linear models (Ridge, Task D):** While tree models (`LightGBM`/`CatBoost`) achieve best CV with `B05` (`use_hampel=False`), extreme multi-month anomalies such as `building_id 1099` (`M2`, `21.9M` peak vs `7,008` median across Mar–Jun) can skew `Ridge`. Proposes testing `use_hampel=True` or extreme-value clipping solely inside the Ridge pipeline during §7 integration.
3. **Log removal rates in `scripts/predict.py`:** When calling `make_clean_mask` on full 2016 training data for final Kaggle submission, print overall and per-meter removal percentages (expected to match `2.15%`: M0 `3.09%`, M1 `0.88%`, M2 `0.79%`, M3 `0.29%`) as a sanity check.

### Additional Limitations Flagged (Not Formal Contract Changes)
- **Task A (L160–166):** No DST handling; linear interpolation misses diurnal cycles across long gaps (up to `741h` `cloud_coverage` at Site 1, `202h` `air_temperature` at Sites 7/11); NOAA trace precip `precip_depth_1_hr == -1` (`18,051` rows / `4.33%`) left untouched; `year_built_missing` / `floor_count_missing` flags not ablated alongside `A09` MICE; weather ablation interactions with Task B/C/D untested. *(Also notes `Site 0 ≡ Site 8` and `Site 7 ≡ Site 11` share identical weather stations.)*
- **Task B (L157–161):** Long multi-month spikes (`building_id 1099` M2 `3,067h`, `building_id 778` M1 Sep) remain uncleaned (kept because removing them hurts 4-fold CV when anomalies span multiple folds, though potentially useful for 2017–2018 LB); minor transitional-season removal in Site 6 M1 (`6.89%`), Site 10 M1 (`6.71%`), Site 1 M3 (`1.59%`) could be refined with `air_temperature`; Task C/D interactions untested.
