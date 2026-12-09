# Wave 0 Data & Environment Audit (`W0-DATA`)

- **Task ID**: `W0-DATA` | **Role**: `data-eng` | **Gate**: `G0` | **Mode**: Read-only audit
- **Workspace**: `<REPO_ROOT>`
- **Machine-readable manifest**: [`logs/workers/data-eng/wave0_data_env_audit.json`](./wave0_data_env_audit.json)
- **Raw data modification check**: None (`ashrae-energy-prediction (2)/`, `task_A/`, `task_B/`, root docs, and `.docx` untouched).

## Executive Summary

- **Hardware**: Apple M1 Pro (`arm64`), **10 physical / 10 logical cores** (8 P-cores + 2 E-cores), **16.0 GiB unified RAM** (`58%` free reported by `memory_pressure -Q`, but `3.91 GiB` compressed + `3.07 GiB / 4.00 GiB` swap already used), **394 GiB free disk** (`393.84 GiB` exact, 56% full).
- **OS & Git**: macOS **26.0.1** (Build `25A362`, Darwin `25.0.0`); `git 2.50.1 (Apple Git-155)`. Workspace is **not** currently a git repository.
- **Python & `libomp` Blockers for Wave 1**:
  - Default `python3` in `PATH` is `/opt/miniconda3/bin/python3` (**3.14.7**) — bare (`tqdm` only) and **not recommended** due to Python 3.14 binary-wheel risk for GBDT libraries.
  - Best existing Python 3.10+ base is `/opt/anaconda3/bin/python3` (**3.12.4**, `arm64`), which already has `numpy 1.26.4`, `pandas 2.2.2`, `pyarrow 14.0.2`, `scipy 1.13.1`, `scikit-learn 1.4.2`, `matplotlib 3.8.4`, `seaborn 0.13.2`, `pytest 8.4.2`, `psutil 5.9.0`, `numba 0.59.1`, `statsmodels 0.14.2`.
  - **Missing across all environments**: `lightgbm`, `xgboost`, `catboost`, `torch`, `optuna`, `polars`, `duckdb`, `holidays`, `shap`.
  - **Homebrew `libomp` is NOT installed** (`/opt/homebrew/opt/libomp` does not exist, even though `brew --prefix libomp` echoes that path). An `arm64` `libomp.dylib` exists inside Anaconda (`/opt/anaconda3/lib/libomp.dylib`, `llvm-openmp-14.0.6`), but pip/uv `lightgbm` wheels should get `/opt/homebrew/bin/brew install libomp`.
- **Dataset Integrity**: All 6 canonical ASHRAE CSVs (`2,610,923,746` bytes = `2.4316 GiB`) passed streaming validation (`chunksize=1,000,000`, `62.51s`, peak RSS `928.16 MiB`). Zero NaNs/infs/negatives in `train.meter_reading`; zero duplicate keys in `building_metadata`, `weather_train`, `weather_test`, and `train`; `test.csv` and `sample_submission.csv` match 1:1 on `41,697,600` rows with `row_id` strictly `0..41,697,599`.
- **Group Note `.docx`**: Clarifies sequential reuse of Task A (`src/data.py`) + Task B (`src/cleaning.py`) as Task C's `C00` baseline with step-by-step `run_cv` ablation (`results/ablation_C.csv`), contrasts against Group 17 (Ridge on meter 0), and mandates **Out-of-Fold (OOF)** computation inside train for building/hour/dow consumption statistics.

---

## 1. Hardware, OS & Memory Baseline

| Item | Value |
|---|---|
| `uname -a` | `Darwin <LOCAL_HOST> 25.0.0 Darwin Kernel Version 25.0.0: Wed Sep 17 21:41:45 PDT 2025; root:xnu-12377.1.9~141/RELEASE_ARM64_T6000 arm64` |
| macOS version | `macOS 26.0.1` (`BuildVersion: 25A362`) |
| CPU | `Apple M1 Pro` — `10` physical / `10` logical cores (`8` performance + `2` efficiency, no SMT) |
| GPU | `Apple M1 Pro` — `16` GPU cores, `Metal 4` (unified memory shared with CPU) |
| Total RAM (`sysctl hw.memsize`) | `17,179,869,184` bytes (`16.0 GiB`, `1,048,576` pages × `16,384` B) |
| `memory_pressure -Q` | System-wide memory free percentage: **`58%`** |
| `vm_stat` snapshot (GiB) | Free `0.11` (`7,499`p) · Active `4.41` (`289,306`p) · Inactive `4.34` (`284,099`p) · Speculative `0.07` (`4,451`p) · Wired `2.36` (`154,745`p) · Compressor occupied `3.91` (`255,954`p, storing `15.54 GiB` logical / `1,018,520`p) · File-backed `2.48` · Anonymous `6.34` |
| Swap (`sysctl vm.swapusage`) | `3,144.38 MiB` used / `4,096.00 MiB` total (`951.62 MiB` free, encrypted) |
| Disk (`df -h .` / `df -k .`) | `/dev/disk3s5` (`/System/Volumes/Data`): `926Gi` size, `495Gi` used, **`394Gi` avail** (`412,975,696` 1K-blocks = `393.84 GiB`), `56%` capacity |

---

## 2. Toolchain, Homebrew / `libomp` & Python Environments

- **Git**: `git version 2.50.1 (Apple Git-155)` — workspace is **not** a git repository (`fatal: not a git repository`).
- **Compiler**: Xcode CLT `/Library/Developer/CommandLineTools` — `Apple clang version 17.0.0 (clang-1700.3.19.1)`, target `arm64-apple-darwin25.0.0`.
- **Homebrew**:
  - Active ARM64 brew: `/opt/homebrew/bin/brew` (**Homebrew 7.0.19**). Note `/opt/homebrew/bin` appears duplicated in `PATH`.
  - Legacy `/usr/local/bin/brew` symlink is **broken** on macOS 26.0.1 (`MacOSVersion::Error`). Always invoke `/opt/homebrew/bin/brew` explicitly when needed.
- **`libomp` (required by LightGBM on macOS ARM64)**:
  - Homebrew `libomp`: **NOT installed** (`brew list --versions libomp` fails; `/opt/homebrew/opt/libomp` and Homebrew cache absent).
  - Anaconda `libomp`: **PRESENT** at `/opt/anaconda3/lib/libomp.dylib` (`llvm-openmp-14.0.6-hc6e5704_0`, verified `Mach-O 64-bit dynamically linked shared library arm64`).
- **Package managers**: `uv 0.13.10` (`/opt/homebrew/bin/uv`), `conda 26.7.1` (`/opt/miniconda3/bin/conda`). No `mamba`, `micromamba`, `poetry`, `pipenv`, or workspace virtualenvs (`pyvenv.cfg`).

### Python Binaries Discovered

| Binary Path | Version | Arch | >= 3.10 | Dists | Installed ML Packages | Status |
|---|---|---:|:---:|---:|---|---|
| `/opt/miniconda3/bin/python3` *(default)* | `3.14.7` | `arm64` | Yes | 84 | `tqdm==4.70.0` | Avoid for GBDT venv (3.14 wheel risk) |
| `<HOME>/.local/share/uv/python/cpython-3.13-macos-aarch64-none/bin/python3` | `3.13.18` | `arm64` | Yes | 1 | *(none)* | Fallback only |
| `/opt/anaconda3/bin/python3` | `3.12.4` | `arm64` | Yes | 387 | `numpy==1.26.4`, `pandas==2.2.2`, `pyarrow==14.0.2`, `scipy==1.13.1`, `scikit-learn==1.4.2`, `matplotlib==3.8.4`, `seaborn==0.13.2`, `plotly==5.22.0`, `joblib==1.4.2`, `tqdm==4.66.4`, `pytest==8.4.2`, `psutil==5.9.0`, `statsmodels==0.14.2`, `numba==0.59.1` | **Recommended base (3.12)** |
| `/usr/bin/python3` | `3.9.6` | `arm64` | No | — | *(Apple CLT system python)* | Ineligible (`<3.10`) |
| `/opt/anaconda3/envs/course/bin/python3` | `3.8.20` | `arm64` | No | 128 | `numpy==1.24.4`, `pandas==2.0.3`, `scipy==1.10.1`, `scikit-learn==1.3.2`, `matplotlib==3.7.5`, `seaborn==0.13.2`, `joblib==1.4.2`, `tqdm==4.70.1`, `psutil==7.2.2` | Ineligible (`<3.10`) |

**Missing across all environments**: `lightgbm`, `xgboost`, `catboost`, `torch`, `optuna`, `polars`, `duckdb`, `holidays`, `shap`.

---

## 3. Raw Dataset Audit (`ashrae-energy-prediction (2)/`)

Audit executed with `/opt/anaconda3/bin/python3` (`pandas 2.2.2`) using chunked streaming (`chunksize=1,000,000` rows for `train.csv`, `test.csv`, and `sample_submission.csv`; `test.csv` and `sample_submission.csv` read in lockstep). Elapsed: **`62.51s`**, Peak RSS: **`928.16 MiB`**. No extra files exist in the dataset folder.

### 3.1 File Inventory & SHA-256 Checksums

| Filename | Bytes | MiB | Line Ending | Data Rows | Header Columns | SHA-256 |
|---|---:|---:|:---:|---:|---|---|
| `building_metadata.csv` | `45,527` | `0.043` | `LF` | `1,449` | `site_id, building_id, primary_use, square_feet, year_built, floor_count` | `357bf585047359e9dfbaef2935453429f8ec19e5e80c08a8eb066789f28c4070` |
| `weather_train.csv` | `7,450,075` | `7.105` | `LF` | `139,773` | `site_id, timestamp, air_temperature, cloud_coverage, dew_temperature, precip_depth_1_hr, sea_level_pressure, wind_direction, wind_speed` | `81022191f16dacc21494c15dac7975611cb39922fc7332e419a857cbb00cc125` |
| `weather_test.csv` | `14,787,908` | `14.103` | `LF` | `277,243` | `site_id, timestamp, air_temperature, cloud_coverage, dew_temperature, precip_depth_1_hr, sea_level_pressure, wind_direction, wind_speed` | `ba8021675ca99796e4bf9087793b955c84822a0cef24a15d7ecc7dc63dcd1423` |
| `train.csv` | `678,616,640` | `647.179` | `LF` | `20,216,100` | `building_id, meter, timestamp, meter_reading` | `2d75e0c4cfa93818647cf5272ef8d48f9cf8e9d3479dde357faae381d1abbcb3` |
| `test.csv` | `1,462,461,085` | `1,394.712` | `LF` | `41,697,600` | `row_id, building_id, meter, timestamp` | `3b3d9ce771a2266500e085717d9959bd37674fb3573397955953523d06d6aa2b` |
| `sample_submission.csv` | `447,562,511` | `426.829` | `LF` | `41,697,600` | `row_id, meter_reading` | `3f3eb7738f5649203e603fa4c6bad89c7c560e360ede3c94d5c726d813009f28` |
| **Total** | **`2,610,923,746`** | **`2,489.971`** *(2.4316 GiB)* | `LF` | — | All 6 files end with trailing newline | — |

### 3.2 Missing-Value Counts per Column

- **`train.csv`**, **`test.csv`**, **`sample_submission.csv`**: **`0` missing values** in every column.
- **`building_metadata.csv`** (`1,449` rows): `site_id=0`, `building_id=0`, `primary_use=0`, `square_feet=0`, **`year_built=774` (`53.42%`)**, **`floor_count=1,094` (`75.50%`)**.
  - Numeric ranges: `square_feet` `[283, 875,000]` (median `57,673`, 0 zeros/neg), `year_built` `[1900, 2017]` (median `1970`), `floor_count` `[1, 26]` (median `3`). `primary_use` has `16` categories (top 5: `Education` 549, `Office` 279, `Entertainment/public assembly` 184, `Public services` 156, `Lodging/residential` 147).

| Weather Column | `weather_train` Missing (%) | `weather_train` [Min, Max] | `weather_test` Missing (%) | `weather_test` [Min, Max] |
|---|---:|---|---:|---|
| `site_id` | `0` (0.00%) | `[0, 15]` | `0` (0.00%) | `[0, 15]` |
| `timestamp` | `0` (0.00%) | `2016-01-01 00:00:00` → `2016-12-31 23:00:00` | `0` (0.00%) | `2017-01-01 00:00:00` → `2018-12-31 23:00:00` |
| `air_temperature` | `55` (0.04%) | `[-28.9, 47.2]` | `104` (0.04%) | `[-28.1, 48.3]` |
| `cloud_coverage` | `69,173` (49.49%) | `[0.0, 9.0]` | `140,448` (50.66%) | `[0.0, 9.0]` |
| `dew_temperature` | `113` (0.08%) | `[-35.0, 26.1]` | `327` (0.12%) | `[-31.6, 26.7]` |
| `precip_depth_1_hr` | `50,289` (35.98%) | `[-1.0, 343.0]` *(`5,780` trace `-1`)* | `95,588` (34.48%) | `[-1.0, 597.0]` *(`12,271` trace `-1`)* |
| `sea_level_pressure` | `10,618` (7.60%) | `[968.2, 1045.5]` | `21,265` (7.67%) | `[972.0, 1050.1]` |
| `wind_direction` | `6,268` (4.48%) | `[0.0, 360.0]` *(`3,301` eq `360`)* | `12,370` (4.46%) | `[0.0, 360.0]` *(`6,153` eq `360`)* |
| `wind_speed` | `304` (0.22%) | `[0.0, 19.0]` | `460` (0.17%) | `[0.0, 24.2]` |

- **100%-missing site weather columns (identical in `weather_train` and `weather_test`)**:
  - Site `1`: `precip_depth_1_hr`
  - Site `5`: `precip_depth_1_hr`, `sea_level_pressure`
  - Site `7`: `cloud_coverage`
  - Site `11`: `cloud_coverage`
  - Site `12`: `precip_depth_1_hr`
- **Weather hourly grid gaps**: `weather_train` covers `8,784` unique hourly timestamps (2016 leap year) with `139,773 / 140,544` rows (`771` missing site-hours); `weather_test` covers `17,520` unique hourly timestamps (2017–2018) with `277,243 / 280,320` rows (`3,077` missing site-hours). Note Sites `7` and `11` have identical row counts in both train (`8,614`) and test (`16,573`).

### 3.3 Timestamps, Key Uniqueness & Alignment Checks

| Check | Result | Details |
|---|---|---|
| `building_metadata.building_id` uniqueness | **PASS** | `1,449` unique, `0` duplicates, contiguous `0..1448` |
| `weather_train` dup `(site_id, timestamp)` | **PASS** | `0` duplicate rows; `0` non-hourly timestamps |
| `weather_test` dup `(site_id, timestamp)` | **PASS** | `0` duplicate rows; `0` non-hourly timestamps |
| `train.csv` timestamp range & format | **PASS** | `2016-01-01 00:00:00` → `2016-12-31 23:00:00`, `0` bad/non-hourly, globally non-decreasing |
| `train.csv` dup `(building_id, meter, timestamp)` | **PASS** | `0` duplicates (exact check exploiting global timestamp monotonicity) |
| `test.csv` timestamp range & format | **PASS** | `2017-01-01 00:00:00` → `2018-12-31 23:00:00`, `0` bad/non-hourly |
| `test.csv` ordering note | **INFO** | **Not** globally monotonic by `timestamp` or `(building_id, meter)`: arranged in site blocks (`first_pair_inv` at `row_id=129`; `first_ts_inv` at `row_id=2,260,080` = Site 0 → Site 1 boundary). Exact `(building_id, meter, timestamp)` dup check not run in streaming pass, but all `2,380` pairs have **exactly `17,520` rows** (`2,380 × 17,520 = 41,697,600`). Always preserve `row_id` during inference. |
| `test` vs `sample_submission` row count | **PASS** | Exact match: `41,697,600` == `41,697,600` |
| `test.row_id` & `sample_submission.row_id` | **PASS** | Both strictly equal `0..41,697,599` (monotonic, unique, contiguous); `0` lockstep mismatches |
| `sample_submission.meter_reading` | **PASS** | All `41,697,600` values are `0.0` (`0` NaN/inf/neg/non-zero) |
| Building & `(building_id, meter)` integrity | **PASS** | Exact same `1,449` buildings (`0..1448`) and exact same `2,380` `(building_id, meter)` pairs in `train` and `test` (`0` unknown, `0` train-only, `0` test-only). `train` lacks `689,820` (`3.30%`) rows vs full `2,380 × 8,784 = 20,905,920` grid. |

### 3.4 Meter Row Counts & `train.meter_reading` Integrity

- Overall `train.meter_reading`: **`0` NaN**, **`0` +inf/-inf**, **`0` negative (`< 0`)**, `1,873,976` exact zeros (**`9.2697%`**), `18,342,124` positive (`> 0`), range `[0.0, 21,904,700.0]`.
- Domain anomaly spot-checks:
  - **Site 0, meter 0 before `2016-05-21 00:00:00`**: `348,560` rows, of which `344,577` (**`98.86%`**) are `0.0`.
  - **Building 1099, meter 2 max**: `21,904,700.0` (the global maximum of `train.csv`).

| Meter | Type | Unique Buildings | `train` Rows | `train` Zeros (%) | `train` Neg / NaN | `train` Max | `test` Rows (`×17,520`) |
|---:|---|---:|---:|---:|---:|---:|---:|
| `0` | Electricity | `1,413` | `12,060,910` | `530,169` (4.40%) | `0 / 0` | `79,769.0` | `24,755,760` |
| `1` | Chilled water | `498` | `4,182,440` | `656,504` (15.70%) | `0 / 0` | `880,374.0` | `8,724,960` |
| `2` | Steam | `324` | `2,708,713` | `346,960` (12.81%) | `0 / 0` | `21,904,700.0` | `5,676,480` |
| `3` | Hot water | `145` | `1,264,037` | `340,343` (26.93%) | `0 / 0` | `160,187.0` | `2,540,400` |
| **Total** | — | **`2,380` pairs** | **`20,216,100`** | **`1,873,976` (9.27%)** | **`0 / 0`** | **`21,904,700.0`** | **`41,697,600`** |

### 3.5 `site_id` List & Counts (`0..15`)

All 16 sites (`[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]`) are present across all tables (`train`/`test` mapped via `building_metadata.building_id`).

| `site_id` | Buildings | `weather_train` *(missing / 8,784)* | `weather_test` *(missing / 17,520)* | `train` Rows | `test` Rows |
|---:|---:|---:|---:|---:|---:|
| `0` | 105 | 8,784 *(0)* | 17,520 *(0)* | 1,076,662 | 2,260,080 |
| `1` | 51 | 8,763 *(21)* | 17,287 *(233)* | 553,357 | 1,103,760 |
| `2` | 135 | 8,783 *(1)* | 17,520 *(0)* | 2,530,312 | 5,063,280 |
| `3` | 274 | 8,780 *(4)* | 17,517 *(3)* | 2,370,097 | 4,800,480 |
| `4` | 91 | 8,783 *(1)* | 17,516 *(4)* | 746,746 | 1,594,320 |
| `5` | 89 | 8,755 *(29)* | 17,241 *(279)* | 781,776 | 1,559,280 |
| `6` | 44 | 8,782 *(2)* | 17,504 *(16)* | 668,133 | 1,401,600 |
| `7` | 15 | 8,614 *(170)* | 16,573 *(947)* | 366,681 | 735,840 |
| `8` | 70 | 8,784 *(0)* | 17,520 *(0)* | 567,915 | 1,226,400 |
| `9` | 124 | 8,780 *(4)* | 17,481 *(39)* | 2,679,323 | 5,361,120 |
| `10` | 30 | 8,782 *(2)* | 17,476 *(44)* | 411,407 | 876,000 |
| `11` | 5 | 8,614 *(170)* | 16,573 *(947)* | 119,459 | 245,280 |
| `12` | 36 | 8,755 *(29)* | 17,279 *(241)* | 315,909 | 630,720 |
| `13` | 154 | 8,783 *(1)* | 17,519 *(1)* | 2,711,763 | 5,413,680 |
| `14` | 102 | 8,777 *(7)* | 17,516 *(4)* | 2,501,506 | 5,045,760 |
| `15` | 124 | 8,454 *(330)* | 17,201 *(319)* | 1,815,054 | 4,380,000 |
| **Total** | **1,449** | **139,773 *(771)*** | **277,243 *(3,077)*** | **20,216,100** | **41,697,600** |

---

## 4. Root `.docx` Group Note Extraction *(Redacted in Public Copy — DEC-P09-02)*

> **Public copy notice:** This file is a sanitized public copy derived from local baseline `4f00d556`. Informal private team chat filename, verbatim text, and unconfirmed personal names have been redacted per `DEC-P09-02` / `DEC-P09-07`. Local machine paths have been replaced with placeholders per `DEC-P09-01`. The original unredacted audit log remains preserved offline in the private local workspace.

- **File status:** Excluded from public branch (untracked private note; `9,783` bytes; SHA-256 `3ef7488d0abfd2952d5e2a092ee271f553e1f9f949e2ae794ab1398907809759`; `17` paragraphs, `0` tables, `0` external hyperlinks).
- **Non-personal technical workflow summary only:**
  1. Combine `src/data.py` (Task A) + `src/cleaning.py` (Task B) + `BasicFeatures` + `BasicModel` as the `C00` baseline.
  2. Evaluate each Task C feature group via step-by-step 4-fold `run_cv` ablation on an untouched validation set (`results/ablation_C.csv`).
  3. Compute any target consumption statistics strictly out-of-fold within training folds.
  4. Keep `src/config.py` and `src/common.py` immutable across task handoffs.

---

## 5. Recommended Environment, Thread Cap & RAM Policy

### 5.1 Environment Setup (Wave 1 Action Items)

1. Install OpenMP for ARM64 LightGBM wheels: `/opt/homebrew/bin/brew install libomp` (do **not** use broken `/usr/local/bin/brew`).
2. Create an isolated **Python 3.12** environment (`.venv` via `uv venv --python 3.12` using `/opt/anaconda3/bin/python3` or conda env `ashrae-py312`). Avoid default Python `3.14.7`.
3. Pin `pandas==2.2.*` (avoids pandas 3.x copy-on-write and `freq='H'` compatibility breakage in historical Task A/B code) and install missing packages: `lightgbm`, `xgboost`, `catboost`, `holidays`, `optuna`, `pytest`, `pyarrow`, `psutil` (plus `torch` / `polars` / `shap` only if required by approved plan).

### 5.2 CPU Thread Cap (Apple M1 Pro: 8P + 2E = 10 cores)

| Workload Class | Max Concurrent Jobs | Thread Cap (`n_jobs` / `num_threads`) | Environment Variables |
|---|---:|---:|---|
| **HEAVY** (LightGBM / XGBoost / CatBoost / CV) | **1** | **`6`** default (`8` exclusive max) | `OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 NUMEXPR_NUM_THREADS=6` |
| **LIGHT** (tests, EDA, plots, Parquet prep) | 2–3 | **`2`** (or `1`) | `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2` |

*Rationale*: Staying at 6–8 threads keeps OpenMP workers on the 8 Performance cores (avoiding E-core barrier stalls) and preserves OS/swarm responsiveness. Never run two HEAVY training jobs simultaneously.

### 5.3 RAM Policy (16.0 GiB Unified Memory — `3.07 GiB` Swap Already Active)

- **Soft peak RSS ceiling**: **`6.5 GiB`** per active training process.
- **Hard danger ceiling**: **`9.5 GiB`** (triggers severe swap thrashing / macOS memory pressure).
- **Mandatory data hygiene**:
  - Downcast on load: `building_id` → `int16`/`uint16`, `site_id` → `int8`/`uint8`, `meter` → `int8`/`uint8`, `row_id` → `int32`/`uint32`, `primary_use` → `category`, continuous features & targets → `float32` (`40` cols on `20.2M` rows = `~3.0 GiB` in `float32` vs `~6.0 GiB` in `float64`).
  - **Never materialize full `41.7M`-row `test.csv` feature matrix in RAM**: stream inference in **`1,000,000`–`2,000,000`-row chunks** (or per-site / per-meter partitions) aligned back strictly by `row_id`.
  - Compute weather lags, rolling windows (24h/72h), and circular transforms on the tiny hourly weather grid (`140,544` train / `280,320` test rows, `<30 MiB`) **before** joining to `train`/`test`.
  - Cache processed intermediates as compressed **Parquet** (abundant **`394 GiB`** free disk; recommended cache budget `<= 25 GiB`).
  - Call `del` + `gc.collect()` between CV folds and model families; pass `free_raw_data=True` to LightGBM; avoid `fork`-based multiprocessing over large DataFrames.
