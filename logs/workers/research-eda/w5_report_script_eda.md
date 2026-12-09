# W5-REPORT-SCRIPT-EDA — Report Generator & EDA Notebook Log

- **Task ID:** `W5-REPORT-SCRIPT-EDA` | **Role:** `research-eda` | **Resource class:** `LIGHT` (`OMP_NUM_THREADS=2`, `MPLBACKEND=Agg`) | **Gate:** `G10 prep`
- **Lock hygiene:** Did **NOT** touch `logs/.heavy_job.lock` or load full `train.csv`/`test.csv`.
- **Allowed writes verified:** Only `scripts/generate_report.py`, `notebooks/01_eda.ipynb`, 3 PNGs in `reports/figures/`, and this log file. Zero changes to `src/`, other `scripts/*.py`, `configs/`, `tests/`, `results/`, `artifacts/`, `task_A/`, `task_B/`, or root docs.

---

## 1. Deliverables & Verification Evidence

### 1.1 `scripts/generate_report.py`
- **Stats:** `1,731` lines, atomic writes (`.tmp.<pid>` + `os.replace`), forced `MPLBACKEND=Agg`, thread cap via `src.utils.apply_thread_caps(threads)` (default `2`).
- **Zero-fabrication contract:** Strictly reads actual CSV/JSON artifacts matching exact schemas of `scripts/{task_A,task_B,task_C,task_D,evaluate}.py` and `src/pipeline.py` (`scoped_path`: `<stem>.csv` for `full`, `<stem>_<profile>.csv` for `smoke`/`standard`). Missing files/metrics skip cleanly as `NOT RUN` (JSON `null`, **never `0`**).
- **CLI:**
  ```text
  python -m scripts.generate_report [--profile {smoke,standard,full}]
                                    [--figures-only] [--tables-only]
                                    [--check-consistency] [--only fig1,fig2,...]
                                    [--figures-dir PATH] [--tables-out PATH]
                                    [--summary-json PATH] [--threads N]
  ```
- **11 figure builders implemented (150 DPI RGBA):**
  1. `P_pipeline_architecture.png` *(explicitly labeled `[ILLUSTRATIVE DIAGRAM — NOT EMPIRICAL DATA]`)*
  2. `E_missingness_metadata_weather.png` *(actual `building_metadata` + `weather_{train,test}` + `precip_depth_1_hr` zero-`0.0` breakdown on Sites 7/11/15, `DEC-020`)*
  3. `E_timezone_alignment.png` *(actual UTC vs 14h local curves + `PEAK=14` vs `PEAK=15` sensitivity via `src.data`)*
  4. `E_site0_and_seasonal_zeros.png` *(from lightweight `data/cache/smoke/` with explicit scope badge + Site 0 `× 0.293071` kBTU→kWh EDA-only label)*
  5. `C_feature_ablation.png` *(`ablation_C` + `*_details.csv`: overall RMSLE + per-meter Δ heatmap vs `C00`, ACCEPT/REJECT colors)*
  6. `D_model_ablation.png` *(`ablation_D` + `*_details.csv`: masked vs all-rows RMSLE, per-meter bars, runtime)*
  7. `P_pipeline_ablation.png` *(`ablation_pipeline.csv`: `FINAL` vs `-A/-B/-C/-D` marginal impact)*
  8. `P_meter_fold_heatmap.png` *(`cv_results.csv`: Model × Meter and Model × Fold RMSLE heatmaps)*
  9. `P_ensemble_weights.png` *(`ensemble_weights.json`: stacked simplex weights + best single vs equal vs `selection_cv` vs `cross_fitted` OOF)*
  10. `P_feature_importance.png` *(optional top-20 from saved `feature_importance.{csv,json}`)*
  11. `P_error_analysis_residuals.png` *(`error_by_{site,primary_use,month}.csv` + `error_analysis_<profile>.json` quantiles)*
- **Auto-synced Markdown tables (`reports/_generated_tables.md`):** Delimited with `<!-- TABLE:<id> KIND:<kind> SOURCE:<rel_path> -->` blocks covering historical A/B, reproduced A/B (+ details), C00–C07, D00–D06, `cv_results`, `ensemble_weights`, `best_params`, `ablation_pipeline`, `temporal_eval` (`DIAGNOSTIC`), `error_by_*`, submission validation (`NOT SUBMITTED`), and figure inventory. *(Not written into `reports/_generated_tables.md` during this wave to respect the strict allowed-writes list; tested in scratch.)*
- **Consistency checker (`--check-consistency`):** Parses every `<!-- TABLE:... -->` block, verifies every numeric cell against source CSV/JSON within rounding tolerance, asserts missing/NaN stays `"null"` (never `"0"`), and validates PNG `IHDR` headers.

#### Verification Commands Run (All `exit 0`)
| Check | Command (abbreviated) | Result | Time / Peak RSS |
|---|---|---|---|
| Syntax check | `.venv/bin/python -m py_compile scripts/generate_report.py` | `PASS` (exit 0) | `<0.1s` |
| CLI help | `.venv/bin/python -m scripts.generate_report --help` | `PASS` (exit 0) | `<0.5s` |
| Generate 3 EDA figures (`reports/figures/`) | `... --profile full --figures-only --only P_pipeline_architecture,E_missingness_metadata_weather,E_timezone_alignment --threads 2` | `PASS` (3/3 generated) | `2.08s` / `0.643 GiB` |
| Live tables + consistency (scratch) | `... --profile full --tables-only --check-consistency --tables-out <scratch>/_generated_tables_test.md` | `PASS` (`blocks=6, cells=154, pngs=3, errors=0`) | `0.02s` / `0.200 GiB` |
| Full 11-fig missing-input skip check (scratch) | `... --profile full --figures-only --figures-dir <scratch>/test_figs` | `PASS` (`4 OK` incl. `E_site0_and_seasonal_zeros`, `7 SKIP NOT RUN`) | `2.78s` / `0.690 GiB` |
| Synthetic 7 deferred figures + tables + consistency (scratch, cleaned) | Synthetic `C/D/pipeline/cv_results/ensemble_weights/best_params/temporal/error_analysis/feature_importance` | `PASS` (`7/7 OK`; `blocks=12, cells=358, pngs=7, errors=0`) | `1.33s` / `0.316 GiB` |

*(Self-review bug fixed: `get_memory_info()` returns key `system_available_gib`, not `avail_gib`; updated and re-verified `avail_ram=3.80–4.61 GiB`.)*

---

### 1.2 Figures Written to `reports/figures/` (IHDR/pHYs Parsed — Zero Image Reads)

| Filename | Bytes | Dimensions (W×H px) | Color | DPI | Label / Data Scope |
|---|---:|---:|---|---|---|
| `P_pipeline_architecture.png` | `331,588` | `1855 × 793` | 8-bit RGBA | `150 × 150` | **Illustrative diagram** (explicitly labeled non-empirical) |
| `E_missingness_metadata_weather.png` | `180,393` | `2059 × 1018` | 8-bit RGBA | `150 × 150` | **Actual full** `building_metadata` (`1,449`) + `weather_{train,test}` (`417,016` / `420,864` grid), highlights `DEC-020` Sites 7/11/15 zero `0.0` precip |
| `E_timezone_alignment.png` | `357,222` | `1978 × 824` | 8-bit RGBA | `150 × 150` | **Actual full** `weather_{train,test}` (`417,016` rows) via `src.data`, before/after UTC→14h + `PEAK=14` vs `15` |

*(Scratch-verified only, not left in `reports/figures/`: `E_site0_and_seasonal_zeros.png` = `1873 × 796 px`, `253,232 B`, explicitly labeled `SMOKE SUBSET: 32 buildings, 608,203 rows`.)*

---

### 1.3 `notebooks/01_eda.ipynb`
- **Format:** Valid `nbformat` v4 JSON (`17` cells: `9` Vietnamese Markdown + `8` Python code cells), **`755,770 B`** (`~738 KiB`).
- **Zero duplicated pipeline logic:** Imports `src.config`, `src.common` (`eval_mask`, `fold_id`), `src.data` (`estimate_site_offsets`, `prepare_building`, `prepare_weather`), `src.cleaning` (`make_clean_mask`), `src.features` (`add_weather_features`), and `src.utils` (`get_peak_ram_gib`).
- **Contents:**
  1. Full 6-CSV dataset overview loaded read-only from `logs/workers/data-eng/wave0_data_env_audit.json` (`20,216,100` train / `41,697,600` test rows).
  2. Building metadata missingness + MICE `IterativeImputer` distributions (`r=0.5665` `floor_count`, `r=0.0766` `year_built`, `0` post-MICE NaNs).
  3. Weather missingness, `DEC-020` rain-only `NaN` precip on Sites `7/11/15`, and 16-site timezone offset verification (`train == combined` 16/16, `sum(|offset|)=85h`).
  4. Site-country holiday evidence audit (`DEC-019`: Northern Hemisphere, `°F→0.1°C` `.5`-tenth rounding count, integer `°C` on Site 5).
  5. `log1p(meter_reading)` distribution + **explicitly labeled EDA-only Site 0 `× 0.293071` (`kBTU → kWh`) chart** (`PROJECT_CONTRACT.md` §1) on `data/cache/smoke/` (`32` buildings, `608,203` rows — labeled `SMOKE SUBSET`).
  6. Anomaly EDA & `make_clean_mask` (`B05`): Site 0 `< 2016-05-21` error window, monthly zero seasonality M0–M3, Site 8 M0 daily 24h step protection verified (`64,817 / 64,817 = 100.00%` kept).
  7. `add_weather_features` preview on Site 0 (Jul 1–14, 2016): trailing 24h/72h rolling temp (`center=False`), `relative_humidity` (`[9.29, 100.00]%`).
  8. Synthesis linking EDA findings to `DEC-001`..`DEC-021`.
- **Execution evidence:**
  ```bash
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MPLBACKEND=Agg \
    .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=60 notebooks/01_eda.ipynb
  ```
  - **Exit code:** `0` | **Wall time:** **`5.75s`** | **Max RSS:** **`759,136,256 B` (`0.707 GiB`)** | **Swaps:** `0`
  - **Cells executed:** `8/8` | **Inline PNG plots:** **`5`** (rendered via headless `Agg` + `IPython.display.Image`, zero GUI, zero `UserWarning`) | **Errors:** `0` | **Stderr warnings:** `0`.

---

## 2. Wave 5 Ready Commands (Once Full C/D/Eval/Predict Finish)

```bash
# 1. Generate all available figures + reports/_generated_tables.md
OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -m scripts.generate_report --profile full --threads 2

# 2. Verify 100% numeric consistency across generated Markdown tables & PNG IHDR headers
OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -m scripts.generate_report --profile full --check-consistency --threads 2
```
