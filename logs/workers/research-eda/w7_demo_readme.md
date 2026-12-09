# W7-DEMO-NB-AND-README — Results Demo Notebook & Finalized README Log

- **Task ID:** `W7-DEMO-NB-AND-README` | **Role:** `research-eda` | **Resource class:** `LIGHT` (`OMP_NUM_THREADS=1`, `MPLBACKEND=Agg`) | **Gate:** `G10`
- **Allowed writes verified:** ONLY `notebooks/02_results_demo.ipynb`, `README.md`, and `logs/workers/research-eda/w7_demo_readme.md`. Zero edits to `reports/`, `notebooks/01_eda.ipynb`, `results/`, `artifacts/`, `outputs/`, `src/`, `scripts/`, or `tests/`. Zero `read_file` calls on PNG/JPG images. Zero multi-GB raw CSV loads.

---

## 1. `notebooks/02_results_demo.ipynb`

- **Format & size:** Valid `nbformat` v4 JSON, **`15` cells** (`8` Vietnamese Markdown + `7` Python code cells), **`458,813 B` (`~448 KiB`)**.
- **Zero duplicated pipeline logic:** Imports `src.config`, `src.common.build_base`, `src.models.LGBMModel`, `src.utils.get_peak_ram_gib`, and `joblib`.
- **Verified artifacts loaded dynamically:**
  - `results/historical/ablation_{A,B}_historical.csv`
  - `results/ablation_{A,B,C,D,pipeline}.csv`, `results/cv_results.csv`
  - `results/ensemble_weights.json`, `results/temporal_eval.{json,csv}`, `results/feature_importance.csv` (`208×8`, sums `100.0%` per meter)
  - `artifacts/manifests/{train_full,submission_full}.json`
- **4 headless inline PNG plots** (rendered via `Agg` + `io.BytesIO` + `IPython.display.Image`, zero GUI, zero `UserWarning`):
  1. End-to-end progression `A00 → A09 → B00 → B05/C00 → C07/D00 → D01 → D04 → D06_CF (0.802803)` colored by `protocol_tag` (`reference_cv` / `selection_cv` / `cross_fitted_oof`).
  2. Task C `C00–C07` ablation (color-coded `baseline`/`accept`/`reject`) + Task D per-meter grouped bars.
  3. `DEC-022` per-meter simplex weights stacked chart (`11` active fits, all 3 model families on M3) + single vs equal vs `selection_cv` vs `cross_fitted_oof` comparison.
  4. LOCO marginal impact (`NO_A/NO_B/NO_C/NO_D` all 4/4 helpful) + Top-12 mean feature importance (`10` GBDT full-2016 models).
- **Live Frozen Artifact Inference Demo (zero training):**
  - Reloaded `artifacts/preprocessors/full/m0/feature_builder.joblib` — verified `is_frozen_ is True`, `_inner_oof_maps_ is None`, `_fit_key_digest_ is None`, `last_transform_mode_ == "inference"`.
  - Reloaded actual full-2016 `artifacts/models/full/m0/D01.artifact` (`w = 0.644605`) & `artifacts/models/full/m0/D04.artifact` (`w = 0.355395`) via `LGBMModel.load()` *(note: model files use `.artifact` suffix per `meter_meta.json`, not `.joblib`)*.
  - Joined deterministic **64-row** `meter == 0` slice of `data/cache/smoke/test_subset.parquet` (**asserted NO `meter_reading` column!**) with `data/cache/full/building_prepared.parquet` & full-timeline `data/cache/full/weather_features.parquet` → `X.shape = (64, 52)`.
  - Blended in `log1p` space, inverted via `np.clip(np.expm1(pred_log), 0, None)`, asserted all finite & `>= 0` (`min=66.93, median=226.70, max=503.45, NaN=0`).
  - **`chunk_size=16` (4 chunks) vs single-batch (`64` rows) parity:** **`max_abs_diff_log = 0.000e+00`**, **`max_abs_diff_raw = 0.000e+00`** (`PASS <= 1e-12`).
- **Execution evidence:**
  ```bash
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg \
    .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.timeout=120 notebooks/02_results_demo.ipynb
  ```
  - **Exit code:** `0` | **Wall time:** **`4.24s`** | **Max RSS:** **`400,670,720 B` (`0.373 GiB`)** | **Swaps:** `0`
  - **Code cells:** `7/7` executed | **Inline PNGs:** `4` | **Errors:** `0` | **Stderr warnings:** `0`.

---

## 2. `README.md` (Finalized Vietnamese README)

- **Size:** `228` lines (verified via Python script below).
- **Sections covered:**
  1. Project overview + verified headline tables separating **Historical** (`results/historical/`, `0o444`) vs **Reproduced Full 20.2M CV** (`A00, A09, B00, B01, B03a, B05/C00, C01..C07, D00..D06, D06_EQUAL, D06_SELCV, D06_CF`), explicitly tagged `reference_cv` / `selection_cv` / `cross_fitted_oof` / `DIAGNOSTIC`, `DEC-022` simplex weights (`11` fits, all 3 families on M3), LOCO (`NO_A..NO_D` with masked & `all_rows`), and `T1–9→T10–12` (`1.032539`, `M0=0.591731`).
  2. Hardware & environment setup (macOS `26.0.1` arm64, M1 Pro 10c `8P+2E`, 16 GiB RAM, Python `3.12.4` `.venv`, Homebrew `libomp 23.1.7`, `pyarrow>=17,<20` `DEC-021`, `requirements*.txt`).
  3. Workspace structure & read-only preservation policy (`data/raw/` relative symlinks → `ashrae-energy-prediction (2)/`, `task_A/` & `task_B/` preserved, `results/historical/*` `0o444`).
  4. Profiles (`smoke` `608,203` / `standard` `5,475,543` / `full` `20,216,100` train + `41,697,600` test, no random row sampling) & resource controls (`HeavyJobLock`, `6` threads default, `6.5/9.5 GiB` soft/hard RSS — max measured **`6.24 GiB`** [`6.2427 GiB` on `D03`], `data/cache/` **`5.75 GiB`** [`5.7467 GiB` `<= 25 GiB`]).
  5. **Strict Verified CLI Commands vs Exact Unrun Monolithic Orchestrator Note:** Lists exact step-by-step phase commands executed with `exit 0`; explicitly marks monolithic `run_all --profile full --resume` and `run_all --profile standard --resume` as **NOT run as a single command** (while noting `run_all --profile smoke` verified `--dry-run` & `--from-step train --to-step predict --resume`).
  6. Deliverables guide (`reports/task_{A..D}.md`, `reports/final_report.md`, `reports/presentation.{md,pptx}`, `reports/defense_guide.md`, `notebooks/{01_eda,02_results_demo}.ipynb`, `outputs/submission.csv` `796,110,351 B` SHA-256 `8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b` `NOT SUBMITTED`, `artifacts/{models,preprocessors}/full/` `177.61 MiB`, `ASHRAE-GEPIII-v1.0.0-Review.zip` exclusion note).
  7. **`FeatureBuilder()` programmatic default vs `results/selected_features.json` (`DEC-023`)** with tested Python snippet.
  8. Honest limitations (`DEC-006`, `DEC-011`, `DEC-013`, `DEC-017`, `DEC-019`, `DEC-020`, `Rule 3` boundary truncation, `b1099` `M2` unclipped test `max=34,958,225.49`) + Kaggle **`NOT SUBMITTED`** manual upload guide (`DEC-010`).
- **Automated audit:** Fixed 1-ULP rounding catch on `D03` `M2` (`1.561419` → `1.561420`) and added `all_rows` for all 4 LOCO entries → **`156/156` numeric checks PASS** + `DEC-023` Python snippet tested **PASS**.
