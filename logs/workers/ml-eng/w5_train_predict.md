# W5-FULL-TRAIN-PREDICT — Full Training, Feature Importances & Chunked Submission Report (`ml-eng`)

- **Task ID:** `W5-FULL-TRAIN-PREDICT` (Board `#66`) | **Gates:** `G7` & `G8` | **Status:** `REVIEW_READY` (`TOTAL_ERRORS=0`)
- **Date (UTC):** `2026-12-09` (`04:02:18Z` – `04:54:43Z`)
- **Hardware & Policy:** Apple M1 Pro (`8P+2E`, `16.0 GiB` unified RAM), `threads=6`, sequential per-meter training & `1,000,000`-row chunked inference, zero nested parallelism, `logs/.heavy_job.lock` acquired & released (`FREE`)
- **Total Active Wall Runtime:** **`49.72 min` (`2,983.3s`)** (`train full`: `1,394.9s` / `23.25m`; `predict + validate full`: `1,578.4s` / `26.31m` [`1,471.2s` infer + `107.2s` streaming val]; `smoke train+predict`: `8.2s`; `run_all smoke resume`: `3.4s` + `0.0s`)
- **Max Peak RSS:** **`5.3623 GiB`** (`train full`; `predict+validate full` peak **`2.6407 GiB`** — both strictly below `6.5 GiB` soft / `9.5 GiB` hard caps)
- **Cache Disk Footprint:** **`5.7467 GiB`** (`<= 25.0 GiB` limit; includes `data/cache/full/pred_chunks/` = `759.27 MiB` and `data/cache/smoke/pred_chunks/` = `1.80 MiB`)
- **Code & Isolation Integrity:** **`0` modified tracked files** across `src/`, `scripts/`, `configs/`, `tests/`, `reports/`, `results/` (Phase 01–04 `results/*` 100% untouched during concurrent `qa-verifier` & `academic-writer` reads; `results/historical/*` `4/4` `0o444`).
- **Kaggle Upload Status:** **`NOT SUBMITTED`** (`DEC-010` — automated submission strictly forbidden).

---

## 1. Step 1 — Full 2016 Final Model Training (`G7`)

- **Command:** `.venv/bin/python -m scripts.train --profile full --resume --threads 6`
- **Inputs (frozen):** `results/selected_features.json` (`C07`, `52` features, `categorical_cols=['building_id', 'site_id', 'primary_use_code']`), `results/best_params.json`, `results/ensemble_weights.json` (`DEC-022`, `thr=0.005`, `11` active components; all `0.0`-weight components **skipped**).
- **Iteration Scaling Policy (`DEC-009`):** Fixed `round(mean_cv_best_iter * 1.15)` clamped to `[min_iters, min(5000, round(fallback * 1.25))]`, `early_stopping_rounds = None` (zero validation/test label peeking!).
- **Cleaning (`B05` `make_clean_mask`, full 12-month 2016, zero boundary truncation):**
  - Total: **`19,782,113 / 20,216,100` kept** (`433,987` = **`2.1467%`** removed)
  - `M0`: `11,688,669 / 12,060,910` (`-372,241`, `-3.0863%`)
  - `M1`: `4,145,699 / 4,182,440` (`-36,741`, `-0.8785%`)
  - `M2`: `2,687,370 / 2,708,713` (`-21,343`, `-0.7879%`)
  - `M3`: `1,260,375 / 1,264,037` (`-3,662`, `-0.2897%`)
- **Runtime:** **`1,394.935s` (`23.25 min`)** | **Peak RSS:** **`5.3623 GiB`**
- **Frozen `FeatureBuilder` Verification (`4/4` meters):** `is_frozen_ == True`, `_inner_oof_maps_ is None`, `_fit_key_digest_ is None` after reload.
- **Immediate Reload Parity (`256`-row deterministic check, `11/11` models):** **`max_abs_diff = 0.000e+00`** on every single model and meter!
- **Total Binary Artifact Size (`11` models + `4` preprocessors):** **`177.61 MiB` (`186,237,146 B`)** (`177.64 MiB` / `186,271,520 B` including `meter_meta.json` & `feature_schema.json`).

### 1.1 Per-Meter Active Models, Iterations, Sizes & SHA-256 Checksums

| Meter | Kind | Component | Type | Weight (`DEC-022`) | Final Iters (`×1.15`) | Fit Time (s) | Reload Parity | Size (MiB) | Size (Bytes) | SHA-256 |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `0` | preprocessor | `feature_builder` | frozen | — | — | — | `0.000e+00` | `0.011` | `11,166` | `2bb687d4c6c3880d992a5fe4916c1b835ece6d7330c31fbb07ab0543350b6eb1` |
| `0` | model | `D01` | `lgbm` | `0.644605` | `1,142` | `178.5` | `0.000e+00` | `9.077` | `9,517,879` | `e7d5e844e1676db8154bd69502780f357991579d64ba0ca1997de7aeb7b73a50` |
| `0` | model | `D04` | `lgbm` | `0.355395` | `388` | `109.1` | `0.000e+00` | `9.533` | `9,996,188` | `f797310431cfc6f643e4a94d87b3d04858c27d93c03f45cc0ab24119fbbb360e` |
| `1` | preprocessor | `feature_builder` | frozen | — | — | — | `0.000e+00` | `0.011` | `10,958` | `c97200238de88e726dc294ca982b9e5f546908d3dbce0396cd47a17fbafba34d` |
| `1` | model | `D01` | `lgbm` | `0.240173` | `1,906` | `121.1` | `0.000e+00` | `13.479` | `14,133,294` | `a37b6ebf673aec136a63c5ee016f14e345f1ce886f4bebf296d33a3de438741` |
| `1` | model | `D04` | `lgbm` | `0.759827` | `3,047` | `306.6` | `0.000e+00` | `53.697` | `56,305,230` | `bf4aead871363263fe24afd501631e3028160531c87b7e3ab0bf70428ee530a3` |
| `2` | preprocessor | `feature_builder` | frozen | — | — | — | `0.000e+00` | `0.011` | `11,150` | `838f53cd822a07cecdb0f72c948d19bd8a42ed51508e02f93a643f06bcfc42ee` |
| `2` | model | `D01` | `lgbm` | `0.303277` | `1,894` | `95.8` | `0.000e+00` | `13.049` | `13,682,455` | `be2fcccb5835a9fa885c6fe01389fa6988d58b0e320e42dbe72f9eec616c3f92` |
| `2` | model | `D04` | `lgbm` | `0.696723` | `2,340` | `261.8` | `0.000e+00` | `48.462` | `50,815,963` | `6993b4d753a97d77bc1a7c154bfbd188112d38c3d711bd3c81692c19b411836f` |
| `3` | preprocessor | `feature_builder` | frozen | — | — | — | `0.000e+00` | `0.010` | `10,478` | `8a0c696f4128726217c75cc3f9a0ab224418f4bf3036708c2f7b8d251a5646b7` |
| `3` | model | `D01` | `lgbm` | `0.209345` | `1,243` | `44.0` | `0.000e+00` | `8.363` | `8,769,148` | `536eb51a81b579f3c0426d21f8ca3c003ea7ce50f789d3f5a6854a5136675361` |
| `3` | model | `D02` | `catboost` | `0.008976` | `457` | `43.3` | `0.000e+00` | `0.512` | `536,935` | `90b815054a4405aabfdf429bbb65ce4e4a3be906b686031939475f8ba318d324` |
| `3` | model | `D03` | `ridge` | `0.011293` | `None` | `19.3` | `0.000e+00` | `0.005` | `5,054` | `20ed5e084c793ca7ced896d1b7d3aab09e5ba3dfdc004eb891221a199bb61203` |
| `3` | model | `D04` | `lgbm` | `0.546799` | `576` | `56.5` | `0.000e+00` | `14.689` | `15,402,698` | `52bd933b7ad8b31306e2e3d565c5dfaf82f752082059481b276644727f9a69f7` |
| `3` | model | `D05` | `catboost` | `0.223587` | `752` | `139.9` | `0.000e+00` | `6.703` | `7,028,550` | `9e434a4bfeaa54515aa468ca453de50f61478c8ccc27fdad2f2fc30faa3ec3d8` |

*(Manifest: `artifacts/manifests/train_full.json`, `33` keys, `status="PASS"`.)*

---

## 2. Exported Feature Importances (`results/feature_importance.{csv,json}`)

- **Report integration:** Verified `scripts/generate_report.py:1090-1126` (`fig_feature_importance`) auto-loads **`results/feature_importance.csv`** (columns `feature`, `importance`) and plots `df.groupby("feature")["importance"].mean().head(20)` with **zero edits** to `generate_report.py`.
- **Normalization method:** Each of the `10` active fitted GBDT components (`8` LightGBM `gain` + `2` CatBoost `PredictionValuesChange`) is first normalized to sum to `100.0%` (avoiding raw scale dominance between LightGBM gain `~1e7` and CatBoost `0..100`), then averaged per meter using renormalized `DEC-022` GBDT ensemble weights (each meter sums strictly to `100.0%`; `M3` `D03` sparse Ridge `w=0.011293` is transparently excluded from native tree importance, with `gbdt_weight_sum = 0.988707`). Raw `lgbm` `gain` & `split` counts are also preserved in `results/feature_importance.csv` (`208` rows = `4 × 52`) and `results/feature_importance_components.csv` (`520` rows = `10 × 52`).

### 2.1 Top-10 Overall Features (Equal-Meter Average `%` Share)

| Rank | Feature | Mean `%` Share | Origin |
|---:|---|---:|---|
| `1` | `building_id` | `41.659%` | Base (`BasicFeatures`) |
| `2` | `square_feet` | `14.057%` | Base (`BasicFeatures`) |
| `3` | `apparent_temperature` | `5.070%` | Task C (`C03` Steadman BoM physical weather) |
| `4` | `site_id` | `4.772%` | Task C (`C01` expanded metadata) |
| `5` | `sqft_per_floor` | `3.482%` | Task C (`C01` expanded metadata) |
| `6` | `floor_count` | `2.984%` | Task A (`A09` MICE) + Task C (`C01`) |
| `7` | `air_temp_roll_mean_24h` | `2.705%` | Task C (`C04` trailing 24h rolling) |
| `8` | `air_temp_roll_mean_72h` | `2.469%` | Task C (`C04` trailing 72h rolling) |
| `9` | `year_built` | `2.382%` | Task A (`A09` MICE) + Task C (`C01`) |
| `10` | `log_square_feet` | `2.325%` | Task C (`C01` expanded metadata) |

### 2.2 Top-10 Features Per Meter (Domain Physics Validation)

- **`M0` (electricity):** `building_id (39.29%)`, `square_feet (33.01%)`, `log_square_feet (6.34%)`, `floor_count (5.36%)`, `site_id (3.73%)`, `sqft_per_floor (2.29%)`, `primary_use_code (1.96%)`, `dayofyear (1.31%)`, `year_built (1.02%)`, `doy_sin (0.62%)`.
- **`M1` (chilledwater — cooling):** `building_id (42.06%)`, **`apparent_temperature (15.15%)`**, `site_id (7.00%)`, `square_feet (6.31%)`, `air_temperature (2.38%)`, `year_built (2.21%)`, `sqft_per_floor (1.98%)`, `floor_count (1.94%)`, `air_temp_roll_mean_24h (1.82%)`, `dayofyear (1.56%)`.
- **`M2` (steam — heating):** `building_id (46.38%)`, `square_feet (9.40%)`, `sqft_per_floor (4.71%)`, **`air_temp_roll_mean_24h (4.61%)`**, `apparent_temperature (4.35%)`, `site_id (3.74%)`, **`air_temp_roll_mean_72h (3.14%)`**, `air_temp_roll_max_24h (2.88%)`, `year_built (2.48%)`, `primary_use_code (2.35%)`.
- **`M3` (hotwater — heating):** `building_id (38.90%)`, `square_feet (7.51%)`, **`air_temp_roll_mean_72h (5.43%)`**, `sqft_per_floor (4.95%)`, `site_id (4.61%)`, **`air_temp_roll_mean_24h (4.30%)`**, `year_built (3.81%)`, `month_cos (3.02%)`, `dayofyear (2.95%)`, `floor_count (2.71%)`.

---

## 3. Step 2 — Full `2017–2018` Chunked Prediction & Streaming Validation (`G8`)

- **Command:** `.venv/bin/python -m scripts.predict --profile full --chunk-size 1000000 --resume --threads 6`
- **Weather Timeline (`DEC-017`):** Loaded full continuous `420,864`-row (`16 × 26,304`h, **`2016-01-01 00:00:00` → `2018-12-31 23:00:00`**, `31` cols, `0` duplicates dropped) `weather_features.parquet` **before** test chunking, preserving trailing 24h/72h rolling windows seamlessly across the `2016↔2017` transition and all `42` chunk boundaries.
- **Chunks:** `42` atomic chunks (`41 × 1,000,000` + `1 × 697,600` = **`41,697,600` rows**) cached under `data/cache/full/pred_chunks/` (`759.27 MiB`, `fp=5aa8187dc06d...`).
- **Inversion:** Weighted `log1p`-space blend → `assert_finite_predictions` → `np.clip(np.expm1(pred_log), 0.0, None)` (NO arbitrary upper clip!).
- **Output File:** **`outputs/submission.csv`**
  - **Rows:** **`41,697,600`** (`+ 1` header `row_id,meter_reading`)
  - **Exact Size:** **`796,110,351` bytes (`759.23 MiB`)**
  - **SHA-256:** **`8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`**
  - **Runtime:** `1,471.172s` (`24.52m`) inference + `107.194s` (`1.79m`) streaming validation = **`1,578.366s` (`26.31m`)**
  - **Peak RSS:** **`2.6407 GiB`** (`< 6.5 GiB` soft cap!)
  - **Kaggle Status:** **`NOT SUBMITTED`**
- **Streaming Validation (vs BOTH `data/raw/test.csv` AND `data/raw/sample_submission.csv`):** **`PASS` (`valid=True`, `errors=[]`)**
  - `header_ok=True` (`row_id,meter_reading`), `all_four_meters_present=True` (`[0, 1, 2, 3]`)
  - `rows_submission == rows_test == rows_sample_sub == 41,697,600`
  - `row_id_strictly_increasing=True`, `row_id_duplicates=0`, `row_id_mismatches_vs_test=0`, `row_id_mismatches_vs_sample=0`
  - `bad_column_chunks=0`, `nan_count=0`, `inf_count=0`, `negative_count=0`
  - Head: `row_id,meter_reading` / `0,191.892782` / `1,73.069639` / `2,4.583869`
  - Tail: `41697597,4.979752` / `41697598,180.228843` / `41697599,3.718572`
  - Site-block timestamp inversion spot-check (`row_id=2,260,079 → 2,260,080`):
    - `2260079` (`bldg 102, m0, 2018-12-31 23:00:00`) → `52.775214`
    - `2260080` (`bldg 105, m0, 2017-01-01 00:00:00`) → `49.729027` *(exact `row_id` order preserved!)*

### 3.1 Per-Meter Submission Distribution vs 2016 Raw Train Reference

| Meter | Test Count (Exact Match) | `min` | `p50` (Sub / Train) | `mean` (Sub / Train) | `p99` (Sub / Train) | `max` (Sub / Train) | `zero_frac` (Sub / Train) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `24,755,760` | `0.0` | `67.10` / `62.83` | `172.84` / `170.83` | `1,576.19` / `1,629.61` | `15,952.15` / `79,769.00` | `0.002229` / `0.043958` |
| `1` | `8,724,960` | `0.0` | `101.66` / `120.49` | `533.16` / `633.36` | `5,308.22` / `5,835.11` | `2,013,047.64` / `880,374.00` | `0.047930` / `0.156967` |
| `2` | `5,676,480` | `0.0` | `247.83` / `257.81` | `8,951.93` / `13,882.19` | `26,972.48` / `27,703.10` | `34,958,225.49` / `21,904,700.00` | `0.018400` / `0.128090` |
| `3` | `2,540,400` | `0.0` | `33.71` / `39.62` | `250.71` / `385.87` | `2,750.05` / `3,676.39` | `180,389.33` / `160,187.00` | `0.056508` / `0.269251` |

*Notes: (a) Medians (`float32` quantiles) and `p99` align tightly with 2016 raw train across all 4 meters; (b) `M0` `zero_frac` drops from `4.40%` → `0.22%` because `B05` cleans the broken Site 0 M0 `<2016-05-21` outage zeros; (c) `M2 max = 34.96M` (`log1p ≈ 17.37`, `+0.47` above train `max = 21.90M` from Site 13 building `1099` steam scale anomaly) reflects honest adherence to `DEC-013` (no Hampel outlier clipping) and `DEC-009` (no arbitrary upper clip).*

*(Manifest: `artifacts/manifests/submission_full.json`, `39` keys, `status="PASS"`, top-level `kaggle_status="NOT SUBMITTED"`.)*

---

## 4. Step 3 — Isolated Smoke E2E Verification (`--profile smoke`)

- **`scripts.train --profile smoke --threads 6 --lock`:** `PASS` in **`7.9s`** (`584,458 / 608,203` kept, `-3.90%`, `19` features, peak `1.06 GiB`, `parity_diff = 0.000e+00` on all components; manifest `artifacts/manifests/train_smoke.json`). *(Note: `ensemble_weights_smoke.json` was generated pre-`DEC-022` at `thr=0.0`, so `1e-18` SLSQP residuals kept non-zero smoke models cleanly isolated from `full`.)*
- **`scripts.predict --profile smoke --threads 6 --lock`:** `PASS` in **`0.3s`** (`outputs/submission_smoke.csv`: **`101,952` rows**, **`1,887,216` B / `1.80 MiB`**, SHA-256 `872bb5c0f4d67ae41966f09dbdda43c6e2a460828d262329e0778ea0d4bc4fa2`, `kaggle_status="NOT SUBMITTED"`; manifest `artifacts/manifests/submission_smoke.json`).
- **`scripts.run_all --profile smoke`:**
  - `--skip-report --dry-run`: `DRY RUN OK` (YAML contract + 9-step DAG validated, `cfg_hash=021317e33980`).
  - `--from-step train --to-step predict --resume --skip-report --threads 6` (scoped to `train..predict` to avoid touching `results/ablation_*_smoke.csv` during strict isolation):
    - Pass 1: **`3.4s`** (`Resume HIT` on all 4 meters in `scripts.train` + `HIT` on chunk `0000` in `scripts.predict`, wrote `artifacts/manifests/run_all_smoke.json`).
    - Pass 2: **`0.0s`** (`resumed_skip=True` on both `train` and `predict`!).
- **Strict Isolation Check (`git diff --name-only results/ src/ scripts/ reports/ tests/ configs/`):** **EMPTY (0 modified tracked files)**. New untracked files strictly inside allowed write map:
  - `artifacts/models/{full,smoke}/m{0..3}/`
  - `artifacts/preprocessors/{full,smoke}/m{0..3}/`
  - `artifacts/manifests/{train_full,submission_full,train_smoke,submission_smoke,run_all_smoke}.json`
  - `data/cache/{full,smoke}/pred_chunks/`
  - `outputs/{submission,submission_smoke}.csv`
  - `results/feature_importance{,_components}.csv`, `results/feature_importance.json`
  - `logs/workers/ml-eng/w5_train_predict.md`
