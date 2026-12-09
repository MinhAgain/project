# W6-QA-SIGN-G7G8G9 — Independent Gate G7, G8 & G9 Qualification Report (`qa-verifier`)

- **Task ID:** `W6-QA-SIGN-G7G8G9` (Board `#72`)
- **Role / Verifier:** `qa-verifier` (independent read-only audit, streaming validation & test execution; `OMP_NUM_THREADS=1/2`, `MPLBACKEND=Agg`; did not touch `logs/.heavy_job.lock`)
- **Target Commit:** `5bdfd0ac8a1b408094bd63e61377a96dbabea7ca` (`checkpoint(phase05): full 2016 train (11 models, 177.61 MiB), 41.7M submission PASS, feature importance, DEC-023`)
- **Date:** `2026-12-09`
- **Dependencies:** `W5-FULL-TRAIN-PREDICT` (`#71`), `W4-QA-SIGN-G5G6` (`#69`), `DEC-022`, `DEC-023`
- **Hardware / Env:** Apple M1 Pro (`8P+2E`, `16.0 GiB` unified RAM), macOS `26.0.1` (`Darwin 25.0.0 arm64`), `.venv/bin/python` (`Python 3.12.4 arm64`)
- **Verifier Peak RSS (`ru_maxrss` bytes / 2³⁰):**
  - `G7` independent reload (`4` frozen `FeatureBuilder` + `11` models, sequential per meter): **`0.7927 GiB`** (`< 1.5 GiB`)
  - `G8` full `41,697,600`-row streaming validation (`outputs/submission.csv` vs `test.csv` & `sample_submission.csv`): **`1.6042 GiB`** (`104.75s`)
  - `G9` manifest (`73` JSONs) & repository integrity audit: **`0.2169 GiB`**

---

## Executive Verdicts

| Gate | Scope | Verdict | Blocking Defects | Non-Blocking Notes |
|---|---|---|---:|---:|
| **Gate `G7`** | Final full-2016 training (`11` `DEC-022` models, `B05` 12-mo, `iter_scale=1.15`, frozen reload, feature importances) | **`PASS`** | **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM`) | `2 INFO` |
| **Gate `G8`** | Full `41,697,600`-row `outputs/submission.csv` streaming validation + `shasum -a 256` + `row_id=2,260,080` inversion + `NOT SUBMITTED` | **`PASS`** | **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM`) | `1 LOW` (`--validate-only` side effect) |
| **Gate `G9`** | Full mandatory `pytest` suite (`118/118`, `0` skipped), `73` manifest JSONs, verbatim contract & `src/*.py` fingerprint, read-only historicals, `.gitignore`, resource caps | **`PASS`** | **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM`) | `3 LOW` (`DEC-023`), `1 INFO` |

---

## 1. Gate `G7` — Final Full 2016 Train & Reloadable Artifacts — **PASS**

### 1.1 `artifacts/manifests/train_full.json` & `B05` 12-Month Cleaning Audit
- **Manifest status:** `status = "PASS"`, `profile = "full"`, `protocol_tag = "full_2016_train_no_early_stopping"`, `decision = "frozen_for_inference"`, `runtime_sec = 1394.935` (`23.25 min`), `peak_ram_gib = 5.3623 GiB` (`< 6.5 GiB` soft cap, `< 9.5 GiB` hard cap), `params.iter_scale_factor = 1.15` (`DEC-009`), `33` §11 keys, strict JSON valid.
- **`B05` 12-month cleaning counts (exact match):**
  - **Total:** `20,216,100` raw → **`19,782,113` kept**, **`433,987` removed (`2.1467%`)** (exact match to historical & `G1` full-year sum `1,301,961 / 3 = 433,987`).
  - `M0`: `12,060,910` → `11,688,669` (`-372,241`, `3.0863%`)
  - `M1`: `4,182,440` → `4,145,699` (`-36,741`, `0.8785%`)
  - `M2`: `2,708,713` → `2,687,370` (`-21,343`, `0.7879%`)
  - `M3`: `1,264,037` → `1,260,375` (`-3,662`, `0.2897%`)
- **Active `DEC-022` components:** Exactly **`11` active models** (`0.0`-weight components skipped; zero test labels touched; `early_stopping_rounds = None` on all `10/10` GBDT fits). Every GBDT final iteration count matches `int(round(mean_best_iteration * 1.15))` from `results/best_params.json`:
  - `M0`: `D01 = 1142` (`round(993.0 × 1.15)`), `D04 = 388` (`round(337.25 × 1.15)`)
  - `M1`: `D01 = 1906` (`round(1657.0 × 1.15)`), `D04 = 3047` (`round(2649.5 × 1.15)`)
  - `M2`: `D01 = 1894` (`round(1647.25 × 1.15)`), `D04 = 2340` (`round(2035.0 × 1.15)`)
  - `M3`: `D01 = 1243` (`round(1081.0 × 1.15)`), `D02 = 457` (`round(397.5 × 1.15)`), `D03 = Ridge(α=10.0)`, `D04 = 576` (`round(500.5 × 1.15)`), `D05 = 752` (`round(654.25 × 1.15)`)
- **Recorded parity inside `train_full.json`:** All `4/4` preprocessors `preprocessor_frozen = true` & `preprocessor_parity_max_abs_diff = 0.0`; all `4/4` meter blends `blend_reload_parity_max_abs_diff = 0.0`; all `11/11` components `reload_parity_max_abs_diff = 0.0`.

### 1.2 Full Binary Inventory, Exact Byte Sizes & SHA-256 Checksums (`15/15` Verified)
- Total files under `artifacts/{models,preprocessors}/full/m{0..3}/`: **`23`** (`11` `.artifact` + `4` `feature_builder.joblib` + `4` `meter_meta.json` + `4` `feature_schema.json`).
- **Binary total (15 non-JSON files):** **`186,237,146 B` (`177.61 MiB`)** — exact match to `#71`.
- **Total incl. 8 metadata JSONs:** **`186,271,520 B` (`177.64 MiB`)** — exact match to `#71`.
- **Structured SHA-256 & byte-size check against disk:** **`15/15` exact match** in `artifacts/manifests/train_full.json`, **`15/15`** in `meter_meta.json`, and **`15/15`** in `results/feature_importance.json` (see §4 for 1-char prose typo in `w5_train_predict.md:38`).

| Meter | Kind | Name | Type | Weight | Fixed Iter | Size (Bytes) | Verified SHA-256 |
|---|---|---|---|---:|---:|---:|---|
| `M0` | prep | `feature_builder.joblib` | frozen | — | — | `11,166` | `2bb687d4c6c3880d992a5fe4916c1b835ece6d7330c31fbb07ab0543350b6eb1` |
| `M0` | model | `D01.artifact` | `lgbm` | `0.644605` | `1142` | `9,517,879` | `e7d5e844e1676db8154bd69502780f357991579d64ba0ca1997de7aeb7b73a50` |
| `M0` | model | `D04.artifact` | `lgbm` | `0.355395` | `388` | `9,996,188` | `f797310431cfc6f643e4a94d87b3d04858c27d93c03f45cc0ab24119fbbb360e` |
| `M1` | prep | `feature_builder.joblib` | frozen | — | — | `10,958` | `c97200238de88e726dc294ca982b9e5f546908d3dbce0396cd47a17fbafba34d` |
| `M1` | model | `D01.artifact` | `lgbm` | `0.240173` | `1906` | `14,133,294` | `a37b6ebf673aec136a63c5ee016f614e345f1ce886f4bebf296d33a3de438741` |
| `M1` | model | `D04.artifact` | `lgbm` | `0.759827` | `3047` | `56,305,230` | `bf4aead871363263fe24afd501631e3028160531c87b7e3ab0bf70428ee530a3` |
| `M2` | prep | `feature_builder.joblib` | frozen | — | — | `11,150` | `838f53cd822a07cecdb0f72c948d19bd8a42ed51508e02f93a643f06bcfc42ee` |
| `M2` | model | `D01.artifact` | `lgbm` | `0.303277` | `1894` | `13,682,455` | `be2fcccb5835a9fa885c6fe01389fa6988d58b0e320e42dbe72f9eec616c3f92` |
| `M2` | model | `D04.artifact` | `lgbm` | `0.696723` | `2340` | `50,815,963` | `6993b4d753a97d77bc1a7c154bfbd188112d38c3d711bd3c81692c19b411836f` |
| `M3` | prep | `feature_builder.joblib` | frozen | — | — | `10,478` | `8a0c696f4128726217c75cc3f9a0ab224418f4bf3036708c2f7b8d251a5646b7` |
| `M3` | model | `D01.artifact` | `lgbm` | `0.209345` | `1243` | `8,769,148` | `536eb51a81b579f3c0426d21f8ca3c003ea7ce50f789d3f5a6854a5136675361` |
| `M3` | model | `D02.artifact` | `catboost` | `0.008976` | `457` | `536,935` | `90b815054a4405aabfdf429bbb65ce4e4a3be906b686031939475f8ba318d324` |
| `M3` | model | `D03.artifact` | `ridge` | `0.011293` | `None` | `5,054` | `20ed5e084c793ca7ced896d1b7d3aab09e5ba3dfdc004eb891221a199bb61203` |
| `M3` | model | `D04.artifact` | `lgbm` | `0.546799` | `576` | `15,402,698` | `52bd933b7ad8b31306e2e3d565c5dfaf82f752082059481b276644727f9a69f7` |
| `M3` | model | `D05.artifact` | `catboost` | `0.223587` | `752` | `7,028,550` | `9e434a4bfeaa54515aa468ca453de50f61478c8ccc27fdad2f2fc30faa3ec3d8` |

### 1.3 Independent Reload & Deterministic 32-Row Inference (`4/4` Frozen FB + `11/11` Models)
Reloaded strictly 1 meter at a time (`del` + `gc.collect()` after each meter; peak RSS **`0.7927 GiB` < `1.5 GiB`**) on deterministic 32-row slices per meter from `data/cache/smoke/test_subset.parquet` joined via verbatim `common.build_base` with `building_prepared.parquet` and `weather_features.parquet` (**verified `"meter_reading" not in df.columns`**):
- **`4/4` `feature_builder.joblib` serialization hardening:**
  - `is_frozen_ is True`, `_inner_oof_maps_ is None`, `_fit_key_digest_ is None`, `_fit_n_rows_ is None`.
  - `fb.transform(base_m, mode="train_oof")` **raises `ValueError`** on all `4/4` meters.
  - `transform_inference(base_m)` equals `transform(base_m, mode="auto")` identically (`shape = (32, 52)`, `last_transform_mode_ == "inference"`).
- **`11/11` model reload & repeatability across 2 calls (`LGBMModel.load`, `CatBoostModel.load`, `RidgeModel.load`):**
  - `M0`: `D01` `p_log=[4.0531, 6.2074]`, `D04` `[4.5720, 6.0677]`, blend orig `[68.31, 471.37]`, **`repeat_diff = 0.0e+00`** (`rss=0.4723 GiB`)
  - `M1`: `D01` `p_log=[1.2264, 6.4211]`, `D04` `[1.1860, 6.1513]`, blend orig `[2.31, 493.45]`, **`repeat_diff = 0.0e+00`** (`rss=0.6908 GiB`)
  - `M2`: `D01` `p_log=[4.2472, 9.5714]`, `D04` `[4.6146, 9.6656]`, blend orig `[89.81, 15320.51]`, **`repeat_diff = 0.0e+00`** (`rss=0.7202 GiB`)
  - `M3`: `D01` `[0.3316, 5.4145]`, `D02` `[1.0427, 5.5075]`, `D03` `[0.9225, 6.0313]`, `D04` `[0.2699, 5.4202]`, `D05` `[1.0226, 5.4883]`, blend orig `[0.61, 227.70]`, **`repeat_diff = 0.0e+00`** (`rss=0.7927 GiB`)
  - All predictions strictly finite and `>= 0.0` after `np.clip(np.expm1(pred_log), 0.0, None)`.

### 1.4 Feature Importance Export Audit
- **`results/feature_importance.csv`:** shape **`(208, 8)`** (`4` meters × `52` features), `0` NaN/inf, all `importance >= 0.0`, exact per-meter sum **`100.0000000000%`** on all `4/4` meters:
  - `M0`: `building_id (39.29%)`, `square_feet (33.01%)`, `log_square_feet (6.34%)`
  - `M1`: `building_id (42.06%)`, `apparent_temperature (15.15%)`, `site_id (7.00%)`
  - `M2`: `building_id (46.38%)`, `square_feet (9.40%)`, `sqft_per_floor (4.71%)`
  - `M3`: `building_id (38.90%)`, `square_feet (7.51%)`, `air_temp_roll_mean_72h (5.43%)`
- **`results/feature_importance_components.csv`:** shape **`(520, 10)`** (`10` tree models × `52` features); all non-null values finite `>= 0.0` (the `104` `NaN`s in `importance_split_{raw,pct}` are expected CatBoost gain-only entries: `2` models × `52` features; `8/8` LGBM models have `0` `NaN`s).
- **`results/feature_importance.json`:** strict JSON PASS; contains all `15/15` verified binary artifact SHA-256 hashes.

---

## 2. Gate `G8` — Full `41,697,600`-Row Submission Validation — **PASS**

### 2.1 Independent `stat` / `shasum -a 256` & Streaming Validation
- **Read-only safeguard note:** Inspection of `scripts/predict.py:240-277` revealed that invoking `python -m scripts.predict --profile full --validate-only` unconditionally overwrites `artifacts/manifests/submission_full.json` with `params.prediction = null` (erasing the recorded `1,471.172s` inference metadata; logged as `LOW` in §4). To preserve the committed manifest strictly read-only while peers concurrently read it, we executed the exact same validator **`src.pipeline.validate_submission_streaming(Path("outputs/submission.csv"), Path("data/raw/test.csv"), sample_sub_path=Path("data/raw/sample_submission.csv"), chunk_size=1_000_000, require_all_four_meters=True, raise_on_error=False)`** plus standalone macOS `stat` & `shasum -a 256` and explicit boundary reads around `row_id = 2,260,080`.
- **Exact file size (`stat -f "%z"`):** **`796,110,351` bytes (`759.23 MiB`)** (matches `#71` & `submission_full.json`).
- **Independent SHA-256 (`shasum -a 256`):** **`8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`** (matches streaming validator, `submission_full.json`, and `#71` bit-for-bit).
- **Streaming validator result (`104.75s`, peak RSS `1.6042 GiB`, exit `0`):**
  - `valid = true`, `status = "PASS"`, `errors = []`
  - `header = "row_id,meter_reading"`, `header_ok = true`, `bad_column_chunks = 0` (exact 2 cols, NO extra index column)
  - `rows_submission = 41,697,600` == `rows_test = 41,697,600` == `rows_sample_sub = 41,697,600`
  - `row_id_strictly_increasing = true` (`0..41,697,599`), `row_id_duplicates = 0`, `row_id_mismatches_vs_test = 0`, `row_id_mismatches_vs_sample = 0`
  - `nan_count = 0`, `inf_count = 0`, `negative_count = 0`, `all_four_meters_present = true` (`[0, 1, 2, 3]`)
  - `head`/`tail`: `0,191.892782` / `1,73.069639` ... `41697598,180.228843` / `41697599,3.718572`

| Meter | Row Count | Min | Median (`p50`) | Mean | `p99` | Max | Zero Count | Zero Frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0` | `24,755,760` | `0.0` | `67.0989` | `172.8437` | `1,576.1920` | `15,952.1465` | `55,190` | `0.002229` |
| `M1` | `8,724,960` | `0.0` | `101.6575` | `533.1635` | `5,308.2242` | `2,013,047.6419` | `418,188` | `0.047930` |
| `M2` | `5,676,480` | `0.0` | `247.8342` | `8,951.9271` | `26,972.4806` | `34,958,225.4875` | `104,449` | `0.018400` |
| `M3` | `2,540,400` | `0.0` | `33.7138` | `250.7081` | `2,750.0467` | `180,389.3276` | `143,553` | `0.056508` |
| **Total** | **`41,697,600`** | `0.0` | — | — | — | `34,958,225.4875` | `721,380` | `0.017300` |

### 2.2 Site-Block Timestamp Inversion Boundary (`row_id = 2,260,080`)
- Verified exact 3-way row alignment (`test.csv` == `submission.csv` == `sample_submission.csv`):
  - `row_id = 2,260,078`: `bldg 101`, `m=0`, `2018-12-31 23:00:00` → `56.796218`
  - `row_id = 2,260,079`: `bldg 102`, `m=0`, `2018-12-31 23:00:00` → `52.775214`
  - `row_id = 2,260,080`: `bldg 105`, `m=0`, `2017-01-01 00:00:00` → `49.729027` *(timestamp jump `2018-12-31 → 2017-01-01` preserved strictly in `row_id` order)*
  - `row_id = 2,260,081`: `bldg 106`, `m=0`, `2017-01-01 00:00:00` → `0.797978`

### 2.3 Submission Governance & Smoke Submission Spot-Check
- **`artifacts/manifests/submission_full.json`:** `status = "PASS"`, `decision = "validated_not_submitted"`, **`params.kaggle_status == "NOT SUBMITTED"`** (`DEC-010` — no autonomous Kaggle upload), `params.validate_only = false`, `runtime_sec = 1578.366s` (`prediction = 1471.172s`, `validation = 107.194s`), `peak_ram_gib = 2.6407 GiB`, all `rmsle_*` fields explicitly `null` (NOT `0`).
- **`outputs/submission_smoke.csv`:** `valid = true`, `101,952` rows, **`1,887,216` bytes (`1.80 MiB`)**, SHA-256 **`872bb5c0f4d67ae41966f09dbdda43c6e2a460828d262329e0778ea0d4bc4fa2`**, `nan_count = 0`, `negative_count = 0`, all 4 meters present.

---

## 3. Gate `G9` — Mandatory Tests, Manifests, Contract & Resource Controls — **PASS**

### 3.1 Full Mandatory Test Suite Execution
- **Exact command:**
  ```bash
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -m pytest -q
  ```
- **Exit code:** **`0`**
- **Result:** **`118 passed, 0 failed, 0 skipped` in `18.41s`** (covers all mandatory areas in Master Prompt §11 across `tests/test_{data,cleaning,features,leakage,models,pipeline}.py`; `0` skipped tests; `.pytest_cache/` verified ignored by `.gitignore`).

### 3.2 Complete `artifacts/manifests/*.json` Strict Audit (`73/73` Valid)
- **Strict JSON parse (`parse_constant` rejecting `NaN`/`Infinity`/`-Infinity`):** **`73/73` PASS (`0` parse errors)**.
- **Profile separation (`filename` suffix == `profile` field on `73/73`):** `full: 30`, `smoke: 33`, `standard: 10`.
- **Status breakdown:**
  - **`53/53` status-bearing manifests == `"PASS"`** (`52` 33-key §11 experiment manifests + `run_all_smoke.json` 14-key orchestrator manifest). **`0` `FAIL`/`BLOCKED`/`PENDING`**, **`0` missing RMSLE metrics encoded as `0`** (all unapplicable RMSLEs are JSON `null`).
  - **`20` companion non-§11 metadata JSONs** (strict JSON valid, no `status` field by design): `2` `feature_schema_{full,smoke}.json`, `16` per-meter `optuna_{lgbm,catboost}_m{0..3}_{smoke,standard}.json`, `2` consolidated `optuna_{lgbm,catboost}_standard_trials.json`.
- **Cross-phase `code_version` per-file SHA-256 verification:** All 4 phase hash prefixes (`A`: `9d9102cb4d4dfcee` 6 files; `B`: `b630a07706236cf8` 7 files; `C`: `e10f28a7b246adbe` 8 files; `D/eval/train/submission`: `44e442cf9b7fa0d0` 9/9 `src/*.py` across 24 manifests) share **100% identical per-file SHA-256 hashes** for every overlapping `src/*.py` module (`DEC-023` confirmed!).
- **Max full-profile `peak_ram_gib` across ALL 53 PASS manifests:** **`6.2427 GiB`** (`D03_full.json`) **`< 6.5 GiB` soft cap** (`< 9.5 GiB` hard cap).

### 3.3 Contract Verbatim Parity, Source Freeze, Historicals, `.gitignore` & Disk Budget
- **`src/config.py` vs `PROJECT_CONTRACT.md` §3 (`L67–79`):** exact **0-byte diff** (`464 B`).
- **`src/common.py` vs `PROJECT_CONTRACT.md` §3 (`L84–190`):** exact **0-byte diff** (`4,054 B`).
- **`src/*.py` diff `a1c1aac..HEAD`:** **`0` files / `0` lines**; `git status --short src/ scripts/ results/ artifacts/ outputs/ tests/` = **empty** (commit `5bdfd0a` touched 0 files under `src/`, `scripts/`, `tests/`).
- **`src/features.py` SHA-256:** `f27659a5ee5c56d9cdf3ab64c7d483f93eda0e28dd57a4b8b08d566bbd23931e` (**matches `G3` sign-off verbatim per `DEC-023`**).
- **`results/historical/*`:** **`4/4` `mode=0o444` & byte-identical SHA-256** vs `task_A/` and `task_B/`.
- **`logs/.heavy_job.lock`:** **ABSENT (FREE)**.
- **`.gitignore` (`git check-ignore -q`, `10/10` IGNORED PASS):** `outputs/submission.csv`, `outputs/submission_smoke.csv`, `artifacts/models/...`, `artifacts/preprocessors/...`, `data/raw/...`, `data/cache/...`, `.venv/...`, `ashrae-energy-prediction (2)/...`, `ASHRAE-GEPIII-v1.0.0-Review.zip`, `.pytest_cache/...`.
- **`data/cache/` total disk footprint:** **`5.7467 GiB` (`6,170,501,119 bytes`) `<= 25.0 GiB` limit** (`full/checkpoints`: `3.4647 GiB`, `full/oof`: `1.2050 GiB`, `full/pred_chunks`: `0.7415 GiB`, `smoke/checkpoints`: `0.0909 GiB`, `full/train_base_a09_m0..3`: `0.1149 GiB`, remainder `~0.13 GiB`).

---

## 4. Known Non-Blocking Findings (`LOW` / `INFO`)

### 4.1 Deferred `DEC-023` Non-Blocking Items (Preserving Verified `src/*.py` Hash)
1. **`LOW` — `src/data.py:9`:** Stale module docstring references `keep_empty_features=True`; actual implementation (`src/data.py:336-352`) rightly uses `active_cols` filtering to avoid the `sklearn 1.5.2` `IterativeImputer` mean-collapse bug. Deferred to keep `code_version` valid.
2. **`LOW` — `src/evaluation.py:768`:** `run_temporal_eval(..., verbose=True)` formats `f"{by_meter[str(meter)]:.6f}"` without a `None` guard. Unreachable on `T10–12` (all 4 meters populated); deferred per `DEC-023`.
3. **`LOW` — `results/ablation_D_details.csv` (`scripts/evaluate.py:606` vs `scripts/task_D.py:132-135`):** `D06` upsert dropped 5 unused auxiliary columns (`removed_pct_all`, `mean_best_iter_m0..m3`) while adding `delta_vs_best_single` (33 → 29 cols). All values remain preserved in `results/best_params.json` and `artifacts/manifests/D0{0..5}_full.json`; zero downstream callers affected.

### 4.2 Additional Observations from `W6-QA-SIGN-G7G8G9`
4. **`LOW` — `scripts/predict.py:240-277` (`--validate-only` overwrites `submission_<profile>.json`):**
   - **Repro:** Inspect `scripts/predict.py:184,191,240-277`: with `--validate-only`, `pred_res` stays `None`, yet `write_manifest()` unconditionally overwrites `artifacts/manifests/submission_<profile>.json` with `params.prediction = null`, `params.validate_only = true`, and validation-only `runtime_sec` (losing the `1,471.172s` inference block).
   - **Expected:** `--validate-only` should be strictly read-only (print/return report or write to a separate `submission_validate_<profile>.json`) so re-validating never discards inference provenance. Not modified during audit (`DEC-023` / read-only QA scope).
5. **`INFO` — `logs/workers/ml-eng/w5_train_predict.md:38` prose SHA-256 typo:** Missing 1 hex digit (`6`) in `m1/D01.artifact` (`...016f14e34...`, 63 chars) vs actual **`a37b6ebf673aec136a63c5ee016f614e345f1ce886f4bebf296d33a3de438741`** (64 chars). All machine-readable JSONs (`train_full.json`, `m1/meter_meta.json`, `results/feature_importance.json`) contain the exact 64-hex digest (`15/15`).
6. **`INFO` — `results/feature_importance_components.csv` CatBoost split columns:** `104` `NaN` cells in `importance_split_{raw,pct}` correspond strictly to CatBoost models (`M3 D02`, `M3 D05` × 52 features, gain-only by API design); `0` `NaN`s in `results/feature_importance.csv` (`208×8`).
7. **`INFO` — `G11` ZIP packaging hygiene:** Ensure gitignored root `catboost_info/`, `task_{A,B}/src/__pycache__/`, and `.pytest_cache/` are excluded when assembling `ASHRAE-GEPIII-v1.0.0-Review.zip`.
