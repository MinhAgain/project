# MASTER_PLAN.md — ASHRAE GEPIII Execution Plan & Gate Matrix

- **Version:** v1.0 | **Dataset:** Kaggle `ashrae-energy-prediction` (`20,216,100` train rows, `41,697,600` test rows, `1,449` buildings, `16` sites, `4` meters)
- **Target hardware:** macOS `26.0.1` (`arm64`), Apple M1 Pro `10c` (`8P+2E`), `16.0 GiB` RAM, `393.84 GiB` free disk
- **Runtime env:** `.venv/bin/python` (`Python 3.12.4 arm64`, Homebrew `libomp 23.1.7`, `numpy==1.26.4`, `pandas==2.2.3`, `pyarrow==19.0.1`, `lightgbm==4.7.0`, `catboost==1.2.10`, `scikit-learn==1.5.2`, `optuna==5.1.0`)
- **Primary metric:** Masked pooled OOF **RMSLE** (`eval_mask` excludes only Site 0 `meter 0` `< 2016-05-21`), 4-fold month-modulo CV (`SEED=42`, `fold_id=(month-1)%4`).

---

## 1. Execution Wave DAG (Wave 0 → Wave 5)

```mermaid
flowchart LR
    W0["Wave 0: Audit & Init (G0)\nEnv, Data, A/B Audit, QA Spec, Docs"]
    W1["Wave 1: Task A/B Integration (G1)\nVerbatim config/common, data/cleaning,\nTests A/B, Repro A/B, Full C00"]
    W2["Wave 2: Task C Features (G2, G3)\nWeather/Calendar/Schedule/OOF Target Stats,\nC00-C07 Full CV, Independent Leakage Audit"]
    W3["Wave 3: Task D Models & Tuning (G4, G5)\nLGBM, CatBoost, Ridge, Optuna,\nPer-Meter Weights & Cross-Fit Check"]
    W4["Wave 4: Full Eval, Train & Predict (G6, G7, G8)\nLeave-1-Out Ablation, T1-9->T10-12,\nFull 2016 Train, Chunked 41.7M Submission"]
    W5["Wave 5: QA, Reports & Package (G9, G10, G11)\nFull Pytest, Smoke E2E, Reports/Slides/Q&A,\nNotebooks, Review ZIP"]

    W0 --> W1 --> W2 --> W3 --> W4 --> W5
```

- **Concurrency rule:** Up to **3 workers** in parallel for `LIGHT` tasks (coding, test authoring, EDA, docs), **strictly 1 `HEAVY` job** at any moment (enforced via `logs/.heavy_job.lock`).
- **Pre-work overlap:** While a previous `HEAVY` full CV runs, downstream workers may author interfaces, configs, or unit tests in disjoint files, but **cannot launch full Task D experiments until Task C is frozen (`G2` + `G3` = `PASS`)**.

---

## 2. Phase Roadmap (Phases 00–07)

| Phase | Wave | Gate(s) | Primary Owner(s) | Scope & Key Outputs |
|---|---|---|---|---|
| **00 — Audit & Init** | Wave 0 | `G0` | `coordinator`, `data-eng`, `research-eda`, `qa-verifier` | Streamed raw CSV audit + SHA-256; historical A/B audit; contract/risk audit; site/weather/holiday EDA; `.venv` + `libomp` + `requirements*.txt`; symlinks `data/raw/`; read-only `results/historical/`; root docs + `.gitignore` + local `git init`. |
| **01 — Task A/B Integration** | Wave 1 | `G1` | `data-eng`, `qa-verifier` | Verbatim `src/config.py` & `src/common.py`; hardened `src/data.py` & `src/cleaning.py` (parity verified vs `task_A/`, `task_B/`); `src/utils.py` & `src/evaluation.py`; `configs/{smoke,standard,full}.yaml`; `scripts/{prepare,task_A,task_B}.py`; `tests/test_{data,cleaning}.py`; full Parquet cache; reproduce `A00/A09/B00/B05` + `ablation_B_details.csv` + true raw+`BasicFeatures` anchor + integrated baseline **`C00`**. |
| **02 — Task C Features** | Wave 2 | `G2`, `G3` | `feature-eng`, `qa-verifier` | `src/features.py` (`add_weather_features` + hybrid `FeatureBuilder`), `scripts/task_C.py`, `tests/test_{features,leakage}.py`. Controlled ablation `C00–C07` (each `C01–C06` vs `C00`, standard screen if needed, **full 4-fold CV confirmation**), `results/ablation_C*.csv`, feature schema manifest, `reports/task_C.md` & `C_*.png`. Independent `G3` leakage audit. |
| **03 — Task D Models & Tuning** | Wave 3 | `G4` | `ml-eng`, `qa-verifier` | `src/models.py` (`LGBMModel`, `CatBoostModel`, `RidgeModel` / `Ridge` alias, `EnsembleModel` — 0-arg constructors + per-meter routing), `scripts/task_D.py`, `tests/test_models.py`. Full 4-fold CV for `D00–D03`; Optuna SQLite tuning (`D04` LGBM, `D05` CatBoost; bounded trial/time budget on standard screen → full CV confirmation). |
| **04 — Ensemble & Integrated Eval** | Wave 3–4 | `G5`, `G6` | `ml-eng`, `research-eda`, `qa-verifier` | `D06` per-meter nonnegative simplex-constrained (`sum(w)=1`) log-space blend: compare equal-weight vs optimized (`selection_cv`) vs cross-fitted weights vs best single. Complete `scripts/evaluate.py`: `results/cv_results.csv`, leave-one-component-out `results/ablation_pipeline.csv` (`-A`, `-B`, `-C`, `-D`), temporal `T1–9 → T10–12` (`4` meters + separate `M0`, tagged `DIAGNOSTIC`), error analysis by meter/site/use/season. Freeze final config. |
| **05 — Final Train & Prediction** | Wave 4 | `G7`, `G8` | `ml-eng`, `qa-verifier` | `src/pipeline.py`, `scripts/train.py` (full cleaned 2016 per meter; verify `B05` removal rates; freeze & save preprocessors + models + manifests; reload parity check `atol=1e-6`). `scripts/predict.py` (full 2016–2018 weather prepared *before* chunking; `1M`-row atomic chunked inference preserving `row_id`; `expm1` + clip `>=0`; strict finite check). Streaming validator on `outputs/submission.csv` (`41,697,600` rows) + SHA-256. **No auto-upload to Kaggle (`DEC-010`).** |
| **06 — QA & Reproducibility** | Wave 5 | `G9` | `qa-verifier` | Independent diff audit; `pytest -q` (all mandatory tests across 6 files, **0 failed, 0 mandatory skipped**); `python -m scripts.run_all --profile smoke` E2E; cache invalidation & resume guard test; resource telemetry & manifest completeness check (`null`, never `0`). |
| **07 — Academic Delivery & Package** | Wave 5 | `G10`, `G11` | `academic-writer`, `research-eda`, `coordinator` | `scripts/generate_report.py` automated number verification; `reports/{task_A,task_B,task_C,task_D,final_report,presentation,defense_guide}.md` (Vietnamese + English ML terms; 15–20 slides, optional `.pptx` via `python-pptx`; ≥30 Q&A); `reports/figures/*.png`; `notebooks/{01_eda,02_results_demo}.ipynb` executed cleanly; updated `README.md`; verified `ASHRAE-GEPIII-v1.0.0-Review.zip` + SHA-256 inventory & qualification report. |

---

## 3. Gate Acceptance Matrix (`G0–G11`)

Gate states: `{PASS, FAIL, BLOCKED, NOT RUN}`.
Project verdict: `COMPLETE` **iff all `G0–G11 = PASS`** | `CONDITIONAL` (core passes with open caveats) | `PARTIAL` (incomplete gates) | `BLOCKED` (unresolved external blocker — never relabeled `PASS`).

| Gate | Phase | Owner | Independent Verifier | Mandatory Artifacts | Automated Check (`exit 0`) | Non-Negotiable FAIL Condition |
|---|---|---|---|---|---|---|
| **G0** | 00 | `coordinator`, `data-eng` | `qa-verifier` | Root docs, `.gitignore`, `requirements*.txt`, `configs/*.yaml`, `logs/workers/*/wave0_*`, symlinks, `results/historical/` | `.venv` imports + OpenMP check; 6 symlink SHA-256s; `git status` clean of raw/venv/cache; smoke prepare | Originals modified; missing libomp/ML pkg; `.gitignore` leaks raw CSV or `.venv` |
| **G1** | 01 | `data-eng` | `qa-verifier` | `src/{config,common,data,cleaning,utils,evaluation}.py`, `ablation_{A,B}*.csv`, `C00` manifest | `diff` verbatim contract; `pytest test_data.py test_cleaning.py`; `cleaning.run_synthetic_tests()`; A/B repro + full `C00` | Unapproved edit to `config/common`; duplicate weather keys; mask mutates input or drops val; historical overwritten |
| **G2** | 02 | `feature-eng` | `qa-verifier` | `src/features.py`, `scripts/task_C.py`, `ablation_C*.csv`, schema manifest, `reports/task_C.md`, `C_*.png` | `pytest test_features.py`; full 4-fold CV `C00–C07`; 7-col CSV matches manifests | Missing meter/fold; `inf`/object/negative categorical; row order change; unverified scores |
| **G3** | 02 | `qa-verifier` | `qa-verifier` | `tests/test_leakage.py`, leakage audit report | `pytest test_leakage.py` (**0 skipped**): val perturbation, inner-block `1e9` perturbation (`max \|diff\| == 0.0`), verbatim `run_cv` spy, past-only rolling, reloaded frozen mode | Any `max \|diff\| > 0`; mode inferred from `"meter_reading" in df.columns`; target lag; future rolling; skipped test |
| **G4** | 03 | `ml-eng` | `qa-verifier` | `src/models.py`, `scripts/task_D.py`, `ablation_D*.csv` (`D00–D03`), manifests | `pytest test_models.py`; full 4-fold CV for LGBM, CatBoost, Ridge | Missing model family; dense Ridge OOM; silent Hampel on `D03`; missing 0-arg init; NaN/inf output |
| **G5** | 03–04 | `ml-eng` | `qa-verifier` | Optuna SQLite DB, `best_params.json`, `ensemble_weights.json`, `D04–D06` manifests | `w >= 0`, `sum(w) == 1.0` per meter; equal vs optimized vs cross-fit vs best single | Tuning on test; missing Optuna DB/error log; calling same-OOF weights `"independent"`; forcing worse ensemble |
| **G6** | 04 | `ml-eng`, `research-eda` | `qa-verifier` | `cv_results.csv`, `ablation_pipeline.csv`, OOF parquet, error analysis, temporal report, frozen config | Exact 1 OOF pred/row (no NaN/dup); `-A/-B/-C/-D` ablations; `T1–9 → T10–12` (`4` meters + M0) | Missing ablation; mislabeling diagnostic temporal as independent; unfair prior-work claims |
| **G7** | 05 | `ml-eng` | `qa-verifier` | `artifacts/models/*`, `artifacts/preprocessors/*`, frozen schema/manifest | `scripts.train --profile full`; log `B05` full-2016 removal %; reload parity (`atol=1e-6`) | Missing meter; `_inner_oof_maps_` left in pickled preprocessor; reload mismatch; missing fingerprint |
| **G8** | 05 | `ml-eng` | `qa-verifier` | `outputs/submission.csv`, chunk manifests, SHA-256, validation log | `scripts.predict --profile full`; streaming validator (`41,697,600` rows, `row_id 0..N-1`, 0 NaN/inf/neg, 4 meters); chunk-vs-batch parity | Sample substituted; silent `NaN→0`; wrong row count/`row_id`/extra index; `METERS != [0,1,2,3]`; auto Kaggle upload |
| **G9** | 06 | `qa-verifier` | `qa-verifier` | Full pytest log, smoke E2E log, manifests, RAM/thread telemetry | `pytest -q` (**0 fail, 0 mandatory skip**); `scripts.run_all --profile smoke`; cache invalidation + lock check | Weakened assertions; skipped mandatory test; `0` instead of `null`; concurrent heavy jobs |
| **G10** | 07 | `academic-writer`, `research-eda` | `qa-verifier` | 7 reports in `reports/*.md`, `figures/*.png`, 2 notebooks, `README.md` | Automated MD↔CSV consistency check; 15–20 slides; ≥30 Q&A; notebook execute clean | Fabricated numbers/citations/authors; conflating historical vs reproduced or smoke vs full |
| **G11** | 07 | `coordinator` | `qa-verifier` | `ASHRAE-GEPIII-v1.0.0-Review.zip`, inventory JSON/MD with SHA-256, qualification report | `zipfile.testzip() is None`; zero raw/venv/cache/heavy weights/submission/`.git`/secrets inside ZIP | Leakage of large binaries, raw CSV, `.venv`, or secrets into ZIP; broken archive |

---

## 4. Complete Experiment Catalog

All ablations share 4-fold month-modulo CV (`SEED=42`), fixed `eval_mask`, and strict acceptance rule (`DEC-004`: `delta < 0` & `>= 3/4` meters `<= 0.0`, plus `significant_0005` tag). **Historical scores are reference-only (never mixed with reproduced `.venv` runs).**

### Phase 01 — Task A & B Reproduction + Anchor
| `exp_id` | Data | Features | Cleaning | Model | Reference | Purpose |
|---|---|---|---|---|---|---|
| `RAW00` | Raw | `BasicFeatures` (7) | None | `BasicModel` | — | True raw contract baseline (missing in history) |
| `A00` | Raw | `AFeatures` (14) | None | `BasicModel` | — | Reproduce historical `A00` (`1.011991`) |
| `A09` | `prepare_weather` + `prepare_building` | `AFeatures` (18) | None | `BasicModel` | `A00` | Reproduce historical `A09` (`1.006458`) |
| `B00` | `A09` prepared | `BasicFeatures` (7) | None | `BasicModel` | — | Reproduce historical `B00` (`1.017312`) |
| `B01` | `A09` prepared | `BasicFeatures` (7) | Rule 1 (`S0 M0 <2016-05-21`) | `BasicModel` | `B00` | Reproduce historical `B01` (`0.951666`) |
| `B03a` | `A09` prepared | `BasicFeatures` (7) | Rule 3 (`<=168h` M1–M3) | `BasicModel` | `B00` | Reproduce historical `B03a` (`0.947184`) |
| `B05` | `A09` prepared | `BasicFeatures` (7) | Rule 1 + Rule 3 (`B05`) | `BasicModel` | `B00` | Reproduce historical `B05` (`0.947198`) & regenerate `ablation_B_details.csv` |

### Phase 02 — Task C Controlled Feature Ablation (`C01–C06` each vs `C00`)
| `exp_id` | Controlled Change (added on top of `C00`, non-cumulative) | Reference | Notes |
|---|---|---|---|
| `C00` | Integrated baseline: `A09 + B05 + BasicFeatures (7)` + `BasicModel` | — | Matches reproduced `B05` (verified identity) |
| `C01` | Expanded weather (all 7 raw cols + 4 `*_missing` flags) & building metadata (`site_id`, `log1p(sqft)`, `year_built`, `floor_count`, optional building `*_missing` flags) | `C00` | Preserves `precip_depth_1_hr_missing` (`DEC-020`) |
| `C02` | Calendar & cyclical encodings (`hour`, `dayofweek`, `month`, `dayofyear`, `is_weekend`, `sin/cos` pairs, `hour_of_week 0–167`) | `C00` | All ranges validated in `test_features.py` |
| `C03` | Physical derived weather: relative humidity (Magnus, `[0,100]`), apparent temp (`°C`), HDD/CDD hourly degree diffs (base temp fixed *before* ablation, e.g. `18.0 °C` / `65 °F` = `18.33 °C` recorded in `DECISIONS.md`), `wind_sin/cos` | `C00` | Explicit units documented; NOAA trace `-1` handled safely |
| `C04` | Trailing rolling weather per `site_id` (`24h`, `72h` mean/std/min/max/delta, `center=False`, current/past only) | `C00` | Computed across full 2016–2018 timeline before chunking |
| `C05` | Verifiable operating schedules (`is_business_hour`, peak/off-peak, workday/weekend × `primary_use` indicators) — **NO unverified country holidays (`DEC-019`)** | `C00` | Optional diagnostic external holiday test only if explicitly approved |
| `C06` | Leakage-safe cross-fitted target statistics (LOMO inner time-blocks, explicit `block != b` loop, hierarchical empirical-Bayes smoothing + block-normalized counts) | `C00` | Audited under `G3` (`max \|diff\| == 0.0`) |
| `C07` | Combined accepted groups from `C01–C06` (freeze `FeatureBuilder` schema) | `C00` | Optional drop-one check if interaction surprises |

### Phase 03–04 — Task D Models, Tuning & Ensemble (`selected C` + `A09` + `B05`)
| `exp_id` | Configuration | Reference | Protocol Tag |
|---|---|---|---|
| `D00` | `BasicModel` + selected `C` | — | `reference_cv` |
| `D01` | `LGBMModel` (strong default, per-meter, thread-capped) | `D00` | `selection_cv` (outer-val ES) |
| `D02` | `CatBoostModel` (native categoricals, CPU thread-capped) | `D00` | `selection_cv` |
| `D03` | `RidgeModel` (`Ridge` alias; sparse `OneHotEncoder`, numeric impute+scale, **`B05` only — no silent Hampel**, `DEC-013`) | `D00` | `reference_cv` |
| `D03b` | *(Optional)* `RidgeModel` + Hampel (`use_hampel=True`) controlled sensitivity for `building_id=1099` spike | `D03` | `diagnostic_cv` |
| `D04` | Optuna-tuned `LGBMModel` (per-meter params, SQLite persistent DB; standard screen → full CV confirm) | `D01` | `selection_cv` + inner-ES check |
| `D05` | Optuna-tuned `CatBoostModel` (per-meter params, SQLite persistent DB; bounded trials → full CV confirm) | `D02` | `selection_cv` + inner-ES check |
| `D06` | `EnsembleModel`: per-meter log-space blend (`w >= 0`, `sum(w)=1`); equal vs optimized vs cross-fitted vs best single | best single | `selection_cv` + `crossfit_weights_cv` |

### Phase 04 — Integrated Leave-One-Component-Out & Temporal Diagnostics
- **`PIPE_FULL`:** Final frozen `A09 + B05 + C* + D*`.
- **`PIPE_NO_A`:** Replace `prepare_weather`/`prepare_building` with raw tables (keep structural join `build_base` intact; note confounders if rolling/flags degrade).
- **`PIPE_NO_B`:** `clean_fn=None` (keep `A09 + C* + D*`).
- **`PIPE_NO_C`:** `BasicFeatures` (keep `A09 + B05 + D*`).
- **`PIPE_NO_D`:** `BasicModel` (keep `A09 + B05 + C*`).
- **`TEMP_T1_9_TO_T10_12`:** Train months `1–9` (cleaned), validate months `10–12` (uncleaned), reported across **all 4 meters** AND separately for **meter 0** (tagged `DIAGNOSTIC`, non-independent, `DEC-011`).
- *(Optional `A_PEAK15`)*: Small controlled ablation testing `PEAK_LOCAL_HOUR=15` vs `14` on integrated pipeline (`DEC-012`).

---

## 5. Hardware-Aware Runtime & Memory Strategy

1. **Three execution profiles (`configs/{smoke,standard,full}.yaml`):**
   - **`smoke`:** 4 deterministic sites covering all 4 meters (`>=8` buildings/site, `>=5` buildings per meter in ≥1 site so `B03a` activates!), **all 2016 hourly timestamps preserved** (never random row sampling), `30` trees, `2` Optuna trials. Target `< 2 min` E2E.
   - **`standard`:** Deterministic stratified ~20% building subset across all 16 sites (all 2016 hours per selected building), `500` trees, `12` Optuna trials. Used for fast screening & Optuna warm-start.
   - **`full`:** 100% of `train.csv` (`20.22M` rows) and `test.csv` (`41.70M` rows). Processed **one meter at a time** from pre-cached compressed Parquet files `data/cache/train_base_a09_m{0..3}.parquet` so peak RAM never loads all 4 meters simultaneously (`M0` max slice = `12.06M` rows; fold train ≈ `9.0M` rows ≈ `1.5–2.5 GiB` in `float32`).
2. **Thread & swap protection:** `n_jobs=6` / `thread_count=6` default (`8` max exclusive). Explicitly delete fold matrices and call `gc.collect()` after each `(meter, fold)`. Monitor RSS via `src/utils.py:check_memory_budget(soft=6.5, hard=9.5)`.
3. **Checkpoint-resume everywhere:** Every `(meter, fold)` OOF vector, Optuna trial (SQLite), full-2016 meter model, and `1M`-row test prediction chunk writes atomically (`.tmp.<pid>` → `os.replace`) with manifest hashes. Long CatBoost `M0` folds are bounded and resumable.

---

## 6. Key Risks & Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| **Swap thrashing / OOM on 16 GiB RAM** (esp. M0 `12.1M` rows or CatBoost/Ridge) | HIGH | Single-HEAVY-job PID lock; per-meter Parquet cache; `float32`/compact ints; sparse `OneHotEncoder` for Ridge; `6` thread cap; `1M`-row test chunks. |
| **Target leakage through verbatim `common.run_cv`** | CRITICAL | Hybrid `FeatureBuilder` (Rule 0 + explicit `block != b` LOMO loops + BLAKE2b row-key digest + `freeze_for_inference`); independent `G3` adversarial perturbation test (`1e9`, `max \|diff\| == 0.0`). |
| **CatBoost / Optuna wall-clock runtime on CPU** | MEDIUM | Bounded trial & iteration budgets; screen on `standard`, confirm on `full`; checkpoint every `(meter, fold)` and SQLite trial; use `early_stopping_rounds=50`. |
| **Rule 3 (`B03a`) month-boundary truncation (CV vs full 2016)** | MEDIUM | Keep contract semantics (no cross-fold peeking); explicitly log and compare per-fold vs full-2016 removal rates (`~2.15%`) in reports & limitations. |
| **Rain-only `precip_depth_1_hr` NaN encoding at Sites 7, 11, 15** | MEDIUM | Keep `precip_depth_1_hr_missing` in Task C (`DEC-020`); avoid interpreting linearly interpolated precip on those sites as true continuous rain. |
| **Optimistic CV bias (outer-val ES & same-OOF weights)** | MEDIUM | Label `selection_cv` honestly; run cross-fitted layer-8 ensemble weight evaluation (`DEC-006`; inner-split ES check **DEFERRED** to `v2.0` per `DEC-024`, NOT nested CV). |
| **`test.csv` site-block ordering (`row_id` inversion at `2,260,080`)** | MEDIUM | Prepare full 2016–2018 weather + trailing rolling features *before* chunking; track & validate exact `row_id == 0..41,697,599` lockstep with `sample_submission.csv`. |
| **Unverified country holiday labels** | LOW | Drop country-specific holidays from default `C05` (`DEC-019`); use dataset-verifiable operating-schedule features. |

---

## 7. Post-v1.0.0 Branch Integration Addendum (Phase 09–11)

Following completion of the offline local `v1.0.0` baseline (local commits `a1c1aac1..4f00d556531e50f551197446bf5f0cc75fa8f967`, `G0–G11: 12/12 PASS`), a three-stage post-release integration track aligns the candidate pipeline with official group repository `https://github.com/MinhAgain/project.git` (`main` @ `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63`, parent #2 `070fa41ca8d7afbff8046656c0dfae0d84afbafe`) — see full provenance in `docs/YUHMAD-BRANCH-PROVENANCE.md` and `DEC-024`:

- **Phase 09 — Read-Only GitHub Reconciliation (`R09-01–R09-07: 7/7 PASS`):** Reconciled `267` file entries, `76` experiments (`GRP0-`, `GRP-`, `AG-`; disambiguating `14` colliding IDs `C01–C07`, `D00–D06`), `73/73` JSON manifests, and full-2016 binaries with zero mutations and zero retraining.
- **Phase 10 — Branch Integration on `yuhmad` (Layout 1b, Strategy G2, Option A):**
  - **Branch & governance (`DEC-P10-01`):** Prepared local candidate branch **`yuhmad`** (*Personal Improved Edition — Proposed Candidate*) inside an isolated staging clone (**Layout 1b**). Branch `yuhmad` does **NOT** replace official `main` and is **NOT** group-approved; the group repository owner decides whether to review, PR, merge fully/partially, or decline.
  - **Git strategy (Strategy G2):** Single-parent selective snapshot atop upstream `main` `6c91f1f8` (offline local baseline `4f00d556` is recorded in provenance docs, not in Git ancestry).
  - **Zero-retrain preservation (Option A / `DEC-023`):** All `10/10` `src/*.py` remain byte-exact (`pipeline_code_fingerprint = 44e442cf9b7fa0d07304309dab7e346e5ae7206c7d7cf6415e97b2970bf8a7a7`), preserving all verified Phase 01–05 CV metrics, `11` models + `4` frozen preprocessors, and `outputs/submission.csv` (`NOT SUBMITTED`).
  - **Archival, privacy & review closures (`DEC-024`):** Dual verbatim archives (`archive/group_upstream/` 32 files from `6c91f1f8` + `archive/group_upstream_taskC_v1/` 8 files from `070fa41c`, `DEC-P09-03`), `58` public files sanitized of local paths/hostnames (`DEC-P09-01`), internal AI orchestration documents & private `.docx` excluded (`DEC-P09-02`, replaced by `CONTRIBUTING.md`), `--profile` kept `required=True` (`DEC-P09-04`), immutable `results/ensemble_weights*.json` erratum (`DEC-P09-05`), `--weight-prune-threshold 0.005` documented (`DEC-P09-06`), admin placeholders retained (`DEC-P09-07`), and `REV-02`–`REV-06` closed (including read-only `scripts/predict.py --validate-only` + opt-in `--write-validation-report`).
- **Phase 11 — Final Qualification (`Q11-01–Q11-11: PENDING / NOT RUN`):** Independent read-only checks on branch `yuhmad` tracked in `PROGRESS.md` §1.3 (zero retrain; notebooks retain verified Phase 07 execution outputs with sanitized path display strings).
- **Hard STOP before Phase 12:** Execution stops after Phase 11 local staging qualification — **no** `git push`, remote PR, or Kaggle submission (`DEC-010`) without explicit Product Owner approval.
