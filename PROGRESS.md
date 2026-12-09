# ASHRAE GEPIII — Progress & Gate Tracker

> **Owner:** Swarm Coordinator (ONLY Coordinator updates this file and gate statuses per Master Prompt §1.3).
> **Last Updated:** 2026-12-09 12:31 (+07)
> **Overall Status:** `COMPLETE` (**12/12 gates `G0–G11` independently verified `PASS`**, `0` blocking defects; `kaggle_status: NOT SUBMITTED`)
> **Swarm Title:** `ASHRAE GEPIII full pipeline swarm` (Model: Gemini 4 Neon (XHigh), max 3 concurrent active workers + `monitor`)

---

## 1. Gate Acceptance Matrix (G0–G11)

| Gate | Phase | Requirement | Status | Evidence Path(s) | Notes |
|---|---|---|---|---|---|
| **G0** | Phase 00 | Environment, data inventory, safe workspace, docs, smoke entrypoint | `PASS` | `logs/workers/data-eng/wave0_data_env_audit.{json,md}`, `logs/workers/data-eng/wave0_env_setup.md`, `logs/workers/qa-verifier/w1_g0_ab_models_audit.md`, `requirements*.txt` | Independent QA sign-off `#27`: 0-byte contract diff, 6/6 symlinks, 4/4 `0444` historical copies, `.gitignore` 11/11 patterns verified, `smoke` cache ready |
| **G1** | Phase 01 | Integrated A/B, tests, full baseline/reproduction | `PASS` | `results/ablation_{A,B}.csv`, `results/ablation_{A,B}_details.csv`, `artifacts/manifests/{A00,A09,B00,B01,B03a,B05}_full.json`, `logs/workers/qa-verifier/w1_g1_signoff.md` | Independent QA sign-off `#43`: `52 passed`, full 20.2M repro (`A09=1.006462`, `B05/C00=0.947198` exact `0` diff vs hist, `433,987` removed, regenerated `ablation_B_details.csv`) |
| **G2** | Phase 02 | Task C, feature schema, full CV/ablation | `PASS` | `results/ablation_C.csv`, `results/ablation_C_details.csv`, `results/selected_features.json`, `artifacts/manifests/C0{0..7}_full.json`, `logs/workers/qa-verifier/w2_g2_signoff.md` | Independent QA sign-off `#51`: 8/8 `DEC-004` exact, `C00==B05` (`0.000e+00`), `C07=0.837973` (`52` cols, `Δ=-0.109225` 4/4, `C05/C06` REJECT, peak `3.71 GiB`) |
| **G3** | Phase 02 | Independent leakage verification | `PASS` | `logs/workers/qa-verifier/w2_g3_leakage_audit.md` (`27 passed, 0 failed, 0 skipped`) | Independent QA sign-off `#29`: AST 0 leakage, explicit `block != b` LOMO, `+1e9` diff `0.0`, `__getstate__` strips 6/6 transient keys, `run_cv` parity `0.0` (re-check in G9 after C07 default freeze) |
| **G4** | Phase 03 | All three model families tested (LGBM, CatBoost, Ridge), full CV | `PASS` | `results/ablation_D.csv`, `results/ablation_D_details.csv`, `artifacts/manifests/D0{0..3}_full.json`, `logs/workers/qa-verifier/w3_g4_signoff.md` | Independent QA sign-off `#56`: `D00==C07` (`0.0`), `D01 LGBM=0.811162` (`selection_cv`, `3.33e-16` OOF parity), `D02 CB=0.976574`, `D03 Ridge=1.087084`, 16/16 OOF valid, peak `<=6.24 GiB` |
| **G5** | Phase 04 | Tuning / ensemble selection | `PASS` | `results/best_params.json`, `results/ensemble_weights.json`, `results/ablation_D*.csv`, `artifacts/manifests/{D04,D05,D06}_full.json`, `logs/workers/qa-verifier/w4_{tune_audit,g5_g6_signoff}.md` | Independent QA `#62`+`#69`: Optuna SQLite 19 LGBM + 12 CB (`0/8` mismatch), `D04=0.808523`, `D05=0.897060`, `DEC-022` `D06 CF=0.802803` (`11` fits, 4/4 beat single best, `0.000e+00` blend diff) |
| **G6** | Phase 04 | Full integrated CV, ablation, temporal evaluation | `PASS` | `results/cv_results.csv`, `results/ablation_pipeline*.csv`, `results/temporal_eval.{csv,json}`, `results/error_*`, `logs/workers/qa-verifier/w4_g5_g6_signoff.md` | Independent QA `#69`: LOCO 4/4 helpful (`NO_A +0.0046 / NO_B +0.0137 / NO_C +0.1514 / NO_D +0.0352`), `T1–9→T10–12=1.032539` (`M0=0.591731`, `DIAGNOSTIC`), error analysis `19,867,540` exact |
| **G7** | Phase 05 | Final full train + reloadable artifacts | `PASS` | `artifacts/manifests/train_full.json`, `results/feature_importance.csv`, `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md` | Independent QA `#76`: 15/15 bytes+SHA-256 exact (`177.61 MiB`), 4/4 `FeatureBuilder` frozen, 11/11 models reloaded (`repeat_diff=0.0`) |
| **G8** | Phase 05 | Full submission validation (`41,697,600` rows) | `PASS` | `outputs/submission.csv` (local), `artifacts/manifests/submission_full.json`, `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md` | Independent QA `#76`: `41,697,600` rows, `796,110,351 B` (`759.23 MiB`), SHA-256 `8e3f5ae3...`, 0 errors, `NOT SUBMITTED` |
| **G9** | Phase 06 | Mandatory tests, reproducibility, manifests | `PASS` | `tests/test_*.py`, `artifacts/manifests/*.json` (`73/73`), `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md` | Independent QA `#76`: `pytest -q` **`118 passed, 0 failed, 0 skipped`** (`18.41s`), `73/73` strict JSON, `src/*.py` `0` diff `a1c1aac`, max RSS `6.24 GiB`, cache `5.75 GiB` |
| **G10** | Phase 07 | Academic documents, figures, demo notebooks, presentation, defense guide | `PASS` | `reports/task_{A..D}.md`, `reports/final_report.md`, `reports/presentation.{md,pptx}`, `reports/defense_guide.md`, `reports/figures/*.png` (`22`), `notebooks/{01_eda,02_results_demo}.ipynb`, `README.md`, `logs/workers/qa-verifier/w7_g10_g11_signoff.md` | Independent QA `#85`: `blocks=18 cells=839 pngs=22 errors=0`, `36` Q&As, `18` slides + `presentation.pptx` (`2.00 MiB`), both notebooks executed `0` errors |
| **G11** | Phase 07 | Verified `ASHRAE-GEPIII-v1.0.0-Review.zip` + artifact inventory | `PASS` | `ASHRAE-GEPIII-v1.0.0-Review.zip`, `reports/artifact_inventory.md`, `logs/workers/data-eng/w7_package_zip.md`, `logs/workers/qa-verifier/w7_g10_g11_signoff.md` | Independent QA `#85`: `240/240` regular files, `10,728,494 B` (`10.23 MiB`), SHA-256 `decbe95ac58f...7e4cf`, `testzip()=None`, `0` exclusions/zip-slip/secret hits, `43/43` inventory hashes exact |

---

## 2. Active & Completed Swarm Assignments

| Task ID | Wave | Owner | Class | Status | Board Seq | Evidence / Deliverables |
|---|---|---|---|---|---|---|
| `W0-DATA` | Wave 0 | `data-eng` | LIGHT | `PASS` | `#1` → `#6` | `logs/workers/data-eng/wave0_data_env_audit.{json,md}` (M1 Pro 10c, 16 GiB RAM, 394 GiB free disk, 6 CSV SHA-256 + row counts, `.docx` extracted) |
| `W0-AB-AUDIT` | Wave 0 | `research-eda` | LIGHT | `PASS` | `#2` → `#5` | `logs/workers/research-eda/wave0_ab_audit.md` (100% CSV↔MD match, PNG metadata, A00 vs B00 explanation, missing `ablation_B_details.csv`) |
| `W0-QA` | Wave 0 | `qa-verifier` | LIGHT | `PASS` | `#3` → `#7` | `logs/workers/qa-verifier/wave0_contract_qa_audit.md` (`DEC-001`..`DEC-018`, A/B risk list, hybrid `FeatureBuilder` spec, 56 mandatory tests) |
| `W0-ENV` | Wave 0 | `data-eng` | LIGHT | `PASS` | `#8` → `#11` | `.venv/` (Python 3.12.4 arm64), Homebrew `libomp 23.1.7`, `requirements.txt`, `requirements-lock.txt`, `data/raw/*` symlinks, `results/historical/*` (10/10 smoke imports PASS) |
| `W0-SITE-EDA` | Wave 0 | `research-eda` | LIGHT | `PASS` | `#9` → `#12` | `logs/workers/research-eda/wave0_site_metadata_summary.{md,json}` (16/16 site offsets confirmed, `precip_depth_1_hr` NaN-as-dry catch, holiday DROP verdict) |
| `W1-QA-TESTS-AB` | Wave 1 | `qa-verifier` | LIGHT | `PASS` | `#10` → `#14` | `tests/{__init__,conftest,test_data,test_cleaning}.py` (37 fns / 52 cases, `py_compile` PASS) |
| `W1-DATA-CORE` | Wave 1 | `data-eng` | LIGHT | `PASS` | `#13` → `#21` (`#27` QA) | `configs/*.yaml`, `src/{__init__,config,common,data,cleaning,utils,evaluation}.py`, `scripts/{__init__,prepare,task_A,task_B}.py`, `52 passed` (`#27`), 2 LOW nits logged |
| `W0-DOCS` | Wave 0 | `research-eda` | LIGHT | `PASS` | `#15` → `#17` (`#27` QA) | `.gitignore` (+`catboost_info/`), `AGENTS.md`, `MASTER_PLAN.md`, `DECISIONS.md` (DEC-001..021), `README.md`; local `git init -b main` verified safe |
| `W2-QA-TESTS-C` | Wave 2 | `qa-verifier` | LIGHT | `PASS` | `#16` → `#18` | `tests/{test_features,test_leakage}.py` (23 fns / 27 cases, `py_compile` PASS) |
| `W2-FEATURES-IMPL` | Wave 2 | `feature-eng` | LIGHT | `PASS` | `#19` → `#25` (`#29` QA) | `src/features.py` (C00=7..C07=67; `27 passed`, 0 defects `#29`) |
| `W3-MODELS-IMPL` | Wave 3 | `ml-eng` | LIGHT | `PASS` | `#20` → `#23` (`#27` QA) | `src/models.py` (`LGBMModel`, `CatBoostModel`, `RidgeModel`/`Ridge`, `EnsembleModel`; `14 passed` `#27`, `0.000e+00` reload diff) |
| `W1-PREP-AND-FULL-AB` | Wave 1 | `data-eng` | HEAVY (exclusive) | `PASS` | `#22` → `#38` (`#43` QA) | `standard`/`full` caches (`1.10 GiB`), full 20.2M `A00=1.011990`, `A09=1.006462`, `B00=1.017312`, `B01=0.951664`, `B03a=0.947184`, `B05=0.947198` (`433,987` removed) |
| `W3-SCRIPTS-PIPELINE` | Wave 3 | `ml-eng` | LIGHT | `REVIEW_READY` | `#26` → `#33` | `src/pipeline.py`, `scripts/{task_D,train,evaluate,predict,run_all}.py` (`6,170L`, `py_compile`/`--help`/`--dry-run` PASS) |
| `W1-QA-G0-AND-MODELS` | Wave 1 | `qa-verifier` | LIGHT | `PASS` | `#24` → `#27` | `tests/test_models.py` + `logs/workers/qa-verifier/w1_g0_ab_models_audit.md` (`G0` PASS, `66 passed, 0 failed, 0 skipped`) |
| `W2-QA-VERIFY-G3` | Wave 2 | `qa-verifier` | LIGHT | `PASS` | `#28` → `#29` | `logs/workers/qa-verifier/w2_g3_leakage_audit.md` (**G3 PASS**, `27 passed, 0 failed, 0 skipped`, 0 defects) |
| `W2-TASK-C-SCRIPT` | Wave 2 | `feature-eng` | LIGHT | `REVIEW_READY` | `#30` → `#31` | `scripts/task_C.py` (`1,472L`, `py_compile`/`--help` PASS, `selected_features.json` aligned w/ `pipeline.py`) |
| `W5-REPORT-SCRIPT-EDA` | Wave 5 | `research-eda` | LIGHT | `PASS` | `#32` → `#36` | `scripts/generate_report.py` (`1,731L`), executed `notebooks/01_eda.ipynb` (`5.75s`, 0 errors), 3 IHDR-verified PNGs |
| `W6-QA-TESTS-PIPELINE` | Wave 6 | `qa-verifier` | LIGHT | `FAIL` (returning fixes) | `#34` → `#35` | `tests/test_pipeline.py` (`18 passed, 4 failed`; caught `DEF-PIPE-01..05` in `src/pipeline.py`) |
| `W3-FIX-PIPELINE` | Wave 3 | `ml-eng` | LIGHT | `PASS` | `#37` → `#41` (`#45` QA) | Fixed `DEF-PIPE-01..05` in `src/pipeline.py` (all CLOSED `#45`) |
| `W1-QA-SIGN-G1` | Wave 1 | `qa-verifier` | LIGHT | `PASS` | `#39` → `#43` | `logs/workers/qa-verifier/w1_g1_signoff.md` (**G1 PASS**, 0 defects) |
| `W2-FULL-TASK-C` | Wave 2 | `feature-eng` | HEAVY (exclusive) | `PASS` | `#40` → `#47` (`#51` QA) | Full 20.2M `C00=0.947198` (`==B05`), `C07=0.837973` (`[C01..C04]`, 52 cols, `Δ=-0.109225`, 4/4; `C05/C06` REJECT; peak `3.71 GiB`, `48.13m`) |
| `W7-REPORTS-AB` | Wave 5 | `academic-writer` | LIGHT | `PASS` | `#42` → `#46` | `reports/task_A.md` (`262L`), `reports/task_B.md` (`276L`), 11 copied A/B PNGs (`0` CSV↔MD errors) |
| `W6-QA-RETEST-PIPELINE` | Wave 6 | `qa-verifier` | LIGHT | `PASS` | `#44` → `#45` | `DEF-PIPE-01..05` CLOSED; full `pytest tests/` **`118 passed, 0 failed, 0 skipped`** (`22.99s`) |
| `W2-QA-SIGN-G2` | Wave 2 | `qa-verifier` | LIGHT | `PASS` | `#48` → `#51` | `logs/workers/qa-verifier/w2_g2_signoff.md` (**G2 PASS**, 0 defects) |
| `W7-REPORT-C` | Wave 5 | `academic-writer` | LIGHT | `PASS` | `#49` → `#52` | `reports/task_C.md` (`210L`, `378/378` checks PASS), `C_feature_ablation.png`, `E_site0_and_seasonal_zeros.png` |
| `W3-TASK-D-BASE` | Wave 3 | `ml-eng` | HEAVY (exclusive) | `PASS` | `#50` → `#53` (`#56` QA) | Full 20.2M `D00=0.837973` (`==C07`), **`D01 LGBM=0.811162`** (`-0.026811`, 4/4), `D02 CB=0.976574`, `D03 Ridge=1.087084` (`95.27m`, peak `6.24 GiB`, 16 OOF `.npy`) |
| `W3-QA-SIGN-G4` | Wave 3 | `qa-verifier` | LIGHT | `PASS` | `#54` → `#56` | `logs/workers/qa-verifier/w3_g4_signoff.md` (**G4 PASS**, 0 defects) |
| `W3-TASK-D-TUNE` | Wave 3 | `ml-eng` | HEAVY (exclusive) | `PASS` | `#55` → `#57` (`#62` QA) | Optuna `standard` (19 LGBM + 12 CB trials, 0 fail) + full 20.2M **`D04=0.808523`** (`-0.002639` vs D01, 3/4), **`D05=0.897060`** (`-0.079515` vs D02, 4/4); peak `5.20 GiB`, 24/24 OOF `.npy` |
| `W4-ENSEMBLE-FAST` | Wave 4 | `ml-eng` | HEAVY (exclusive) | `PASS` | `#58` → `#59` | Full `D06` CF=`0.802827` (`SELCV=0.801895`, `EQUAL=0.858975`, 4/4 beat single best; `Δ_D00=-0.035146`), error analysis (`3.60 GiB` peak, `<24s`) |
| `W4-QA-CHECK-TUNE` | Wave 4 | `qa-verifier` | LIGHT | `PASS` | `#60` → `#62` | `logs/workers/qa-verifier/w4_tune_audit.md` (**G5-partial PASS**, `D04` OOF diff `1.11e-16`, `0/8` SQLite mismatch) |
| `W4-INTEGRATED-EVAL` | Wave 4 | `ml-eng` | HEAVY (exclusive) | `PASS` | `#61` → `#63` (`#69` QA) | `DEC-022` `D06 CF=0.802803` (`11` fits), `T1–9→T10–12=1.032539` (`M0=0.591731`), LOCO 4/4 helpful (`231.2m`, peak `5.38 GiB`, `0` errors) |
| `W4-QA-SIGN-G5G6` | Wave 4 | `qa-verifier` | LIGHT | `PASS` | `#64` → `#69` | `logs/workers/qa-verifier/w4_g5_g6_signoff.md` (**G5 PASS, G6 PASS**, `0` blocking defects) |
| `W7-REPORT-D-AND-FIGS` | Wave 5 | `academic-writer` | LIGHT | `PASS` | `#65` → `#67` | `reports/task_D.md` (`255L`, `481/481` PASS), `_generated_tables.md` (`839` cells `0` err), 5 new PNGs (`21` total) |
| `W7-DEFENSE-GUIDE` | Wave 5 | `academic-writer` | LIGHT | `PASS` | `#68` → `#70` | `reports/defense_guide.md` (`36` Q&A, `299L`, `221/221` checks PASS, `0` errors) |
| `W5-FULL-TRAIN-PREDICT` | Wave 5 | `ml-eng` | HEAVY (exclusive) | `PASS` | `#66` → `#71` (`#76` QA) | `11/11` models (`177.61 MiB`, reload diff `0.0`), `outputs/submission.csv` (`41,697,600` rows, `759.23 MiB`, SHA-256 `8e3f5ae3...`), `feature_importance.csv` |
| `W6-QA-SIGN-G7G8G9` | Wave 6 | `qa-verifier` | LIGHT | `PASS` | `#72` → `#76` | `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md` (**G7/G8/G9 PASS**, `118/118` pytest, `73/73` manifests) |
| `W7-FINAL-REPORT-SLIDES` | Wave 5 | `academic-writer` | LIGHT | `PASS` | `#73` → `#77` | `P_feature_importance.png` (`22` PNGs, `839` cells `0` err), `final_report.md`, `presentation.md` (`18` slides), `presentation.pptx` (`2.00 MiB`, `241/241` PASS) |
| `W7-DEMO-NB-AND-README` | Wave 5 | `research-eda` | LIGHT | `PASS` | `#74` → `#75` | Executed `notebooks/02_results_demo.ipynb` (`4.24s`, live full-2016 reload diff `0.0`) + finalized `README.md` (`156/156` checks PASS) |
| `W7-SYNC-AND-INVENTORY` | Wave 5 | `academic-writer` | LIGHT | `PASS` | `#78` → `#81` | Synced `G7–G9: PASS` in `final_report.md`, `presentation.{md,pptx}` (SHA-256 `6f3ec2f8...`); created `reports/artifact_inventory.md` (`43` verified SHA-256s, `296/296` PASS) |
| `W7-SYNC-README` | Wave 5 | `research-eda` | LIGHT | `PASS` | `#79` → `#80` | Synced `G7–G9: PASS`, `presentation.pptx`, `artifact_inventory.md`, `22` PNGs, `--validate-only` caveat in `README.md` (`233L`) |
| `W7-PACKAGE-ZIP` | Wave 5 | `data-eng` | LIGHT | `PASS` | `#82` → `#83` (`#85` QA) | `ASHRAE-GEPIII-v1.0.0-Review.zip` (`240` files, `10,728,494 B` / `10.23 MiB`, SHA-256 `decbe95a...`, `testzip()=None`) |
| `W7-QA-SIGN-G10G11` | Wave 5 | `qa-verifier` | LIGHT | `PASS` | `#84` → `#85` | `logs/workers/qa-verifier/w7_g10_g11_signoff.md` (**G10 PASS, G11 PASS**, `0` blocking defects, `0` secret hits) |

---

## 3. Resource Policy (Locked)

- **Host:** macOS 26.0.1 (`arm64`), Apple M1 Pro 10-core (8P + 2E), 16.0 GiB unified RAM, ~394 GiB free disk.
- **Concurrency:** Max 3 active swarm workers (excluding `coordinator` and `monitor`). **Max 1 HEAVY job at any time**, guarded by `logs/.heavy_job.lock`.
- **Threads:** `threads_default = 6` (8 max exclusive for single heavy GBDT run, 2 for LIGHT jobs). No nested parallelism.
- **RAM Budget:** Soft limit `6.5 GiB` RSS, hard limit `9.5 GiB` RSS; `float32`/compact ints; per-meter Parquet cache (`<=25 GiB` cap); explicit `del` + `gc.collect()` after every `(meter, fold)`.
- **Test Inference:** Chunked `1,000,000` rows per atomic checkpoint preserving `row_id` order (42 chunks for `41,697,600` rows).

---

## 4. Historical Metrics (Read-Only Reference — NOT Newly Run)

| Exp ID | Source | Feature Set | Masked RMSLE | All-Rows RMSLE | Notes |
|---|---|---|---:|---:|---|
| `A00` | `results/historical/ablation_A_historical.csv` | `AFeatures` (14 cols) | `1.011991` | — | Raw weather/building + `AFeatures` |
| `A09` | `results/historical/ablation_A_historical.csv` | `AFeatures` (18 cols, +4 missing flags) | `1.006458` | — | Timezone align + 26,304h grid + interp + MICE |
| `B00` | `results/historical/ablation_B_historical.csv` | `BasicFeatures` (7 cols) on A09 data | `1.017312` | — | Higher than A09 due to 11 fewer features |
| `B01` | `results/historical/ablation_B_historical.csv` | `BasicFeatures` (7 cols) on A09 data | `0.951666` | — | Drop Site 0 M0 `< 2016-05-21` |
| `B03a` | `results/historical/ablation_B_historical.csv` | `BasicFeatures` (7 cols) on A09 data | `0.947184` | — | Simultaneous zero outage (cap 168h M1–M3) |
| `B05` | `results/historical/ablation_B_historical.csv` | `BasicFeatures` (7 cols) on A09 data | `0.947198` | `1.165051` | `B01 + B03a`, 433,987 rows (2.15%) removed |

---

## 5. Final Completion Summary & Recovery Pointer

- **Status:** **`COMPLETE`** — All 12 gates (`G0–G11`) passed independent verification (`0` blocking defects).
- **Primary Result (`20,216,100` rows, `19,867,540` masked):** `A00=1.011990` → `A09=1.006462` → `B00=1.017312` → `B05/C00=0.947198` → `C07/D00=0.837973` → `D01=0.811162` → `D04=0.808523` → **`D06_CF=0.802803`** (`D06_SELCV=0.801895`, `DEC-022` `thr=0.005`, `11` active models, all 3 model families on M3). Temporal `T1–9→T10–12` `DIAGNOSTIC` = `1.032539` (`M0=0.591731`).
- **Final Local Submission (excluded from Git & ZIP):** `outputs/submission.csv` (`41,697,600` rows, `796,110,351 B`, SHA-256 `8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`, `kaggle_status: NOT SUBMITTED`).
- **Final Review ZIP (excluded from Git):** `ASHRAE-GEPIII-v1.0.0-Review.zip` (`240` files, `10,728,494 B` / `10.23 MiB`, SHA-256 `decbe95ac58fbe6ff09a7a6b989b3020327f04f2771d856d8185b97562d7e4cf`).
- **Optional Next Action:** Manual late submission of `outputs/submission.csv` to Kaggle by Product Owner if desired.
