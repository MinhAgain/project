# ASHRAE GEPIII — Progress & Gate Tracker

> **Branch:** `yuhmad` (*Personal Improved Edition — Proposed Candidate*; Strategy G2 single-parent selective snapshot atop official upstream `main` `6c91f1f8`; does **NOT** replace official `main`, see `DEC-P10-01` & `docs/YUHMAD-BRANCH-PROVENANCE.md`).
> **Last Updated:** 2026-12-09 (Phase 10 integration on isolated staging clone — awaiting Phase 11 independent QA; STOP before Phase 12 push/PR).
> **Historical Local Baseline (`4f00d556`, Phase 00–07):** `COMPLETE` (**12/12 gates `G0–G11` independently verified `PASS`**, `0` blocking defects; `pipeline_code_fingerprint = 44e442cf9b7fa0d07304309dab7e346e5ae7206c7d7cf6415e97b2970bf8a7a7`).
> **Phase 09 Reconciliation (`R09-01–R09-07`):** **`7/7 PASS`** (read-only audit against `MinhAgain/project@6c91f1f8` & `070fa41c`).
> **Phase 11 Branch Qualification (`Q11-01–Q11-11`, branch `yuhmad`):** **`PENDING / NOT RUN`** *(Coordinator fills verified Phase 11 results before final commit)*.
> **Kaggle Status:** **`NOT SUBMITTED`** (`DEC-010`).

---

## 1. Gate Acceptance Matrices

### 1.1 Historical Local Baseline Gates (`G0–G11`, Phase 00–07, offline local commit `4f00d556`) — `12/12 PASS`

*(Note: offline local commits `a1c1aac1..4f00d556` lie outside branch `yuhmad`'s Strategy G2 single-parent Git ancestry; `10/10` `src/*.py` remain byte-exact with content digest `pipeline_code_fingerprint = 44e442cf9b7fa0d07304309dab7e346e5ae7206c7d7cf6415e97b2970bf8a7a7`.)*

| Gate | Phase | Requirement | Status | Evidence Path(s) | Notes |
|---|---|---|---|---|---|
| **G0** | Phase 00 | Environment, data inventory, safe workspace, docs, smoke entrypoint | `PASS` | `logs/workers/data-eng/wave0_data_env_audit.{json,md}`, `logs/workers/data-eng/wave0_env_setup.md`, `logs/workers/qa-verifier/w1_g0_ab_models_audit.md`, `requirements*.txt` | Independent QA sign-off `#27`: 0-byte contract diff, 6/6 symlinks, 4/4 `0444` historical copies, `.gitignore` 11/11 patterns verified, `smoke` cache ready |
| **G1** | Phase 01 | Integrated A/B, tests, full baseline/reproduction | `PASS` | `results/ablation_{A,B}.csv`, `results/ablation_{A,B}_details.csv`, `artifacts/manifests/{A00,A09,B00,B01,B03a,B05}_full.json`, `logs/workers/qa-verifier/w1_g1_signoff.md` | Independent QA sign-off `#43`: `52 passed`, full 20.2M repro (`A09=1.006462`, `B05/C00=0.947198` exact `0` diff vs hist, `433,987` removed, regenerated `ablation_B_details.csv`) |
| **G2** | Phase 02 | Task C, feature schema, full CV/ablation | `PASS` | `results/ablation_C.csv`, `results/ablation_C_details.csv`, `results/selected_features.json`, `artifacts/manifests/C0{0..7}_full.json`, `logs/workers/qa-verifier/w2_g2_signoff.md` | Independent QA sign-off `#51`: 8/8 `DEC-004` exact, `C00==B05` (`0.000e+00`), `C07=0.837973` (`52` cols, `Δ=-0.109225` 4/4, `C05/C06` REJECT, peak `3.71 GiB`) |
| **G3** | Phase 02 | Independent leakage verification | `PASS` | `logs/workers/qa-verifier/w2_g3_leakage_audit.md` (`27 passed, 0 failed, 0 skipped`) | Independent QA sign-off `#29`: AST 0 leakage, explicit `block != b` LOMO, `+1e9` diff `0.0`, `__getstate__` strips 6/6 transient keys, `run_cv` parity `0.0` (re-check in G9 after C07 default freeze) |
| **G4** | Phase 03 | All three model families tested (LGBM, CatBoost, Ridge), full CV | `PASS` | `results/ablation_D.csv`, `results/ablation_D_details.csv`, `artifacts/manifests/D0{0..3}_full.json`, `logs/workers/qa-verifier/w3_g4_signoff.md` | Independent QA sign-off `#56`: `D00==C07` (`0.0`), `D01 LGBM=0.811162` (`selection_cv`, `3.33e-16` OOF parity), `D02 CB=0.976574`, `D03 Ridge=1.087084`, 16/16 OOF valid, peak `<=6.24 GiB` |
| **G5** | Phase 04 | Tuning / ensemble selection | `PASS` | `results/best_params.json`, `results/ensemble_weights.json`, `results/ablation_D*.csv`, `artifacts/manifests/{D04,D05,D06}_full.json`, `logs/workers/qa-verifier/w4_{tune_audit,g5_g6_signoff}.md` | Independent QA `#62`+`#69`: Optuna SQLite 19 LGBM + 12 CB (`0/8` mismatch), `D04=0.808523`, `D05=0.897060`, `DEC-022` `D06 CF=0.802803` (`11` fits, 4/4 beat single best, `0.000e+00` blend diff) |
| **G6** | Phase 04 | Full integrated CV, Conditional LOCO ablation, temporal evaluation | `PASS` | `results/cv_results.csv`, `results/ablation_pipeline*.csv`, `results/temporal_eval.{csv,json}`, `results/error_*`, `logs/workers/qa-verifier/w4_g5_g6_signoff.md` | Independent QA `#69`: Conditional LOCO (`NO_A +0.004631 / NO_B +0.013738 / NO_C +0.151446 / NO_D +0.035170`, non-causal — see `DEC-024`), `T1–9→T10–12=1.032539` (`M0=0.591731`, `DIAGNOSTIC`), error analysis `19,867,540` exact |
| **G7** | Phase 05 | Final full train + reloadable artifacts | `PASS` | `artifacts/manifests/train_full.json`, `results/feature_importance.csv`, `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md` | Independent QA `#76`: 15/15 bytes+SHA-256 exact (`177.61 MiB`), 4/4 `FeatureBuilder` frozen, 11/11 models reloaded (`repeat_diff=0.0`) |
| **G8** | Phase 05 | Full submission validation (`41,697,600` rows) | `PASS` | `outputs/submission.csv` (local), `artifacts/manifests/submission_full.json`, `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md` | Independent QA `#76`: `41,697,600` rows, `796,110,351 B` (`759.23 MiB`), SHA-256 `8e3f5ae3...`, 0 errors, `NOT SUBMITTED` |
| **G9** | Phase 06 | Mandatory tests, reproducibility, manifests | `PASS` | `tests/test_*.py`, `artifacts/manifests/*.json` (`73/73`), `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md` | Historical Phase 06 baseline (`#76`): `pytest -q` **`118 passed, 0 failed, 0 skipped`** (`18.41s`), `73/73` strict JSON, `src/*.py` `0` diff `a1c1aac` (`44e442cf9b7f...`), max RSS `6.24 GiB`, cache `5.75 GiB` |
| **G10** | Phase 07 | Academic documents, figures, demo notebooks, presentation, defense guide | `PASS` | `reports/task_{A..D}.md`, `reports/final_report.md`, `reports/presentation.{md,pptx}`, `reports/defense_guide.md`, `reports/figures/*.png` (`22`), `notebooks/{01_eda,02_results_demo}.ipynb`, `README.md`, `logs/workers/qa-verifier/w7_g10_g11_signoff.md` | Independent QA `#85` (offline `v1.0.0`): `blocks=18 cells=839 pngs=22 errors=0`, `36` Q&As, `18` slides + `presentation.pptx` (`2.00 MiB`), both notebooks executed `0` errors *(updated to `39` Q&As & synced docs in Phase 10; re-qualified under `Q11`)* |
| **G11** | Phase 07 | Verified `ASHRAE-GEPIII-v1.0.0-Review.zip` + artifact inventory | `PASS` | `ASHRAE-GEPIII-v1.0.0-Review.zip`, `reports/artifact_inventory.md`, `logs/workers/data-eng/w7_package_zip.md`, `logs/workers/qa-verifier/w7_g10_g11_signoff.md` | Independent QA `#85` (offline `v1.0.0`): `240/240` regular files, `10,728,494 B` (`10.23 MiB`), SHA-256 `decbe95ac58f...7e4cf`, `testzip()=None`, `0` exclusions/zip-slip/secret hits, `43/43` inventory hashes exact *(snapshot note `REV-05`: `PROGRESS.md` inside offline v1.0.0 ZIP predated disk `12:31` save; closed in Phase 10 `DEC-024`)* |

### 1.2 Phase 09 Reconciliation Gates (`R09-01–R09-07`) — `7/7 PASS`

| Gate | Requirement | Status | Summary Evidence |
|---|---|---|---|
| **`R09-01`** | Git HEAD, genealogy & contributor verification | `PASS` | Verified read-only `upstream/main = 6c91f1f8` (`070fa41c` parent #2) vs local `main = 4f00d556`; `0` shared commits; 3 Git handles (`MinhAgain`, `ManhHaHuy06`, `yuhmad`) |
| **`R09-02`** | Architecture & source reconciliation matrix | `PASS` | `SOURCE-RECONCILIATION-MATRIX.csv`: `267` rows (`14` `KEEP_UPSTREAM`, `19` `KEEP_LOCAL`, `1` `SELECTIVE_MERGE`, `36` `PRESERVE_HISTORICAL`, `194` `NEW_FILE`, `3` `REQUIRES_REVIEW`) |
| **`R09-03`** | Scientific crosswalk & `REV-02`/`REV-03` plans | `PASS` | `EXPERIMENT-CROSSWALK.csv`: `76` rows (`37` `GRP-*`, `7` `GRP0-*`, `32` `AG-*`), `14` colliding IDs disambiguated, `REV-02` 8-layer & `REV-03` 7-axis specs locked |
| **`R09-04`** | Artifact compatibility & `REV-04`–`REV-06` audit | `PASS` | `ARTIFACT-COMPATIBILITY.md`: `73/73` strict JSON manifests, `15/15` full-2016 binary SHA-256s, `submission.csv` (`796,110,351 B`), zero-retrain Option A confirmed |
| **`R09-05`** | Integration roadmap & rollback plan | `PASS` | `PHASE10-INTEGRATION-PLAN.md` delivered *(branch name, Strategy G2 & Layout 1b subsequently locked by `DEC-P10-01` in `DEC-024`)* |
| **`R09-06`** | Clean read-only workspace invariant | `PASS` | `0` tracked edits, `0` training runs, `0` pushes, no active lockfile during Phase 09 |
| **`R09-07`** | Phase 09 reconciliation review package & handover | `PASS` | Completed Phase 09 review handover (`DEC-P09-01`–`DEC-P09-07` resolved in `DEC-024`) |

### 1.3 Phase 11 Final Qualification Gates (`Q11-01–Q11-11`, branch `yuhmad`) — `PENDING / NOT RUN`

*(Status values below are placeholders pending independent Phase 11 QA on branch `yuhmad`; Coordinator updates every row with verified output & counts in the final commit.)*

| Gate | Scope *(branch `yuhmad`, Strategy G2 / Option A)* | Status | Verified Evidence / Notes |
|---|---|---|---|
| **`Q11-01`** | `src/*.py` byte-lock (`44e442cf9b7f...`) & verbatim contract parity vs `6c91f1f8` | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |
| **`Q11-02`** | Git ancestry (`6c91f1f8` single-parent `yuhmad`), `archive/` (`32` + `8` files), `results/historical/` (`0o444`) | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |
| **`Q11-03`** | Full-2016 models/preprocessors (`15/15` SHA-256) & frozen reload parity (`0.0`) | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |
| **`Q11-04`** | `73/73` JSON manifests strict parse & fingerprint lock (sanitized copies intact) | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |
| **`Q11-05`** | Submission SHA-256 (`8e3f5ae3...`) & `REV-04` read-only `--validate-only` / `--write-validation-report` | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |
| **`Q11-06`** | Automated `pytest` qualification suite *(historical Phase 06 baseline: `118 passed, 18.41s`; new count pending)* | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |
| **`Q11-07`** | Report consistency (`scripts.generate_report --profile full --check-consistency`) & PNG `IHDR` headers | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |
| **`Q11-08`** | `REV-02`–`REV-06` wording grep & `DEC-024` / PPTX XML consistency | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |
| **`Q11-09`** | Privacy, secret, exclusion & `.gitignore` verification (`DEC-P09-01`, `DEC-P09-02`) | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |
| **`Q11-10`** | Artifact inventory & provenance ledger SHA-256 match (`DEC-P09-01`, `reports/artifact_inventory.md`) | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |
| **`Q11-11`** | Final staging safety & STOP-before-Phase-12 check (no remote push / PR / Kaggle submit) | `PENDING` | `NOT RUN — awaiting Phase 11 QA` |

---

## 2. Historical Completed Assignments (Phase 00–07 Local Baseline)

| Task ID | Wave | Owner | Class | Status | Board Seq | Evidence / Deliverables |
|---|---|---|---|---|---|---|
| `W0-DATA` | Wave 0 | `data-eng` | LIGHT | `PASS` | `#1` → `#6` | `logs/workers/data-eng/wave0_data_env_audit.{json,md}` (M1 Pro 10c, 16 GiB RAM, 394 GiB free disk, 6 CSV SHA-256 + row counts, `.docx` extracted) |
| `W0-AB-AUDIT` | Wave 0 | `research-eda` | LIGHT | `PASS` | `#2` → `#5` | `logs/workers/research-eda/wave0_ab_audit.md` (100% CSV↔MD match, PNG metadata, A00 vs B00 explanation, missing `ablation_B_details.csv`) |
| `W0-QA` | Wave 0 | `qa-verifier` | LIGHT | `PASS` | `#3` → `#7` | `logs/workers/qa-verifier/wave0_contract_qa_audit.md` (`DEC-001`..`DEC-018`, A/B risk list, hybrid `FeatureBuilder` spec, 56 mandatory tests) |
| `W0-ENV` | Wave 0 | `data-eng` | LIGHT | `PASS` | `#8` → `#11` | `.venv/` (Python 3.12.4 arm64), Homebrew `libomp 23.1.7`, `requirements.txt`, `requirements-lock.txt`, `data/raw/*` symlinks, `results/historical/*` (10/10 smoke imports PASS) |
| `W0-SITE-EDA` | Wave 0 | `research-eda` | LIGHT | `PASS` | `#9` → `#12` | `logs/workers/research-eda/wave0_site_metadata_summary.{md,json}` (16/16 site offsets confirmed, `precip_depth_1_hr` NaN-as-dry catch, holiday DROP verdict) |
| `W1-QA-TESTS-AB` | Wave 1 | `qa-verifier` | LIGHT | `PASS` | `#10` → `#14` | `tests/{__init__,conftest,test_data,test_cleaning}.py` (37 fns / 52 cases, `py_compile` PASS) |
| `W1-DATA-CORE` | Wave 1 | `data-eng` | LIGHT | `PASS` | `#13` → `#21` (`#27` QA) | `configs/*.yaml`, `src/{__init__,config,common,data,cleaning,utils,evaluation}.py`, `scripts/{__init__,prepare,task_A,task_B}.py`, `52 passed` (`#27`), 2 LOW nits logged |
| `W0-DOCS` | Wave 0 | `research-eda` | LIGHT | `PASS` | `#15` → `#17` (`#27` QA) | `.gitignore` (+`catboost_info/`), internal `AGENTS.md` *(excluded from branch `yuhmad` per `DEC-P09-02`)*, `MASTER_PLAN.md`, `DECISIONS.md` (initial `DEC-001`–`DEC-021`), `README.md`; local `git init -b main` verified safe |
| `W2-QA-TESTS-C` | Wave 2 | `qa-verifier` | LIGHT | `PASS` | `#16` → `#18` | `tests/{test_features,test_leakage}.py` (23 fns / 27 cases, `py_compile` PASS) |
| `W2-FEATURES-IMPL` | Wave 2 | `feature-eng` | LIGHT | `PASS` | `#19` → `#25` (`#29` QA) | `src/features.py` (C00=7..C07=67; `27 passed`, 0 defects `#29`) |
| `W3-MODELS-IMPL` | Wave 3 | `ml-eng` | LIGHT | `PASS` | `#20` → `#23` (`#27` QA) | `src/models.py` (`LGBMModel`, `CatBoostModel`, `RidgeModel`/`Ridge`, `EnsembleModel`; `14 passed` `#27`, `0.000e+00` reload diff) |
| `W1-PREP-AND-FULL-AB` | Wave 1 | `data-eng` | HEAVY (exclusive) | `PASS` | `#22` → `#38` (`#43` QA) | `standard`/`full` caches (`1.10 GiB`), full 20.2M `A00=1.011990`, `A09=1.006462`, `B00=1.017312`, `B01=0.951664`, `B03a=0.947184`, `B05=0.947198` (`433,987` removed) |
| `W3-SCRIPTS-PIPELINE` | Wave 3 | `ml-eng` | LIGHT | `PASS (closed #45/#76)` | `#26` → `#33` (`#45`/`#76` QA) | `src/pipeline.py`, `scripts/{task_D,train,evaluate,predict,run_all}.py` (`6,170L`, `py_compile`/`--help`/`--dry-run` PASS; re-verified after `DEF-PIPE-01..05` closure `#45` & `G9` `#76`; row closed in `REV-05`) |
| `W1-QA-G0-AND-MODELS` | Wave 1 | `qa-verifier` | LIGHT | `PASS` | `#24` → `#27` | `tests/test_models.py` + `logs/workers/qa-verifier/w1_g0_ab_models_audit.md` (`G0` PASS, `66 passed, 0 failed, 0 skipped`) |
| `W2-QA-VERIFY-G3` | Wave 2 | `qa-verifier` | LIGHT | `PASS` | `#28` → `#29` | `logs/workers/qa-verifier/w2_g3_leakage_audit.md` (**G3 PASS**, `27 passed, 0 failed, 0 skipped`, 0 defects) |
| `W2-TASK-C-SCRIPT` | Wave 2 | `feature-eng` | LIGHT | `PASS (verified #51)` | `#30` → `#31` (`#51` QA) | `scripts/task_C.py` (`1,472L`, `py_compile`/`--help` PASS, `selected_features.json` aligned w/ `pipeline.py`; verified under `G2 PASS` `#51`; row closed in `REV-05`) |
| `W5-REPORT-SCRIPT-EDA` | Wave 5 | `research-eda` | LIGHT | `PASS` | `#32` → `#36` | `scripts/generate_report.py` (`1,731L`), executed `notebooks/01_eda.ipynb` (`5.75s`, 0 errors), 3 IHDR-verified PNGs |
| `W6-QA-TESTS-PIPELINE` | Wave 6 | `qa-verifier` | LIGHT | `PASS (initial FAIL; DEF-PIPE-01..05 closed #45)` | `#34` → `#35` (`#45` QA) | `tests/test_pipeline.py` (initially `18 passed, 4 failed`; caught `DEF-PIPE-01..05` in `src/pipeline.py`, all fixed in `W3-FIX-PIPELINE` & closed `#45` with `118/118`; row closed in `REV-05`) |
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
| `W4-INTEGRATED-EVAL` | Wave 4 | `ml-eng` | HEAVY (exclusive) | `PASS` | `#61` → `#63` (`#69` QA) | `DEC-022` `D06 CF=0.802803` (`11` fits), `T1–9→T10–12=1.032539` (`M0=0.591731`), Conditional LOCO 4/4 `component_helpful` (`231.2m`, peak `5.38 GiB`, `0` errors) |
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

## 5. Phase 10 Integration Summary & Recovery Pointer

- **Current Phase & Status:** **Phase 10 Integration on branch `yuhmad` (isolated staging clone, Layout 1b) — awaiting Phase 11 independent QA (`Q11-01–Q11-11: PENDING`).** Historical local baseline (`4f00d556`, Phase 00–07): `G0–G11` **`12/12 PASS`**. Phase 09 reconciliation: `R09-01–R09-07` **`7/7 PASS`**.
- **Branch & Strategy (`DEC-P10-01`, `DEC-024`):** Local proposed candidate branch **`yuhmad`** — **Strategy G2 single-parent selective snapshot** atop official upstream `main` (`6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63`, parent #2 `070fa41ca8d7afbff8046656c0dfae0d84afbafe`), **Option A zero-retrain** (`10/10` `src/*.py` locked at `pipeline_code_fingerprint = 44e442cf9b7fa0d07304309dab7e346e5ae7206c7d7cf6415e97b2970bf8a7a7`), `58` public files sanitized (`DEC-P09-01`), internal AI docs excluded (`DEC-P09-02`), dual upstream archives preserved (`archive/group_upstream/` 32 files + `archive/group_upstream_taskC_v1/` 8 files, `DEC-P09-03`), `REV-02`–`REV-06` applied. Does **NOT** replace official `main` and is **NOT** approved by the full group.
- **Primary Result (`20,216,100` rows, `19,867,540` masked, zero-retrain canonical `AG-*`):** `A00=1.011990` → `A09=1.006462` → `B00=1.017312` → `B05/C00=0.947198` → `C07/D00=0.837973` → `D01=0.811162` → `D04=0.808523` → **`D06_CF=0.802803`** (`D06_SELCV=0.801895`, `D06_CF_RAW=0.802827`, `DEC-022` `thr=0.005`, `11` active fits, layer-8 cross-fitted weights over `selection_cv` base OOFs — NOT nested CV). Temporal `T1–9→T10–12` `DIAGNOSTIC` = `1.032539` (`M0=0.591731`). Upstream `main` (`6c91f1f8`, `MinhAgain`) reference reported CV: `GRP-C06b=0.864957`, `GRP-D06=0.834470` (different hardware/protocol — see `README.md` & `reports/final_report.md`).
- **Final Local Submission (excluded from Git & ZIP):** `outputs/submission.csv` (`41,697,600` rows, `796,110,351 B`, SHA-256 `8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`, `kaggle_status: NOT SUBMITTED`).
- **Historical Offline Review ZIP (excluded from Git):** `ASHRAE-GEPIII-v1.0.0-Review.zip` (`240` files, `10,728,494 B` / `10.23 MiB`, SHA-256 `decbe95ac58fbe6ff09a7a6b989b3020327f04f2771d856d8185b97562d7e4cf`).
- **Recovery / Next Step:** Complete Phase 10 integration commits in isolated staging, execute independent Phase 11 QA gates **`Q11-01–Q11-11`**, record verified `Q11` outputs here in the final staging commit, and **STOP before Phase 12** (do not push to remote, open a PR, or upload to Kaggle without explicit Product Owner approval).
