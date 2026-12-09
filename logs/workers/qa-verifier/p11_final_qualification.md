# Phase 11 Independent QA Qualification Report — Branch `yuhmad` (`P11-QA-QUALIFICATION`)

> **Role:** Independent Phase 11 QA Verifier (`qa-verifier`; authored zero Phase 10 commits)
> **Run 1 Full Qualification (UTC):** `2026-12-09T10:06:43.767337+00:00` @ `yuhmad` `99ba7e852524bf0d5183b7ac2b0e6fd7eef57a11` (`4` commits) → **`FAIL`** (`9/11 PASS`, `2/11 FAIL` — caught `DEF-Q11-01` `MEDIUM` at `.gitignore:9`)
> **Run 2 Targeted Re-Verification (UTC):** `2026-12-09T10:08:58.360251+00:00` @ `yuhmad` `2469290def5574667c293407d55dda9e18cfc840` (`5` commits; `diff` vs Run 1 strictly `[".gitignore"]`, 1-char fix) → **`PASS`** (`11/11 PASS`, `DEF-Q11-01` **CLOSED**)
> **Upstream Base / Ancestry:** `main` @ `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63`; historical Task C v1 @ `070fa41ca8d7afbff8046656c0dfae0d84afbafe` preserved in ancestry
> **Local Reference Baseline (Read-Only):** `<ORIG_ROOT>` @ `4f00d556531e50f551197446bf5f0cc75fa8f967` (`G0–G11 PASS`, offline; absent from staging `.git` object DB)
> **Staging Target (Read-Only):** `<STAGING_ROOT>` (Layout 1b — read-only raw CSV/dataset symlinks only; zero symlinks for `outputs/`, `data/cache/`, `artifacts/models/`, `artifacts/preprocessors/`)
> **Execution Discipline:** Sequential single-job validation; `OMP_NUM_THREADS=1` for model/streaming/report/re-verification checks; `OMP_NUM_THREADS=2` for `pytest`; outer lock `<STAGING_BASE>/.heavy_job.lock` acquired strictly around Run 1 full 41.7M streaming validation and removed on exit; zero modifications inside `<ORIG_ROOT>`, `<PHASE09_ROOT>`, or `<STAGING_ROOT>`; zero Git writes/pushes/PRs/merges; zero retraining; Kaggle status **`NOT SUBMITTED`**.
> **Path Privacy Note:** Absolute local paths and personal email headers are replaced with placeholders (`<REPO_ROOT>`, `<ORIG_ROOT>`, `<STAGING_ROOT>`, `<STAGING_BASE>`, `<PHASE09_ROOT>`, `<DESKTOP_ROOT>`, `<REDACTED_EMAIL>`).

---

## 1. Executive Verdict & Audit Trail

- **Final Verdict (`2469290d`):** **`PASS`** *(**11 / 11 gates `PASS`**, 0 `FAIL`, 0 `BLOCKED`, 0 `NOT RUN`)*
- **Open Defects:** **`0` `CRITICAL`, `0` `HIGH`, `0` `MEDIUM`, `0` `LOW`**
- **Closed Defects:** **`1` `MEDIUM` (`DEF-Q11-01` at `.gitignore:9`)** — identified during Run 1 (`99ba7e85`), remediated by Coordinator in single-parent commit `2469290def5574667c293407d55dda9e18cfc840` (`fix(gitignore): ignore raw dataset directory symlink (DEF-Q11-01)`), and verified closed in Run 2 (`2469290d`).
- **Carry-Forward Basis (Run 1 → Run 2):** `git diff --name-only 99ba7e852524bf0d5183b7ac2b0e6fd7eef57a11..2469290def5574667c293407d55dda9e18cfc840` is strictly **`[".gitignore"]`** (1-character removal of trailing `/` at line 9, `index a29e457..0b61d40`). Accordingly, Run 2 independently re-verified **`Q11-02`, `Q11-08`, `Q11-09`, `Q11-10`, and `Q11-11`**, while **`Q11-01`, `Q11-03`, `Q11-04`, `Q11-05`, `Q11-06`, and `Q11-07`** remain strictly unaffected and carry forward their verbatim Run 1 evidence without re-running the 112.0s streaming validation or `pytest`.

### Gate Summary Table (`Q11-01–Q11-11`)

| Gate | Scope | Run 1 (`99ba7e85`) | Run 2 (`2469290d`) | Verification Basis | Notes | Headline Evidence |
|---|---|---|---|---|---|---|
| **`Q11-01`** | Canonical Source Integrity | `PASS` | **`PASS`** | Run 1 *(carried forward)* | `INFO-09` | `10/10` `src/*.py` byte-identical; `pipeline_code_fingerprint=44e442cf...0bf8a7a7`; `code_fingerprint=86b7e9c8...018076f`; `3/3` upstream verbatim (`PROJECT_CONTRACT.md`, `config.py`, `common.py`); `9/9` scripts byte-identical; `evaluate.py` AST identical modulo string literals (`--weight-prune-threshold` default `0.0`); `predict.py --profile` `required=True` |
| **`Q11-02`** | Git Ancestry & Branch Isolation | `FAIL` | **`PASS`** | Run 2 *(re-verified)* | `DEF-Q11-01` **CLOSED**, `INFO-10` | `git status --porcelain=v1 == ""`; `.gitignore:9` matches Layout 1b symlink (`exit 0`) & real dir (temp-repo test `exit 0`); `0/277` tracked files ignored; branch `yuhmad` @ `2469290d`; `main`/`origin/main` @ `6c91f1f8`; `5` single-parent commits; `070fa41c` ancestor; `4f00d556` absent from staging ODB; `32/32` + `8/8` verbatim archives; `4/4` `0o444` `results/historical/`; `0` tracked symlinks; `0` writable dir symlinks |
| **`Q11-03`** | Model & Preprocessor Compatibility | `PASS` | **`PASS`** | Run 1 *(carried forward)* | — | `23/23` SHA-256 match baseline (`15` binaries = `186,237,146` B); `4/4` `FeatureBuilder` frozen, 52-col exact, `0/6` raw pickle transient keys, `train_oof` raises `ValueError`; `11/11` models load via staging `src.models`, tree counts match `meter_meta.json`, 16-row synthetic reload parity `max_abs_diff=0.0`, peak RSS `0.5227 GiB` |
| **`Q11-04`** | Experimental Artifact Integrity | `PASS` | **`PASS`** | Run 1 *(carried forward)* | — | `73/73` original & staging manifests strict JSON (`30` identical + `43` sanitized-only, `0` deep JSON diffs after `<REPO_ROOT>` restore); `46/46` `results/` files (`41` identical + `5` sanitized-only, `0` other diffs; `ensemble_weights{,_smoke}.json` identical); all 19 canonical metrics exact; `32/32` OOF `.npy` `float64` (sum `20,216,100`); `3/3` cache manifests; `58/58` ledger entries in provenance doc |
| **`Q11-05`** | Submission Integrity & Read-Only CLI | `PASS` | **`PASS`** | Run 1 *(carried forward)* | — | 5a smoke: exit `0` (`2.27s`, `read_only=True`); 5b full 41.7M streaming: exit `0` (wall `112.00s`, internal `110.35s`, peak RSS `1.2481 GiB`), `41,697,600` rows, `796,110,351` B, SHA-256 `8e3f5ae3...0d717a6b`, `0` dupes/mismatches/NaN/Inf/negatives, `NOT SUBMITTED`; 5c collision guard: exit `2` (`1.91s`); `4/4` watched `submission_*.json` SHA-256 & `mtime_ns` strictly unchanged; all locks absent |
| **`Q11-06`** | Automated Tests (`pytest`) | `PASS` | **`PASS`** | Run 1 *(carried forward)* | — | Sequential after `Q11-05` (`OMP_NUM_THREADS=2`): **`130 passed, 0 failed, 0 skipped, 0 errors`**, exit `0`, pytest `20.50s` (wall `21.40s`), peak RSS `0.4847 GiB` |
| **`Q11-07`** | Academic Deliverable Consistency | `PASS` | **`PASS`** | Run 1 *(carried forward)* | `INFO-01..03`, `INFO-08` | `generate_report --check-consistency`: `[CHECK:PASS] blocks=18 cells=839 pngs=22 errors=0` (`_generated_tables.md` unchanged); `22/22` + `4/4` + `2/2` PNG `IHDR`/CRC/`IEND` valid; `presentation.pptx` valid ZIP, `16:9`, `18` slides, `11` pictures, `14` tables, `18/18` non-empty notes, synced caveats; `39/39` Q&As; `DEC-001..DEC-024`; `12/12` `artifact_inventory.md` §7 SHA-256 exact; `0` unqualified `unbiased` in active docs/code; `2/2` notebooks executed (`8/8`, `7/7`, `0` errors); `61/61` active relative Markdown links resolve |
| **`Q11-08`** | Privacy & Repository Hygiene | `PASS` | **`PASS`** | Run 1 + Run 2 `.gitignore` | `INFO-04`, `INFO-05`, `INFO-08` | `277/277` tracked files (+ updated `.gitignore` blob `0b61d40280af`, `1,797` B + PPTX XML/`docProps` + `28/28` PNG metadata chunks): `0` secrets/tokens, `0` personal paths, `0` local agent dirs, `0` hostnames/LAN IPs, `0` emails in tracked blobs, `0` private chat strings, `0` forbidden files, `0` files `> 5 MiB` (max `2.003 MiB`), `0` misleading sole-authorship/group-approval/Kaggle claims |
| **`Q11-09`** | Original Workspace Preservation | `PASS` | **`PASS`** | Run 1 full + Run 2 live | `INFO-07` | Run 1 full SHA-256 vs `wave0_preflight_before.json`: `234/234` tracked, `10/10` `src`, `15/15` `models_full`, `8/8` `preprocessors_full`, `73/73` manifests, `38/38` `oof_full`, `2/2` submissions, `3/3` review ZIPs, `6/6` raw CSVs, `data/cache/` (`1,591` files, `6,170,501,119` B, `8/8` manifest hashes). Run 2 live re-check confirms `orig_head` match, `status --porcelain` match, `0` files in `<ORIG_ROOT>` modified post-Wave-0, all locks absent |
| **`Q11-10`** | Publication History Audit (`6c91f1f8..2469290d`) | `PASS` | **`PASS`** | Run 2 *(5-commit range)* | `INFO-05`, `INFO-06` | `5` commits (`278` added/modified blob entries, `276` unique blob SHAs covering all `245` `rev-list` new blobs): `0` forbidden files/extensions, `0` blobs `> 5 MiB`, `0` secrets/personal paths/private chat content in blobs or commit messages, `0` `Co-authored-by:` trailers |
| **`Q11-11`** | Personal Branch Delivery Readiness | `FAIL` | **`PASS`** | Run 2 *(re-verified)* | `DEF-Q11-01` **CLOSED**, `INFO-06` | Remote `git ls-remote --heads --tags https://github.com/MinhAgain/project.git` (exit `0`) returns strictly `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63 refs/heads/main` only; `yuhmad` clean (`""`) at `2469290d`; `main` unchanged; `0` pushes/PRs/merges/tags/stashes; `README.md:5-10` framing accurate; single-parent Strategy G2 ready |

---

## 2. Defect Register (All Closed)

### `DEF-Q11-01` — `MEDIUM` — **`CLOSED`** — `.gitignore:9` (Run 1 `Q11-02`, `Q11-11`)

- **Found In:** Run 1 (`2026-12-09T10:06:43.767337+00:00`) at commit `99ba7e852524bf0d5183b7ac2b0e6fd7eef57a11`
- **Location:** `.gitignore:9` (`ashrae-energy-prediction (2)/`)
- **Defect Summary:** In Git's gitignore specification, a trailing slash (`/`) matches only actual directories, not symbolic links pointing to directories. In Layout 1b staging (`ashrae-energy-prediction (2) -> ../../Project ML/ashrae-energy-prediction (2)`), Run 1 `git status --porcelain` reported `?? "ashrae-energy-prediction (2)"` (`git check-ignore -v` exited `1`), violating the literal `working tree clean` criterion and risking accidental staging of an external `120000` symlink via `git add -A`.
- **Fix Commit:** `2469290def5574667c293407d55dda9e18cfc840` (`fix(gitignore): ignore raw dataset directory symlink (DEF-Q11-01)`, single parent `99ba7e852524bf0d5183b7ac2b0e6fd7eef57a11`, diff strictly `[".gitignore"]`):
  ```diff
  -ashrae-energy-prediction (2)/
  +ashrae-energy-prediction (2)
  ```
- **Closure Verification (Run 2, `2026-12-09T10:08:58.360251+00:00`):**
  - `git -C "<STAGING_ROOT>" diff --name-only 99ba7e852524bf0d5183b7ac2b0e6fd7eef57a11..2469290def5574667c293407d55dda9e18cfc840` → `[".gitignore"]` (`index a29e457..0b61d40`, `1,797` B, SHA-256 `35c0fa2b89ceee128af1982945aa9452ea827fc09ac7e19fc1f6dae65c0d8160`).
  - `git -C "<STAGING_ROOT>" status --porcelain=v1` → `""` (strictly clean).
  - `git -C "<STAGING_ROOT>" check-ignore -v "ashrae-energy-prediction (2)"` → exit `0`, `.gitignore:9:ashrae-energy-prediction (2)	ashrae-energy-prediction (2)`.
  - Ephemeral temp Git repo verification with the identical `.gitignore` and a **real directory** `ashrae-energy-prediction (2)/dummy.csv`: `git check-ignore -v "ashrae-energy-prediction (2)"` → exit `0` (`.gitignore:9`); `git check-ignore -v "ashrae-energy-prediction (2)/dummy.csv"` → exit `0` (`.gitignore:9`).
  - `git -C "<STAGING_ROOT>" ls-files -i -c --exclude-standard` → `""` (`0/277` tracked files affected).

---

## 3. Detailed Gate Results

### `Q11-01` — Canonical Source Integrity (`PASS`, Run 1 carried forward)
- **`src/*.py` (`10/10`):** Byte-identical (size + full 64-hex SHA-256) across `<STAGING_ROOT>/src/*.py`, `<ORIG_ROOT>/src/*.py`, and commit `4f00d556531e50f551197446bf5f0cc75fa8f967`.
- **Runtime Fingerprints (imported with `sys.path[0] = <STAGING_ROOT>`):**
  - `src.pipeline.pipeline_code_fingerprint()["combined_sha256"]` = `44e442cf9b7fa0d07304309dab7e346e5ae7206c7d7cf6415e97b2970bf8a7a7` (exact match).
  - `src.utils.code_fingerprint()["combined_sha256"]` = `86b7e9c8cdca0b843adba6b3bc8f7d91b938d2eedede8c2f69fac9525018076f` (exact match).
- **Upstream Verbatim Files vs `6c91f1f8` (`3/3`, 0-byte diff):** `PROJECT_CONTRACT.md` (`15,020` B, `f6a35dd6ce90...`), `src/config.py` (`480` B, `0ebecb8932d4...`), `src/common.py` (`4,169` B, `5458b47eb78a...`).
- **Identical Scripts vs `4f00d556` (`9/9`):** `scripts/__init__.py` (`61` B), `prepare.py`, `task_A.py`, `task_B.py`, `task_C.py`, `task_D.py`, `train.py`, `run_all.py`, `generate_report.py`.
- **`scripts/evaluate.py`:** `136` unified diff lines vs `4f00d556`. AST strictly identical modulo string literals (docstring, comments, and human-readable label/help/note strings updated for `REV-02`/`REV-03`/`DEC-024`). `--weight-prune-threshold` (`scripts/evaluate.py:1777`) keeps `type=float, default=0.0`.
- **`scripts/predict.py`:** `509` unified diff lines vs `4f00d556`. `--profile` (`scripts/predict.py:337`) keeps `required=True`. Adds default read-only `--validate-only` (lock disabled unless `--lock` is passed at lines `439–442`) plus opt-in exclusive atomic `--write-validation-report <new_path>` with fail-fast path-safety guards. CLI deviations vs `PROJECT_CONTRACT.md` documented in `README.md:214-222` (`INFO-09`).

### `Q11-02` — Git Ancestry and Branch Isolation (`PASS`, Run 2 re-verified)
- Active branch: `yuhmad` at `2469290def5574667c293407d55dda9e18cfc840`; `main` and `origin/main` at `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63`; `git status --porcelain=v1 == ""`; `0` local tags; `0` stashes; `0` tracked symlinks (`277` tracked blobs, all mode `100644`); `0/277` tracked files matched by `.gitignore`.
- Ancestry: `6c91f1f8` ancestor (`rc=0`), `070fa41c` ancestor (`rc=0`), local `4f00d556` **not** an ancestor (`rc=128`, confirmed absent from staging `.git` object DB).
- Linear single-parent commits (`6c91f1f8..2469290d`, `5/5` have `parent_count == 1`):
  1. `d0a7fecceb008fecb37e04c9d3d050efcdfaae04` — `feat(integration): import qualified ASHRAE pipeline snapshot` (`198 A, 20 M, 13 D`)
  2. `3ce04c00ce58435d25b6db75b8bfe66c93315a13` — `docs(provenance): preserve upstream research contributions` (`45 A, 1 M`)
  3. `a86a00a66834aadd287b294644618abe6478db4c` — `fix(predict): make submission validation read-only` (`2 M`)
  4. `99ba7e852524bf0d5183b7ac2b0e6fd7eef57a11` — `docs(science): clarify evaluation limitations and reproducibility` (`11 M`)
  5. `2469290def5574667c293407d55dda9e18cfc840` — `fix(gitignore): ignore raw dataset directory symlink (DEF-Q11-01)` (`1 M`: `.gitignore`)
- Archives & immutable historical records (verified in Run 1, untouched by commit #5):
  - `archive/group_upstream/`: `32/32` verbatim files match `6c91f1f8` SHA-256 (plus `README.md`). Remaining `15/47` upstream files reside verbatim at root/`src/`/`reports/figures/` (`PROJECT_CONTRACT.md`, `src/config.py`, `src/common.py`, `11` A/B PNGs) plus selectively merged `.gitignore`.
  - `archive/group_upstream_taskC_v1/`: `8/8` verbatim files introduced in `070fa41c` match `070fa41c` SHA-256 (plus `README.md`).
  - `results/historical/`: `4/4` files match `4f00d556` SHA-256 and staging filesystem mode `0o444` (`INFO-10`).
- Staging directory isolation: `outputs/`, `data/cache/`, `artifacts/models/`, and `artifacts/preprocessors/` are all absent (`exists=False`, `is_symlink=False`). Only the `7` read-only Layout 1b symlinks exist (`ashrae-energy-prediction (2)` and `6` `data/raw/*.csv`), all gitignored.

### `Q11-03` — Model and Preprocessor Compatibility (`PASS`, Run 1 carried forward)
- Read-only load from `<ORIG_ROOT>/artifacts/{models,preprocessors}/full/` importing `<STAGING_ROOT>/src/{models,features,pipeline}.py` (`OMP_NUM_THREADS=1`, peak RSS **`0.5227 GiB`**; full record in `q11_model_prep_compat.json`).
- Checksums: `15/15` files under `models/full/` (`11` `.artifact` + `4` `meter_meta.json`) and `8/8` under `preprocessors/full/` (`4` `feature_builder.joblib` + `4` `feature_schema.json`) match `wave0_preflight_before.json`. Total across `15` binaries = **`186,237,146` B** (exact match). All `4` `meter_meta.json` report `status="PASS"` and `code_fingerprint="44e442cf...0bf8a7a7"`.
- Preprocessors (`4/4` `src.features.FeatureBuilder`): `is_frozen_=True`, exact 52-column order matching `results/selected_features.json` and `feature_schema.json`, `categorical_cols=['building_id', 'site_id', 'primary_use_code']`, `get_schema()` exact equality (`unknown_codes`: `m0=1449/16/16`, `m1=1414/16/16`, `m2=1443/16/16`, `m3=1332/16/16`), `0/6` transient keys in raw pickle bytes, all `6` transient attributes strictly `None` on loaded instances, and `transform(..., mode="train_oof")` raises `ValueError` on `4/4`.
- Models (`11/11` loaded twice via `MODEL_REGISTRY[model_type].load`, predicted on 16-row synthetic 52-col dtype-matched batch):

| Meter / Cand | Format | Input Cols | Match 52 | Trees (Actual / Meta) | `meta` SHA-256 | Finite | Reload `max_abs_diff` |
|---|---|---:|---|---|---|---:|---:|
| `m0/D01` | `lgbm_model_v1` | 52 | `True` | `1142 / 1142` | `True` | `True` | `0.0` |
| `m0/D04` | `lgbm_model_v1` | 52 | `True` | `388 / 388` | `True` | `True` | `0.0` |
| `m1/D01` | `lgbm_model_v1` | 52 | `True` | `1906 / 1906` | `True` | `True` | `0.0` |
| `m1/D04` | `lgbm_model_v1` | 52 | `True` | `3047 / 3047` | `True` | `True` | `0.0` |
| `m2/D01` | `lgbm_model_v1` | 52 | `True` | `1894 / 1894` | `True` | `True` | `0.0` |
| `m2/D04` | `lgbm_model_v1` | 52 | `True` | `2340 / 2340` | `True` | `True` | `0.0` |
| `m3/D01` | `lgbm_model_v1` | 52 | `True` | `1243 / 1243` | `True` | `True` | `0.0` |
| `m3/D02` | `catboost_model_v1` | 52 | `True` | `457 / 457` | `True` | `True` | `0.0` |
| `m3/D03` | `ridge_model_v1` *(209 enc.)* | 52 | `True` | `None / None` | `True` | `True` | `0.0` |
| `m3/D04` | `lgbm_model_v1` | 52 | `True` | `576 / 576` | `True` | `True` | `0.0` |
| `m3/D05` | `catboost_model_v1` | 52 | `True` | `752 / 752` | `True` | `True` | `0.0` |

### `Q11-04` — Experimental Artifact Integrity (`PASS`, Run 1 carried forward)
- **Manifests (`73/73`):** All original manifests match `wave0_preflight_before.json` and parse with strict JSON (`allow_nan=False`). All `73` staging copies parse strictly with zero local user-path hits (`30` byte-identical, `43` sanitized-only) and **`0` deep JSON equality diffs** when substituting `<REPO_ROOT>` back to `<ORIG_ROOT>` in string values only.
- **`results/` (`46` files = `42` CSV/JSON + `4` `historical/`):** `41` byte-identical to `4f00d556`, `5` sanitized-only (`ablation_D_details.csv`, `ablation_D_details_smoke.csv`, `ablation_pipeline_details.csv`, `error_analysis_full.json`, `error_analysis_smoke.json`), `0` other diffs. `results/ensemble_weights.json` and `results/ensemble_weights_smoke.json` byte-identical to `4f00d556` (`DEC-P09-05` Option A).
- **Canonical Metrics Verified (6-decimal exact):** `A00=1.011990`, `A09=1.006462`, `B00=1.017312`, `B05=0.947198`, `C00=0.947198`, `C07=0.837973`, `D00=0.837973`, `D01=0.811162`, `D04=0.808523`, `D05=0.897060`, `D06_CF=0.802803`, `D06_SELCV=0.801895`, `D06_CF all_rows=1.055476`, `Temporal=1.032539` (`M0=0.591731`, tagged `DIAGNOSTIC`), `LOCO NO_A=0.807435 / NO_B=0.816542 / NO_C=0.954249 / NO_D=0.837973`.
- **OOF Arrays & Cache (read-only in `<ORIG_ROOT>`):** `32/32` `.npy` arrays (`mmap_mode='r'`, `float64`), shapes `m0=(12060910,)`, `m1=(4182440,)`, `m2=(2708713,)`, `m3=(1264037,)` (sum `20,216,100`, exact match to `data/cache/full/manifest.json["train_rows_by_meter"]`). `3/3` profile `manifest.json` files (`smoke`, `standard`, `full`) match baseline SHA-256 (`1,591` files, `6,170,501,119` B total).
- **Provenance Ledger:** `docs/YUHMAD-BRANCH-PROVENANCE.md` enumerates **`58/58`** sanitized files from `wave1_sanitization_ledger.json` (`0` missing).

### `Q11-05` — Submission Integrity & Read-Only `--validate-only` CLI (`PASS`, Run 1 carried forward)
- Executed from cwd `<STAGING_ROOT>` with `OMP_NUM_THREADS=1`; outer lock `<STAGING_BASE>/.heavy_job.lock` held strictly during Step 5b and removed in `finally`.
- **Step 5a (smoke, default read-only):** exit `0`, wall `2.2682 s`, peak RSS `0.2262 GiB`, `101,952` rows, `1.80 MiB`, `sha256=872bb5c0f4d67ae4...`, `kaggle_status=NOT SUBMITTED`, `read_only=True`.
- **Step 5b (full 41.7M streaming + `--write-validation-report`):** exit `0`, wall `112.0031 s` (internal `110.348 s`), peak RSS `1.2481 GiB`, `41,697,600` rows (matches `test.csv` & `sample_submission.csv`), `796,110,351` B (`759.23 MiB`), full SHA-256 `8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`, header `row_id,meter_reading`, `row_id` strictly increasing `0..41,697,599`, `0` duplicates, `0` mismatches vs test/sample, `0` bad column chunks, `0` NaN/Inf/negatives, meters `[0, 1, 2, 3]` present, `kaggle_status="NOT SUBMITTED"`, `read_only_manifest_preserved=True`, `errors=[]`. Report saved to `q11_full_submission_validation_report.json`.
- **Step 5c (collision rejection vs `artifacts/manifests/submission_full.json`):** fail-fast exit `2` in `1.9128 s` (peak RSS `0.1842 GiB`).
- **Immutability:** All `4` watched manifest files (staging & original `submission_{full,smoke}.json`) retained identical SHA-256 and `mtime_ns` across before/5a/5b/5c. All lock paths absent.

### `Q11-06` — Automated Tests (`PASS`, Run 1 carried forward)
- Executed sequentially **after** `Q11-05` with `PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=2 MPLBACKEND=Agg` and `-o cache_dir=<STAGING_BASE>/.pytest_cache` from `<STAGING_ROOT>`.
- Result: **`130 collected — 130 passed, 0 failed, 0 skipped, 0 errors`**, exit code **`0`**, pytest reported **`20.50s`** (wall **`21.3992 s`**), peak RSS **`0.4847 GiB`** (`520,454,144` B). Complete log saved to `q11_pytest_full.txt`.

### `Q11-07` — Academic Deliverable Consistency (`PASS`, Run 1 carried forward)
- `python -m scripts.generate_report --profile full --check-consistency --threads 1`: exit `0`, `[CHECK:PASS] blocks=18 cells=839 pngs=22 errors=0` (`0.03s`, peak RSS `0.202 GiB`); `reports/_generated_tables.md` unchanged.
- PNG binary header (`IHDR` signature + length + dimensions + CRC32 + `IEND`): `22/22` valid in `reports/figures/` (`7,088,257` B exact), `4/4` valid in `archive/group_upstream/reports/figures/`, `2/2` valid in `archive/group_upstream_taskC_v1/reports/figures/`.
- `reports/presentation.pptx` (`2,100,461` B): `zipfile.testzip() is None`, `16:9` (`12,191,695 × 6,858,000`, ratio `1.777733`), `18` slides, `11` pictures, `14` native tables, `18/18` non-empty speaker notes; XML text synced with `REV-02`, `REV-03`, upstream `0.834470` / `0.864957`, `0.005`, `dayofyear`, `NOT SUBMITTED`; `0` `unbiased` hits; `0` stale `G10–G11 PENDING` hits.
- Documentation sync: `reports/defense_guide.md` (`39` Q&As `Q1–Q39`); `DECISIONS.md` (`DEC-001–DEC-024` + `DEC-P09-01..DEC-P09-07`); `PROGRESS.md` (`0` stale `REVIEW_READY`/`FAIL`; line 86 historical parenthetical closed; `Q11-01–Q11-11` kept `PENDING / NOT RUN` prior to Coordinator sign-off); `reports/artifact_inventory.md` §7 (`12/12` SHA-256 & byte size exact, total `3,684,012` B + `2/2` pre-sanitization offline notebook SHA-256s at line 233).
- Scientific caveats: `0` unqualified `unbiased` claims in active docs, `src/`, or `scripts/` (all `11` doc lines are explicit `REV-02`/`DEC-P09-05` disavowals or the Prokhorenkova et al. 2018 CatBoost paper citation); `REV-03` Conditional LOCO + non-causal wording, reported-CV upstream comparison + NVIDIA RTX 4060 GPU CatBoost credit, `dayofyear` caveat, `--weight-prune-threshold 0.005`, `REV-04` read-only fix, `DEC-P09-07` admin placeholders, `NOT SUBMITTED`, and `yuhmad` non-replacement aligned.
- Notebooks: `notebooks/01_eda.ipynb` (`nbformat 4.5`, `17` cells, `8/8` code executed, `0` errors) and `notebooks/02_results_demo.ipynb` (`nbformat 4.5`, `15` cells, `7/7` code executed, `0` errors) valid JSON, zero local paths, byte-identical to `<ORIG_ROOT>` after reversing their single `<REPO_ROOT>` token each (`INFO-02`).
- Relative Markdown links (`29` `.md` files, `69` links): `61/61` (`100%`) active/root/`reports/`/`docs/`/archive-README links resolve; `8` links in verbatim archived upstream `task_{A,B}.md` point to deduplicated root figures (`INFO-01`). See also `INFO-03`, `INFO-08`.

### `Q11-08` — Privacy and Repository Hygiene (`PASS`, Run 1 + Run 2 `.gitignore` re-verified)
- All `277/277` tracked files scanned in Run 1 (+ PPTX XML/`docProps` + `28/28` PNG metadata chunks containing only benign `Software=Matplotlib` version text). Run 2 re-scanned the single updated blob `.gitignore` (`0b61d40280af`, `1,797` B, SHA-256 `35c0fa2b89ceee128af1982945aa9452ea827fc09ac7e19fc1f6dae65c0d8160`): `0` secrets/tokens, `0` OS user paths, `0` hostnames/LAN IPs, `0` local agent dirs, `0` emails in tracked blobs, `0` private chat phrases, `0` forbidden tracked files, `0` files `> 5 MiB` (max `2,100,461` B = `2.003 MiB`), `0` misleading sole-authorship, group-approval, or Kaggle-submission claims. See `INFO-04`, `INFO-05`, `INFO-08`.

### `Q11-09` — Original Workspace Preservation (`PASS`, Run 1 full + Run 2 live re-verified)
- Run 1 full comparison of live `<ORIG_ROOT>` against `wave0_preflight_before.json` (captured `2026-12-09T09:36:33.539226+00:00`): exact match on `orig_head` (`4f00d556531e50f551197446bf5f0cc75fa8f967`), `status --porcelain` (3 untracked entries), `234/234` tracked file SHA-256s, `10/10` `src/*.py`, `15/15` `models_full`, `8/8` `preprocessors_full`, `73/73` `manifests`, `38/38` `oof_full` (`32` `.npy` + `6` JSON), `submission.csv` (`796,110,351` B, `8e3f5ae3...0d717a6b`), `submission_smoke.csv` (`1,887,216` B), `3/3` review ZIPs (`<ORIG_ROOT>`, `<DESKTOP_ROOT>`, Phase 09), `6/6` raw CSVs (size + `mtime_ns`), `data/cache/` (`1,591` files, `6,170,501,119` B, `8/8` `cache_manifest_hashes`, newest `mtime_utc = 2026-12-09T04:54:41.205530+00:00`; see `INFO-07`).
- Run 2 live re-check (`2026-12-09T10:08:58.360251+00:00`): `orig_head` unchanged, `status --porcelain` unchanged, **`0`** files modified anywhere under `<ORIG_ROOT>` post-Wave-0 capture, and all `3` `.heavy_job.lock` paths absent (`<ORIG_ROOT>`, `<STAGING_ROOT>`, `<STAGING_BASE>`).

### `Q11-10` — Publication History Audit (`PASS`, Run 2 5-commit audit)
- Audited all **`5` commits** (`d0a7fecc`, `3ce04c00`, `a86a00a6`, `99ba7e85`, `2469290d`) across `6c91f1f8..2469290d`: **`278`** added/modified blob entries, **`276`** unique blob SHAs covering all **`245`** new blobs from `git rev-list --objects --filter=object:type=blob 6c91f1f8..2469290d` (full audit in `q11_publication_history_audit.json`). Commit #5 (`2469290d`) modifies solely `.gitignore` (`0b61d40280af`), with `0` commit-message pattern hits and `0` `Co-authored-by:` trailers.
- Total across all 5 commits: `0` forbidden paths/extensions/files, `0` blobs `> 5 MiB` (max `reports/presentation.pptx`, `2,100,461` B), `0` secrets/credentials, `0` personal paths, `0` private chat content, `0` `Co-authored-by:` trailers. `git count-objects -vH`: `281` loose objects (`8.63 MiB`), `1` pack (`78` objects, `5.74 MiB`), `0` garbage. See `INFO-05`, `INFO-06`.

### `Q11-11` — Personal Branch Delivery Readiness (`PASS`, Run 2 re-verified)
- Local `yuhmad` is strictly clean (`git status --porcelain=v1 == ""`) at `2469290def5574667c293407d55dda9e18cfc840`; local `main` and `origin/main` remain unchanged at `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63`; `0` local tags; `0` stashes; clean single-parent Strategy G2 history (`5` commits).
- Read-only remote check (`git ls-remote --heads --tags https://github.com/MinhAgain/project.git`, exit `0`, Run 2) returned exclusively:
  ```text
  6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63	refs/heads/main
  ```
  Confirming zero `refs/heads/yuhmad`, zero extra branches, and zero remote tags. Zero pushes, PRs, or merges performed.
- `README.md:5-10` accurately presents `yuhmad` as a personal proposed improved edition built on upstream group work (`MinhAgain`, `ManhHaHuy06`), explicitly not replacing `main`, not claiming full-group approval, and keeping Kaggle status `NOT SUBMITTED`. Ready for Coordinator final sign-off / Phase 12 STOP-gate review by Product Owner.

---

## 4. Transparent Informational Notes (`INFO-01–INFO-10`)

- **`INFO-01` (`Q11-07`):** `8/69` relative Markdown links are unresolved strictly inside verbatim archived upstream reports (`archive/group_upstream/reports/task_A.md:36,58,66,124`; `task_B.md:24,45,124,126`) referencing `figures/{A,B}_*.png`, deduplicated at `reports/figures/` per `archive/group_upstream/README.md:76-96`. Active docs resolve `61/61` (`100%`).
- **`INFO-02` (`Q11-07`):** `notebooks/{01_eda,02_results_demo}.ipynb` contain no added in-file banner noting Phase 07 execution preservation (kept verbatim to Phase 07 aside from `1` `<REPO_ROOT>` display-string sanitization each per `DEC-P09-01`); preservation and non-re-execution in Phase 10–11 are disclosed in `README.md:199,244`, `docs/YUHMAD-BRANCH-PROVENANCE.md:164`, and `reports/artifact_inventory.md:223-224,233`.
- **`INFO-03` (`Q11-07`):** References to `scripts/evaluate.py:11,444,586` in `DECISIONS.md:87`, `reports/final_report.md:89`, and `reports/defense_guide.md:306` reflect pre-edit `4f00d556` line numbers; in HEAD those passages appear at lines `12–15`, `448–449`, and `593–594`.
- **`INFO-04` (`Q11-08`):** `logs/workers/data-eng/wave0_data_env_audit.md:18` includes a 1-sentence technical paraphrase under bullet label `Group Note .docx` (Task A+B sequential reuse as `C00`, Group 17 Ridge on meter 0, OOF mandate) with zero personal names, zero verbatim chat quotes, and no tracked `.docx`.
- **`INFO-05` (`Q11-08`, `Q11-10`):** Filename-only mentions of `AGENTS.md` (`9` lines in HEAD; `14` blob occurrences in `6c91f1f8..2469290d`) and `ASHRAE-GEPIII-Neon-Swarm-Master-Prompt.md` (`6` lines in HEAD; `8` blob occurrences in `6c91f1f8..2469290d`, plus commit `d0a7fecc` message lines 15–16) exist only in `.gitignore:91-92`, exclusion ledgers, and historical Phase 00–07 audit logs. Zero excluded file objects or prompt body contents exist in Git history.
- **`INFO-06` (`Q11-10`, `Q11-11`):** All `5` commits in `6c91f1f8..2469290d` store a personal contributor email (`<REDACTED_EMAIL>`) in Git `author`/`committer` header fields (zero `Co-authored-by:` trailers; zero emails in blobs or commit message bodies). Product Owner should confirm prior to Phase 12 push whether to keep it (matching upstream commit convention on `6c91f1f8`/`070fa41c`) or amend to a GitHub noreply email.
- **`INFO-07` (`Q11-09`):** `wave0_preflight_before.json` records `cache_inventory_sha256` (`c820fe8114811d5e...`) without specifying its delimiter/sorting recipe. Cache immutability is independently established via exact file count (`1,591`), exact byte sum (`6,170,501,119` B), `8/8` cache manifest SHA-256 matches, `38/38` `oof_full` SHA-256 matches, max `mtime_utc = 2026-12-09T04:54:41.205530+00:00` (prior to Wave 0 baseline), and `0` files in `<ORIG_ROOT>` touched post-Wave-0. Deterministic `rel|bytes|mtime_ns\n` digest: `6dd94ad6c5c71a4d723153b523c09d7ab433791cd46167b1f7c60b0f522dbc8a`.
- **`INFO-08` (`Q11-07`, `Q11-08`):** Immutable Phase 04 JSONs retain legacy `"unbiased"` in `"selection_rule"` (`results/ensemble_weights.json:15`, `results/ensemble_weights_smoke.json:12`), byte-preserved under `DEC-P09-05` Option A with formal erratum in `DECISIONS.md` (`DEC-024`). `reports/presentation.pptx` `docProps/core.xml` has blank `dc:creator` and default `python-pptx` template `cp:lastModifiedBy = Steve Canny`.
- **`INFO-09` (`Q11-01`):** `README.md:214-222` documents the CLI deviations using prose labels `DEC-P09-04 Option A` and `DEC-P09-06 Option A` rather than compact codes `DEC-P09-04A` / `DEC-P09-06A`.
- **`INFO-10` (`Q11-02`):** `results/historical/*` (`4/4`) are mode `0o444` on disk in staging; Git records standard `100644` tree entries because Git does not persist non-writable permission bits across fresh clones.

---

## 5. Evidence Artifact Index (`<STAGING_BASE>/evidence/`)

1. `q11_results.json` — Structured strict-JSON (`allow_nan=False`) verdict matrix covering Run 1 (`99ba7e85`) and Run 2 (`2469290d`, `11/11 PASS`).
2. `q11_pytest_full.txt` — Full Run 1 `pytest -v --durations=10` stdout, stderr, runtime, exit code, and peak RSS (`130 passed`).
3. `q11_full_submission_validation_report.json` — Standalone Run 1 streaming validation JSON emitted by `scripts.predict --profile full --validate-only --write-validation-report ...` (`41,697,600` rows, `PASS`).
4. `q11_publication_history_audit.json` — Commit-by-commit and blob-level audit across all `5` commits `6c91f1f8..2469290d`.
5. `q11_orig_preservation_diff.json` — Complete Run 1 before/after preservation diff + Run 2 live head/status/mtime/lock re-check for `<ORIG_ROOT>`.
6. `q11_model_prep_compat.json` — Read-only Run 1 compatibility, freeze/transient-key audit, and reload parity report for `11` models and `4` preprocessors.
7. `p11_final_qualification_public.md` — This publication-safe qualification report.
