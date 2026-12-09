# Independent Gate G4 Sign-Off Audit (`W3-QA-SIGN-G4`)

- **Task ID:** `W3-QA-SIGN-G4` | **Role:** `qa-verifier` (independent from `ml-eng`)
- **Prior code verification:** `G4-models-code: PASS` (`#27`, `logs/workers/qa-verifier/w1_g0_ab_models_audit.md` — `tests/test_models.py` `14/14 passed`, `0 failed`, `0 skipped`, exit `0`).
- **Source submission:** `W3-TASK-D-BASE` (`#53`, commit `dc317a6`, `logs/workers/ml-eng/w3_task_d_base.md`).
- **Mode:** Read-only verification (`LIGHT`, `OMP_NUM_THREADS=1`, streaming 1 meter at a time; verifier peak RSS `1.1946 GiB`; zero edits to `results/`, `artifacts/`, `src/`, `scripts/`, or `tests/`).

---

## 1. Official Independent Recommendation

- **Gate `G4` (All 3 required model families — LightGBM, CatBoost, Ridge — tested & evaluated on full `20,216,100`-row 4-fold CV `D00–D03`): `PASS`**
- **Blocking defects:** **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM / 0 LOW`).

---

## 2. Check-by-Check Verification Evidence

### 2.1. Exact 7-Column Contract CSV & Details Precision Parity
- `results/ablation_D.csv`: **PASS** — exact `PROJECT_CONTRACT.md` §4 header (`exp_id,description,rmsle,rmsle_all_rows,delta_vs_base,decision,runtime_min`), finite values, rows `D00..D03` present, zero smoke leakage.
- `results/ablation_D_details.csv` (4 rows × 33 cols): **PASS** — all `profile == "full"`, exact full-`float64` parity vs manifests (`diff <= 1e-12`), and exact rounded parity vs `ablation_D.csv` (`abs(main - round(det, 6)) <= 1e-12` for `rmsle`/`rmsle_all_rows`/`delta_vs_base`, `round(det, 4)` for `runtime_min`).
  - *`INFO` note:* Unlike `ablation_{A,B,C}_details.csv` (which store 6-decimal rounded values), `ablation_D_details.csv` retains full `float64` precision (max raw rounding delta vs 6-dec `ablation_D.csv` is `4.409e-7` on `D02.rmsle`: `0.976574` vs `0.976574440870`). Exact 0 rounding discrepancy.

### 2.2. Verified Full 4-Fold CV Table (`D00–D03`, `52`-col `C07`, `19,867,540` masked rows)

| `exp_id` | Model Family | `protocol_tag` | `rmsle` (6-dec / full) | `all_rows` | `Δ vs D00` | `DEC-004` Recompute | Pooled Err | Runtime (m) | Peak RAM (GiB) |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| `D00` | `BasicModel` (300 trees) | `reference_cv` | `0.837973` (`0.837973063965`) | `1.083598` | `0.000000` | `baseline` | `0.00e+00` | `9.4486` | `5.5437` |
| **`D01`** | `LGBMModel` (ES 50) | `selection_cv` | **`0.811162`** (`0.811162138728`) | `1.061330` | **`-0.026811`** | **`accept` (`4/4`)** | `2.22e-16` | `27.7797` | `5.5437` |
| `D02` | `CatBoostModel` (ES 50, CPU 400) | `selection_cv` | `0.976574` (`0.976574440870`) | `1.190550` | `+0.138601` | `reject` (`0/4`) | `1.11e-16` | `31.7784` | `6.1722` |
| `D03` | `RidgeModel` (sparse CSR, no Hampel) | `reference_cv` | `1.087084` (`1.087084195587`) | `1.284187` | `+0.249111` | `reject` (`0/4`) | `0.00e+00` | `26.2628` | `6.2427` |

- **Honest protocol labeling (`DEC-006`):** **PASS** — `D01` & `D02` (outer-validation early stopping) are explicitly tagged `selection_cv` in both `ablation_D_details.csv` and `D0{1,2}_full.json`; `D00` & `D03` (no early stopping) are tagged `reference_cv`.
- **Peak RAM:** All 4 experiments stayed below the **`6.5 GiB` soft RSS cap** (`5.5437–6.2427 GiB`).

### 2.3. `D00` vs `C07` Exact Parity
Compared `artifacts/manifests/D00_full.json` vs `artifacts/manifests/C07_full.json` across all 11 scalar fields (`rmsle_masked`, `rmsle_all_rows`, `pooled_oof_rmsle`, `meter0..3`, `fold0..3`):
- **All 11 / 11 fields: `diff = 0.000e+00` (bit-exact match)** (`0.837973063965` masked, `1.083597937122` all-rows).

### 2.4. All 16 OOF `.npy` Files & Direct `D01` RMSLE Recomputation
- **16 / 16 OOF `.npy` files (`data/cache/full/oof/D0{0,1,2,3}_m{0,1,2,3}_oof.npy`):** **PASS** (memory-mapped chunk validation in 2M slices):
  - Exact shapes matching raw meter counts: `M0=12,060,910 | M1=4,182,440 | M2=2,708,713 | M3=1,264,037` (total `20,216,100` rows per experiment).
  - Exact `dtype=float64`, **0 `NaN`**, **0 `inf`**, all values **`>= 0.0`**.
- **Direct streaming RMSLE recomputation for `D01` from saved `.npy` + `train_base_a09_m{0..3}.parquet` + `common.eval_mask`:**
  - `m0`: `0.485590332687` (`diff_manifest = 0.000e+00`, `diff_details = 0.000e+00`)
  - `m1`: `1.047796388458` (`diff_manifest = 4.441e-16`, `diff_details = 4.441e-16`)
  - `m2`: `1.147398731135` (`diff_manifest = 2.220e-16`, `diff_details = 2.220e-16`)
  - `m3`: `1.305059918840` (`diff_manifest = 2.220e-16`, `diff_details = 2.220e-16`)
  - **Pooled masked (`n = 19,867,540`):** `0.811162138728` (`diff_details = 3.331e-16`, `diff_manifest = 3.331e-16`)
  - **Pooled all-rows (`n = 20,216,100`):** `1.061329973068` (`diff_details = 2.220e-16`, `diff_manifest = 2.220e-16`)

### 2.5. Manifests, Source Integrity, `scripts/task_D.py` Diff & Cache Disk Usage
- `artifacts/manifests/D0{0..3}_full.json`: **4 / 4 PASS** — valid strict JSON (0 `NaN`/`Infinity`), all 29 §11 keys present, `status == "PASS"`, `profile == "full"`, `meters == [0,1,2,3]`, all per-meter/per-fold scores finite `> 0` (no missing metrics encoded as `0`), pooled algebraic errors `<= 2.22e-16`.
- **`src/*.py` integrity:** **PASS** — `git diff --stat a1c1aac HEAD -- src/` empty and `git status --short src/` empty (zero edits to any module in `src/` since `a1c1aac` / `dc317a6`; `G3` `src/features.py` and `G4` `src/models.py` hashes intact).
- **`scripts/task_D.py` diff review (`git show dc317a6 -- scripts/task_D.py`, `+91/-6`L):** **CLEAN / PASS** — relocates Optuna SQLite directory under profile `cache_dir/optuna` (`L511`), exposes optional CLI overrides (`--lgbm-n-estimators`, `--ridge-alpha`, `--cb-{iterations,lr,depth,border-count,max-ctr-complexity}`), explicitly lists `D01` LightGBM & `D02` CatBoost default regularization params (`allow_writing_files=False`). No leakage, no metric/mask changes, no Hampel added to `D03`.
- `results/historical/*`: **4 / 4 PASS** (`mode=0o444`, byte-identical to `task_{A,B}/`).
- `data/cache/` disk usage: **`3.6378 GiB` (`3,906,094,860 B`) `<= 25.0 GiB` PASS** (`full`: `3.4528 GiB`, `smoke`: `0.1475 GiB`, `standard`: `0.0375 GiB`).
