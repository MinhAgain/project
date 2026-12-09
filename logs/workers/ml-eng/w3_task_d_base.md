# W3-TASK-D-BASE — Full 20.2M Base Model CV Comparison (`D00–D03`)

- **Task ID:** `W3-TASK-D-BASE` | **Role:** `ml-eng` | **Gate:** `G4` (Part 1 — base models prior to `W3-TASK-D-TUNE`) | **Resource class:** `HEAVY` (`logs/.heavy_job.lock` acquired & released; exclusive slot **FREE**).
- **Thread policy:** `OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS=6`, `MPLBACKEND=Agg`, sequential per-meter/fold, zero nested parallelism.
- **Selected Task C feature anchor:** `results/selected_features.json` → **`C07`** (`52` cols: `[C01, C02, C03, C04]`, `use_operating_schedule=False`, `use_target_stats=False`, `categorical_cols=['building_id', 'site_id', 'primary_use_code']`, `B05` cleaning removing `2.1467%` = `433,987` rows/yr, **no Hampel** per `DEC-013`).
- **Code changes logged explicitly:** `src/*` **0 edits** (`src/models.py` and `src/features.py` hashes intact). Only `scripts/task_D.py` (`+91/-6` lines) was updated to:
  1. Store Optuna SQLite DBs at `data/cache/<profile>/optuna/` (matching `#50` allowlist).
  2. Expose optional CLI override flags (`--lgbm-n-estimators`, `--ridge-alpha`, `--cb-iterations`, `--cb-lr`, `--cb-depth`, `--cb-border-count`, `--cb-max-ctr-complexity`) while preserving YAML defaults when omitted, and log explicit `LGBMModel`/`CatBoostModel` defaults into `per_meter_params` & manifests.

## 1. Smoke E2E Verification (`--profile smoke --trials 2 --threads 6 --lock`)

Executed `D00,D01,D02,D03,D04,D05` end-to-end on deterministic 32-building smoke cache (`608,203` rows, smoke `selected_features_smoke.json` `C07` = `19` cols): **exit `0`**, peak RSS **`1.0090 GiB`**, `results/ablation_D.csv` untouched during smoke, lock released cleanly.

| `exp_id` | Protocol | Masked RMSLE | All-Rows RMSLE | Δ vs `D00` | Decision | Runtime (s) | Peak RSS (GiB) |
|---|---|---:|---:|---:|---|---:|---:|
| `D00` | `reference_cv` | `0.965201` | `1.436752` | `+0.000000` | `baseline` | `7.2` | `0.6408` |
| `D01` | `selection_cv` | `0.886074` | `1.389825` | `-0.079126` | `accept` | `5.5` | `0.6741` |
| `D02` | `selection_cv` | `1.045851` | `1.438981` | `+0.080650` | `reject` | `5.5` | `0.8227` |
| `D03` | `reference_cv` | `1.063240` | `1.529369` | `+0.098039` | `reject` | `4.8` | `1.0090` |
| `D04` | `selection_cv` | `1.069452` | `1.504054` | `+0.104251` | `reject` | `8.5` | `1.0090` |
| `D05` | `selection_cv` | `0.997676` | `1.378716` | `+0.032475` | `reject` | `6.7` | `1.0090` |

- Smoke `D00` (`0.965201`) matched `feature-eng` smoke `C07` (`0.965201`) exactly.
- Verified `30` files in `data/cache/smoke/oof/` (`6 × [4 .npy + 1 _best_iterations.json]`), `8` Optuna SQLite DBs in `data/cache/smoke/optuna/{lgbm,catboost}_m{0..3}.db`, `results/ablation_D_smoke.csv`, `results/ablation_D_details_smoke.csv`, and `results/best_params_smoke.json` (`22K`).

## 2. CatBoost CPU Speed Probe (`M0` fold 0, read-only)

- **Slice:** Full `M0` fold 0 (`tr = 8,747,613`, `va = 3,071,651`, `52` cols, `cat_features = ['building_id', 'site_id', 'primary_use_code']`).
- **Config:** `thread_count=6, depth=6, learning_rate=0.08, border_count=128, max_ctr_complexity=1, l2_leaf_reg=5.0, random_strength=1.0, bagging_temperature=0.5, allow_writing_files=False`.
- **Measurements:**
  - Data prep + `FeatureBuilder`: `12.5s` (`RSS = 2.34 GiB`).
  - `50` iterations: **`44.50s`** (`0.890s/iter` incl. setup), `rmsle = 0.756309`, peak RSS **`3.60 GiB`**.
  - `100` iterations: **`84.24s`** (`0.842s/iter` incl. setup), `rmsle = 0.716762`, peak RSS **`3.79 GiB`**.
  - Pure incremental tree speed on `M0`: `(84.24 - 44.50) / 50 =` **`0.795 s/iter`** (`~4.76s` setup).
- **Selected full `D02` budget:** `iterations=400, learning_rate=0.10, depth=6, border_count=128, max_ctr_complexity=1, early_stopping_rounds=50` (projected `~32–36 min` across `4m × 4f`; actual **`31.78 min`**).

## 3. Full 20,216,100-Row 4-Fold CV Results (`19,867,540` masked rows)

### 3.1 `D00` vs `C07` Anchor Parity
Exact **`0.0`** bit-for-bit diff between `artifacts/manifests/C07_full.json` and `artifacts/manifests/D00_full.json`:
- `rmsle_masked`: `0.837973063965` (`|diff| = 0.0`)
- `rmsle_all_rows`: `1.083597937122` (`|diff| = 0.0`)
- `M0`: `0.499046514657`, `M1`: `1.087972444878`, `M2`: `1.190158703119`, `M3`: `1.333136696065` (all `|diff| = 0.000e+00`)
- `F0`: `0.839872003233`, `F1`: `0.894869616416`, `F2`: `0.826639556660`, `F3`: `0.789120691303` (all `|diff| = 0.000e+00`)

### 3.2 Overall & Per-Meter Table (`D00–D03`, total runtime `95.27 min`)

| `exp_id` | Model & Key Config | Protocol Tag | Masked RMSLE | All-Rows RMSLE | Δ vs `D00` | `M0` | `M1` | `M2` | `M3` | ≤0 | `sig_0005` | Decision | Runtime | Peak RSS |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|---:|---:|
| **`D00`** | `BasicModel` (`n_estimators=300`, no ES) | `reference_cv` | `0.837973` | `1.083598` | `+0.000000` | `0.499047` | `1.087972` | `1.190159` | `1.333137` | 4/4 | `False` | `baseline` | `9.45m` (`566.9s`) | `5.5437 GiB` |
| **`D01`** | `LGBMModel` (`n_estimators=2000, lr=0.05, leaves=63, es=50`) | `selection_cv` | **`0.811162`** | **`1.061330`** | **`-0.026811`** | **`0.485590`** | **`1.047796`** | **`1.147399`** | **`1.305060`** | **4/4** | `True` | **`accept`** | `27.78m` (`1666.8s`) | `5.5437 GiB` |
| **`D02`** | `CatBoostModel` (`iters=400, lr=0.10, depth=6, bc=128, ctr=1, es=50`) | `selection_cv` | `0.976574` | `1.190550` | `+0.138601` | `0.641102` | `1.285828` | `1.327316` | `1.391220` | 0/4 | `True` | `reject` | `31.78m` (`1906.7s`) | `6.1722 GiB` |
| **`D03`** | `RidgeModel` (`alpha=10.0, lsqr, sparse csr float32`, no Hampel) | `reference_cv` | `1.087084` | `1.284187` | `+0.249111` | `0.635589` | `1.455417` | `1.561420` | `1.611762` | 0/4 | `True` | `reject` | `26.26m` (`1575.8s`) | `6.2427 GiB` |

*Note:* Every single experiment stayed strictly **below the `6.5 GiB` soft RSS ceiling** (max `6.2427 GiB` on `D03`). `D01` and `D02` are explicitly tagged `selection_cv` (optimistic bias from outer-validation early stopping per `DEC-006`).

### 3.3 Per-Fold Masked RMSLE (`F0–F3`)

| `exp_id` | `F0` `{1,5,9}` | `F1` `{2,6,10}` | `F2` `{3,7,11}` | `F3` `{4,8,12}` |
|---|---:|---:|---:|---:|
| `D00` | `0.839872` | `0.894870` | `0.826640` | `0.789121` |
| `D01` | `0.815271` | `0.862639` | `0.797956` | `0.767652` |
| `D02` | `0.966190` | `1.037311` | `0.967902` | `0.934159` |
| `D03` | `1.067846` | `1.138326` | `1.085117` | `1.057129` |

### 3.4 Early-Stopping `best_iteration` Summary (1-based tree count)

| `exp_id` | `M0` `[F0,F1,F2,F3]` (mean) | `M1` `[F0,F1,F2,F3]` (mean) | `M2` `[F0,F1,F2,F3]` (mean) | `M3` `[F0,F1,F2,F3]` (mean) |
|---|---|---|---|---|
| `D00` | `[300, 300, 300, 300]` (`300.0`) | `[300, 300, 300, 300]` (`300.0`) | `[300, 300, 300, 300]` (`300.0`) | `[300, 300, 300, 300]` (`300.0`) |
| `D01` | `[1020, 946, 1158, 848]` (`993.0`) | `[628, 2000, 2000, 2000]` (`1657.0`) | `[1999, 1354, 2000, 1236]` (`1647.25`) | `[822, 1710, 1244, 548]` (`1081.0`) |
| `D02` | `[400, 400, 400, 400]` (`400.0`) | `[400, 400, 400, 400]` (`400.0`) | `[399, 400, 400, 400]` (`399.75`) | `[391, 400, 400, 399]` (`397.5`) |
| `D03` | `None` (linear) | `None` (linear) | `None` (linear) | `None` (linear) |

## 4. Scientific Findings & Recommendations for `W3-TASK-D-TUNE`

1. **`D01` (`LGBMModel`) delivers a massive `-0.026811` gain over `D00` (4/4 meters):**
   - `M0`: `-0.013457` (`0.499047 → 0.485590`), `M1`: `-0.040176` (`1.087972 → 1.047796`), `M2`: `-0.042760` (`1.190159 → 1.147399` — resolving the small `+0.004253` `C07 vs C02` dip under fixed 300 trees!), `M3`: `-0.028077` (`1.333137 → 1.305060`).
   - **Ceiling hit:** `M1` saturated `2000` trees on 3/4 folds (`2000, 2000, 2000`) and `M2` on 2/4 folds (`1999, 2000`).
2. **`D02` (`CatBoostModel`) vs `D03` (`RidgeModel`):**
   - Overall `D02` (`0.976574`) beats linear `D03` (`1.087084`) by `-0.110510` (driven by huge non-linear HVAC gains on `M1 -0.170`, `M2 -0.234`, `M3 -0.221`).
   - On `M0` (electricity), sparse `RidgeModel` (`0.635589`) slightly edged `D02` (`0.641102`) because exact 1,449 one-hot `building_id` intercepts immediately capture stable electricity baselines, whereas `D02` was constrained to `400` symmetric depth-6 trees with univariate `max_ctr_complexity=1` (hitting `400/400` on all 4 `M0`/`M1` folds).
3. **Recommended tuning strategy (`standard` screening → `full` 4-fold CV confirmation):**
   - **`D04` (Optuna `LGBMModel`, `standard` 12–16 trials/meter → `full` confirm w/ `n_estimators=2500–3000`):** search `num_leaves ∈ [63, 255]`, `max_depth ∈ [-1, 8, 10, 12, 14]`, `min_child_samples ∈ [20, 200]`, `learning_rate ∈ [0.03, 0.10]`, `subsample ∈ [0.6, 1.0]`, `colsample_bytree ∈ [0.5, 0.95]`, `reg_alpha ∈ [1e-3, 10]`, `reg_lambda ∈ [1e-2, 20]` (optionally `cat_smooth` / `cat_l2` for high-card `building_id`). Expected strong win especially on `M1`/`M2` and larger capacity `M0`.
   - **`D05` (Optuna `CatBoostModel`, `standard` 6–10 trials/meter → `full` confirm):** unlock `depth ∈ {7, 8}`, `learning_rate ∈ [0.06, 0.16]`, `l2_leaf_reg ∈ [1.0, 15.0]`, `rsm=0.8` (20% faster CPU level sampling), `border_count=128`, and test `max_ctr_complexity=2` (for `building_id × site_id/primary_use` interactions) with `iterations` scaled per meter (`~600–800` on `M0`, `~1000–1500` on `M1–M3`) so full confirmation stays ~45–60 min while delivering much stronger CatBoost diversity for `D06` ensembling.

## 5. Artifact & Integrity Verification

- **OOF `.npy` arrays:** **16/16** verified (`D0{0,1,2,3}_m{0,1,2,3}_oof.npy`, exact lengths `M0=12,060,910 | M1=4,182,440 | M2=2,708,713 | M3=1,264,037`, `float64`, `0` NaN/inf, all `>= 0.0`) + 4 `*_best_iterations.json` files under `data/cache/full/oof/`.
- **Contract CSV:** `results/ablation_D.csv` (exact 7-col header, 4 rows `D00..D03`) + `results/ablation_D_details.csv` + `results/best_params.json`.
- **Manifests (§11):** `artifacts/manifests/D0{0,1,2,3}_full.json` — **4/4 PASS** (29/29 required keys, `status="PASS"`, `profile="full"`, `selection_cv` tagged on `D01`/`D02`).
- **Disk usage (`data/cache/`):** **`3.6378 GiB`** (`3,906,094,860 B`) `<= 25.0 GiB` **PASS** (`full: 3.4528 GiB`, `smoke: 0.1475 GiB`, `standard: 0.0375 GiB`).
- **Protected paths:** `results/historical/*` **4/4** intact `0o444`; `logs/.heavy_job.lock` absent.
- *Minor info note:* Smoke details file is named `results/ablation_D_details_smoke.csv` (from `scoped_result_path`); canonical full filename `results/ablation_D_details.csv` matches contract/conventions exactly.
