# W3-TASK-D-TUNE — Bounded Optuna Screening (`standard`) & Full 20.2M Confirmation (`D04`, `D05`)

- **Task ID:** `W3-TASK-D-TUNE` | **Role:** `ml-eng` | **Gate:** `G5 prep` | **Resource class:** `HEAVY` (`logs/.heavy_job.lock` acquired & released; exclusive slot **FREE**).
- **Thread & parallelism policy:** `OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS=6`, `MPLBACKEND=Agg`, sequential Optuna (`n_jobs=1`), sequential per-meter/fold, **zero nested parallelism**.
- **Feature schema:** Confirmed `results/selected_features.json` → **`C07`** (`52` cols: `[C01, C02, C03, C04]`, `use_operating_schedule=False`, `use_target_stats=False`, `categorical_cols=['building_id', 'site_id', 'primary_use_code']`) used identically on BOTH `standard` screening (`5,475,543` rows, 297 buildings, 16 sites) and `full` confirmation (`20,216,100` rows, 1,449 buildings, 16 sites).
- **Code diff (logged explicitly):** `src/*.py` **0 edits** (all `G1/G2/G3/G4/G9` hashes intact). Only `scripts/task_D.py` (`+275/-32` lines vs prior commit `dc317a6`):
  - Updated `_suggest_lgbm_params` and `_suggest_catboost_params` to the `#55` search spaces (`rsm`, `border_count=128`, `max_ctr_complexity` packed cleanly into `CatBoostModel(..., extra_params=...)`; `ctr=1` locked on `M0`, `[1, 2]` on `M1–M3`).
  - Added deterministic seeded Trial 0 via `study.enqueue_trial` when starting a fresh study (`D01` baseline for LGBM; `depth=7, lr=0.10, rsm=0.80, ctr=1` for CatBoost).
  - Exported combined trial summaries to `artifacts/manifests/optuna_{lgbm,catboost}_<profile>_trials.json` alongside per-meter `optuna_{lgbm,catboost}_m{m}_<profile>.json`.
  - Added optional CLI args `--tune-max-iters`, `--tune-es-rounds`, `--timeout-by-meter`, and `--eval-iters` (supporting per-meter ceilings like `0:500,1:700,2:800,3:800`).

---

## 1. Optuna Screening on `standard` (`5,475,543` rows, 4-fold month CV, `52` cols)

### 1.1 `D04` — LightGBM Optuna Screening (`n_estimators=1000, es=40`, target `8` trials/m, timeouts `10/8/7/6 min`)
- **Persistent SQLite DBs:** `data/cache/standard/optuna/lgbm_m{0,1,2,3}.db`
- **Combined trial log:** `artifacts/manifests/optuna_lgbm_standard_trials.json`
- **Aggregate trial counts:** **`19` total (`16` COMPLETE, `3` PRUNED, `0` FAIL)** — bounded by per-meter wall-clock timeouts; peak RSS **`2.92 GiB`**. Total screening wall time: `37.80 min` (`2,268.2s`).

| Meter | Timeout | Total / Complete / Pruned / Fail | Runtime (s) | Seeded `t0` (`D01`) | Best Trial & Score | Δ vs `t0` | Winning Hyperparameters |
|---|---:|---|---:|---:|---:|---:|---|
| `M0` | `10m` | `6 / 4 / 2 / 0` | `680.6` | `0.479571` | `t2`: **`0.472900`** | `-0.006671` | `lr=0.0777, leaves=223, depth=16, mcs=110, sub=0.80, col=0.65, α=3.059, λ=0.201` |
| `M1` | `8m` | `3 / 3 / 0 / 0` | `636.4` | `1.019493` | `t1`: **`1.006327`** | `-0.013166` | `lr=0.0336, leaves=175, depth=16, mcs=130, sub=0.85, col=0.55, α=3.669, λ=0.724` |
| `M2` | `7m` | `5 / 5 / 0 / 0` | `548.2` | `1.098136` | `t4`: **`1.079100`** | `-0.019036` | `lr=0.0469, leaves=223, depth=-1, mcs=30, sub=0.90, col=0.55, α=4.413, λ=3.802` |
| `M3` | `6m` | `5 / 4 / 1 / 0` | `403.0` | `1.184257` | `t2`: **`1.179056`** | `-0.005201` | `lr=0.0568, leaves=255, depth=16, mcs=130, sub=0.80, col=0.65, α=2.548, λ=0.176` |

*Pattern:* Across all 4 meters, Optuna beat `D01` by preferring **higher tree capacity (`num_leaves=175–255`)**, **stronger column subsampling (`colsample_bytree=0.55–0.65`)**, and **stronger L1 regularization (`reg_alpha=2.55–4.41`)**.

### 1.2 `D05` — CatBoost Optuna Screening (`iterations=450, es=35`, target `5` trials/m, timeouts `7/7/6/5 min`)
- **Persistent SQLite DBs:** `data/cache/standard/optuna/catboost_m{0,1,2,3}.db`
- **Combined trial log:** `artifacts/manifests/optuna_catboost_standard_trials.json`
- **Aggregate trial counts:** **`12` total (`12` COMPLETE, `0` PRUNED, `0` FAIL)** — bounded by per-meter wall-clock timeouts; peak RSS **`3.90 GiB`**. Total screening wall time: `31.52 min` (`1,891.2s`).

| Meter | Timeout | Total / Complete / Pruned / Fail | Runtime (s) | Seeded `t0` | Best Trial & Score | Δ vs `t0` | Winning Hyperparameters (`border_count=128`) |
|---|---:|---|---:|---:|---:|---:|---|
| `M0` | `7m` | `2 / 2 / 0 / 0` | `568.8` | `0.496861` | `t1`: **`0.486117`** | `-0.010744` | `depth=8, lr=0.1343, rsm=0.75, ctr=1, l2=5.059, rs=0.305, bt=0.187` |
| `M1` | `7m` | `3 / 3 / 0 / 0` | `488.4` | `1.110422` | `t0`: **`1.110422`** | `+0.000000` | `depth=7, lr=0.1000, rsm=0.80, ctr=1, l2=5.000, rs=1.000, bt=0.500` |
| `M2` | `6m` | `3 / 3 / 0 / 0` | `469.3` | `1.153081` | `t0`: **`1.153081`** | `+0.000000` | `depth=7, lr=0.1000, rsm=0.80, ctr=1, l2=5.000, rs=1.000, bt=0.500` |
| `M3` | `5m` | `4 / 4 / 0 / 0` | `364.7` | `1.209850` | `t2`: **`1.203792`** | `-0.006058` | `depth=8, lr=0.1041, rsm=0.70, ctr=2, l2=3.574, rs=1.067, bt=0.339` |

*Transparent `D05` full-CV iteration budget (`--eval-iters 0:500,1:700,2:800,3:800`):* Scaled from `standard` `t1` (`M0 depth=8`: `0.211s/tree × 4.76 ≈ 1.00s/tree` on full `M0`, vs `0.305/0.182/0.170s/tree` on `M1/M2/M3`) to keep full confirmation near ~1h instead of >2h, while still giving **3.5–8× larger tree capacity** than `D02` (`depth=6, 400` trees, `ctr=1`).

---

## 2. Full `20,216,100`-Row 4-Fold CV Table (`D00–D05`, `19,867,540` masked rows)

| `exp_id` | Protocol Tag | Masked RMSLE | All-Rows RMSLE | Δ vs `D00` | `M0` | `M1` | `M2` | `M3` | ≤0 vs `D00` | Decision | Runtime | Peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `D00` | `reference_cv` | `0.837973` | `1.083598` | `+0.000000` | `0.499047` | `1.087972` | `1.190159` | `1.333137` | 4/4 | `baseline` | `9.45m` | `5.5437 GiB` |
| `D01` | `selection_cv` | `0.811162` | **`1.061330`** | `-0.026811` | **`0.485590`** | `1.047796` | `1.147399` | `1.305060` | 4/4 | `accept` | `27.78m` | `5.5437 GiB` |
| `D02` | `selection_cv` | `0.976574` | `1.190550` | `+0.138601` | `0.641102` | `1.285828` | `1.327316` | `1.391220` | 0/4 | `reject` | `31.78m` | `6.1722 GiB` |
| `D03` | `reference_cv` | `1.087084` | `1.284187` | `+0.249111` | `0.635589` | `1.455417` | `1.561420` | `1.611762` | 0/4 | `reject` | `26.26m` | `6.2427 GiB` |
| **`D04`** | `selection_cv` | **`0.808523`** | `1.061857` | **`-0.029450`** | `0.496349` | **`1.035293`** | **`1.135561`** | **`1.296996`** | **4/4** | **`accept`** | `48.67m` (`2920.5s`) | `4.7883 GiB` |
| **`D05`** | `selection_cv` | `0.897060` | `1.125447` | `+0.059087` | `0.559908` | `1.194928` | `1.233622` | `1.325798` | 1/4 | `reject` | `61.21m` (`3672.6s`) | `5.2041 GiB` |

*Every single full run `D00–D05` stayed strictly under the `6.5 GiB` soft RSS ceiling!*

### 2.1 Key Pairwise Tuning Deltas
- **`D04 − D01` (Tuned vs Default LightGBM):** masked **`-0.002639`** (`all_rows +0.000527`), **`3/4` meters improved** (`M0 +0.010759`, `M1 -0.012504`, `M2 -0.011837`, `M3 -0.008064`) → satisfies strict `DEC-004` vs **both** `D00` and `D01`!
- **`D05 − D02` (Tuned vs Default CatBoost):** masked **`-0.079515`** (`all_rows -0.065103`), **`4/4` meters improved** (`M0 -0.081193`, `M1 -0.090900`, `M2 -0.093694`, `M3 -0.065422`).
- **`D05 − D03` (Tuned CatBoost vs Ridge):** masked **`-0.190024`**, **`4/4` meters improved** (`M0 -0.075681`, `M1 -0.260489`, `M2 -0.327798`, `M3 -0.285963`). Note `D05` also beats `D00` (`BasicModel`) on **`M3`** (`1.325798` vs `1.333137`, `-0.007339`).

### 2.2 Per-Fold Masked RMSLE & `best_iteration` (`D04`, `D05`)
- **`D04` folds:** `F0=0.818305 | F1=0.859827 | F2=0.791522 | F3=0.763018`
  - `M0`: `[36, 175, 491, 647]` (`mean=337.25`, ceiling `3000`)
  - `M1`: `[1598, 3000, 3000, 3000]` (`mean=2649.5`, ceiling `3000`)
  - `M2`: `[1612, 2336, 2696, 1496]` (`mean=2035.0`, ceiling `3000`)
  - `M3`: `[319, 762, 599, 322]` (`mean=500.5`, ceiling `3000`)
- **`D05` folds:** `F0=0.891376 | F1=0.954164 | F2=0.887586 | F3=0.854243`
  - `M0`: `[496, 499, 494, 500]` (`mean=497.25`, ceiling `500`)
  - `M1`: `[700, 700, 700, 700]` (`mean=700.0`, ceiling `700`)
  - `M2`: `[800, 800, 800, 800]` (`mean=800.0`, ceiling `800`)
  - `M3`: `[247, 800, 785, 785]` (`mean=654.25`, ceiling `800`)

### 2.3 Key Diagnostic Catch on `D04` `M0` (`F0` / `F1` Early Stopping)
With verbatim contract validation (`X_val` passed unmasked to `model.fit`), `M0` outer validation folds `F0` (`Jan, May, Sep` — includes Jan 1–31 + May 1–20 Site 0 zero-error window) and `F1` (`Feb, Jun, Oct` — includes Feb Site 0 zeros) contain large fractions of known invalid Site 0 zeros. Because `D04`'s aggressive `M0` config (`lr=0.0777, num_leaves=223`) converges quickly on clean buildings, unmasked validation RMSE turned upward early, stopping `F0` at **36 trees** (`0.5236` vs `D01` `0.4819` @ `1020` trees) and `F1` at **175 trees** (`0.5399` vs `D01` `0.5327` @ `946` trees). On lower-error folds `F2` (`491` trees: `0.4934 vs 0.4981`) and `F3` (`647` trees: `0.4218 vs 0.4252`), `D04` outperformed `D01`. This makes `D01` + `D04` + `D05` per-meter selection/blending in `D06` (`scripts/evaluate.py`) especially effective (combining `D01`'s stronger `M0` `0.485590` with `D04`'s stronger `M1–M3`!).

---

## 3. Integrity & Disk Verification

- **OOF `.npy` arrays:** **24/24** verified (`D0{0..5}_m{0..3}_oof.npy`, exact shapes `12,060,910 / 4,182,440 / 2,708,713 / 1,264,037`, `float64`, `0` NaN/inf, all `>= 0.0`).
- **Contract CSV:** `results/ablation_D.csv` exact 7-col header, 6 rows `D00..D05` (`D00..D03` intact) + `results/ablation_D_details.csv` + `results/best_params.json` + `results/best_params_standard.json`.
- **Manifests (§11):** `artifacts/manifests/D0{0..5}_full.json` **6/6 PASS** (`29/29` required keys, `status="PASS"`, `profile="full"`, `selection_cv` tagged on `D01,D02,D04,D05`).
- **Optuna artifacts:** `data/cache/standard/optuna/{lgbm,catboost}_m{0..3}.db` (8 DBs), `artifacts/manifests/optuna_{lgbm,catboost}_m{0..3}_standard.json` (8 files), `artifacts/manifests/optuna_{lgbm,catboost}_standard_trials.json` (2 combined summaries).
- **Disk usage (`data/cache/`):** **`4.2413 GiB`** (`4,554,013,637 B`) `<= 25.0 GiB` **PASS** (`full: 4.0554 GiB`, `smoke: 0.1475 GiB`, `standard: 0.0384 GiB`).
- **Protected paths & lock:** `results/historical/*` **4/4** `mode=0o444` untouched; `src/*.py` **0 diff**; `logs/.heavy_job.lock` absent (released).
