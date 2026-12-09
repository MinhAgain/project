# W4-INTEGRATED-EVAL — Integrated Evaluation Summary (`ml-eng`)

- **Task ID:** `W4-INTEGRATED-EVAL` (Board `#61`) | **Gates:** `G5` & `G6` | **Status:** `REVIEW_READY` (`TOTAL_ERRORS=0`)
- **Date (UTC):** `2026-12-09` (`00:02:59Z` – `03:55:20Z`)
- **Profile:** `full` (`20,216,100` rows total; `19,867,540` masked kept; `348,560` Site 0 M0 `<2016-05-21` excluded)
- **Hardware & Policy:** Apple M1 Pro (`8P+2E`, `16.0 GiB` unified RAM), `threads=6`, sequential per `(meter, fold)`, zero nested parallelism, `logs/.heavy_job.lock` acquired & released (`FREE`)
- **Total Active Wall Runtime:** **`231.18 min` (`3h 51m 11s`)** (`Step 1`: `0.43m`, `Step 2`: `19.67m`, `Step 3`: `211.08m`)
- **Max Peak RSS:** **`5.3788 GiB`** (`< 6.5 GiB` soft cap, `< 9.5 GiB` hard cap)
- **Cache Disk Footprint:** **`5.0035 GiB`** (`<= 25.0 GiB` cap; `data/cache/full/checkpoints/evaluate/` = `462.77 MiB`, `32` files × `3` variants)

---

## 1. Code Diff Summary (`scripts/evaluate.py` ONLY)

- `git diff --stat scripts/evaluate.py`: **`+253 / -86` lines** (`py_compile` + `--help` exit `0`).
- `src/*.py`: **0 diff lines** (all frozen contract/pipeline modules untouched).
- `results/historical/*`: **4/4** read-only `0o444` untouched.
- `data/cache/full/oof/D0{0..5}_m{0..3}_oof.npy`: **24/24** untouched.
- Key additions in `scripts/evaluate.py`:
  1. `_prune_simplex_weights(w_dict, threshold)` + `--weight-prune-threshold` CLI flag (`DEC-022`: zero weights `< thr` and renormalize onto unit simplex with `tol=1e-9`).
  2. Stores **both** `raw_unpruned_weights` and `pruned_weights` (`prune_threshold: 0.005`, `decision_ref: "DEC-022"`) in `results/ensemble_weights.json`, applying pruning consistently to per-fold `D06_CF`, mean `D06_CF`, and `D06_SELCV`.
  3. `_build_selected_cv_model_factory(..., use_fixed_cv_iters=...)` returning `(factory, resolved_iters_log)` so `run_diagnostic_temporal` defaults to fixed `round(mean_cv_best_iter)` (`scale=1.0`, `early_stopping_rounds=None` — no peeking at `T10–12` labels; opt-in `--temporal-use-val-es` overrides) and records `resolved_component_iters` + `used_early_stopping_on_val` in both `temporal_eval.json` and `temporal_eval_full.json`.
  4. Checkpoint directory standardized to `data/cache/<profile>/checkpoints/evaluate/<eid>/` and §11 manifest paths to `artifacts/manifests/ablation_pipeline_<eid>_<profile>.json`.
  5. `run_pipeline_ablations` records reused `FINAL` (`D06` OOF) & `NO_D` (`D00` OOF) immediately (`0` retrain), runs `NO_C` → `NO_B` on prepared tables, frees prepared tables, then lazy-loads `raw_mode=True` strictly for `NO_A`.

---

## 2. Step 1 — `DEC-022` Pruned Ensemble `D06` (`thr = 0.005`)

- **Command:** `.venv/bin/python -m scripts.evaluate --profile full --candidates D01,D02,D03,D04,D05 --weight-prune-threshold 0.005 --skip-ablations --skip-temporal --threads 6 --lock`
- **Runtime:** `26s` wall (`D06` blend `11.57s`, later deterministic refresh `11.30s`; error analysis `~13s`) | **Peak RSS:** `2.5592 GiB` (blend)
- **Active Components:** **`11`** (reduced from `18` raw non-zero SLSQP entries, removing `~1e-18` numerical dust and single-fold `~0.004` `D03` noise on `M1/M2`).

### 2.1 Raw (`thr=0.0`) vs Pruned (`thr=0.005`, `DEC-022`) Pooled Summary

| Variant | Protocol Tag | Masked RMSLE | All-Rows RMSLE | Δ vs `D00` | Δ vs `D04` (Best Single) |
|---|---|---:|---:|---:|---:|
| `D00` (BasicModel 300t) | `reference_cv` | `0.837973` | `1.083598` | `0.000000` | `+0.029450` |
| `D01` (LGBM default ES) | `selection_cv` | `0.811162` | `1.061330` | `-0.026811` | `+0.002639` |
| `D02` (CatBoost default ES) | `selection_cv` | `0.976574` | `1.190550` | `+0.138601` | `+0.168051` |
| `D03` (Ridge sparse α=10) | `reference_cv` | `1.087084` | `1.284187` | `+0.249111` | `+0.278561` |
| `D04` (LGBM Optuna ES) | `selection_cv` | `0.808523` | `1.061857` | `-0.029450` | `0.000000` |
| `D05` (CatBoost Optuna ES) | `selection_cv` | `0.897060` | `1.125447` | `+0.059087` | `+0.088537` |
| `D06_EQUAL` (equal 5-way) | `selection_cv_equal_weights` | `0.858975` | `1.098114` | `+0.021002` | `+0.050452` |
| `D06_SELCV` (same-OOF, optimistic) | `selection_cv` | `0.801895` | `1.055072` | `-0.036078` | `-0.006628` |
| `D06_CF` raw (`thr=0.0`, `#59`) | `cross_fitted_blend_over_selection_cv_oof` | `0.802827` | `1.055493` | `-0.035146` | `-0.005696` |
| **`D06` / `D06_CF` pruned (`thr=0.005`)** | `selection_cv_cross_fitted_weights` | **`0.802803`** | **`1.055476`** | **`-0.035170`** (`4/4` accept) | **`-0.005720`** (`4/4`) |

- **`D06` Per-Fold Masked RMSLE:** `F0 = 0.803146`, `F1 = 0.855968`, `F2 = 0.790383`, `F3 = 0.760600`.
- Pruning at `thr = 0.005` slightly **improved** pooled cross-fitted RMSLE by **`-0.000024`** (`0.802827 → 0.802803`) while reducing active fits by `38.9%` (`18 → 11`).

### 2.2 Per-Meter Pruned Active Weights (`selected_weights`, simplex `|sum - 1| <= 1e-9`)

| Meter | Active Fits | Active Weights (`DEC-022`, `thr=0.005`) | Best Single | Raw CF | Pruned CF | Δ vs Best Single | Pruned `sel_cv` |
|---|---:|---|---:|---:|---:|---:|---:|
| `M0` (electricity) | `2` | `D01: 0.644605`, `D04: 0.355395` | `0.485590` (`D01`) | `0.483660` | **`0.483660`** | `-0.001930` | `0.482251` |
| `M1` (chilledwater) | `2` | `D01: 0.240173`, `D04: 0.759827` | `1.035293` (`D04`) | `1.034289` | **`1.034224`** | `-0.001069` | `1.033913` |
| `M2` (steam) | `2` | `D01: 0.303277`, `D04: 0.696723` | `1.135561` (`D04`) | `1.133371` | **`1.133342`** | `-0.002219` | `1.132870` |
| `M3` (hotwater) | `5` | `D01: 0.209345`, `D02: 0.008976`, `D03: 0.011293`, `D04: 0.546799`, `D05: 0.223587` | `1.296996` (`D04`) | `1.292546` | **`1.292546`** | `-0.004450` | `1.290269` |

*(All three distinct model families — LightGBM, CatBoost, and sparse Ridge — are actively retained on `M3`.)*

### 2.3 Streaming Error Analysis Highlights (`D06` pruned, `19,867,540` masked rows, `2,380` series)

- **Excluded Site 0 M0 `<2016-05-21` slice:** `348,560` rows, `rmsle = 5.279875` (expected: `B05` removes the broken zero-outage period during training so `D06` predicts physical consumption rather than `0`).
- **Residual quantiles (`|pred - y|` in `log1p`):** `p25 = 0.0628`, `p50 = 0.1518`, `p75 = 0.3378`, `p90 = 0.7941`, `p95 = 1.4686`, `p99 = 3.9965` (signed `p50 = -0.0157`, `p01 = -2.2230`, `p99 = +3.5305`).
- **By meter (`rmsle / mae_log / bias_log`):** `M0`: `0.483660 / 0.220587 / +0.009331`; `M1`: `1.034224 / 0.506140 / +0.046725`; `M2`: `1.133342 / 0.598746 / +0.005779`; `M3`: `1.292546 / 0.740912 / +0.008357`.
- **Worst 3 sites:** Site `14` (`1.2938`, `n=2,501,506`), Site `7` (`1.0939`, `n=366,681`), Site `10` (`1.0526`, `n=411,407`). **Best 3 sites:** Site `4` (`0.2243`), Site `3` (`0.3253`), Site `12` (`0.4411`).
- **Worst 3 primary uses:** `Technology/science` (`1.0694`), `Healthcare` (`0.9738`), `Entertainment/public assembly` (`0.8907`).
- **Worst month:** October (`1.0635`, `bias=+0.1338`, autumn shoulder/meter reset transitions), followed by July (`0.9053`). Best month: February (`0.7065`).
- **Top 3 worst series `(building_id, meter, site_id, rmsle, n_rows)`:** `(1021, 3, 10, 4.5549, 8775)`, `(53, 0, 0, 4.1416, 207)`, `(783, 2, 6, 3.0805, 2657)`.

---

## 3. Step 2 — Diagnostic Temporal Holdout (`T1–9 → T10–12`)

- **Label / Protocol:** **`DIAGNOSTIC`** (`independent = false`, per **`DEC-011`** — note: features, hyperparameters, ensemble weights, mean CV iteration counts, and historical A/B heuristics inspected full 2016 CV; `protocol_tag = "diagnostic_temporal_holdout"`).
- **Stopping Policy:** **`use_fixed_cv_iters = true`**, **`used_early_stopping_on_val = false`** — exact `round(mean_cv_best_iter)` (`scale=1.0`, `early_stopping_rounds=null`, Python 3 round-to-even), ensuring `T10–12` labels are **never** peeked at during tree training.
- **Command:** `.venv/bin/python -m scripts.evaluate --profile full --candidates D01,D02,D03,D04,D05 --weight-prune-threshold 0.005 --skip-ablations --skip-error-analysis --threads 6 --lock`
- **Runtime:** **`19.44 min` (`1166.48s`)** (`19.67m` wall incl. blend load) | **Peak RSS:** **`5.3788 GiB`**
- **Cleaning:** `B05` applied strictly inside `T1–9` (`14,639,130 / 15,052,908` kept; `2.7488%` removed); `100%` of `T10–12` (`5,163,192` rows) retained since Site 0 M0 error ends `2016-05-21`.

| Slice | Meter | Train Raw | Train Kept (`B05`) | Val (`T10–12`) | Masked RMSLE | All-Rows RMSLE | 4-Fold CV `D06` | Seasonal Gap (`Temp - CV`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ALL_METERS_POOLED`** | `all` | `15,052,908` | `14,639,130` | `5,163,192` | **`1.032539`** | **`1.032539`** | `0.802803` | `+0.229736` |
| **`METER_0_CONTRACT_REF`** | `0` | `8,999,934` | `8,634,159` | `3,060,976` | **`0.591731`** | **`0.591731`** | `0.483660` | `+0.108071` |
| `METER_1` | `1` | `3,100,775` | `3,072,156` | `1,081,665` | `1.390007` | `1.390007` | `1.034224` | `+0.355783` |
| `METER_2` | `2` | `2,007,259` | `1,990,871` | `701,454` | `1.449256` | `1.449256` | `1.133342` | `+0.315914` |
| `METER_3` | `3` | `944,940` | `941,944` | `319,097` | `1.650888` | `1.650888` | `1.292546` | `+0.358342` |

- **Resolved Fixed Iteration Counts (`11` fits, `early_stopping_rounds=null`):**
  - `M0`: `D01=993`, `D04=337`
  - `M1`: `D01=1657`, `D04=2650` (`round(2649.5)`)
  - `M2`: `D01=1647`, `D04=2035`
  - `M3`: `D01=1081`, `D02=398`, `D03` (Ridge `α=10.0`), `D04=500` (`round(500.5)`), `D05=654`
- **Interpretation:** Expectable gap (`+0.2297` pooled; smaller `+0.1081` on baseload `M0`, larger `+0.316–0.358` on weather-driven HVAC meters `M1–M3`) because training solely on Jan–Sep must extrapolate to unseen Q4 autumn/winter onset and October transition regimes (also the highest-error month in interleaved CV at `1.0635`).

---

## 4. Step 3 — Full `20,216,100`-Row Leave-One-Component-Out Pipeline Ablations

- **Command:** `.venv/bin/python -m scripts.evaluate --profile full --candidates D01,D02,D03,D04,D05 --weight-prune-threshold 0.005 --skip-temporal --skip-error-analysis --resume --threads 6 --lock`
- **Wall Runtime:** **`211.08 min` (`3h 31m 05s`)** (`48/48` folds completed across `NO_C`, `NO_B`, `NO_A`; `FINAL` & `NO_D` reused verified OOFs with `0` retrain) | **Peak RSS:** **`5.3714 GiB`** (`< 6.5 GiB` soft cap).
- **Exact Algebraic Pooled Check (vs per-meter masked counts `11,712,350 / 4,182,440 / 2,708,713 / 1,264,037`):** `max diff = 1.110e-16`.

| `exp_id` | Removed | Feats | Removed % Train | Masked RMSLE | All-Rows RMSLE | Δ vs `FINAL` (`NO_X - FINAL`) | `M0` | `M1` | `M2` | `M3` | `F0` | `F1` | `F2` | `F3` | Helpful Meters | Decision | Runtime (min) | Peak RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`FINAL`** | none | `52` | `2.1467`* | **`0.802803`** | `1.055476` | `0.000000` | `0.483660` | `1.034224` | `1.133342` | `1.292546` | `0.803146` | `0.855968` | `0.790383` | `0.760600` | — | `baseline` | `0.19` (reuse) | `2.5592` |
| **`NO_A`** | Task A (data prep) | `52` | `2.1467` | `0.807435` | `1.057038` | **`+0.004631`** | `0.485140` | `1.041721` | `1.143912` | `1.292874` | `0.807652` | `0.857526` | `0.797003` | `0.766679` | **`4/4`** | `component_helpful` | `80.85` | `5.3714` |
| **`NO_B`** | Task B (cleaning) | `52` | `0.0000` | `0.816542` | `0.813198`† | **`+0.013738`** | `0.508182` | `1.044915` | `1.144254` | `1.291577` | `0.847683` | `0.864412` | `0.789422` | `0.761863` | **`3/4`** | `component_helpful` | `111.03` | `5.3209` |
| **`NO_C`** | Task C (features) | `7` | `2.1467` | `0.954249` | `1.160036` | **`+0.151446`** | `0.604683` | `1.213918` | `1.358698` | `1.446549` | `0.944310` | `1.013606` | `0.936942` | `0.921410` | **`4/4`** | `component_helpful` | `18.96` | `5.3209` |
| **`NO_D`** | Task D (tuning/ens) | `52` | `2.1467`* | `0.837973` | `1.083598` | **`+0.035170`** | `0.499047` | `1.087972` | `1.190159` | `1.333137` | `0.839872` | `0.894870` | `0.826640` | `0.789121` | **`4/4`** | `component_helpful` | `9.45` (reuse) | `2.5592` |

*\*`FINAL` and `NO_D` store `NaN` in `removed_pct_all` inside `ablation_pipeline_details.csv` because their verified OOF arrays were reused directly from `D06`/`D00` (`433,987 / 20,216,100 = 2.1467%` cleaned by `B05` during upstream CV).*
*†`NO_B` `rmsle_all_rows = 0.813198` is lower than `FINAL`'s `1.055476` **solely** because `NO_B` retains and memorizes the `348,560` corrupted Site 0 M0 `<2016-05-21` zero-reading rows in training; on the contract masked metric (`19,867,540` valid rows), `NO_B` degrades RMSLE by **`+0.013738`** (`M0: +0.024522`, `F0: +0.044537`).*

### 4.1 Per-Meter Marginal Impact (`NO_X - FINAL`; `>0` = component helpful)

| Variant | Δ Pooled | Δ `M0` | Δ `M1` | Δ `M2` | Δ `M3` | Rank |
|---|---:|---:|---:|---:|---:|---:|
| `NO_C` (drop Task C) | **`+0.151446`** | `+0.121023` | `+0.179694` | `+0.225356` | `+0.154003` | `#1` (largest) |
| `NO_D` (drop Task D) | **`+0.035170`** | `+0.015386` | `+0.053748` | `+0.056817` | `+0.040591` | `#2` |
| `NO_B` (drop Task B) | **`+0.013738`** | `+0.024522` | `+0.010691` | `+0.010913` | `-0.000969` | `#3` |
| `NO_A` (drop Task A) | **`+0.004631`** | `+0.001480` | `+0.007497` | `+0.010570` | `+0.000328` | `#4` |

### 4.2 Documented Confounders (Honest Transparency)

- **`NO_A`:** Raw weather omits timezone shift, hourly grid, & bidirectional interpolation (`weather_duplicates_dropped = 0`); `building_raw` omits MICE imputation of `year_built`/`floor_count`; `Task C` physical/rolling weather features are computed on raw weather rows, and missing `*_missing` flag columns trigger `FeatureBuilder`'s `isna().astype(int8)` fallback (`src/features.py` immutable); `Task D` hyperparams/weights were tuned on `A09`. Note all 3 model families (`LGBM`, `CatBoost`, `Ridge`) handled raw `NaN`s cleanly with `0` non-finite predictions.
- **`NO_B`:** Retains Site 0 M0 `<2016-05-21` zero errors & site-wide outage zeros in train (`eval_mask` unchanged); `Task D` params tuned on `B05`. Without `B05`, `M0 D04` trains significantly more trees before early stopping on `F0–F3` (hence `111.03m` vs `80.85m` for `NO_A`).
- **`NO_C`:** Reverts to 7-col `BasicFeatures` (`categorical_cols=['building_id', 'primary_use_code']`); `Task D` hyperparams/weights were tuned on 52-col `C07`.
- **`NO_D`:** `BasicModel` uses fixed `300` trees (`reference_cv`, no early stopping); `FINAL` uses outer-val early stopping & cross-fitted weights (`selection_cv_cross_fitted_weights`).
- **Weight structure note:** `NO_A`/`NO_B`/`NO_C` fit `EnsembleModel` using the fixed pruned `D06` cross-fitted mean weights (`selected_weights`, `11` fits/fold), whereas `FINAL` (`0.802803`) reports the exact per-fold cross-fitted `D06_CF` OOF blend.

---

## 5. Verification Checklist (`TOTAL_ERRORS = 0`)

- `logs/.heavy_job.lock`: **ABSENT (FREE / released)**
- `src/*.py` diff: **`0` lines**; `configs/`, `tests/`, `results/ablation_{A,B,C}*.csv`: untouched
- `results/historical/*`: **4/4** `mode=0o444`
- `data/cache/` total size: **`5.0035 GiB`** (`<= 25.0 GiB` limit)
- `data/cache/full/oof/D06{,_selcv}_m{0..3}_oof.npy`: **8/8 PASS** (`float64`, exact shapes `12,060,910 / 4,182,440 / 2,708,713 / 1,264,037`, finite, all `>= 0.0`)
- `data/cache/full/oof/D0{0..5}_m{0..3}_oof.npy`: **24/24 intact**
- `data/cache/full/checkpoints/evaluate/{NO_C,NO_B,NO_A}/`: **`32 / 32 / 32`** files (`462.77 MiB`)
- `results/ablation_D.csv`: exact 7 contract cols × 7 rows (`D00..D06`)
- `results/ablation_pipeline.csv`: exact 7 contract cols × 5 rows (`FINAL, NO_A, NO_B, NO_C, NO_D`)
- `results/ablation_pipeline_details.csv`: `(5, 25)` aligned with 7-col CSV
- `results/cv_results.csv`: `10` rows (`D00..D05, D06_EQUAL, D06_SELCV, D06_CF, D06`)
- `results/ensemble_weights.json`: `prune_threshold=0.005`, `decision_ref="DEC-022"`, `total_active_components=11`, both `raw_unpruned_weights` & `pruned_weights`, simplex `|sum - 1| <= 1e-9`
- `results/temporal_eval.{csv,json}`: `label="DIAGNOSTIC"`, `independent=false`, `used_early_stopping_on_val=false`, `protocol_tag="diagnostic_temporal_holdout"`, all 4 meters + `meter0_only_summary`
- `results/error_analysis_full.json` + `results/error_by_{meter,site,primary_use,month}.csv`: all refreshed against pruned `D06`
- **7/7 §11 Manifests (`33` keys, strict JSON, `status="PASS"`, `profile="full"`, `peak_ram_gib < 6.5`):**
  - `artifacts/manifests/D06_full.json`
  - `artifacts/manifests/temporal_eval_full.json`
  - `artifacts/manifests/ablation_pipeline_FINAL_full.json`
  - `artifacts/manifests/ablation_pipeline_NO_A_full.json`
  - `artifacts/manifests/ablation_pipeline_NO_B_full.json`
  - `artifacts/manifests/ablation_pipeline_NO_C_full.json`
  - `artifacts/manifests/ablation_pipeline_NO_D_full.json`
