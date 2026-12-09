# W4-QA-SIGN-G5G6 — Independent Gate G5 & G6 Sign-Off Report (`qa-verifier`)

- **Task ID:** `W4-QA-SIGN-G5G6` (Board `#64`)
- **Role / Verifier:** `qa-verifier` (independent read-only audit; `OMP_NUM_THREADS=1`, `MPLBACKEND=Agg`, zero heavy compute; did not touch `logs/.heavy_job.lock`)
- **Target Commit:** `8484629fb5e94ece58ce85979683f93eda0e28dd57a4b8b08d566bbd23931e` (`checkpoint(phase04): DEC-022 D06(0.802803), temporal T1-9->T10-12(1.032539), full LOCO pipeline ablations`)
- **Date:** `2026-12-09`
- **Prior Dependency:** `W4-QA-CHECK-TUNE` (`#62` — **`G5-partial: PASS`**, see `logs/workers/qa-verifier/w4_tune_audit.md`)
- **Profile Audited:** `full` (`20,216,100` rows total; `19,867,540` masked kept; `348,560` Site 0 M0 `<2016-05-21` excluded)
- **Verifier Subprocess Peak RSS (`ru_maxrss` bytes / 2³⁰):**
  - Streaming `D06` + `D06_selcv` OOF recomputation: `1.2122 GiB` (`M0=0.8750 GiB`, transient `1.2122 GiB` during `M1` Parquet load)
  - Deep weights / CSV / manifest / historical / cache audit: `0.0970 GiB`
  - Direct `NO_A` / `NO_B` / `NO_C` fold checkpoint spot-check (`M0` & `M3`): `0.8320 GiB`

---

## Executive Verdicts

| Gate | Scope | Verdict | Blocking Defects | Non-Blocking Notes |
|---|---|---|---:|---:|
| **Gate `G5`** | Optuna `standard` tuning (`D04`/`D05`, `#62`) + `DEC-022` pruned ensemble selection (`D06`, `thr=0.005`) | **`PASS`** | **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM`) | `1 LOW`, `2 INFO` |
| **Gate `G6`** | Full integrated CV, 5-variant LOCO pipeline ablations, `T1–9 → T10–12` `DIAGNOSTIC` temporal holdout, error analysis, §11 manifests | **`PASS`** | **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM`) | `4 INFO` |

---

## 1. Check 1 — `results/ensemble_weights.json` (`DEC-022`, `thr = 0.005`) — **PASS**

- **Strict JSON parse (`parse_constant` rejecting `NaN`/`Infinity`):** PASS.
- **Metadata:** `profile = "full"`, `prune_threshold = 0.005`, `decision_ref = "DEC-022"`, `total_active_components = 11`, `candidates = ["D01", "D02", "D03", "D04", "D05"]`, `missing_candidates = {}`.
- **Both weight blocks present per meter:** `raw_unpruned_weights` (`selection_cv`, `selection_cv_rmsle`, `cross_fitted_per_fold`, `cross_fitted_mean`, `cross_fitted_rmsle`) **and** `pruned_weights` (`prune_threshold=0.005`, `decision_ref="DEC-022"`, `selection_cv`, `cross_fitted_per_fold`, `cross_fitted_mean`, `selected_weights`, `selected_active_weights`).
- **Simplex & non-negativity constraints** (across `raw.selcv`, `raw.cf_mean`, `raw.cf_per_fold[0..3]`, `pru.selcv`, `pru.cf_mean`, `pru.cf_per_fold[0..3]`, `selected_weights`, `selected_active_weights` for all 4 meters):
  - All weights finite and `w >= 0.0`.
  - All active pruned weights satisfy `w >= 0.005`.
  - Max simplex sum error `max |sum(w) - 1.0| = 1.110e-16` (`<= 1e-6` required).
- **Independent pruning renormalization check** (`zero w < 0.005`, renormalize `w / sum(w)` across per-fold CF, mean of pruned per-fold CF, and `selection_cv`): **`max_prune_err = 0.000e+00`** (bit-exact).
- **Exact `11` active fits** (`M0`: 2, `M1`: 2, `M2`: 2, `M3`: 5):
  - `M3` actively retains **all 3 distinct model families**: `lgbm` (`D01`, `D04`), `catboost` (`D02`, `D05`), `ridge` (`D03`).
- **Per-meter `D06_CF` beats best single model on `4/4` meters** (`selected_mode = "cross_fitted_mean_blend"` on all 4 meters):

| Meter | Best Single (`RMSLE`) | Raw CF (`>0` / `>1e-18`) | Pruned CF (`thr=0.005`) | Δ CF vs Best Single | Pruned `sel_cv` | Active Fits | Pruned Active Weights |
|---|---:|---:|---:|---:|---:|---:|---|
| `M0` | `D01` (`0.485590`) | `0.483660` (`5` / `5`) | `0.483660` | `-0.001930` | `0.482251` | `2` | `D01=0.644605, D04=0.355395` |
| `M1` | `D04` (`1.035293`) | `1.034289` (`4` / `4`) | `1.034224` | `-0.001069` | `1.033913` | `2` | `D01=0.240173, D04=0.759827` |
| `M2` | `D04` (`1.135561`) | `1.133371` (`5` / `4`) | `1.133342` | `-0.002220` | `1.132870` | `2` | `D01=0.303277, D04=0.696723` |
| `M3` | `D04` (`1.296996`) | `1.292546` (`5` / `5`) | `1.292546` | `-0.004450` | `1.290269` | `5` | `D01=0.209345, D02=0.008976, D03=0.011293, D04=0.546799, D05=0.223587` |
| **Pooled** | `D04` (`0.808523`) | `0.802826591314` (`19` / `18`) | **`0.802803390268`** | **`-0.005720`** (`4/4` vs `D04`) | `0.801894847358` | **`11`** | `raw→pruned Δ = -0.000023201` |

- `M3` per-fold pruned CF weights verified: `F0` (`D01=0.118048, D04=0.575909, D05=0.306043`), `F1` (`D01=0.169166, D02=0.035906, D03=0.024437, D04=0.586763, D05=0.183727`), `F2` (`D01=0.229818, D03=0.006810, D04=0.516491, D05=0.246881`), `F3` (`D01=0.320347, D03=0.013925, D04=0.508031, D05=0.157697`). Pruned single-fold `D03` noise on `M1 F2` (`0.004113`) and `M2 F2` (`0.003763`) cleanly dropped `< 0.005`.

---

## 2. Check 2 — Direct Streaming `D06` & `D06_selcv` OOF Recomputation — **PASS**

- **Inventory:** `32/32` `data/cache/full/oof/D0*.npy` files present (`D00..D05`, `D06`, `D06_selcv` × 4 meters).
- **Array Integrity (`D06_m{0..3}_oof.npy` & `D06_selcv_m{0..3}_oof.npy`, 8/8):**
  - Exact shapes: `M0=12,060,910`, `M1=4,182,440`, `M2=2,708,713`, `M3=1,264,037` (sum = **`20,216,100`**).
  - Exact `dtype = float64`, **`0` NaN/inf**, all values **`>= 0.0`** (`max`: `M0=9.4921/9.4972`, `M1=13.4335/13.4777`, `M2=16.9050/16.8763`, `M3=9.8926/9.8768`).
- **Independent Chunked Blend Reconstruction** (`mmap_mode='r'`, `1,000,000`-row chunks combining `D01..D05` OOF `.npy` using `pruned_weights.cross_fitted_per_fold` and `pruned_weights.selection_cv`):
  - **`M0..M3` max abs reconstruction diff (`D06` CF): `0.000e+00`** (bit-exact across all `20,216,100` rows).
  - **`M0..M3` max abs reconstruction diff (`D06_selcv`): `0.000e+00`** (bit-exact across all `20,216,100` rows).
- **Direct Streaming RMSLE Recomputation** (against `data/cache/full/train_base_a09_m{m}.parquet` + verbatim `common.eval_mask`; `19,867,540` masked kept, `348,560` excluded; fold masked counts `[5,020,870, 4,859,934, 4,926,769, 5,059,967]`):

| Metric | Direct Recompute | Target Artifact Value | Abs Diff | Threshold |
|---|---:|---:|---:|---:|
| `D06` pooled masked vs `D06_full.json` | `0.802803390268221` | `0.8028033902682179` | `3.553e-15` | `< 1e-12` |
| `D06` pooled all-rows vs `D06_full.json` | `1.055475951700130` | `1.0554759517001260` | `3.553e-15` | `< 1e-12` |
| `D06` pooled masked vs `cv_results.csv` (`D06` & `D06_CF`) | `0.802803390268221` | `0.8028033902682179` | `3.553e-15` | `< 1e-12` |
| `D06` pooled masked vs `ablation_D_details.csv` | `0.802803390268221` | `0.8028033902682179` | `3.553e-15` | `< 1e-12` |
| `D06` round(6) vs `ablation_D.csv` (masked / all) | `0.802803` / `1.055476` | `0.802803` / `1.055476` | `0.000e+00` | `<= 1e-12` |
| `D06_SELCV` pooled masked vs `cv_results.csv` | `0.801894847357949` | `0.8018948473579516` | `2.665e-15` | `< 1e-12` |
| `D06_SELCV` pooled all-rows vs `cv_results.csv` | `1.055072039008140` | `1.0550720390081260` | `1.354e-14` | `< 1e-12` |
| Per-meter `M0..M3` (`D06` CF vs manifest/cv) | — | max diff at `M1` | `<= 2.554e-14` | `< 1e-12` |
| Per-fold `F0..F3` (`D06` CF vs manifest/cv) | — | max diff at `F2` | `<= 1.554e-15` | `< 1e-12` |

*(Tiny `~1e-15–2.5e-14` differences reflect `np.dot` BLAS pairwise summation order vs `np.sum(diff ** 2)`.)*

---

## 3. Check 3 — `results/ablation_D.csv`, `ablation_D_details.csv` & `cv_results.csv` — **PASS**

- **Contract header (`ablation_D.csv`):** Exact 7 columns `exp_id,description,rmsle,rmsle_all_rows,delta_vs_base,decision,runtime_min`.
- **Rows:** Exact 7 rows `D00..D06` (`n_features = 52` for all 7 rows; `profile = "full"` unique; `0` NaN/inf; `0` occurrences of `"smoke"` across 9 full result files).
- **Exact 6-dec rounding parity (`ablation_D.csv` vs `ablation_D_details.csv`):** All `rmsle`, `rmsle_all_rows`, `delta_vs_base` (6 dec) and `runtime_min` (4 dec) match to `<= 1e-12`.
- **`D00 == C07` anchor (full `float64` manifests `D00_full.json` vs `C07_full.json`):** `0.8379730639649055` — **bit-exact `0.000e+00`** masked & all-rows (`1.0835979371221918`).
- **`DEC-004` acceptance rule recomputed (`7/7` exact match):**
  - `D00`: `0.837973` (`baseline`, `reference_cv`)
  - `D01`: `0.811162` (`Δ=-0.026811`, `4/4`, `sig_0005=True`, `accept`, `selection_cv`)
  - `D02`: `0.976574` (`Δ=+0.138601`, `0/4`, `sig_0005=True`, `reject`, `selection_cv`)
  - `D03`: `1.087084` (`Δ=+0.249111`, `0/4`, `sig_0005=True`, `reject`, `reference_cv`)
  - `D04`: `0.808523` (`Δ=-0.029450`, `4/4`, `sig_0005=True`, `accept`, `selection_cv`)
  - `D05`: `0.897060` (`Δ=+0.059087`, `1/4`, `sig_0005=True`, `reject`, `selection_cv`)
  - `D06`: `0.802803` (`Δ=-0.035170`, `4/4`, `sig_0005=True`, `accept`, `selection_cv_cross_fitted_weights`; `Δ vs D04 = -0.005720`, `4/4`)
- **Honest `protocol_tag` in `results/cv_results.csv` (10 rows):** Explicitly separates `D06_EQUAL` (`selection_cv_equal_weights`, `0.858975`), `D06_SELCV` (`selection_cv`, optimistic same-OOF `0.801895`), `D06_CF` (`cross_fitted_blend_over_selection_cv_oof`, `0.802803`), and `D06` (`selection_cv_cross_fitted_weights`, `0.802803`). None falsely claims `"independent"`.

---

## 4. Check 4 — `results/ablation_pipeline.csv` & `_details.csv` (LOCO) — **PASS**

- **Contract header (`ablation_pipeline.csv`):** Exact 7 columns; exact 5 rows `FINAL, NO_A, NO_B, NO_C, NO_D`; exact 6-dec rounding parity vs `_details.csv` (`<= 1e-12`); `profile = "full"` unique.
- **Anchor parity:**
  - `FINAL == D06`: masked diff **`0.000e+00`**, all-rows diff **`0.000e+00`**.
  - `NO_D == D00 == C07`: masked diff **`1.110e-16`**, all-rows diff **`2.220e-16`**.
- **Algebraic pooled RMSLE parity** (recomputed from per-meter counts `{11712350, 4182440, 2708713, 1264037}` AND per-fold counts `{5020870, 4859934, 4926769, 5059967}` over `19,867,540` masked rows):

| `exp_id` | Feats | Removed % | Masked RMSLE | All-Rows RMSLE | `Δ vs FINAL` | Worse Meters | Alg Meter Diff | Alg Fold Diff | Direct Ckpt `M0`/`M3` Diff | Peak RSS (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `FINAL` | `52` | `NaN` (reuse) | `0.802803` | `1.055476` | `0.000000` | — | `1.110e-16` | `1.110e-16` | (via `D06` OOF) | `2.5592` |
| `NO_A` | `52` | `2.1467` | `0.807435` | `1.057038` | **`+0.004631`** | **`4/4`** | `1.110e-16` | `1.110e-16` | `0.000e+00` / `0.000e+00` | `5.3714` |
| `NO_B` | `52` | `0.0000` | `0.816542` | `0.813198` | **`+0.013738`** | **`3/4`** | `0.000e+00` | `0.000e+00` | `0.000e+00` / `0.000e+00` | `5.3209` |
| `NO_C` | `7` | `2.1467` | `0.954249` | `1.160036` | **`+0.151446`** | **`4/4`** | `0.000e+00` | `0.000e+00` | `0.000e+00` / `0.000e+00` | `5.3209` |
| `NO_D` | `52` | `NaN` (reuse) | `0.837973` | `1.083598` | **`+0.035170`** | **`4/4`** | `0.000e+00` | `1.110e-16` | (via `D00` OOF) | `2.5592` |

- **All 4 components strictly increase masked RMSLE when removed** (`NO_C +0.151446 > NO_D +0.035170 > NO_B +0.013738 > NO_A +0.004631`).
- **Fold checkpoints verified (`data/cache/full/checkpoints/evaluate/{NO_A,NO_B,NO_C}/`):** Exact `32/32/32` files (`16 json + 16 npy` each; `154.26 / 154.26 / 154.25 MiB` = `462.77 MiB`). Direct checkpoint recomputation on the `348,560` excluded Site 0 M0 `<2016-05-21` rows empirically proves the `NO_B` all-rows memorization effect:
  - `D06` (`FINAL`): **`5.279875`** | `NO_A`: **`5.257705`** | `NO_C`: **`5.113263`** | **`NO_B`: `0.592150`** (drives `NO_B` `rmsle_all_rows` artificially down to `0.813198` while hurting masked `M0` by `+0.024522`!).
- **Confounders documented:** Every row in `ablation_pipeline_details.csv` and corresponding manifests contains explicit confounder text (`NO_A` documents derived Task C weather features on raw weather + `isna()` int8 fallback + `dups_dropped=0` + raw `building_metadata`; `NO_B` documents retaining Site 0 zero errors & outage zeros with full `all_rows=0.813198` footnote in `w4_integrated_eval.md:115`).

---

## 5. Check 5 — `results/temporal_eval.{csv,json}` (`T1–9 → T10–12`) — **PASS**

- **Strict `DEC-010/011` labeling:** `label = "DIAGNOSTIC"`, `independent = false`, `protocol_tag = "diagnostic_temporal_holdout"`, `used_early_stopping_on_val = false`, `use_fixed_cv_iters = true`, `profile = "full"`.
- **Exact split & `eval_mask` counts** (independently matched against Parquet `timestamp.dt.month` ground truth):
  - `T1–9` raw train: `15,052,908` (`M0=8,999,934 | M1=3,100,775 | M2=2,007,259 | M3=944,940`).
  - `B05` applied strictly on `T1–9`: `14,639,130` kept, `413,778` removed (`2.7488%`).
  - `T10–12` validation: **`5,163,192`** (`M0=3,060,976 | M1=1,081,665 | M2=701,454 | M3=319,097`), **`100%` retained** (`val_masked_kept == 5,163,192`). Sum `15,052,908 + 5,163,192 = 20,216,100`.
- **Metrics & algebraic parity:**
  - Pooled: **`1.032538684229051`** (all-rows identical; algebraic meter-weighted diff **`0.000e+00`**).
  - Explicit `M0` contract reference (`METER_0_CONTRACT_REF` & `meter0_only_summary`): **`0.5917309732605619`** (`M1=1.390007`, `M2=1.449256`, `M3=1.650888`).
  - CSV (`5` rows) vs JSON exact parity (`<= 1e-15`).
- **Fixed CV iteration counts (`resolved_component_iters`, 11/11 verified vs `results/best_params.json`, distinct per-experiment params confirmed, `early_stopping_rounds = null` on all 10 GBDT fits):**
  - `M0`: `D01=993` (`mean=993.0`), `D04=337` (`mean=337.25`)
  - `M1`: `D01=1657` (`mean=1657.0`), `D04=2650` (`mean=2649.5`, round-to-even)
  - `M2`: `D01=1647` (`mean=1647.25`), `D04=2035` (`mean=2035.0`)
  - `M3`: `D01=1081` (`1081.0`), `D02=398` (`397.5`), `D03` (Ridge `α=10.0`), `D04=500` (`500.5`, round-to-even), `D05=654` (`654.25`)

---

## 6. Check 6 — Error Analysis (`error_analysis_full.json` & `error_by_*.csv`) — **PASS**

- **`results/error_analysis_full.json`:** `profile="full"`, `oof_exp_id="D06"`, `total_masked_rows=19,867,540`, `excluded_site0_m0_rows=348,560` (sum = **`20,216,100`**), `n_building_meter_series=2,380`.
  - Excluded Site 0 M0 RMSLE: `5.2798750993083985` vs algebraic `sqrt((N_all*r_all² - N_mask*r_mask²) / 348560)` = `5.279875099308` (`diff = 1.421e-14`).
  - Monotonic, finite `signed_log` (`p01=-2.2230, p50=-0.0157, p99=+3.5305`) and `abs_log` (`p01=0.0004 >= 0, p50=0.1518, p99=3.9965`) quantiles.
  - Unbiased examples verified finite: `top_20_worst_series` (`20`, RMSLE `2.2549–4.5549`), `representative_10_median_series` (`10`, RMSLE `0.4382–0.4438`), `top_10_best_series` (`10`, RMSLE `0.0547–0.0708`).
- **4 Grouping CSVs (0 NaN, 0 non-finite, exact row-count sum = `19,867,540`, exact pooled RMSLE parity vs `D06`):**
  - `error_by_meter.csv` (`4` rows): `sum=19,867,540`, `alg_diff=2.220e-16` (`min M0=0.483660`, `max M3=1.292546`).
  - `error_by_site.csv` (`16` rows): `sum=19,867,540`, `alg_diff=1.110e-16` (`min Site 4=0.224287`, `max Site 14=1.293804`).
  - `error_by_primary_use.csv` (`16` rows): `sum=19,867,540`, `alg_diff=1.110e-16` (`min Parking=0.305556`, `max Tech/science=1.069382`).
  - `error_by_month.csv` (`12` rows): `sum=19,867,540`, `alg_diff=2.220e-16` (`min Feb=0.706455`, `max Oct=1.063456`).

---

## 7. Check 7 — §11 Manifests, `scripts/evaluate.py` Diff & Integrity — **PASS**

- **7/7 Phase 04 Manifests (`33` identical keys each, Master Prompt §11 compliant, strict JSON, `status == "PASS"`, `profile == "full"`, `seed == 42`, non-empty `dataset_fingerprint`/`code_version`/`config_hash`/`os_arch`/`package_versions`, `0` missing metrics encoded as `0`, exact metric parity `<= 1e-15` vs CSVs):**
  - `D06_full.json`: `rmsle=0.802803`, `all=1.055476`, `peak_ram=2.5592 GiB`, `rt=11.3s`, `null_fields=[]`
  - `temporal_eval_full.json`: `rmsle=1.032539`, `all=1.032539`, `peak_ram=5.3788 GiB`, `rt=1166.5s`, `null_fields=['folds','rmsle_by_fold','delta_vs_ref']`
  - `ablation_pipeline_FINAL_full.json`: `rmsle=0.802803`, `all=1.055476`, `peak_ram=2.5592 GiB`, `rt=11.3s`, `null_fields=['reference_id']`
  - `ablation_pipeline_NO_A_full.json`: `rmsle=0.807435`, `all=1.057038`, `peak_ram=5.3714 GiB`, `rt=4851.0s`, `null_fields=[]`
  - `ablation_pipeline_NO_B_full.json`: `rmsle=0.816542`, `all=0.813198`, `peak_ram=5.3209 GiB`, `rt=6661.9s`, `null_fields=[]`
  - `ablation_pipeline_NO_C_full.json`: `rmsle=0.954249`, `all=1.160036`, `peak_ram=5.3209 GiB`, `rt=1137.5s`, `null_fields=[]`
  - `ablation_pipeline_NO_D_full.json`: `rmsle=0.837973`, `all=1.083598`, `peak_ram=2.5592 GiB`, `rt=566.9s`, `null_fields=[]`
  - All `peak_ram_gib <= 5.3788 GiB < 6.5 GiB` soft cap (`< 9.5 GiB` hard cap).
- **`git show 8484629 -- scripts/evaluate.py` (`+253 / -86` lines, 1,868L total, `ast.parse` OK):**
  - Reviewed all 600 diff lines: `_prune_simplex_weights` cleanly zeros `< threshold`, guards `total <= 0.0`, renormalizes, and enforces `validate_weights(..., tol=1e-9)`.
  - `evaluate_blends` applies pruning consistently to `selection_cv`, per-fold CF (`D06_CF`), and mean of pruned per-fold CF while preserving both `raw_unpruned_weights` and `pruned_weights`.
  - `_build_selected_cv_model_factory(..., use_fixed_cv_iters)` correctly resolves experiment-specific `params` & `mean_best_iteration` (verified `has_own_params=True` on all 10 GBDT components, no cross-experiment fallback triggered), sets `early_stopping_rounds=None` when `use_fixed_cv_iters=True`, and skips `w == 0.0` via `active` filter + `EnsembleModel(..., skip_zero_weight=True)`.
  - `run_pipeline_ablations` standardizes checkpoint dir (`checkpoints/evaluate/<eid>`) & manifest names (`ablation_pipeline_<eid>_<profile>.json`), reuses verified `FINAL`/`NO_D` OOFs, frees prepared weather before lazy-loading `raw_mode=True` for `NO_A`. Zero leakage or contract violations.
- **Frozen `src/*.py` integrity:** `git diff --stat a1c1aac HEAD -- src/` = **`0` files / `0` lines**; `git status --short src/` = empty. `src/features.py` SHA-256 = `f27659a5ee5c56d9cdf3ab64c7d483f93eda0e28dd57a4b8b08d566bbd23931e` (matches `G3` sign-off).
- **`results/historical/*` read-only integrity (4/4 `mode=0o444`, byte-identical SHA-256):**
  - `ablation_A_historical.csv` == `task_A/results/ablation_A.csv` (`68bb46e5...`, `1,151 B`)
  - `ablation_B_historical.csv` == `task_B/results/ablation_B.csv` (`e007e42d...`, `1,128 B`)
  - `task_A_historical.md` == `task_A/reports/task_A.md` (`5c11efd5...`, `21,094 B`)
  - `task_B_historical.md` == `task_B/reports/task_B.md` (`f4d673b8...`, `19,862 B`)
- **`data/cache/` disk usage (snapshot before `W5` `pred_chunks`):** **`5.0035 GiB`** (`5,372,458,502 bytes`, `<= 25.0 GiB` limit; breakdown: `full/checkpoints 3.4647 GiB`, `full/oof 1.2050 GiB`, `smoke/checkpoints 0.0909 GiB`, `full/train_base_a09_m0..3 0.1149 GiB`, rest `~0.13 GiB`).

---

## 8. Non-Blocking Findings (`LOW` / `INFO`)

1. **`LOW` — `ablation_D_details.csv` column shrinkage on `D06` upsert (`scripts/evaluate.py:606` vs `scripts/task_D.py:132-135`):**
   - `git diff acd6f51 8484629 -- results/ablation_D_details.csv` shows `evaluate.py` dropped 5 auxiliary columns (`removed_pct_all`, `mean_best_iter_m0..m3`) while adding `delta_vs_best_single` (33 → 29 cols).
   - Impact: None currently (`rg` confirms zero downstream scripts read those 5 columns from `ablation_D_details.csv`; `D00–D05` metrics identical to `<= 7e-17` ULP; `mean_best_iteration` preserved in `results/best_params.json` and `D0{0..5}_full.json`).
2. **`INFO` — `DEC-022` raw nonzero count wording (`18` vs `19`):**
   - `DECISIONS.md:60-62` and `w4_integrated_eval.md:32,50` describe reducing `18 → 11` active components. Exact count in `raw_unpruned_weights.cross_fitted_mean` is **`19`** strictly `> 0.0` (`5+4+5+5`) and **`18`** strictly `> 1e-18` (`5+4+4+5`, since `M2 D05 = 6.276e-19`). Final pruned count is unambiguously **`11`**.
   - Also pooled `raw_cf → pru_cf` improvement is `0.802826591314 → 0.802803390268` (`Δ = -0.000023201`, rounds to `-0.000023` full-precision vs `-0.000024` from rounded 6-dec values).
3. **`INFO` — `runtime_min` tie-break (`D06` vs `FINAL`):**
   - `results/ablation_D.csv:8` reports `0.1884` while `results/ablation_pipeline.csv:2` reports `0.1883` for the same `runtime_sec = 11.301` (`11.301 / 60 = 0.18834999999999999` tie-break boundary; `6 ms` difference).
4. **`INFO` — `NO_B` `all_rows` memorization text placement (`results/ablation_pipeline_details.csv:4`):**
   - CSV/manifest `confounders` states retention of Site 0 zero errors & outage zeros; explicit numeric explanation of `all_rows = 0.813198` (`excl_site0_m0 = 0.592150` vs `5.279875`) lives in `w4_integrated_eval.md:115`. Reports (`task_D.md`, `final_report.md`) should retain this footnote explicitly.
5. **`INFO` — `w4_integrated_eval.md:58` 1-ULP display rounding:**
   - `M2` `Δ vs Best Single` is shown as `-0.002219` (from rounded 6-dec `1.133342 - 1.135561`); unrounded `1.1333416412139055 - 1.1355614504989504 = -0.002219809285` rounds to `-0.002220`.
6. **`INFO` — `FINAL` vs `NO_{A,B,C}` blend-weight nuance:**
   - As disclosed in `w4_integrated_eval.md:132`, `NO_A/NO_B/NO_C` evaluate fixed pruned `D06` cross-fitted *mean* weights (`selected_weights`), whereas `FINAL` (`0.802803`) reports the per-fold cross-fitted `D06_CF` OOF blend.
