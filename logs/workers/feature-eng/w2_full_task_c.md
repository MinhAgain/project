# W2-FULL-TASK-C — Full 20,216,100-Row Task C Ablation Report (`C00`–`C07`)

- **Task ID:** `W2-FULL-TASK-C` (`#40`)
- **Role:** `feature-eng` | **Resource class:** `HEAVY` (exclusive `logs/.heavy_job.lock`, cleanly released on exit) | **Gate:** `G2` (awaits independent `qa-verifier` sign-off)
- **Hardware / Threading:** Apple M1 Pro (`8P+2E`), 16.0 GiB unified RAM; `OMP/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS=6`, `MPLBACKEND=Agg`, explicit `n_jobs=6` (`ThreadCappedBasicModel`, identical hyperparams to `common.BasicModel`: `n_estimators=300` on `full` / `30` on `smoke`, `lr=0.05`, `num_leaves=63`, `random_state=42`, `verbose=-1`)
- **Protocol:** `reference_cv` — 4-fold modulo-month CV (`F0={1,5,9}, F1={2,6,10}, F2={3,7,11}, F3={4,8,12}`), `eval_mask` excludes only `(site_id==0) & (meter==0) & (timestamp < "2016-05-21")` (`348,560` rows; `19,867,540` masked rows evaluated out of `20,216,100` total). `B05` cleaning (`make_clean_mask`) strictly inside outer train (`1,301,961` total removed across 4 folds = `3 × 433,987`, `2.1467%`).
- **Acceptance rule (`DEC-004`):** `accept` iff `delta_rmsle < 0` AND `>= 3/4` meters have `delta_meter <= 0.0` (strict 1-to-1 single-group comparison vs `C00`; companion `significant_0005` flag at `|delta| >= 0.0005`).
- **Code integrity:** `0` edits to `src/` (`src/features.py` retains `G3`-verified code fingerprint), `0` edits to `scripts/task_C.py`, `results/historical/*` verified `0o444`, `results/ablation_{A,B}*.csv` untouched.
- **Fingerprints:** `code_version = e10f28a7b246adbe0f23b8bb3a5784c363f61791a00f424fe5d94c5f62d111a6`, `dataset_fingerprint = af5ea67f68e5dbc0d4fc13c88edcc44bd12eae6fe4d53d374076d06758063f4b`, `weather_features` cache fp `78a7292e70b4`.

---

## 1. `C00` vs `B05` Integrated Baseline Parity (Full `20,216,100` rows)

Exact bit-for-bit manifest parity (`+0.000e+00` across all 12 decimals) between `C00` (`FeatureBuilder(C00)`, 7 cols) and `B05` (`BasicFeatures`, 7 cols from `#38`):

| Metric | `C00` (`C00_full.json`) | `B05` (`B05_full.json`) | `C00 − B05` |
|---|---:|---:|---:|
| `rmsle_masked` | `0.947197953759` | `0.947197953759` | **`+0.000e+00`** |
| `rmsle_all_rows` | `1.165050710260` | `1.165050710260` | **`+0.000e+00`** |
| `pooled_oof_rmsle` | `0.947197953759` | `0.947197953759` | **`+0.000e+00`** |
| `M0` (electricity) | `0.584096402406` | `0.584096402406` | **`+0.000e+00`** |
| `M1` (chilled water) | `1.215301976877` | `1.215301976877` | **`+0.000e+00`** |
| `M2` (steam) | `1.357735924806` | `1.357735924806` | **`+0.000e+00`** |
| `M3` (hot water) | `1.450178390840` | `1.450178390840` | **`+0.000e+00`** |

(Smoke profile also achieved exact `C00 − B05 = +0.000000` at `1.032697`.)

---

## 2. Full 4-Fold CV Ablation Table (`C00`–`C07`, `20,216,100` rows)

Command:
```bash
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 NUMEXPR_NUM_THREADS=6 MPLBACKEND=Agg
.venv/bin/python -m scripts.task_C --profile full --exps C00,C01,C02,C03,C04,C05,C06,C07 --resume --threads 6
```

### 2.1 Overall & Contract Summary (`results/ablation_C.csv` + `*_details.csv`)

| `exp_id` | Active Groups | Cols | `rmsle` (masked) | `rmsle_all_rows` | `delta_vs_base` (`C00`) | Improved / `<=0` | `sig_0005` | `decision` | Runtime (min / s) | Peak RSS (GiB)* |
|---|---|---:|---:|---:|---:|---:|:---:|---|---:|---:|
| `C00` | `BASE` | 7 | **`0.947198`** | `1.165051` | `+0.000000` | `0 / 4/4` | `False` | **`baseline`** | `5.193` (`311.6s`) | `2.3449` |
| `C01` | `C01` (expanded meta + 4 `*_missing`) | 22 | **`0.942642`** | `1.167290` | **`-0.004556`** | `4 / 4/4` | `True` | **`accept`** | `5.970` (`358.2s`) | `3.7108` |
| `C02` | `C02` (calendar & cyclic time) | 19 | **`0.842917`** | `1.081218` | **`-0.104281`** | `4 / 4/4` | `True` | **`accept`** | `6.016` (`360.9s`) | `3.7108` |
| `C03` | `C03` (physical weather @ `18.3 °C`) | 14 | **`0.946239`** | `1.163491` | **`-0.000959`** | `3 / 3/4` | `True` | **`accept`** | `5.304` (`318.2s`) | `3.7108` |
| `C04` | `C04` (trailing rolling 24h/72h) | 18 | **`0.941733`** | `1.158747` | **`-0.005465`** | `3 / 3/4` | `True` | **`accept`** | `5.250` (`315.0s`) | `3.7108` |
| `C05` | `C05` (operating schedules, no holidays) | 15 | `0.971426` | `1.184490` | `+0.024228` | `0 / 0/4` | `True` | **`reject`** | `5.227` (`313.6s`) | `3.7108` |
| `C06` | `C06` (LOMO target stats) | 14 | `0.981565` | `1.199379` | `+0.034367` | `0 / 0/4` | `True` | **`reject`** | `6.298` (`377.9s`) | `3.7108` |
| **`C07`** | **`C01,C02,C03,C04`** (dynamic) | **52** | **`0.837973`** | `1.083598` | **`-0.109225`** | **`4 / 4/4`** | `True` | **`accept`** | `8.868` (`532.1s`) | `3.7108` |

*\*Process-cumulative `ru_maxrss` across the single `task_C` invocation: peaked at `2.3449 GiB` in `C00`, rose to `3.7108 GiB` in `C01`, and never exceeded `3.7108 GiB` through `C07` (52 cols, 12.06M Meter-0 rows) — `2.79 GiB` below the `6.5 GiB` soft ceiling and `5.79 GiB` below the `9.5 GiB` hard ceiling. Total wall time across all 8 full CV runs: **`48.126 min` (`2,887.6 s`)**.*

### 2.2 Per-Meter Masked RMSLE & Deltas vs `C00` (and `C07` vs `C02`)

| `exp_id` | `M0` (elec) | `Δ M0` | `M1` (chilled) | `Δ M1` | `M2` (steam) | `Δ M2` | `M3` (hot water) | `Δ M3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C00` | `0.584096` | `0.000000` | `1.215302` | `0.000000` | `1.357736` | `0.000000` | `1.450178` | `0.000000` |
| `C01` | `0.580547` | `-0.003549` | `1.212080` | `-0.003222` | `1.348323` | `-0.009413` | `1.444460` | `-0.005718` |
| `C02` | `0.507635` | `-0.076461` | `1.093753` | `-0.121549` | `1.185905` | `-0.171831` | `1.344507` | `-0.105672` |
| `C03` | `0.585788` | `+0.001691` | `1.214059` | `-0.001243` | `1.353250` | `-0.004486` | `1.446442` | `-0.003737` |
| `C04` | `0.588786` | `+0.004690` | `1.200640` | `-0.014662` | `1.349558` | `-0.008178` | `1.433337` | `-0.016841` |
| `C05` | `0.608866` | `+0.024770` | `1.232977` | `+0.017675` | `1.391118` | `+0.033382` | `1.489972` | `+0.039794` |
| `C06` | `0.585140` | `+0.001044` | `1.250920` | `+0.035618` | `1.418404` | `+0.060668` | `1.575434` | `+0.125255` |
| **`C07`** | **`0.499047`** | **`-0.085050`** | **`1.087972`** | **`-0.127330`** | **`1.190159`** | **`-0.167577`** | **`1.333137`** | **`-0.117042`** |
| *`C07 − C02`* | — | **`-0.008589`** | — | **`-0.005780`** | — | `+0.004253` | — | **`-0.011370`** |

- **`C07` vs best single group (`C02`):** overall `delta = -0.004944` (`0.837973` vs `0.842917`), **`3/4` meters improved** (`M0`, `M1`, `M3` improved; only `M2` `+0.004253`), `significant_0005 = True` → **`accept`** under strict `DEC-004`!

### 2.3 Per-Fold Masked RMSLE (`F0`–`F3`, pooled OOF exact match verified `<1e-12`)

| `exp_id` | `F0` `{1,5,9}` | `F1` `{2,6,10}` | `F2` `{3,7,11}` | `F3` `{4,8,12}` | Pooled OOF |
|---|---:|---:|---:|---:|---:|
| `C00` | `0.924963` | `1.010287` | `0.935140` | `0.917591` | `0.947198` |
| `C01` | `0.918375` | `1.003258` | `0.928911` | `0.919304` | `0.942642` |
| `C02` | `0.840531` | `0.899032` | `0.834942` | `0.796016` | `0.842917` |
| `C03` | `0.926471` | `1.007397` | `0.933465` | `0.916910` | `0.946239` |
| `C04` | `0.926984` | `0.997865` | `0.924991` | `0.916555` | `0.941733` |
| `C05` | `0.958515` | `1.018777` | `0.945362` | `0.962561` | `0.971426` |
| `C06` | `0.956497` | `1.026244` | `0.973645` | `0.969842` | `0.981565` |
| **`C07`** | **`0.839872`** | **`0.894870`** | **`0.826640`** | **`0.789121`** | **`0.837973`** |

---

## 3. Smoke E2E Verification (`results/ablation_C_smoke*.csv`, isolated)

Command: `.venv/bin/python -m scripts.task_C --profile smoke --exps all --threads 6` (`32` bldgs, `608,203` rows, `n_estimators=30`). Verified `results/ablation_C.csv` did **not** exist after smoke completed (`SMOKE_ISOLATION_OK`).

| `exp_id` | Cols | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `<=0` | `decision` | Runtime (min) | Peak RSS (GiB) |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `C00` | 7 | `1.032697` | `1.482048` | `+0.000000` | 4/4 | `baseline` | `0.118` | `0.3640` |
| `C01` | 22 | `1.037219` | `1.485780` | `+0.004522` | 1/4 | `reject` | `0.118` | `0.5419` |
| `C02` | 19 | `0.965201` | `1.436752` | `-0.067496` | 4/4 | `accept` | `0.118` | `0.5614` |
| `C03` | 14 | `1.033968` | `1.483162` | `+0.001271` | 2/4 | `reject` | `0.118` | `0.7241` |
| `C04` | 18 | `1.035175` | `1.484071` | `+0.002478` | 2/4 | `reject` | `0.125` | `0.8133` |
| `C05` | 15 | `1.054661` | `1.497096` | `+0.021964` | 1/4 | `reject` | `0.107` | `0.8138` |
| `C06` | 14 | `1.095863` | `1.523784` | `+0.063166` | 0/4 | `reject` | `0.135` | `0.8138` |
| `C07` (`[C02]`) | 19 | `0.965201` | `1.436752` | `-0.067496` | 4/4 | `accept` | `0.118` | `0.8209` |

*Scope note:* On smoke (`32` buildings, `30` trees), only `C02` passed `DEC-004`, whereas on full (`1,449` buildings, `300` trees) `C01`, `C02`, `C03`, and `C04` all passed — confirming smoke must only validate end-to-end mechanics, never feature selection.

---

## 4. Scientific Interpretation & Notes for Coordinator / Task D

1. **Selected feature set (`results/selected_features.json`):** **`C07`** = Base (`7`) + `C01` (`+15`) + `C02` (`+12`) + `C03` (`+7`) + `C04` (`+11`) = **`52` numeric features** (`categorical_cols = ["building_id", "site_id", "primary_use_code"]`, `requires_weather_features = true`, `use_operating_schedule = false`, `use_target_stats = false`).
2. **Domain synergy of weather groups (`C01`, `C03`, `C04`):** `C03` (psychrometrics + HDD/CDD @ `18.3 °C`) and `C04` (thermal inertia rolling 24h/72h) improved all three thermal HVAC meters (`M1`, `M2`, `M3`) while slightly nudging `M0` alone (`+0.001691` / `+0.004690`). When combined with `C01` + `C02` in `C07`, `M0` dropped by **`-0.008589`** beyond `C02` (`0.507635 → 0.499047`, breaking below `0.50`!).
3. **Why `C02` gave `-0.104281` (honest CV caveat):** Calendar/seasonal features capture genuine annual HVAC regimes (heating vs cooling, academic calendar) across all 4 meters. Note also that modulo-4 monthly CV holds out single months surrounded by adjacent training months, so continuous `dayofyear`/`month` interpolates smoothly between adjacent months; verify seasonal generalization using `T1–9 → T10–12` (`DIAGNOSTIC`) in `scripts/evaluate.py` (while remembering `dayofyear` repeats cyclically across full 2017–2018 test years, though raw trees can still fit 2016 intra-year drift).
4. **Why `C05` was rejected (`+0.024228`, `0/4` meters):** Coarse binary season/schedule step flags (`month in {6,7,8}` / `{12,1,2}`, `is_business_hour`) compete with native `hour`/`dayofweek` splits under greedy 300-tree `BasicModel` and create harsh step discontinuities across modulo-4 held-out month boundaries without smooth calendar resolution.
5. **Why `C06` (LOMO target stats) was rejected (`+0.034367`, `0/4` meters):** Penalty scales monotonically with meter seasonality: `M0 (+0.001044) << M1 (+0.035618) < M2 (+0.060668) < M3 (+0.125255)`. Because LightGBM already partitions `building_id` natively as a categorical, static building means are redundant; moreover, under **strict leakage-free LOMO** (`block_ids != m`), excluding a peak winter month shifts `te_bldg_mean` downward on winter training rows relative to summer rows (anti-correlated shift vs true seasonal target), while full-train inference pools all 9 months. This validates why `G3`-verified LOMO cross-fitting + controlled ablation is essential (a leaky naive encoder would falsely inflate CV).
6. **Steam `M2` slight regression in `C07` vs `C02` (`+0.004253`):** Likely due to fixed `n_estimators=300` without feature subsampling (`colsample_bytree=1.0`) spread over 52 correlated weather/meta features vs 19 in `C02`. Higher-capacity tuned `LGBMModel`/`CatBoostModel` (`colsample_bytree=0.8`, early stopping) in Task D should resolve this. No unrequested `C07` overwrite was performed; an optional diagnostic check (`C07_no_C03`/`C07_no_C04`) can be run only if Coordinator deems worthwhile.
7. **`all_rows` RMSLE in `C07` (`1.083598`) vs `C02` (`1.081218`):** Expected difference on the `348,560` masked Site 0 `meter 0` `< 2016-05-21` erroneous-zero rows (better true-load predictions lie farther above bogus zeros).
8. **`src/features.py` default kwargs:** Left untouched (all 6 groups default `True`) per `#40` to preserve the `G3`-verified code fingerprint; `results/selected_features.json` cleanly passes `C07` (`52` cols) to `src/pipeline.py` / Task D. (Freezing `FeatureBuilder()` constructor defaults to `C07` is only recommended if Coordinator approves a follow-up `G3` re-check.)

---

## 5. Cache, Lock & Artifact Verification

- **`logs/.heavy_job.lock`:** Confirmed **absent / released** on exit.
- **Total `data/cache/` disk usage:** **`2.3774 GiB` (`2,552,733,920 B`)** (`<= 25.0 GiB` **PASS**):
  - `data/cache/full/`: `2.2477 GiB` (incl. `weather_features.parquet`: **`17.35 MiB`**, `420,864` rows, `16` sites, `2016-01-01 00:00:00 -> 2018-12-31 23:00:00`, fp `78a7292e70b4`)
  - `data/cache/smoke/`: `0.0922 GiB`
  - `data/cache/standard/`: `0.0375 GiB`
- **All 8 full manifests (`artifacts/manifests/C0{0..7}_full.json`):** Verified `status == "PASS"`, `profile == "full"`, `rows.total == 20,216,100`, `rows.masked_kept == 19,867,540`, `cleaning_summary.total_removed_across_folds == 1,301,961`, pooled-from-meters RMSLE matches `rmsle_masked` within `<1e-12`, and rounded `ablation_C.csv` matches within `<=1e-9`.
- **Artifacts produced:**
  - `results/ablation_C.csv` (exact 7-col contract schema, 8 rows `C00`–`C07`)
  - `results/ablation_C_details.csv` (37 cols, 8 rows `C00`–`C07`)
  - `results/selected_features.json` (canonical 16 `#30` keys + provenance, `C07`, `52` cols)
  - `artifacts/manifests/C0{0..7}_full.json` & `artifacts/manifests/feature_schema_full.json`
  - `results/ablation_C_smoke.csv`, `results/ablation_C_smoke_details.csv`, `results/selected_features_smoke.json`
  - `artifacts/manifests/C0{0..7}_smoke.json` & `artifacts/manifests/feature_schema_smoke.json`
  - `data/cache/{smoke,full}/weather_features.parquet` (+`.meta.json`) & `data/cache/{smoke,full}/checkpoints/task_C/`
  - `logs/workers/feature-eng/w2_full_task_c.md` (this file)
