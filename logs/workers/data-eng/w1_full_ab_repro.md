# Wave 1 Cache Preparation & Full Task A/B Reproduction (`W1-PREP-AND-FULL-AB`)

- **Task ID**: `W1-PREP-AND-FULL-AB` | **Role**: `data-eng` | **Gate**: `G1` | **Resource class**: `HEAVY` (exclusive `logs/.heavy_job.lock`, released cleanly on exit)
- **Runtime Environment**: macOS `26.0.1` (`arm64`, Apple M1 Pro `8P+2E`, `16.0 GiB` unified RAM), `.venv/bin/python` `3.12.4`, `lightgbm==4.7.0` (`libomp 23.1.7`), `pandas==2.2.3`, `numpy==1.26.4`, `pyarrow==19.0.1`, `scikit-learn==1.5.2`.
- **Thread & Backend Caps**: `OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 NUMEXPR_NUM_THREADS=6 MPLBACKEND=Agg` + explicit `n_jobs=6` inside thin `_ThreadCappedBasicModel` wrappers (`src/common.py` kept **100% verbatim**).
- **Code changes**: None (`0` source/script fixes required during execution). Git commits untouched (`main` uncommitted). `results/historical/`, `task_A/`, `task_B/`, and raw CSVs untouched.

---

## 1. Smoke CLI Isolation Check (Step 1)

Executed before any full run:
- `.venv/bin/python -m scripts.task_A --profile smoke --exps A00,A09` (`n_estimators=30, threads=2`)
- `.venv/bin/python -m scripts.task_B --profile smoke --exps B00,B01,B03a,B05` (`n_estimators=30, threads=2`)

| Profile | Exp | Masked RMSLE | All-Rows RMSLE | Delta vs Base | Decision | Runtime (min) | Peak RSS (GiB) |
|---|---|---:|---:|---:|---|---:|---:|
| `smoke` | `A00` | `1.172084` | `1.292301` | `0.000000` | `baseline` | `0.082` | `0.66` |
| `smoke` | `A09` | `1.162055` | `1.282428` | `-0.010029` | `accept` | `0.082` | `0.80` |
| `smoke` | `B00` | `1.166465` | `1.294941` | `0.000000` | `baseline` | `0.074` | `0.45` |
| `smoke` | `B01` | `1.032697` | `1.482048` | `-0.133768` | `accept` | `0.063` | `0.45` |
| `smoke` | `B03a` | `1.032616` | `1.481983` | `-0.133849` | `accept` | `0.066` | `0.46` |
| `smoke` | `B05` | `1.032697` | `1.482048` | `-0.133768` | `accept` | `0.067` | `0.48` |

Verified strictly isolated: wrote ONLY `results/ablation_{A,B}_smoke*.csv` and `artifacts/manifests/{A,B}*_smoke.json`; `results/ablation_{A,B}.csv` did not exist prior to full runs, and `results/historical/*` remained `mode 0444` untouched.

---

## 2. Deterministic Parquet Caches (Step 2)

All three profiles built sequentially with zero random row sampling (full 2016 contiguous hourly series preserved per building):

| Profile | Fingerprint (`[:12]`) | Sites | Buildings | Train Total | M0 | M1 | M2 | M3 | Parquet Cache (GiB) | Runtime (s) | Peak RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `smoke` | `ea38adbac138` | 4 | `32` | `608,203` | `270,590` | `197,186` | `70,230` | `70,197` | `0.0116` | `44.32` | `0.8199` |
| `standard` | `d1c6f71b4fde` | 16 | `297` | `5,475,543` | `2,533,641` | `1,439,416` | `876,864` | `625,622` | `0.0375` | `37.07` | `0.8456` |
| `full` | `0de5bfa2490e` | 16 | `1,449` | `20,216,100` | `12,060,910` | `4,182,440` | `2,708,713` | `1,264,037` | `0.1219` | `42.07` | `1.3152` |

- **Disk usage before full OOF checkpoints**: `212,890,689` B (**`0.1983 GiB`**).
- **Disk usage after full Task A & B OOF checkpoints**: `1,183,339,079` B (**`1.1021 GiB`** — `full` `1.0G`, `smoke` `41M`, `standard` `40M`). **PASS** vs `<= 25.0 GiB` policy cap (`4.4%` of budget).

---

## 3. Full Reproduction vs Historical Comparison (`20,216,100` rows, 4-fold month CV, `n_estimators=300`)

### 3.1 Overall Masked, All-Rows & Delta Comparison

| Exp | Features | Hist Masked | Repro Masked (Pooled OOF) | Δ (Repro−Hist) | Hist All-Rows | Repro All-Rows | Δ All-Rows | Hist Δ vs Base | Repro Δ vs Base | Decision (`DEC-004`) | Hist Min | Repro Min | Peak RSS (GiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`A00`** | `AFeatures` (14) | `1.011991` | `1.011990` | **`-0.000001`** | `1.058076` | `1.058077` | `+0.000001` | `0.000000` | `0.000000` | `baseline` | `14.00` | **`4.834`** | `3.3634` |
| **`A09`** | `AFeatures` (18) | `1.006458` | `1.006462` | **`+0.000004`** | `1.052719` | `1.052721` | `+0.000002` | `-0.005533` | `-0.005528` | `accept` (4/4, sig) | `13.28` | **`5.161`** | `3.3634` |
| **`B00`** | `BasicFeatures` (7) | `1.017312` | `1.017312` | **`0.000000`** | `1.067770` | `1.067771` | `+0.000001` | `0.000000` | `0.000000` | `baseline` | `7.56` | **`4.449`** | `2.8656` |
| **`B01`** | `BasicFeatures` (7) | `0.951666` | `0.951664` | **`-0.000002`** | `1.167404` | `1.167403` | `-0.000001` | `-0.065646` | `-0.065648` | `accept` (4/4, sig) | `8.01` | **`4.650`** | `2.8656` |
| **`B03a`** | `BasicFeatures` (7) | `0.947184` | `0.947184` | **`0.000000`** | `1.164176` | `1.164176` | `0.000000` | `-0.070128` | `-0.070128` | `accept` (4/4, sig) | `8.37` | **`5.080`** | `2.8656` |
| **`B05` (`=C00`)** | `BasicFeatures` (7) | `0.947198` | `0.947198` | **`0.000000`** | `1.165051` | `1.165051` | `0.000000` | `-0.070114` | `-0.070114` | `accept` (4/4, sig) | `8.44` | **`5.142`** | `2.9440` |

> **Baseline relationship (`DEC-014`):** `B00` (`1.017312`) uses 7-col `BasicFeatures` on A09 data without cleaning (`+0.010850` vs `A09` `1.006462`, which used 18-col `AFeatures`). **`B05` (`0.947198`) = `A09 + B05 + BasicFeatures` == integrated `C00` baseline anchor** for Task C. Do NOT sum Task A and Task B deltas directly.

### 3.2 Per-Meter Masked RMSLE (`M0–M3`, Reproduced vs Historical)

| Exp | M0 Repro *(Hist / Δ)* | M1 Repro *(Hist / Δ)* | M2 Repro *(Hist / Δ)* | M3 Repro *(Hist / Δ)* |
|---|---|---|---|---|
| `A00` | `0.738156` *(0.738160 / -4e-6)* | `1.222273` *(1.222274 / -1e-6)* | `1.364239` *(1.364235 / +4e-6)* | `1.454837` *(1.454837 / 0)* |
| `A09` | `0.735591` *(0.735594 / -3e-6)* | `1.217244` *(1.217222 / +2.2e-5)* | `1.351877` *(1.351878 / -1e-6)* | `1.445240` *(1.445240 / 0)* |
| `B00` | `0.751874` *(0.751874 / 0)* | `1.222530` *(1.222530 / 0)* | `1.361955` *(1.361955 / 0)* | `1.451950` *(1.451950 / 0)* |
| `B01` | `0.588264` *(0.588268 / -4e-6)* | `1.222530` *(1.222530 / 0)* | `1.361955` *(1.361955 / 0)* | `1.451950` *(1.451950 / 0)* |
| `B03a` | `0.584059` *(0.584059 / 0)* | `1.215302` *(1.215302 / 0)* | `1.357736` *(1.357736 / 0)* | `1.450178` *(1.450178 / 0)* |
| `B05` (`=C00`) | `0.584096` *(0.584096 / 0)* | `1.215302` *(1.215302 / 0)* | `1.357736` *(1.357736 / 0)* | `1.450178` *(1.450178 / 0)* |

### 3.3 Per-Fold Masked RMSLE (`F0–F3`, Pooled Across All 4 Meters)

| Exp | Fold 0 `{1,5,9}` | Fold 1 `{2,6,10}` | Fold 2 `{3,7,11}` | Fold 3 `{4,8,12}` | Pooled OOF RMSLE |
|---|---:|---:|---:|---:|---:|
| `A00` | `0.949645` | `1.061580` | `1.019367` | `1.015937` | `1.011990` |
| `A09` | `0.940762` | `1.056997` | `1.016683` | `1.009761` | `1.006462` |
| `B00` | `0.949170` | `1.074168` | `1.036648` | `1.007475` | `1.017312` |
| `B01` | `0.930948` | `1.013750` | `0.938214` | `0.922992` | `0.951664` |
| `B03a` | `0.924608` | `1.010270` | `0.935440` | `0.917613` | `0.947184` |
| `B05` (`=C00`) | `0.924963` | `1.010287` | `0.935140` | `0.917591` | `0.947198` |

*(Row counts for every full experiment: `20,216,100` total, `19,867,540` masked kept, `348,560` excluded by `eval_mask`.)*

---

## 4. Full-2016 `B05` Removal Count vs 4-Fold CV & 6-Row Micro-Check

### 4.1 Full 12-Month Cleaning vs Outer-Train CV Folds

| Meter | Total Rows | `B01` Removed | `B03a` Removed | `B05` Full-12m Removed (`%`) | `B05` 4-Fold Outer-Train `[F0, F1, F2, F3]` | `sum(folds)/3` vs Full-12m |
|---:|---:|---:|---:|---:|---|---:|
| `0` | `12,060,910` | `348,560` | `368,252` | `372,241` (`3.0863%`) | `[241,646, 292,761, 284,543, 297,773]` | `372,241.00` (**Δ = 0**) |
| `1` | `4,182,440` | `0` | `36,741` | `36,741` (`0.8785%`) | `[27,185, 21,985, 26,716, 34,337]` | `36,741.00` (**Δ = 0**) |
| `2` | `2,708,713` | `0` | `21,343` | `21,343` (`0.7879%`) | `[16,967, 13,790, 13,106, 20,166]` | `21,343.00` (**Δ = 0**) |
| `3` | `1,264,037` | `0` | `3,662` | `3,662` (`0.2897%`) | `[2,827, 2,793, 3,218, 2,148]` | `3,662.00` (**Δ = 0**) |
| **Total** | **`20,216,100`** | **`348,560` (`1.7242%`)** | **`429,998` (`2.1270%`)** | **`433,987` (`2.1467%`)** | **sum `1,301,961` / `60,648,300` (avg `325,490.25`/fold)** | **`433,987.00` (exact match vs historical `433,987`!)** |

- Confirmed: on real 2016 ASHRAE under `SITE_ZERO_STRICT` (`max_duration_hours=168` for M1–M3), **zero** net row discrepancy occurred between running `B05` per 9-month outer-train fold vs full 12-month 2016 (`sum(folds)/3 == 433,987.00` identically on all 4 meters). *(Theoretical month-boundary run splitting at `dt != 1h` remains documented as a general limitation per `#7`.)*

### 4.2 Site 0 Meter 0 `< 2016-05-21` 6-Row Micro-Check (`#12` vs `task_B.md` L137)

- Total Site 0, `meter == 0`, `timestamp < 2016-05-21 00:00:00`: **`348,560`** rows = **`344,577`** exact zeros + **`3,983`** positive (`> 0`).
- Under `B03a` alone (`frac_thresholds[0] = 0.80`): removes **`344,571`** zeros and leaves **`3,989`** rows (`3,983` non-zeros + **`6` exact zero rows** — reconciling `3,983` from `#6` vs `3,989` cited in `task_B.md` L137!).
- **Exact identity of all 6 kept zero rows**: **`building_id = 45`** during the 6 recovery hours **`2016-05-20 18:00:00` through `2016-05-20 23:00:00`** (`n_bldg = 102`, `n_zero = 1`, `zero_frac = 1/102 = 0.009804 < 0.80`).
- The 7th and only other hour in the window with `zero_frac < 0.80` is `2016-05-01 19:00:00` (`n_bldg = 102`, `n_zero = 0`, `zero_frac = 0.0`).
- Adding `B01` on top of `B03a` (`B05 = B01 + B03a`) removes those remaining `3,989` rows (`429,998 + 3,989 = 433,987`).

---

## 5. Threading, Performance & RAM Notes (`lightgbm 4.7.0`, ARM64)

- **Important LightGBM 4.7.0 behavior**: Verbatim `src/common.py:BasicModel` omits `n_jobs` (`None`), which triggers LightGBM's `_LGBMCpuCount(only_physical_cores=True) = 10` on M1 Pro (including E-cores, ignoring `OMP_NUM_THREADS=6`; independently confirmed in `#31`).
- **Mitigation without editing `src/common.py`**: `scripts/task_A.py` and `scripts/task_B.py` use `_ThreadCappedBasicModel(..., n_jobs=6)` alongside `OMP_NUM_THREADS=6`. Tiny floating-point differences (`<= 4e-6` overall, `0.000000` on `B00/B03a/B05`) are attributable solely to cross-architecture/version histogram reduction order (`x86_64` Windows vs `arm64` macOS `lightgbm 4.7.0`).
- **System stability**: Zero CPU stalls, zero swap thrashing, `SysAvail` remained `3.36–5.70 GiB` throughout all 6 full 20.2M-row CV runs (peak RSS **`3.3634 GiB`** on Task A, **`2.9440 GiB`** on Task B — both well below the `6.5 GiB` soft budget). Total wall time across all 6 full CV runs: **`29.32 min`** (vs `59.66 min` historical sum — ~2.0× faster).

---

## 6. Generated Artifacts

- **Caches**: `data/cache/{smoke,standard,full}/` (`manifest.json`, raw/prepared weather & building Parquets, `train_base_a09_m{0..3}.parquet`, checkpoints)
- **Full ablation tables (7-col contract + detailed companions)**:
  - `results/ablation_A.csv` & `results/ablation_A_details.csv`
  - `results/ablation_B.csv` & `results/ablation_B_details.csv` *(regenerated missing historical detail schema with reproduced full numbers + fold scores + `b00_vs_c00_relation`)*
- **Smoke ablation tables (isolated)**:
  - `results/ablation_A_smoke.csv` & `results/ablation_A_smoke_details.csv`
  - `results/ablation_B_smoke.csv` & `results/ablation_B_smoke_details.csv`
- **Manifests (`artifacts/manifests/`)**:
  - `{A00,A09,B00,B01,B03a,B05}_smoke.json`
  - `{A00,A09,B00,B01,B03a,B05}_full.json`
- **Non-blocking note**: `qa-verifier` (`#27`) logged 2 `LOW` cosmetic items (`src/data.py:9` stale docstring text `keep_empty_features=True`; `src/evaluation.py:768` `None` format guard in `run_temporal_eval`). Intentionally left untouched during this run so cache/checkpoint `code_fingerprint` hashes remained consistent.
