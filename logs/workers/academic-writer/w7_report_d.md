# W7-REPORT-D-AND-FIGS — Task D Report, Synced Tables & Phase 03/04 Figures

- **Task ID:** `W7-REPORT-D-AND-FIGS` (`#65`) | **Role:** `academic-writer` | **Resource class:** `LIGHT` (`OMP_NUM_THREADS=1`, zero heavy compute; `logs/.heavy_job.lock` untouched while `ml-eng` runs `W5-FULL-TRAIN-PREDICT`) | **Gate:** `G10 prep`
- **Dependencies:** `W3-TASK-D-BASE` (`#53`, `G4 PASS` `#56`), `W3-TASK-D-TUNE` (`#57`, `G5-partial PASS` `#62`), `W4-INTEGRATED-EVAL` (`#63`), `DECISIONS.md` (`DEC-006`, `DEC-008`, `DEC-009`, `DEC-010`, `DEC-011`, `DEC-013`, `DEC-018`, `DEC-022`), `PROJECT_CONTRACT.md` §6.
- **Hygiene:** Zero PNG/JPG files opened via `read_file` (headers inspected via Python `struct` `IHDR`). `reports/task_{A,B,C}.md` (`39,885` / `34,399` / `33,635` B), `results/`, `src/`, `scripts/`, `task_{A,B}/` all strictly untouched.

---

## 1. Deliverables Produced (Allowed Writes Only)

| Artifact | Lines / Dims | Size (Bytes) | SHA-256 `[:12]` / Notes |
|---|---:|---:|---|
| `reports/task_D.md` | **255 lines** | `36,538` B | Exact 7-section contract Vietnamese template (`PROJECT_CONTRACT.md` L296–303), `10` verified tables, `5` embedded figures. |
| `reports/_generated_tables.md` | synced tables | `28,189` B | Generated & consistency-checked via `scripts.generate_report --profile full` (`blocks=18, cells=839, pngs=21, errors=0`). |
| `reports/figures/D_model_ablation.png` | **`2007 × 782 px`** (`150 DPI`) | `143,345` B | `b4faefee00fd` — full `ablation_D*.csv` (`D00–D06`). |
| `reports/figures/P_ensemble_weights.png` | **`1798 × 866 px`** (`150 DPI`) | `123,040` B | `f72ca87aac4f` — `ensemble_weights.json` (`DEC-022` `thr=0.005`, 11 active fits). |
| `reports/figures/P_meter_fold_heatmap.png` | **`1836 × 1083 px`** (`150 DPI`) | `172,534` B | `75dd78c7c3d2` — `cv_results.csv` (Model × Meter & Model × Fold). |
| `reports/figures/P_pipeline_ablation.png` | **`1754 × 769 px`** (`150 DPI`) | `95,112` B | `c7a3cf0c23b2` — `ablation_pipeline.csv` (`FINAL` vs `NO_A/B/C/D`). |
| `reports/figures/P_error_analysis_residuals.png` | **`1879 × 1410 px`** (`150 DPI`) | `271,473` B | `eb644797b094` — `error_analysis_full.json` + `error_by_{site,primary_use,month}.csv`. |
| `logs/workers/academic-writer/w7_report_d.md` | this log | — | Verification record. |

*(Total PNGs in `reports/figures/`: **21** = 4 `A_*` + 7 `B_*` + 1 `C_*` + 1 `D_*` + 3 `E_*` + 5 `P_*`. Deferred `P_feature_importance.png` cleanly skipped as `NOT RUN` pending full-2016 `scripts/train.py`.)*

---

## 2. Contents Covered in `reports/task_D.md`

- Exact 3 model families (`LGBMModel`, `CatBoostModel` w/ CPU `M0` fold-0 speed probe `0.795 s/iter` & `allow_writing_files=False`, sparse `float32 csr_matrix` `RidgeModel`/`Ridge` w/ NO Hampel per `DEC-013`) + `EnsembleModel` (`DEC-018`, `DEC-022`).
- Bounded persistent Optuna screening on `standard` (`5,475,543` rows, `297` buildings, `C07` 52 cols, sequential `n_jobs=1`, SQLite DBs): `D04` LGBM **19 trials (`16` complete / `3` pruned / `0` fail)** + `D05` CatBoost **12 trials (`12` complete / `0` pruned / `0` fail)**, seeded `t0`, winning per-meter hyperparameter tables.
- Full `20,216,100`-row `D00–D06` table + `cv_results.csv` blending comparison (`D06_EQUAL=0.858975`, `D06_SELCV=0.801895` optimistic, `D06_CF` raw `0.802827`, **`D06_CF` pruned `0.802803`**, optimism gap `+0.000909`), exact `D00 == C07 = 0.837973063965` parity, `best_iteration` lists/means, honest `protocol_tag` labels, peak RSS `<= 6.2427 GiB`, total CV runtime `205.342m` (`12,320.517s`).
- Textbook diagnostic of `D04 M0` early stopping (`F0=36, F1=175` on unmasked Site 0 zero-error `X_val` rows vs `F2=491, F3=647` beating `D01`) + `D05` CatBoost jump (`-0.079515` vs `D02`, beating `D00` on `M3`: `1.325798` vs `1.333137`).
- Both `raw_unpruned_weights` (`18` active) and `DEC-022` `pruned_weights` (`11` active, `thr=0.005`, `-38.9%` fits, `M3` retaining all 3 model families: LGBM `75.61%`, CatBoost `23.26%`, Ridge `1.13%`).
- Integrated evaluation summaries: LOCO `FINAL` vs `NO_A/B/C/D` (all 4 `component_helpful`, highlighting `NO_B` `all_rows=0.813198` memorization trap & confounders), `T1–9 → T10–12` `DIAGNOSTIC` temporal holdout (`1.032539` pooled, `M0=0.591731`, fixed `round(mean_cv_best_iter)`, `independent=false`), and streaming error analysis highlights (quantiles, Site 14/7/10 vs 4/3/12, Tech/Healthcare vs Parking, Oct `1.0635`, unbiased worst vs median vs best series).
- Separate isolated `SMOKE` table (`D00–D06` from `results/ablation_D_details_smoke.csv`, incl. `D06=0.866205`).

---

## 3. Verification Evidence (All `exit 0`, `0` Errors)

1. **`scripts.generate_report --profile full --threads 1`:** `elapsed=3.48s`, `peak_rss=0.683 GiB`, `avail_ram=7.16 GiB` — `10/11` PNGs OK (`5` new Phase 03/04 PNGs), `1` cleanly skipped (`P_feature_importance.png` `NOT RUN`), wrote `reports/_generated_tables.md` (`28,189 B`).
2. **`scripts.generate_report --profile full --tables-only --check-consistency --threads 1`:** **`[CHECK:PASS] blocks=18 cells=839 pngs=21 errors=0`** (`0.04s`, `peak_rss=0.201 GiB`).
3. **Custom CSV/JSON/Optuna-vs-Markdown + IHDR verifier (`OMP_NUM_THREADS=1`):** Parsed `10` tables from `reports/task_D.md` (`255` lines, `36,538 B`) → **`TOTAL CHECKS: 481 | PASS: 481 | ERRORS: 0`**. Confirmed `reports/task_{A,B,C}.md` unchanged (`39,885` / `34,399` / `33,635` B).
