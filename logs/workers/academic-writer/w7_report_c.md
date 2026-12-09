# W7-REPORT-C — Task C Integrated Report & Figure Generation

- **Task ID:** `W7-REPORT-C` (`#49`) | **Role:** `academic-writer` | **Resource class:** `LIGHT` (`OMP_NUM_THREADS=1`, zero heavy compute; `logs/.heavy_job.lock` untouched while `ml-eng` runs `W3-TASK-D-BASE`) | **Gate:** `G10 prep`
- **Dependencies:** `W2-FULL-TASK-C` (`#47`), `W2-QA-VERIFY-G3` (`#29`), `DECISIONS.md` (`DEC-004`, `DEC-007`, `DEC-017`, `DEC-019`, `DEC-020`), `PROJECT_CONTRACT.md` §6 (L284–308).
- **Hygiene:** Zero PNG/JPG files opened via `read_file` (verified via Python `struct` `IHDR`). `reports/task_A.md` (`39,885 B`), `reports/task_B.md` (`34,399 B`), `results/`, `src/`, `scripts/`, `task_A/`, `task_B/` all strictly untouched.

---

## 1. Deliverables Produced (Allowed Writes Only)

| Artifact | Lines / Dims | Size (Bytes) | Details |
|---|---:|---:|---|
| `reports/task_C.md` | **210 lines** | `33,635` B | Exact 7-section contract Vietnamese template (`PROJECT_CONTRACT.md` L296–303). Includes exact equations & constants verified against `src/features.py` (Magnus–Tetens `RH` Alduchov & Eskridge 1996 `17.625/243.04`, Steadman 1994 BoM `AT` `17.27/237.7`, `DPD`, `hdd_hourly`/`cdd_hourly` in `°C·h` @ `18.3 °C` = `65 °F` vs daily `sum/24`, circular wind, leap-year-aware `doy_{sin,cos}` LUT `366` vs `365`, 11 strictly trailing `center=False` / `ddof=0` rolling features, `DEC-017` transductive weather disclaimer); `DEC-019` rationale for dropping unverified country public holidays (0 holiday cols in `C05`); `DEC-020` retention of all 4 Task A `*_missing` flags (incl. `precip_depth_1_hr_missing` for Sites 7/11/15); Hybrid `FeatureBuilder` (`DEC-007`: Rule 0 AST-verified, explicit `block != b` LOMO + two-pass centered variance, 32-byte BLAKE2b + `hmac.compare_digest`, `freeze_for_inference`/`__getstate__` stripping 6/6 transient keys, `G3 PASS` `27/27`); exact 12-decimal `C00 == B05` parity table (`0.947197953759`); full `C00–C07` ablation table (`20.2M` rows, M0–M3, F0–F3, `Δ vs C00`, `C07 vs C02`, runtime `48.126m`, peak RSS `3.7108 GiB`); separate isolated `SMOKE` table; scientific analysis of `C02` (`-0.104281` + modulo-4 month interpolation caveat), `C05` reject (`+0.024228`), `C06` reject (`+0.034367`, monotonic seasonal penalty `M0 +0.001044 << M1 +0.035618 < M2 +0.060668 < M3 +0.125255` + `te_bldg_log_count` `ln(9/8) ≈ +0.1178` shift), and `C07` selection (`52` cols, `0.837973`, `Δ_C00=-0.109225`, `Δ_C02=-0.004944`, slight `M2 +0.004253` fixed-300-tree note); embedded `figures/C_feature_ablation.png`. |
| `reports/figures/C_feature_ablation.png` | **`2030 × 796 px`** (`150×150` DPI) | `159,542` B | SHA-256 `f7abcbd6e3b9`. Generated from actual full `results/ablation_C*.csv` via `scripts.generate_report --profile full --figures-only --threads 1`. |
| `reports/figures/E_site0_and_seasonal_zeros.png` | **`1873 × 796 px`** (`150×150` DPI) | `253,232` B | SHA-256 `a57963b12d78` (`a57963b12d78`). Generated cleanly alongside in the same run (labeled smoke subset scope). |
| `logs/workers/academic-writer/w7_report_c.md` | this log | — | Verification record. |

---

## 2. Verification Evidence (All `exit 0`, `0` Errors)

1. **Figure generation command:**
   ```bash
   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg \
     .venv/bin/python -m scripts.generate_report --profile full --figures-only --threads 1
   ```
   - **Result:** `elapsed=2.52s`, `peak_rss=0.659 GiB`, `avail_ram=4.36 GiB`.
   - **Generated/verified OK (5):** `P_pipeline_architecture.png` (`331,588 B`, identical size), `E_missingness_metadata_weather.png` (`180,393 B`, identical size), `E_timezone_alignment.png` (`357,222 B`, identical size), `E_site0_and_seasonal_zeros.png` (`1873×796`, `253,232 B`), **`C_feature_ablation.png` (`2030×796`, `159,542 B`)**.
   - **Skipped cleanly as `NOT RUN` (6):** `D_model_ablation.png`, `P_pipeline_ablation.png`, `P_meter_fold_heatmap.png`, `P_ensemble_weights.png`, `P_feature_importance.png`, `P_error_analysis_residuals.png`.
   - *(Total PNGs now in `reports/figures/`: **16** = 4 `A_*` + 7 `B_*` + 1 `C_*` + 3 `E_*` + 1 `P_*`.)*

2. **Automated CSV/JSON/Manifest-vs-Markdown + IHDR verifier (`OMP_NUM_THREADS=1`):**
   - **Parsed:** `7` tables in `reports/task_C.md` (`210` lines, `33,635 B`).
   - **Result:** **`TOTAL CHECKS: 378 | PASS: 378 | ERRORS: 0`**.
   - Verified: exact 7 `## ` contract headings in order; `C00 == B05` 12-decimal manifest parity (`<=1e-12`); `results/ablation_C.csv` & `results/ablation_C_details.csv` (`rmsle`, `rmsle_all_rows`, `pooled_oof_rmsle`, `delta_vs_base`, `meters_improved/not_worse`, `significant_0005`, `decision`, `runtime_min`, `runtime_sec`, `peak_ram_gib`, `M0–M3` + `Δ`, `C07−C02`, `F0–F3` + `Δ`); `results/ablation_C_smoke_details.csv` (`SMOKE` table); `results/selected_features.json` (`C07`, `52` cols, `accepted/rejected` groups, `categorical_cols`, scores); formula constants & required technical tokens; `C_feature_ablation.png` valid PNG `IHDR` `2030×796` matching caption; `reports/task_A.md` (`39,885 B`) and `reports/task_B.md` (`34,399 B`) unchanged.
