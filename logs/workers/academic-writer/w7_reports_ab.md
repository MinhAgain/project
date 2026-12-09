# W7-REPORTS-AB — Task A & Task B Integrated Reports + Historical PNG Copies

- **Task ID:** `W7-REPORTS-AB` | **Role:** `academic-writer` | **Resource class:** `LIGHT` (zero heavy compute; `logs/.heavy_job.lock` untouched) | **Gate:** `G10 prep`
- **Dependencies:** `W1-PREP-AND-FULL-AB` (`#38`), `W0-AB-AUDIT` (`#5`), `W0-SITE-EDA` (`#12`), `DECISIONS.md` (`DEC-001`–`DEC-021`), `PROJECT_CONTRACT.md` (L284–308).
- **Hygiene:** Zero PNG/JPG files opened via `read_file` (headers validated via Python `struct` `IHDR`). Originals in `task_A/`, `task_B/`, and `results/historical/` remain 100% untouched. Deferred reports (`task_C.md`, `task_D.md`, `final_report.md`, `presentation.md`, `defense_guide.md`) not created yet.

---

## 1. Deliverables Created / Copied (Allowed Writes Only)

| Artifact | Lines / Count | Size (Bytes) | Summary |
|---|---:|---:|---|
| `reports/task_A.md` | **262 lines** | `39,885` B | Exact 7-section contract Vietnamese template; separates Historical `A00–A09` (`results/historical/ablation_A_historical.csv`), Reproduced Full 20.2M CV (`A00=1.011990`, `A09=1.006462` from `results/ablation_A*.csv`), and isolated `smoke` profile; 16-site UTC peak/offset table (`train==test==combined`, `PEAK=14` vs `15` sensitivity, `DEC-019` anonymized without unverified city labels); 85 shifted boundary site-hours & `DEC-017` transductive assumption; circular wind interpolation; `DEC-020` rain-only `NaN` precip on Sites 7/11/15; `sklearn 1.5.2` `IterativeImputer(keep_empty_features=True)` + `KNNImputer` stride bug caught & fixed via `active_cols`; 6 embedded figures (`A_*.png` × 4 + `E_timezone_alignment.png` + `E_missingness_metadata_weather.png`). |
| `reports/task_B.md` | **276 lines** | `34,399` B | Exact 7-section contract Vietnamese template; separates Historical 9-run ablation (`B00, B01, B02a/b, B03a/b, B04a/b, B05` from `results/historical/ablation_B_historical.csv` — notes explicitly no `B06–B08` exist and `B05b` is unrun in registry), Reproduced Full 20.2M CV (`B00=1.017312`, `B01=0.951664`, `B03a=0.947184`, `B05=0.947198` with regenerated `ablation_B_details.csv`, `0.000000` diff on `B00/B03a/B05`), and isolated `smoke` profile; `DEC-014` `B00` vs `A00`/`A09` gap table (`BasicFeatures` 7 cols vs `AFeatures` 14/18 cols, never sum deltas); `B05 = C00` anchor rationale vs `B03a` (`-0.000014`); exact full-2016 & 4-fold removal count (`433,987 / 20,216,100 = 2.1467%`, `Δ = 0` vs `sum(folds)/3`); 16-site × 4-meter breakdown; seasonal zero (`<=168h`) & Site 8 `24h` flatline protection; rejected `B02a/b` & `B04a/b`; verified 6-row micro-check (`building_id=45`, `2016-05-20 18:00..23:00`, `3,983` non-zeros + `6` zeros = `3,989`); all 7 embedded `B_*.png` figures. |
| `reports/figures/A_*.png` | **4 files** | `813,291` B | Copied via `cp -p` from `task_A/reports/figures/`: `A_ablation_results.png`, `A_building_missing_and_imputation.png`, `A_timezone_alignment.png`, `A_weather_missing_heatmap.png`. |
| `reports/figures/B_*.png` | **7 files** | `4,101,560` B | Copied via `cp -p` from `task_B/reports/figures/`: `B_ablation_and_removal.png`, `B_before_after_heatmap.png`, `B_eda_heatmap_meter{0,1,2,3}.png`, `B_eda_zero_seasonality.png`. |
| `logs/workers/academic-writer/w7_reports_ab.md` | this log | — | Verification record & evidence notes. |

*(Total PNGs now in `reports/figures/`: **14** = 4 `A_*` + 7 `B_*` + 3 pre-existing `E_missingness_metadata_weather.png`, `E_timezone_alignment.png`, `P_pipeline_architecture.png`.)*

---

## 2. Verification Evidence (All `exit 0`, `0` Errors)

1. **Byte-identical figure copy (`cmp -s`):** `11 OK, 0 FAIL` across all 4 `task_A/reports/figures/*.png` and 7 `task_B/reports/figures/*.png`.
2. **Initial granular CSV-vs-Markdown + JSON + arithmetic + IHDR verifier:** `542` individual assertions (`0` errors) covering exact 7 `## ` contract headings in order, all 10 tables in `reports/task_A.md`, all 10 tables in `reports/task_B.md`, `wave0_site_metadata_summary.json` 16-site timezone audit, `ablation_{A,B}_historical.csv`, `ablation_{A,B}.csv`, `ablation_{A,B}_details.csv`, `ablation_{A,B}_smoke.csv`, cross-experiment deltas (`B00−A00`, `B00−A09`, `B05−A09`, `B05−B00`, `A09−A00`), 16-site `B05` sum (`433,987`), 4-fold outer-train sum (`1,301,961 / 3 = 433,987`), 6-row micro-check (`344,577 + 3,983 = 348,560`, `344,571 + 3,989 = 348,560`, `429,998 + 3,989 = 433,987`), and PNG `IHDR` dimensions matching captions.
3. **Historical per-meter & `DEC-019` check:** `84` checks (`0` errors) confirming verbatim match of historical per-meter tables (`A00–A09`, `B00–B05`) against `results/historical/task_{A,B}_historical.md`, plus zero unverified city/country claims in `reports/task_A.md`.
4. **Post-edit consolidated verifier (after syncing smoke `peak_ram_gib` to exact CSV values):** `PASS 217/217 grouped assertions | ERRORS 0` (`reports/task_A.md`: `262` lines, `39,885` B; `reports/task_B.md`: `276` lines, `34,399` B).

---

## 3. Two Subtle Discrepancies Caught & Handled Cleanly

1. **Historical Task B naming (`B00–B05` = 9 rows, no `B06–B08`):** Assignment brief referenced `B00–B08`, while `results/historical/ablation_B_historical.csv` actually holds **9 rows**: `B00, B01, B02a, B02b, B03a, B03b, B04a, B04b, B05` (with `B05b` defined unrun in `src/cleaning.py:ABLATION_REGISTRY`). Included all 9 true rows with an explicit note and zero fabrication.
2. **Smoke `peak_ram_gib` precision mismatch (`#38` prose vs `*_smoke_details.csv`):** `#38` rounded/summarized smoke B peak RSS as `0.45 / 0.45 / 0.46 / 0.48 GiB`, whereas `results/ablation_B_smoke_details.csv` records **`0.3685 / 0.4023 / 0.4521 / 0.4764 GiB`** (and `ablation_A_smoke_details.csv` records **`0.6579 / 0.7982 GiB`**). Updated both reports' isolated smoke tables to match `results/ablation_{A,B}_smoke_details.csv` verbatim to 4 decimals and re-verified.
