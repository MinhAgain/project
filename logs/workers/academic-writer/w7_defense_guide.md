# W7-DEFENSE-GUIDE — Structured Vietnamese Defense Guide (36 Q&A)

- **Task ID:** `W7-DEFENSE-GUIDE` (`#68`) | **Role:** `academic-writer` | **Resource class:** `LIGHT` (pure markdown writing; `logs/.heavy_job.lock` untouched while `ml-eng` runs `W5-FULL-TRAIN-PREDICT`) | **Gate:** `G10 prep`
- **Dependencies:** `W7-REPORTS-AB` (`#46`), `W7-REPORT-C` (`#52`), `W7-REPORT-D-AND-FIGS` (`#67`).
- **Hygiene:** Zero changes to `reports/task_{A..D}.md`, `reports/_generated_tables.md`, `results/`, `src/`, `scripts/`. Deferred `reports/final_report.md` and `reports/presentation.md` remain uncreated pending `W5-FULL-TRAIN-PREDICT`. Zero fabricated Kaggle LB scores, prior-group scores, model binary sizes, or submission SHA-256 hashes (explicitly cross-referenced to `reports/final_report.md`).

---

## 1. Deliverable Summary

- **File:** `reports/defense_guide.md` (**`299` lines**, **`64,244` bytes**)
- **Structure:** **10 thematic sections** (`## 1.` .. `## 10.`) + **36 consecutive Q&As (`Q1`–`Q36`)** (exceeds Master Prompt §12 minimum of `>= 30`), plus quick roadmap table and **10-row *Quick Trap-Answers Cheat Sheet***.
- **Per-Q&A format (36/36 verified):**
  - **(a)** Câu hỏi phản biện thực tế
  - **(b)** Trả lời ngắn gọn 20–30 giây
  - **(c)** Cơ chế toán học / bằng chứng số liệu thực + tệp nguồn
  - **(d)** Lỗi trả lời cần tránh *(red flag)*
- **Thematic coverage:**
  1. Metric, `log1p` & native units (`Q1–Q4`: RMSLE vs RMSE, why no `+(1/2)σ²` Jensen adjustment for RMSLE, additive vs multiplicative asymmetry `y=100, p=50/150/200`, Site 0 `kBTU × 0.293071` EDA-only)
  2. Per-meter modeling & dataset structure (`Q5–Q7`: 4 separate models `M0=59.66%..M3=6.25%`, no constant `meter` column `DEC-018`, `test.csv` site-block timestamp inversion at `row_id=2,260,080` & `first_pair_inv=129`)
  3. Task A (`Q8–Q11`: `14 - peak_utc` & `PEAK=14 vs 15`, 16/16 invariance, 85 shifted boundary site-hours & `DEC-017` transductive disclaimer, circular wind, `DEC-020` Sites 7/11/15 NaN-as-dry `precip_depth_1_hr`, MICE & `sklearn 1.5.2` `keep_empty_features=True` catch)
  4. Task B (`Q12–Q16`: `B05` `0.947198` vs `B03a` `0.947184`, `NO_B` `all_rows=0.813198` memorization trap, seasonal zero `<=168h` & Site 8 `24h` protection, `dt != 1h` gap break + `0` full-2016 truncation discrepancy + rejected Hampel/flatline, 6-row `building_id=45` micro-check, `B00` vs `A00`/`A09` gap)
  5. Task C (`Q17–Q22`: Magnus–Tetens RH / Steadman BoM AT / `hdd_hourly` `°C·h` @ `18.3 °C` vs daily `sum/24`, trailing `center=False` `ddof=0` rolling before chunking, `DEC-019` drop unverified holidays, `C05` reject & `C02` interpolation caveat, `C06` strict LOMO monotonic seasonal penalty + `ln(9/8)` shift vs naive leaky encoding, Hybrid `FeatureBuilder` `DEC-007` + `G3 PASS` `27/27` + why no target lag)
  6. Task D (`Q23–Q27`: LightGBM vs CatBoost vs sparse Ridge, `csr_matrix` `float32` + `lsqr` + no Hampel `DEC-013`, `standard` 297 intact buildings vs random row sampling, `D04 M0` early-stopping diagnostic `F0=36/F1=175` on unmasked Site 0 zeros, `D02` speed probe `0.795 s/iter` & `D05` `-0.079515` jump beating `D00` on `M3`)
  7. Ensemble, `DEC-022` & LOCO (`Q28–Q30`: log-space simplex vs `D06_EQUAL`, `D06_SELCV` `0.801895` vs `D06_CF` `0.802803` optimism gap `+0.000909` + `DEC-022` `18→11` fits retaining all 3 families on `M3`, LOCO marginal impact & non-additivity)
  8. CV design, temporal holdout & Kaggle gap (`Q31–Q33`: modulo-4 CV rationale, `reference_cv` vs `selection_cv` vs `independent`, `T1–9→T10–12` `1.032539` `+0.229735` unrounded gap & non-fabrication of Kaggle LB)
  9. Prior group comparison & limitations (`Q34–Q35`: fair apples-to-apples caveats without fabricating prior scores, 5 evidence-backed limitations)
  10. Systems engineering & cheat sheet (`Q36`: M1 Pro 16 GiB RAM budget `<=6.2427 GiB`, `HeavyJobLock`, 6 P-cores, atomic 1M chunking, `118 passed` pytest, macOS `ru_maxrss` bytes) + 10-row trap cheat sheet.

---

## 2. Verification Evidence (`exit 0`, `0` Errors)

- **Initial check caught 3 minor precision items:** rounded `0.4963 / 0.4856` → updated to exact 6-decimal `0.496349 / 0.485590` in Q26; rounded `1.032539 - 0.802803 = +0.229736` → updated to exact full-precision difference **`+0.229735`** (`1.03253868 - 0.80280339`) in Q33.
- **Post-edit rerun (`OMP_NUM_THREADS=1`):** **`Q&As=36 | H2s=10 | lines=299 | bytes=64244 | PASS 221/221 | ERRORS 0`**.
- **Scope verification:** `reports/task_{A,B,C,D}.md` and `_generated_tables.md` byte sizes unchanged; `final_report.md` and `presentation.md` absent; `0` 64-hex hashes in `defense_guide.md`.
