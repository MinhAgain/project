# Archived Upstream `main` Snapshot (`archive/group_upstream/`)

Verbatim read-only export of all **32 differing or unique files** (`1,315,676` bytes total) from the official group repository `main` branch (`https://github.com/MinhAgain/project.git`) at commit **`6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63`** (`2026-12-09 09:59:06 +0700`).

> **Important Distinction**
> - These files represent the **historical official upstream `main` baseline (`GRP-*`)**, **not** the active execution code or canonical candidate results (`AG-*`) of branch `yuhmad`.
> - Every file below was extracted byte-for-byte via `git show 6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63:<original_path>` and verified (`32/32`) on byte length and SHA-256 against `6c91f1f8`.
> - For `ManhHaHuy06`'s independent earlier Task C commit (`070fa41ca8d7afbff8046656c0dfae0d84afbafe`, merge parent #2 of `6c91f1f8`), see [`../group_upstream_taskC_v1/README.md`](../group_upstream_taskC_v1/README.md) (`GRP0-C00..C06`, 8 verbatim files).
> - Never import from `archive/group_upstream/` in root `src/` or `scripts/`.

---

## 1. Source Provenance

| Attribute | Value |
|---|---|
| **Upstream repository** | `https://github.com/MinhAgain/project.git` (`main`) |
| **Extraction commit** | `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63` (`Replace previous Task C with final Task C and Task D`; tree SHA matches `db58a5be` 100%) |
| **Introducing commits (first-parent)** | `f86797dd07419330cb9dc42bd4d874bc3236b457` (`2026-12-08 23:35:54 +0700`, Task A & B — 11 archived files + 14 `KEEP_UPSTREAM` + initial `.gitignore`) · `db58a5beb8deb7591be00efe97fec6f01c8165ad` (`2026-12-09 09:58:20 +0700`, final Task C & D — 21 archived files + `.gitignore` update) |
| **Git-verified author handle** | `MinhAgain` *(on first-parent of all 47/47 files in `6c91f1f8`; unconfirmed real names/course roles are intentionally left as placeholders per `DEC-P09-07`)* |
| **Archived file counts** | **32 files** = **19** `both` / `KEEP_LOCAL` (upstream originals) + **13** `upstream_only` / `PRESERVE_HISTORICAL` (`1,315,676` bytes total) |
| **Upstream experiment prefix** | `GRP-*` (`37` runs: `GRP-A00..A09`, `GRP-B00..B05`, `GRP-C00..C08`, `GRP-C06b`, `GRP-D00..D06`) |
| **Upstream runtime stack** | Windows `x86_64`, 16 CPU threads, NVIDIA RTX 4060 Laptop 8 GB GPU (CUDA 12.5), `lightgbm 4.7.0`, `catboost 1.2.10`, `optuna 5.1.0`, `numpy 2.5.4`, `pandas 3.1.0`, `sklearn 1.9.1` |

---

## 2. Complete Manifest of All 32 Archived Files

Each file is stored at `archive/group_upstream/<Original Path>`.

| # | Original Path | Matrix Status | Source Commit | Introducing Commit | Git Handle | Lines / Dims | Bytes | SHA-256 (12) | Original Exp IDs | Archive Purpose & Canonical Counterpart |
|---:|---|---|---|---|---|---:|---:|---|---|---|
| 1 | `reports/FINAL_SUMMARY.md` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 136 L | 19,770 | `1caaff7d49f1` | `GRP-A00..D06` | Integrated upstream Task A–D final report (`GRP-C06b=0.864957`, `GRP-D06=0.834470`, 41.7M submission). Complements root `reports/final_report.md`. |
| 2 | `reports/decisions.md` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 42 L | 8,666 | `2cfe7ea429b1` | `GRP-C00..D06` | Upstream Task C/D engineering log (Windows x86_64, RTX 4060 GPU CUDA 12.5, `C06b` & `D06` rationale). Complements root `DECISIONS.md`. |
| 3 | `reports/figures/C_ablation_results.png` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 2368x916 PNG | 180,026 | `f24e52c57f62` | `GRP-C00..C08`, `C06b` | Upstream Task C ablation bar/comparison chart (PNG verified via IHDR). |
| 4 | `reports/figures/C_feature_insights.png` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 2235x762 PNG | 250,052 | `0510bc427629` | `GRP-C06b` | Upstream Task C feature-insight visualization (PNG verified via IHDR). |
| 5 | `reports/figures/D_model_comparison.png` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 2400x960 PNG | 174,923 | `c0064e38f2ff` | `GRP-D00..D06` | Upstream Task D model comparison plot (PNG verified via IHDR). |
| 6 | `reports/figures/D_optuna_and_ensemble.png` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 2400x1536 PNG | 371,901 | `436944cdc538` | `GRP-D04..D06` | Upstream Task D Optuna tuning & shared-weight ensemble figure (PNG verified via IHDR). |
| 7 | `reports/progress_B.md` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 128 L | 13,535 | `67816bc3611b` | `GRP-B00..B05` | **Recovered historical Task B progress log** (previously absent from standalone Drive export); preserved here to keep `results/historical/` untouched. |
| 8 | `reports/progress_CD.md` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 15 L | 3,643 | `4b7e1810216b` | `GRP-C00..D06` | Upstream Task C & D execution progress summary. |
| 9 | `reports/task_A.md` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 175 L | 21,094 | `5c11efd5a344` | `GRP-A00..A09` | Original upstream Task A report (byte-identical to `results/historical/task_A_historical.md`). Canonical expanded report at root `reports/task_A.md`. |
| 10 | `reports/task_B.md` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 171 L | 19,862 | `f4d673b89068` | `GRP-B00..B05` | Original upstream Task B report (byte-identical to `results/historical/task_B_historical.md`). Canonical expanded report at root `reports/task_B.md`. |
| 11 | `reports/task_C.md` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 119 L | 15,198 | `771d64163d9a` | `GRP-C00..C08`, `C06b` | Original upstream Task C report (44-col `GRP-C06b`). Canonical `AG-C00..C07` report at root `reports/task_C.md`. |
| 12 | `reports/task_D.md` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 136 L | 17,979 | `39761301b50f` | `GRP-D00..D06` | Original upstream Task D report (GPU CatBoost, shared-weight `GRP-D06`). Canonical `AG-D00..D06` report at root `reports/task_D.md`. |
| 13 | `results/ablation_A.csv` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 11 L | 1,140 | `eb832214e5f4` | `GRP-A00..A09` | Upstream Task A ablation table (10 runs, LF; LF-identical to CRLF `results/historical/ablation_A_historical.csv`). Root `results/ablation_A.csv` holds `AG-A00`/`AG-A09`. |
| 14 | `results/ablation_B.csv` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 10 L | 1,118 | `b5b580d465c3` | `GRP-B00..B05` | Upstream Task B ablation table (9 runs, LF; LF-identical to CRLF `results/historical/ablation_B_historical.csv`). Root `results/ablation_B.csv` holds `AG-B00/B01/B03a/B05`. |
| 15 | `results/ablation_B_details.csv` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 10 L | 1,902 | `7d3e45132885` | `GRP-B00..B05` | **Recovered historical Task B detailed table** (9 rows × 17 cols incl. per-meter RMSLE & removal pcts for `B02a/b`, `B03b`, `B04a/b`). |
| 16 | `results/ablation_C.csv` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 12 L | 1,373 | `213cde80d651` | `GRP-C00..C08`, `C06b` | Upstream Task C ablation table (11 rows; colliding IDs `C01–C07`). Root `results/ablation_C.csv` holds `AG-C00..C07`. |
| 17 | `results/ablation_D.csv` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 8 L | 804 | `8726977cbfd0` | `GRP-D00..D06` | Upstream Task D ablation table (7 rows; colliding IDs `D00–D06`). Root `results/ablation_D.csv` holds `AG-D00..D06`. |
| 18 | `results/details_C.json` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 573 L | 14,203 | `cfa89f352d74` | `GRP-C00..C08`, `C06b` | Upstream Task C detailed JSON metrics and per-meter breakdowns. |
| 19 | `results/details_D.json` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 265 L | 6,034 | `72be0a127bf2` | `GRP-D00..D06` | Upstream Task D detailed JSON metrics, best iterations, and shared ensemble blend details. |
| 20 | `results/optuna_catboost.json` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 52 L | 1,302 | `ca95f67f4283` | `GRP-D05` | Upstream CatBoost GPU Optuna study summary (3 trials on 1/12 stride subsample, shared params). |
| 21 | `results/optuna_lgbm.json` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 116 L | 3,129 | `f68aa4ac51e3` | `GRP-D04` | Upstream LightGBM Optuna study summary (7 trials on 1/12 stride subsample, shared params). |
| 22 | `results/predict_summary.json` | `upstream_only` / `PRESERVE_HISTORICAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 44 L | 890 | `99d06adca17b` | `GRP-D06` | Upstream train+predict summary (`53.89 min` combined, 41,697,600-row submission summary, `NOT SUBMITTED`). |
| 23 | `scripts/predict.py` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 283 L | 10,797 | `c949856fd661` | `GRP-D06` | Upstream train-in-RAM + submission script. Root `scripts/predict.py` uses saved frozen models, atomic 1M chunking, and read-only `--validate-only`. |
| 24 | `scripts/task_A.py` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 384 L | 14,661 | `49d762738a76` | `GRP-A00..A09` | Upstream Task A runner script (`f86797dd`). Root `scripts/task_A.py` adds `--profile`, Parquet cache, lock, resume, and JSON manifests. |
| 25 | `scripts/task_B.py` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 340 L | 12,610 | `ae684a020d73` | `GRP-B00..B05` | Upstream Task B runner script (`f86797dd`). Root `scripts/task_B.py` adds `--profile`, Parquet cache, lock, resume, and JSON manifests. |
| 26 | `scripts/task_C.py` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 334 L | 12,862 | `e5d9814aa847` | `GRP-C00..C08`, `C06b` | Upstream Task C runner script (`db58a5be`). Root `scripts/task_C.py` runs `AG-C00..C07` under `DEC-004`/`DEC-007`. |
| 27 | `scripts/task_D.py` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 841 L | 35,348 | `9775a7632d31` | `GRP-D00..D06` | Upstream Task D runner script (`db58a5be`, 1/12 stride Optuna, shared params). Root `scripts/task_D.py` tunes per meter on `standard` profile. |
| 28 | `src/__init__.py` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 0 L | 0 | `e3b0c44298fc` | `GRP-A00..D06` | Upstream empty package marker (0 B, `e3b0c44298fc`). Root `src/__init__.py` is 56 B (1-line docstring). |
| 29 | `src/cleaning.py` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 687 L | 29,184 | `ab88ff251a1e` | `GRP-B00..D06` | Upstream Task B cleaning module (`f86797dd`). Root `src/cleaning.py` adds tz/`NaT`/overflow guards with exact row-for-row `B05` parity (`433,987` rows removed). |
| 30 | `src/data.py` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `f86797dd` | `MinhAgain` | 493 L | 19,977 | `b4a461137e11` | `GRP-A00..D06` | Upstream Task A data/weather module (`f86797dd`). Root `src/data.py` adds `sklearn 1.5.2` / `datetime64[ns]` / headless-Agg hardening (`C00 = 0.947198` parity). |
| 31 | `src/features.py` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 799 L | 38,045 | `fc38b38b4872` | `GRP-C00..C08`, `C06b` | Upstream Task C feature module (44-col `GRP-C06b`, pure-Python holiday table, smooth `sin_doy`/`cos_doy`). Root `src/features.py` implements 52-col `AG-C07` & hardened LOMO `FeatureBuilder` (`DEC-007`). |
| 32 | `src/models.py` | `both` / `KEEP_LOCAL` | `6c91f1f8` | `db58a5be` | `MinhAgain` | 343 L | 13,648 | `847a3e25b8e8` | `GRP-D00..D06` | Upstream Task D model wrappers (note repro drift: `DEFAULT_LGBM_PARAMS`/`DEFAULT_CATBOOST_PARAMS` overwritten with tuned `D04`/`D05` dicts). Root `src/models.py` adds `Ridge` alias, thread caps, `.save()`/`.load()`, finiteness checks, and cross-fitted weights. |

**Totals:** 32 files · `1,315,676` bytes · 4/4 PNG files verified via `PNG` signature and `IHDR` header.

### 2.1 Recovered Historical Task B Files & Line-Ending Parity Note

- Upstream `f86797dd` recovers **2 historical Task B deliverables** that were absent from the standalone Drive folder export: `results/ablation_B_details.csv` (`1,902` B, `9` rows × `17` cols) and `reports/progress_B.md` (`13,535` B, `128` L). Both reside here rather than in `results/historical/` so the 4 original `0o444` files at `results/historical/` remain strictly unchanged.
- `reports/task_A.md` (`21,094` B, `5c11efd5a344`) and `reports/task_B.md` (`19,862` B, `f4d673b89068`) are **byte-identical** to `results/historical/task_A_historical.md` and `results/historical/task_B_historical.md`.
- `results/ablation_A.csv` (`1,140` B, LF) and `results/ablation_B.csv` (`1,118` B, LF) are **LF-content-identical** to `results/historical/ablation_A_historical.csv` (`1,151` B, 11 CRLF lines) and `results/historical/ablation_B_historical.csv` (`1,128` B, 10 CRLF lines).

---

## 3. Remaining 15/47 Files from `6c91f1f8` (Not Duplicated Here)

To account for 100% of the 47 tracked files in `6c91f1f8`, the remaining 15 files stay at repository root:

| # | Path at Root | Classification | Introducing Commit(s) | Git Handle | Bytes | SHA-256 (12) |
|---:|---|---|---|---|---:|---|
| 1 | `PROJECT_CONTRACT.md` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 15,020 | `f6a35dd6ce90` |
| 2 | `reports/figures/A_ablation_results.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 162,164 | `7733f84877fa` |
| 3 | `reports/figures/A_building_missing_and_imputation.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 94,663 | `c6383768b19a` |
| 4 | `reports/figures/A_timezone_alignment.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 327,663 | `83f2ac778401` |
| 5 | `reports/figures/A_weather_missing_heatmap.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 228,801 | `85c0277e1aed` |
| 6 | `reports/figures/B_ablation_and_removal.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 198,924 | `c395da0be8ef` |
| 7 | `reports/figures/B_before_after_heatmap.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 1,825,873 | `ef6afaefb609` |
| 8 | `reports/figures/B_eda_heatmap_meter0.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 812,169 | `6887edd4d229` |
| 9 | `reports/figures/B_eda_heatmap_meter1.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 525,363 | `3aa30aac0d13` |
| 10 | `reports/figures/B_eda_heatmap_meter2.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 325,909 | `c0c7418623f0` |
| 11 | `reports/figures/B_eda_heatmap_meter3.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 196,416 | `4cc8c09d473e` |
| 12 | `reports/figures/B_eda_zero_seasonality.png` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 216,906 | `f93d7db93336` |
| 13 | `src/common.py` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 4,169 | `5458b47eb78a` |
| 14 | `src/config.py` | `KEEP_UPSTREAM` (byte-identical) | `f86797dd` | `MinhAgain` | 480 | `0ebecb8932d4` |
| 15 | `.gitignore` | `SELECTIVE_MERGE` (root base + `Thumbs.db`, `.vscode/`, `results/oof/` + guards) | `f86797dd`, `db58a5be` | `MinhAgain` | 376 *(upstream)* | `5a2fa7864f1e` *(upstream)* |

---

## 4. Summary of Key Upstream `GRP-*` Results & Comparability Caveats

Selected reference benchmarks from the archived CSV/JSON files (masked pooled RMSLE on `19,867,540` scored rows; use `GRP-*` prefix whenever comparing against `yuhmad` `AG-*` because **`C01–C07` and `D00–D06` are 14 colliding raw IDs** — see [`../README.md`](../README.md#3-complete-14-id-collision-crosswalk-c01c07-d00d06)):

| Canonical ID | Raw ID | Stage | Features | Masked RMSLE | All-Rows RMSLE | Protocol Tag | Decision | Notes vs. `AG-*` Candidate |
|---|---|---|---:|---:|---:|---|---|---|
| `GRP-A00` | `A00` | A | 14 | `1.011991` | `1.058076` | `reference_cv` | baseline | Direct parity with `AG-A00` (`1.011990`, `-1e-6`) |
| `GRP-A09` | `A09` | A | 18 | `1.006458` | `1.052719` | `reference_cv` | accept | Direct parity with `AG-A09` (`1.006462`, `+4e-6`); selected Task A default in both branches |
| `GRP-B00` | `B00` | B | 7 | `1.017312` | `1.067770` | `reference_cv` | baseline | Exact 6-decimal masked match to `AG-B00` |
| `GRP-B05` | `B05` | B | 7 | `0.947198` | `1.165051` | `reference_cv` | accept | Exact 6-decimal & row-level match to `AG-B05` (`433,987` rows = `2.1467%` removed) |
| `GRP-C00` | `C00` | C | 7 | `0.947198` | `1.165051` | `reference_cv` | baseline | Shared cross-branch parity anchor (`GRP0-C00 = GRP-C00 = AG-C00 = 0.947198`) |
| `GRP-C01` | `C01` | C | 21 | `0.942597` | `1.167138` | `reference_cv` | accept | Reference for upstream `C02..C08/C06b` (partial ID collision with 22-col `AG-C01 = 0.942642`) |
| `GRP-C03a` | `C03a` | C | 29 | `0.935860` | `1.161727` | `reference_cv` | accept | Past-only 24h/72h rolling weather (`GRP-C03b` +168h rejected at `0.940566`) |
| `GRP-C05` | `C05` | C | 26 | `0.956499` | `1.179452` | `reference_cv` | reject | Independently rejects LOMO target encoding (`0/4` meters improved) |
| `GRP-C08` | `C08` | C | 23 | `0.873318` | `1.110065` | `reference_cv` | accept | Smooth cyclical `sin_doy`/`cos_doy` only (no raw integer `month`/`dayofyear`) |
| `GRP-C06` | `C06` | C | 38 | `0.867432` | `1.105902` | `reference_cv` | accept | Combined accepted (`C01 + C03a + C07 + C08`) |
| `GRP-C06b` | `C06b` | C | 44 | `0.864957` | `1.104043` | `reference_cv` | accept *(selected)* | `C06 + C02 + C04`; gated vs. `C01` (`4/4`); vs. `C06` improves `2/4` meters (`-0.002475`) |
| `GRP-D00` | `D00` | D | 44 | `0.864957` | `1.104043` | `reference_cv` | baseline | `BasicModel` on 44-col `GRP-C06b` (vs. `AG-D00 = 0.837973` on 52-col `AG-C07`) |
| `GRP-D01` | `D01` | D | 44 | `1.090720` | `1.285312` | `reference_cv` | reject | **Ridge** (ID swap: maps to `AG-D03 = 1.087084`) |
| `GRP-D02` | `D02` | D | 44 | `0.845174` | `1.088244` | `selection_cv` | accept | **Default LGBM** (ID swap: maps to `AG-D01 = 0.811162`; `n_est=1000`, `leaves=127`) |
| `GRP-D03` | `D03` | D | 44 | `0.904564` | `1.131566` | `selection_cv` | reject | **Default CatBoost GPU** (ID swap: maps to CPU `AG-D02 = 0.976574`; GPU beats CPU cap by `-0.072010`) |
| `GRP-D04` | `D04` | D | 44 | `0.838345` | `1.083363` | `selection_cv` | accept | Tuned LGBM (shared params, `n_est=1600`, `leaves=246`, unmasked outer-val ES) |
| `GRP-D05` | `D05` | D | 44 | `0.864304` | `1.098092` | `selection_cv` | reject | Tuned CatBoost **GPU** (shared params, `iter=1600`, `depth=9`; beats CPU `AG-D05 = 0.897060` by `-0.032756` and beats `GRP-D04` on M3) |
| `GRP-D06` | `D06` | D | 44 | `0.834470` | `1.078914` | `selection_cv` | accept *(selected)* | Same-OOF SLSQP shared blend (`0.7381 D04 + 0.2619 D05 + 0.0000 D01`, `float32` OOF; `NOT SUBMITTED`) |

**Known technical notes documented from Phase 09 read-only audit (preserved verbatim here without editing):**
- Zero active target leakage in the enabled `GRP-C06b` / `GRP-D06` branch (`use_target_stats=False`).
- `src/models.py` overwrote `DEFAULT_LGBM_PARAMS` and `DEFAULT_CATBOOST_PARAMS` with tuned `D04`/`D05` parameters, so rerunning archived `scripts/task_D.py --exp D02 D03 --force` would not reproduce archived `details_D.json`.
- Both `GRP-D02..D05` and candidate `AG-D01/D02/D04/D05` use unmasked outer-validation early stopping (`selection_cv`, optimistic).
- `results/oof/*.npy` were gitignored upstream and were not present in `6c91f1f8`.

---

## 5. Full SHA-256 Checksums (32 Files, `shasum -a 256 -c` Compatible)

```text
1caaff7d49f13089835e21949b412e62bf7391143c0668f76985a136b87d9852  reports/FINAL_SUMMARY.md
2cfe7ea429b1d94f0efdd3b72c0c5d2875e9e3f97e66f3b30923a0d9724fb60f  reports/decisions.md
f24e52c57f6219d40074bed3b242d197b5250295a2b940b7a0fa1726a5278ffa  reports/figures/C_ablation_results.png
0510bc427629916703e8a44ad0704242cfb938822f6c86ad00645cd52d6ee0fe  reports/figures/C_feature_insights.png
c0064e38f2ffbe243c3c7edb4b17e8d95a1acca39b11734fa1547961325f94a5  reports/figures/D_model_comparison.png
436944cdc53839ff1f8057ef2213caf70d986d1dd20b3d39743c50214cdff448  reports/figures/D_optuna_and_ensemble.png
67816bc3611be98ccfabaf328942d8fd64bad58d80367bcce255e3d32fcdeb78  reports/progress_B.md
4b7e1810216bca3e2629a748e16dca2ebc80327b115f8cab8cc4b4ad6c477856  reports/progress_CD.md
5c11efd5a344c6d7494d1a6c9ac2ad7f126924641f40fa5200658b2939db47ef  reports/task_A.md
f4d673b89068df5399888bc374a949950ee2c911e6f079d048b3183fe0cbff4a  reports/task_B.md
771d64163d9a9ddb5cfd57c484f742cdcd6d89af301ca901b477977c05fe7747  reports/task_C.md
39761301b50fafcde210a055144798bad15de89bffddb25d37fe1a167fef3f32  reports/task_D.md
eb832214e5f4373ff253deecc2f4412f97e725da1fd8b11a0f0df0763b6d1118  results/ablation_A.csv
b5b580d465c3f17500c0aa490fb83dfe004ab3e39f93c1aee8384e3c9a2fa1e1  results/ablation_B.csv
7d3e45132885daab57da4e1c263a6f0b511ba4c8d15e4a50e61c5b9ffc4b693c  results/ablation_B_details.csv
213cde80d651cede35bbc03b7fb49c07423f650f98ac12d5b476230988ec0c7f  results/ablation_C.csv
8726977cbfd01510d839ed6549170937299c984ba37cd45ecc86687042191a1e  results/ablation_D.csv
cfa89f352d749b078f0b20e45dd39e2c9399b36586e30c5b5928fb6680da0854  results/details_C.json
72be0a127bf27327991e436a380343f8f1b6a2dbd6bf6ad3064a460fc1dca5b4  results/details_D.json
ca95f67f4283965b4b86193daca80d9de90e5588d69a7e9dc0c3166f13438d21  results/optuna_catboost.json
f68aa4ac51e3687d1ae3f86cf971f3a6d006e06076643346cfe3150ec81910c9  results/optuna_lgbm.json
99d06adca17bf3b75be265fd7a5664f08d683b0065dde4308b0b501062bf9c05  results/predict_summary.json
c949856fd6614d1adcecf3a1075afe3abebe6c8b397a2b9ecec3b3a15a741aab  scripts/predict.py
49d762738a76c9c11f01bc7c1e986a32484186b265988839d3b0c6fe8cd1fe21  scripts/task_A.py
ae684a020d73368325ab6107650833fb62647b72cacdafc4dc3256f48eed18e1  scripts/task_B.py
e5d9814aa8477f882c9d03bdeaff193f95d82cbb688096b5fde2d0f56884bdd3  scripts/task_C.py
9775a7632d316561a9784c0d23a19a189f844f3d303c181114bc4ff1b419cf49  scripts/task_D.py
e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855  src/__init__.py
ab88ff251a1e087fcc4baddd196a950862fe5f3a68e6466e86dc0908a0eb07e5  src/cleaning.py
b4a461137e119b5b8ccc5bcec00cdbaac2d6dd4b5e67777051ce46f224ae7669  src/data.py
fc38b38b48720f76c404476efe8b7d1626c60ab7bf2099dceee361ee77e12e7b  src/features.py
847a3e25b8e87bf111a8b9d4f96d333e0a9cc8da6705438df0d66ae0574fd2d0  src/models.py
```
