# Historical Upstream Archives (`archive/`)

This directory preserves **read-only, byte-exact historical snapshots** from the official upstream group repository (`https://github.com/MinhAgain/project.git`) so that every teammate's independent code, ablation record, report, and figure remains directly inspectable alongside the proposed `yuhmad` branch pipeline.

> **Status & Isolation Notice**
> - Files inside `archive/` are **strictly historical / archival**. Active modules in `src/` and CLI entry points in `scripts/` must **never** import from or mutate `archive/`.
> - Preserving these snapshots here avoids touching the 4 read-only (`0o444`) Task A/B baseline files already stored at `results/historical/`.
> - Per `DEC-P10-01`, branch `yuhmad` is a **proposed improved edition** built atop upstream `main` (`6c91f1f8`) for group review; it does **not** erase prior authorship or replace official `main`. Full details appear in `docs/YUHMAD-BRANCH-PROVENANCE.md`.

---

## 1. Archive Directory Inventory

| Directory | Source Commit (Upstream Git) | Introducing Commit(s) | Git Author Handle | Files | Total Bytes | Selection Basis | Index |
|---|---|---|---:|---:|---:|---|---|
| `archive/group_upstream/` | `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63` (`main` HEAD; tree-equal to `db58a5be`) | `f86797dd` (Task A/B, 11 files), `db58a5be` (Task C/D, 21 files) | `MinhAgain` | **32** | `1,315,676` | All 32 differing/unique files in `6c91f1f8`: 19 `KEEP_LOCAL` upstream originals + 13 `upstream_only` `PRESERVE_HISTORICAL` | [`group_upstream/README.md`](group_upstream/README.md) |
| `archive/group_upstream_taskC_v1/` | `070fa41ca8d7afbff8046656c0dfae0d84afbafe` (`6c91f1f8` merge parent #2) | `070fa41c` (Task C v1/v2, 8 files) | `ManhHaHuy06` | **8** | `284,697` | All 8 files introduced in `070fa41c` (5 overwritten + 3 absent at `6c91f1f8` HEAD), extracted per `DEC-P09-03` Option B | [`group_upstream_taskC_v1/README.md`](group_upstream_taskC_v1/README.md) |
| **Total archived blobs** | — | — | `MinhAgain`, `ManhHaHuy06` | **40** | **`1,600,373`** | Byte-exact `git show` exports (40/40 SHA-256 verified) | — |

*(Contributor attribution uses Git-verified handles only; unconfirmed full names and course roles use placeholders pending team confirmation per `DEC-P09-07`.)*

### 1.1 Accounting for All 47 Tracked Files in Upstream `main` (`6c91f1f8`)

| Disposition in Branch `yuhmad` | Count | Location |
|---|---:|---|
| Byte-identical shared files (`KEEP_UPSTREAM`: `PROJECT_CONTRACT.md`, `src/config.py`, `src/common.py`, and 11 Task A/B PNG figures from `f86797dd`) | **14** | Repository root (retained verbatim; exact paths unchanged) |
| Selectively merged repository ignore rules (`SELECTIVE_MERGE`) | **1** | `.gitignore` (canonical 80-line base + upstream `Thumbs.db`, `.vscode/`, `results/oof/` + duplicate/private/internal-doc guards) |
| Differing files (`KEEP_LOCAL` at root, upstream original archived) | **19** | Canonical copy at root; verbatim `6c91f1f8` copy in `archive/group_upstream/<path>` |
| Upstream-only files (`PRESERVE_HISTORICAL`, including recovered `results/ablation_B_details.csv` and `reports/progress_B.md`) | **13** | Verbatim `6c91f1f8` copy in `archive/group_upstream/<path>` |
| **Total tracked in upstream `6c91f1f8`** | **47** | **100% accounted for (`14 + 1 + 19 + 13 = 47`)** |

### 1.2 Relation to `results/historical/`

The repository root retains its 4 original immutable baseline artifacts at `results/historical/` (`mode 0o444`, untouched; no files were added there):
- `results/historical/ablation_A_historical.csv` (`1,151` B, CRLF — LF-identical to `archive/group_upstream/results/ablation_A.csv`, `1,140` B, LF)
- `results/historical/ablation_B_historical.csv` (`1,128` B, CRLF — LF-identical to `archive/group_upstream/results/ablation_B.csv`, `1,118` B, LF)
- `results/historical/task_A_historical.md` (`21,094` B — byte-identical to `archive/group_upstream/reports/task_A.md`)
- `results/historical/task_B_historical.md` (`19,862` B — byte-identical to `archive/group_upstream/reports/task_B.md`)

Two historical Task B files from `f86797dd` that were previously absent from the standalone Drive pack are preserved verbatim under `archive/group_upstream/`: `results/ablation_B_details.csv` (`1,902` B, `9` rows × `17` columns) and `reports/progress_B.md` (`13,535` B, `128` lines).

---

## 2. Historical/Superseded vs. Canonical `yuhmad` Experiment Namespaces

Do **not** mix bare experiment IDs (e.g., `C02`, `D01`) across branches. Because the three engineering threads evolved independently after the shared Task A/B anchor (`C00 = 0.947198`), always qualify cross-branch citations with these prefixes:

| Prefix | Origin Commit | Git Author Handle | Status in Branch `yuhmad` | Runs | Key Anchor / Best Masked CV RMSLE |
|---|---|---|---|---:|---|
| **`GRP0-*`** | `070fa41c` | `ManhHaHuy06` | **Historical / Superseded** (Task C v1/v2; parent #2 of `6c91f1f8`) | 7 | `GRP0-C00 = 0.947198` → `GRP0-C03 = 0.934731` (28 cols; `GRP0-C06 = 0.935016`) |
| **`GRP-*`** | `6c91f1f8` | `MinhAgain` | **Historical Upstream Baseline** (official `main` HEAD; RTX 4060 GPU for CatBoost) | 37 | `GRP-C00 = 0.947198` → `GRP-C06b = 0.864957` (44 cols) → `GRP-D06 = 0.834470` (`selection_cv`, same-OOF shared blend) |
| **`AG-*`** | `d0a7fecc` (from offline `4f00d556`) | `yuhmad` | **Canonical `yuhmad` Candidate** (CPU-only Apple Silicon arm64, `NOT SUBMITTED`) | 32 | `AG-C00 = 0.947198` → `AG-C07 = 0.837973` (52 cols) → `AG-D06 = 0.802803` (`selection_cv_cross_fitted_weights`, per-meter pruned; same-OOF `AG-D06_SELCV = 0.801895`) |
| **`SYN-*`** | *(reserved)* | *(future)* | Reserved for future joint synthesis runs (e.g., GPU CatBoost on 52-col schema) | 0 | — |

> **Comparability Warning:** Upstream `GRP-*` and candidate `AG-*` share the exact same `A09 + B05 + BasicModel` baseline (`0.947198` to 6 decimals across all 3 branches including `GRP0-C00`), `eval_mask`, and 4-fold interleaved monthly split `fold_id = (month - 1) % 4`. However, Task C/D numbers are **not blindly apples-to-apples**: `AG-C07` (52 cols) retains raw integer `month`/`dayofyear` plus leap-aware cyclical encodings while `GRP-C06b` (44 cols) uses smooth `sin_doy`/`cos_doy` only; Task C adds groups onto `C01` in `GRP-*`/`GRP0-*` vs. `C00` in `AG-*`; Task D runs GPU CatBoost (up to 1,600 trees, depth 9) with shared params and same-OOF shared blend in `GRP-*` vs. CPU-capped CatBoost (400–800 trees, depth 6–8) with per-meter params and cross-fitted per-meter blend in `AG-*`.

---

## 3. Complete 14-ID Collision Crosswalk (`C01–C07`, `D00–D06`)

Fourteen raw `exp_id` labels appear in both upstream `6c91f1f8` (`GRP-*`) and branch `yuhmad` (`AG-*`) with differing definitions (six of which also appear in `070fa41c` `GRP0-*`). Note in particular the **feature-group shift across `C02–C07`** and the **model-family permutation across `D01–D03`**.

| Raw ID | Collision Type | `GRP0-*` (`070fa41c`, superseded) | `GRP-*` (`6c91f1f8`, upstream `main`) | `AG-*` (`yuhmad` candidate, root `results/`) | Conceptual Counterpart |
|---|---|---|---|---|---|
| `C01` | Partial schema diff | V1 building + weather + calendar, 22 cols (`0.942578`) | v1 building + weather + `hour_of_week`, 21 cols (`0.942597`) | Expanded meta + weather + `*_missing` (adds `building_age`, `sqft_per_floor`; no `hour_of_week`), 22 cols (`0.942642`) | Closest peer across all 3 branches |
| `C02` | **Different group** | `C01` + thermal physics (`0.942042`) | `C01` + weather physics: RH, feels-like, HDD/CDD, 25 cols (`0.942131`, reject) | `C00` + calendar & cyclic time (incl. raw `month`, `dayofyear`, leap-aware sin/cos, `hour_of_week`), 19 cols (`0.842917`, accept) | `GRP-C02` ↔ `AG-C03`; `AG-C02` ↔ `GRP-C08` (`0.873318`) |
| `C03` | **Different group** *(vs `GRP-C03a/b`)* | `C01` + past 24h/72h weather means, 28 cols (`0.934731`, **selected v2**) | Split into `C03a` 24h/72h rolling, 29 cols (`0.935860`, accept) and `C03b` +168h, 33 cols (`0.940566`, reject) | `C00` + physical weather (RH, BoM AT, DPD, HDD/CDD @ 18.3 °C, wind sin/cos), 14 cols (`0.946239`, accept) | `GRP0-C03` / `GRP-C03a` ↔ `AG-C04`; `AG-C03` ↔ `GRP-C02` |
| `C04` | **Different group** | `C01` + public holidays via `holidays==0.86` (`0.942521`, reject) | `C01` + country public holidays (US/UK/IE/CA; anon sites = US), 23 cols (`0.942018`, reject) | `C00` + strictly trailing 24h/72h rolling weather (incl. std, diff 1h/24h, range 24h), 18 cols (`0.941733`, accept) | `GRP-C04` ↔ `AG-C05` (closest contextual peer; `AG-C05` uses zero holidays) |
| `C05` | **Different group** | `C01` + LOMO `log1p` usage profiles (`0.951830`, reject) | `C01` + unsmoothed LOMO `log1p` stats, 26 cols (`0.956499`, reject) | `C00` + verifiable operating-schedule flags (no holidays, `DEC-019`), 15 cols (`0.971426`, reject) | `GRP0-C05` / `GRP-C05` ↔ `AG-C06` (all 3 independently rejected LOMO TE!) |
| `C06` | **Different group** | `C01` + thermal + rolling (`0.935016`, accept vs `C01`, worse than `C03`) | Combined accepted (`C01+C03a+C07+C08`), 38 cols (`0.867432`, accept); plus `C06b` (+`C02+C04`), 44 cols (`0.864957`, **selected**) | `C00` + smoothed empirical-Bayes LOMO `log1p` target stats (`DEC-007`), 14 cols (`0.981565`, reject) | `GRP-C06` / `GRP-C06b` ↔ `AG-C07`; `AG-C06` ↔ `GRP-C05` |
| `C07` | **Different group** | *(not present)* | Extra 1: `C01` + weather dynamics (1h/24h diff, dew depression) & building ratios, 28 cols (`0.936607`, accept) | Combined accepted (`C01+C02+C03+C04`), 52 cols (`0.837973`, **selected**) | `AG-C07` ↔ `GRP-C06` / `GRP-C06b`; `GRP-C07` unique extra bundle |
| `D00` | Different input features | *(not present)* | `BasicModel` (300 trees) on 44-col `GRP-C06b` (`0.864957`, `reference_cv`) | `BasicModel` (300 trees) on 52-col `AG-C07` (`0.837973`, `reference_cv`) | Same model recipe, 44 vs. 52 features |
| `D01` | **Model-family swap** | *(not present)* | **RidgeModel** (sparse OHE, `alpha=10`, `lsqr`, `float32`), 44 cols (`1.090720`, reject) | **LGBMModel default** (`n_est=2000`, `leaves=63`, `es=50`), 52 cols (`0.811162`, accept, `selection_cv`) | `GRP-D01` ↔ `AG-D03`; `AG-D01` ↔ `GRP-D02` |
| `D02` | **Model-family swap** | *(not present)* | **LGBMModel default** (`n_est=1000`, `leaves=127`, `es=80`), 44 cols (`0.845174`, accept, `selection_cv`) | **CatBoostModel default** (CPU, `iter=400`, `depth=6`, `es=50`), 52 cols (`0.976574`, reject, `selection_cv`) | `GRP-D02` ↔ `AG-D01`; `AG-D02` ↔ `GRP-D03` |
| `D03` | **Model-family swap** | *(not present)* | **CatBoostModel default** (GPU, `iter=1200`, `depth=7`, `es=80`), 44 cols (`0.904564`, reject, `selection_cv`) | **RidgeModel sparse** (OHE csr, `alpha=10`, `lsqr`, `float64`), 52 cols (`1.087084`, reject, `reference_cv`) | `GRP-D03` ↔ `AG-D02`; `AG-D03` ↔ `GRP-D01` |
| `D04` | Protocol / schema diff | *(not present)* | Optuna-tuned LGBM (shared params across meters, `n_est=1600`, `leaves=246`, `es=80`), 44 cols (`0.838345`, `selection_cv`) | Optuna-tuned LGBM (per-meter params, `n_est=3000`, `es=50`), 52 cols (`0.808523`, `selection_cv`) | Same model family, different schema & tuning scope |
| `D05` | Protocol / hardware diff | *(not present)* | Optuna-tuned CatBoost (**GPU**, shared params, `iter=1600`, `depth=9`, `es=80`), 44 cols (`0.864304`, reject individually, `selection_cv`) | Optuna-tuned CatBoost (**CPU**, per-meter params, `iter=500–800`, `depth=7–8`, `es=50`), 52 cols (`0.897060`, reject individually, `selection_cv`) | Same model family; upstream GPU outperforms CPU cap by `-0.032756` |
| `D06` | Protocol / weight-fit diff | *(not present)* | Same-OOF SLSQP **shared** blend (`0.738 D04 + 0.262 D05 + 0.000 D01`, `float32` OOF), 44 cols (`0.834470`, `selection_cv`) | Cross-fitted per-meter SLSQP blend (pruned `thr=0.005`, `DEC-022`, 11 active models, `float64` OOF), 52 cols (`0.802803`; same-OOF ref `AG-D06_SELCV = 0.801895`) | Same ensemble stage; different candidate set, schema & weight-fitting mode |

*(Unique non-colliding IDs — upstream `GRP-A01..A08`, `GRP-B02a/b`, `GRP-B03b`, `GRP-B04a/b`, `GRP-C03b`, `GRP-C08`, `GRP-C06b`; candidate `AG-D06_EQUAL`, `AG-D06_SELCV`, `AG-D06_CF_RAW`, `AG-D06_CF`, `AG-LOCO-*`, `AG-TEMP-*` — and shared direct-parity anchors `A00`, `A09`, `B00`, `B01`, `B03a`, `B05`, `C00` are documented in each subdirectory README.)*

---

## 4. Reproducible Integrity Verification

Run from `<REPO_ROOT>` (no files are modified):

```bash
# Verify all 32 blobs in archive/group_upstream/ against commit 6c91f1f8
git -C . rev-parse --verify 6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63^{commit}
(cd archive/group_upstream && shasum -a 256 -c <(awk '/^[0-9a-f]{64}  /' README.md))

# Verify all 8 blobs in archive/group_upstream_taskC_v1/ against commit 070fa41c
git -C . rev-parse --verify 070fa41ca8d7afbff8046656c0dfae0d84afbafe^{commit}
(cd archive/group_upstream_taskC_v1 && shasum -a 256 -c <(awk '/^[0-9a-f]{64}  /' README.md))
```
