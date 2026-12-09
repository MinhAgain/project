# Archived Upstream Task C v1 Snapshot (`archive/group_upstream_taskC_v1/`)

Verbatim read-only export of all **8 files** (`284,697` bytes total) authored by Git contributor **`ManhHaHuy06`** in upstream commit **`070fa41ca8d7afbff8046656c0dfae0d84afbafe`** (`2026-12-09 01:08:40 +0700`, commit message: `Add Task C scripts, features, reports and results`), extracted explicitly per **`DEC-P09-03` Option B**.

> **Status & Provenance Notice**
> - In official upstream `main`, merge commit `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63` (parent #1 `db58a5be`, parent #2 `070fa41c`) produced a tree identical to `db58a5be`, replacing the working tree with `MinhAgain`'s final Task C/D while preserving `070fa41c` in Git history.
> - These 8 files are therefore **historical / superseded (`GRP0-*`)** — distinct from both upstream `main` HEAD (`GRP-*`, `archive/group_upstream/`) and the canonical `yuhmad` candidate pipeline (`AG-*`, repository root).
> - Every file was extracted verbatim via `git show 070fa41ca8d7afbff8046656c0dfae0d84afbafe:<original_path>` and verified (`8/8`) on byte length and SHA-256 against `070fa41c`.
> - Never import from `archive/group_upstream_taskC_v1/` in root `src/` or `scripts/`.

---

## 1. Source Provenance

| Attribute | Value |
|---|---|
| **Upstream repository** | `https://github.com/MinhAgain/project.git` |
| **Source commit** | `070fa41ca8d7afbff8046656c0dfae0d84afbafe` (parent: `f86797dd07419330cb9dc42bd4d874bc3236b457`; merge child: `6c91f1f8142bfaccd9b7bbe94f525cbfc5de7d63` as parent #2) |
| **Commit timestamp** | `2026-12-09 01:08:40 +0700` |
| **Git-verified author handle** | `ManhHaHuy06` *(unconfirmed real name/course role omitted per zero-fabrication policy and `DEC-P09-07`)* |
| **Archived file counts** | **8 files** (`5` paths overwritten at `6c91f1f8` + `3` paths absent from `6c91f1f8` HEAD; `284,697` bytes total) |
| **Experiment ID prefix** | `GRP0-*` (`7` runs: `GRP0-C00..C06`) |
| **Recorded environment** | `lightgbm 4.6.0`, `numpy 2.5.4`, `pandas 3.1.1`, `holidays 0.86` (from Phase 09 audit of `070fa41c`) |

---

## 2. Complete Manifest of All 8 Archived Files

Each file is stored at `archive/group_upstream_taskC_v1/<Original Path>`.

| # | Original Path | Status at `6c91f1f8` HEAD | Source Commit | Git Handle | Lines / Dims | Bytes | SHA-256 (12) | Original Exp IDs | Archive Purpose |
|---:|---|---|---|---|---:|---:|---|---|---|
| 1 | `reports/figures/C_ablation.png` | Absent from `6c91f1f8` HEAD *(history only)* | `070fa41c` | `ManhHaHuy06` | 1920x832 PNG | 97,700 | `546a8d95a6c9` | `GRP0-C00..C06` | Task C v1 ablation summary chart (PNG verified via IHDR). |
| 2 | `reports/figures/C_weather_example.png` | Absent from `6c91f1f8` HEAD *(history only)* | `070fa41c` | `ManhHaHuy06` | 1632x608 PNG | 120,812 | `5f0c27804d89` | `GRP0-C03` | Sample weather feature series illustration (PNG verified via IHDR). |
| 3 | `reports/progress_C.md` | Absent from `6c91f1f8` HEAD *(history only)* | `070fa41c` | `ManhHaHuy06` | 36 L | 4,089 | `43685126f407` | `GRP0-C00..C06` | Task C v1 execution progress log (36 lines). |
| 4 | `reports/task_C.md` | Overwritten at `6c91f1f8` | `070fa41c` | `ManhHaHuy06` | 78 L | 8,821 | `dc1e70f9f2a6` | `GRP0-C00..C06` | Task C v1/v2 engineering report (78 lines; selects `GRP0-C03 = 0.934731`). |
| 5 | `results/ablation_C.csv` | Overwritten at `6c91f1f8` | `070fa41c` | `ManhHaHuy06` | 8 L | 722 | `3a7dc56cddfc` | `GRP0-C00..C06` | Task C v1 ablation table (7 runs; `delta_vs_base` computed vs. `C00`, gated vs. `C01` in `details_C.json`). |
| 6 | `results/details_C.json` | Overwritten at `6c91f1f8` | `070fa41c` | `ManhHaHuy06` | 1143 L | 28,133 | `ce37c90b51a5` | `GRP0-C00..C06` | Per-meter & per-fold validation metrics, `delta_vs_reference`, `worsened_meters`, and gate decisions (1,143 lines). |
| 7 | `scripts/task_C.py` | Overwritten at `6c91f1f8` | `070fa41c` | `ManhHaHuy06` | 282 L | 13,452 | `963e2ce97809` | `GRP0-C00..C06` | Standalone Task C v1 CV ablation runner (282 lines). |
| 8 | `src/features.py` | Overwritten at `6c91f1f8` | `070fa41c` | `ManhHaHuy06` | 237 L | 10,968 | `2f1fb560c8b1` | `GRP0-C00..C06` | Task C v1 feature engineering module (237 lines; past `[t-w, t)` 24h/72h means, thermal physics, holidays, LOMO usage profiles). |

**Totals:** 8 files · `284,697` bytes · 2/2 PNG files verified via `PNG` signature and `IHDR` header.

---

## 3. Complete `GRP0-C00`–`GRP0-C06` Experiment Summary

Values taken from `EXPERIMENT-CROSSWALK.csv` and verified against archived `results/ablation_C.csv` and `results/details_C.json`. Blank/unrecorded feature counts are rendered as `—` (never `0`). Note that `delta_vs_ref` compares `C02–C06` against `GRP0-C01` (matching the gate reference in `details_C.json`), while `ablation_C.csv`'s `delta_vs_base` column records the cumulative difference vs. `GRP0-C00`. All raw IDs `C01–C06` collide with `GRP-*` and/or `AG-*` (see [`../README.md`](../README.md#3-complete-14-id-collision-crosswalk-c01c07-d00d06)).

| Canonical ID | Raw ID | Description | Features | Masked RMSLE | All-Rows RMSLE | `M0` | `M1` | `M2` | `M3` | `Δ vs Ref` (`Ref`) | Decision | Runtime (min) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `GRP0-C00` | `C00` | `BasicFeatures + BasicModel + Task A/B` | 7 | `0.947198` | `1.165051` | `0.584096` | `1.215302` | `1.357736` | `1.450178` | `0.000000` (`C00`) | baseline | `4.627` |
| `GRP0-C01` | `C01` | V1: building, raw prepared weather, calendar (`hour`, `dayofweek`, `hour_of_week`; no `month`/`doy`) | 22 | `0.942578` | `1.167122` | `0.580571` | `1.212239` | `1.347978` | `1.443961` | `-0.004620` (`C00`) | accept | `5.853` |
| `GRP0-C02` | `C02` | `C01` + relative humidity, apparent temperature, degree hours | — | `0.942042` | `1.166688` | `0.579743` | `1.212569` | `1.346873` | `1.442839` | `-0.000536` (`C01`) | accept | `6.950` |
| `GRP0-C03` | `C03` | `C01` + past 24h/72h weather means (`[t-w, t)`) | 28 | `0.934731` | `1.160541` | `0.579960` | `1.192942` | `1.337698` | `1.439719` | `-0.007847` (`C01`) | accept *(selected v2)* | `8.606` |
| `GRP0-C04` | `C04` | `C01` + public holidays (`holidays==0.86`, 4 anon sites assumed US) | — | `0.942521` | `1.167207` | `0.579759` | `1.212230` | `1.349079` | `1.444216` | `-0.000057` (`C01`) | reject (`\|Δ\|<0.0005`) | `5.564` |
| `GRP0-C05` | `C05` | `C01` + fold-safe LOMO `log1p` usage profiles (`how`, `hour`, `dow`) | — | `0.951830` | `1.175566` | `0.581968` | `1.218325` | `1.370854` | `1.470793` | `+0.009252` (`C01`) | reject (`0/4` improved) | `6.977` |
| `GRP0-C06` | `C06` | `C01` + combined accepted groups (thermal + rolling) | — | `0.935016` | `1.160910` | `0.580026` | `1.195582` | `1.336661` | `1.437192` | `-0.007562` (`C01`) | accept *(+0.000284 vs `C03`)* | `7.671` |

### Key Scientific Takeaways Preserved from `070fa41c`

1. **Three-way Task A/B parity anchor:** `GRP0-C00 = 0.947198` matches both `GRP-C00` (`6c91f1f8`) and `AG-C00` (`yuhmad`) to 6 decimal places across masked, all-rows, and `M0–M3`.
2. **Independent corroboration of trailing 24h/72h weather rolling:** Without any annual phase feature (`month`/`dayofyear`/`sin_doy`/`cos_doy`), `GRP0-C03` improved masked RMSLE by `-0.007847` vs. `GRP0-C01` (`-0.012467` vs. `GRP0-C00`), making it the selected v2 set in `070fa41c`.
3. **Independent rejection of LOMO target encoding and public holidays:** `GRP0-C05` degraded all 4 meters (`+0.009252` vs. `GRP0-C01`), providing a third independent confirmation alongside `GRP-C05` (`+0.013902`) and `AG-C06` (`+0.034367`). `GRP0-C04` holidays failed the `0.0005` materiality threshold (`-0.000057`).

---

## 4. Full SHA-256 Checksums (8 Files, `shasum -a 256 -c` Compatible)

```text
546a8d95a6c94c3d7cf7d5a650d16d33f469d6b30cf33b0b847d3b2963b91eb6  reports/figures/C_ablation.png
5f0c27804d893010e3ab18a3d4e90940483486fa3a950dd0e8bad428b429ef96  reports/figures/C_weather_example.png
43685126f407a73fb5e4399712d1febe8f480760e2b9cedfbdaaabc237f3b25b  reports/progress_C.md
dc1e70f9f2a67bc0c502f9262369c5a8ae21468a82dd7abc100074d00787d8ce  reports/task_C.md
3a7dc56cddfc72882fe1699f38b96410edfbb250bad6a38c058cd653ccf54bd7  results/ablation_C.csv
ce37c90b51a53ded373ec377e5cce1eb489f30d7c49052800528e7f1052b1329  results/details_C.json
963e2ce97809462bd3d9ed979e144db68696ddebc5b565d65b1b4b2f15ce4788  scripts/task_C.py
2f1fb560c8b1fcb0853e399ff15270e7b6761973765a7cda5f1102e34b66e918  src/features.py
```
