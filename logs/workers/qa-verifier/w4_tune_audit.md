# Independent Tuning & Full `D04`/`D05` Audit — `W4-QA-CHECK-TUNE` (G5 Partial)

- **Task ID:** `W4-QA-CHECK-TUNE` | **Role:** `qa-verifier` (independent from `ml-eng`)
- **Scope:** Immutable `D04`/`D05` Optuna tuning & full `20,216,100`-row CV confirmation artifacts (`#57`, commit `acd6f51`). Deliberately did **not** inspect `results/ablation_D.csv` or `results/ensemble_weights.json` (actively being refreshed for `DEC-022` `D06` in `W4-INTEGRATED-EVAL`; full `G5 + G6` sign-off will verify `D06`, `ablation_pipeline`, and `temporal_eval` together).
- **Mode:** Read-only (`LIGHT`, `OMP_NUM_THREADS=1`, SQLite opened via `file:...?mode=ro`, streaming 1 meter at a time; verifier peak RSS **`1.1813 GiB`**; zero edits to `results/`, `artifacts/`, `src/`, `scripts/`, or `tests/`).

---

## 1. Verdict

- **`G5-partial` (Optuna `standard` tuning + full `20.2M` `D04`/`D05` confirmation): `PASS`**
- **Blocking defects:** **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM / 0 LOW`).

---

## 2. Optuna Persistent SQLite DBs & Exported Trial JSONs

All 8 SQLite databases (`data/cache/standard/optuna/{lgbm,catboost}_m{0..3}.db`) opened read-only and cross-checked directly against `artifacts/manifests/optuna_{lgbm,catboost}_standard_trials.json` (strict JSON, 0 `NaN`/`Infinity`) and `results/best_params.json`:

- **Profile & schema integrity:** Both JSONs record `profile == "standard"`, `feature_schema.n_features == 52` (`C07` locked schema), `tune_folds == [0, 1, 2, 3]`, `protocol_tag == "selection_cv_optuna"`, zero `test.csv` references in `scripts/task_D.py`, and strictly sequential `study.optimize(..., n_jobs=1)` (`scripts/task_D.py:809-813`, zero nested parallelism).
- **`D04` LightGBM (`max_iters=1000`, `es=40`):** **`19` total (`16` complete, `3` pruned, `0` fail)** — exact match SQLite ↔ JSON:
  - `m0` (`ashrae_standard_lgbm_m0`): `6` (`4C / 2P / 0F`), best `trial #2 = 0.472900` — **`0` param mismatches** vs `best_params.json`
  - `m1` (`ashrae_standard_lgbm_m1`): `3` (`3C / 0P / 0F`), best `trial #1 = 1.006327` — **`0` param mismatches**
  - `m2` (`ashrae_standard_lgbm_m2`): `5` (`5C / 0P / 0F`), best `trial #4 = 1.079100` — **`0` param mismatches**
  - `m3` (`ashrae_standard_lgbm_m3`): `5` (`4C / 1P / 0F`), best `trial #2 = 1.179056` — **`0` param mismatches**
- **`D05` CatBoost (`max_iters=450`, `es=35`):** **`12` total (`12` complete, `0` pruned, `0` fail)** — exact match SQLite ↔ JSON:
  - `m0` (`ashrae_standard_catboost_m0`): `2` (`2C / 0P / 0F`), best `trial #1 = 0.486117` — **`0` param mismatches** vs `best_params.json` (incl. packed `extra_params`)
  - `m1` (`ashrae_standard_catboost_m1`): `3` (`3C / 0P / 0F`), best `trial #0 = 1.110422` — **`0` param mismatches**
  - `m2` (`ashrae_standard_catboost_m2`): `3` (`3C / 0P / 0F`), best `trial #0 = 1.153081` — **`0` param mismatches**
  - `m3` (`ashrae_standard_catboost_m3`): `4` (`4C / 0P / 0F`), best `trial #2 = 1.203792` — **`0` param mismatches**
- All completed objective values verified strictly finite and `> 0`.

---

## 3. Full `D04` & `D05` OOF `.npy` Validation & Direct Recomputation

### 3.1. 8 / 8 OOF `.npy` Files (`data/cache/full/oof/D0{4,5}_m{0..3}_oof.npy`, `mmap_mode="r"`)
- **PASS** — exact shapes matching raw meter counts (`M0=12,060,910 | M1=4,182,440 | M2=2,708,713 | M3=1,264,037`; total `20,216,100` per exp), `dtype=float64`, **0 `NaN`**, **0 `inf`**, all values **`>= 0.0`**.

### 3.2. Direct Streaming RMSLE Recomputation for `D04` (vs `train_base_a09_m{0..3}.parquet` + `common.eval_mask`)
- `m0`: `0.496349200244` vs manifest `0.496349200244` (`diff = 1.110e-16`)
- `m1`: `1.035292741157` vs manifest `1.035292741157` (`diff = 2.220e-16`)
- `m2`: `1.135561450499` vs manifest `1.135561450499` (`diff = 4.441e-16`)
- `m3`: `1.296995978679` vs manifest `1.296995978679` (`diff = 2.220e-16`)
- **Pooled masked (`n = 19,867,540`):** `0.808523028234` (`diff = 1.110e-16`)
- **Pooled all-rows (`n = 20,216,100`):** `1.061857276542` (`diff = 8.882e-16`)

### 3.3. Manifests (`D04_full.json`, `D05_full.json`) & Algebraic Pooled Consistency
- **2 / 2 PASS** — strict JSON (0 `NaN`/`Infinity`), all 29 Master Prompt §11 required keys present, `status == "PASS"`, `profile == "full"`, `meters == [0, 1, 2, 3]`, **`protocol_tag == "selection_cv"`** (`DEC-006`), zero missing metrics encoded as `0`, peak RSS strictly `< 6.5 GiB` soft cap:
  - **`D04_full.json`:** masked **`0.808523028234`** (`Δ_D00=-0.029450`, `Δ_D01=-0.002639`), all-rows **`1.061857276542`**, decision `accept` (`4/4` vs `D00`, `3/4` vs `D01`), runtime `48.67m`, peak **`4.7883 GiB`**, algebraic pooled err `0.00e+00` (from meters) / `0.00e+00` (from folds).
  - **`D05_full.json`:** masked **`0.897059804339`** (`Δ_D00=+0.059087`, `Δ_D02=-0.079515`), all-rows **`1.125447199254`**, decision `reject` vs `D00` (`1/4`; M3 `1.325798` beats `D00` `1.333137`, and `4/4` beats `D02` `0.976574`), runtime `61.21m`, peak **`5.2041 GiB`**, algebraic pooled err `1.11e-16` (from meters) / `0.00e+00` (from folds).

---

## 4. Diff & Repository Integrity Review

- **`src/*.py` integrity:** **PASS** — `git diff --stat a1c1aac HEAD -- src/` empty & `git status --short src/` empty (zero edits to any `src/` module since `a1c1aac`).
- **`git show acd6f51 -- scripts/task_D.py` (`+275/-32`L):** **CLEAN / PASS** — adds `#55` Optuna search spaces (`_suggest_lgbm_params`, `_suggest_catboost_params`), seeded `study.enqueue_trial`, `_pack_catboost_extra_params` (`rsm`, `border_count`, `max_ctr_complexity`), combined trial JSON export, and CLI options (`--timeout-by-meter`, `--tune-max-iters`, `--tune-es-rounds`, `--eval-iters`). Keeps `study.optimize(..., n_jobs=1)` (zero nested parallelism), zero `test.csv` access, zero leakage/mask changes.
- **`results/historical/*`:** **4 / 4 PASS** (`mode=0o444`, byte-identical to `task_{A,B}/`).

---

## 5. Non-Blocking `INFO` Observations
- **`D04` `M0` early stopping nuance:** Under verbatim contract `X_val` passing (unmasked, retaining Site 0 M0 `<2016-05-21` zero-fault rows in Folds 0 & 1), tuned `M0` (`lr=0.0777, num_leaves=223`) stopped early on F0/F1 (`36`/`175` trees), yielding `M0=0.496349` (`+0.010759` vs `D01` `0.485590`), while `M1–M3` all improved sharply (`-0.0125`, `-0.0118`, `-0.0081`). Preserves strict contract validation semantics without dropping validation rows; properly handled downstream by per-meter blending with `D01`.
- **Minor provenance note:** Per-meter entries in `optuna_{lgbm,catboost}_standard_trials.json` store `profile="standard"` and `storage_db=.../data/cache/standard/optuna/...` (not `rows_total` directly); row counts (`5,475,543` total across 297 buildings) are recorded in `data/cache/standard/manifest.json`.
