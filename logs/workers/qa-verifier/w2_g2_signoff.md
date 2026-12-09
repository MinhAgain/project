# Independent Gate G2 Sign-Off Audit (`W2-QA-SIGN-G2`)

- **Task ID:** `W2-QA-SIGN-G2` | **Role:** `qa-verifier` (independent from `feature-eng`)
- **Prior verification:** `G3 PASS` (`#29`, `logs/workers/qa-verifier/w2_g3_leakage_audit.md` — `27/27` feature + leakage tests passed, AST 0 `meter_reading` refs outside `fit()`, bitwise `0.0` diff parity).
- **Source submission:** `W2-FULL-TASK-C` (`#47`, `logs/workers/feature-eng/w2_full_task_c.md`).
- **Mode:** Read-only verification (`LIGHT`, `OMP_NUM_THREADS=1`, zero edits to `results/`, `artifacts/`, `src/`, or `tests/`).

---

## 1. Official Independent Recommendation

- **Gate `G2` (Task C, feature schema, full 20,216,100-row 4-fold CV ablation `C00–C07`): `PASS`**
- **Blocking defects:** **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM / 0 LOW`).

---

## 2. Check-by-Check Verification Evidence

### 2.1. Exact 7-Column Contract CSV & Details Parity
- `results/ablation_C.csv`: **PASS** — exact `PROJECT_CONTRACT.md` §4 header (`exp_id,description,rmsle,rmsle_all_rows,delta_vs_base,decision,runtime_min`), 8 rows `C00..C07`, all numeric fields finite, zero smoke leakage.
- `results/ablation_C_details.csv` (8 rows × 37 cols): **PASS** — exact numeric/decision parity against `ablation_C.csv` (`diff <= 1e-9`), all rows `profile == "full"`, verified required columns (`rmsle_meter0..3`, `rmsle_fold0..3`, `pooled_oof_rmsle`, `significant_0005`, `meters_improved`, `meters_not_worse`, `feature_count`), exact feature counts `7, 22, 19, 14, 18, 15, 14, 52`.

### 2.2. `C00` vs `B05` Exact Parity (`0.000e+00`)
Compared `artifacts/manifests/C00_full.json` vs `artifacts/manifests/B05_full.json`:
- `rmsle_masked`: `0.947197953759` vs `0.947197953759` (`diff = 0.000e+00`)
- `rmsle_all_rows`: `1.165050710260` vs `1.165050710260` (`diff = 0.000e+00`)
- `pooled_oof_rmsle`: `0.947197953759` vs `0.947197953759` (`diff = 0.000e+00`)
- `meter0..3`: `0.584096402406`, `1.215301976877`, `1.357735924806`, `1.450178390840` (all `diff = 0.000e+00`)
- `fold0..3`: `0.924963150681`, `1.010287328221`, `0.935140368096`, `0.917591441132` (all `diff = 0.000e+00`)

### 2.3. Independent `DEC-004` Recomputation & Pooled OOF Algebraic Consistency (`n_masked = 19,867,540`)

| `exp_id` | Cols | `rmsle` | `all_rows` | `Δ vs C00` | `not_worse` | `improved` | `sig_0005` | Recomputed / CSV | Max Pooled Err | Runtime (m) | Peak RAM (GiB) |
|---|---:|---:|---:|---:|---:|---:|:---:|---|---:|---:|---:|
| `C00` | 7 | `0.947198` | `1.165051` | `0.000000` | — | — | `False` | `baseline` / `baseline` | `1.11e-16` | `5.193` | `2.3449` |
| `C01` | 22 | `0.942642` | `1.167290` | `-0.004556` | `4/4` | `4/4` | `True` | **`accept`** / `accept` | `1.11e-16` | `5.970` | `3.7108` |
| `C02` | 19 | `0.842917` | `1.081218` | `-0.104281` | `4/4` | `4/4` | `True` | **`accept`** / `accept` | `0.00e+00` | `6.016` | `3.7108` |
| `C03` | 14 | `0.946239` | `1.163491` | `-0.000959` | `3/4` | `3/4` | `True` | **`accept`** / `accept` | `1.11e-16` | `5.304` | `3.7108` |
| `C04` | 18 | `0.941733` | `1.158747` | `-0.005465` | `3/4` | `3/4` | `True` | **`accept`** / `accept` | `0.00e+00` | `5.250` | `3.7108` |
| `C05` | 15 | `0.971426` | `1.184490` | `+0.024228` | `0/4` | `0/4` | `True` | **`reject`** / `reject` | `1.11e-16` | `5.227` | `3.7108` |
| `C06` | 14 | `0.981565` | `1.199379` | `+0.034367` | `0/4` | `0/4` | `True` | **`reject`** / `reject` | `1.11e-16` | `6.298` | `3.7108` |
| `C07` | 52 | **`0.837973`** | `1.083598` | `-0.109225` | `4/4` | `4/4` | `True` | **`accept`** / `accept` | `0.00e+00` | `8.868` | `3.7108` |

- **`C07` vs best individual group (`C02`):** `accept` (`Δ = -0.004944`, `3/4` meters non-worsening: `M0: -0.008589`, `M1: -0.005780`, `M2: +0.004253`, `M3: -0.011370`).
- All 8/8 `DEC-004` decisions, `meters_not_worse`, `meters_improved`, and `significant_0005` flags match CSV/manifests 100%; pooled-from-meters and pooled-from-folds match `pooled_oof_rmsle` to machine epsilon (`<= 1.11e-16`).

### 2.4. `results/selected_features.json` & `src/pipeline.py` Interop
- **PASS** — all 16 canonical keys present: `selected_exp_id="C07"`, `profile="full"`, `accepted_groups=["C01","C02","C03","C04"]`, `rejected_groups=["C05","C06"]`, `feature_count=52`, `requires_weather_features=True`, `categorical_cols=["building_id","site_id","primary_use_code"]`.
- `pipeline.load_selected_features("full")` / `resolve_selected_feature_kwargs("full")`: **PASS** (`source="file"`, `selected_exp_id="C07"`, `n_features=52`; `FeatureBuilder(**kw)` yields exact matching `feature_names_` and `categorical_cols`).

### 2.5. Manifests, `src/features.py` G3 Hash, Historical & Cache Integrity
- `artifacts/manifests/C0{0..7}_full.json`: **8 / 8 PASS** — valid strict JSON (zero `NaN`/`Infinity`), all 29 §11 keys present, `status == "PASS"`, `profile == "full"`, `meters == [0,1,2,3]`, all `M0–M3` & `F0–F3` finite `> 0`, peak RSS `<= 3.7108 GiB` (well under `6.5 GiB` soft budget).
- `artifacts/manifests/feature_schema_full.json`: **PASS** — contains `experiment_schemas` (`C00..C07`) and `selected` (`selected_exp_id="C07"`, `n_features=52`, exact matching `feature_names` vs `results/selected_features.json`).
  - *`INFO` note:* `experiment_schemas["C07"].n_features` is `67` (reflects static `EXPERIMENT_CONFIGS["C07"]` all-6-groups-`True` template), while `selected.schema.n_features` is the dynamically accepted **`52`**. Documented cleanly.
- `src/features.py` G3 hash integrity: **INTACT / PASS** — zero diff vs `HEAD` commit `a1c1aac` (`checkpoint(g0-g1-g3)`), `mtime = Dec 9 00:23:29 2026` (`79,136 B`), git blob `87159b103443020e87fa788fdac47f56b043a6ed`, SHA-256 `f27659a5ee5c56d9cdf3ab64c7d483f93eda0e28dd57a4b8b08d566bbd23931e` — identical across all 8 `C00..C07` full manifests.
- `results/historical/*`: **4 / 4 PASS** (`mode=0o444`, byte-identical to `task_{A,B}/`).
- `data/cache/` disk usage: **`2.3774 GiB` (`2,552,733,920 B`) `<= 25.0 GiB` PASS** (`full`: `2.2477 GiB`, `smoke`: `0.0922 GiB`, `standard`: `0.0375 GiB`).

---

## 3. Impact Note: Freezing `FeatureBuilder()` 0-Arg Defaults to `C07` (52 cols)

If `FeatureBuilder.__init__` defaults are later switched to `use_operating_schedule=False, use_target_stats=False` (`C07`, 52 cols) to satisfy `PROJECT_CONTRACT.md` §5 default-constructor convention:
- **`tests/test_features.py`:** **0 tests impacted** (`test_feature_builder_zero_arg_constructor_and_no_mutation` at `L417` is group-agnostic; all `C00–C07` tests pass explicit `use_*` kwargs).
- **`tests/test_leakage.py`:** **0 tests impacted** (every test passes explicit `**ALL_GROUPS`, including `_SpyFeatureBuilder` at `L342`).
- **`tests/test_pipeline.py`:** **1 test impacted** — `test_run_cv_extended_parity_checkpoint_resume_and_invalidation` (`L586, L595, L613, L628`) passes bare `feat_mod.FeatureBuilder` while `_CountingProbeModel` reads `X["te_bldg_mean"]` → would raise `KeyError: 'te_bldg_mean'` unless updated to `lambda: feat_mod.FeatureBuilder(use_target_stats=True)` (keeping LOMO cross-fit parity coverage!). `test_selected_features_json_interop_task_c_to_pipeline` (`L918`) compares dynamically and is **not** impacted.
- **Timing note:** Defer flipping `src/features.py` defaults until **after** heavy `W3/W4` CV runs finish (or only when safe) to avoid changing `code_fingerprint` mid-run and invalidating compatible checkpoints; whenever flipped, re-run `tests/test_features.py` + `tests/test_leakage.py` + `tests/test_pipeline.py` to revalidate `G3` + `G9`.
