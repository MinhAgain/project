# Independent Gate G1 Sign-Off Audit (`W1-QA-SIGN-G1`)

- **Task ID:** `W1-QA-SIGN-G1` | **Role:** `qa-verifier` (independent from `data-eng`)
- **Prior code verification:** `G1-code: PASS` (`#27`, `logs/workers/qa-verifier/w1_g0_ab_models_audit.md` — `src/config.py` `464/464 B` & `src/common.py` `4,054/4,054 B` 0-byte diff vs `PROJECT_CONTRACT.md` §3; `tests/test_data.py` + `tests/test_cleaning.py` `52 passed, 0 failed, 0 skipped`, exit `0`).
- **Source submission:** `W1-PREP-AND-FULL-AB` (`#38`, `logs/workers/data-eng/w1_full_ab_repro.md`).
- **Mode:** Read-only verification (`LIGHT`, zero edits to `results/`, `artifacts/`, `src/`, `tests/`).

---

## 1. Official Independent Recommendation

- **Gate `G1` (Integrated Task A/B, tests, full 20,216,100-row baseline & reproduction): `PASS`**
- **Blocking defects:** **0** (`0 CRITICAL / 0 HIGH / 0 MEDIUM / 0 LOW`).

---

## 2. Check-by-Check Verification Evidence

### 2.1. Exact 7-Column Contract CSVs (`PROJECT_CONTRACT.md` §4)
Required header: `exp_id,description,rmsle,rmsle_all_rows,delta_vs_base,decision,runtime_min`.
- `results/ablation_A.csv`: **PASS** — exact 7 columns, 2 rows (`A00`, `A09`), all numeric entries finite, zero smoke leakage.
- `results/ablation_B.csv`: **PASS** — exact 7 columns, 4 rows (`B00`, `B01`, `B03a`, `B05`), all numeric entries finite, zero smoke leakage.

### 2.2. Historical vs Reproduced Parity (`20,216,100` rows, 4-fold month CV)

| `exp_id` | Repro `rmsle` | Hist `rmsle` | `Δ` (`rmsle`) | Repro `all_rows` | Hist `all_rows` | `Δ` (`all_rows`) | `delta_vs_base` | Decision | Runtime (min) | Peak RAM (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `A00` | `1.011990` | `1.011991` | `-1.0e-6` | `1.058077` | `1.058076` | `+1.0e-6` | `0.000000` | `baseline` | `4.834` | `3.363` |
| `A09` | `1.006462` | `1.006458` | `+4.0e-6` | `1.052721` | `1.052719` | `+2.0e-6` | `-0.005528` | `accept` (4/4) | `5.161` | `3.363` |
| `B00` | `1.017312` | `1.017312` | **`0.0`** | `1.067771` | `1.067770` | `+1.0e-6` | `0.000000` | `baseline` | `4.449` | `2.866` |
| `B01` | `0.951664` | `0.951666` | `-2.0e-6` | `1.167403` | `1.167404` | `-1.0e-6` | `-0.065648` | `accept` (4/4) | `4.650` | `2.866` |
| `B03a` | `0.947184` | `0.947184` | **`0.0`** | `1.164176` | `1.164176` | **`0.0`** | `-0.070128` | `accept` (4/4) | `5.080` | `2.866` |
| `B05` (`=C00`) | **`0.947198`** | `0.947198` | **`0.0`** | **`1.165051`** | `1.165051` | **`0.0`** | `-0.070114` | `accept` (4/4) | `5.142` | `2.944` |

- Overall `max |Δ|` across masked & all-rows RMSLE: **`4.0e-6`**.
- Max per-meter `|Δ|` across all experiments: `A09` `M1` `1.217244` vs historical `1.217222` (`task_A_historical.md:122`, **`+2.2e-5 <= 2.5e-5`**, expected float rounding under LightGBM `4.7.0` on ARM64).
- Exact **`0.000000`** masked RMSLE match on `B00`, `B03a`, and `B05`.

### 2.3. Companion Details CSVs & Pooled OOF / Cleaning Consistency
- `results/ablation_A_details.csv` (2 rows, 22 cols) & regenerated `results/ablation_B_details.csv` (4 rows, 27 cols):
  - **PASS** — numeric/decision parity against 7-col CSVs exact (`diff <= 1e-9`), all rows tagged `profile == "full"`.
  - Contains `pooled_oof_rmsle`, `rmsle_meter0..3`, `rmsle_fold0..3`, `meters_not_worse`, `significant_0005`, `peak_ram_gib`, `manifest_path`.
  - `ablation_B_details.csv` includes `removed_pct_all` (`2.1467%` for `B05`) & `removed_pct_meter0..3` (`3.0863% / 0.8785% / 0.7879% / 0.2897%`) and `b00_vs_c00_relation`.
- Independent pooled OOF algebraic cross-check on `B05_full.json` (`n_total = 20,216,100`, `n_masked_kept = 19,867,540`, `n_masked_excluded = 348,560`):
  - `manifest.pooled_oof_rmsle = 0.947197953759`
  - `sqrt(sum_m(n_m * rmsle_m^2) / sum_m(n_m)) = 0.947197953759` (exact 12-decimal match)
  - `sqrt(sum_f(n_f * rmsle_f^2) / sum_f(n_f)) = 0.947197953759` (exact 12-decimal match)
- `B05` cleaning count: `rows.cleaning_summary.total_removed_across_folds = 1,301,961` across 4 outer folds → `1,301,961 / 3 = 433,987.00` rows removed (`2.1467%`), matching historical `433,987` exactly.

### 2.4. Master Prompt §11 Manifests (`artifacts/manifests/{A00,A09,B00,B01,B03a,B05}_full.json`)
- **6 / 6 PASS** — valid strict JSON (zero `NaN`/`Infinity` literals), all 29 required §11 keys present, `status == "PASS"`, `profile == "full"`, `meters == [0, 1, 2, 3]`, `rows.total == 20,216,100`, `rmsle_masked == pooled_oof_rmsle`, all per-meter `M0–M3` and per-fold `F0–F3` scores positive & finite (zero missing metrics encoded as `0`), peak RSS `2.866–3.363 GiB` (well below `6.5 GiB` soft budget).

### 2.5. Historical Read-Only Integrity & Cache Disk Usage
- `results/historical/*`: **4 / 4 PASS** — all `mode=0o444` and byte-identical to originals (`ablation_A_historical.csv` `1,151 B`, `ablation_B_historical.csv` `1,128 B`, `task_A_historical.md` `21,094 B`, `task_B_historical.md` `19,862 B`).
- `data/cache/` disk usage: **`1.1044 GiB` (`1,185,880,816 B`) `<= 25.0 GiB` PASS** (`full`: `1.0257 GiB`, `smoke`: `0.0413 GiB`, `standard`: `0.0375 GiB`).

### 2.6. `B05 == C00` Integrated Baseline Documentation
- Confirmed explicitly documented in `artifacts/manifests/B05_full.json` (`params.b00_vs_c00_relation: "equals_C00_integrated_baseline"`, `notes` L173), `results/ablation_B_details.csv` (`b00_vs_c00_relation` column), and `logs/workers/data-eng/w1_full_ab_repro.md` (L55–57): `B05` (`0.947198`, all-rows `1.165051`) is the `C00` anchor (`A09 + B05 + BasicFeatures`), distinct from `A09` (`AFeatures` 18 cols) and `B00` (no cleaning).

---

## 3. Non-Blocking `INFO` Notes
- `ablation_B_details.csv` stores removal **percentages** (`removed_pct_*`) matching historical Task B schema, while integer outer-fold sum (`total_removed_across_folds = 1,301,961` = `3 × 433,987`) is recorded in `B05_full.json` and full 12-month per-meter counts (`372,241 / 36,741 / 21,343 / 3,662`) in `w1_full_ab_repro.md`.
- Two previously noted `LOW` items (`src/data.py:9` stale docstring, `src/evaluation.py:768` `None` format guard) remain intentionally deferred by `data-eng` to preserve cache `code_fingerprint` during heavy runs; neither affects any Phase 01 output.
