# W4-ENSEMBLE-FAST — Full 20.2M `D06` Ensemble Optimization, `cv_results.csv` & Error Analysis

- **Task ID:** `W4-ENSEMBLE-FAST` | **Role:** `ml-eng` | **Gate:** `G5` | **Resource class:** `HEAVY` (`logs/.heavy_job.lock` acquired via `--lock` and released; exclusive slot **FREE**).
- **Code changes:** **`0` edits** (`src/*.py` and `scripts/evaluate.py` untouched).
- **Smoke E2E (`--profile smoke --candidates D01..D05 --skip-ablations --skip-temporal --lock`):** **exit `0`** (~3s). Verified `results/ablation_D.csv` SHA-256 unchanged, no full `ensemble_weights.json`/`cv_results.csv` written, profile-scoped `*_smoke.*` created (`584,458` masked rows, `72` series), lock released.
- **Full runtime & RAM (`20,216,100` rows, `19,867,540` masked rows, `348,560` Site 0 M0 `<2016-05-21` excluded):**
  - Blending (`D06`): **`10.921s`** (`0.182 min`), peak RSS **`2.5043 GiB`**.
  - Error analysis: **`12.774s`**, peak RSS **`3.6008 GiB`** (well under `6.5 GiB` soft cap!).

---

## 1. Full 20.2M Pooled OOF Comparison (`results/cv_results.csv`)

| `exp_id` | Protocol Tag | Masked RMSLE | All-Rows RMSLE | `M0` | `M1` | `M2` | `M3` | `F0` | `F1` | `F2` | `F3` | Δ vs `D00` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D00` | `reference_cv` | `0.837973` | `1.083598` | `0.499047` | `1.087972` | `1.190159` | `1.333137` | `0.839872` | `0.894870` | `0.826640` | `0.789121` | `+0.000000` |
| `D01` | `selection_cv` | `0.811162` | `1.061330` | `0.485590` | `1.047796` | `1.147399` | `1.305060` | `0.815271` | `0.862639` | `0.797956` | `0.767652` | `-0.026811` |
| `D02` | `selection_cv` | `0.976574` | `1.190550` | `0.641102` | `1.285828` | `1.327316` | `1.391220` | `0.966190` | `1.037311` | `0.967902` | `0.934159` | `+0.138601` |
| `D03` | `reference_cv` | `1.087084` | `1.284187` | `0.635589` | `1.455417` | `1.561420` | `1.611762` | `1.067846` | `1.138326` | `1.085117` | `1.057129` | `+0.249111` |
| `D04` | `selection_cv` | `0.808523` | `1.061857` | `0.496349` | `1.035293` | `1.135561` | `1.296996` | `0.818305` | `0.859827` | `0.791522` | `0.763018` | `-0.029450` |
| `D05` | `selection_cv` | `0.897060` | `1.125447` | `0.559908` | `1.194928` | `1.233622` | `1.325798` | `0.891376` | `0.954164` | `0.887586` | `0.854243` | `+0.059087` |
| `D06_EQUAL` | `selection_cv_equal_weights` | `0.858975` | `1.098114` | `0.524433` | `1.126672` | `1.203232` | `1.321377` | `0.852043` | `0.917755` | `0.851459` | `0.813522` | `+0.021002` |
| `D06_SELCV` *(optimistic)* | `selection_cv` | `0.801895` | `1.055072` | `0.482251` | `1.033913` | `1.132870` | `1.290269` | `0.800698` | `0.855608` | `0.790188` | `0.759985` | `-0.036078` |
| **`D06` (`D06_CF`, selected)** | `selection_cv_cross_fitted_weights` | **`0.802827`** | **`1.055493`** | **`0.483660`** | **`1.034289`** | **`1.133371`** | **`1.292546`** | **`0.803146`** | **`0.855968`** | **`0.790478`** | **`0.760600`** | **`-0.035146`** |

- **`D06` decision (`DEC-004`):** **`accept`** (`4/4` meters improved vs `D00`, `Δ = -0.035146`; `4/4` improved vs best global single `D04`, `Δ = -0.005696`; `4/4` improved vs `D01`, `Δ = -0.008336`).
- **Same-OOF optimism gap (`DEC-006`):** `D06_CF − D06_SELCV = +0.000932` (`0.802827` vs `0.801895`). Note that while `D06` blend weights are cross-fitted fold-by-fold (unbiased), the underlying GBDT component OOFs used outer-validation early stopping (`selection_cv`).
- **Cumulative pipeline drop:** `A00` (`1.011990`) → `C00`/`B05` (`0.947198`) → `C07`/`D00` (`0.837973`) → **`D06` (`0.802827`, `-0.209163` / `-20.7%` vs `A00`!)**.

---

## 2. Per-Meter Raw SLSQP Weights & Negligible-Weight Pruning Analysis

| Meter | Best Single (RMSLE) | `D06_CF` Δ vs Best Single | Raw `selection_cv` Weights | Raw `cross_fitted` Mean Weights (`selected_weights`) |
|---|---|---:|---|---|
| `M0` | `D01` (`0.485590`) | **`-0.001930`** | `D01: 0.673849, D04: 0.326151` | `D01: 0.644605, D04: 0.355395` *(phantom: `D02=4.39e-18, D03=2.31e-18, D05=3.92e-18`)* |
| `M1` | `D04` (`1.035293`) | **`-0.001004`** | `D01: 0.239132, D04: 0.760868` | `D01: 0.239952, D04: 0.759020, D03: 0.001028` *(phantom: `D02=1.76e-18`)* |
| `M2` | `D04` (`1.135561`) | **`-0.002190`** | `D01: 0.300352, D04: 0.699648` | `D01: 0.303010, D04: 0.696049, D03: 0.000941` *(phantom: `D02=2.14e-18, D05=6.28e-19`)* |
| `M3` | `D04` (`1.296996`) | **`-0.004450`** | `D01: 0.215183, D04: 0.544430, D05: 0.230993, D03: 0.009394` | `D01: 0.209345, D04: 0.546799, D05: 0.223587, D03: 0.011293, D02: 0.008976` |

- **CRITICAL runtime finding (tiny `< 0.005` weights):** Because SLSQP returns `~1e-18` machine-epsilon residuals (`> 0.0`), leaving raw weights unpruned during `train.py` / `ablation_pipeline` would fit `18` models including `D02/D03/D05` on all 12M `M0` rows just to multiply them by `10^-18`!
- **Per-fold cross-fitted pruning sensitivity (exact 19,867,540 masked rows):**
  - `thr = 0.0` (raw, `18` active entries): `CF = 0.802827` (`all = 1.055493`) | `M0=0.483660, M1=1.034289, M2=1.133371, M3=1.292546`
  - `thr = 1e-6` (`13` active, drops only `1e-18` zeros): `CF = 0.802827` (`all = 1.055493`, **bit-exact!**)
  - **`thr = 0.005` (RECOMMENDED, `11` active — retains ALL 3 families on `M3`!):** **`CF = 0.802803`** (**`-0.000024` BETTER than raw!** `all = 1.055476`) | `M0=0.483660 (D01 0.6446 + D04 0.3554)`, `M1=1.034224 (D01 0.2402 + D04 0.7598)`, `M2=1.133342 (D01 0.3033 + D04 0.6967)`, `M3=1.292546 (D01 0.2093 + D04 0.5468 + D05 0.2236 + D03 0.0113 + D02 0.0090)`.
  - `thr = 0.015` (`9` active — `M3` becomes `D01 0.2137 + D04 0.5581 + D05 0.2282`): fixed-mean `0.801909` vs raw fixed-mean `0.801918`.

---

## 3. Estimated Runtime for `W4-INTEGRATED-EVAL` & `train.py`

Using exact measured per-meter full-CV runtimes (`D01=27.8m, D04=48.7m, D02_m3=2.1m, D03_m3=0.7m, D05_m3=7.3m`):

| Weight Policy | Active `(meter, model)` fits | Each Full 4-Fold CV Ablation (`NO_A`/`NO_B`/`NO_C`) | 3 Ablations (`NO_A,B,C`; `NO_D` reuses `D00`!) | Temporal `T1–9→T10–12` (1 fit) | Full-2016 `train.py` (1 fit, `×1.15` iters) |
|---|---:|---:|---:|---:|---:|
| Raw unpruned (`1e-18` kept!) | `18` | `~170 min` | `~8.5 hr` (**DO NOT RUN**) | `~42 min` | `~55 min` |
| **`thr = 0.005` (recommended)** | **`11`** | **`~86 min`** | **`~4.2 hr`** *(or fast `D04` single-model ablation `~2.4 hr`)* | **`~21 min`** | **`~28 min`** |
| `thr = 0.015` (`M3` drops `D02/D03`) | `9` | `~83 min` | `~4.1 hr` | `~20 min` | `~27 min` |

---

## 4. Full Error Analysis Highlights (`19,867,540` masked rows, `2,380` building-meter series)

- **Excluded Site 0 M0 `<2016-05-21` (`348,560` rows):** `RMSLE = 5.279875` (reflects clean model predicting realistic positive `log1p` loads on faulty meter-reading zeros!).
- **Signed residual quantiles (`pred_log − y_log`, `float32`):** `p01=-2.2227 | p05=-0.7693 | p10=-0.4355 | p25=-0.1737 | p50=-0.0157 | p75=+0.1280 | p90=+0.3963 | p95=+0.8297 | p99=+3.5306` (heavy right tail from uncleaned single-building zero outages where model predicts normal positive load!).
- **Absolute residual quantiles (`|pred_log − y_log|`):** `p25=0.0628 | p50=0.1518 | p75=0.3379 | p90=0.7943 | p95=1.4688 | p99=3.9962`.
- **By meter:** `M0: 0.483660 (mae=0.2206, bias=+0.0093)` | `M1: 1.034289 (mae=0.5063, bias=+0.0468)` | `M2: 1.133371 (mae=0.5989, bias=+0.0057)` | `M3: 1.292546 (mae=0.7409, bias=+0.0084)`.
- **By site (worst vs best):** Worst = **Site 14** (`1.2938`, `2.50M` rows), **Site 7** (`1.0939`), **Site 10** (`1.0526`), **Site 9** (`1.0092`, `bias=+0.0982`), **Site 6** (`0.9641`). Best = **Site 4** (`0.2243`), **Site 3** (`0.3253`), **Site 12** (`0.4411`).
- **By `primary_use`:** Worst = `Technology/science` (`1.0694`), `Healthcare` (`0.9739`), `Entertainment/public assembly` (`0.8907`). Best = `Parking` (`0.3056`), `Religious worship` (`0.3180`), `Warehouse/storage` (`0.4083`).
- **By month:** Highest = **October** (`1.0635`, `bias=+0.1338`, shoulder-season HVAC switchover & outages), **July** (`0.9054`, peak cooling), **January** (`0.8228`, peak heating). Lowest = **February** (`0.7065`), **April** (`0.7116`), **March** (`0.7147`).
- **Calibration (`log1p` prediction bins):** Tightly calibrated across the 95% bulk `[2.0, 9.0)` (`|bias| <= 0.0386`); extreme bin `[12.0, inf)` (`n=3,701`, incl. `building_id=1099` steam outlier) has `mean_pred=14.5339, mean_y=14.3584, bias=+0.1756, rmsle=2.8395`.
- **Worst & representative median series (no cherry-picking):**
  - Top 5 worst: `(bldg=1021, S10, M3, 4.5549, n=8775)`, `(53, S0, M0, 4.1416, n=207)`, `(783, S6, M2, 3.0810, n=2657)`, `(1272, S14, M1, 2.8791, n=8692)`, `(1232, S14, M1, 2.8407, n=8784)`.
  - Representative median (ranks ~1190/2380): `(727, S5, M0, Education, 0.4414)`, `(1289, S14, M0, Education, 0.4416)`, `(1361, S15, M1, Education, 0.4424)`.

---

## 5. Verified Artifacts & Integrity

- `results/ensemble_weights.json` (`ensemble_weights_smoke.json`) — 4/4 valid simplex PASS
- `results/ablation_D.csv` — exact 7-col contract schema, 7 rows `D00..D06` + `results/ablation_D_details.csv`
- `results/cv_results.csv` (`cv_results_smoke.csv`) — 10 rows (`D00..D05, D06_EQUAL, D06_SELCV, D06_CF, D06`)
- `results/error_analysis_full.json` + `results/error_by_{meter,site,primary_use,month}.csv` (+ `*_smoke.*`, verified matching `scripts/generate_report.py:1131-1134` verbatim!)
- `data/cache/full/oof/D06_m{0..3}_oof.npy` + `D06_selcv_m{0..3}_oof.npy` — **8/8 verified** (`float64`, exact shapes, `0` NaN/inf, `>= 0`)
- `artifacts/manifests/D06_full.json` (`D06_smoke.json`) — **29/29 §11 keys PASS**
- `data/cache/` total: **`4.5516 GiB <= 25.0 GiB` PASS** | `results/historical/*`: 4/4 `0o444` untouched | `logs/.heavy_job.lock`: released.
