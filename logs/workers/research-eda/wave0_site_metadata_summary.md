# Wave 0 Site Metadata, Weather & Holiday Mapping Audit (`W0-SITE-EDA`)

- **Role:** `research-eda` (Research & EDA) | **Gate:** `G0 / G2 prep` | **Mode:** Read-only lightweight EDA
- **Python:** `/opt/anaconda3/bin/python3` (`OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2`)
- **Sources loaded:** `building_metadata.csv` (1,449 rows), `weather_train.csv` (139,773 rows), `weather_test.csv` (277,243 rows). *Did NOT load `train.csv` or `test.csv`.*
- **Machine-readable companion:** `logs/workers/research-eda/wave0_site_metadata_summary.json`

---

## 1. Per-Site Building Metadata Profile (`building_metadata.csv`)

- **Totals:** `1,449` buildings across `16` sites (`0..15`), `16` `primary_use` categories.
- **Global `primary_use` top 5:** `Education` (`549`, 37.9%), `Office` (`279`, 19.3%), `Entertainment/public assembly` (`184`, 12.7%), `Public services` (`156`, 10.8%), `Lodging/residential` (`147`, 10.1%); remaining 11 classes total `134` buildings (`Other` 25, `Healthcare` 23, `Parking` 22, `Warehouse/storage` 13, `Manufacturing/industrial` 12, `Retail` 11, `Services` 10, `Technology/science` 6, `Food sales and service` 5, `Utility` 4, `Religious worship` 3).
- **Global missingness & ranges:**
  - `year_built`: `774 / 1,449` missing (`53.42%`), range `1900–2017`, median `1970`. **100% missing at 8 sites:** `[6, 8, 9, 10, 11, 12, 13, 14]`.
  - `floor_count`: `1,094 / 1,449` missing (`75.50%`), range `1–26`, median `3`. **100% missing at 9 sites:** `[0, 2, 3, 6, 9, 11, 13, 14, 15]`; **100% present at 6 sites:** `[1, 4, 5, 7, 8, 10]`; Site `12` is `75.0%` missing (`27/36`).
- **Correlations (pairwise non-null):** `r(log1p(square_feet), floor_count) = 0.5665`, `r(log1p(square_feet), year_built) = 0.0766`, `r(year_built, floor_count) = 0.0994` (matches `task_A.md` L64: `0.567` and `0.077`).

| Site | Bldgs | #Uses | Top `primary_use` (count) | `square_feet` min / median / max | `year_built` NA% | `floor_count` NA% |
|---:|---:|---:|---|---:|---:|---:|
| 0 | 105 | 7 | Education (30) | 283 / 52,957 / 487,433 | 0.0% | 100.0% |
| 1 | 51 | 5 | Education (22) | 5,374 / 57,673 / 174,601 | 21.6% | 0.0% |
| 2 | 135 | 12 | Education (61) | 1,022 / 71,421 / 809,530 | 30.4% | 100.0% |
| 3 | 274 | 11 | Education (92) | 801 / 35,137 / 850,354 | 51.8% | 100.0% |
| 4 | 91 | 7 | Education (66) | 387 / 68,146 / 420,885 | 2.2% | 0.0% |
| 5 | 89 | 8 | Education (49) | 3,853 / 28,363 / 270,034 | 1.1% | 0.0% |
| 6 | 44 | 5 | Education (15) | 13,512 / 67,430 / 401,753 | 100.0% | 100.0% |
| 7 | 15 | 1 | Education (15) | 64,583 / 290,625 / 764,237 | 6.7% | 0.0% |
| 8 | 70 | 5 | Public services (28) | 356 / 7,556 / 875,000 | 100.0% | 0.0% |
| 9 | 124 | 6 | Education (63) | 5,682 / 102,740 / 745,671 | 100.0% | 100.0% |
| 10 | 30 | 6 | Education (14) | 4,482 / 59,500 / 213,762 | 100.0% | 0.0% |
| 11 | 5 | 1 | Education (5) | 68,030 / 93,206 / 152,559 | 100.0% | 100.0% |
| 12 | 36 | 6 | Education (20) | 3,907 / 56,978 / 275,610 | 100.0% | 75.0% |
| 13 | 154 | 13 | Office (75) | 10,385 / 89,657 / 861,524 | 100.0% | 100.0% |
| 14 | 102 | 7 | Office (38) | 8,836 / 69,256 / 442,438 | 100.0% | 100.0% |
| 15 | 124 | 10 | Education (46) | 4,071 / 65,831 / 322,341 | 8.9% | 100.0% |

*(Full per-site `primary_use` counts, `square_feet` p25/mean/p75, and `year_built`/`floor_count` min/median/max are stored in the companion JSON.)*

---

## 2. Timezone Peak Hour Audit & `PEAK_LOCAL_HOUR` Sensitivity

Formula: `offset = ((PEAK_LOCAL_HOUR - peak_utc + 12) % 24) - 12`.

- **16/16 stability:** Every single site has the **exact same `peak_hour_utc`** across `train` (2016), `test` (2017–2018), AND `combined` (2016–2018) — zero train-vs-combined drift.
- **16/16 match with Task A historical offsets** (`task_A.md` L15–32).
- **Sensitivity to `PEAK_LOCAL_HOUR = 15` (proposed in `task_A.md` L175):** shifts **every** site `+1h` uniformly. While this pulls the 6 `-6h` sites (`3, 6, 7, 11, 14, 15`) to `-5h`, `-7h` (`9, 13`) to `-6h`, and `-8h` (`10`) to `-7h`, it simultaneously shifts **Sites 0 & 8 (`-5 → -4`), Site 4 (`-8 → -7`), AND the 3 UTC+0 sites (`1, 5, 12`: `0 → +1`)**. Note Sites `1, 5, 12` also have the flattest peaks (margins `0.033–0.075 °C` ahead of runner-up `15:00` UTC). Keep `PEAK_LOCAL_HOUR = 14` as contract v1.0 default; treat `15` only as an optional integration ablation.
- **Seasonal UTC peak shift (DJF winter vs JJA summer):** Ranges from `-2h` (Sites 0, 8: `20→18` UTC) and `-1h` (Sites 3, 4, 6, 9) to `0h` (Sites 2, 13, 14, 15) and `+1h` (Sites 1, 5, 7, 10, 11, 12). Note summer solar afternoon lengthening competes with coastal/continental thermal inertia (weather timestamps are in UTC, not DST-shifted).

| Site | Peak UTC (tr / te / all) | 2nd UTC | Margin (°C) | DJF / JJA Peak | `off` (14h) | Task A Hist | `off` (15h) |
|---:|---|---:|---:|---|---:|---:|---:|
| 0 | `19 / 19 / 19` | 20 | 0.157 | 20 / 18 | **-5** | -5 ✓ | -4 |
| 1 | `14 / 14 / 14` | 15 | 0.075 | 14 / 15 | **0** | 0 ✓ | +1 |
| 2 | `23 / 23 / 23` | 22 | 0.188 | 23 / 23 | **-9** | -9 ✓ | -8 |
| 3 | `20 / 20 / 20` | 19 | 0.086 | 20 / 19 | **-6** | -6 ✓ | -5 |
| 4 | `22 / 22 / 22` | 23 | 0.091 | 23 / 22 | **-8** | -8 ✓ | -7 |
| 5 | `14 / 14 / 14` | 15 | 0.051 | 14 / 15 | **0** | 0 ✓ | +1 |
| 6 | `20 / 20 / 20` | 19 | 0.150 | 20 / 19 | **-6** | -6 ✓ | -5 |
| 7 | `20 / 20 / 20` | 19 | 0.138 | 20 / 21 | **-6** | -6 ✓ | -5 |
| 8 | `19 / 19 / 19` | 20 | 0.157 | 20 / 18 | **-5** | -5 ✓ | -4 |
| 9 | `21 / 21 / 21` | 22 | 0.125 | 22 / 21 | **-7** | -7 ✓ | -6 |
| 10 | `22 / 22 / 22` | 23 | 0.112 | 22 / 23 | **-8** | -8 ✓ | -7 |
| 11 | `20 / 20 / 20` | 19 | 0.138 | 20 / 21 | **-6** | -6 ✓ | -5 |
| 12 | `14 / 14 / 14` | 15 | 0.033 | 14 / 15 | **0** | 0 ✓ | +1 |
| 13 | `21 / 21 / 21` | 22 | 0.100 | 21 / 21 | **-7** | -7 ✓ | -6 |
| 14 | `20 / 20 / 20` | 19 | 0.102 | 20 / 20 | **-6** | -6 ✓ | -5 |
| 15 | `20 / 20 / 20` | 19 | 0.064 | 20 / 20 | **-6** | -6 ✓ | -5 |

---

## 3. Per-Site Weather Statistics & Data Quality (`2016–2018`, `417,016` raw rows / `420,864` grid)

- **Identical weather station pairs (100% bit-exact across all 7 columns & timestamps):** **`(0, 8)`** and **`(7, 11)`**.
- **All-missing `(site_id, col)` pairs (6 total):** `(1, precip)`, `(5, precip)`, `(5, sea_level_pressure)`, `(7, cloud_coverage)`, `(11, cloud_coverage)`, `(12, precip)`.
- **Global missing-flag threshold check (`>= 5%`):**
  - `cloud_coverage`: raw `50.27%` / unshifted grid `50.72%` / shifted grid `50.73%` (flagged)
  - `precip_depth_1_hr`: raw `34.98%` / unshifted `35.58%` / shifted `35.59%` (flagged)
  - `sea_level_pressure`: raw `7.65%` / unshifted `8.49%` / shifted `8.51%` (flagged)
  - `wind_direction`: raw **`4.47%`** (`< 5%`!) / unshifted **`5.34%`** / shifted **`5.36%`** (flagged **only** after full grid expansion!)
  - `wind_speed` (`1.11%`), `dew_temperature` (`1.04%`), `air_temperature` (`0.97%`) stay `< 5%` on shifted grid.
- **Precipitation & wind conventions (important for Task C):**
  - `precip_depth_1_hr` has **`18,051` trace (`-1`) rows** and `0` rows `< -1`.
  - **Rain-only `NaN` encoding at Sites 7, 11, and 15!** On Sites **7 & 11** (`90.4%` missing), non-null count is `2,528` (`-1`: `0`, `0`: **`0`**, `>0`: **`2,528` = 100%**). On Site **15** (`77.7%` missing), non-null count is `5,869` (`-1`: `3,987`, `0`: **`0`**, `>0`: `1,882`). Linear interpolation inside `prepare_weather` therefore bridges dry `NaN` spells at Sites 7, 11, and 15 with non-zero interpolated precipitation! (Sites 7/11/15's `precip_depth_1_hr_missing` flag is vital for tree models to distinguish true rain from interpolated dry hours.)
  - `cloud_coverage` takes discrete okta-like integers `{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}` (note `9` = obscured sky in NOAA ISD).
  - `wind_direction`: `9.84%` of non-null rows equal `0.0` (calm/north); `9,454` rows equal `360.0`.

| Site | Miss hrs (`tr+te`) | `air_temp` min / med / max (°C) | Jan / Jul mean (°C) | `dew` med | `slp` min / med / max (hPa) | `precip` (`-1` / `0` / `>0`, max) | Grid NA%: `cc` / `pr` / `slp` / `wd` |
|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | 0 (`0+0`) | -2.8 / 23.9 / 36.1 | 15.6 / 27.4 | 18.9 | 981.0 / 1018.0 / 1036.3 | 1472 / 23659 / 1142 (597) | 43.2 / 0.1 / 1.5 / 2.8 |
| 1 | 254 (`21+233`) | -5.0 / 11.6 / 34.4 | 5.7 / 19.9 | 8.0 | 972.0 / 1017.0 / 1045.5 | ALL-NA | 79.8 / 100.0 / 1.4 / 1.0 |
| 2 | 1 (`1+0`) | 2.2 / 25.0 / 48.3 | 13.9 / 35.6 | 3.3 | 996.1 / 1010.7 / 1032.2 | 305 / 25644 / 267 (234) | 29.6 / 0.3 / 0.3 / 6.8 |
| 3 | 7 (`4+3`) | -12.8 / 16.1 / 37.8 | 2.9 / 27.3 | 10.0 | 988.2 / 1017.9 / 1043.7 | 2002 / 22595 / 1619 (345) | 43.7 / 0.3 / 2.1 / 1.6 |
| 4 | 5 (`1+4`) | 0.0 / 14.4 / 38.3 | 10.9 / 17.2 | 10.6 | 987.3 / 1016.4 / 1035.9 | 1047 / 22762 / 891 (130) | 46.6 / 6.1 / 0.8 / 1.2 |
| 5 | 308 (`29+279`) | -6.0 / 11.0 / 30.0 | 6.2 / 17.3 | 9.0 | ALL-NA | ALL-NA | 67.2 / 100.0 / 100.0 / 4.3 |
| 6 | 18 (`2+16`) | -16.1 / 16.1 / 37.2 | 3.2 / 26.1 | 9.4 | 986.8 / 1017.4 / 1042.7 | 1555 / 22964 / 1723 (287) | 36.0 / 0.2 / 2.2 / 8.4 |
| 7 | 1,117 (`170+947`) | -28.8 / 7.7 / 34.7 | -7.2 / 21.7 | 2.5 | 973.2 / 1015.4 / 1045.0 | **0 / 0 / 2528** (278) | 100.0 / 90.4 / 4.4 / 4.2 |
| 8 | 0 (`0+0`) | -2.8 / 23.9 / 36.1 | 15.6 / 27.4 | 18.9 | 981.0 / 1018.0 / 1036.3 | 1472 / 23659 / 1142 (597) | 43.2 / 0.1 / 1.5 / 2.8 |
| 9 | 43 (`4+39`) | -7.8 / 22.8 / 42.8 | 11.0 / 30.4 | 16.7 | 995.7 / 1015.4 / 1043.8 | 1144 / 23990 / 1057 (363) | 42.6 / 0.4 / 3.2 / 30.4 |
| 10 | 46 (`2+44`) | -19.4 / 10.6 / 38.3 | -2.1 / 27.2 | 0.0 | 988.7 / 1014.3 / 1050.1 | 1436 / 23686 / 1071 (102) | 28.8 / 0.4 / 2.0 / 6.2 |
| 11 | 1,117 (`170+947`) | -28.8 / 7.7 / 34.7 | -7.2 / 21.7 | 2.5 | 973.2 / 1015.4 / 1045.0 | **0 / 0 / 2528** (278) | 100.0 / 90.4 / 4.4 / 4.2 |
| 12 | 270 (`29+241`) | -4.8 / 10.0 / 26.3 | 5.8 / 15.7 | 7.0 | 968.2 / 1015.4 / 1041.9 | ALL-NA | 1.5 / 100.0 / 1.4 / 1.0 |
| 13 | 2 (`1+1`) | -28.9 / 10.0 / 37.8 | -7.5 / 23.9 | 2.8 | 981.6 / 1016.1 / 1046.5 | 2086 / 22099 / 1562 (434) | 49.8 / 2.1 / 1.2 / 2.6 |
| 14 | 11 (`7+4`) | -17.2 / 13.3 / 35.6 | 0.7 / 25.1 | 7.2 | 982.6 / 1016.6 / 1043.4 | 1545 / 22807 / 1811 (394) | 42.3 / 0.5 / 1.4 / 3.0 |
| 15 | 649 (`330+319`) | -23.9 / 9.4 / 34.4 | -3.3 / 21.3 | 5.0 | 984.5 / 1017.3 / 1044.6 | **3987 / 0 / 1882** (442) | 57.1 / 77.7 / 8.0 / 5.0 |

*(Note: `Site 5` reports 100.0% exact integer °C values for `air_temperature`.)*

---

## 4. Timezone Shift & `2016/2017` Boundary Inspection (`offset` at `PEAK_LOCAL_HOUR=14`)

Across the 13 negative-offset sites, `sum(|offset|) = 85` site-hour slots:

1. **Shifted before `2016-01-01 00:00` local (`2015-12-31`, dropped by grid merge):**
   - `85` theoretical slots → **`77` actual raw rows dropped** (`8` slots were already absent in `weather_train.csv`: `2016-01-01 00:00 UTC` on Sites `4, 6, 9, 10, 14, 15`, plus `04:00` and `05:00 UTC` on Site `15`).
2. **Pulled from `weather_test.csv` into `2016-12-31` local (train tail):**
   - `85` theoretical slots → **`79` actual raw rows pulled** (`6` slots missing in `weather_test.csv`: `2017-01-01 00:00 UTC` on Sites `4, 6, 9, 10, 14, 15`).
3. **End-of-2018 local tail gap (`2018-12-31`, no 2019 UTC source):**
   - Exactly **`85` forced missing site-hours** (forward-filled by `limit_direction="both"`): `S0/S8` 5h (`19:00–23:00`), `S3/S6/S7/S11/S14/S15` 6h (`18:00–23:00`), `S9/S13` 7h (`17:00–23:00`), `S4/S10` 8h (`16:00–23:00`), `S2` 9h (`15:00–23:00`).
   - Plus **1 extra raw missing hour** on Site 10 (`2018-12-31 04:00` local → `9` total missing hours on `2018-12-31`).
4. **Exact missing hours crossing `2016-12-31` / `2017-01-01` (`weather_train` → `weather_test`):**
   - Raw UTC `2017-01-01 00:00:00` is missing on **7 sites**: `4, 5, 6, 9, 10, 14, 15`.
   - Raw UTC other missing timestamps in `Dec 30 – Jan 02`: Sites `7 & 11` (`2016-12-31 17:00`, `2017-01-01 10:00, 11:00, 13:00`), Site `15` (`2017-01-02 09:00`).
   - **Shifted local `2016-12-31 23:00 ↔ 2017-01-01 00:00` columns bridged by interpolation:**
     - **Site 5 (`offset=0`):** `2017-01-01 00:00` absent → linear interp crosses the boundary on **all 5 non-all-NA columns** (`air_temperature`, `cloud_coverage`, `dew_temperature`, `wind_direction`, `wind_speed`).
     - **`cloud_coverage` only:** Sites `1, 2, 4, 10, 14`.
     - **`precip_depth_1_hr` only:** Sites `7, 11`.
     - **`cloud_coverage` + `precip_depth_1_hr`:** Site `15`.
     - **Zero crossing NaNs:** Sites `0, 3, 6, 8, 9, 12, 13`.

---

## 5. Evidence Audit: `site_id -> country` Mapping for Task C Holidays (`C05`)

> **Master Prompt §7 rule:** *"Holiday chỉ nếu site-country mapping có nguồn đủ tin; nếu không bỏ, ghi lý do."*

### Strictly separated evidence table

| Evidence Class | What IS supported | What is NOT supported / limits |
|---|---|---|
| **Official Kaggle CSV columns** (`building_metadata`, `weather_*`, `train`, `test`) | Only anonymized integers `site_id ∈ {0..15}`, `building_id`, `primary_use`, `square_feet`, `year_built`, `floor_count`, and weather observations. | **ZERO `country`, `city`, `state`, `province`, `timezone`, or `lat/lon` columns.** |
| **Directly verifiable meteorological facts** | • **100% Northern Hemisphere:** `Jul − Jan` mean temp is `+6.3 °C` (S4) to `+31.4 °C` (S13).<br>• **Longitude/UTC peak bands:** `14h` (`[1, 5, 12]`), `19h` (`[0, 8]`), `20h` (`[3, 6, 7, 11, 14, 15]`), `21h` (`[9, 13]`), `22h` (`[4, 10]`), `23h` (`[2]`).<br>• **Identical weather stations:** `(0, 8)` and `(7, 11)`.<br>• **Climate profiles:** e.g. hot arid S2 (`max 48.3 °C`, `dew med 3.3 °C`), subtropical humid S0/S8 (`dew med 18.9 °C`), maritime mild S1/S5/S12 (`Jan +5.7..+6.2 °C`, `Jul +15.7..+19.9 °C`), cold continental S7/S11/S13 (`min −28.8..−28.9 °C`). | UTC offset + climate alone span multiple countries/provinces in both Europe (`UTC+0`: UK/IE/PT) and North America (`UTC−5` to `−8`: US/CA/MX). |
| **Secondary station-reporting clues** (verifiable from raw digits, **not** official labels) | • **Contract note:** `PROJECT_CONTRACT.md` L37 notes Site 0 uses `kBTU`.<br>• **°F → 0.1 °C rounding signature:** On **11 sites** `[0, 2, 3, 4, 6, 8, 9, 10, 13, 14, 15]`, the `.5` tenth digit of `air_temperature` occurs `0` times (S4/6/9/10/13/14/15) or `1` time (`0.004%`, S0/2/3/8) across ~26,200 rows — matching whole-°F conversion `(F−32)×5/9` rounded to 0.1 °C — and all 11 carry NOAA trace precip `-1`.<br>• **Native SI 0.1 °C:** Sites `[1, 7, 11, 12]` have `2,501–2,696` `.5` readings (`~10%`). Sites `7 & 11` report rain-only precip (`0` zeros, `0` traces).<br>• **Integer °C only:** Site `5` has `100.0%` exact integer °C (`slp` & `precip` 100% NaN). | **Cannot uniquely identify country or sub-national holiday calendars:** cannot distinguish UK vs Ireland (nor England vs Scotland vs Northern Ireland bank holidays) among S1/S5/S12; cannot distinguish Canadian provinces (e.g. QC vs ON) on S7/S11; cannot recover university academic breaks even though `Education` is `549/1,449` (`37.9%`) of buildings (and `100%` of S7 & S11). |

### Verdict for `DECISIONS.md`
- **RECOMMENDED DECISION: `DROP` site-specific country public holidays from the default `C05` production feature set.**
- **Rationale:** Official Kaggle files contain no country/city/province labels, and meteorological clues alone cannot reliably assign sub-national bank/provincial holidays (or academic calendars). Hardcoding external Kaggle forum guesses as ground truth violates Master Prompt §7's source-reliability standard.
- **What `C05` should implement instead:** Fully dataset-verifiable **operating-schedule features** — `hour_of_week` (`0..167`), `is_weekend`, `is_business_hour` / workday window indicators, and `primary_use`-aware operating-hour encodings (`Education` vs `Office` vs `Lodging/residential` vs `Healthcare`).
- **If a holiday sensitivity check is later desired:** It must explicitly cite a verified primary external source in `DECISIONS.md` (not anonymous forum guesses) and be logged as an optional `EXTERNAL-PRIOR / DIAGNOSTIC` comparison, noting unmodeled sub-national & university calendars.

---

## 6. Key `#5` (`W0-AB-AUDIT`) & `#6` (`W0-DATA`) Facts Consolidated for `DECISIONS.md` & Baseline Table

| Anchor | Data Prep | Features | Cleaning | `rmsle` (`eval_mask`) | `rmsle_all_rows` | Delta vs Own Base | Source |
|---|---|---|---|---:|---:|---:|---|
| *Raw + Basic* | Raw | `BasicFeatures` (7) | None | **NOT LOGGED** | **NOT LOGGED** | — | Missing historical anchor (run in Wave 1) |
| `A00` (hist) | Raw | `AFeatures` (14) | None | `1.011991` | `1.058076` | `0.000000` | `task_A/results/ablation_A.csv` |
| `A09` (hist) | `data.py` default | `AFeatures` (18) | None | `1.006458` | `1.052719` | `-0.005533` | `task_A/results/ablation_A.csv` |
| `B00` (hist) | `data.py` default | `BasicFeatures` (7) | None | `1.017312` | `1.067770` | `0.000000` | `task_B/results/ablation_B.csv` |
| `B03a` (hist) | `data.py` default | `BasicFeatures` (7) | Rule 3 strict | `0.947184` | `1.164176` | `-0.070128` | `task_B/results/ablation_B.csv` |
| `B05` (hist) | `data.py` default | `BasicFeatures` (7) | Rule 1 + Rule 3 (`2.15%`) | `0.947198` | `1.165051` | `-0.070114` | `task_B/results/ablation_B.csv` |

**Key discrepancies & decision items to lock in `DECISIONS.md`:**
1. **`A00` vs `B00` baseline gap:** `B00 − A00 = +0.005321`; `B00 − A09 = +0.010854` because `B00` dropped 11 `AFeatures` columns (`year_built`, `floor_count`, 5 weather cols, 4 `*_missing` flags). Consequently `B05` (`0.947198`) is worse than `A09` (`1.006458`) on M2 (`+0.005858`) and M3 (`+0.004938`). Task C must retain all Task A columns + 4 `*_missing` flags.
2. **Site 0 M0 `< 2016-05-21` micro-check (`#5` vs `#6`):** `data-eng` (#6) counted `344,577` zeros out of `348,560` rows → **`3,983` non-zero rows**, whereas `task_B.md` L137 quotes **`3,989`** leftover rows (`+6` rows). Likely `3,983` non-zeros + `6` zeros inside the 7 early-May hours where `zero_frac < 0.80` (`3,384h − 3,377h`). Confirm during Wave 1 `B05` reproduction.
3. **Missing historical files:** `task_B/results/ablation_B_details.csv` (breaks `task_B.py:load_b00_reference()` → `pending_b00`), Task A optional per-meter JSON, unrun `B05b` in `cleaning.py:ABLATION_REGISTRY`, and EDA/plotting scripts (only `plot_temperature_alignment` exists in `data.py`).
4. **Script compatibility & acceptance policy:** Top-level `scikit-learn` import in `data.py` (omitted from `PROJECT_CONTRACT.md` L59); Windows `ctypes.windll` in `get_ram_info()` (safely caught); non-contract kwarg/helpers (`prepare_weather(..., verbose=False)`, `validate_*`, `get_ablation_clean_fn`); hardcoded `A00_REF_SCORES` in `task_A.py`; hardcoded 4-meter/16-fold loops; CRLF line endings in both historical CSVs; acceptance threshold mismatch (`delta < 0` in `task_A.py` vs `delta <= -0.0005` in `task_B.py`); `A01`/`A03` set `build_grid=True` in code; Rule 3 `dt != 1h` breaks can truncate M1–M3 seasonal zero spells crossing held-out CV months into `<= 168h` stubs.
5. **Rain-only `precip_depth_1_hr` caveat (new in `W0-SITE-EDA`):** Sites `7, 11, 15` contain **zero `0.0` precipitation entries** (dry hours are `NaN`). Keep `prepare_weather` unchanged per contract for G1 reproducibility, retain `precip_depth_1_hr_missing`, and document this before deriving rolling precipitation features in Task C.
