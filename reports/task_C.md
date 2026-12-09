# Task C: Kỹ thuật đặc trưng (Feature Engineering)

> **Dữ liệu đầu vào:** Toàn bộ tập train thật Kaggle `ashrae-energy-prediction` (`20,216,100` dòng, 4 loại meter, `1,449` tòa nhà trên 16 site), đi qua chuỗi chuẩn hóa **`A09`** (`prepare_weather` → **`add_weather_features`** → `prepare_building` → `build_base`) và lọc dị thường **`B05`** (`make_clean_mask`, chỉ chạy trên tập train ngoài: loại `1,301,961` dòng trên 4 fold = `3 × 433,987` = **`2.1467%`**). Lưới thời tiết đã làm giàu lưu tại `data/cache/full/weather_features.parquet` (`17.35 MiB`, `420,864` dòng = `16 site × 26,304 giờ` liên tục `2016–2018`, fp `78a7292e70b4`).
> **Giao thức & độ đo:** 4-fold cross-validation theo tháng `fold_id = (month - 1) % 4` (`F0={1,5,9}`, `F1={2,6,10}`, `F2={3,7,11}`, `F3={4,8,12}`, `SEED=42`), giữ nguyên `src/config.py` và `src/common.py` **100% nguyên văn** (`DEC-003`). Mô hình cố định `BasicModel` (`LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=42)`, wrapper `n_jobs=6` cho ARM64), nhãn giao thức `reference_cv` (không dùng early stopping trên validation ngoài). Độ đo chính: **pooled OOF RMSLE** trên `eval_mask` (`19,867,540` dòng hợp lệ; loại `348,560` dòng lỗi điện Site 0 `< 2016-05-21`).
> **Truy xuất nguồn (Provenance):** `results/ablation_C.csv` (7 cột hợp đồng), `results/ablation_C_details.csv` (37 cột), `results/selected_features.json`, `artifacts/manifests/C0{0..7}_full.json`, `artifacts/manifests/feature_schema_full.json`. `dataset_fingerprint = af5ea67f68e5...`, `code_version = e10f28a7b246...`, `src/features.py` SHA-256 `f27659a5ee5c` (**bất biến** sau kiểm định rò rỉ độc lập **Gate `G3: PASS`**, `27/27` test trong `#29`).
> **Quy tắc chấp nhận (`DEC-004`):** `ACCEPT` khi và chỉ khi `delta_vs_base < 0` **và** `>= 3/4` meter có `delta_meter <= 0.0` (so 1-đổi-1 với mốc **`C00 = B05 = 0.947198`**); tổ hợp động `C07` phải đồng thời vượt `C00` và nhóm đơn tốt nhất (`C02`). Ghi kèm cờ `significant_0005` (`|delta| >= 0.0005`).

---

## Vấn đề (kèm số liệu EDA)

Kết thúc Phase 01 (Task A `A09` + Task B `B05`), mốc nền tích hợp `C00` (`BasicFeatures`, **7 cột**) đạt **`0.947198`** (all-rows `1.165051`) nhưng còn **5 khoảng trống thông tin và rủi ro rò rỉ nghiêm trọng**:

1. **Đánh rơi 11 cột đã chuẩn hóa của Task A (`DEC-014`):** `BasicFeatures` chỉ đọc `7` cột (`building_id`, `primary_use_code`, `square_feet`, `air_temperature`, `dew_temperature`, `hour`, `dayofweek`), bỏ qua `site_id`, `year_built` & `floor_count` (đã điền MICE), 5 cột thời tiết (`cloud_coverage`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_speed`, `wind_direction`) và toàn bộ 4 cờ `*_missing`. Hệ quả trực tiếp đã chứng minh ở Task B: dù đã lọc dị thường, `B05` (`0.947198`, 7 cột) vẫn **kém** `A09` (`1.006462`, 18 cột) trên hơi nước **`M2` (`1.357736` vs `1.351877`, `+0.005859`)** và nước nóng **`M3` (`1.450178` vs `1.445240`, `+0.004939`)**.
2. **Mã hóa mưa-rỗng ở `precip_depth_1_hr` (`DEC-020`):** Tại **Site 7 & Site 11** (`90.4%` `NaN`; `2,528` dòng khác `NaN` đều `> 0`, **`0` dòng `0.0`**) và **Site 15** (`77.7%` `NaN`; `3,987` trace `-1` + `1,882` `> 0`, **`0` dòng `0.0`**), giờ khô được mã hóa là `NaN` nên phép nội suy tuyến tính của `prepare_weather` bắc cầu giờ khô bằng giá trị khác `0`. Vì vậy Task C **bắt buộc giữ nguyên cả 4 cờ `*_missing`**, đặc biệt `precip_depth_1_hr_missing`, và **không** tạo tổng mưa trượt mù quáng trên giá trị nội suy giả.
3. **Thiếu biểu diễn chu kỳ mùa, vật lý nhiệt–ẩm và quán tính nhiệt tòa nhà:**
   - `BasicFeatures` không có `month`, `dayofyear`, `is_weekend`, `hour_of_week` hay mã hóa tuần hoàn `(sin, cos)` (khiến `23h → 0h`, `Chủ nhật → Thứ 2`, `31/12 → 01/01` bị đứt gãy; đồng thời năm 2016 là năm nhuận **366 ngày**, trong khi test 2017–2018 có **365 ngày**).
   - Phụ tải HVAC (`M1` nước lạnh, `M2` hơi nước, `M3` nước nóng) phụ thuộc **phi tuyến** vào độ ẩm tương đối (`RH`), nhiệt độ biểu kiến (apparent temperature), chênh lệch điểm sương, độ giờ sưởi/làm mát (`HDD`/`CDD`) và **trễ nhiệt 24h–72h** do khối nhiệt kết cấu tòa nhà (thermal mass).
4. **Không có nhãn quốc gia/thành phố chính thức cho ngày lễ (`DEC-019`):** Kiểm toán `W0-SITE-EDA` (`#12`) xác nhận các tệp CSV Kaggle gốc có **0** cột `country`, `city`, `state`, `province` hay `lat/lon`. Các dấu hiệu khí tượng (100% Bắc bán cầu `Jul−Jan = +6.3..+31.4 °C`, làm tròn `°F→0.1°C` ở 11 site, SI gốc ở 4 site, số nguyên `°C` ở Site 5) **không thể** phân biệt duy nhất UK vs Ireland, ngày lễ cấp bang/tỉnh, hay lịch nghỉ đại học (trong khi `Education` chiếm `549 / 1,449 = 37.9%` tòa nhà). Do đó `DEC-019` **loại bỏ hoàn toàn ngày lễ theo quốc gia** chưa kiểm chứng khỏi `C05`, thay bằng các chỉ báo lịch vận hành kiểm chứng được từ dữ liệu.
5. **Nguy cơ rò rỉ target (target leakage) trong `common.run_cv` (`DEC-007`):** Hàm nguyên văn `src/common.py:run_cv` truyền cột `meter_reading` trong **cả `tr` lẫn `va`**, cấp phát bản sao `.iloc` mới mỗi lần gọi và gọi `transform(va)` **hai lần**. Do đó **tuyệt đối không** được suy luận chế độ train từ `"meter_reading" in df.columns`, và phép mã hóa thống kê target (`C06`) cần cross-fitting theo khối thời gian nội bộ không dùng phép trừ `total - block` (vốn dễ gây triệt tiêu dấu phẩy động khi giá trị dị thường tới `1e9`).

---

## Các phương án đã thử

Mô-đun `src/features.py` (`1,993` dòng) cung cấp hai giao diện chuẩn hợp đồng: `add_weather_features(weather_prepared, *, base_temp_c=18.3, include_physical=True, include_rolling=True)` và lớp lai chống rò rỉ `FeatureBuilder` (`fit`, `transform`, `fit_transform_train`, `freeze_for_inference`, `transform_inference`, `get_schema`).

### 1. Sáu nhóm đặc trưng độc lập (`C01–C06`) & công thức chính xác

| Nhóm | Số cột thêm (tổng) | Danh sách cột & kiểu dữ liệu | Công thức / Định nghĩa chính xác trong `src/features.py` |
|---|---:|---|---|
| **`C00` (BASE)** | `7` (`7`) | `building_id` (`int16`), `primary_use_code` (`int8`), `square_feet`, `air_temperature`, `dew_temperature` (`float32`), `hour`, `dayofweek` (`int8`) | Khớp 100% `common.BasicFeatures`. Mã hóa phân loại không âm: giữ nguyên `id → id` khi `id <= 32766` (`unknown_code = max_seen + 1`), `primary_use_code ∈ {0..15}` (`unknown = 16`). |
| **`C01` (Expanded meta + 4 `*_missing`)** | `+15` (`22`) | `site_id` (`int8`), `log_square_feet`, `year_built`, `building_age`, `floor_count`, `sqft_per_floor`, `cloud_coverage`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_speed`, `wind_direction` (`float32`), `cloud_coverage_missing`, `precip_depth_1_hr_missing`, `sea_level_pressure_missing`, `wind_direction_missing` (`int8`) | `log_square_feet = log1p(max(square_feet, 0))`; `building_age = 2016.0 - year_built`; `sqft_per_floor = square_feet / floor_count` (chỉ khi `floor_count > 0`, ngược lại `NaN`). Giữ đủ 4 cờ `*_missing` của Task A (`DEC-020`; fallback `isna().astype(int8)` nếu thiếu). |
| **`C02` (Calendar & cyclic time)** | `+12` (`19`) | `month`, `is_weekend` (`int8`), `dayofyear`, `hour_of_week` (`int16`), `hour_{sin,cos}`, `dow_{sin,cos}`, `doy_{sin,cos}`, `month_{sin,cos}` (`float32`) | `is_weekend = (dow >= 5)`; `hour_of_week = dow * 24 + hour ∈ [0,167]`. Bảng tra LUT `float64 → float32`: `2πh/24`, `2πd/7`, `2π(m-1)/12`, và **`2π(doy-1)/D_y` nhận biết năm nhuận** (`D_y = 366` năm 2016; `365` năm 2017–2018). |
| **`C03` (Physical weather)** | `+7` (`14`) | `relative_humidity`, `apparent_temperature`, `dew_point_depression`, `hdd_hourly`, `cdd_hourly`, `wind_dir_sin`, `wind_dir_cos` (`float32`) | Xem công thức chi tiết bên dưới (`base_temp_c = 18.3 °C` = `65 °F`, khóa trước ablation; không sinh `±inf`, bảo toàn `NaN`). |
| **`C04` (Trailing rolling weather)** | `+11` (`18`) | `air_temp_roll_{mean,std,min,max}_24h`, `air_temp_roll_{mean,std}_72h`, `dew_temp_roll_mean_{24h,72h}`, `air_temp_diff_{1h,24h}`, `air_temp_range_24h` (`float32`) | Sắp xếp ổn định `lexsort` theo `(site_id, timestamp, orig_pos)`, chạy tách biệt từng `site_id` (bỏ qua `NaN` `site_id`), **`center=False`**, `min_periods=1`, **`ddof=0`** (giờ đầu có `std = 0.0` thay vì `NaN`), `diff_1h = T_t - T_{t-1}`, `diff_24h = T_t - T_{t-24}`, `range_24h = max(0, max_24h - min_24h)`. Khôi phục đúng thứ tự gốc. |
| **`C05` (Operating schedules — *0 holidays*)** | `+8` (`15`) | `is_business_hour`, `is_extended_work_hour`, `is_night`, `is_peak_cooling_hour`, `is_summer_break_season`, `is_winter_season`, `is_edu_summer`, `is_office_weekend` (`int8`) | Thuần túy từ thời gian & `primary_use` (`DEC-019`, **0 cột ngày lễ**): `business`: `T2–T6 & 8<=h<=17`; `extended`: `T2–T6 & 6<=h<=20`; `night`: `h<6 | h>=22`; `peak_cool`: `12<=h<=17`; `summer`: `m∈{6,7,8}`; `winter`: `m∈{12,1,2}`; `edu_summer`: `Education & summer`; `office_weekend`: `Office & weekend`. |
| **`C06` (LOMO target stats)** | `+7` (`14`) | `te_bldg_mean`, `te_bldg_std`, `te_bldg_hour_mean`, `te_bldg_dow_mean`, `te_bldg_how_mean`, `te_site_hour_mean`, `te_bldg_log_count` (`float32`) | Thống kê `log1p(meter_reading)` phân cấp empirical-Bayes fit trên outer train qua **LOMO nội bộ** (`DEC-007`). |

#### Công thức vật lý khí tượng chính xác (`C03` — `src/features.py` L265–272, L370–436)

1. **Độ ẩm tương đối `relative_humidity` (`[0, 100]` `%`, Magnus–Tetens, hằng số Alduchov & Eskridge 1996, $a = 17.625,\; b = 243.04$):**
   $$\gamma(x) = \frac{17.625\,x}{243.04 + x}, \qquad \text{RH} = \operatorname{clip}\!\Bigl(100 \cdot \exp\bigl(\operatorname{clip}(\gamma(T_d) - \gamma(T),\,-50,\,50)\bigr),\; 0,\; 100\Bigr)$$
   *(Điều kiện mẫu số $b + T > 10^{-6}$ và $b + T_d > 10^{-6}$; trả chính xác `100.0%` khi $T = T_d$.)*
2. **Nhiệt độ biểu kiến `apparent_temperature` (`°C`, công thức Steadman 1994 — Australian BoM, $a_{\text{BoM}} = 17.27,\; b_{\text{BoM}} = 237.7$):**
   $$e = \frac{\text{RH}}{100} \cdot 6.105 \cdot \exp\!\left(\operatorname{clip}\!\left(\frac{17.27\,T}{237.7 + T},\,-50,\,50\right)\right) \;\text{(hPa)}, \qquad \text{AT} = T + 0.33\,e - 0.70\,v - 4.00 \;\text{(°C)}$$
   trong đó $T$ là `air_temperature` (`°C`), $T_d$ là `dew_temperature` (`°C`), và $v$ là `wind_speed` (`m/s`).
3. **Độ chênh điểm sương `dew_point_depression` (`°C`):** $\text{DPD} = T - T_d$.
4. **Độ giờ sưởi & làm mát `hdd_hourly`, `cdd_hourly` (`°C·h`, với `base_temp_c` $T_{\text{base}} = 18.3\text{ °C} \approx 65\text{ °F}$ chuẩn ASHRAE khóa trước ablation):**
   $$\text{HDD}_{\text{hourly}} = \max(0,\; 18.3 - T), \qquad \text{CDD}_{\text{hourly}} = \max(0,\; T - 18.3)$$
   > **Phân biệt đơn vị giờ vs ngày:** `hdd_hourly`/`cdd_hourly` tính trên từng bước `1h` có đơn vị **`°C·h`** (tương đương độ chênh `°C` trong 1 giờ). Độ **ngày** (daily HDD/CDD, `°C·day`) bằng $\frac{1}{24}\sum_{h=0}^{23} \text{HDD}_{\text{hourly}, h}$ — **không** đồng nhất trực tiếp giá trị giờ với tổng ngày!
5. **Thành phần vòng tròn hướng gió `wind_dir_sin`, `wind_dir_cos` (không thứ nguyên, `[-1, 1]`):** $\sin(\theta \cdot \pi / 180)$ và $\cos(\theta \cdot \pi / 180)$.

> **Biên nhân quả cho `C04` & tuyên bố `transductive` (`DEC-017`):** `add_weather_features` được chạy **1 lần trên toàn bộ lưới 2016–2018 liên tục (`420,864` dòng)** *trước* `build_base()` và *trước* khi chia chunk `test.csv` (`1M` dòng/chunk), bảo đảm cửa sổ 24h/72h tại đầu mỗi chunk test khớp chính xác 100% với chạy batch. Dù các phép trượt là **chỉ nhìn quá khứ (`center=False`)**, đầu vào `weather_prepared` từ Task A vẫn đã nội suy hai chiều trên biến ngoại sinh thời tiết Kaggle — vì vậy **không tuyên bố đây là dự báo nhân quả trực tuyến (online causal forecasting)**.

### 2. Kiến trúc `FeatureBuilder` lai chống rò rỉ (`DEC-007`) & Gate `G3: PASS`

- **Quy tắc 0 (AST-verified):** `transform()` và `transform_inference()` **tuyệt đối không đọc `df["meter_reading"]`**. Quét AST toàn bộ `1,993` dòng `src/features.py` xác nhận tham chiếu thực thi tới `meter_reading` chỉ tồn tại trong `fit()` (`L1511, L1513, L1515`).
- **Cross-fitting phân cấp empirical-Bayes (`C06`) không rò rỉ:**
  - Phân hoạch khối nội bộ: mặc định **Leave-One-Month-Out (LOMO)** theo `year * 12 + (month - 1)` (`9` khối trong 4-fold CV; `12` khối trên full 2016); fallback deterministic `min(4, n_uniq_ts)` khối thời gian liên tiếp nếu chỉ có 1 tháng, hoặc prior trung lập `0.0` nếu `< 2` timestamp.
  - Chuỗi co (shrinkage): `global_meter` → `site` (`m_site=10.0`) → `building` (`m=10.0`) → `(bldg, hour)` (`m_hour=20.0`), `(bldg, dow)` (`m_dow=20.0`), `(bldg, how)` (`m_how=30.0`); và `(site, hour)` → `site` (`m_site=10.0`):
    $$\hat{\mu}_g = \frac{\sum_{i \in g} y_i + m\,\hat{\mu}_{\text{parent}}}{n_g + m}, \qquad \hat{\sigma}_g = \sqrt{\max\!\left(0,\; \frac{\sum_{i \in g}(y_i - \bar{y}_g)^2 + m\,\hat{\sigma}_{\text{parent}}^2}{n_g + m}\right)}, \quad y_i = \ln(1 + \text{meter\_reading}_i).$$
  - **Vòng lặp `mask = (block_ids != b)` tường minh + phương sai hai lượt có tâm (two-pass centered variance)** trong `float64` — **cấm** dùng phép trừ `total - block` hay `sum_sq - block_sum_sq`, triệt tiêu hoàn toàn sai số khử số học dưới tấn công nhiễu đối kháng `+1e9` và xen kẽ `0 / 1e12`.
  - Lưu ý `te_bldg_log_count = np.log1p(b_cnt)` dùng số đếm quan sát nội bộ chưa chuẩn hóa (`8/9` tháng ở LOMO CV so với `9/9` khi inference → độ dịch hằng số $\ln(9/8) \approx +0.1178$; và $\ln(12/11) \approx +0.0870$ trên full 2016).
- **Hai API tương thích & cứng hóa tuần tự hóa:**
  - *Tương thích `common.run_cv`:* `fit()` băm **BLAKE2b 32-byte** (theo chunk `500,000` dòng) chỉ trên `(n_rows, has_meter, building_id, meter, ts_sec)` (không băm target!). `transform(df, mode="auto")` so sánh bằng **`hmac.compare_digest`**; khớp & chưa freeze → `"train_oof"`, ngược lại → `"inference"`.
  - *API nội bộ (`run_cv_extended`, `train.py`, `predict.py`):* `fit_transform_train(tr)` → `freeze_for_inference()` → `transform_inference(va)` (chỉ transform `va` 1 lần).
  - **`freeze_for_inference()` & `__getstate__()`** xóa sạch **6/6** thuộc tính tạm (`_inner_oof_maps_`, `_inner_block_strategy_`, `_inner_block_keys_`, `_inner_block_edges_ns_`, `_fit_key_digest_`, `_fit_n_rows_`) và đặt `is_frozen_ = True`, ngăn mọi artifact nạp lại rơi vào `"train_oof"`.
- **Kiểm định độc lập Gate `G3: PASS` (`#29`, `logs/workers/qa-verifier/w2_g3_leakage_audit.md`):** **`27 / 27` test đạt** (`0` fail, `0` skip, `4.37s`: `tests/test_features.py` `11/11` + `tests/test_leakage.py` `16/16`), **`0` lỗi** `CRITICAL/HIGH/MEDIUM/LOW`, sai khác **`0.0` từng bit** trên mọi bài test nhiễu đối kháng (`+1e9`, `0/1e12`, rolling future `+999.0`, biên site xen kẽ, single-timestamp, `common.run_cv` vs `run_cv_extended` `max_oof_diff = 0.0`).

---

## Kết quả (bảng ablation)

### 1. Xác minh parity mốc nền tích hợp `C00 == B05` (12 chữ số thập phân, full `20,216,100` dòng)

| Độ đo | `C00` (`C00_full.json`) | `B05` (`B05_full.json`) | `C00 − B05` |
|---|---:|---:|---:|
| `rmsle` (`eval_mask`, pooled OOF) | `0.947197953759` | `0.947197953759` | **`0.000000000000`** |
| `rmsle_all_rows` | `1.165050710260` | `1.165050710260` | **`0.000000000000`** |
| `M0` (Điện) | `0.584096402406` | `0.584096402406` | **`0.000000000000`** |
| `M1` (Nước lạnh) | `1.215301976877` | `1.215301976877` | **`0.000000000000`** |
| `M2` (Hơi nước) | `1.357735924806` | `1.357735924806` | **`0.000000000000`** |
| `M3` (Nước nóng) | `1.450178390840` | `1.450178390840` | **`0.000000000000`** |

### 2. Bảng ablation đầy đủ `C00–C07` — Hồ sơ `full` (`20,216,100` dòng, tổng **`48.126` phút** = `2,887.578s`)

*(Nguồn: `results/ablation_C.csv` & `results/ablation_C_details.csv`, Apple M1 Pro ARM64, `n_jobs=6`, `B05` loại `2.1467%` = `1,301,961` dòng trên 4 fold outer train ở mọi thí nghiệm.)*

| `exp_id` | Nhóm bật (`active_groups`) | Số cột | `rmsle` *(pooled OOF)* | `rmsle_all_rows` | `delta_vs_base` | Cải thiện / `<=0` | `sig_0005` | `decision` | `runtime_min` *(s)* | `peak_ram_gib`* |
|---|---|---:|---:|---:|---:|:---:|:---:|---|---:|---:|
| `C00` | `BASE` | 7 | 0.947198 | 1.165051 | 0.000000 | `0 / 4` | False | baseline | 5.193 *(311.591)* | 2.3449 |
| `C01` | `C01` | 22 | 0.942642 | 1.167290 | -0.004556 | `4 / 4` | True | **accept** | 5.970 *(358.216)* | 3.7108 |
| `C02` | `C02` | 19 | 0.842917 | 1.081218 | -0.104281 | `4 / 4` | True | **accept** | 6.016 *(360.941)* | 3.7108 |
| `C03` | `C03` | 14 | 0.946239 | 1.163491 | -0.000959 | `3 / 3` | True | **accept** | 5.304 *(318.237)* | 3.7108 |
| `C04` | `C04` | 18 | 0.941733 | 1.158747 | -0.005465 | `3 / 3` | True | **accept** | 5.250 *(314.987)* | 3.7108 |
| `C05` | `C05` | 15 | 0.971426 | 1.184490 | +0.024228 | `0 / 0` | True | **reject** | 5.227 *(313.612)* | 3.7108 |
| `C06` | `C06` | 14 | 0.981565 | 1.199379 | +0.034367 | `0 / 0` | True | **reject** | 6.298 *(377.911)* | 3.7108 |
| **`C07`** | **`C01,C02,C03,C04`** | **52** | **0.837973** | **1.083598** | **-0.109225** | **`4 / 4`** | **True** | **accept** | **8.868** *(532.083)* | **3.7108** |

*\*`ru_maxrss` tích lũy tiến trình trong 1 phiên chạy: đạt đỉnh **`3.7108 GiB`** (`<= 3.71 GiB`), thấp hơn `2.79 GiB` so với trần mềm `6.5 GiB` và `5.79 GiB` so với trần cứng `9.5 GiB`. Tổng `data/cache/` sau Task C: **`2.3774 GiB`** (`<= 25.0 GiB` PASS).*

#### Chi tiết theo Meter (`M0–M3`) và chênh lệch so với `C00` *(cùng `C07` vs `C02`)*

| `exp_id` | `M0` (Điện) | `Δ M0` | `M1` (Nước lạnh) | `Δ M1` | `M2` (Hơi nước) | `Δ M2` | `M3` (Nước nóng) | `Δ M3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C00` | 0.584096 | 0.000000 | 1.215302 | 0.000000 | 1.357736 | 0.000000 | 1.450178 | 0.000000 |
| `C01` | 0.580547 | -0.003549 | 1.212080 | -0.003222 | 1.348323 | -0.009413 | 1.444460 | -0.005718 |
| `C02` | 0.507635 | -0.076461 | 1.093753 | -0.121549 | 1.185905 | -0.171831 | 1.344507 | -0.105672 |
| `C03` | 0.585788 | +0.001691 | 1.214059 | -0.001243 | 1.353250 | -0.004486 | 1.446442 | -0.003737 |
| `C04` | 0.588786 | +0.004690 | 1.200640 | -0.014662 | 1.349558 | -0.008178 | 1.433337 | -0.016841 |
| `C05` | 0.608866 | +0.024770 | 1.232977 | +0.017675 | 1.391118 | +0.033382 | 1.489972 | +0.039794 |
| `C06` | 0.585140 | +0.001044 | 1.250920 | +0.035618 | 1.418404 | +0.060668 | 1.575434 | +0.125255 |
| **`C07`** | **0.499047** | **-0.085050** | **1.087972** | **-0.127330** | **1.190159** | **-0.167577** | **1.333137** | **-0.117042** |
| *`C07 − C02`* | — | **-0.008589** | — | **-0.005780** | — | +0.004253 | — | **-0.011370** |

- **Kiểm tra chéo `C07` vs nhóm đơn tốt nhất (`C02`):** `delta_vs_best_single = -0.004944` (`0.837973` vs `0.842917`), **`3/4` meter cải thiện** (`M0`, `M1`, `M3` giảm mạnh; chỉ `M2` `+0.004253`), `significant_0005 = True` → **`accept`**.
- **Khép lại khoảng trống `DEC-014` từ Task B:** Ngay khi `C01` khôi phục đủ 18 cột `A09` (+4 dẫn xuất), `M2` giảm xuống `1.348323` (vượt `A09` `1.351877`) và `M3` xuống `1.444460` (vượt `A09` `1.445240`).

#### Chi tiết theo Fold (`F0–F3`, pooled OOF khớp tái tính từ meter `< 1e-12`)

| `exp_id` | `F0 {1,5,9}` | `F1 {2,6,10}` | `F2 {3,7,11}` | `F3 {4,8,12}` | Pooled OOF |
|---|---:|---:|---:|---:|---:|
| `C00` | 0.924963 | 1.010287 | 0.935140 | 0.917591 | 0.947198 |
| `C01` | 0.918375 | 1.003258 | 0.928911 | 0.919304 | 0.942642 |
| `C02` | 0.840531 | 0.899032 | 0.834942 | 0.796016 | 0.842917 |
| `C03` | 0.926471 | 1.007397 | 0.933465 | 0.916910 | 0.946239 |
| `C04` | 0.926984 | 0.997865 | 0.924991 | 0.916555 | 0.941733 |
| `C05` | 0.958515 | 1.018777 | 0.945362 | 0.962561 | 0.971426 |
| `C06` | 0.956497 | 1.026244 | 0.973645 | 0.969842 | 0.981565 |
| **`C07`** | **0.839872** | **0.894870** | **0.826640** | **0.789121** | **0.837973** |
| *`Δ (C07−C00)`* | -0.085091 | -0.115418 | -0.108501 | -0.128471 | -0.109225 |
| *`Δ (C07−C02)`* | -0.000659 | -0.004163 | -0.008303 | -0.006895 | -0.004944 |

![Biểu đồ ablation đặc trưng Task C (C00–C07) và heatmap Δ RMSLE theo meter](figures/C_feature_ablation.png)
*Hình C1 (`C_feature_ablation.png`, `2030×796`, 150 DPI — Phạm vi: **Actual full** `20,216,100` dòng, `results/ablation_C*.csv`): Tổng hợp RMSLE `C00–C07` và heatmap mức cải thiện theo từng meter so với `C00`, phân màu `ACCEPT` (`C01–C04`, `C07`) và `REJECT` (`C05`, `C06`).*

### 3. Bảng kiểm thử E2E cô lập — `SMOKE` *(KHÔNG so trực tiếp với full; `32` tòa, `608,203` dòng, `n_estimators=30`)*

*(Nguồn: `results/ablation_C_smoke_details.csv`; `C00 == B05 = 1.032697` exact; `results/ablation_C.csv` không bị ghi đè.)*

| Profile | `exp_id` | Nhóm bật | Số cột | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `<=0` | `decision` | `runtime_min` | `peak_ram_gib` |
|---|---|---|---:|---:|---:|---:|:---:|---|---:|---:|
| `SMOKE` | `C00` | `BASE` | 7 | 1.032697 | 1.482048 | 0.000000 | `4/4` | baseline | 0.118 | 0.3640 |
| `SMOKE` | `C01` | `C01` | 22 | 1.037219 | 1.485780 | +0.004522 | `1/4` | reject | 0.118 | 0.5419 |
| `SMOKE` | `C02` | `C02` | 19 | 0.965201 | 1.436752 | -0.067496 | `4/4` | accept | 0.118 | 0.5614 |
| `SMOKE` | `C03` | `C03` | 14 | 1.033968 | 1.483162 | +0.001271 | `2/4` | reject | 0.118 | 0.7241 |
| `SMOKE` | `C04` | `C04` | 18 | 1.035175 | 1.484071 | +0.002478 | `2/4` | reject | 0.125 | 0.8133 |
| `SMOKE` | `C05` | `C05` | 15 | 1.054661 | 1.497096 | +0.021964 | `1/4` | reject | 0.107 | 0.8138 |
| `SMOKE` | `C06` | `C06` | 14 | 1.095863 | 1.523784 | +0.063166 | `0/4` | reject | 0.135 | 0.8138 |
| `SMOKE` | `C07` | `C02` | 19 | 0.965201 | 1.436752 | -0.067496 | `4/4` | accept | 0.118 | 0.8209 |

*Minh chứng phương pháp luận:* Trên slice `SMOKE` (32 tòa, 30 cây), chỉ `C02` đạt `DEC-004`, trong khi trên `full` (1,449 tòa, 300 cây) cả `C01, C02, C03, C04` đều vượt chuẩn — khẳng định **smoke chỉ kiểm thử kỹ thuật E2E, tuyệt đối không dùng để chọn đặc trưng**.

---

## Phương án chọn và lý do

Chốt **`C07` (`[C01, C02, C03, C04]`, `52` đặc trưng, `categorical_cols = ["building_id", "site_id", "primary_use_code"]`, `use_operating_schedule = False`, `use_target_stats = False`, `requires_weather_features = True`)** lưu trong `results/selected_features.json`:

1. **Giảm mạnh và đồng đều nhất (`0.947198 → 0.837973`, `-0.109225`, `4/4` meter, `4/4` fold):** Vượt xa `C00` ở mọi meter (`M0` phá mốc `0.50` xuống **`0.499047`**, `-0.085050`; `M1` `-0.127330`; `M2` `-0.167577`; `M3` `-0.117042`) và **cộng hưởng rõ rệt** so với nhóm đơn tốt nhất `C02` (**`-0.004944`**, `3/4` meter tốt, `4/4` fold tốt). Đáng chú ý, `C03` và `C04` khi đứng một mình làm `M0` tăng nhẹ (`+0.001691` / `+0.004690`), nhưng khi ghép cùng `C01 + C02` trong `C07`, **`M0` giảm thêm `-0.008589`** so với `C02`. *(Mức tăng nhẹ của `rmsle_all_rows` từ `1.081218` ở `C02` lên `1.083598` ở `C07` đến từ `348,560` dòng lỗi `0.0` Site 0 `< 2016-05-21`: dự đoán tải thực càng tốt thì càng xa `0.0` giả.)*
2. **Phân tích trung thực về mức giảm lớn của `C02` (`-0.104281`, `4/4` meter):**
   - Một phần đến từ **tín hiệu mùa vụ vật lý & vận hành thật** (chuyển chế độ sưởi/làm lạnh theo mùa, lịch học năm học, chu kỳ cuối tuần và `hour_of_week`).
   - **Cảnh báo sắc thái CV theo tháng modulo-4:** Vì `fold_id = (month - 1) % 4` giữ lại các tháng lẻ nằm *kẹp giữa* hai tháng liền kề trong tập train (ví dụ validation T6 có cả T5 và T7 trong train), các biến liên tục `month` và `dayofyear` có thể **nội suy mượt giữa hai tháng kề nhau trong năm 2016**. Mức cải thiện `-0.104` trên modulo-4 CV vì thế lạc quan hơn so với bài toán **ngoại suy thời gian (temporal extrapolation)** sang cuối năm hoặc năm khác; khả năng tổng quát hóa theo thời gian sẽ được kiểm chứng rõ qua holdout `T1–9 → T10–12` (`DIAGNOSTIC`) ở Phase 04 (lưu ý thêm: trên test 2017–2018 trọn vẹn 2 năm, `dayofyear` lặp lại theo chu kỳ năm, nhưng cây quyết định vẫn có thể khớp nhẹ trôi lệch nội bộ của riêng năm 2016).
3. **Vì sao `C05` (`+0.024228`, `0/4` meter) bị từ chối (`REJECT`):**
   - 8 cờ nhị phân thô (`is_business_hour`, `is_summer_break_season` `m∈{6,7,8}`, `is_winter_season` `m∈{12,1,2}`, …) tạo ra các **bước nhảy rời rạc cứng** ngay tại ranh giới tháng validation của modulo-4 CV và cạnh tranh chia nhánh tham lam với các ngưỡng mượt tự nhiên của `hour`/`dayofweek` dưới ngân sách cố định 300 cây (`colsample_bytree=1.0`).
4. **Vì sao `C06` (`+0.034367`, `0/4` meter) — LOMO target stats nghiêm ngặt — bị từ chối (`REJECT`):**
   - Quan sát khoa học **rất sắc nét**: mức phạt RMSLE tăng **đơn điệu hoàn hảo theo cường độ mùa vụ của từng meter**:
     - `M0` (điện, ít mùa vụ): **`+0.001044`**
     - `M1` (nước lạnh, mùa hè): **`+0.035618`**
     - `M2` (hơi nước, mùa đông): **`+0.060668`**
     - `M3` (nước nóng, mùa đông mạnh nhất): **`+0.125255`**
   - **Cơ chế gốc:** (a) LightGBM đã chia nhánh trực tiếp trên `building_id` dạng categorical nên trung bình tĩnh theo tòa bị dư thừa; (b) dưới **LOMO sạch không rò rỉ (`block_ids != m`)**, khi giữ ra một tháng đỉnh mùa đông (tải sưởi rất cao), `te_bldg_mean` tính trên 8 tháng còn lại cho các dòng mùa đông bị **kéo tụt xuống thấp hơn** so với các dòng mùa hè (tạo **tương quan ngược dấu / anti-correlated seasonal mean-shift** với target thật trong tập train!), trong khi lúc inference lại gộp đủ 9 tháng; (c) cộng thêm độ dịch hằng số **`te_bldg_log_count` $\ln(9/8) \approx +0.1178$** giữa 8 tháng nội bộ và 9 tháng inference.
   - *Bài học phương pháp luận:* Một bộ target encoding **ngây thơ có rò rỉ** (tính trên toàn train không cross-fit) sẽ báo cải thiện CV **ảo**, trong khi LOMO đúng chuẩn `G3` + ablation có kiểm soát đã phơi bày đúng bản chất và ngăn chặn việc đưa đặc trưng gây hại vào mô hình cuối.
5. **Giải thích mức tăng nhẹ của `M2` trong `C07` vs `C02` (`+0.004253`):** `1.190159` vs `1.185905` nhiều khả năng do `BasicModel` cố định **`n_estimators = 300` và `colsample_bytree = 1.0`** phải phân bổ chia nhánh trên `52` cột (nhiều cột thời tiết tương quan nhau) thay vì `19` cột. Khi sang Task D với mô hình công suất lớn hơn (`n_estimators` tới `2000`, `colsample_bytree = 0.8`, early stopping và Optuna), hiện tượng loãng cây này kỳ vọng được giải quyết.

---

## Khác gì so với báo cáo khóa trước

| Khía cạnh | Báo cáo khóa trước | Thiết kế tích hợp của Task C |
|---|---|---|
| Phạm vi & kiểm soát | Chủ yếu điện (`M0`), gộp đặc trưng ít tách ablation | Ablation 1-đổi-1 chuẩn `DEC-004` (`C00–C07`) trên **đủ 4 meter (`20.2M` dòng)** với parity **`C00 == B05`** tới 12 chữ số |
| Đặc trưng thời tiết | Ít khai thác nhiệt–ẩm & cờ thiếu | Công thức chuẩn có đơn vị rõ ràng (Magnus–Tetens `RH`, Steadman 1994 BoM `AT`, `HDD/CDD` giờ tại `18.3 °C`, `wind_dir` vòng tròn), **11 biến trượt 24h/72h chỉ quá khứ (`center=False`, `ddof=0`)**, và giữ đủ **4 cờ `*_missing` (`DEC-020`)** |
| Ngày lễ | Có thể gán thủ công theo suy đoán | Kiểm toán dữ liệu gốc → **từ chối gán nhãn quốc gia không nguồn tin cậy (`DEC-019`)**, thay bằng lịch vận hành kiểm chứng (`C05`) và từ chối sau ablation |
| Chống rò rỉ target encoding | Dễ rò rỉ nếu tính trên toàn train | Kiến trúc **`FeatureBuilder` lai** (Rule 0 AST, LOMO `block != b`, phương sai 2 lượt, BLAKE2b + `hmac`, strip 6/6 key khi freeze/serialize), đạt **Gate `G3: PASS` (`27/27` test)** và trung thực loại `C06` |
| Chu kỳ năm nhuận | Dễ chia cố định `365` | LUT `doy_{sin,cos}` phân biệt năm nhuận (`366` cho 2016, `365` cho 2017–2018) |

---

## Hạn chế, việc chưa làm

1. **Chưa chạy ablation phụ loại `C03` hoặc `C04` khỏi `C07` cho riêng `M2`:** Vì `C07` đã đạt `DEC-004` (`-0.004944`, `3/4` meter tốt) trước `C02`, chưa chạy thêm biến thể `C07_no_C03`/`C07_no_C04` để kiểm tra nguyên nhân `+0.004253` trên hơi nước `M2` (sẽ theo dõi dưới `LGBMModel`/`CatBoostModel` ở Task D).
2. **Độ lệch nội suy tháng của `C02` trên modulo-4 CV:** Cần đối chiếu với `T1–9 → T10–12` (`DIAGNOSTIC`) ở Phase 04; chưa thử tách riêng `C02` chỉ gồm `(hour, dow, is_weekend, how)` so với `(month, dayofyear)` để đo phần đóng góp của lịch năm.
3. **Không có đặc trưng tương tác mưa trượt & độ trễ nhiệt riêng theo tòa nhà:** Do phát hiện `DEC-020` (Sites 7/11/15 mã hóa khô = `NaN`), chưa tạo tổng mưa trượt; các cửa sổ trượt chỉ dùng `24h`/`72h` chung cho mọi site (`window` theo số dòng nguyên, đòi hỏi lưới giờ liên tục `build_grid=True`).
4. **Cờ thiếu metadata tòa nhà (`year_built_missing`, `floor_count_missing`):** `prepare_building(add_missing_flags=False)` chưa bật cờ thiếu metadata trong `C01` (4 cờ thiếu hiện tại đều của thời tiết).
5. **LOMO `C06` chưa thử phiên bản residualized (trừ hiệu ứng mùa/nhiệt độ) hoặc chuẩn hóa `te_bldg_log_count`:** Đã loại `C06` toàn khối sau kết quả `+0.034367`; mã nguồn vẫn giữ lại có thể tái dùng khi nghiên cứu sâu hơn (ví dụ chuẩn hóa `count / n_months_in_split` và mã hóa trên phần dư theo nhiệt độ).
6. **Chưa đánh giá ngày lễ từ nguồn học thuật ngoài:** `holidays==0.110` đã cài sẵn nhưng không bật theo `DEC-019`; nếu thử sau này bắt buộc gắn nhãn `EXTERNAL-PRIOR / DIAGNOSTIC` với trích dẫn nguồn sơ cấp xác thực.
7. **Tham số mặc định của `FeatureBuilder()`:** Trong `src/features.py`, cả 6 nhóm hiện vẫn mặc định `True` (`67` cột) để giữ nguyên SHA-256 đã qua `G3`; pipeline Task D đọc chính xác `C07` (`52` cột) từ `results/selected_features.json`.

---

## Đề xuất thay đổi hợp đồng

*(Tuân thủ `DEC-003`: giữ nguyên **100% verbatim** `src/config.py` và `src/common.py`.)*

1. **Khóa đầu vào `results/selected_features.json` cho Task D & suy luận:** Chính thức chuyển `C07` (`52` cột, `use_operating_schedule=False`, `use_target_stats=False`, `requires_weather_features=True`) sang Task D, `scripts/train.py` và `scripts/predict.py` qua `pipeline.resolve_selected_feature_kwargs("full")`.
2. **Tùy chọn đồng bộ giá trị mặc định `FeatureBuilder()` trước Gate `G9`:** Nếu Coordinator phê duyệt (kèm chạy lại `G3` trên SHA-256 mới), có thể đổi mặc định constructor thành `use_operating_schedule=False, use_target_stats=False` (`52` cột) để `run_cv(..., features=FeatureBuilder)` gọi 0-tham-số trùng khít `C07` (cần cập nhật các unit test đang giả định mặc định `True`).
3. **Bắt buộc thứ tự `prepare_weather(build_grid=True)` → `add_weather_features` trên toàn lưới 2016–2018:** Do rolling dùng `window=24/72` theo chỉ số dòng nguyên, hợp đồng §7 nên ghi rõ không được gọi `add_weather_features` trên từng chunk test rời rạc hoặc trên bảng thời tiết bị khuyết giờ.
4. **Duy trì chuẩn `DEC-007` (Hybrid `FeatureBuilder`) và `DEC-019`/`DEC-020`:** Cấm mọi future target/lag features, cấm suy luận train mode từ sự có mặt của `meter_reading`, và luôn giữ `precip_depth_1_hr_missing` trong schema cố định.
