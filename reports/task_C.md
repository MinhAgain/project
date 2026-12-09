# Task C: Kỹ thuật đặc trưng (Feature Engineering)

> **Dữ liệu & nền tảng:** Toàn bộ 20.216.100 dòng tập train thật ghép chuẩn `build_base(df, prepare_building(building), add_weather_features(prepare_weather(weather)))` kết hợp `clean_fn = make_clean_mask` (Task A + Task B đã chốt).
> **Giao thức đánh giá:** 4-fold CV theo tháng (`src/common.py: run_cv`), `BasicModel` cố định, độ đo chính `rmsle` trên `eval_mask`. Chênh lệch `< 0.0005` coi là không đáng kể.

---

## Vấn đề (kèm số liệu EDA)

Mốc tối thiểu `BasicFeatures` (`C00`, 7 đặc trưng: `building_id`, `primary_use_code`, `square_feet`, `air_temperature`, `dew_temperature`, `hour`, `dayofweek`) đạt `rmsle = 0.947198` nhưng bỏ sót nhiều tín hiệu vật lý và hành vi vận hành quan trọng của tòa nhà:

1. **Bỏ phí thông tin đã chuẩn hóa từ Task A:** `BasicFeatures` không dùng `site_id`, `year_built`, `floor_count`, 5 cột thời tiết (`cloud_coverage`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_direction`, `wind_speed`) và 4 cờ `*_missing`, cũng không có `log1p(square_feet)` hay `hour_of_week` (0–167) để phân biệt cùng một giờ trong ngày giữa ngày thường và cuối tuần.
2. **Quán tính nhiệt của tòa nhà và tác động nhiệt ẩm:** Công suất làm lạnh (`meter 1`) phụ thuộc lớn vào độ ẩm tương đối (nhiệt ẩn) và nhiệt độ cảm nhận; công suất sưởi (`meter 2, 3`) phụ thuộc độ giờ sưởi (`HDD` dưới $18,3^\circ\text{C}$). Hơn nữa, vỏ công trình giữ nhiệt nên tải HVAC tại giờ $t$ phụ thuộc mạnh vào xu hướng nhiệt độ 24–72 giờ **trước đó** chứ không chỉ nhiệt độ tức thời.
3. **Tính chu kỳ theo mùa và lịch nghỉ lễ:** Nhóm tòa nhà `Education` chiếm 38% dữ liệu (549/1.449 tòa) có lịch học kỳ/nghỉ hè và lịch bật–tắt hệ thống điều hòa/sưởi theo mùa không thể phân biệt chỉ qua nhiệt độ ngoài trời (ví dụ cùng $20^\circ\text{C}$ nhưng tháng 7 là nghỉ hè còn tháng 10 là cao điểm học kỳ). Ngoài ra, điện năng tiêu thụ giảm rõ rệt vào cuối tuần và ngày lễ quốc gia.
4. **Rủi ro với đặc trưng `month` và rò rỉ thống kê mục tiêu trên 4-fold CV theo tháng:** Vì mỗi fold CV bỏ hẳn 3 tháng ra làm validation (ví dụ Fold 0 thiếu hẳn T1, T5, T9 trong train), mã hóa `month` rời rạc sẽ gặp tháng chưa từng thấy, còn tính trung bình mục tiêu in-sample trên train sẽ gây rò rỉ dữ liệu nghiêm trọng.

![Đặc trưng thời tiết quá khứ, HDD/CDD và ảnh hưởng của ngày lễ theo quốc gia](figures/C_feature_insights.png)

---

## Các phương án đã thử

Toàn bộ đặc trưng được cài đặt trong `src/features.py` theo đúng chữ ký mục 5 (`add_weather_features(weather_prepared)` chạy trước `build_base` với 1 tham số; `FeatureBuilder` trả hoàn toàn `float32`/`int`, 0 NaN không âm ở cột phân loại, không dùng lag của `meter_reading`, chạy được trực tiếp trên `test.csv`):

1. **`C00` (Mốc):** `BasicFeatures` (7 cột) + `BasicModel` + `make_clean_mask`, không thêm đặc trưng thời tiết.
2. **`C01` (Bản v1 cơ sở — 21 cột):** Toàn bộ cột tòa nhà (`building_id`, `site_id`, `primary_use_code`, `square_feet`, `log_square_feet`, `year_built`, `floor_count`), 7 cột thời tiết + 4 cờ `*_missing`, `hour`, `dayofweek`, `hour_of_week` (0–167).
3. **`C02` (`C01` + Vật lý nhiệt ẩm — 25 cột):** Bổ sung trong `add_weather_features`: `relative_humidity` (Magnus-Tetens, kẹp `[0, 100]`), `feels_like` (Australian BOM Apparent Temperature), `hdd = max(18.3 - T, 0)`, `cdd = max(T - 18.3, 0)`.
4. **`C03a` & `C03b` (`C01` + Thống kê trượt thời tiết chỉ nhìn quá khứ theo site):**
   - `C03a` (cửa sổ **24h & 72h**, 29 cột): `mean/min/max` của `air_temperature` và `mean` của `dew_temperature` trên cửa sổ quá khứ `[t - w + 1h, ..., t]`.
   - `C03b` (thêm cửa sổ **168h = 7 ngày**, 33 cột): kiểm chứng xem cửa sổ 1 tuần có tốt hơn `24h & 72h` không.
5. **`C04` (`C01` + Ngày lễ theo quốc gia — 23 cột):** Cài đặt lịch lễ chính thức 2016–2018 (gồm nghỉ bù) bằng Python thuần theo quốc gia từng site: Mỹ (`0, 2, 3, 4, 9, 14, 15`), Anh (`1, 5`), Ireland (`12`), Canada (`7, 11`), và **4 site ẩn danh `6, 8, 10, 13` giả định Mỹ** (do cùng múi giờ Bắc Mỹ `-5` đến `-8`, ghi rõ giả định). Sinh `is_holiday` và `is_weekend_or_holiday`.
6. **`C05` (`C01` + Thống kê `log1p(meter_reading)` theo tòa × meter × giờ/thứ — 26 cột):** Học hoàn toàn trong `fit()` (`bm_log_mean`, `bm_log_std`, `bm_hour_log_mean`, `bm_hour_log_std`, `bm_dow_log_mean`). Áp dụng **Leave-One-Month-Out (LOMO)** cho tập train (mỗi dòng tháng $m$ chỉ thấy thống kê từ các tháng $m' \neq m$, tuyệt đối không thấy giá trị của chính nó hay cùng ngày); validation/test dùng bảng học trên toàn train và trả `NaN` với tổ hợp chưa gặp.
7. **Ý tưởng bổ sung (2 thí nghiệm độc lập):**
   - **`C07` (Động lực nhiệt & tỷ lệ tòa nhà — 28 cột):** `dew_depression = T - T_d`, `air_temp_diff_1h`, `air_temp_diff_24h`, `air_temp_minus_mean24` (chỉ nhìn quá khứ) + `log_sqft_per_floor = log1p(square_feet / floor_count)`, `building_age = 2016 - year_built`, `is_weekend`.
   - **`C08` (Chu kỳ năm mượt thay thế `month` thô — 23 cột):** `sin_doy`, `cos_doy` từ `day_of_year` — biến liên tục trơn theo chu kỳ 365,25 ngày giúp nội suy mượt qua các tháng bị khuyết trong fold CV.
8. **Tổ hợp ghép (`C06` & `C06b`):**
   - **`C06` (38 cột):** Ghép 4 nhóm được nhận đơn lẻ (`C01 + C03a + C07 + C08`).
   - **`C06b` (44 cột):** `C06` + bổ sung `C02` (vật lý nhiệt ẩm) và `C04` (ngày lễ) để kiểm chứng tương tác khi đã có bối cảnh mùa vụ và quán tính nhiệt.

---

## Kết quả (bảng ablation)

Toàn bộ số liệu chạy thật trên đủ 20.216.100 dòng (khớp 100% với `results/ablation_C.csv` và `results/details_C.json`):

| `exp_id` | Mô tả (`description`) | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `decision` | `runtime_min` |
|---|---|---:|---:|---:|---|---:|
| `C00` | Baseline: BasicFeatures + BasicModel + make_clean_mask (no extra weather) | 0.947198 | 1.165051 | 0.000000 | baseline | 7.48 |
| `C01` | v1: building + weather (+ `_missing`) + log1p(sqft) + hour/dow/hour_of_week | 0.942597 | 1.167138 | -0.004601 | accept | 9.17 |
| `C02` | C01 + weather physics (relative_humidity, feels_like, hdd, cdd) | 0.942131 | 1.166713 | -0.005067 | reject | 9.68 |
| `C03a` | C01 + past-only weather rolling 24h & 72h (mean/min/max temp, mean dew) | 0.935860 | 1.161727 | -0.011338 | accept | 10.38 |
| `C03b` | C01 + past-only weather rolling 24h, 72h & 168h (7d) | 0.940566 | 1.164944 | -0.006632 | reject | 11.00 |
| `C04` | C01 + country public holidays (US/UK/IE/CA, anon sites assumed US) | 0.942018 | 1.166682 | -0.005180 | reject | 9.28 |
| `C05` | C01 + leak-free LOMO log1p(meter_reading) stats by building x meter x hour/dow | 0.956499 | 1.179452 | +0.009301 | reject | 11.33 |
| `C06` | Combined accepted (C01 + C03a rolling 24/72h + C07 dynamics/ratios + C08 sin/cos doy) | 0.867432 | 1.105902 | -0.079766 | accept | 13.13 |
| **`C06b`** | **Combined extended (C06 + C02 weather physics + C04 country holidays)** | **0.864957** | **1.104043** | **-0.082241** | **accept** | **13.27** |
| `C07` | Extra 1: C01 + weather dynamics (1h/24h temp diff, dew depression) & bldg ratios | 0.936607 | 1.162142 | -0.010591 | accept | 10.74 |
| `C08` | Extra 2: C01 + smooth cyclical day-of-year (sin_doy, cos_doy instead of raw month) | 0.873318 | 1.110065 | -0.073880 | accept | 10.30 |

### Chi tiết RMSLE theo từng loại meter (`results/details_C.json`)

| `exp_id` | Số cột | M0 (Điện) | M1 (Nước lạnh) | M2 (Hơi nước) | M3 (Nước nóng) | $\Delta$ vs `C01` | Meter tốt |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C00` | 7 | 0.584096 | 1.215302 | 1.357736 | 1.450178 | — | — |
| `C01` | 21 | 0.580586 | 1.212227 | 1.348061 | 1.443970 | 0.000000 | 4/4 *(vs C00)* |
| `C02` | 25 | 0.579843 | 1.213144 | 1.346196 | 1.443130 | -0.000466 | 3/4 |
| `C03a` | 29 | 0.582527 | 1.195269 | 1.343313 | 1.423961 | -0.006737 | 3/4 |
| `C03b` | 33 | 0.586913 | 1.195169 | 1.359249 | 1.423878 | -0.002031 | 2/4 |
| `C04` | 23 | 0.578978 | 1.211430 | 1.348953 | 1.444438 | -0.000579 | 2/4 |
| `C05` | 26 | 0.580889 | 1.225988 | 1.379197 | 1.484509 | +0.013902 | 0/4 |
| `C07` | 28 | 0.579572 | 1.199910 | 1.341320 | 1.433938 | -0.005990 | 4/4 |
| `C08` | 23 | 0.531253 | 1.126378 | 1.240299 | 1.370379 | -0.069279 | 4/4 |
| `C06` | 38 | 0.528233 | 1.118515 | 1.231549 | 1.360623 | -0.075165 | 4/4 |
| **`C06b`** | **44** | **0.524499** | **1.119303** | **1.224038** | **1.361630** | **-0.077640** | **4/4** |

![Tổng hợp kết quả ablation Task C và cải thiện theo từng meter](figures/C_ablation_results.png)

---

## Phương án chọn và lý do

Ta chọn cấu hình **`C06b` (44 đặc trưng số gọn, 3 cột phân loại `building_id`, `site_id`, `primary_use_code`)** làm mặc định cho `add_weather_features(weather_prepared)` và `FeatureBuilder()` trong `src/features.py`:

1. **Giảm sai số đột phá trên cả 4/4 meter:** `rmsle` giảm mạnh từ **0,947198 (`C00`) xuống 0,864957 (`-0,082241`)**, cải thiện mạnh ở điện (`-0,0596`), nước lạnh (`-0,0960`), hơi nước (`-0,1337`) và nước nóng (`-0,0885`).
2. **Mỗi thành phần giữ lại đều có lý do thực nghiệm rõ ràng:**
   - **`C01` (21 cột cơ sở):** Giảm `-0,004601` trên 4/4 meter so với `C00` nhờ tận dụng đủ cột tòa nhà, thời tiết + 4 cờ `*_missing` từ Task A và `hour_of_week`.
   - **`C03a` (trượt quá khứ `24h & 72h`, bỏ `168h`):** Giảm `-0,006737` so với `C01` (mạnh nhất trên M1 `-0,017` và M3 `-0,020` do quán tính nhiệt công trình). Thêm cửa sổ `168h` (`C03b`) làm xấu đi `+0,0047` so với `C03a` vì cửa sổ quá rộng dễ khớp quá mức vào tuần cụ thể của năm train.
   - **`C07` (động lực biến thiên nhiệt & tỷ lệ tòa nhà):** Giảm `-0,005990` so với `C01` trên cả 4/4 meter (`air_temp_diff_1h/24h`, `air_temp_minus_mean24`, `dew_depression`, `log_sqft_per_floor`, `building_age`).
   - **`C08` (chu kỳ năm mượt `sin_doy, cos_doy`):** Đóng góp lớn nhất (`-0,069279` so với `C01`, 4/4 meter cải thiện mạnh) nhờ giúp mô hình phân biệt lịch học kỳ/mùa vận hành HVAC mà nhiệt độ đơn thuần không tách được.
   - **Tương tác cộng hưởng của `C02 + C04` trong `C06b`:** Khi chạy đơn lẻ trên `C01`, `C02` (`-0,000466`) và `C04` (`-0,000579`) chỉ tiệm cận ngưỡng; nhưng khi ghép lên `C06`, `C06b` giảm thêm tới **`-0,002475`** (từ `0,867432` xuống `0,864957`, nổi bật ở M0 `-0,0037` nhờ ngày lễ & nhiệt độ cảm nhận và M2 `-0,0075` nhờ `HDD`).
3. **Loại bỏ `C05` (thống kê mục tiêu LOMO):** Dù hoàn toàn không rò rỉ (đã chứng minh bằng unit test), `C05` làm xấu kết quả tới **`+0,013902`** trên 4/4 meter. Nguyên nhân: `building_id` đã được LightGBM xử lý gốc dạng phân loại; việc đưa thêm trung bình năm theo tòa (`bm_log_mean`, `bm_hour_log_mean`) khiến cây 300 vòng ưu tiên tách gốc theo mức nền năm thay vì tương tác giữa tòa nhà với nhiệt độ và mùa, gây lệch lớn khi dự đoán các tháng có mùa vụ khác biệt (M1/M2/M3).

---

## Khác gì so với báo cáo khóa trước

| Khía cạnh | Báo cáo khóa trước | Thiết kế của Task C (nhóm ta) |
|---|---|---|
| Phạm vi & chuỗi ghép | Chỉ điện (`meter 0`), dùng thời tiết thô chưa căn múi giờ | Xây dựng trên dữ liệu đã căn múi giờ (Task A) và làm sạch (Task B) cho **đủ 4 loại meter** |
| Đặc trưng thời tiết quá khứ | Chưa có nhóm trượt quá khứ đa cửa sổ & động lực nhiệt | Trượt chỉ nhìn quá khứ `24h & 72h` (`mean/min/max` nhiệt độ, `mean` điểm sương) + biến thiên `1h/24h`, `dew_depression`, `RH`, `feels_like`, `HDD/CDD` chuẩn ASHRAE |
| Lịch & ngày lễ | Chỉ dùng sin/cos giờ–tháng cơ bản | Kết hợp `hour_of_week` (0–167), ngày lễ chính thức 2016–2018 theo quốc gia từng site (US/UK/IE/CA), và `sin_doy/cos_doy` mượt thay cho `month` rời rạc |
| Thống kê mục tiêu & chống rò rỉ | Không kiểm chứng LOMO target encoding | Cài đặt LOMO target encoding vector hóa hoàn toàn không rò rỉ và loại bỏ minh bạch sau khi ablation cho thấy gây quá khớp (`+0,0139`) |

---

## Hạn chế, việc chưa làm

1. **Lưu ý về độ lạc quan của `sin_doy, cos_doy` trên 4-fold CV xen kẽ tháng:** Trên CV 4 fold xen kẽ (ví dụ validation tháng 5 nằm giữa train tháng 4 và tháng 6 cùng năm 2016), `sin_doy/cos_doy` vừa học được chu kỳ mùa vụ lặp lại hàng năm (học kỳ, lịch HVAC — chuyển tốt sang test 2017–2018), vừa có thể nội suy phần nào các thay đổi nội bộ chỉ xảy ra trong năm 2016 của từng tòa. Do đó mức giảm `-0,069` trên CV có thể hơi lạc quan nhẹ so với test 2017–2018 (cần lưu ý khi giải thích với giảng viên).
2. **Giả định quốc gia cho 4 site ẩn danh (`6, 8, 10, 13`):** Giả định 4 site này thuộc Mỹ dựa trên độ lệch múi giờ Bắc Mỹ (`-5` đến `-8`); nếu thực tế một trong các site này ở Canada, một vài ngày lễ (như Thanksgiving T10 vs T11) sẽ lệch ngày.
3. **Chưa khai thác lịch học kỳ riêng của từng đại học:** Các tòa `Education` ở Mỹ và Anh có ngày khai giảng/nghỉ hè hơi khác nhau theo từng trường (site).

---

## Đề xuất thay đổi hợp đồng

*(Tuân thủ quy tắc: không chỉnh sửa `src/config.py`, `src/common.py`, `src/data.py`, `src/cleaning.py`.)*

1. **Giữ cố định giao diện `src/features.py` bản v2 (`C06b`, 44 cột):** `add_weather_features(weather_prepared)` nhận 1 tham số và `FeatureBuilder()` khởi tạo không cần tham số, sẵn sàng cho toàn bộ Task D (`RidgeModel`, `LGBMModel`, `CatBoostModel`, `EnsembleModel`, `scripts/predict.py`).
2. **Kiểm tra chéo vai trò `sin_doy/cos_doy` khi tổng hợp (Mục 7):** Nếu muốn đánh giá mức khái quát hóa thuần theo thời gian dài (không xen kẽ tháng), nhóm có thể chạy thêm phép chia khóa trước (train T1–T9, test T10–T12) ở bước tổng hợp để đối chiếu.
