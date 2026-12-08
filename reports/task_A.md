# Task A: Dữ liệu, Múi giờ và Thời tiết

> **Phạm vi dữ liệu:** Toàn bộ dữ liệu thật Kaggle `ashrae-energy-prediction` trong `data/raw/` (`train.csv`: 20.216.100 dòng, 4 loại meter; `building_metadata.csv`: 1.449 tòa nhà; `weather_train.csv` + `weather_test.csv`: 417.016 dòng cho 16 site giai đoạn 2016–2018).
> **Độ đo & giao thức:** 4-fold CV theo tháng (`src/common.py: run_cv`), độ đo chính `rmsle` trên mặt nạ cố định `eval_mask` (bỏ đoạn cảm biến lỗi điện site 0 trước `2016-05-21`).

---

## Vấn đề (kèm số liệu EDA)

Phân tích khám phá (EDA) trên bảng thời tiết và metadata tòa nhà chỉ ra **4 vấn đề cốt lõi** ảnh hưởng trực tiếp tới khả năng dự đoán `meter_reading`:

### 1. Lệch múi giờ giữa thời tiết (UTC) và năng lượng (giờ địa phương)
Bảng thời tiết ghi theo **UTC**, trong khi đồng hồ đo năng lượng ghi theo **giờ địa phương**. Khi tính nhiệt độ không khí trung bình theo giờ UTC cho từng site (giống hệt nhau 100% giữa tập 2016 và toàn bộ 2016–2018), giờ đạt đỉnh nhiệt độ phân tán từ **14h UTC** (châu Âu) đến **23h UTC** (Bờ Tây/Arizona Mỹ):

| Site | Giờ đỉnh UTC | Nhiệt độ TB đỉnh (°C) | Giờ thấp nhất UTC | `offset = 14 - giờ_đỉnh` | Đối chiếu thực tế |
|---:|---:|---:|---:|---:|---|
| 0 | 19 | 27,39 | 11 | **-5** | Khớp Orlando, Mỹ (EST = UTC-5) |
| 1 | 14 | 15,15 | 5 | **0** | Khớp London/UK (GMT = UTC+0) |
| 2 | 23 | 30,56 | 13 | **-9** | Arizona (MST = UTC-7; đỉnh nhiệt sa mạc ~16h → lệch -2h) |
| 3 | 20 | 18,97 | 10 | **-6** | Bờ Đông Mỹ (EST = UTC-5; đỉnh ~15h → lệch -1h) |
| 4 | 22 | 18,71 | 13 | **-8** | Khớp California (PST = UTC-8) |
| 5 | 14 | 13,29 | 5 | **0** | Khớp Anh (GMT = UTC+0) |
| 6 | 20 | 19,71 | 11 | **-6** | Bờ Đông Mỹ (EST = UTC-5; đỉnh ~15h → lệch -1h) |
| 7 | 20 | 10,97 | 10 | **-6** | Đông Canada (EST = UTC-5; đỉnh ~15h → lệch -1h) |
| 8 | 19 | 27,39 | 11 | **-5** | Khớp Orlando, Mỹ (EST = UTC-5) |
| 9 | 21 | 26,38 | 12 | **-7** | Texas (CST = UTC-6; đỉnh ~15h → lệch -1h) |
| 10 | 22 | 16,49 | 13 | **-8** | Vùng núi Mỹ (MST = UTC-7; đỉnh ~15h → lệch -1h) |
| 11 | 20 | 10,97 | 10 | **-6** | Đông Canada (EST = UTC-5; đỉnh ~15h → lệch -1h) |
| 12 | 14 | 12,41 | 4 | **0** | Khớp Dublin, Ireland (GMT = UTC+0) |
| 13 | 21 | 12,43 | 11 | **-7** | Minnesota (CST = UTC-6; đỉnh ~15h → lệch -1h) |
| 14 | 20 | 16,96 | 10 | **-6** | Bờ Đông Mỹ (EST = UTC-5; đỉnh ~15h → lệch -1h) |
| 15 | 20 | 12,80 | 10 | **-6** | New York / Bờ Đông Mỹ (EST = UTC-5; đỉnh ~15h → lệch -1h) |

*Lưu ý tuân thủ hợp đồng:* Các sai lệch 1–2 giờ ở nhóm site Bắc Mỹ xuất phát từ quán tính nhiệt tự nhiên (đỉnh nhiệt thực tế rơi vào 15h–16h thay vì 14h). Task A **giữ nguyên công thức `offset = 14 - giờ_đỉnh`** đưa về `[-12, 11]` theo đúng hợp đồng và **không sửa tay**.

![Nhiệt độ trung bình theo giờ trước và sau căn múi giờ](figures/A_timezone_alignment.png)

### 2. Khuyết mốc thời gian (missing hours) trong bảng thời tiết
- Lưới giờ đầy đủ từ `2016-01-01 00:00` đến `2018-12-31 23:00` có **26.304 giờ/site** (`8.784` giờ năm nhuận 2016 + `17.520` giờ năm 2017–2018; tổng 16 site = **420.864 dòng**).
- Dữ liệu gốc chỉ có **417.016 dòng** (0 bản ghi trùng khóa `(site_id, timestamp)`), tức **khuyết 3.848 giờ (0,91%)** (`771` giờ ở tập train và `3.077` giờ ở tập test).
- Khuyết giờ tập trung nặng ở **Site 7 & Site 11** (`1.117` giờ = `4,25%` mỗi site, khoảng khuyết liên tiếp dài tới `202` giờ ≈ 8,4 ngày), **Site 15** (`649` giờ = `2,47%`, riêng train khuyết `330` giờ), **Site 5** (`308` giờ = `1,17%`), **Site 12** (`270` giờ = `1,03%`), và **Site 1** (`254` giờ = `0,97%`). Site 0 và Site 8 đủ 100%.

### 3. Tỷ lệ thiếu rất cao ở các cột thời tiết (và cột thiếu 100% cả site)
Tính trên lưới đầy đủ 420.864 dòng (so với trên 417.016 dòng gốc):

| Cột thời tiết | Thiếu trên dòng gốc (%) | Thiếu trên lưới đủ 26.304h (%) | Khoảng khuyết liên tiếp dài nhất (giờ) | Site thiếu 100% |
|---|---:|---:|---:|---|
| `cloud_coverage` | 50,27% | **50,72%** | 741 (Site 1) | Site 7, 11 |
| `precip_depth_1_hr` | 34,98% | **35,58%** | 466 (Site 4) | Site 1, 5, 12 |
| `sea_level_pressure` | 7,65% | **8,49%** | 277 (Site 15) | Site 5 |
| `wind_direction` | 4,47% | **5,34%** | 202 (Site 7, 11) | *(Site 9 thiếu 30,42%)* |
| `wind_speed` | 0,18% | 1,10% | 202 (Site 7, 11) | Không |
| `dew_temperature` | 0,11% | 1,02% | 202 (Site 7, 11) | Không |
| `air_temperature` | 0,04% | 0,95% | 202 (Site 7, 11) | Không |

*Quan sát bổ sung:* Hai cặp **Site 0 ≡ Site 8** và **Site 7 ≡ Site 11** có dữ liệu thời tiết giống hệt nhau (cùng trạm khí tượng). Cột `precip_depth_1_hr` có `18.051` dòng (`4,33%`) mang giá trị `-1` (ký hiệu "mưa vết / trace" trong chuẩn NOAA).

![Tỷ lệ thiếu các cột thời tiết và số giờ bị khuyết theo site](figures/A_weather_missing_heatmap.png)

### 4. Thiếu có hệ thống ở `year_built` và `floor_count` (`building_metadata.csv`)
- Tổng **1.449 tòa nhà** (không trùng `building_id`, đủ 100% `site_id`, `primary_use`, `square_feet`).
- **`year_built`**: thiếu **774 / 1.449 tòa (53,42%)**, tương ứng **59,99%** số dòng của `train.csv` (miền `1900–2017`, trung vị `1970`). Thiếu **100%** ở 8/16 site (`6, 8, 9, 10, 11, 12, 13, 14`).
- **`floor_count`**: thiếu **1.094 / 1.449 tòa (75,50%)**, tương ứng **82,65%** số dòng của `train.csv` (miền `1–26` tầng, trung vị `3`). Thiếu **100%** ở 9/16 site (`0, 2, 3, 6, 9, 11, 13, 14, 15`) và `75%` ở site 12; ngược lại 6 site (`1, 4, 5, 7, 8, 10`) có đủ 100%.
- **Tương quan:** `log1p(square_feet)` tương quan mạnh với `floor_count` (`r = 0,567`), nhưng gần như không tương quan với `year_built` (`r = 0,077`). Điều này cho thấy việc điền giá trị thiếu cần được kiểm chứng kỹ vì điền kém có thể tạo nhiễu lớn cho `year_built`.

![Thiếu metadata tòa nhà theo site và phân bố sau IterativeImputer](figures/A_building_missing_and_imputation.png)

---

## Các phương án đã thử

Do `BasicFeatures` trong `src/common.py` chỉ sử dụng 7 cột (bỏ qua `year_built`, `floor_count`, 5 cột thời tiết và các cờ `*_missing`), để đo được đúng tác động của Task A mà **không sửa `src/common.py` hay `src/features.py`**, ta định nghĩa lớp `AFeatures(BasicFeatures)` trong `scripts/task_A.py`: giữ nguyên 7 cột gốc của `BasicFeatures`, bổ sung `year_built`, `floor_count`, 5 cột thời tiết còn lại (`cloud_coverage`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_direction`, `wind_speed`), và tự động nhận thêm các cột cờ `*_missing` hoặc nhóm `*_group` nếu có. Toàn bộ thử nghiệm dùng chung mô hình cố định `BasicModel` (`LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=42)`).

Tuân thủ nguyên tắc **mỗi lần chỉ đổi một thứ so với mốc `A00`**, rồi tiến hành ghép dần theo các thành phần được xác nhận:

1. **Mốc `A00`:** Dữ liệu thô (`load_raw("train")` + `build_base`) + `AFeatures` (14 đặc trưng) + `BasicModel`.
2. **Căn chỉnh múi giờ (`A01`):** Chỉ bật dịch thời gian `timestamp_local = timestamp_utc + offset` với `offset = ((14 - giờ_đỉnh + 12) % 24) - 12`, giữ nguyên `NaN` (không nội suy, không cờ missing).
3. **Lưới giờ đủ & nội suy theo site (`A02`):** Chỉ dựng lưới liên tục `2016-01-01 00:00 → 2018-12-31 23:00` (26.304 giờ/site) và nội suy tuyến tính (`linear`, `limit_direction="both"`) theo từng site; riêng góc hướng gió `wind_direction` (0°–360°) nội suy vòng tròn qua `(sin θ, cos θ)` rồi khôi phục bằng `atan2` để tránh nhảy giả `350° → 180° → 10°`; giữ nguyên `NaN` cho 6 cặp `(site, cột)` thiếu 100%.
4. **Cờ thiếu thời tiết `*_missing` (`A03`):** Chỉ thêm 4 cột nhị phân `int8` cho các cột thiếu ≥ 5% trên lưới (`cloud_coverage_missing`, `precip_depth_1_hr_missing`, `sea_level_pressure_missing`, `wind_direction_missing`) trên dữ liệu **chưa nội suy**.
5. **Xử lý thiếu `year_built` / `floor_count` trong `prepare_building` (chỉ dùng metadata tòa nhà, không dùng `meter_reading`):**
   - `keep_nan` (mốc `A00`): giữ nguyên `NaN` để LightGBM tự học hướng rẽ nhánh tối ưu.
   - `unknown_group` (`A04`): giữ nguyên cột số gốc (tránh làm hỏng phép tính số học ở Task C) và thêm 2 cột phân loại không âm `year_built_group` (`0 = không rõ`, `1–6` theo giai đoạn xây) và `floor_count_group` (`0 = không rõ`, `1–4` theo nhóm số tầng).
   - `knn` (`A05`): chuẩn hóa `StandardScaler` trên `[log1p(square_feet), year_built, floor_count]` ghép one-hot `primary_use`, điền bằng `KNNImputer(n_neighbors=5, weights="distance")`, nghịch chuẩn hóa, kẹp về miền quan sát `[1900, 2017]` và `[1, 26]` rồi làm tròn.
   - `iterative` (`A06`): cùng ma trận đặc trưng chuẩn hóa nhưng điền bằng `IterativeImputer(max_iter=20, random_state=42)` (MICE với `BayesianRidge` có điều chuẩn L2), kẹp miền và làm tròn.
6. **Các tổ hợp kiểm chứng tương tác (`A07`, `A08`, `A09`):**
   - `A07`: Ghép căn múi giờ + lưới giờ + nội suy (chưa cờ `*_missing`).
   - `A08`: `A07` + 4 cờ `*_missing` của thời tiết (kiểm chứng giả thuyết cờ missing chỉ phát huy tác dụng **sau** nội suy).
   - `A09`: `A08` + `prepare_building(strategy="iterative")` (tổ hợp cuối cùng).

---

## Kết quả (bảng ablation)

Toàn bộ số liệu dưới đây là **kết quả chạy thật** trên 20.216.100 dòng của `train.csv` (khớp 100% với `results/ablation_A.csv`):

| `exp_id` | Mô tả (`description`) | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `decision` | `runtime_min` |
|---|---|---:|---:|---:|---|---:|
| `A00` | Baseline: raw data + AFeatures + BasicModel | 1.011991 | 1.058076 | 0.000000 | baseline | 14.00 |
| `A01` | Weather: timezone alignment only (offset = 14 - peak_utc) | 1.009999 | 1.056147 | -0.001992 | reject | 12.92 |
| `A02` | Weather: full hourly grid + per-site interpolation only (no tz align) | 1.008969 | 1.055488 | -0.003022 | accept | 13.60 |
| `A03` | Weather: add `*_missing` flags (>=5% missing) only (no tz align, no interp) | 1.011991 | 1.058076 | 0.000000 | reject | 13.47 |
| `A04` | Building: year_built/floor_count unknown_group categories only | 1.011966 | 1.058326 | -0.000025 | accept | 13.01 |
| `A05` | Building: year_built/floor_count KNNImputer only | 1.012162 | 1.059097 | +0.000171 | reject | 13.06 |
| `A06` | Building: year_built/floor_count IterativeImputer (MICE) only | 1.011752 | 1.057952 | -0.000239 | accept | 13.31 |
| `A07` | Combined: timezone align + hourly grid + interpolation (no missing flags) | 1.007126 | 1.052798 | -0.004865 | accept | 12.71 |
| `A08` | Combined: timezone align + hourly grid + interpolation + `*_missing` flags | 1.006845 | 1.052784 | -0.005146 | accept | 12.36 |
| **`A09`** | **Final combo: A08 weather + building IterativeImputer (MICE)** | **1.006458** | **1.052719** | **-0.005533** | **accept** | **13.28** |

### Chi tiết RMSLE theo từng loại meter

| `exp_id` | Meter 0 (Điện) | Meter 1 (Nước lạnh) | Meter 2 (Hơi nước) | Meter 3 (Nước nóng) | Số meter không xấu đi |
|---|---:|---:|---:|---:|---:|
| `A00` | 0.738160 | 1.222274 | 1.364235 | 1.454837 | — |
| `A01` | 0.738485 | 1.222967 | 1.355410 | 1.447273 | 2/4 |
| `A02` | 0.736117 | 1.218205 | 1.359215 | 1.452789 | 4/4 |
| `A03` | 0.738160 | 1.222274 | 1.364235 | 1.454837 | 4/4 *(trùng A00)* |
| `A04` | 0.737979 | 1.222669 | 1.364087 | 1.454609 | 3/4 |
| `A05` | 0.738581 | 1.222420 | 1.364438 | 1.453903 | 1/4 |
| `A06` | 0.737778 | 1.221920 | 1.364849 | 1.453763 | 3/4 |
| `A07` | 0.736238 | 1.218659 | 1.351989 | 1.445291 | 4/4 |
| `A08` | 0.736588 | 1.217327 | 1.351261 | 1.445735 | 4/4 |
| **`A09`** | **0.735594** | **1.217222** | **1.351878** | **1.445240** | **4/4** |

![Biểu đồ tổng hợp kết quả ablation Task A và cải thiện theo từng meter](figures/A_ablation_results.png)

---

## Phương án chọn và lý do

Ta chọn tổ hợp **`A09`** làm cấu hình mặc định trong `src/data.py` (`prepare_weather(weather)` và `prepare_building(building)`), giúp giảm `rmsle` từ **1,011991 xuống 1,006458 (`-0,005533`)**, đồng thời cải thiện **cả 4/4 loại meter** (đặc biệt hơi nước `-0,012357` và nước nóng `-0,009597`) và giảm `rmsle_all_rows` từ `1,058076` xuống `1,052719` (`-0,005357`):

1. **Căn múi giờ + Lưới giờ đầy đủ + Nội suy theo site (`A01`, `A02` → `A07`):**
   - Nội suy đơn lẻ (`A02`) đóng góp lớn nhất (`-0,003022`, cải thiện 4/4 meter) vì lấp các khoảng đứt dữ liệu cảm biến và 3.848 giờ khuyết.
   - Căn múi giờ đơn lẻ (`A01`) giảm mạnh tải sưởi (`meter 2`: `-0,0088`, `meter 3`: `-0,0076`) nhưng chưa cải thiện `meter 0`/`meter 1` khi chạy riêng (`+0,0003`/`+0,0007`) do ảnh hưởng lệch pha 1h ở các site Mỹ kết hợp việc thiếu nội suy biên. Tuy nhiên khi ghép cùng nội suy (`A07`), hiệu ứng cộng hưởng rất đẹp: `rmsle` giảm mạnh xuống **1,007126 (`-0,004865`)** và **4/4 meter đều cải thiện rõ rệt**, đồng thời tạo nền chuỗi thời gian liên tục, đúng pha cho Task C (`add_weather_features`: trung bình trượt 24h/72h, độ giờ sưởi/làm mát).
   - Giữ `NaN` tuyệt đối cho 6 cặp cột thiếu 100% cả site để không tạo giá trị giả xuyên site, và dùng nội suy vòng tròn `(sin, cos)` cho `wind_direction`.
2. **4 cờ `*_missing` thời tiết ghi nhận trước nội suy (`A03` vs `A08`):**
   - Kết quả thực nghiệm rất sâu sắc: khi **chưa nội suy** (`A03`), cờ `*_missing` cho `delta = 0,000000` (trùng khít `A00` đến 6 chữ số thập phân) vì LightGBM đã tự rẽ nhánh riêng cho `NaN`.
   - Ngược lại, **sau khi nội suy** (`A08` vs `A07`), các ô `NaN` bị lấp mất nên 4 cờ `*_missing` giúp mô hình phân biệt dữ liệu đo thật với dữ liệu nội suy qua các khoảng khuyết dài (như `cloud_coverage` khuyết tới 741 giờ), kéo `rmsle` giảm thêm **`-0,000281`** (từ `1,007126` xuống `1,006845`, nổi bật ở `meter 1`: `-0,001332` và `meter 2`: `-0,000728`).
3. **Điền `year_built` và `floor_count` bằng `IterativeImputer` / MICE (`A06` & `A09`):**
   - `KNNImputer` (`A05`) làm xấu kết quả (`+0,000171`, 3/4 meter xấu đi) vì `year_built` tương quan rất yếu với `square_feet` (`r = 0,077`), dẫn đến nhiễu cục bộ theo 5 hàng xóm gần nhất.
   - `unknown_group` (`A04`) chỉ giảm không đáng kể (`-0,000025`).
   - `IterativeImputer` (`BayesianRidge` có điều chuẩn L2) tận dụng tốt tương quan mạnh giữa `log1p(square_feet)` + `primary_use` với `floor_count` (`r = 0,567`) trong khi co `year_built` êm về trung bình nhóm mà không sinh ngoại lai. Khi ghép vào `A08` thành **`A09`**, `rmsle` tiếp tục giảm thêm **`-0,000387`** xuống **`1,006458`**, tốt nhất ở 3/4 meter (`meter 0`, `meter 1`, `meter 3`) và thấp nhất toàn cục trên cả `rmsle` lẫn `rmsle_all_rows`.

*Kiểm tra toàn vẹn (`python -m src.data`):* Đạt 100% các ràng buộc hợp đồng — đúng chữ ký 1 tham số, 0 trùng khóa `(site_id, timestamp)`, đủ lưới `420.864` dòng (`2016-01-01 00:00 → 2018-12-31 23:00`), 6 cặp cột thiếu cả site giữ nguyên 100% `NaN`, đúng `1.449` dòng `building_metadata`, và ghép trơn tru với `common.build_base`.

---

## Khác gì so với báo cáo khóa trước

| Khía cạnh | Báo cáo khóa trước | Thiết kế của Task A (nhóm ta) |
|---|---|---|
| Phạm vi meter | Chỉ xử lý điện (`meter 0`) | Đánh giá và tối ưu đồng thời trên **cả 4 loại meter** (`0, 1, 2, 3`), đặc biệt chứng minh lợi ích lớn trên hơi nước (`-0,0124`) và nước nóng (`-0,0096`) |
| Căn chỉnh múi giờ | Không thực hiện căn múi giờ tự động từ dữ liệu | Ước lượng độ lệch giờ thuần túy từ dữ liệu nhiệt độ đỉnh 14h (`offset = 14 - peak_utc`) cho toàn bộ 16 site |
| Lưới giờ & nội suy thời tiết | Không dựng lưới đủ 2016–2018; chưa xử lý góc hướng gió & cờ thiếu sau nội suy | Dựng đủ lưới 26.304 giờ/site, nội suy vòng tròn `(sin, cos)` cho `wind_direction`, giữ `NaN` cột thiếu cả site, bổ sung 4 cờ `*_missing` trước nội suy và chứng minh tác dụng tương tác với nội suy qua ablation |
| Xử lý thiếu `year_built` / `floor_count` | Điền `floor_count` theo bậc | So sánh định lượng 4 hướng khác: giữ `NaN`, nhóm `"không rõ"`, `KNNImputer`, và chọn **`IterativeImputer` (MICE / `BayesianRidge`)** trên `log1p(square_feet)` + `primary_use` |
| Giao thức đánh giá | Chia thời gian cố định tháng 1–9 / 10–12 | Ablation chuẩn từng biến một trên **4-fold CV theo tháng** trên đủ 20,2 triệu dòng với mặt nạ chấm điểm `eval_mask` cố định |

---

## Hạn chế, việc chưa làm

1. **Sai lệch 1–2 giờ cố định & chưa tính giờ mùa hè (DST):** Công thức mốc đỉnh `14h` khiến 9 site Bắc Mỹ lệch sớm `-1h` (do đỉnh nhiệt thực tế khoảng 15h) và Site 2 (sa mạc Arizona) lệch `-2h` (đỉnh ~16h). Ngoài ra công thức dùng một offset cố định cả năm nên chưa phản ánh chuyển đổi giờ mùa hè/mùa đông (DST) tại Mỹ và châu Âu.
2. **Nội suy tuyến tính qua khoảng khuyết rất dài:** Các đoạn mất cảm biến kéo dài hàng trăm giờ (ví dụ `cloud_coverage` ở Site 1 khuyết liên tiếp 741 giờ, hay `air_temperature` ở Site 7/11 khuyết 202 giờ) chỉ được nối thẳng tuyến tính nên bỏ qua dao động ngày–đêm trong đoạn khuyết (dù cờ `*_missing` đã phần nào giúp mô hình nhận diện).
3. **Giá trị `precip_depth_1_hr = -1` (mưa vết):** Đang giữ nguyên giá trị gốc `-1` của NOAA, chưa kiểm thử việc tách cờ mưa vết hay quy về `0,1 mm`.
4. **Cờ thiếu cho metadata tòa nhà kết hợp MICE:** Chưa chạy riêng thí nghiệm `A09` kèm thêm `year_built_missing` / `floor_count_missing` (ưu tiên giữ bảng gọn và số liệu mọi tham số mặc định đều đã được xác thực).
5. **Tương tác với Task B, C, D:** Toàn bộ ablation chạy trên `AFeatures` + `BasicModel` chưa qua lọc dị thường (Task B) và chưa có đặc trưng thời tiết trễ/trượt (Task C). Khi ghép toàn pipeline (mục 7), cần chạy lại ablation phần thời tiết của Task C trên dữ liệu đã căn giờ của Task A.

---

## Đề xuất thay đổi hợp đồng

*(Tuân thủ quy tắc mục 0: không chỉnh sửa `src/config.py` và `src/common.py`.)*

1. **Đảm bảo Task C (`FeatureBuilder`) nhận đủ cột của Task A:** `BasicFeatures` trong `src/common.py` chỉ đọc 7 cột tối thiểu nên không sử dụng 4 cờ `*_missing`, 5 cột thời tiết bổ sung, `year_built`, và `floor_count`. Đề xuất người làm Task C đưa toàn bộ các cột thời tiết đã chuẩn hóa, 4 cờ `*_missing` (có sẵn sau `prepare_weather`), và `year_built`/`floor_count` (sau `prepare_building`) vào `FeatureBuilder`, đồng thời giữ lại `scripts/task_A.py` (chứa `AFeatures`) làm công cụ tái lập ablation độc lập cho Task A.
2. **Thử nghiệm mốc đỉnh nhiệt độ `15h` ở bước ghép (Mục 7):** EDA cho thấy 9/16 site ở Mỹ/Canada đạt cực đại nhiệt độ quanh `15h` giờ địa phương (chỉ nhóm châu Âu đạt `14h`). Ở bước ghép toàn pipeline, nhóm có thể thử một ablation nhỏ so sánh `PEAK_LOCAL_HOUR = 14` (hợp đồng v1.0 hiện hành) với `15` (hoặc căn riêng theo tương quan nhiệt độ–phụ tải trên tập train của fold) để xem `meter 0` và `meter 1` có cải thiện thêm hay không.
