# Task A: Dữ liệu, Múi giờ và Thời tiết

> **Phạm vi dữ liệu:** Toàn bộ bộ dữ liệu thật Kaggle `ashrae-energy-prediction` trong `data/raw/` (6 liên kết tượng trưng tới thư mục gốc theo `DEC-001`): `train.csv` (`20,216,100` dòng, 4 loại meter), `building_metadata.csv` (`1,449` tòa nhà trên 16 site), `weather_train.csv` (`139,773` dòng, 2016) và `weather_test.csv` (`277,243` dòng, 2017–2018; tổng `417,016` dòng thô, lưới chuẩn `420,864` dòng).
> **Giao thức & độ đo:** 4-fold cross-validation theo tháng `fold_id = (month - 1) % 4` (`F0={1,5,9}`, `F1={2,6,10}`, `F2={3,7,11}`, `F3={4,8,12}`, `SEED=42`), giữ nguyên `src/config.py` và `src/common.py` **100% nguyên văn** (`DEC-003`). Độ đo chính là **pooled OOF RMSLE** trên mặt nạ cố định `eval_mask` (`19,867,540` dòng hợp lệ; chỉ loại `348,560` dòng lỗi cảm biến `(site_id == 0) & (meter == 0) & (timestamp < "2016-05-21")`). Nhãn giao thức: `reference_cv` (cố định `n_estimators=300`, không dùng early stopping trên validation ngoài).
> **Truy xuất nguồn (Provenance):** Báo cáo này tích hợp **độc lập và tách bạch** giữa (i) bảng ablation lịch sử `A00–A09` (`results/historical/ablation_A_historical.csv`, chỉ đọc `mode 0444`, chạy trên Windows `x86_64`) và (ii) kết quả tái lập toàn bộ 20.2M dòng trên hệ thống tích hợp (`results/ablation_A.csv`, `results/ablation_A_details.csv`, cache `data/cache/full/` fingerprint `0de5bfa2490e`, manifest `dataset_fingerprint=af5ea67f68e5`, `code_version=9d9102cb4d4d`, macOS `26.0.1` ARM64 Apple M1 Pro, `lightgbm==4.7.0`, `scikit-learn==1.5.2`).
> **Quy tắc chấp nhận (`DEC-004`):** `ACCEPT` khi và chỉ khi `delta_vs_base < 0` **và** `>= 3/4` meter có `delta_meter <= 0.0`; ghi thêm cờ `significant_0005` (`|delta_vs_base| >= 0.0005`) trong `*_details.csv` để minh bạch với lịch sử Task B.

---

## Vấn đề (kèm số liệu EDA)

Phân tích khám phá (EDA) trên `weather_train.csv` + `weather_test.csv` (`417,016` dòng) và `building_metadata.csv` (`1,449` tòa nhà) xác nhận **5 vấn đề kỹ thuật cốt lõi** cần xử lý trước khi làm sạch dị thường (Task B) và tạo đặc trưng (Task C):

### 1. Lệch múi giờ giữa thời tiết (UTC) và đồng hồ năng lượng (giờ địa phương)

Các tệp thời tiết được ghi theo **UTC**, còn `meter_reading` ghi theo **giờ địa phương** của từng site. Theo `PROJECT_CONTRACT.md` §5, độ lệch giờ được ước lượng hoàn toàn từ dữ liệu bằng công thức:

$$\text{offset} = \bigl((\text{PEAK\_LOCAL\_HOUR} - \text{peak\_hour\_utc} + 12) \bmod 24\bigr) - 12 \in [-12, 11], \quad \text{mặc định } \text{PEAK\_LOCAL\_HOUR} = 14.$$

Kiểm toán độc lập (`logs/workers/research-eda/wave0_site_metadata_summary.json`) chứng minh **độ ổn định tuyệt đối 16/16 site**: mọi site đều có **cùng một `peak_hour_utc` giống hệt nhau** trên tập `train` (2016), tập `test` (2017–2018) và tập `combined` (2016–2018) — **không có trôi lệch (zero drift)**.

| Site | `peak_utc` (`tr / te / all`) | `T_peak` TB (°C) | Giờ thấp nhất UTC | `2nd UTC` | Biên độ đỉnh `margin` (°C) | Đỉnh mùa `DJF / JJA` UTC | `offset` (`14h`, hợp đồng) | `offset` (`15h`, độ nhạy) | Đặc trưng khí hậu & dữ liệu quan sát *(ẩn danh theo `DEC-019`)* |
|---:|:---:|---:|---:|---:|---:|:---:|---:|---:|---|
| 0 | `19 / 19 / 19` | 27.39 | 11 | 20 | 0.157 | `20 / 18` | **-5** | -4 | Trùng trạm Site 8; cận nhiệt đới ẩm (`dew` med 18.9 °C); `°F→0.1°C` |
| 1 | `14 / 14 / 14` | 15.15 | 5 | 15 | 0.075 | `14 / 15` | **0** | +1 | Ôn đới hải dương; đỉnh phẳng (`0.075 °C`); SI 0.1 °C |
| 2 | `23 / 23 / 23` | 30.56 | 13 | 22 | 0.188 | `23 / 23` | **-9** | -8 | Khô nóng (`max` 48.3 °C, `dew` med 3.3 °C); `°F→0.1°C` |
| 3 | `20 / 20 / 20` | 18.97 | 10 | 19 | 0.086 | `20 / 19` | **-6** | -5 | Dải `20h UTC`; `Jan 2.9 / Jul 27.3 °C`; `°F→0.1°C` |
| 4 | `22 / 22 / 22` | 18.71 | 13 | 23 | 0.091 | `23 / 22` | **-8** | -7 | Ven biển ôn hòa (`Jan 10.9 / Jul 17.2 °C`); `°F→0.1°C` |
| 5 | `14 / 14 / 14` | 13.29 | 5 | 15 | 0.051 | `14 / 15` | **0** | +1 | Ôn đới hải dương; đỉnh phẳng (`0.051 °C`); 100% số nguyên °C |
| 6 | `20 / 20 / 20` | 19.71 | 11 | 19 | 0.150 | `20 / 19` | **-6** | -5 | Dải `20h UTC`; `Jan 3.2 / Jul 26.1 °C`; `°F→0.1°C` |
| 7 | `20 / 20 / 20` | 10.97 | 10 | 19 | 0.138 | `20 / 21` | **-6** | -5 | Trùng trạm Site 11; lục địa lạnh (`min -28.8 °C`); SI 0.1 °C |
| 8 | `19 / 19 / 19` | 27.39 | 11 | 20 | 0.157 | `20 / 18` | **-5** | -4 | Trùng trạm Site 0 (bit-exact); `°F→0.1°C` |
| 9 | `21 / 21 / 21` | 26.38 | 12 | 22 | 0.125 | `22 / 21` | **-7** | -6 | Dải `21h UTC`; `max` 42.8 °C, `dew` med 16.7 °C; `°F→0.1°C` |
| 10 | `22 / 22 / 22` | 16.49 | 13 | 23 | 0.112 | `22 / 23` | **-8** | -7 | Khô lục địa (`dew` med 0.0 °C, `Jan -2.1 / Jul 27.2 °C`); `°F→0.1°C` |
| 11 | `20 / 20 / 20` | 10.97 | 10 | 19 | 0.138 | `20 / 21` | **-6** | -5 | Trùng trạm Site 7 (bit-exact); SI 0.1 °C |
| 12 | `14 / 14 / 14` | 12.41 | 4 | 15 | 0.033 | `14 / 15` | **0** | +1 | Ôn đới hải dương; đỉnh phẳng nhất (`0.033 °C`); SI 0.1 °C |
| 13 | `21 / 21 / 21` | 12.43 | 11 | 22 | 0.100 | `21 / 21` | **-7** | -6 | Lục địa lạnh (`min -28.9 °C`, `Jul−Jan = +31.4 °C`); `°F→0.1°C` |
| 14 | `20 / 20 / 20` | 16.96 | 10 | 19 | 0.102 | `20 / 20` | **-6** | -5 | Dải `20h UTC`; `Jan 0.7 / Jul 25.1 °C`; `°F→0.1°C` |
| 15 | `20 / 20 / 20` | 12.80 | 10 | 19 | 0.064 | `20 / 20` | **-6** | -5 | Dải `20h UTC`; `Jan -3.3 / Jul 21.3 °C`; `°F→0.1°C` |

- **Lưu ý ẩn danh địa lý (`DEC-019`):** Các tệp CSV gốc của Kaggle **không chứa** cột `country`, `city`, `state`, `province` hay `lat/lon`. Báo cáo lịch sử từng chú thích tên thành phố tham khảo, nhưng phiên bản tích hợp chỉ giữ các sự kiện kiểm chứng trực tiếp từ dữ liệu: 100% Bắc bán cầu (`Jul − Jan` từ `+6.3 °C` ở Site 4 đến `+31.4 °C` ở Site 13), hai cặp trạm khí tượng giống hệt từng bit `(0, 8)` và `(7, 11)`, và dấu vết làm tròn `°F → 0.1 °C` (chữ số thập phân `.5` xuất hiện `0–1` lần/26.2k dòng ở 11 site `[0,2,3,4,6,8,9,10,13,14,15]` so với `~10%` ở 4 site SI `[1,7,11,12]` và 100% số nguyên °C ở Site 5).
- **Độ nhạy `PEAK_LOCAL_HOUR = 14` vs `15` (`DEC-012`):** Tăng mốc từ `14h` lên `15h` dịch **đồng loạt `+1h`** cho cả 16 site — tuy kéo 6 site `-6h` (`3,6,7,11,14,15`) về `-5h`, 2 site `-7h` (`9,13`) về `-6h` và Site `10` (`-8h`) về `-7h`, nhưng đồng thời đẩy **Site 0 & 8 (`-5 → -4`), Site 4 (`-8 → -7`) và 3 site đỉnh phẳng `1, 5, 12` (`0 → +1`, `margin` chỉ `0.033–0.075 °C`)** lệch theo chiều ngược lại. Ngoài ra đỉnh nhiệt theo mùa `DJF` vs `JJA` dịch từ `-2h` (Sites 0, 8) đến `+1h` (Sites 1, 5, 7, 10, 11, 12). Do đó `DEC-012` giữ nguyên **`PEAK_LOCAL_HOUR = 14`** làm mặc định hợp đồng v1.0.

![So sánh nhiệt độ trung bình theo giờ UTC trước và sau căn múi giờ (hình lịch sử Task A)](figures/A_timezone_alignment.png)
*Hình A1 (`A_timezone_alignment.png`, `2088×816`, 150 DPI — Phạm vi: full `weather_{train,test}` 2016–2018, bản lịch sử Task A): Đường cong nhiệt độ trung bình theo giờ của 16 site trước và sau khi áp dụng `offset = 14 - peak_hour_utc`.*

![Kiểm toán căn chỉnh múi giờ và độ nhạy PEAK_LOCAL_HOUR=14 so với 15](figures/E_timezone_alignment.png)
*Hình A2 (`E_timezone_alignment.png`, `1978×824`, 150 DPI — Phạm vi: **Actual full** `417,016` dòng `weather_{train,test}` qua `src.data`): Đối chiếu đường cong UTC so với giờ địa phương `14h` và phân tích độ nhạy khi dịch sang `PEAK_LOCAL_HOUR = 15` (`DEC-012`).*

### 2. Khuyết mốc thời gian và 85 site-hour bị dịch qua biên (`DEC-017`)

- Lưới giờ đầy đủ từ `2016-01-01 00:00:00` đến `2018-12-31 23:00:00` gồm **`26,304` giờ/site** (`8,784` giờ năm nhuận 2016 + `8,760 × 2 = 17,520` giờ năm 2017–2018; tổng 16 site = **`420,864` dòng**).
- Dữ liệu gốc có **`417,016` dòng** (`0` bản ghi trùng khóa `(site_id, timestamp)`), tức **khuyết `3,848` giờ (`0.91%`)**: `771` giờ trong `weather_train.csv` và `3,077` giờ trong `weather_test.csv`.
- Khuyết giờ tập trung mạnh tại **Site 7 & Site 11** (`1,117` giờ = `4.25%`/site, `170` train + `947` test, khoảng khuyết liên tiếp dài nhất **`202` giờ ≈ 8.4 ngày**), **Site 15** (`649` giờ = `2.47%`, `330` train + `319` test), **Site 5** (`308` giờ = `1.17%`), **Site 12** (`270` giờ = `1.03%`), và **Site 1** (`254` giờ = `0.97%`). Site 0 và Site 8 đủ 100% (`0` giờ khuyết).
- **Kiểm toán 85 site-hour dịch biên** (trên 13 site có `offset < 0`, $\sum |\text{offset}| = 2\times 5 + 6\times 6 + 2\times 7 + 2\times 8 + 1\times 9 = \mathbf{85}$):

| Vùng biên khi dịch múi giờ (`PEAK_LOCAL_HOUR = 14`) | Số slot lý thuyết | Số dòng thực tế | Cơ chế xử lý trong `prepare_weather` & chi tiết |
|---|---:|---:|---|
| Đầu 2016 (`2015-12-31` địa phương) | `85` | **`77` dòng bị loại** | Rơi ra ngoài `GRID_START` khi left-join (`8` slot vốn đã khuyết trong `weather_train.csv`: `2016-01-01 00:00 UTC` ở Sites `4,6,9,10,14,15` + `04:00, 05:00 UTC` ở Site `15`). |
| Giao điểm `2016-12-31` tối (địa phương) | `85` | **`79` dòng kéo từ `weather_test`** | Kéo từ `2017-01-01 00:00..(\|\text{offset}\|-1):00 UTC` (`6` slot khuyết trong `weather_test.csv`: `2017-01-01 00:00 UTC` ở Sites `4,6,9,10,14,15`). |
| Đuôi cuối `2018-12-31` (địa phương) | `85` | **`85` giờ khuyết cưỡng bức** *(+1 giờ gốc S10 `04:00`)* | Không có dữ liệu UTC năm 2019 → **forward-fill** bởi `limit_direction="both"` (`S0/S8`: 5h `19–23h`; `S3/S6/S7/S11/S14/S15`: 6h `18–23h`; `S9/S13`: 7h `17–23h`; `S4/S10`: 8h `16–23h`; `S2`: 9h `15–23h`). |
| Nội suy xuyên biên `2016-12-31 23:00 ↔ 2017-01-01 00:00` | 16 site | **9 site có cột bắc cầu** | `2017-01-01 00:00 UTC` khuyết ở 7 site (`4,5,6,9,10,14,15`). Sau dịch giờ: **Site 5 (`offset=0`)** nối qua biên trên cả 5 cột không all-NA; `cloud_coverage` ở Sites `1,2,4,10,14`; `precip_depth_1_hr` ở Sites `7,11`; cả 2 cột ở Site `15`; `0` cột xuyên biên ở Sites `0,3,6,8,9,12,13`. |

> **Tuyên bố giả định `transductive` (`DEC-017`):** Vì bài toán Kaggle cung cấp sẵn **biến ngoại sinh thời tiết** giai đoạn 2016–2018 (`common.load_raw` nối `weather_train` + `weather_test`), `prepare_weather` thực hiện nội suy hai chiều (`limit_direction="both"`) trên toàn lưới liên tục 2016–2018 (không chạm `meter_reading`, **zero target leakage**). Tuy nhiên, đây là thiết lập **transductive** đối với thời tiết — **không được tuyên bố là dự báo nhân quả trực tuyến (online causal forecasting)**. Đồng thời, mọi đặc trưng trượt mới ở Task C (`add_weather_features`) bắt buộc chỉ dùng quá khứ (`center=False`).

### 3. Tỷ lệ thiếu cao ở các cột thời tiết & phát hiện mã hóa mưa-rỗng (`DEC-020`)

| Cột thời tiết | Thiếu trên dòng gốc (`417,016`) | Thiếu lưới chưa dịch (`420,864`) | Thiếu lưới đã dịch (`420,864`) | Khuyết liên tiếp dài nhất (giờ) | Cờ `*_missing` (`>= 5%`) | Site thiếu 100% *(6 cặp)* |
|---|---:|---:|---:|---:|:---:|---|
| `cloud_coverage` | 50.27% | 50.72% | **50.73%** | 741 (Site 1) | Có | Site `7, 11` |
| `precip_depth_1_hr` | 34.98% | 35.58% | **35.59%** | 466 (Site 4) | Có | Site `1, 5, 12` |
| `sea_level_pressure` | 7.65% | 8.49% | **8.51%** | 277 (Site 15) | Có | Site `5` |
| `wind_direction` | **4.47%** *(`<5%`!)* | **5.34%** | **5.36%** | 202 (Site 7, 11) | **Có** *(nhờ dựng lưới)* | Không *(Site 9 thiếu 30.42%)* |
| `wind_speed` | 0.18% | 1.10% | 1.11% | 202 (Site 7, 11) | Không | Không |
| `dew_temperature` | 0.11% | 1.02% | 1.04% | 202 (Site 7, 11) | Không | Không |
| `air_temperature` | 0.04% | 0.95% | 0.97% | 202 (Site 7, 11) | Không | Không |

- **Điểm tinh tế về `wind_direction`:** Trên dòng gốc, tỷ lệ thiếu chỉ `4.47%` (`< 5%`), nhưng sau khi mở rộng đủ lưới `420,864` giờ đã tăng lên `5.34%` (và `5.36%` sau dịch biên), vượt ngưỡng `>= 5%` để tạo cờ `wind_direction_missing`. Ngoài ra, `9.84%` giá trị khác `NaN` bằng `0.0` (lặng gió/hướng Bắc) và `9,454` dòng bằng `360.0`.
- **Phát hiện quan trọng `DEC-020` (`precip_depth_1_hr` mã hóa giờ khô bằng `NaN`):**
  - Toàn bộ tập có **`18,051` dòng mang giá trị `-1`** (`4.33%`, ký hiệu *trace / mưa vết* chuẩn NOAA) và `0` dòng `< -1`.
  - Riêng **Site 7 & Site 11** (`90.4%` `NaN` trên lưới): trong `2,528` dòng khác `NaN`, có `0` dòng `-1`, **`0` dòng `0.0`**, và `2,528` dòng `> 0` (**100% có mưa**).
  - Riêng **Site 15** (`77.7%` `NaN` trên lưới): trong `5,869` dòng khác `NaN`, có `3,987` dòng `-1`, **`0` dòng `0.0`**, và `1,882` dòng `> 0`.
  - **Hệ quả:** Khi `prepare_weather` nội suy tuyến tính `precip_depth_1_hr`, các chuỗi giờ **khô (`NaN`)** trên Sites 7, 11 và 15 bị bắc cầu bằng các giá trị **khác `0`**! Để bảo toàn parity `G1/A09`, `prepare_weather` giữ nguyên hành vi hợp đồng, nhưng `DEC-020` **bắt buộc Task C phải giữ lại `precip_depth_1_hr_missing`** (cùng 3 cờ `*_missing` còn lại) để mô hình cây phân biệt mưa đo thật với đoạn khô bị nội suy, đồng thời thận trọng khi dẫn xuất đặc trưng tổng mưa trượt.
- `cloud_coverage` nhận các số nguyên rời rạc kiểu okta `{0..9}` (trong đó `9` là bầu trời bị che khuất theo NOAA ISD).

![Tỷ lệ thiếu các cột thời tiết và số giờ bị khuyết theo site (hình lịch sử Task A)](figures/A_weather_missing_heatmap.png)
*Hình A3 (`A_weather_missing_heatmap.png`, `2218×959`, 150 DPI — Phạm vi: full `weather_{train,test}`, bản lịch sử Task A): Heatmap tỷ lệ `NaN` theo `site_id × cột thời tiết` và số giờ khuyết trên lưới 26,304h/site.*

### 4. Thiếu có hệ thống ở `year_built` và `floor_count` (`building_metadata.csv`)

- Tổng **`1,449` tòa nhà** (`0` trùng `building_id`, đủ 100% `site_id`, `primary_use`, `square_feet`; 16 lớp `primary_use`, đứng đầu là `Education` `549` = `37.9%`, `Office` `279` = `19.3%`, `Entertainment/public assembly` `184` = `12.7%`, `Public services` `156` = `10.8%`, `Lodging/residential` `147` = `10.1%`).
- **`year_built`:** thiếu **`774 / 1,449` tòa (`53.42%`)**, tương ứng **`59.99%`** số dòng `train.csv` (miền `1900–2017`, trung vị `1970`). Thiếu **100%** ở **8/16 site** (`6, 8, 9, 10, 11, 12, 13, 14`).
- **`floor_count`:** thiếu **`1,094 / 1,449` tòa (`75.50%`)**, tương ứng **`82.65%`** số dòng `train.csv` (miền `1–26` tầng, trung vị `3`). Thiếu **100%** ở **9/16 site** (`0, 2, 3, 6, 9, 11, 13, 14, 15`) và `75.0%` (`27/36`) ở Site 12; 6 site (`1, 4, 5, 7, 8, 10`) đủ 100%.
- **Tương quan (pairwise non-null):** `r(log1p(square_feet), floor_count) = 0.5665` (mạnh), `r(log1p(square_feet), year_built) = 0.0766` (rất yếu), `r(year_built, floor_count) = 0.0994`. Vì `site_id` thiếu 100% theo từng site, phương pháp điền thiếu **loại bỏ `site_id`** khỏi ma trận imputer để tránh nội suy sai theo biến câm.

![Tổng quan tỷ lệ thiếu metadata, thời tiết và phân rã precip_depth_1_hr zero-0.0 trên Sites 7/11/15](figures/E_missingness_metadata_weather.png)
*Hình A4 (`E_missingness_metadata_weather.png`, `2059×1018`, 150 DPI — Phạm vi: **Actual full** `building_metadata` `1,449` tòa + `weather_{train,test}` `417,016` / `420,864` lưới): Tổng hợp dữ liệu thiếu metadata & thời tiết và làm nổi bật cơ chế mã hóa khô = `NaN` (`0` giá trị `0.0`) ở `precip_depth_1_hr` tại Sites 7, 11, 15 (`DEC-020`).*

![Thiếu metadata tòa nhà theo site và phân bố sau IterativeImputer](figures/A_building_missing_and_imputation.png)
*Hình A5 (`A_building_missing_and_imputation.png`, `2391×765`, 150 DPI — Phạm vi: full `1,449` tòa nhà, bản lịch sử Task A): Tỷ lệ thiếu `year_built`/`floor_count` theo site và phân bố giá trị trước/sau `IterativeImputer` (MICE).*

### 5. Rủi ro tương thích thư viện được phát hiện khi tích hợp (`src/data.py`)

Trong quá trình chuyển `task_A/src/data.py` sang `src/data.py` (môi trường `.venv` Python `3.12.4`, `scikit-learn==1.5.2`, `pandas==2.2.3`), đội ngũ phát hiện **hai lỗi tinh vi ở thư viện nền** (`logs/workers/data-eng/w1_data_core.md`):
1. **Lỗi `IterativeImputer(keep_empty_features=True)` trong `scikit-learn 1.5.2`:** Khi thêm `keep_empty_features=True` để bảo vệ các tập con giả lập có cột all-NaN, `IterativeImputer` **âm thầm suy biến về điền trung bình (mean imputation)** (`year_built = 1968.0`, sai lệch tối đa `1.745` trên thang chuẩn hóa, ảnh hưởng `755` dòng `year_built` và `882` dòng `floor_count`) **ngay cả khi không có cột nào bị rỗng**!
2. **Đổi thứ tự phá hòa (tie-breaking) theo memory stride ở `KNNImputer`:** Cấp phát bộ đệm trung gian C-contiguous `np.full` làm đổi stride từ `(8, 11592)` (F-order) sang `(152, 8)` (C-order), làm lệch `argpartition` giữa 7 tòa nhà `Parking` đồng khoảng cách (`square_feet = 387,638`, `d = 1.4954116129`) trên 5 dòng (`building_id`: `982, 1063, 1108, 1125, 1205`).
- **Cách khắc phục (`src/data.py` L330–352):** Lọc `active_cols = [c for c in ("log_sqft", "year_built", "floor_count") if num_df[c].notna().any()]` **trước** `StandardScaler` và imputer, giữ mặc định `keep_empty_features=False`, ghép trực tiếp `np.hstack([scaled_active, use_dummies.to_numpy()])`. Giải pháp này vừa chống dịch cột trên tập con all-NaN vừa khôi phục **parity khớp từng bit (`0` sai khác)** với `task_A/src/data.py` trên cả `4 strategies × 2 flag modes = 8/8` tổ hợp (được xác minh độc lập bởi `qa-verifier` với `28` test trong `tests/test_data.py`).
- **Các bảo vệ tương thích bổ sung (0 thay đổi giá trị trên dữ liệu thật):** chuẩn hóa timestamp về tz-naive `datetime64[ns]`, ép `float64` trước nội suy, bảo vệ DataFrame rỗng / `air_temperature` all-NaN trong `estimate_site_offsets`, tham số tùy chọn keyword-only `flag_cols`, và vẽ `plot_temperature_alignment` qua `FigureCanvasAgg` headless. *(Ghi chú nhỏ: `qa-verifier` đánh dấu 1 lỗi `LOW` ở docstring `src/data.py:9` còn dòng chữ cũ `keep_empty_features=True`, giữ nguyên tạm thời trong Wave 1 để bảo toàn `code_fingerprint` cache.)*

---

## Các phương án đã thử

Vì `BasicFeatures` trong `src/common.py` chỉ dùng **7 cột** (`building_id`, `primary_use_code`, `square_feet`, `air_temperature`, `dew_temperature`, `hour`, `dayofweek`) — bỏ qua `year_built`, `floor_count`, 5 cột thời tiết còn lại và các cờ `*_missing` — để đo đúng tác động của Task A mà **không sửa `src/common.py`**, `scripts/task_A.py` định nghĩa lớp `AFeatures(BasicFeatures)`:
- **`A00` (14 cột):** 7 cột của `BasicFeatures` + `year_built`, `floor_count`, `cloud_coverage`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_direction`, `wind_speed`.
- **`A09` (18 cột):** 14 cột trên + 4 cờ nhị phân `int8` (`cloud_coverage_missing`, `precip_depth_1_hr_missing`, `sea_level_pressure_missing`, `wind_direction_missing`).
- **Mô hình cố định:** `BasicModel` (`LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=63, random_state=42)`). Trong bản tái lập tích hợp ARM64, dùng wrapper mỏng `_ThreadCappedBasicModel(..., n_jobs=6)` (do `lightgbm 4.7.0` mặc định chiếm đủ 10 core vật lý gồm cả 2 E-core khi `n_jobs=None`, bỏ qua `OMP_NUM_THREADS=6`) mà **không sửa `src/common.py`**.

Các cấu hình ablation (thay đổi từng yếu tố một so với `A00`, sau đó ghép dần):
1. **`A00` (Baseline):** Dữ liệu thô (`load_raw("train")` + `build_base`) + `AFeatures` (14 cột).
2. **`A01` (Timezone alignment only):** Dịch `timestamp_local = timestamp_utc + offset` (`offset = ((14 - peak_utc + 12) % 24) - 12`), không nội suy, không cờ thiếu. *(Lưu ý kiểm toán code `#5`: `EXPERIMENTS["A01"]` đặt `build_grid=True` cùng `align_tz=True`.)*
3. **`A02` (Full hourly grid + interpolation only):** Dựng lưới đủ `26,304` giờ/site (`2016–2018`), nội suy tuyến tính `linear` (`limit_direction="both"`) theo từng site; **nội suy vòng tròn** cho `wind_direction` (`_interpolate_circular_degrees`: chuyển độ → radian `float64`, nội suy độc lập `sin θ` và `cos θ`, khôi phục `rad2deg(atan2(sin, cos)) % 360.0`, xử lý điểm đối cực `|sin|<1e-9 & |cos|<1e-9` bằng `.ffill().bfill()`, giữ nguyên giá trị đo thật qua `series.where(series.notna(), deg)` kể cả `360.0` và `0.0`); giữ nguyên `NaN` cho 6 cặp `(site_id, col)` thiếu 100%.
4. **`A03` (`*_missing` flags only, chưa nội suy):** Bổ sung 4 cờ `int8` cho cột thiếu `>= 5%` trên dữ liệu chưa nội suy *(lưu ý kiểm toán code `#5`: `EXPERIMENTS["A03"]` cũng đặt `build_grid=True`, giúp `wind_direction` tăng từ `4.47%` lên `5.34%` và tránh sinh `NaN` trong cờ sau left-join)*.
5. **Điền thiếu metadata tòa nhà (`prepare_building`, chỉ dùng `building_metadata.csv`, zero target leakage):**
   - `keep_nan` (`A00`): giữ nguyên `NaN` cho LightGBM tự rẽ nhánh.
   - `unknown_group` (`A04`): giữ nguyên cột số gốc, thêm `year_built_group` (`0..6`, `0 = không rõ`) và `floor_count_group` (`0..4`, `0 = không rõ`) kiểu `int8`.
   - `knn` (`A05`): `StandardScaler` trên `active_cols` thuộc `[log1p(square_feet), year_built, floor_count]` ghép one-hot `primary_use` (16 lớp cố định `C.PRIMARY_USES`, loại `site_id`), điền bằng `KNNImputer(n_neighbors=5, weights="distance")`, nghịch chuẩn hóa, làm tròn `rint` và kẹp miền quan sát (`[1900, 2017]`, `[1, 26]`).
   - `iterative` (`A06`): cùng ma trận đặc trưng, điền bằng `IterativeImputer(max_iter=20, random_state=42)` (MICE với `BayesianRidge` điều chuẩn L2), làm tròn `rint`, kẹp miền và giữ nguyên giá trị đo thật.
6. **Các tổ hợp ghép:**
   - **`A07`:** Căn múi giờ + lưới giờ đầy đủ + nội suy (chưa có cờ `*_missing`).
   - **`A08`:** `A07` + 4 cờ `*_missing` (kiểm chứng giả thuyết tương tác cờ thiếu *sau* nội suy).
   - **`A09`:** `A08` + `prepare_building(strategy="iterative")` (cấu hình mặc định đề xuất).

---

## Kết quả (bảng ablation)

> **Lưu ý tách bạch dữ liệu:** Dưới đây trình bày **riêng biệt** (1) bảng ablation **lịch sử** đầy đủ `A00–A09` (Windows `x86_64`), (2) bảng **tái lập tích hợp full 20.2M dòng** (`A00`, `A09` — macOS ARM64), và (3) kiểm tra cô lập hồ sơ **`smoke`** (32 tòa nhà). `A01–A08` không cần chạy lại trên hồ sơ full vì `src/data.py` đã được chứng minh **bit-exact parity (`0` diff)** với `task_A/src/data.py`.

### 1. Bảng ablation lịch sử đầy đủ `A00–A09` *(Historical — `results/historical/ablation_A_historical.csv`, tổng `131.72` phút)*

| `exp_id` | Mô tả (`description`) | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `decision` | `sig_0005` | `runtime_min` |
|---|---|---:|---:|---:|---|:---:|---:|
| `A00` | Baseline: raw data + AFeatures + BasicModel | 1.011991 | 1.058076 | 0.000000 | baseline | False | 14.00 |
| `A01` | Weather: timezone alignment only (offset = 14 - peak_utc) | 1.009999 | 1.056147 | -0.001992 | reject | True | 12.92 |
| `A02` | Weather: full hourly grid + per-site interpolation only (no tz align) | 1.008969 | 1.055488 | -0.003022 | accept | True | 13.60 |
| `A03` | Weather: add `*_missing` flags (>=5% missing) only (no tz align, no interp) | 1.011991 | 1.058076 | 0.000000 | reject | False | 13.47 |
| `A04` | Building: year_built/floor_count unknown_group categories only | 1.011966 | 1.058326 | -0.000025 | accept | False | 13.01 |
| `A05` | Building: year_built/floor_count KNNImputer only | 1.012162 | 1.059097 | +0.000171 | reject | False | 13.06 |
| `A06` | Building: year_built/floor_count IterativeImputer (MICE) only | 1.011752 | 1.057952 | -0.000239 | accept | False | 13.31 |
| `A07` | Combined: timezone align + hourly grid + interpolation (no missing flags) | 1.007126 | 1.052798 | -0.004865 | accept | True | 12.71 |
| `A08` | Combined: timezone align + hourly grid + interpolation + `*_missing` flags | 1.006845 | 1.052784 | -0.005146 | accept | True | 12.36 |
| **`A09`** | **Final combo: A08 weather + building IterativeImputer (MICE)** | **1.006458** | **1.052719** | **-0.005533** | **accept** | **True** | **13.28** |

#### Chi tiết RMSLE lịch sử theo từng meter (`M0–M3`) *(nguồn: `results/historical/task_A_historical.md`; lưu ý bản gốc không đính kèm JSON chi tiết cho `A01–A08`)*

| `exp_id` | Meter 0 (Điện) | Meter 1 (Nước lạnh) | Meter 2 (Hơi nước) | Meter 3 (Nước nóng) | `meters_not_worse` |
|---|---:|---:|---:|---:|---:|
| `A00` | 0.738160 | 1.222274 | 1.364235 | 1.454837 | — |
| `A01` | 0.738485 | 1.222967 | 1.355410 | 1.447273 | 2/4 |
| `A02` | 0.736117 | 1.218205 | 1.359215 | 1.452789 | 4/4 |
| `A03` | 0.738160 | 1.222274 | 1.364235 | 1.454837 | 4/4 *(hòa `A00`)* |
| `A04` | 0.737979 | 1.222669 | 1.364087 | 1.454609 | 3/4 |
| `A05` | 0.738581 | 1.222420 | 1.364438 | 1.453903 | 1/4 |
| `A06` | 0.737778 | 1.221920 | 1.364849 | 1.453763 | 3/4 |
| `A07` | 0.736238 | 1.218659 | 1.351989 | 1.445291 | 4/4 |
| `A08` | 0.736588 | 1.217327 | 1.351261 | 1.445735 | 4/4 |
| **`A09`** | **0.735594** | **1.217222** | **1.351878** | **1.445240** | **4/4** |

### 2. Bảng tái lập tích hợp Full 20.2M CV *(Reproduced — `results/ablation_A.csv` & `results/ablation_A_details.csv`, Apple M1 Pro ARM64, `n_jobs=6`)*

| `exp_id` | Mô tả (`description`) | `n_features` | `rmsle` *(pooled OOF)* | `rmsle_all_rows` | `delta_vs_base` | `Δ` *(Repro − Hist)* | `meters_not_worse` | `significant_0005` | `decision` | `runtime_min` | `peak_ram_gib` |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|---:|---:|
| `A00` | Baseline: raw data + AFeatures + BasicModel | 14 | 1.011990 | 1.058077 | 0.000000 | -0.000001 | 4/4 | False | baseline | 4.834 | 3.3634 |
| **`A09`** | **Final combo: A08 weather + building IterativeImputer (MICE)** | **18** | **1.006462** | **1.052721** | **-0.005528** | **+0.000004** | **4/4** | **True** | **accept** | **5.161** | **3.3634** |

*(Số dòng cố định cho cả 2 thí nghiệm: `20,216,100` tổng, `19,867,540` trong `eval_mask`, `348,560` bị loại khỏi `eval_mask`. Manifest: `artifacts/manifests/A00_full.json` (`290.044s`) và `artifacts/manifests/A09_full.json` (`309.683s`).)*

#### Chi tiết tái lập theo Meter (`M0–M3`) và đối chiếu lịch sử

| `exp_id` | `M0` Repro *(Δ vs Hist)* | `M1` Repro *(Δ vs Hist)* | `M2` Repro *(Δ vs Hist)* | `M3` Repro *(Δ vs Hist)* |
|---|---:|---:|---:|---:|
| `A00` | 0.738156 *(-4e-6)* | 1.222273 *(-1e-6)* | 1.364239 *(+4e-6)* | 1.454837 *(0)* |
| **`A09`** | **0.735591** *(-3e-6)* | **1.217244** *(+2.2e-5)* | **1.351877** *(-1e-6)* | **1.445240** *(0)* |
| `Δ (A09 − A00)` | **-0.002565** | **-0.005029** | **-0.012362** | **-0.009597** |

#### Chi tiết tái lập theo Fold (`F0–F3`, pooled trên 4 meter)

| `exp_id` | Fold 0 `{1,5,9}` | Fold 1 `{2,6,10}` | Fold 2 `{3,7,11}` | Fold 3 `{4,8,12}` | Pooled OOF RMSLE |
|---|---:|---:|---:|---:|---:|
| `A00` | 0.949645 | 1.061580 | 1.019367 | 1.015937 | 1.011990 |
| **`A09`** | **0.940762** | **1.056997** | **1.016683** | **1.009761** | **1.006462** |
| `Δ (A09 − A00)` | **-0.008883** | **-0.004583** | **-0.002684** | **-0.006176** | **-0.005528** |

- **Giải thích sai lệch vi mô `1e-6 .. 2.2e-5`:** `src/data.py` cho đầu ra **bit-exact (`0` diff)** so với `task_A/src/data.py`. Chênh lệch cực nhỏ (`-1e-6` ở `A00`, `+4e-6` ở `A09`, lớn nhất `+2.2e-5` tại `A09 M1`: `1.217244` vs `1.217222`) hoàn toàn xuất phát từ thứ tự cộng dấu phẩy động (floating-point reduction order) khi dựng histogram song song của `lightgbm==4.7.0` trên macOS `arm64` (`libomp 23.1.7`, `n_jobs=6`) so với bản Windows `x86_64` lịch sử — nhỏ hơn rất nhiều so với ngưỡng ý nghĩa `0.0005` (`5e-4`).
- **Tài nguyên & tốc độ:** Thời gian chạy giảm từ `14.00 / 13.28` phút (tổng `27.28` phút) xuống còn **`4.834 / 5.161` phút** (tổng `9.995` phút, nhanh hơn **`~2.7×`**) nhờ cache Parquet theo meter, chỉ `transform(va)` 1 lần trong `src/evaluation.py:run_cv_extended`, và chạy trên 6 P-core. Đỉnh RAM **`3.3634 GiB`** (`~3.36 GiB`), thấp hơn rất xa ngưỡng mềm `6.5 GiB` (và không gây swap thrashing).

### 3. Kiểm tra cô lập hồ sơ `smoke` *(KHÔNG so trực tiếp với full — `32` tòa, `608,203` dòng, `n_estimators=30`, `threads=2`)*

| Profile | `exp_id` | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `decision` | `runtime_min` | `peak_ram_gib` |
|---|---|---:|---:|---:|---|---:|---:|
| `smoke` | `A00` | 1.172084 | 1.292301 | 0.000000 | baseline | 0.082 | 0.6579 |
| `smoke` | `A09` | 1.162055 | 1.282428 | -0.010029 | accept | 0.082 | 0.7982 |

*(Ghi riêng tại `results/ablation_A_smoke*.csv`, không bao giờ ghi đè bảng full.)*

![Biểu đồ tổng hợp kết quả ablation lịch sử A00–A09 và cải thiện theo từng meter](figures/A_ablation_results.png)
*Hình A6 (`A_ablation_results.png`, `2320×856`, 150 DPI — Phạm vi: **Historical 10-run `A00–A09`** trên full `20.2M` dòng): Tổng hợp RMSLE và mức cải thiện theo meter; bản tái lập tích hợp đã xác nhận `A00` (`1.011990`) và `A09` (`1.006462`) khớp trong biên `4e-6`.*

---

## Phương án chọn và lý do

Chốt tổ hợp **`A09`** làm cấu hình mặc định của `src/data.py` (`prepare_weather(weather)` và `prepare_building(building)`). Trên bản tái lập tích hợp full `20.2M` dòng, `A09` giảm `rmsle` từ **`1.011990` xuống `1.006462` (`-0.005528`, `significant_0005 = True`)**, giảm `rmsle_all_rows` từ **`1.058077` xuống `1.052721` (`-0.005356`)**, và cải thiện **cả 4/4 meter** lẫn **cả 4/4 fold** (mạnh nhất trên tải nhiệt: hơi nước `M2 -0.012362`, nước nóng `M3 -0.009597`):

1. **Cộng hưởng giữa căn múi giờ và nội suy trên lưới giờ đủ (`A01`, `A02` → `A07`):**
   - Riêng nội suy (`A02`) đóng góp lớn nhất (`-0.003022`, `4/4` meter cải thiện) nhờ lấp `3,848` giờ khuyết và các đoạn đứt cảm biến.
   - Riêng căn múi giờ (`A01`) giảm mạnh tải sưởi (`M2 -0.008825`, `M3 -0.007564`) nhưng tăng nhẹ `M0` (`+0.000325`) và `M1` (`+0.000693`) nên bị `reject` đơn lẻ (`2/4` meter tốt). Khi ghép cùng nội suy (`A07`), hiệu ứng cộng hưởng đẩy `rmsle` xuống **`1.007126` (`-0.004865`, `4/4` meter tốt)**, đồng thời tạo chuỗi thời gian liên tục, đúng pha cho đặc trưng trượt 24h/72h ở Task C.
   - Nội suy vòng tròn `(sin θ, cos θ)` tránh bước nhảy góc giả `350° → 180° → 10°` của `wind_direction`; giữ `NaN` tuyệt đối cho 6 cặp `(site_id, col)` thiếu 100% để không tạo dữ liệu giả xuyên site.
2. **Tác dụng thực chứng của 4 cờ `*_missing` *sau* nội suy (`A03` vs `A08` & `DEC-020`):**
   - Trước nội suy (`A03`), 4 cờ `*_missing` cho **`delta = 0.000000`** (trùng khít `A00` cả 4 meter) vì LightGBM đã có nhánh mặc định cho `NaN`.
   - Sau nội suy (`A08` vs `A07`), ô `NaN` đã bị lấp nên 4 cờ giúp cây phân biệt dữ liệu đo thật với dữ liệu nội suy qua khoảng khuyết dài (như `741h` `cloud_coverage` ở Site 1 hay các đoạn khô bị nội suy khác `0` của `precip_depth_1_hr` ở Sites 7/11/15), giảm thêm **`-0.000281`** (`1.007126 → 1.006845`, nổi bật `M1 -0.001332` và `M2 -0.000728`).
3. **`IterativeImputer` / MICE vượt trội so với `KNN` và `unknown_group` (`A04/A05/A06` → `A09`):**
   - `KNNImputer` (`A05`) làm **xấu** kết quả (`+0.000171`, `1/4` meter tốt) vì `year_built` tương quan rất yếu với `square_feet` (`r = 0.0766`), gây nhiễu cục bộ theo 5 hàng xóm gần nhất.
   - `unknown_group` (`A04`) chỉ giảm không đáng kể (`-0.000025`, `significant_0005 = False`).
   - `IterativeImputer` (`BayesianRidge` có điều chuẩn L2) tận dụng tốt `r = 0.5665` cho `floor_count` đồng thời co `year_built` êm về trung bình nhóm `primary_use`. Khi ghép vào `A08` thành **`A09`**, `rmsle` giảm thêm **`-0.000387`** (lịch sử `1.006845 → 1.006458`), đạt mức thấp nhất trên cả `rmsle` và `rmsle_all_rows`.

---

## Khác gì so với báo cáo khóa trước

| Khía cạnh | Báo cáo khóa trước | Thiết kế tích hợp của Task A |
|---|---|---|
| Phạm vi meter | Chỉ xử lý điện (`meter 0`) | Tối ưu và kiểm chứng đồng thời trên **cả 4 loại meter** (`0, 1, 2, 3`), chứng minh lợi ích lớn nhất nằm ở hơi nước (`-0.012362`) và nước nóng (`-0.009597`) |
| Căn chỉnh múi giờ | Không căn chỉnh tự động từ dữ liệu | Ước lượng `offset = 14 - peak_utc` thuần dữ liệu cho 16 site, kiểm chứng bất biến 16/16 giữa `2016`, `2017–2018` và `2016–2018`, kèm phân tích độ nhạy `PEAK=14` vs `15` |
| Lưới giờ, biên & nội suy | Không dựng lưới đủ 2016–2018; chưa xử lý góc gió và cờ thiếu | Lưới đủ `26,304h/site`, nội suy vòng tròn `(sin, cos)` cho `wind_direction`, giữ `NaN` 6 cặp thiếu 100%, 4 cờ `*_missing` trước nội suy, kiểm toán tường minh 85 site-hour dịch biên & giả định `transductive` |
| Xử lý thiếu `year_built` / `floor_count` | Điền `floor_count` theo bậc thủ công | So sánh có kiểm soát 4 chiến lược (`keep_nan`, `unknown_group`, `KNN`, `MICE`) và chốt **`IterativeImputer` (`BayesianRidge`)** kèm lọc `active_cols` né lỗi `sklearn 1.5.2` |
| Giao thức đánh giá & độ lặp lại | Chia thời gian cố định `T1–9 / T10–12` | Ablation từng yếu tố trên **4-fold CV theo tháng** đủ `20.2M` dòng, tái lập chéo nền tảng khớp `<= 4e-6`, `28` unit test (`tests/test_data.py`), manifest & cache có SHA-256 fingerprint |

---

## Hạn chế, việc chưa làm

1. **Giả định `transductive` trên thời tiết (`DEC-017`):** Nội suy hai chiều `limit_direction="both"` bắc cầu qua biên `2016-12-31 ↔ 2017-01-01` (ảnh hưởng 9 site, đặc biệt Site 5 trên cả 5 cột) và kéo `79` dòng từ `weather_test.csv` vào tối `2016-12-31`. Dù hợp lệ cho biến ngoại sinh Kaggle và không rò rỉ target, quy trình này **không áp dụng trực tiếp** cho dự báo thời gian thực (online causal) khi chưa có thời tiết tương lai.
2. **Độ lệch cố định 1–2 giờ & chưa xử lý giờ mùa hè (DST):** Một số site có đỉnh nhiệt mùa `DJF` vs `JJA` lệch `-2h..+1h` và quán tính nhiệt đỉnh ~15–16h, nhưng `offset` hiện cố định quanh năm (không chuyển DST).
3. **Nội suy tuyến tính trên khoảng khuyết rất dài:** Các đoạn mất cảm biến hàng trăm giờ (`cloud_coverage` Site 1: `741h`; `precip_depth_1_hr` Site 4: `466h`; `sea_level_pressure` Site 15: `277h`; `air_temperature` Sites 7/11: `202h`) và `85` giờ đuôi `2018-12-31` bị nối thẳng/forward-fill nên mất chu kỳ ngày–đêm (một phần được bù bởi cờ `*_missing`).
4. **Cơ chế mưa-rỗng (`DEC-020`) và mưa vết (`-1`):** `precip_depth_1_hr` chưa tách riêng cờ mưa vết (`18,051` dòng `-1`) và vẫn nội suy tuyến tính qua giờ khô (`NaN`) trên Sites 7, 11, 15 (nơi có `0` giá trị `0.0`).
5. **Chưa chạy ablation cờ thiếu metadata tòa nhà trong Task A:** `prepare_building(add_missing_flags=False)` được giữ mặc định để bảo toàn parity `A09`; việc thêm `year_built_missing` / `floor_count_missing` được chuyển sang kiểm chứng trong Task C (`C01`, theo `DEC-014`).
6. **Không chạy lại `A01–A08` trên ARM64 & thiếu `RAW00` lịch sử:** Bản tái lập full tập trung vào hai mốc biên `A00` và `A09`; các điểm trung gian `A01–A08` tham chiếu bảng lịch sử (và `task_A` gốc không kèm JSON per-meter). Mốc `raw + BasicFeatures` (`RAW00`) chưa có trong bản giao lịch sử.
7. **Không thể suy luận ngày lễ theo quốc gia từ dữ liệu (`DEC-019`):** Thiếu nhãn địa lý chính thức khiến Task A không cung cấp ánh xạ `site_id → country`.

---

## Đề xuất thay đổi hợp đồng

*(Tuân thủ `DEC-003`: giữ nguyên **100% verbatim** `src/config.py` và `src/common.py`; mọi mở rộng được khóa trong `DECISIONS.md`.)*

1. **Bổ sung `scikit-learn` vào danh sách thư viện bắt buộc (`DEC-015`):** `PROJECT_CONTRACT.md` L59 chỉ liệt kê `numpy pandas lightgbm catboost optuna matplotlib`, nhưng `src/data.py` import `scikit-learn` ngay ở top-level (`StandardScaler`, `KNNImputer`, `IterativeImputer`). Đã ghi nhận và khóa trong `requirements.txt` + `requirements-lock.txt` (`scikit-learn==1.5.2`).
2. **Bắt buộc Task C nhận đủ 18 cột của `A09` (`DEC-014`, `DEC-020`):** Vì `BasicFeatures` chỉ đọc 7 cột, `FeatureBuilder` của Task C cần giữ toàn bộ 7 cột thời tiết chuẩn hóa, **đủ 4 cờ `*_missing`** (đặc biệt `precip_depth_1_hr_missing` cho Sites 7/11/15), và `year_built`/`floor_count` đã điền MICE; không cộng trực tiếp `delta` giữa Task A (`AFeatures`) và Task B (`BasicFeatures`).
3. **Giữ `PEAK_LOCAL_HOUR = 14` mặc định (`DEC-012`):** Chỉ thử `PEAK_LOCAL_HOUR = 15` như một ablation tùy chọn tách biệt ở giai đoạn tích hợp nếu cần, không thay đổi âm thầm vì sẽ đẩy Sites `0, 1, 4, 5, 8, 12` lệch ngược chiều.
4. **Cảnh báo gọi `prepare_weather` trên tập gộp:** Hợp đồng nên ghi rõ **luôn truyền `concat(weather_train, weather_test)`** vào `prepare_weather` (không gọi riêng trên `weather_train`, tránh mất `79` giờ tối `2016-12-31` và forward-fill toàn bộ 2017–2018).
5. **Dọn docstring `src/data.py:9` (`LOW`):** Ở đợt bảo trì kế tiếp (khi không ảnh hưởng cache checkpoint), cập nhật chú thích đầu tệp thay `keep_empty_features=True` bằng `active_cols filtering` để khớp đúng mã nguồn L330–352.
