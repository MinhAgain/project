# Task B: Làm sạch dị thường (Anomaly Cleaning)

> **Dữ liệu đầu vào:** Toàn bộ tập train thật Kaggle `ashrae-energy-prediction` (20.216.100 dòng, 4 loại meter, 1.449 tòa nhà trên 16 site), ghép chuẩn qua pipeline Task A: `build_base(df, prepare_building(building), prepare_weather(weather))`.
> **Giao thức đánh giá:** 4-fold CV theo tháng (`src/common.py: run_cv`), `BasicFeatures` + `BasicModel`. **Chỉ tập train của từng fold được làm sạch; validation giữ nguyên 100%.** Độ đo chính là `rmsle` trên mặt nạ cố định `eval_mask`. Chênh lệch `< 0.0005` coi là không đáng kể.

---

## Vấn đề (kèm số liệu EDA)

Phân tích khám phá (EDA) trên toàn bộ 20.216.100 dòng của tập train đã ghép cho thấy dữ liệu tiêu thụ năng lượng chứa nhiều dạng dị thường khác biệt rõ rệt giữa 4 loại meter:

### 1. Tỷ lệ số 0 và tính mùa vụ khác biệt mạnh theo từng meter

| Meter | Số dòng | Số tòa | Số site | Tỷ lệ `== 0` chung | Tháng thấp nhất | Tháng cao nhất | Giá trị cực đại (`max`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 (Điện) | 12.060.910 | 1.413 | 16 | 4,40% | T11 (0,83%) | T2 (9,42% *(lỗi S0)*) | 79.769 |
| 1 (Nước lạnh) | 4.182.440 | 498 | 10 | 15,70% | T8 (5,93%) | T1 (27,87% *(mùa đông)*) | 880.374 |
| 2 (Hơi nước) | 2.708.713 | 324 | 6 | 12,81% | T12 (4,54%) | T7 (20,90% *(mùa hè)*) | 21.904.700 |
| 3 (Nước nóng) | 1.264.037 | 145 | 7 | 26,93% | T1 (10,61%) | T8 (39,29% *(mùa hè)*) | 160.187 |

- Sau khi trừ đoạn lỗi Site 0 đầu năm, tỷ lệ số 0 ở **điện (`meter 0`)** các tháng T6–T12 chỉ còn `0,83%–2,80%`.
- Ngược lại, **nước lạnh (`meter 1`)** có tỷ lệ số 0 rất cao vào mùa đông (Site 10: `62,6%`, Site 11: `67,2%`, Site 6: `34,1%`, Site 13: `31,3%`), còn **hơi nước (`meter 2`)** và **nước nóng (`meter 3`)** đạt đỉnh số 0 vào mùa hè (Site 1/2/10 M3 ~`37%`). Đây là hành vi **tắt hệ thống điều hòa/sưởi theo mùa hợp lệ**, không được xóa bừa.

![Tính mùa vụ của số 0 theo tháng và theo Site × Meter](figures/B_eda_zero_seasonality.png)

### 2. Đoạn lỗi điện Site 0 trước `2016-05-21`
- Tập con `(site_id == 0) & (meter == 0) & (timestamp < "2016-05-21")` gồm **348.560 dòng** (`1,724%` toàn train, `2,890%` của `meter 0`, 105 tòa nhà).
- Tỷ lệ `meter_reading == 0` trước `2016-05-21` lên tới **98,86%**, nhưng từ `2016-05-21` trở đi giảm đột ngột xuống chỉ **0,33%** (`1,14%` dòng khác 0 trước 21/5 chủ yếu là ngày chạy thử đồng hồ đầu tháng 5).
- Kiểm tra chéo trên Site 0 `meter 1` (nước lạnh, 24 tòa): khuyết hẳn tháng 1–2, từ `2016-02-29` hoạt động bình thường (`== 0` trước 21/5 là `12,19%`, từ 21/5 là `8,27%`), nên đoạn lỗi trước `2016-05-21` chỉ đặc thù cho `meter 0`.

### 3. Chuỗi giá trị đứng yên (flatline — ngắt tại mọi khoảng khuyết `dt != 1h`)
- **Chuỗi hằng số dương (`val > 0` không đổi):** Phát hiện quan trọng ở **Site 8 `meter 0`** — tới **91,86%** số dòng rơi vào chuỗi dương đứng yên đúng **24 giờ** (do kiểu đồng hồ cập nhật theo bước ngày), nên ngưỡng `24h` không được áp dụng cho điện. Ở mức `≥ 48h` toàn `meter 0` còn `1,88%`, `≥ 72h` còn `1,36%`, `≥ 168h` còn `1,01%` (Site 5 có tòa treo hằng số `8.783h` cả năm, Site 1 treo `7.295h`). Ở M1–M3, `pos ≥ 72h` lần lượt là `0,65%`, `0,46%`, `2,22%`.
- **Chuỗi số 0 (`val == 0`):** Ở M0, `≥ 168h` chiếm `3,39%` (phần lớn nằm ở lỗi Site 0). Ở M1, M2, M3, chuỗi `0 ≥ 48h` chiếm tới `11,03%`, `5,63%`, `16,83%` — chủ yếu là tắt máy theo mùa hợp lệ.

### 4. Thời điểm nhiều tòa cùng site đồng loạt về 0 (`n_bldg ≥ 5`)
Các đợt mất kết nối máy chủ thu thập dữ liệu toàn site hiện lên rất sắc nét thành **các sọc đỏ thẳng đứng** trên heatmap tòa × ngày:
- **M0 (`zero_frac ≥ 0,8`):** Site 0 (`3.377h` lỗi đầu năm), **Site 9** (`193h` = `23.396` dòng, đúng 2 đợt đầu T7 và giữa T10), Site 14 (`3h`).
- **M1 (`zero_frac ≥ 0,9`):** **Site 9** (`181h` = `17.187` dòng, cùng 2 đợt T7 & T10), Site 14 (`35h`), cùng các đợt ở Site 6/Site 10 (lưu ý Site 6 và Site 10 có cả giai đoạn tắt điều hòa mùa đông kéo dài nhiều tuần cần tách biệt bằng giới hạn độ dài đợt).
- **M2 (`zero_frac ≥ 0,8`):** **Site 9** (`183h` = `16.252` dòng), **Site 15** (`58h` = `3.487` dòng, sọc đỏ thẳng đứng đầu tháng 6), Site 14 (`49h`).
- **M3 (`zero_frac ≥ 0,9`):** Site 14 (`35h` = `1.966` dòng), Site 1 (`147h`).

### 5. Giá trị đột biến (outliers / spikes)
- Nổi bật nhất là M2 `building_id 1099` (Site 13) có `max = 21.904.700` (trung vị chỉ `7.008`, vọt lên mức `7–13 triệu` liên tục suốt T3–T6 = `3.067` giờ); M1 `building_id 778` (Site 6) vọt lên `880.374` suốt T9; M0 `building_id 993/904/954` (Site 9) vọt gấp `44–53× p99`; M3 `building_id 1021` (`160.187`) và `119` (`46,7× p99`).

![Heatmap EDA Meter 0](figures/B_eda_heatmap_meter0.png)

*(Chi tiết heatmap EDA riêng từng meter còn lại: `figures/B_eda_heatmap_meter1.png`, `figures/B_eda_heatmap_meter2.png`, `figures/B_eda_heatmap_meter3.png`.)*

---

## Các phương án đã thử

Trong `src/cleaning.py`, hàm `make_clean_mask(train_df) -> np.ndarray` (bool, `True = giữ`, bảo toàn độ dài/thứ tự, không sửa giá trị) được cài đặt **vector hóa hoàn toàn** (chạy `0,1–15s/fold` trên 15 triệu dòng, qua 5/5 unit test dữ liệu giả), cho phép bật/tắt độc lập 4 quy tắc với ngưỡng riêng theo meter (tối đa 2 mức/quy tắc, bám sát EDA):

1. **Quy tắc 1 — Đoạn lỗi điện Site 0 (`B01`):** Loại `(site_id == 0) & (meter == 0) & (timestamp < "2016-05-21")`.
2. **Quy tắc 2 — Chuỗi giá trị đứng yên (ngắt tại mọi khoảng khuyết `dt != 1h`, kể cả khuyết tháng giữa các fold CV):**
   - `B02a` *(strict)*: loại hằng số dương `val > 0` kéo dài `≥ 72h` trên mọi meter (bảo vệ bước ngày `24h` của Site 8) và chuỗi `0` liên tiếp `≥ 168h` **chỉ trên M0** (bảo vệ 100% số 0 mùa vụ M1–M3).
   - `B02b` *(pos-only 168h — bảo thủ hơn sau kết quả `B02a`)*: chỉ loại hằng số dương treo `≥ 168h` (≥ 7 ngày), **không loại bất kỳ số 0 nào**.
3. **Quy tắc 3 — Nhiều tòa cùng site về 0 đồng loạt (`n_bldg ≥ 5`, chỉ loại dòng `== 0` tại site-giờ bị gắn cờ):**
   - Để phân biệt **sự cố mất dữ liệu toàn site đột ngột** với **tắt HVAC dài ngày theo mùa** ở M1–M3, ta tính độ dài liên tiếp theo giờ (ngắt ở `dt != 1h`) của mỗi đợt đồng loạt về 0 và chỉ giữ cờ outage ở M1–M3 khi đợt đó ngắn (`≤ max_duration_hours`).
   - `B03a` *(strict)*: `zero_frac ≥ {M0: 0.80, M1: 0.90, M2: 0.85, M3: 0.90}`, `max_duration_hours = {M0: không giới hạn, M1–M3: 168h (7 ngày)}`.
   - `B03b` *(tight)*: `zero_frac ≥ {M0: 0.80, M1: 0.95, M2: 0.90, M3: 0.95}`, `max_duration_hours = {M0: không giới hạn, M1–M3: 120h (5 ngày)}`.
4. **Quy tắc 4 — Hampel filter theo thời gian thực trên `log1p(meter_reading)`:**
   - Lập lưới thời gian 2D chuẩn `1h/ô` theo từng tòa (mọi giờ/tháng khuyết giữa các fold là `NaN`, bảo đảm cửa sổ `169h = 7 ngày` tính đúng theo **thời gian thực**, không theo số dòng), kết hợp sàn `sigma_floor` theo meter và `protect_seasonal_zeros=True` cho M1–M3.
   - `B04a` *(strict)*: `k = {M0: 8, M1–M3: 10}`, `sigma_floor = {0: 0.25, 1: 0.50, 2: 0.50, 3: 0.60}`.
   - `B04b` *(extreme upper — cực chặt sau kết quả `B04a`)*: chỉ cắt gai dương đột biến (`upper_only=True`), `k = {M0: 12, M1–M3: 15}`, `sigma_floor = {0: 0.35, 1: 0.60, 2: 0.60, 3: 0.70}`.
5. **Tổ hợp ghép (`B05`):** Ghép 2 quy tắc được nhận (`B01 + B03a`).

---

## Kết quả (bảng ablation)

Toàn bộ kết quả chạy thật trên đủ 20.216.100 dòng (khớp 100% với `results/ablation_B.csv`):

| `exp_id` | Mô tả (`description`) | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `decision` | `runtime_min` |
|---|---|---:|---:|---:|---|---:|
| `B00` | Baseline: Task A prepared data + BasicFeatures + BasicModel (no cleaning) | 1.017312 | 1.067770 | 0.000000 | baseline | 7.56 |
| `B01` | Rule 1 only: Site 0 meter 0 error window (< 2016-05-21) | 0.951666 | 1.167404 | -0.065646 | accept | 8.01 |
| `B02a` | Rule 2 (strict): flatline pos>=72h all meters, zero>=168h M0 only | 0.987974 | 1.174340 | -0.029338 | reject | 7.95 |
| `B02b` | Rule 2 (pos-only 168h): flatline pos>=168h all meters, no zero removal | 1.022974 | 1.072944 | +0.005662 | reject | 9.49 |
| `B03a` | Rule 3 (strict): site simultaneous zeros M0>=0.8, M1-3>=0.85-0.9 (<=168h) | 0.947184 | 1.164176 | -0.070128 | accept | 8.37 |
| `B03b` | Rule 3 (tight): site simultaneous zeros M0>=0.8, M1-3>=0.9-0.95 (<=120h) | 0.947580 | 1.164492 | -0.069732 | accept | 8.61 |
| `B04a` | Rule 4 (strict): Hampel 7d log1p (k=8 M0, k=10 M1-3, protect seasonal 0) | 1.019837 | 1.069765 | +0.002525 | reject | 8.58 |
| `B04b` | Rule 4 (extreme upper): Hampel 7d log1p upper-only (k=12 M0, k=15 M1-3) | 1.017801 | 1.067892 | +0.000489 | reject | 10.30 |
| **`B05`** | **Combined accepted (B01 + B03a): Site 0 error + site simultaneous zeros (strict)** | **0.947198** | **1.165051** | **-0.070114** | **accept** | **8.44** |

### Chi tiết RMSLE và tỷ lệ dòng bị loại theo từng meter

| `exp_id` | M0 (Điện) | M1 (Nước lạnh) | M2 (Hơi nước) | M3 (Nước nóng) | Meter tốt | Loại chung | Loại M0 / M1 / M2 / M3 (%) |
|---|---:|---:|---:|---:|---:|---:|---|
| `B00` | 0.751874 | 1.222530 | 1.361955 | 1.451950 | — | 0,00% | 0,00 / 0,00 / 0,00 / 0,00 |
| `B01` | 0.588268 | 1.222530 | 1.361955 | 1.451950 | 4/4 | 1,72% | 2,89 / 0,00 / 0,00 / 0,00 |
| `B02a` | 0.679305 | 1.225406 | 1.363327 | 1.454140 | 1/4 | 3,15% | 4,72 / 0,65 / 0,45 / 2,19 |
| `B02b` | 0.763624 | 1.224234 | 1.362695 | 1.451414 | 1/4 | 0,77% | 0,99 / 0,40 / 0,18 / 1,13 |
| `B03a` | 0.584059 | 1.215302 | 1.357736 | 1.450178 | 4/4 | 2,13% | 3,05 / 0,88 / 0,79 / 0,29 |
| `B03b` | 0.584059 | 1.216110 | 1.358385 | 1.450696 | 4/4 | 2,10% | 3,05 / 0,79 / 0,74 / 0,19 |
| `B04a` | 0.753325 | 1.227570 | 1.364446 | 1.453737 | 0/4 | 0,33% | 0,37 / 0,33 / 0,27 / 0,16 |
| `B04b` | 0.752444 | 1.222773 | 1.362417 | 1.452988 | 0/4 | 0,01% | 0,02 / 0,00 / 0,00 / 0,01 |
| **`B05`** | **0.584096** | **1.215302** | **1.357736** | **1.450178** | **4/4** | **2,15%** | **3,09 / 0,88 / 0,79 / 0,29** |

### Bảng tỷ lệ dòng bị loại (%) của phương án chốt `B05` theo meter và site
*(Tính trên toàn bộ 20.216.100 dòng train: tổng bị loại **433.987 dòng = 2,15%**; dấu `—` là site không có loại meter đó.)*

| Site | M0 (Điện) | M1 (Nước lạnh) | M2 (Hơi nước) | M3 (Nước nóng) | Tổng Site (%) | Số dòng bị loại |
|---:|---:|---:|---:|---:|---:|---:|
| **0** | **38,37%** | 0,00% | — | — | **32,37%** | 348.560 |
| **1** | 0,00% | — | — | **1,59%** | 0,30% | 1.676 |
| 2 | 0,00% | 0,00% | — | 0,00% | 0,00% | 0 |
| 3 | 0,00% | — | — | — | 0,00% | 0 |
| 4 | 0,00% | — | — | — | 0,00% | 0 |
| 5 | 0,00% | — | — | — | 0,00% | 0 |
| **6** | 0,00% | **6,89%** | 0,00% | — | **1,69%** | 11.302 |
| **7** | 0,00% | 0,00% | 0,12% | 0,00% | 0,03% | 121 |
| 8 | 0,00% | — | — | — | 0,00% | 0 |
| **9** | **2,19%** | **2,06%** | **2,08%** | — | **2,12%** | 56.763 |
| **10** | 0,00% | **6,71%** | — | 0,02% | **1,29%** | 5.320 |
| 11 | 0,00% | 0,00% | — | 0,00% | 0,00% | 0 |
| 12 | 0,00% | — | — | — | 0,00% | 0 |
| 13 | 0,00% | 0,00% | 0,00% | — | 0,00% | 0 |
| **14** | 0,03% | **0,40%** | **0,45%** | **0,40%** | 0,27% | 6.868 |
| **15** | 0,00% | 0,00% | **0,68%** | 0,00% | 0,19% | 3.377 |
| **Tổng Meter** | **3,09%** *(372.241)* | **0,88%** *(36.741)* | **0,79%** *(21.343)* | **0,29%** *(3.662)* | **2,15%** | **433.987** |

![Tổng hợp ablation Task B và heatmap tỷ lệ loại theo Site × Meter](figures/B_ablation_and_removal.png)

![So sánh Heatmap tòa × ngày trước và sau làm sạch B05](figures/B_before_after_heatmap.png)

---

## Phương án chọn và lý do

Ta chọn **`B05` (`B01 + B03a`: Đoạn lỗi điện Site 0 `< 2016-05-21` + Nhiều tòa cùng site về 0 đồng loạt `SITE_ZERO_STRICT`)** làm mặc định trong `src/cleaning.py: make_clean_mask(train_df)`:

1. **Cải thiện vượt trội và đồng đều trên cả 4/4 meter:** `rmsle` giảm mạnh từ **1,017312 xuống 0,947198 (`-0,070114`)** trong khi chỉ loại **2,15%** dữ liệu train — điện (`M0`) giảm `-0,1678`, nước lạnh (`M1`) giảm `-0,0072`, hơi nước (`M2`) giảm `-0,0042`, nước nóng (`M3`) giảm `-0,0018`. *(Lưu ý: `rmsle_all_rows` tăng từ `1,0678` lên `1,1651` là hoàn toàn hợp lý, vì sau khi loại đoạn lỗi Site 0 khỏi train, mô hình dự đoán tải điện thật cho Site 0 thay vì đoán `0`, làm sai số trên vùng lỗi bị loại khỏi `eval_mask` tăng lên nhưng trên vùng sạch `eval_mask` lại giảm cực mạnh.)*
2. **Tại sao chốt `B05` (`0,947198`) dù `B03a` đạt `0,947184`?**
   - Chênh lệch giữa `B05` và `B03a` chỉ **`0,000014`** (`<< 0,0005` — hoàn toàn không đáng kể), còn M1, M2, M3 trùng khít 100%.
   - `B03a` chỉ loại các dòng `== 0`, nên vẫn để sót `3.989` dòng (`1,14%`) mang giá trị nhiễu khác 0 trong giai đoạn lỗi Site 0 trước `2016-05-21` (ví dụ ngày chạy thử đồng hồ đầu T5). Ghép tường minh `B01 + B03a` dọn sạch 100% đoạn lỗi Site 0, nhất quán hoàn toàn với `eval_mask` và tập test 2017–2018.
   - So với `B03b` (`0,947580`), ngưỡng `B03a` (`<= 168h`) tốt hơn trên cả M1, M2, M3 vì bắt trọn các đợt outage dài 5–7 ngày (trong khi vẫn bảo vệ nguyên vẹn các đợt tắt máy mùa vụ kéo dài nhiều tuần ở Site 10/11/13/15).
3. **Tại sao loại bỏ Quy tắc 2 (`B02a/b`) và Quy tắc 4 (`B04a/b`) — bài học quan trọng về validation giữ nguyên:**
   - **Quy tắc 2 (chuỗi đứng yên):** `B02a` làm xấu M1–M3 và kéo M0 lên `0,6793` (kém `B01` tới `+0,091`); ngay cả khi bỏ hoàn toàn việc xóa số 0 và chỉ cắt hằng số dương treo `≥ 7 ngày` (`B02b`), `rmsle` vẫn xấu đi `+0,005662`. Lý do: một số tòa bị treo cảm biến hằng số hoặc tắt dài ngày **xuyên suốt nhiều tháng (có mặt ở cả train lẫn validation chưa làm sạch)**; khi xóa các đoạn này khỏi train, mô hình mất thông tin về mức nền thực tế của chính tòa đó trên validation.
   - **Quy tắc 4 (Hampel 7d trên `log1p`):** Xấu đi ở cả 4/4 meter dù thử 2 mức (`B04a`: `+0,002525`; `B04b` cực chặt chỉ loại `0,01%` gai dương: `+0,000489`, `0/4` meter tốt). Vì trên validation giữ nguyên, các đỉnh phụ tải thật đột biến đóng góp bình phương sai số rất lớn — cắt đỉnh khỏi train làm cây hồi quy dưới-ước lượng đỉnh trên validation.
   - Ta **báo cáo trung thực đúng số chạy thật và không chỉnh cách chấm điểm**.

---

## Khác gì so với báo cáo khóa trước

| Khía cạnh | Báo cáo khóa trước | Thiết kế của Task B (nhóm ta) |
|---|---|---|
| Phạm vi meter | Chỉ làm sạch trên điện (`meter 0`) | Thiết kế, EDA và ablation đầy đủ trên **cả 4 loại meter** (`0, 1, 2, 3`) với ngưỡng riêng theo từng meter |
| Xử lý số 0 | Bỏ mọi chuỗi `0 ≥ 48h`, xóa mọi số 0 của tòa "luôn hoạt động" | **Không dùng lại** ngưỡng `0 ≥ 48h` hay xóa số 0 theo tòa; bảo vệ số 0 mùa vụ M1–M3 và phát hiện lỗi **đồng loạt cấp site** có giới hạn độ dài đợt (`≤ 168h`) |
| Xử lý đột biến & chuỗi đứng yên | Lọc IQR toàn cục theo từng tòa (dễ xóa nhầm đỉnh mùa vụ) | Cài đặt **Hampel filter theo cửa sổ thời gian thực 7 ngày trên `log1p`** và **chuỗi đứng yên ngắt tại khuyết giờ/tháng**, rồi kiểm chứng định lượng bằng 4-fold CV (validation giữ nguyên) để chỉ giữ lại các quy tắc thực sự cải thiện điểm |
| Hiệu năng & kỹ thuật | Xử lý đơn lẻ một lần | Vector hóa toàn bộ 4 quy tắc (chạy `< 3s/fold` cho `B05` trên 15 triệu dòng), tách bạch hoàn toàn train/val ở từng fold để chống rò rỉ |

---

## Hạn chế, việc chưa làm

1. **Đột biến dài hạn nhiều tháng chưa được xử lý:** Các lỗi kéo dài nhiều tháng như M2 `building_id 1099` (Site 13, vọt lên `7–13 triệu` suốt T3–T6) hoặc M1 `building_id 778` (Site 6, vọt `500k` suốt T9) hiện không bị loại bởi `B05`. Việc loại chúng trên 4-fold CV có thể làm xấu điểm validation (vì các tháng T3–T6 nằm rải ở cả 4 fold), nhưng lại có thể có ích cho test 2017–2018 (Kaggle public/private LB).
2. **Mức nhiễu nhỏ ở Site 6/10 M1 và Site 1 M3:** Một phần nhỏ trong `6,89%` (Site 6 M1), `6,71%` (Site 10 M1) và `1,59%` (Site 1 M3) bị `B05` loại là các đoạn ngắn `≤ 168h` khi >90% tòa trong site cùng về 0 (giữa giai đoạn chuyển mùa); tuy thực tế CV trên cả M1 (`-0,0072`) và M3 (`-0,0018`) đều cải thiện rõ rệt, vẫn có thể tinh chỉnh thêm dựa trên nhiệt độ ngoài trời (`air_temperature`) để tách tuyệt đối tắt máy do thời tiết lạnh/nóng.
3. **Chưa đo tương tác với Task C và Task D:** Toàn bộ ablation chạy trên `BasicFeatures` + `BasicModel`; khi ghép thêm đặc trưng thời tiết trễ/trượt (Task C) và các mô hình tuyến tính như Ridge (Task D — vốn nhạy với ngoại lai cực đoan như `building 1099` hơn cây quyết định), cần kiểm chứng lại Quy tắc 4 (`Hampel`) riêng cho mô hình tuyến tính.

---

## Đề xuất thay đổi hợp đồng

*(Tuân thủ quy tắc: không chỉnh sửa `src/config.py`, `src/common.py`, `src/data.py`.)*

1. **Giữ nguyên `eval_mask` và quy tắc không làm sạch validation** trong `src/common.py` để bảo đảm tính công bằng khi ghép các task.
2. **Lưu ý khi ghép Task D (Ridge / mô hình tuyến tính) ở Mục 7:** Cây quyết định (`LightGBM` / `CatBoost`) chịu nhiễu ngoại lai tốt và đạt tối ưu với `B05` (`use_hampel=False`), nhưng mô hình tuyến tính (`Ridge`) có thể bị kéo lệch bởi đột biến `21,9 triệu` ở `building_id 1099` (M2). Đề xuất ở bước ghép Mục 7 kiểm chứng nhanh việc bật `use_hampel=True` (hoặc clip cực trị) riêng trong pipeline của Ridge nếu cần.
3. **Bổ sung log tỷ lệ dòng bị loại trong `scripts/predict.py`:** Khi Task D gọi `make_clean_mask` trên toàn bộ năm 2016 để train bản cuối nộp Kaggle, nên in tỷ lệ bị loại tổng và theo từng meter (kỳ vọng khớp `2,15%`: M0 `3,09%`, M1 `0,88%`, M2 `0,79%`, M3 `0,29%`) để dễ kiểm chứng tính nhất quán.
