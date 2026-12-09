# Tiến độ Task B — Làm sạch dị thường (`src/cleaning.py`)

> Quy tắc: Không sửa `src/config.py`, `src/common.py`, `src/data.py`. Đọc file này đầu mỗi phiên mới.

---

## Trạng thái các bước
- [x] **Bước 1:** EDA toàn bộ train (`build_base` với `prepare_building` + `prepare_weather`), vẽ heatmap tòa × ngày (`reports/figures/B_*.png`).
- [x] **Bước 2:** Đã viết `scripts/task_B.py` và chạy xong mốc `B00` thật (`rmsle = 1.017312`, `7.56` phút).
- [x] **Bước 3:** Đã viết `src/cleaning.py` (`make_clean_mask` vector hóa 4 quy tắc bật/tắt được), qua 5/5 unit test dữ liệu giả và đo tốc độ trên 1 fold thật.
- [x] **Bước 4:** Hoàn tất Ablation `B00–B05` (đủ 4 quy tắc, mỗi quy tắc tối đa 2 mức), chốt mặc định `src/cleaning.py` theo **`B05` (`B01 + B03a`)** (`rmsle = 0.947198`, giảm **`-0.070114`**, cải thiện 4/4 meter).
- [x] **Bước 5:** Đã viết `reports/task_B.md`, vẽ thêm `B_before_after_heatmap.png` & `B_ablation_and_removal.png`, hoàn thành bảng tỷ lệ bị loại theo meter × site, kiểm tra 5/5 tiêu chí và đóng gói `task_B.zip` (`3,91 MB`, 11 file).

---

## Chi tiết Bước 4 — Bảng kết quả Ablation đầy đủ (chạy thật, mốc `B00 = 1.017312`)

| Mã | Mô tả | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | M0 | M1 | M2 | M3 | Loại (%) | Quyết định |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `B00` | Mốc không làm sạch | 1.017312 | 1.067770 | 0.000000 | 0.751874 | 1.222530 | 1.361955 | 1.451950 | 0.00% | baseline |
| `B01` | Quy tắc 1: Lỗi điện Site 0 `< 2016-05-21` | 0.951666 | 1.167404 | -0.065646 | 0.588268 | 1.222530 | 1.361955 | 1.451950 | 1.72% | **accept** |
| `B02a` | Quy tắc 2 (strict): `pos>=72h`, `zero>=168h` M0 | 0.987974 | 1.174340 | -0.029338 | 0.679305 | 1.225406 | 1.363327 | 1.454140 | 3.15% | reject |
| `B02b` | Quy tắc 2 (pos-only 168h): chỉ `pos>=168h` | 1.022974 | 1.072944 | +0.005662 | 0.763624 | 1.224234 | 1.362695 | 1.451414 | 0.77% | reject |
| **`B03a`** | Quy tắc 3 (strict): Nhiều tòa cùng site về 0 (`<=168h` M1–3) | **0.947184** | 1.164176 | **-0.070128** | **0.584059** | **1.215302** | **1.357736** | **1.450178** | 2.13% | **accept** |
| `B03b` | Quy tắc 3 (tight): `M1–3 >= 0.90–0.95` (`<=120h`) | 0.947580 | 1.164492 | -0.069732 | 0.584059 | 1.216110 | 1.358385 | 1.450696 | 2.10% | accept *(kém B03a)* |
| `B04a` | Quy tắc 4 (strict): Hampel 7d `k=8/10` | 1.019837 | 1.069765 | +0.002525 | 0.753325 | 1.227570 | 1.364446 | 1.453737 | 0.33% | reject |
| `B04b` | Quy tắc 4 (extreme upper): Hampel `upper_only`, `k=12/15` | 1.017801 | 1.067892 | +0.000489 | 0.752444 | 1.222773 | 1.362417 | 1.452988 | 0.01% | reject |
| **`B05`** | **Chốt (`B01 + B03a`): Lỗi Site 0 + Outage toàn site (strict)** | **0.947198** | 1.165051 | **-0.070114** | **0.584096** | **1.215302** | **1.357736** | **1.450178** | **2.15%** | **accept (chốt)** |

- **Lý do chốt `B05` (`B01 + B03a`):**
  - Chênh lệch `B05` vs `B03a` chỉ `0.000014` (`<< 0.0005`, không đáng kể), cải thiện mạnh **4/4 meter** (`-0.070114` so với `B00`, chỉ loại `2,15%` dòng train).
  - Bật kèm `B01` loại sạch nốt `1,14%` dòng đọc nhiễu khác 0 (3.989 dòng, vd ngày thử đồng hồ đầu T5) trong đoạn lỗi Site 0 trước `2016-05-21`, nhất quán 100% với `eval_mask` và dữ liệu test.
  - Quy tắc 2 (`B02a/b`) và Quy tắc 4 (`B04a/b`) đều bị `reject` ở cả 2 mức do validation giữ nguyên không làm sạch.
  - Đã cập nhật mặc định `make_clean_mask` trong `src/cleaning.py` theo `B05` và chạy lại unit test PASS.

---

## Chi tiết Bước 3 — `src/cleaning.py` và kiểm thử (đã hoàn thành)
- Đã cài đặt đúng chữ ký `make_clean_mask(train_df: pd.DataFrame) -> np.ndarray` (bool, `True = giữ`, bảo toàn độ dài/thứ tự, bất biến input) với 4 quy tắc bật/tắt độc lập, khác hoàn toàn phương pháp khóa trước:
  1. `rule_site0_error` (`B01`): đoạn lỗi điện Site 0 (`< 2016-05-21`).
  2. `rule_flatline` (`B02a` strict: `pos>=72h`, `zero>=168h` chỉ M0; `B02b` moderate: `pos>=48h`, `zero>=72h` chỉ M0): ngắt chuỗi tại mọi `dt != 1h` (kể cả khuyết tháng giữa các fold), bảo vệ bước ngày 24h của Site 8 và 100% số 0 mùa vụ M1–M3.
  3. `rule_site_zero_outage` (`B03a` strict: M0 `>=0.8`, M1–3 `>=0.85–0.90` và chỉ đợt ngắn `<=168h`; `B03b` tight: M1–3 `>=0.90–0.95` và `<=120h`, `n_bldg>=5`): bắt sự cố mất dữ liệu toàn site mà bảo vệ tắt máy dài ngày theo mùa.
  4. `rule_hampel_log1p` (`B04a` strict: 7d `169h`, `k=8` M0 / `k=10` M1–3; `B04b` moderate: `k=6` M0 / `k=8` M1–3): tính trên lưới thời gian 2D `1h/ô` (cửa sổ đúng thời gian thực, khuyết tháng là `NaN`), sàn `sigma` riêng theo meter và `protect_seasonal_zeros=True` cho M1–M3.
- **Unit test dữ liệu giả (`python -m src.cleaning`):** **5/5 PASS** (đoạn lỗi Site 0, ngắt khuyết tháng ở cả flatline & Hampel, bảo vệ bước 24h Site 8 & số 0 mùa vụ M1–M3, giữ thứ tự khi xáo trộn, DataFrame rỗng).
- **Benchmark tốc độ & tỷ lệ loại trên 1 fold thật (~15 triệu dòng, 4 meter):**
  - `B01`: `0,1s` (`M0=2,48%`, `M1–3=0%`)
  - `B02a/B02b`: `2,0s` (`M0=4,44%/5,17%`, `M1=0,72%/0,77%`, `M2=0,45%/0,58%`, `M3=2,25%/2,64%`)
  - `B03a/B03b`: `2,6–3,0s` (`M0=2,67%`, `M1=0,87%/0,75%`, `M2=0,84%/0,80%`, `M3=0,30%/0,19%`)
  - `B04a/B04b`: `15,0–15,3s` (`M0=0,36%/0,76%`, `M1=0,34%/0,91%`, `M2=0,27%/1,01%`, `M3=0,17%/1,17%`)

---

## Chi tiết Bước 2 — `scripts/task_B.py` và kết quả mốc `B00` (đã hoàn thành)
- Đã tạo `scripts/task_B.py` (ghép bằng `build_base(df, prepare_building(building), prepare_weather(weather))`, ép kiểu gọn ~1,24 GB RAM, `BasicFeatures` + `BasicModel`, `clean_fn=None`).
- Lưu đúng 7 cột hợp đồng vào `results/ablation_B.csv` và chi tiết từng meter + tỷ lệ loại vào `results/ablation_B_details.csv`.
- **Kết quả chạy thật mốc `B00` (20.216.100 dòng, 4-fold CV, `runtime_min = 7.56`):**
  - `rmsle`: **1.017312** | `rmsle_all_rows`: **1.067770**
  - `rmsle_meter0`: `0.751874` | `rmsle_meter1`: `1.222530` | `rmsle_meter2`: `1.361955` | `rmsle_meter3`: `1.451950`
  - `removed_pct`: `0.00%` (mọi meter).

---

## Chi tiết Bước 1 — EDA trên toàn bộ 20.216.100 dòng (đã hoàn thành)

### 1.1. Tổng quan theo meter & tính mùa vụ của số 0
- `train.csv` ghép chuẩn `build_base(df, prepare_building(building), prepare_weather(weather))` → `shape = (20.216.100, 21)`.

| Meter | Số dòng | Số tòa | Số site | Tỷ lệ `== 0` chung | Tháng thấp nhất (`== 0`) | Tháng cao nhất (`== 0`) | `max` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 (Điện) | 12.060.910 | 1.413 | 16 | 4,40% | T11: 0,83% | T2: 9,42% *(do lỗi S0)* | 79.769 |
| 1 (Nước lạnh) | 4.182.440 | 498 | 10 | 15,70% | T8: 5,93% | T1: 27,87% *(mùa đông)* | 880.374 |
| 2 (Hơi nước) | 2.708.713 | 324 | 6 | 12,81% | T12: 4,54% | T7: 20,90% *(mùa hè)* | 21.904.700 |
| 3 (Nước nóng) | 1.264.037 | 145 | 7 | 26,93% | T1: 10,61% | T8: 39,29% *(mùa hè)* | 160.187 |

- **Kết luận mùa vụ:** Số 0 ở `meter 1` (Site 10: 62,6%, Site 11: 67,2%, Site 6: 34,1%, Site 13: 31,3%), `meter 2` (Site 6/7 ~30%), `meter 3` (Site 1/2/10 ~37%) mang tính **mùa vụ hợp lệ** (tắt làm lạnh mùa đông, tắt sưởi mùa hè). Tuyệt đối không loại bừa chuỗi 0 của `meter 1, 2, 3`.

### 1.2. Đoạn lỗi điện Site 0 trước `2016-05-21`
- `site_id == 0`, `meter == 0`, `timestamp < 2016-05-21`: **348.560 dòng** (`1,724%` toàn train, 105 tòa).
- Tỷ lệ `== 0` trước `2016-05-21`: **98,86%**; từ `2016-05-21` trở đi: **0,33%**.
- Đối chiếu `site_id == 0`, `meter == 1` (24 tòa): khuyết dữ liệu T1–T2, từ cuối T2 hoạt động bình thường (`== 0` trước 21/05 là 12,19%, từ 21/05 là 8,27%) → không áp dụng quy tắc đoạn lỗi S0 cho `meter 1`.

### 1.3. Chuỗi giá trị đứng yên (vectorized, ngắt ở `dt != 1h`)
- **Chuỗi số 0 liên tiếp (`val == 0`):**
  - M0: ≥48h = 3,68%, ≥72h = 3,60%, ≥168h = 3,39% (phần lớn nằm ở lỗi Site 0 = 35,63% của Site 0; ngoài ra Site 7 có 11,82%, Site 8 có 3,80%, Site 14 có 3,28%, max = 7.404h ở Site 13).
  - M1: ≥48h = 11,03%, ≥168h = 9,17% (chủ yếu mùa đông).
  - M2: ≥48h = 5,63%, ≥168h = 4,54% (chủ yếu mùa hè, max = 8.536h ở Site 14).
  - M3: ≥48h = 16,83%, ≥168h = 14,49% (chủ yếu mùa hè).
- **Chuỗi hằng số dương (`val > 0`, đứng yên không đổi):**
  - **Phát hiện quan trọng ở M0:** Site 8 có tới **91,86%** số dòng rơi vào chuỗi dương đứng yên `≥24h` (đồng hồ cập nhật theo bước 24h/ngày), nên ngưỡng 24h là **cấm kỵ** cho M0! Chuyển lên `≥48h` còn `1,88%`, `≥72h` còn `1,36%`, `≥168h` còn `1,01%` (Site 5 có tòa treo hằng số suốt 8.783h, Site 1 treo 7.295h).
  - M1: `≥48h` = 0,70%, `≥72h` = 0,65%. M2: `≥48h` = 0,58%, `≥72h` = 0,46%. M3: `≥48h` = 2,55%, `≥72h` = 2,22%.

### 1.4. Nhiều tòa cùng site về 0 cùng lúc (`n_bldg >= 5`)
- **M0 (`frac >= 0.8`):** 3.573 site-giờ (`3,053%` M0) — gồm Site 0 (3.377h lỗi đầu năm), **Site 9** (193h = 23.396 dòng, 2 đợt mất dữ liệu toàn site rất rõ ở đầu T7 & giữa T10), Site 14 (3h).
- **M1 (`frac >= 0.9`):** Site 9 có 181h (`17.187` dòng, đúng 2 đợt outage T7 & T10), Site 14 có 35h (`2.952` dòng); nhưng Site 6 (1.008h) và Site 10 (589h) là tắt điều hòa mùa đông → nếu áp dụng cho M1 phải giới hạn độ dài đợt hoặc ngưỡng rất cao (`frac >= 0.95` & đợt ngắn ≤ 7 ngày) để không xóa mùa đông!
- **M2 (`frac >= 0.8`):** Site 9 (183h = 16.252 dòng), **Site 15** (58h = 3.487 dòng — sọc đỏ thẳng đứng đầu tháng 6), Site 14 (49h = 1.876 dòng).
- **M3 (`frac >= 0.9`):** Site 14 (35h = 1.966 dòng), Site 1 (147h = 1.676 dòng — có yếu tố mùa hè).

### 1.5. Giá trị đột biến & Hampel filter sơ bộ (cửa sổ 7 ngày = 169h, sàn `sigma >= 0.1` trên `log1p`)
- Đột biến cực đoan tiêu biểu:
  - **M2:** `building_id 1099` (Site 13) đạt **21.904.700** (trung vị chỉ `7.008`, lệch > 3.000×!).
  - **M0:** `building_id 993` (Site 9, `max=79.769`, `47,8× p99`), `904` (`53,3× p99`), `954` (`43,8× p99`).
  - **M1:** `building_id 778` (Site 6, `880.374`), `1088` (Site 13, `356.640`), `993/954` (Site 9, `~39× p99`).
  - **M3:** `building_id 1021` (Site 10, `160.187`), `119` (Site 1, `46,7× p99`).
- Tỷ lệ gắn cờ Hampel 7d sơ bộ (`both` / `pos_only`):
  - `k=6`: M0 `1,24% / 0,66%`, M1 `3,03% / 1,40%`, M2 `3,88% / 1,72%`, M3 `5,06% / 2,80%`.
  - `k=8`: M0 `0,75% / 0,33%`, M1 `2,35% / 1,21%`, M2 `2,97% / 1,40%`, M3 `4,23% / 2,50%`.
  - `k=10`: M0 `0,53% / 0,20%`, M1 `1,97% / 1,10%`, M2 `2,61% / 1,32%`, M3 `3,76% / 2,40%`.
- Lưu ý thiết kế Bước 3: cần nâng sàn `sigma` hợp lý (vd `0.25–0.5` hoặc chỉ xét đột biến trên vùng có `median > 0` / lọc 2 chiều chọn lọc) để tránh gắn cờ nhầm các điểm bật/tắt hệ thống HVAC ở M1–M3.

### 1.6. Các hình đã lưu (`reports/figures/`)
- `reports/figures/B_eda_heatmap_meter0.png`
- `reports/figures/B_eda_heatmap_meter1.png`
- `reports/figures/B_eda_heatmap_meter2.png`
- `reports/figures/B_eda_heatmap_meter3.png`
- `reports/figures/B_eda_zero_seasonality.png`

---

## Định hướng ngưỡng đề xuất từ EDA cho Bước 3–4 (tối đa 2 mức/quy tắc)
1. **Quy tắc 1 (Đoạn lỗi Site 0):** `(site_id == 0) & (meter == 0) & (timestamp < "2016-05-21")` (1 mức cố định theo EDA & `eval_mask`).
2. **Quy tắc 2 (Chuỗi đứng yên, ngắt ở khuyết giờ/tháng — khác nhóm trước `0 >= 48h`):**
   - Tách riêng chuỗi hằng số dương (`val > 0`) và chuỗi 0 (`val == 0`) theo từng meter; không dùng ngưỡng `24h` vì Site 8 cập nhật bước ngày; không xóa chuỗi 0 ngắn/mùa vụ ở M1–M3.
   - Đề xuất 2 mức: Mức 1 (chặt/bảo thủ: chỉ loại hằng số dương ≥72h mọi meter + chuỗi 0 cực dài ≥168h cho M0, không đụng chuỗi 0 M1–M3); Mức 2 (rộng hơn: hằng số dương ≥48h mọi meter + chuỗi 0 ≥72h cho M0, chuỗi 0 ≥1440h/60 ngày — gần như hỏng cả mùa — cho M1–M3).
3. **Quy tắc 3 (Nhiều tòa cùng site về 0 cùng lúc, `n_bldg >= 5`):**
   - Mức 1: `zero_frac >= 0.8` cho M0 và `>= 0.9` + chỉ đợt ngắn (`<= 168h`) cho M1–M3 (bắt đúng outage Site 9 T7/T10, Site 15 T6, Site 14 T10 mà bảo vệ nguyên mùa đông Site 6/10!).
   - Mức 2: chỉ áp dụng cho M0 (`zero_frac >= 0.8`) + M1/M2/M3 ở mức cực cao (`>= 0.95`, đợt ≤ 168h).
4. **Quy tắc 4 (Hampel filter trên `log1p`, cửa sổ thời gian 7 ngày = 169h):**
   - Dùng sàn `eff_sigma` theo meter để tránh gắn cờ lúc bật/tắt mùa vụ, thử 2 mức: Mức 1 (chặt: `k=8` cho M0, `k=10` cho M1–M3, chỉ gai dương hoặc 2 chiều với sàn `sigma >= 0.3`); Mức 2 (nhạy hơn: `k=6` cho M0, `k=8` cho M1–M3).
