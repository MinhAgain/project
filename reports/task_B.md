# Task B: Làm sạch dị thường (Anomaly Cleaning)

> **Dữ liệu đầu vào:** Toàn bộ tập train thật Kaggle `ashrae-energy-prediction` (`20,216,100` dòng, 4 loại meter, `1,449` tòa nhà trên 16 site), ghép chuẩn qua đầu ra mặc định **`A09`** của Task A: `build_base(df, prepare_building(building), prepare_weather(weather))` (cache Parquet `data/cache/full/`, fingerprint `0de5bfa2490e`).
> **Giao thức & độ đo:** 4-fold cross-validation theo tháng `fold_id = (month - 1) % 4` (`F0={1,5,9}`, `F1={2,6,10}`, `F2={3,7,11}`, `F3={4,8,12}`, `SEED=42`), giữ nguyên `src/config.py` và `src/common.py` **100% nguyên văn** (`DEC-003`). **Chỉ tập train ngoài (outer train, 9 tháng/fold) được làm sạch; validation và test giữ nguyên 100%.** Đặc trưng `BasicFeatures` (**7 cột**) + mô hình `BasicModel` (`LGBMRegressor`, `n_estimators=300`, nhãn giao thức `reference_cv`). Độ đo chính là **pooled OOF RMSLE** trên `eval_mask` (`19,867,540` dòng hợp lệ; loại `348,560` dòng lỗi điện Site 0 `< 2016-05-21`).
> **Truy xuất nguồn (Provenance):** Báo cáo tách bạch hoàn toàn (i) bảng ablation **lịch sử** 9 thí nghiệm (`results/historical/ablation_B_historical.csv`, chỉ đọc `mode 0444`, Windows `x86_64`) và (ii) bảng **tái lập tích hợp full 20.2M dòng** (`results/ablation_B.csv` cùng tệp **`results/ablation_B_details.csv` được tái sinh đầy đủ**; manifest `dataset_fingerprint=af5ea67f68e5`, `code_version=b630a0770623`, macOS `26.0.1` ARM64 Apple M1 Pro, `lightgbm==4.7.0`).
> **Quy tắc chấp nhận (`DEC-004`):** `ACCEPT` khi `delta_vs_base < 0` **và** `>= 3/4` meter có `delta_meter <= 0.0`. Cờ `significant_0005` (`|delta_vs_base| >= 0.0005`) được lưu riêng trong `ablation_B_details.csv` (trước đây `task_B/scripts/task_B.py` dùng `MIN_SIGNIFICANT_DELTA = 0.0005`).

---

## Vấn đề (kèm số liệu EDA)

Phân tích khám phá trên đủ `20,216,100` dòng tập train cho thấy dữ liệu chứa **5 dạng đặc thù / dị thường** phân hóa mạnh giữa 4 loại meter:

### 1. Tỷ lệ số 0 và tính mùa vụ hợp lệ khác biệt mạnh theo meter

| Meter | Số dòng | Số tòa | Số site | Tỷ lệ `== 0` chung | Tháng thấp nhất | Tháng cao nhất | Giá trị cực đại (`max`) |
|---|---:|---:|---:|---:|---|---|---:|
| `0` (Điện) | 12,060,910 | 1,413 | 16 | 4.40% | T11 (0.83%) | T2 (9.42% — *lỗi Site 0*) | 79,769 |
| `1` (Nước lạnh) | 4,182,440 | 498 | 10 | 15.70% | T8 (5.93%) | T1 (27.87% — *mùa đông*) | 880,374 |
| `2` (Hơi nước) | 2,708,713 | 324 | 6 | 12.81% | T12 (4.54%) | T7 (20.90% — *mùa hè*) | 21,904,700 |
| `3` (Nước nóng) | 1,264,037 | 145 | 7 | 26.93% | T1 (10.61%) | T8 (39.29% — *mùa hè*) | 160,187 |

- Sau khi trừ đoạn lỗi Site 0 đầu năm, tỷ lệ số 0 ở **điện (`M0`)** trong T6–T12 chỉ còn `0.83%–2.80%`.
- Ngược lại, **nước lạnh (`M1`)** có tỷ lệ `0` rất cao vào mùa đông (Site 10: `62.6%`, Site 11: `67.2%`, Site 6: `34.1%`, Site 13: `31.3%`), còn **hơi nước (`M2`)** và **nước nóng (`M3`)** đạt đỉnh `0` vào mùa hè (Site 1/2/10 M3 `~37%`). Đây là **tắt hệ thống HVAC theo mùa hợp lệ** — **tuyệt đối không được xóa** bằng ngưỡng chuỗi `0` ngắn.

![Tính mùa vụ của số 0 theo tháng và theo Site x Meter](figures/B_eda_zero_seasonality.png)
*Hình B1 (`B_eda_zero_seasonality.png`, `2222×765`, 150 DPI — Phạm vi: full `20.2M` dòng train, bản lịch sử Task B): Tỷ lệ `meter_reading == 0` theo tháng và ma trận `Site × Meter`, thể hiện rõ chu kỳ tắt HVAC theo mùa của `M1–M3` so với đoạn lỗi đầu năm ở Site 0 `M0`.*

### 2. Đoạn lỗi điện Site 0 trước `2016-05-21` và kiểm chứng vi mô 6 dòng

- Tập con `(site_id == 0) & (meter == 0) & (timestamp < "2016-05-21 00:00:00")` gồm **`348,560` dòng** (`1.7242%` toàn train, `2.8900%` của `M0`, 105 tòa nhà, trải `3,384` giờ từ `2016-01-01` đến `2016-05-20`).
- Tỷ lệ `== 0` trước `2016-05-21` là **`98.86%`** (`344,577` dòng `0.0` chính xác + **`3,983`** dòng dương `> 0` chủ yếu từ chạy thử đồng hồ đầu tháng 5), rồi giảm đột ngột xuống **`0.33%`** từ `2016-05-21` trở đi.
- Site 0 `meter 1` (24 tòa nước lạnh) khuyết tháng 1–2, từ `2016-02-29` hoạt động bình thường (`== 0` trước `21/5` là `12.19%`, từ `21/5` là `8.27%`), chứng tỏ lỗi đặc thù riêng cho `M0`.
- **Đối soát vi mô 6 dòng (`3,983` dòng dương vs `3,989` dòng còn sót dưới `B03a`):** Trong Wave 0 (`#5` vs `#6`), luồng đọc thô đếm được `3,983` dòng `> 0`, còn `task_B_historical.md` L137 ghi `B03a` để sót `3,989` dòng (`+6` dòng). Phép kiểm chứng Wave 1 (`logs/workers/data-eng/w1_full_ab_repro.md` §4.2) giải thích **chính xác tới từng dòng**:
  - `348,560` dòng = `344,577` dòng `0.0` + `3,983` dòng `> 0`.
  - Riêng `B03a` (`zero_frac >= 0.80` cho `M0`) gắn cờ `3,377 / 3,384` giờ, loại **`344,571`** dòng `0.0`, để sót **`3,989` dòng = `3,983` dòng dương + `6` dòng `0.0` chính xác**.
  - **Danh tính cả 6 dòng `0.0` còn sót:** **`building_id = 45`** trong 6 giờ khôi phục **`2016-05-20 18:00:00` → `2016-05-20 23:00:00`** (khi `n_bldg = 102`, `n_zero = 1`, `zero_frac = 1/102 = 0.009804 < 0.80`).
  - Giờ thứ 7 (và duy nhất còn lại trong `3,384 − 3,377 = 7` giờ) có `zero_frac < 0.80` là **`2016-05-01 19:00:00`** (`n_bldg = 102`, `n_zero = 0`, `zero_frac = 0.0`).
  - Khi ghép `B01 + B03a` (`B05`), toàn bộ `3,989` dòng sót này bị loại sạch: `429,998 + 3,989 = 433,987`.

### 3. Chuỗi giá trị đứng yên (flatline) & bảo vệ bước ngày `24h` ở Site 8

*(Ngắt chuỗi tại mọi khoảng khuyết `dt != 3600s`.)*
- **Hằng số dương (`val > 0` không đổi):** Tại **Site 8 `meter 0`**, tới **`91.86%`** số dòng nằm trong chuỗi hằng số dương dài **đúng `24` giờ** (đồng hồ cập nhật theo bước ngày). Do đó ngưỡng `24h` **không được phép** áp dụng cho điện. Ở ngưỡng `>= 48h`, toàn `M0` còn `1.88%`; `>= 72h` còn `1.36%`; `>= 168h` còn `1.01%` (Site 5 có tòa treo `8,783h` cả năm, Site 1 treo `7,295h`). Trên `M1–M3`, `pos >= 72h` lần lượt là `0.65%`, `0.46%`, `2.22%`.
- **Chuỗi số `0` (`val == 0`):** Trên `M0`, `>= 168h` chiếm `3.39%` (chủ yếu ở lỗi Site 0). Trên `M1, M2, M3`, chuỗi `0 >= 48h` chiếm lần lượt `11.03%`, `5.63%`, `16.83%` (chủ yếu là tắt HVAC theo mùa hợp lệ).

### 4. Mất dữ liệu đồng loạt toàn site (`n_bldg >= 5`)

Các đợt ngắt kết nối máy chủ thu thập dữ liệu toàn site hiện lên thành các **sọc đỏ thẳng đứng** trên heatmap tòa × ngày:
- **`M0` (`zero_frac >= 0.80`):** Site 0 (`3,377h` lỗi đầu năm), **Site 9** (`193h = 23,396` dòng, 2 đợt đầu T7 và giữa T10), Site 14 (`3h`).
- **`M1` (`zero_frac >= 0.90`):** **Site 9** (`181h = 17,187` dòng, cùng 2 đợt T7 & T10), Site 14 (`35h`), cộng thêm các đợt ở Site 6 và Site 10 (nhưng Site 6/10 có cả pha tắt lạnh mùa đông kéo dài nhiều tuần nên cần chặn độ dài tối đa `max_duration_hours`).
- **`M2` (`zero_frac >= 0.80` trong EDA sơ bộ):** **Site 9** (`183h = 16,252` dòng), **Site 15** (`58h = 3,487` dòng, sọc đỏ đầu T6), Site 14 (`49h`). *(Lưu ý: `B05` dùng ngưỡng chặt hơn **`M2 >= 0.85`**, nên tổng dòng loại của Site 9 giảm `72` dòng về `56,763` và Site 15 `M2` giảm `110` dòng về `3,377`.)*
- **`M3` (`zero_frac >= 0.90`):** Site 14 (`35h = 1,966` dòng), Site 1 (`147h`).

### 5. Giá trị đột biến cực đoan (outliers / spikes)

- Nổi bật nhất là `M2` **`building_id = 1099`** (Site 13): `max = 21,904,700` so với trung vị `7,008` (duy trì `7–13 triệu` suốt T3–T6, `3,067` giờ liên tiếp); `M1` `building_id = 778` (Site 6) vọt lên `880,374` suốt T9; `M0` `building_id = 993, 904, 954` (Site 9) vọt gấp `44–53× p99`; `M3` `building_id = 1021` (`160,187`) và `119` (`46.7× p99`).

![Heatmap EDA Meter 0 — điện](figures/B_eda_heatmap_meter0.png)
*Hình B2 (`B_eda_heatmap_meter0.png`, `2150×1260`, 150 DPI — Phạm vi: full `M0` `12,060,910` dòng): Heatmap tòa × ngày cho điện (`M0`), lộ rõ mảng lỗi Site 0 `< 2016-05-21` và 2 sọc outage T7/T10 tại Site 9.*

![Heatmap EDA Meter 1 — nước lạnh](figures/B_eda_heatmap_meter1.png)
*Hình B3 (`B_eda_heatmap_meter1.png`, `2151×1260`, 150 DPI — Phạm vi: full `M1` `4,182,440` dòng): Heatmap tòa × ngày cho nước lạnh (`M1`), thể hiện pha tắt lạnh mùa đông dài ngày ở Sites 6/10/11/13 và sọc outage ngắn.*

![Heatmap EDA Meter 2 — hơi nước](figures/B_eda_heatmap_meter2.png)
*Hình B4 (`B_eda_heatmap_meter2.png`, `2148×960`, 150 DPI — Phạm vi: full `M2` `2,708,713` dòng): Heatmap tòa × ngày cho hơi nước (`M2`), cho thấy tắt sưởi mùa hè và sọc outage ở Sites 9/14/15.*

![Heatmap EDA Meter 3 — nước nóng](figures/B_eda_heatmap_meter3.png)
*Hình B5 (`B_eda_heatmap_meter3.png`, `2148×960`, 150 DPI — Phạm vi: full `M3` `1,264,037` dòng): Heatmap tòa × ngày cho nước nóng (`M3`), với tỷ lệ `0` mùa hè cao nhất (`39.29%` ở T8).*

---

## Các phương án đã thử

Hàm hợp đồng `src/cleaning.py: make_clean_mask(train_df) -> np.ndarray` trả về mặt nạ `bool` (`True = giữ`, bảo toàn độ dài/thứ tự, bất biến đầu vào), vector hóa hoàn toàn (`< 3s/fold` cho `B05` trên `~15M` dòng). Các quy tắc được đánh giá độc lập trên `train_df` gốc và giao nhau qua `keep &= rule_i(train_df)`:

1. **Quy tắc 1 — Đoạn lỗi điện Site 0 (`B01`, `rule_site0_error`):** Loại mọi dòng thỏa `(site_id == 0) & (meter == 0) & (timestamp < "2016-05-21 00:00:00")` (cả `0.0` lẫn dòng dương chạy thử).
2. **Quy tắc 2 — Chuỗi đứng yên (`rule_flatline`, ngắt tại `dt != 3600s` hoặc `NaN`):**
   - `B02a` (`FLATLINE_STRICT`): loại hằng số dương `>= 72h` trên mọi meter (bảo vệ bước ngày `24h` Site 8) và chuỗi `0 >= 168h` **chỉ trên `M0`** (bảo vệ 100% số 0 mùa vụ `M1–M3`).
   - `B02b` (`FLATLINE_POS_ONLY_168H`): chỉ loại hằng số dương `>= 168h` (7 ngày), **không loại bất kỳ số `0` nào**.
3. **Quy tắc 3 — Đồng loạt về 0 theo site (`rule_site_zero_outage`, `n_bldg >= 5`, chỉ loại dòng `== 0`, bảo toàn dòng dương `> 0` của các tòa không lỗi):**
   - Tính độ dài chuỗi giờ liên tiếp (ngắt tại `dt != 3600s`) của các site-hour ứng viên và chỉ giữ cờ outage cho `M1–M3` khi `run_len <= max_duration_hours` nhằm tách outage đột ngột khỏi tắt HVAC mùa vụ nhiều tuần.
   - `B03a` (`SITE_ZERO_STRICT`): `frac_thresholds = {0: 0.80, 1: 0.90, 2: 0.85, 3: 0.90}`, `max_duration_hours = {0: None, 1: 168, 2: 168, 3: 168}`.
   - `B03b` (`SITE_ZERO_TIGHT`): `frac_thresholds = {0: 0.80, 1: 0.95, 2: 0.90, 3: 0.95}`, `max_duration_hours = {0: None, 1: 120, 2: 120, 3: 120}`.
4. **Quy tắc 4 — Hampel filter theo thời gian thực trên `log1p(meter_reading)` (`rule_hampel_log1p`):**
   - Ánh xạ sang ma trận 2D dày `(n_hours × n_buildings)` (`float32`, mọi giờ/tháng khuyết giữa các fold là `NaN`), dùng cửa sổ trung vị/MAD đúng **169 giờ thực (`±3.5` ngày, `min_periods=24`)**, có `sigma_floor` theo meter và `protect_seasonal_zeros=True` cho `M1–M3`.
   - `B04a` (`HAMPEL_STRICT`): `k = {0: 8.0, 1–3: 10.0}`, `sigma_floor = {0: 0.25, 1: 0.50, 2: 0.50, 3: 0.60}`, hai phía (`upper_only=False`).
   - `B04b` (`HAMPEL_EXTREME_UPPER`): chỉ cắt gai dương (`upper_only=True`), `k = {0: 12.0, 1–3: 15.0}`, `sigma_floor = {0: 0.35, 1: 0.60, 2: 0.60, 3: 0.70}`.
5. **Tổ hợp ghép (`B05`):** Ghép hai quy tắc được chấp nhận `B01 + B03a` (`use_site0_error=True, use_site_zero_outage=True, use_flatline=False, use_hampel=False`). *(Registry còn định nghĩa `B05b = B01 + B03b` nhưng chưa chạy vì `B03b` kém hơn `B03a` trên cả `M1–M3`.)*

**Các gia cố tương thích khi tích hợp `src/cleaning.py` (parity 100%, 0 đổi hành vi trên dữ liệu thật):**
- Đổi bộ đếm `is_zero` từ `int8` sang `int32` và chia bằng `int64` (`agg_nz / agg_nb`) để chống tràn số `int8` trên site có `> 127` tòa nhà.
- Kiểm tra `sids.min() >= 0` và `meters.min() >= 0` trước khi đóng gói khóa `uint64` `(t_rel << 12) | (s << 4) | m` (fallback `pd.MultiIndex.isin`).
- `_timestamps_to_epoch_seconds` hỗ trợ chuẩn `s/ms/us/ns` và chủ động ném `ValueError` với `DatetimeTZDtype` hoặc `NaT`.
- Đạt `5/5` built-in synthetic tests + **`24/24` pytest cases** độc lập (`tests/test_cleaning.py`).

---

## Kết quả (bảng ablation)

### 1. Bảng ablation lịch sử đầy đủ *(Historical — 9 thí nghiệm trong `results/historical/ablation_B_historical.csv`, tổng `77.31` phút)*

> **Ghi chú mã thí nghiệm:** Tệp `results/historical/ablation_B_historical.csv` có đúng **9 dòng**: `B00, B01, B02a, B02b, B03a, B03b, B04a, B04b, B05` (các quy tắc 2–4 dùng hậu tố `a/b`; không tồn tại `B06–B08`). Trong bản giao gốc, `ablation_B_details.csv` bị thiếu nên `task_B.py` từng trả `pending_b00` nếu chạy lẻ.

| `exp_id` | Mô tả (`description`) | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `decision` | `sig_0005` | `runtime_min` |
|---|---|---:|---:|---:|---|:---:|---:|
| `B00` | Baseline: Task A prepared data + BasicFeatures + BasicModel (no cleaning) | 1.017312 | 1.067770 | 0.000000 | baseline | False | 7.56 |
| `B01` | Rule 1 only: Site 0 meter 0 error window (< 2016-05-21) | 0.951666 | 1.167404 | -0.065646 | accept | True | 8.01 |
| `B02a` | Rule 2 (strict): flatline pos>=72h all meters, zero>=168h M0 only | 0.987974 | 1.174340 | -0.029338 | reject | True | 7.95 |
| `B02b` | Rule 2 (pos-only 168h): flatline pos>=168h all meters, no zero removal | 1.022974 | 1.072944 | +0.005662 | reject | True | 9.49 |
| `B03a` | Rule 3 (strict): site simultaneous zeros M0>=0.8, M1-3>=0.85-0.9 (<=168h) | 0.947184 | 1.164176 | -0.070128 | accept | True | 8.37 |
| `B03b` | Rule 3 (tight): site simultaneous zeros M0>=0.8, M1-3>=0.9-0.95 (<=120h) | 0.947580 | 1.164492 | -0.069732 | accept | True | 8.61 |
| `B04a` | Rule 4 (strict): Hampel 7d log1p (k=8 M0, k=10 M1-3, protect seasonal 0) | 1.019837 | 1.069765 | +0.002525 | reject | True | 8.58 |
| `B04b` | Rule 4 (extreme upper): Hampel 7d log1p upper-only (k=12 M0, k=15 M1-3) | 1.017801 | 1.067892 | +0.000489 | reject | False | 10.30 |
| **`B05`** | **Combined accepted (B01 + B03a): Site 0 error + site simultaneous zeros (strict)** | **0.947198** | **1.165051** | **-0.070114** | **accept** | **True** | **8.44** |

#### Chi tiết lịch sử theo meter & tỷ lệ loại *(nguồn: `results/historical/task_B_historical.md` L89–99)*

| `exp_id` | `M0` | `M1` | `M2` | `M3` | `meters_not_worse` | Loại chung (%) | Loại `M0 / M1 / M2 / M3` (%) |
|---|---:|---:|---:|---:|---:|---:|---|
| `B00` | 0.751874 | 1.222530 | 1.361955 | 1.451950 | — | 0.00% | `0.00 / 0.00 / 0.00 / 0.00` |
| `B01` | 0.588268 | 1.222530 | 1.361955 | 1.451950 | 4/4 *(3 hòa)* | 1.72% | `2.89 / 0.00 / 0.00 / 0.00` |
| `B02a` | 0.679305 | 1.225406 | 1.363327 | 1.454140 | 1/4 | 3.15% | `4.72 / 0.65 / 0.45 / 2.19` |
| `B02b` | 0.763624 | 1.224234 | 1.362695 | 1.451414 | 1/4 | 0.77% | `0.99 / 0.40 / 0.18 / 1.13` |
| `B03a` | 0.584059 | 1.215302 | 1.357736 | 1.450178 | 4/4 | 2.13% | `3.05 / 0.88 / 0.79 / 0.29` |
| `B03b` | 0.584059 | 1.216110 | 1.358385 | 1.450696 | 4/4 | 2.10% | `3.05 / 0.79 / 0.74 / 0.19` |
| `B04a` | 0.753325 | 1.227570 | 1.364446 | 1.453737 | 0/4 | 0.33% | `0.37 / 0.33 / 0.27 / 0.16` |
| `B04b` | 0.752444 | 1.222773 | 1.362417 | 1.452988 | 0/4 | 0.01% | `0.02 / 0.00 / 0.00 / 0.01` |
| **`B05`** | **0.584096** | **1.215302** | **1.357736** | **1.450178** | **4/4** | **2.15%** | **`3.09 / 0.88 / 0.79 / 0.29`** |

### 2. Bảng tái lập tích hợp Full 20.2M CV *(Reproduced — `results/ablation_B.csv` & `results/ablation_B_details.csv` mới tái sinh, `n_jobs=6`)*

| `exp_id` | Mô tả (`description`) | `rmsle` *(pooled OOF)* | `rmsle_all_rows` | `delta_vs_base` | `Δ` *(Repro − Hist)* | `meters_not_worse` | `significant_0005` | `decision` | `runtime_min` | `peak_ram_gib` | `b00_vs_c00_relation` |
|---|---|---:|---:|---:|---:|---:|:---:|---|---:|---:|---|
| `B00` | Baseline: Task A prepared data (A09) + BasicFeatures + BasicModel (no cleaning) | 1.017312 | 1.067771 | 0.000000 | **0.000000** | 4/4 | False | baseline | 4.449 | 2.8656 | `B00_uncleaned_baseline_not_C00` |
| `B01` | Rule 1 only: Site 0 meter 0 error window (< 2016-05-21) | 0.951664 | 1.167403 | -0.065648 | -0.000002 | 4/4 | True | accept | 4.650 | 2.8656 | `candidate_vs_B00` |
| `B03a` | Rule 3 (strict): site simultaneous zeros M0>=0.8, M1-3>=0.85-0.9 (<=168h) | 0.947184 | 1.164176 | -0.070128 | **0.000000** | 4/4 | True | accept | 5.080 | 2.8656 | `candidate_vs_B00` |
| **`B05`** | **Combined accepted (B01 + B03a): Site 0 error + site simultaneous zeros (strict)** | **0.947198** | **1.165051** | **-0.070114** | **0.000000** | **4/4** | **True** | **accept** | **5.142** | **2.9440** | **`equals_C00_integrated_baseline`** |

- **Độ khớp tái lập:** **`0.000000` sai khác** trên cả `B00`, `B03a` và **`B05`** (trùng cả 6 chữ số thập phân toàn cục lẫn từng meter `M0–M3`!); `B01` lệch `-2e-6` (`0.951664` vs `0.951666`, `M0 -4e-6`) do thứ tự cộng dấu phẩy động của `lightgbm 4.7.0` ARM64.
- **Tốc độ & RAM:** Tổng thời gian 4 thí nghiệm là **`19.321` phút** (so với `32.38` phút lịch sử — nhanh hơn **`~1.7×`**); đỉnh RAM **`2.9440 GiB`** (ngưỡng mềm `6.5 GiB`). Manifests: `artifacts/manifests/{B00,B01,B03a,B05}_full.json`.

#### Chi tiết tái lập theo Meter (`M0–M3`), tỷ lệ loại & theo Fold (`F0–F3`)

| `exp_id` | `M0` | `M1` | `M2` | `M3` | `removed_pct_all` | `M0 / M1 / M2 / M3` (%) | `F0 {1,5,9}` | `F1 {2,6,10}` | `F2 {3,7,11}` | `F3 {4,8,12}` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `B00` | 0.751874 | 1.222530 | 1.361955 | 1.451950 | 0.0000% | `0.0000 / 0.0000 / 0.0000 / 0.0000` | 0.949170 | 1.074168 | 1.036648 | 1.007475 |
| `B01` | 0.588264 | 1.222530 | 1.361955 | 1.451950 | 1.7242% | `2.8900 / 0.0000 / 0.0000 / 0.0000` | 0.930948 | 1.013750 | 0.938214 | 0.922992 |
| `B03a` | 0.584059 | 1.215302 | 1.357736 | 1.450178 | 2.1270% | `3.0533 / 0.8785 / 0.7879 / 0.2897` | 0.924608 | 1.010270 | 0.935440 | 0.917613 |
| **`B05`** | **0.584096** | **1.215302** | **1.357736** | **1.450178** | **2.1467%** | **`3.0863 / 0.8785 / 0.7879 / 0.2897`** | **0.924963** | **1.010287** | **0.935140** | **0.917591** |
| `Δ (B05−B00)` | **-0.167778** | **-0.007228** | **-0.004219** | **-0.001771** | +2.1467% | — | **-0.024207** | **-0.063880** | **-0.101507** | **-0.089884** |

*(Các giá trị `Δ` tính từ số thực độ chính xác đầy đủ trong `ablation_B_details.csv` rồi làm tròn 6 chữ số thập phân.)*

### 3. Giải thích tường minh: Vì sao `B00` (`1.017312`) khác `A00` (`1.011990`) và `A09` (`1.006462`) (`DEC-014`)

**TUYỆT ĐỐI KHÔNG cộng dồn trực tiếp `delta` của Task A (`-0.005528`) và Task B (`-0.070114`)!** `A00/A09` và `B00/B05` dùng **hai bộ đặc trưng khác nhau**:

| Tiêu chí | `A00` *(repro)* | `A09` *(repro)* | `B00` *(repro)* | `B05 = C00` *(repro)* | `B00 − A00` | `B00 − A09` | `B05 − A09` |
|---|---|---|---|---|---:|---:|---:|
| Tiền xử lý dữ liệu | Raw | `A09` (`prepare_*`) | `A09` (`prepare_*`) | `A09` (`prepare_*`) | +Task A | Giống nhau | Giống nhau |
| Bộ đặc trưng | `AFeatures` (**14**) | `AFeatures` (**18**) | `BasicFeatures` (**7**) | `BasicFeatures` (**7**) | −7 cột | **−11 cột** | −11 cột |
| Làm sạch (`clean_fn`) | `None` | `None` | `None` | `B05` (`B01+B03a`) | Giống | Giống | +`B05` |
| `rmsle` (`eval_mask`) | 1.011990 | 1.006462 | **1.017312** | **0.947198** | **+0.005322** | **+0.010850** | -0.059264 |
| `rmsle_all_rows` | 1.058077 | 1.052721 | 1.067771 | 1.165051 | +0.009694 | +0.015050 | +0.112330 |
| `M0` (Điện) | 0.738156 | 0.735591 | 0.751874 | 0.584096 | +0.013718 | +0.016282 | -0.151495 |
| `M1` (Nước lạnh) | 1.222273 | 1.217244 | 1.222530 | 1.215302 | +0.000258 | +0.005286 | -0.001942 |
| `M2` (Hơi nước) | 1.364239 | 1.351877 | 1.361955 | 1.357736 | -0.002285 | +0.010078 | **+0.005859** |
| `M3` (Nước nóng) | 1.454837 | 1.445240 | 1.451950 | 1.450178 | -0.002887 | +0.006710 | **+0.004939** |

*(Trên bảng lịch sử Windows: `B00 − A00 = +0.005321`, `B00 − A09 = +0.010854`.)*
- Trên cùng dữ liệu `A09`, `B00` quay về `BasicFeatures` (7 cột) nên **bỏ rơi 11 cột** (`year_built`, `floor_count`, 5 cột thời tiết `cloud_coverage`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_direction`, `wind_speed`, và 4 cờ `*_missing`), làm xấu cả 4/4 meter (`+0.010850`).
- Hệ quả hạ nguồn: ngay cả sau khi làm sạch, **`B05` (`0.947198`, 7 cột) vẫn kém `A09` (`1.006462`, 18 cột) trên `M2` (`+0.005859`) và `M3` (`+0.004939`)** cho đến khi Task C khôi phục đủ 18 cột của Task A.
- Vì vậy, **`B05` (`0.947198` masked, `1.165051` all-rows) = `A09 + B05 + BasicFeatures` là mốc baseline tích hợp `C00` chính thức** cho Task C (`DEC-014`).

### 4. Đối soát số dòng bị loại của `B05`: Full 12 tháng 2016 vs 4-fold Outer Train (`Δ = 0`!)

| Meter | Tổng dòng train | `B01` loại | `B03a` loại | `B05` Full-12m loại (`%`) | `B05` 4-Fold Outer-Train `[F0, F1, F2, F3]` | `sum(folds) / 3` vs Full-12m |
|---:|---:|---:|---:|---:|---|---:|
| `0` | 12,060,910 | 348,560 | 368,252 | **372,241** (`3.0863%`) | `[241,646, 292,761, 284,543, 297,773]` | `372,241.00` (**Δ = 0**) |
| `1` | 4,182,440 | 0 | 36,741 | **36,741** (`0.8785%`) | `[27,185, 21,985, 26,716, 34,337]` | `36,741.00` (**Δ = 0**) |
| `2` | 2,708,713 | 0 | 21,343 | **21,343** (`0.7879%`) | `[16,967, 13,790, 13,106, 20,166]` | `21,343.00` (**Δ = 0**) |
| `3` | 1,264,037 | 0 | 3,662 | **3,662** (`0.2897%`) | `[2,827, 2,793, 3,218, 2,148]` | `3,662.00` (**Δ = 0**) |
| **Tổng** | **20,216,100** | **348,560** (`1.7242%`) | **429,998** (`2.1270%`) | **433,987** (**`2.1467%`**) | **sum `1,301,961 / 60,648,300` (TB `325,490.25`/fold)** | **`433,987.00` (Δ = 0, khớp lịch sử!)** |

*Kiểm chứng quan trọng:* Dù về lý thuyết việc ngắt chuỗi tại `dt != 1h` có thể cắt đôi một đợt tắt HVAC dài ở ranh giới tháng validation thành đoạn `<= 168h`, thực nghiệm trên đủ năm 2016 dưới `SITE_ZERO_STRICT` ghi nhận **0 dòng sai lệch** giữa chạy từng fold 9 tháng (`sum/3`) và chạy toàn bộ 12 tháng trên cả 4/4 meter!

#### Phân bổ tỷ lệ loại (%) của `B05` theo 16 Site × 4 Meter *(tổng `433,987 / 20,216,100 = 2.1467%`; `—` là site không có meter)*

| Site | `M0` (%) | `M1` (%) | `M2` (%) | `M3` (%) | Tổng Site (%) | Số dòng bị loại |
|---:|---:|---:|---:|---:|---:|---:|
| **0** | **38.37%** | 0.00% | — | — | **32.37%** | 348,560 |
| **1** | 0.00% | — | — | **1.59%** | 0.30% | 1,676 |
| 2 | 0.00% | 0.00% | — | 0.00% | 0.00% | 0 |
| 3 | 0.00% | — | — | — | 0.00% | 0 |
| 4 | 0.00% | — | — | — | 0.00% | 0 |
| 5 | 0.00% | — | — | — | 0.00% | 0 |
| **6** | 0.00% | **6.89%** | 0.00% | — | **1.69%** | 11,302 |
| **7** | 0.00% | 0.00% | 0.12% | 0.00% | 0.03% | 121 |
| 8 | **0.00%** *(bảo vệ 24h)* | — | — | — | 0.00% | 0 |
| **9** | **2.19%** | **2.06%** | **2.08%** | — | **2.12%** | 56,763 |
| **10** | 0.00% | **6.71%** | — | 0.02% | **1.29%** | 5,320 |
| 11 | 0.00% | 0.00% | — | 0.00% | 0.00% | 0 |
| 12 | 0.00% | — | — | — | 0.00% | 0 |
| 13 | 0.00% | 0.00% | 0.00% | — | 0.00% | 0 |
| **14** | 0.03% | **0.40%** | **0.45%** | **0.40%** | 0.27% | 6,868 |
| **15** | 0.00% | 0.00% | **0.68%** | 0.00% | 0.19% | 3,377 |
| **Tổng Meter** | **3.09%** *(372,241)* | **0.88%** *(36,741)* | **0.79%** *(21,343)* | **0.29%** *(3,662)* | **2.15%** | **433,987** |

### 5. Kiểm tra cô lập hồ sơ `smoke` *(KHÔNG so trực tiếp với full — `32` tòa, `608,203` dòng, `n_estimators=30`, `threads=2`)*

| Profile | `exp_id` | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `decision` | `runtime_min` | `peak_ram_gib` |
|---|---|---:|---:|---:|---|---:|---:|
| `smoke` | `B00` | 1.166465 | 1.294941 | 0.000000 | baseline | 0.074 | 0.3685 |
| `smoke` | `B01` | 1.032697 | 1.482048 | -0.133768 | accept | 0.063 | 0.4023 |
| `smoke` | `B03a` | 1.032616 | 1.481983 | -0.133849 | accept | 0.066 | 0.4521 |
| `smoke` | `B05` | 1.032697 | 1.482048 | -0.133768 | accept | 0.067 | 0.4764 |

*(Trên slice smoke, `B05` loại `23,745 / 270,590` dòng `M0` = `8.78%` và giữ `100.00%` `64,817 / 64,817` dòng bước ngày Site 8.)*

![Tổng hợp ablation lịch sử Task B và heatmap tỷ lệ loại theo Site x Meter](figures/B_ablation_and_removal.png)
*Hình B6 (`B_ablation_and_removal.png`, `2301×883`, 150 DPI — Phạm vi: **Historical 9-run `B00–B05`** trên full `20.2M` dòng): So sánh RMSLE các quy tắc làm sạch và phân bố tỷ lệ bị loại của `B05`; bản tái lập tích hợp khớp `0.000000` trên `B00`, `B03a`, `B05`.*

![So sánh Heatmap tòa x ngày trước và sau làm sạch B05](figures/B_before_after_heatmap.png)
*Hình B7 (`B_before_after_heatmap.png`, `2383×2684`, 150 DPI — Phạm vi: full `20.2M` dòng): So sánh trực quan heatmap tòa × ngày trước và sau `B05` — mảng lỗi Site 0 `M0` và các sọc outage đồng loạt biến mất, trong khi số `0` mùa vụ `M1–M3` và bước ngày `24h` Site 8 được bảo toàn.*

---

## Phương án chọn và lý do

Chốt **`B05` (`B01 + B03a`: lỗi điện Site 0 `< 2016-05-21` + đồng loạt về `0` toàn site `SITE_ZERO_STRICT`)** làm mặc định của `src/cleaning.py: make_clean_mask(train_df)` và làm **mốc baseline tích hợp `C00` (`0.947198` masked / `1.165051` all-rows)**:

1. **Cải thiện vượt trội, đồng đều cả 4/4 meter và 4/4 fold:** Chỉ loại **`2.1467%`** (`433,987` dòng), `B05` giảm `rmsle` từ **`1.017312` xuống `0.947198` (`-0.070114`)** — `M0 -0.167778`, `M1 -0.007228`, `M2 -0.004219`, `M3 -0.001771`.
   - *Vì sao `rmsle_all_rows` tăng `+0.097280` (`1.067771 → 1.165051`)?* Hoàn toàn hợp lý về mặt toán học: sau khi bỏ đoạn lỗi toàn `0` của Site 0 `< 2016-05-21` khỏi tập train, mô hình dự đoán phụ tải điện thực dương cho Site 0 thay vì học thuộc `0`, nên sai số trên `348,560` dòng lỗi (bị loại khỏi `eval_mask`) tăng lên, còn trên `19,867,540` dòng sạch (`eval_mask`) giảm cực mạnh.
2. **Lý do minh bạch chọn `B05` (`0.947198`) thay vì `B03a` (`0.947184`):**
   - `B03a` nhỉnh hơn `B05` chỉ **`-0.000014`** (`M0`: `0.584059` vs `0.584096`, `Δ = +0.000038` unrounded; `M1, M2, M3` trùng khít 100%) — nhỏ hơn **`35×`** ngưỡng `0.0005` (`significant_0005 = False`, nhiễu thống kê).
   - `B03a` chỉ xóa `== 0`, nên để sót **`3,989` dòng** (`3,983` dòng chạy thử `> 0` + `6` dòng `0.0` của `building_id = 45` tối `2016-05-20`) ngay bên trong cửa sổ lỗi Site 0. Ghép tường minh `B01 + B03a` dọn sạch 100% đoạn lỗi, nhất quán hoàn toàn với `eval_mask` và miền phân bố của tập test 2017–2018.
   - So với `B03b` (`0.947580`, `<= 120h`), `B03a` (`<= 168h`) tốt hơn trên cả `M1–M3` vì bắt trọn các đợt outage 5–7 ngày mà vẫn bảo vệ nguyên các pha tắt HVAC dài nhiều tuần ở Sites 10/11/13/15.
3. **Bảo vệ dữ liệu hợp lệ:**
   - Số `0` mùa vụ `M1–M3` được bảo toàn nhờ chặn `max_duration_hours = 168h` và tắt hoàn toàn xóa chuỗi `0` theo tòa.
   - Bước cập nhật ngày `24h` ở Site 8 `M0` (`91.86%` số dòng) được bảo vệ 100% (`0.00%` bị loại).
4. **Vì sao loại Quy tắc 2 (`B02a/b`) và Quy tắc 4 (`B04a/b`) — bài học khi validation giữ nguyên:**
   - **Flatline (`B02a`, `B02b`):** Dù `B02a` giảm tổng `rmsle` (`-0.029338`) nhờ vô tình xóa một phần đoạn `0` Site 0, nó làm **xấu cả `M1, M2, M3`** (`1/4` meter tốt → `reject`) và `M0` (`0.679305`) vẫn kém `B01` (`0.588268`) tới **`+0.091037`**. Ngay cả `B02b` (chỉ cắt hằng số dương `>= 168h`, không xóa số `0`) cũng làm xấu tổng thể **`+0.005662`** (`1/4` meter tốt). Nguyên nhân: các tòa treo hằng số hoặc tắt nhiều tháng xuất hiện ở **cả train lẫn validation giữ nguyên**; xóa chúng khỏi train khiến mô hình mất mức nền thực của tòa đó.
   - **Hampel 7d trên `log1p` (`B04a`, `B04b`):** Làm xấu **0/4 meter** ở cả hai ngưỡng (`B04a`: `+0.002525`, loại `0.33%`; `B04b` cực chặt chỉ loại `0.01%` gai dương: `+0.000489`). Dưới validation không làm sạch, các đỉnh phụ tải thực đóng góp sai số bình phương lớn — cắt đỉnh khỏi train gây thiên lệch dưới-ước lượng (under-prediction).

---

## Khác gì so với báo cáo khóa trước

| Khía cạnh | Báo cáo khóa trước | Thiết kế tích hợp của Task B |
|---|---|---|
| Phạm vi meter | Chỉ làm sạch điện (`meter 0`) | EDA, ngưỡng và ablation đầy đủ cho **cả 4 loại meter** (`0, 1, 2, 3`) |
| Xử lý số `0` | Xóa mọi chuỗi `0 >= 48h`, xóa mọi số `0` của tòa "luôn chạy" | **Loại bỏ** ngưỡng `0 >= 48h` theo tòa; bảo vệ số `0` mùa vụ `M1–M3` bằng phát hiện **outage đồng loạt cấp site** kèm trần `<= 168h` và bảo vệ bước `24h` Site 8 |
| Xử lý đột biến & flatline | Lọc IQR toàn cục theo tòa (dễ xóa đỉnh mùa vụ) | Cài đặt **Hampel 7 ngày thời gian thực trên `log1p`** và **flatline ngắt tại `dt != 1h`**, kiểm chứng định lượng trên CV validation giữ nguyên rồi thẳng thắn **từ chối** khi không cải thiện điểm |
| Tái lập & kiểm toán | Chạy rời một lần, không kiểm chứng ranh giới fold | Vector hóa `< 3s/fold`, tái lập khớp **`0.000000`** trên `B00/B03a/B05`, tái sinh `ablation_B_details.csv`, chứng minh `Δ = 0` giữa 4-fold và full 12 tháng, giải mã chính xác 6 dòng `building_id = 45` |

---

## Hạn chế, việc chưa làm

1. **Đột biến kéo dài nhiều tháng chưa được loại:** Các bất thường dài hạn như `M2` `building_id = 1099` (Site 13, `max 21.9M` suốt T3–T6, `3,067h`) hay `M1` `building_id = 778` (Site 6, `max 880k` suốt T9) vẫn nằm trong train sau `B05`. Việc xóa chúng có xu hướng làm xấu 4-fold CV theo tháng (vì T3–T6 rải đều cả 4 fold), dù có thể hữu ích cho test 2017–2018.
2. **Nguy cơ lý thuyết cắt đoạn tại ranh giới tháng CV (`dt != 1h`):** Ngắt chuỗi ở `dt != 3600s` là bắt buộc để chống rò rỉ xuyên fold, nhưng trên nguyên lý có thể cắt một pha tắt HVAC `> 168h` ở ranh giới tháng validation thành mẩu `<= 168h` (bị loại trong CV nhưng giữ khi train full 2016). Trên năm 2016 thực tế, sai lệch ròng bằng **`0` dòng**, nhưng rủi ro này vẫn cần kiểm tra nếu thay đổi `frac_thresholds` hoặc bộ chia fold.
3. **Nhiễu nhỏ ở giai đoạn chuyển mùa:** Một phần nhỏ trong `6.89%` (Site 6 `M1`), `6.71%` (Site 10 `M1`) và `1.59%` (Site 1 `M3`) là các đợt `<= 168h` giao mùa khi `>= 90%` tòa đồng loạt về `0`. Dù CV cả `M1` (`-0.007228`) và `M3` (`-0.001771`) đều cải thiện rõ, có thể kết hợp thêm điều kiện `air_temperature` trong nghiên cứu sau.
4. **Hành vi `B02a/b`, `B03b`, `B04a/b` chưa chạy lại trên ARM64:** Đã giữ nguyên kết quả lịch sử đầy đủ; `B05b` (`B01 + B03b`) trong `ABLATION_REGISTRY` chưa chạy.
5. **Tương tác với mô hình tuyến tính (Task D) và đặc trưng mới (Task C):** Ablation Task B chạy trên `BasicFeatures` + `BasicModel` (LightGBM). Với `Ridge` (nhạy ngoại lai hơn cây quyết định), `DEC-013` yêu cầu baseline `D03` **vẫn dùng `B05` (`use_hampel=False`)**; mọi thử nghiệm Hampel/clipping cho `Ridge` phải tách thành thí nghiệm có kiểm soát riêng (`D03b`).

---

## Đề xuất thay đổi hợp đồng

*(Tuân thủ `DEC-003`: không sửa `src/config.py` hay `src/common.py`; mọi quy ước được khóa trong `DECISIONS.md`.)*

1. **Giữ nguyên `eval_mask` và nguyên tắc không bao giờ làm sạch validation/test** để bảo đảm công bằng tuyệt đối khi so sánh giữa các task.
2. **Ghi rõ mối quan hệ baseline `B00` vs `B05 (= C00)` (`DEC-014`):** Quy định `ablation_B_details.csv` là đầu ra bắt buộc (đã tái sinh đủ 28 cột) và gắn thẻ tường minh `b00_vs_c00_relation` để tránh nhầm `B00` (chưa làm sạch) với `A09` (`AFeatures` 18 cột) hay `C00` (`B05` đã làm sạch).
3. **Ràng buộc `use_hampel=False` cho baseline `Ridge` (`DEC-013`):** Cho phép thử `use_hampel=True` hoặc cắt cực trị cho `Ridge` *chỉ* dưới dạng thí nghiệm bổ sung tách biệt (`D03b`), không đổi ngầm quy tắc làm sạch theo từng mô hình.
4. **Bắt buộc in log tỷ lệ loại khi train full 2016 (`scripts/train.py` / `scripts/predict.py`):** Đối chiếu tự động với mốc đã xác minh `433,987 / 20,216,100` (`2.1467%`: `M0 3.0863%`, `M1 0.8785%`, `M2 0.7879%`, `M3 0.2897%`) để bảo đảm toàn vẹn trước khi suy luận `41,697,600` dòng test.
