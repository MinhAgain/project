# Nhật ký các quyết định kỹ thuật (Task C & Task D)

File này ghi nhận mọi lựa chọn thiết kế quan trọng trong chế độ tự chủ để bảo đảm tính minh bạch và khả năng giải trình trước giảng viên.

---

## 0. Môi trường & Phần cứng (2026-12-09)
- **Phần cứng phát hiện:** CPU 16 luồng logic, RAM 15,63 GB (~4,4 GB trống trước khi chạy), ổ đĩa còn trống 27,22 GB, **GPU NVIDIA GeForce RTX 4060 Laptop (8 GB VRAM, CUDA 12.5)**.
- **Thư viện cài thêm:** `catboost`, `optuna` (đã có sẵn `numpy 2.5.4`, `pandas 3.1.0`, `scikit-learn 1.9.1`, `lightgbm 4.7.0`, `matplotlib 3.11.2`).
- **Quyết định quản lý RAM:** Giữ chuẩn ép kiểu nguyên gọn (`int8/int16/int32`, `float32`, `category`) tương tự `scripts/task_A.py`, chạy mỗi thí nghiệm full CV trong tiến trình Python riêng hoặc giải phóng triệt để + `gc.collect()` để không vượt RAM đỉnh.
- **Quyết định ngân sách thời gian Task D (tối đa ~6 giờ):**
  - Tận dụng GPU RTX 4060 cho CatBoost (`task_type="GPU"`, có cơ chế tự động chuyển CPU nếu thiếu VRAM/không có GPU) và CPU 16 luồng cho LightGBM (`n_jobs=-1`).
  - Chia ngân sách dự kiến: D00–D03 baseline (~45–60 phút) → Optuna tuning trên mẫu con có giới hạn thời gian (~35–45 phút tổng cho LGBM + CatBoost) → xác nhận full CV (~45–60 phút) → tối ưu trọng số ensemble trên OOF (<1 phút) → `scripts/predict.py` train toàn bộ 2016 + dự đoán test 41,7M dòng (~20–30 phút) → báo cáo & đóng gói (~5 phút). Tổng dự kiến ~2,5–3,5 giờ, an toàn dưới trần 6 giờ.

## 1. Thiết kế Task C (`src/features.py`)
- **C01 (v1 cơ sở):** 21 cột gồm phân loại (`building_id`, `site_id`, `primary_use_code`), tòa nhà (`square_feet`, `log_square_feet`, `year_built`, `floor_count`), thời gian (`hour`, `dayofweek`, `hour_of_week`), 7 cột thời tiết gốc và 4 cờ `*_missing`.
- **C02 (Vật lý thời tiết):** Độ ẩm tương đối (Magnus-Tetens, kẹp `[0, 100]`), nhiệt độ cảm nhận (Australian BOM Apparent Temperature dùng được mượt cho cả nóng lẫn lạnh), độ giờ sưởi/làm mát (`hdd`, `cdd` theo chuẩn ASHRAE $18.3^\circ\text{C} \approx 65^\circ\text{F}$).
- **C03 (Trượt quá khứ theo site):** Chỉ nhìn quá khứ (`rolling` không `center`, trên lưới giờ đều từng site từ Task A) cho `air_temperature` (`mean/min/max`) và `dew_temperature` (`mean`) với 2 bộ cửa sổ: `C03a` (`24h, 72h`) và `C03b` (`24h, 72h, 168h`).
- **C04 (Ngày lễ theo quốc gia):** Cài đặt thuật toán lịch lễ chính thức 2016–2018 bằng Python thuần (không cần thêm thư viện ngoài) cho Mỹ (`site 0, 2, 3, 4, 9, 14, 15` và **4 site ẩn danh `6, 8, 10, 13` giả định là Mỹ — ghi rõ**), Anh (`1, 5`), Ireland (`12`), Canada (`7, 11`). Xuất `is_holiday` và `is_weekend_or_holiday`.
- **C05 (Thống kê `log1p(meter_reading)` theo tòa × meter × giờ/thứ, chống rò rỉ tuyệt đối):**
  - Không dùng in-sample mean trên train vì dòng train sẽ thấy chính giá trị của nó.
  - Áp dụng **Leave-One-Month-Out (LOMO)** bên trong `fit(train_df)` cho tập train: mỗi dòng thuộc tháng $m$ chỉ nhận thống kê `(mean, std)` tính từ các tháng $m' \neq m$ trong `train_df` (mô phỏng chính xác điều kiện dự đoán tháng chưa thấy ở validation và loại bỏ cả rò rỉ tự thân lẫn rò rỉ cùng ngày!).
  - Trên tập validation và test (không dùng `df["meter_reading"]`), dùng bảng thống kê học từ toàn bộ `train_df`; tổ hợp chưa gặp trả `NaN`.
- **Ý tưởng bổ sung (tối đa 3 thí nghiệm):**
  - `C07` (Động lực thời tiết & tương tác tòa nhà): độ chênh nhiệt `air_temp_diff_1h`, `air_temp_diff_24h`, lệch so trung bình trượt `air_temp_minus_24h`, `dew_depression = T - T_d`, `sqft_per_floor = log1p(square_feet / floor_count)`, `building_age = 2016 - year_built`.
  - `C08` (Chu kỳ năm mượt thay thế `month` thô): `sin_doy`, `cos_doy` (hình sin/cos theo ngày trong năm — tránh lỗi khuyết tháng của đặc trưng `month` rời rạc trên 4-fold CV theo tháng).
- **Quyết định sau đợt đơn nhóm Task C (`C00–C05, C07, C08`):**
  - Nhóm `C03a` (trượt 24h & 72h: `0.935860`) vượt xa `C03b` (+168h: `0.940566`) → chọn cửa sổ `(24, 72)`.
  - Nhóm `C05` (LOMO target stats: `0.956499`, xấu hơn `C01` `+0.013902` ở 4/4 meter) → **loại** vì cây 300 lá bị lệch sang trung bình năm theo tòa thay vì học đường cong theo nhiệt độ/mùa.
  - Nhóm `C08` (`sin_doy, cos_doy`: `0.873318`, giảm `-0.069279` so với `C01`, 4/4 meter cải thiện mạnh) → **nhận** vì nắm bắt chu kỳ học kỳ/mùa chuyển HVAC không phân biệt được chỉ bằng nhiệt độ, đồng thời ghi chú minh bạch hạn chế nội suy trên 4-fold xen kẽ tháng trong báo cáo.
  - Chạy thêm 2 tổ hợp: `C06` (ghép đúng 4 nhóm accept `C01 + C03a + C07 + C08`) và `C06b` (`C06 + C02 + C04` để kiểm tra xem vật lý thời tiết & ngày lễ có cộng hưởng khi đã có chu kỳ năm + trượt 24/72h hay không).
  - **Kết quả chốt Task C (`C06b` thắng `C06`):** `C06` đạt `0.867432`, còn `C06b` đạt **`0.864957`** (giảm thêm `-0.002475` so với `C06`, `-0.082241` so với `C00`, 4/4 meter giảm mạnh). Chốt `C06b` (44 cột) làm mặc định v2 cho `src/features.py` và đóng gói `task_C.zip`.

## 2. Kế hoạch Task D (`src/models.py`, `scripts/predict.py`)
- Dùng đúng `FeatureBuilder` bản chốt `C06b` (44 đặc trưng, 3 cột phân loại `building_id`, `site_id`, `primary_use_code`) + `make_clean_mask`.
- Đợt 1 (`D00–D03`): chạy full 4-fold CV cho `BasicModel` (`D00`), `RidgeModel` (`D01`), `LGBMModel` (`D02`, early stopping 80), `CatBoostModel` (`D03`, GPU RTX 4060, early stopping 80) và lưu OOF `.npy`.
- Đợt 2 (Optuna tuning): tune LightGBM và CatBoost trên mẫu 1/12 rải đều (1.684.675 dòng, 4-fold CV, giới hạn 15 phút/mô hình → LGBM 7 trials trong 17,87m, CatBoost GPU 3 trials trong 16,24m), sau đó xác nhận full 20,2M-row CV (`D04`, `D05`).
- **Quyết định chốt mô hình & số cây cho train cuối (`src/models.py`):**
  - `D04` (LightGBM đã tune: `num_leaves=246, lr=0.0471, min_child_samples=115, subsample=0.860, colsample_bytree=0.662, reg_alpha=0.0294, reg_lambda=0.0156`): đạt **`0.838345`** (`-0.026612` so với `D00`, `-0.006829` so với `D02`, cải thiện 4/4 meter). Phân phối `best_iteration` qua 16 fold có trung vị **`1557`** (trung bình `1195.2` bị kéo xuống bởi fold 0 meter 0 dừng sớm ở cây 57 do đoạn 0 bất thường của site 0 vẫn còn trong tập validation chưa lọc). Đặt mặc định `n_estimators = 1557` theo trung vị CV để vững với outlier validation khi train cuối không có `X_val`.
  - `D05` (CatBoost GPU đã tune: `depth=9, lr=0.0942, l2_leaf_reg=8.961, random_strength=1.876, bagging_temperature=0.234`): đạt **`0.864304`** (giảm mạnh `-0.040260` so với `D03` mặc định `0.904564`, thậm chí vượt LightGBM trên meter 3: `1.33158` vs `1.33285`). Đặt mặc định `iterations = 1594` (đúng trung vị 16 fold CV). CatBoost chạy GPU RTX 4060 mượt (~55,6m cho full 20,2M CV, 5,77/8,19 GB VRAM) nên **không cần giảm mẫu train hay giảm cây**.
  - `D06` (Ensemble tối ưu trọng số chung cho 4 meter trên OOF bằng lưới đơn hình + SLSQP): chọn **`w = (0.7381 LGBM, 0.2619 CatBoost, 0.0000 Ridge)`**, đạt **`0.834470`** (giảm **`-0.030487`** so với `D00` và **`-0.003875`** so với mô hình đơn tốt nhất `D04`, cải thiện đồng đều **4/4 meter**, riêng meter 3 giảm tới `-0.01082`). Trọng số Ridge = `0.0` được SLSQP tự loại vì sai số tuyến tính lớn (`1.090720`); `EnsembleModel` tự bỏ qua bước fit/predict thành phần trọng số 0 để tiết kiệm RAM và thời gian.
- Đợt 3: chạy thật `scripts/predict.py` train trên toàn bộ 2016 đã làm sạch theo từng meter (không có `X_val`), dự đoán toàn bộ 41,7M dòng `test.csv` theo khối 1,5M dòng, sinh và kiểm tra `submission.csv`, sau đó vẽ hình `reports/figures/D_*.png`, viết `reports/task_D.md`, nén `task_D.zip` (không kèm `submission.csv`) và viết `reports/FINAL_SUMMARY.md`.
