# Tổng kết Hoàn thiện Dự án ASHRAE GEPIII (Task A → B → C → D)

> **Trạng thái:** **HOÀN TẤT 100% cả 4 Task (A, B, C, D)** trên toàn bộ dữ liệu thật Kaggle `ashrae-energy-prediction` (20.216.100 dòng train 2016, 41.697.600 dòng test 2017–2018, đủ 4 loại đồng hồ `meter 0–3`).
> **Tuân thủ hợp đồng:** Các file lõi `src/config.py`, `src/common.py`, `src/data.py`, `src/cleaning.py` giữ nguyên vẹn 100%; mọi con số đều chạy thật; chênh lệch `< 0.0005` coi là không đáng kể; không nộp bài lên Kaggle.

---

## 1. Bảng điểm chính toàn dự án (4-fold CV theo tháng, độ đo `rmsle` trên `eval_mask`)

### 1.1. Tiến trình giảm sai số qua 4 Task

| Giai đoạn | Thí nghiệm | Cấu hình chính | `rmsle` | `rmsle_all_rows` | $\Delta$ trong Task | Quyết định |
|---|---|---|---:|---:|---:|---|
| **Task A** *(nền)* | `A00` | Dữ liệu thô + `AFeatures` + `BasicModel` | 1.011991 | 1.058076 | 0.000000 | baseline |
| **Task A** *(chốt)* | **`A09`** | Căn múi giờ `14 − peak_utc` + lưới giờ 2016–2018 + nội suy + cờ `*_missing` + `IterativeImputer` (MICE) | **1.006458** | 1.052719 | **-0.005533** | **accept** |
| **Task B** *(mốc)* | `B00` | Dữ liệu sau Task A + `BasicFeatures` (7 cột) + `BasicModel` | 1.017312 | 1.067770 | 0.000000 | baseline |
| **Task B** *(chốt)* | **`B05`** | `make_clean_mask`: Site 0 M0 `< 2016-05-21` + chuỗi 0 đồng loạt theo site (bảo vệ 0 theo mùa M1–M3, loại 2,15% dòng) | **0.947198** | 1.165051 | **-0.070114** | **accept** |
| **Task C** *(mốc)* | `C00` | `BasicFeatures` (7 cột) + `BasicModel` + `make_clean_mask` | 0.947198 | 1.165051 | 0.000000 | baseline |
| **Task C** | `C01` | 21 cột cơ sở (tòa nhà, thời tiết + `_missing`, `log1p(sqft)`, `hour_of_week`) | 0.942597 | 1.167138 | -0.004601 | accept |
| **Task C** | `C03a` | `C01` + trượt thời tiết chỉ nhìn quá khứ `24h & 72h` | 0.935860 | 1.161727 | -0.011338 | accept |
| **Task C** | `C07` | `C01` + biến thiên nhiệt `1h/24h`, `dew_depression`, `log_sqft_per_floor`, `building_age` | 0.936607 | 1.162142 | -0.010591 | accept |
| **Task C** | `C08` | `C01` + chu kỳ năm mượt `sin_doy, cos_doy` (thay `month` rời rạc) | 0.873318 | 1.110065 | -0.073880 | accept |
| **Task C** | `C06` | Ghép nhóm nhận đơn lẻ (`C01 + C03a + C07 + C08`, 38 cột) | 0.867432 | 1.105902 | -0.079766 | accept |
| **Task C** *(chốt)* | **`C06b`** | **`C06` + `C02` (RH, feels_like, HDD, CDD) + `C04` (ngày lễ US/UK/IE/CA) — 44 cột** | **0.864957** | 1.104043 | **-0.082241** | **accept** |
| **Task D** *(mốc)* | `D00` | `FeatureBuilder` (`C06b`, 44 cột) + `BasicModel` + `make_clean_mask` | 0.864957 | 1.104043 | 0.000000 | baseline |
| **Task D** | `D01` | `RidgeModel` (sparse OneHot + điền trung vị + `StandardScaler`) | 1.090720 | 1.285312 | +0.225763 | reject |
| **Task D** | `D02` | `LGBMModel` mặc định (1000 cây, `num_leaves=127`, early stopping 80) | 0.845174 | 1.088244 | -0.019783 | accept |
| **Task D** | `D03` | `CatBoostModel` GPU mặc định (1200 cây, `depth=7`, early stopping 80) | 0.904564 | 1.131566 | +0.039607 | reject |
| **Task D** | `D04` | `LGBMModel` đã tune Optuna (`num_leaves=246, lr=0.0471`, 1600 cây) | 0.838345 | 1.083363 | -0.026612 | accept |
| **Task D** | `D05` | `CatBoostModel` GPU đã tune Optuna (`depth=9, lr=0.0942`, 1600 cây) | 0.864304 | 1.098092 | -0.000653 | reject *(đơn lẻ)* |
| **Task D** *(chốt)* | **`D06`** | **`EnsembleModel` (0.7381 × `D04` LGBM + 0.2619 × `D05` CatBoost + 0.0 × Ridge)** | **0.834470** | **1.078914** | **-0.030487** | **accept** |

> **Tổng cải thiện tích lũy từ `B00` (`1.017312`) xuống `D06` (`0.834470`):** giảm **`-0.182842`** RMSLE (~18,0% tương đối) trên cùng thang đánh giá 4-fold CV và cùng mặt nạ `eval_mask`.

### 1.2. Bảng điểm theo từng loại đồng hồ (các mốc chốt chính)

| Mốc pipeline | Tổng `rmsle` | M0 (Điện) | M1 (Nước lạnh) | M2 (Hơi nước) | M3 (Nước nóng) |
|---|---:|---:|---:|---:|---:|
| `C00` (= `B05`, 7 đặc trưng + `BasicModel`) | 0.947198 | 0.584096 | 1.215302 | 1.357736 | 1.450178 |
| `C06b` (= `D00`, 44 đặc trưng + `BasicModel`) | 0.864957 | 0.524499 | 1.119303 | 1.224038 | 1.361630 |
| `D01` (`RidgeModel` tuyến tính) | 1.090720 | 0.639812 | 1.458855 | 1.566892 | 1.613226 |
| `D04` (`LGBMModel` tuned) | 0.838345 | 0.511705 | 1.068284 | 1.196508 | 1.332851 |
| `D05` (`CatBoostModel` GPU tuned `depth=9`) | 0.864304 | 0.536871 | 1.102620 | 1.236204 | 1.331583 |
| **`D06` (`EnsembleModel` chốt cuối)** | **0.834470** | **0.508359** | **1.063912** | **1.195074** | **1.320767** |

---

## 2. Cấu hình đã chọn và lý do

### 2.1. Task C — `src/features.py` (Cấu hình `C06b`, 44 đặc trưng số, 3 cột phân loại)
- **Thành phần giữ lại:**
  1. `C01` (21 cột): Toàn bộ đặc trưng tòa nhà (`building_id`, `site_id`, `primary_use_code`, `square_feet`, `log_square_feet`, `year_built`, `floor_count`), 7 cột thời tiết + 4 cờ `*_missing` từ Task A, `hour`, `dayofweek`, `hour_of_week` (0–167).
  2. `C03a` (8 cột): Trượt **chỉ nhìn quá khứ** theo từng site trên cửa sổ **`24h` và `72h`** (`air_temperature` `mean/min/max`, `dew_temperature` `mean`). Cửa sổ `168h` (`C03b`) bị loại vì kém `C03a` `+0.0047`.
  3. `C07` (7 cột): Biến thiên nhiệt quá khứ (`air_temp_diff_1h`, `air_temp_diff_24h`, `air_temp_minus_mean24`), `dew_depression`, `log_sqft_per_floor`, `building_age`, `is_weekend`.
  4. `C08` (2 cột): `sin_doy`, `cos_doy` (chu kỳ năm mượt thay `month` rời rạc vốn bị khuyết tháng theo từng fold).
  5. `C02` (4 cột) + `C04` (2 cột): Vật lý nhiệt ẩm (`relative_humidity`, `feels_like`, `hdd`, `cdd` ngưỡng $18,3^\circ\text{C}$) và ngày lễ quốc gia 2016–2018 (`US/UK/IE/CA`, 4 site ẩn danh `6, 8, 10, 13` giả định Mỹ). Dù riêng lẻ sát ngưỡng, khi kết hợp vào `C06` chúng tạo hiệu ứng cộng hưởng giảm thêm **`-0.002475`** (`0.867432 → 0.864957`).
- **Thành phần loại bỏ:** `C05` (thống kê `log1p(meter_reading)` bằng Leave-One-Month-Out không rò rỉ) làm tăng sai số `+0.013902` trên cả 4/4 meter do cây phân nhánh quá sớm vào mức tiêu thụ trung bình năm thay vì học quan hệ với nhiệt độ/mùa.

### 2.2. Task D — `src/models.py` & `scripts/predict.py` (Cấu hình `D06` Ensemble)
- **Mô hình thành phần và siêu tham số chốt (khởi tạo 0 tham số, dùng chung 4 meter):**
  - `LGBMModel`: `n_estimators=1557` *(trung vị `best_iteration` 16 fold CV)*, `learning_rate=0.04709`, `num_leaves=246`, `min_child_samples=115`, `subsample=0.8595`, `colsample_bytree=0.6624`, `reg_alpha=0.0294`, `reg_lambda=0.0156`.
  - `CatBoostModel` (GPU RTX 4060, tự fallback CPU): `iterations=1594` *(trung vị `best_iteration` 16 fold CV)*, `learning_rate=0.09419`, `depth=9`, `l2_leaf_reg=8.961`, `random_strength=1.876`, `bagging_temperature=0.234`, `one_hot_max_size=16`.
  - `RidgeModel`: `alpha=10.0, solver="lsqr"` trên ma trận thưa OneHot + điền trung vị + chuẩn hóa (`1.090720`, đóng vai trò đối chiếu tuyến tính).
- **Trọng số Ensemble tối ưu trên OOF:** `(0.7381 LGBM, 0.2619 CatBoost, 0.0000 Ridge)`.
  - Phối trộn hai kiến trúc cây khác biệt (leaf-wise LightGBM + oblivious-tree CatBoost) giảm thêm **`-0.003875`** so với mô hình đơn mạnh nhất `D04` và **thắng mọi mô hình đơn ở cả 4/4 meter** (riêng Meter 3 giảm tới `-0.01082`).
  - Dùng trung vị (`1557`, `1594`) thay cho trung bình (`1195`, `1364`) làm số cây mặc định khi train cuối không có `X_val`, tránh bị kéo tụt bởi Fold 0 Meter 0 dừng sớm do chuỗi 0 lỗi Site 0 còn trong validation.
- **Kết quả chạy thật `scripts/predict.py` → `submission.csv`:**
  - Chạy hoàn chỉnh trong `53,89 phút` trên toàn bộ năm 2016 đã làm sạch + 28 khối `test.csv`.
  - Kiểm định đạt 100%: **`41.697.600` dòng** (khớp tuyệt đối `test.csv`), **`row_id` liên tục `0..41.697.599`**, **`0` NaN**, **`0` giá trị âm**, dung lượng **`713,16 MB`**.

---

## 3. Những gì chưa làm được và hạn chế cần ghi nhận minh bạch

1. **Điểm CV `0.834470` mang tính hơi lạc quan nhẹ:** Do 4 yếu tố cộng gộp (không dùng nested CV trong giới hạn 6 giờ):
   - Early stopping dựa trên `(X_val, y_val)` của từng fold.
   - Optuna chọn siêu tham số dựa trên CV RMSLE.
   - Trọng số ensemble tối ưu trực tiếp trên dự đoán OOF.
   - Đặc trưng `sin_doy, cos_doy` trên 4-fold xen kẽ tháng (tháng validation nằm giữa 2 tháng train cùng năm 2016) có thể nội suy tốt hơn đôi chút so với dự đoán sang năm mới 2017–2018.
2. **Chưa nộp late submission lên Kaggle** (theo giới hạn nhiệm vụ không nộp bài; tuy nhiên `submission.csv` đã sẵn sàng và kiểm định sạch).
3. **Số trial Optuna bị giới hạn thời gian:** 7 trials LightGBM (17,9m) và 3 trials CatBoost GPU (16,2m) trên mẫu 1/12 (1,68M dòng); chưa thử ngân sách lớn hơn (30–50 trials) hay nâng trần cây lên `2500–3000` với `lr` nhỏ hơn.
4. **Một bộ trọng số chung cho 4 meter:** Bắt buộc theo đề bài nên chưa tách trọng số riêng từng meter (nếu tách riêng, Meter 3 có thể gán trọng số cao hơn cho CatBoost).
5. **Chưa chạy thêm phép chia thời gian liên tiếp kiểu khóa trước** (train T1–T9, test T10–T12, chỉ điện) và ablation rút từng khối A/B/C/D ở bước tổng hợp (Mục 7 hợp đồng).
6. **Giả định 4 site ẩn danh (`6, 8, 10, 13`) là Mỹ** cho đặc trưng ngày lễ dựa trên độ lệch múi giờ Bắc Mỹ.

---

## 4. Đường dẫn đầy đủ các file bàn giao

### File nén nộp bài theo hợp đồng (Mục 6)
- Task A: `task_A.zip` *(765,2 KB)*
- Task B: `task_B.zip` *(3,91 MB)*
- Task C: `task_C.zip` *(415,8 KB — gồm `src/features.py`, `scripts/task_C.py`, `results/ablation_C.csv`, `results/details_C.json`, `reports/task_C.md`, 2 hình `C_*.png`)*
- Task D: `task_D.zip` *(gồm `src/models.py`, `scripts/predict.py`, `scripts/task_D.py`, `results/ablation_D.csv`, `results/details_D.json`, `reports/task_D.md`, 2 hình `D_*.png`; **KHÔNG kèm `submission.csv` và `results/oof/`**)*

### Mã nguồn & dự đoán
- Cố định (không sửa): `src/config.py`, `src/common.py`, `src/data.py`, `src/cleaning.py`
- Viết mới từ đầu: `src/features.py`, `src/models.py`, `scripts/task_C.py`, `scripts/task_D.py`, `scripts/predict.py`
- File dự đoán test đầy đủ (nằm tại thư mục gốc, đã thêm vào `.gitignore`): `submission.csv` *(713,16 MB, 41.697.600 dòng)*

### Kết quả thực nghiệm & báo cáo
- Bảng ablation chuẩn 7 cột: `results/ablation_A.csv`, `results/ablation_B.csv`, `results/ablation_C.csv`, `results/ablation_D.csv`
- Chi tiết từng meter & siêu tham số: `results/details_C.json`, `results/details_D.json`, `results/optuna_lgbm.json`, `results/optuna_catboost.json`, `results/predict_summary.json`
- Dự đoán out-of-fold (lưu cục bộ, không nén zip): `results/oof/D00.npy` … `results/oof/D06.npy`
- Báo cáo & nhật ký: `reports/task_A.md`, `reports/task_B.md`, `reports/task_C.md`, `reports/task_D.md`, `reports/decisions.md`, `reports/progress_CD.md`, `reports/FINAL_SUMMARY.md`
- Hình minh họa Task C & D:
  - `reports/figures/C_ablation_results.png`, `reports/figures/C_feature_insights.png`
  - `reports/figures/D_model_comparison.png`, `reports/figures/D_optuna_and_ensemble.png`

---

## 5. Câu hỏi giảng viên có thể hỏi khi bảo vệ & gợi ý trả lời

### Câu 1: Vì sao nhóm chọn độ đo RMSLE và huấn luyện trực tiếp trên `log1p(meter_reading)` với hàm mất mát RMSE?
**Trả lời:** Độ đo chính thức của Kaggle ASHRAE là $\text{RMSLE} = \sqrt{\frac{1}{N}\sum (\log(1+\hat{y}_i) - \log(1+y_i))^2}$. Khi biến đổi mục tiêu sang $z_i = \log(1+y_i)$ và tối thiểu hóa RMSE trên $z_i$, hàm mất mát huấn luyện trùng khớp tuyệt đối với độ đo đánh giá. Đồng thời, `meter_reading` trải rộng từ $0$ đến $> 2 \times 10^7$ (đặc biệt hơi nước `meter 2`), nên làm việc trên thang log giúp cân bằng sai số tương đối giữa tòa nhỏ và tòa lớn, rồi biến đổi ngược $\hat{y} = \max(0, e^{\hat{z}} - 1)$ khi xuất dự đoán.

### Câu 2: Vì sao nhóm không dùng đặc trưng `month` rời rạc mà thay bằng `sin_doy, cos_doy`, và điều này có nhược điểm gì?
**Trả lời:** Giao thức đánh giá dùng 4-fold CV theo tháng xen kẽ (Fold 0 đánh giá tháng 1, 5, 9 → tập train của Fold 0 **thiếu hẳn** các tháng 1, 5, 9). Nếu đưa `month` rời rạc (dạng phân loại), mô hình sẽ gặp nhãn chưa từng thấy trong validation; nếu để dạng số nguyên, tháng 12 và tháng 1 bị xa nhau nhất dù thực tế kề nhau. Cặp `sin_doy, cos_doy` biểu diễn chu kỳ năm mượt, liên tục, giúp giảm mạnh RMSLE `-0.069` nhờ tách được lịch học kỳ và lịch bật–tắt HVAC. Tuy nhiên, nhóm thừa nhận minh bạch rằng trên 4-fold xen kẽ tháng, `sin_doy/cos_doy` nội suy giữa hai tháng liền kề trong cùng năm 2016 nên điểm CV hơi lạc quan nhẹ so với dự đoán sang năm 2017–2018.

### Câu 3: Vì sao đặc trưng thống kê mục tiêu `C05` lại làm kết quả xấu đi (`+0.0139`) dù đã chống rò rỉ bằng Leave-One-Month-Out (LOMO)?
**Trả lời:** Nhóm cài đặt LOMO (mỗi dòng tháng $m$ trong train chỉ nhận `(mean, std)` tính từ các tháng $m' \neq m$) để đảm bảo dòng train tuyệt đối không thấy chính giá trị của nó hay cùng ngày/tuần. Dù không rò rỉ, kết quả vẫn xấu hơn `C01` trên cả 4/4 meter (`0.9565` vs `0.9426`). Lý do là `building_id` vốn đã được LightGBM tách nhánh trực tiếp dạng biến phân loại; khi thêm cột trung bình năm `bm_log_mean` có tương quan cực cao với nhãn, cây 300 vòng bị "lười" — ưu tiên tách theo mức nền cố định thay vì học tương tác giữa tòa nhà với thời tiết và mùa, khiến dự đoán ở các tháng có tải HVAC thay đổi mạnh (M1, M2, M3) bị lệch lớn.

### Câu 4: Tại sao `CatBoostModel` (`D05`, `0.8643`) đơn lẻ kém hơn `LGBMModel` (`D04`, `0.8383`) khá xa nhưng khi ghép Ensemble lại giúp giảm thêm tới `-0.003875` trên cả 4/4 meter?
**Trả lời:** Sức mạnh của Ensemble đến từ **sự đa dạng lỗi (error diversity)** chứ không chỉ độ chính xác đơn lẻ. LightGBM xây cây bất đối xứng theo lá (*leaf-wise*) nên khớp rất sắc các mẫu cục bộ nhưng có phương sai cao ở vùng ít dữ liệu; ngược lại, CatBoost xây cây đối xứng (*oblivious trees*, cùng một điều kiện tách cho mọi nút cùng tầng) kết hợp mã hóa thống kê có thứ tự cho biến phân loại `building_id`, đóng vai trò như một bộ điều chuẩn cấu trúc mạnh. Thực nghiệm cho thấy ở Meter 3 (nước nóng, ít dữ liệu và nhiễu cao nhất), CatBoost thậm chí **vượt LightGBM** (`1.33158` vs `1.33285`), và khi ghép `0.7381 LGBM + 0.2619 CatBoost`, sai số giảm đồng loạt ở cả 4 meter (riêng Meter 3 giảm `-0.01082`).

### Câu 5: Vì sao `RidgeModel` chỉ đạt `1.0907` và nhận trọng số `0.0` trong Ensemble? Nhóm chạy `Ridge` để làm gì?
**Trả lời:** `RidgeModel` đóng vai trò **mô hình đối chiếu tuyến tính** (linear baseline) để kiểm chứng mức độ phi tuyến của bài toán. Dù đã One-Hot mã hóa `building_id`/`site_id`/`primary_use_code` và chuẩn hóa đủ 41 đặc trưng thời tiết–mùa, mô hình tuyến tính chỉ học được một hệ số chung cho `air_temperature` hay `hour` trên toàn bộ 1.449 tòa nhà — không biểu diễn được việc tòa văn phòng tiêu thụ mạnh giờ hành chính còn ký túc xá tiêu thụ mạnh buổi tối, hay mỗi tòa có ngưỡng bật điều hòa khác nhau. Do sai số quá lớn (`+0.226` so với GBDT), bộ tối ưu SLSQP tự loại Ridge (`w = 0.0`), giúp giữ Ensemble tinh gọn và nhanh hơn khi suy luận.

### Câu 6: Trong `scripts/predict.py` train trên toàn bộ năm 2016 không có tập validation `X_val`, làm sao nhóm chọn số cây để không bị underfit hoặc overfit?
**Trả lời:** Trong quá trình chạy full 4-fold CV (`D04` và `D05`), nhóm ghi lại đầy đủ `best_iteration` của cả 16 lần huấn luyện (4 meter × 4 fold). Quan sát thực tế phát hiện Fold 0 Meter 0 dừng sớm bất thường ở cây 57 (LGBM) do đoạn chuỗi 0 lỗi của Site 0 (`< 2016-05-21`) vẫn nằm trong tập validation chưa lọc của `run_cv`, kéo tụt trung bình xuống `1195`. Vì vậy, nhóm chọn **trung vị (`median`)** — vốn miễn nhiễm với ngoại lệ đó — làm số cây mặc định đặt cứng trong lớp (`n_estimators = 1557` cho `LGBMModel`, `iterations = 1594` cho `CatBoostModel`) khi gọi `fit(..., X_val=None)`.

### Câu 7: Nhóm khẳng định điểm CV `0.834470` hơi lạc quan — vậy cụ thể lạc quan ở chỗ nào và cách khắc phục triệt để trong thực tế là gì?
**Trả lời:** Điểm CV chịu 3 nguồn lạc quan quen thuộc trong quy trình máy học thực tế: (1) dùng `X_val` cho early stopping (chọn vòng dừng tối ưu trực tiếp trên fold đánh giá), (2) dùng CV làm hàm mục tiêu cho Optuna chọn siêu tham số, và (3) tối ưu trọng số Ensemble trực tiếp trên mảng OOF. Để đo điểm hoàn toàn không chệch (*unbiased*), cần dùng **Nested CV** (lồng một vòng CV bên trong để early stopping/tune/chọn trọng số, và chấm điểm trên một tập hold-out tách biệt hoàn toàn) hoặc kiểm chứng thêm trên **phép chia thời gian nối tiếp** (train 9 tháng đầu, đánh giá 3 tháng cuối) và late submission Kaggle.

### Câu 8: Hệ thống của nhóm khác và cải tiến gì so với báo cáo khóa trước?
**Trả lời:** So với nhóm khóa trước (chỉ làm đồng hồ điện `meter 0`, dùng thời tiết thô chưa căn giờ, loại chuỗi 0 $\ge 48\text{h}$ đồng loạt và chỉ chạy Ridge/RF/LightGBM đơn lẻ), dự án nhóm ta: (1) giải quyết **đủ cả 4 loại đồng hồ** và xuất được `submission.csv` 41,7 triệu dòng hợp lệ; (2) tự ước lượng độ lệch múi giờ từng site từ đỉnh nhiệt độ (`14 − peak_utc`) và điền khuyết tòa nhà bằng MICE (Task A); (3) thiết kế bộ lọc làm sạch bảo vệ số 0 theo mùa hợp lệ cho nước lạnh/hơi/nước nóng thay vì cắt cứng 48h (Task B, giảm `-0.0701`); (4) bổ sung nhóm đặc trưng vật lý nhiệt ẩm, trượt thời tiết **chỉ nhìn quá khứ** 24h/72h và ngày lễ đa quốc gia (Task C, giảm `-0.0822`); và (5) tối ưu siêu tham số bằng Optuna kết hợp Ensemble đa kiến trúc LightGBM + CatBoost GPU (Task D, giảm thêm `-0.0305`).
