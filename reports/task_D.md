# Task D: Mô hình, Tinh chỉnh Siêu tham số, Ensemble và Dự đoán cuối

> **Dữ liệu & nền tảng:** Toàn bộ 20.216.100 dòng tập train 2016 đã qua trọn vẹn pipeline **Task A** (`prepare_weather` căn múi giờ + nội suy, `prepare_building` MICE) → **Task B** (`make_clean_mask`, loại 2,15% dòng nhiễu) → **Task C** (`add_weather_features` + `FeatureBuilder` bản `C06b` gồm 44 đặc trưng số, 3 cột phân loại `building_id`, `site_id`, `primary_use_code`).
> **Giao thức đánh giá:** 4-fold CV theo tháng (`src/common.py: run_cv`), huấn luyện riêng 4 meter nhưng **dùng một bộ siêu tham số và một bộ trọng số ensemble chung cho cả 4 meter**. Độ đo chính: `rmsle` trên `eval_mask`. Chênh lệch `< 0.0005` coi là không đáng kể.

---

## Vấn đề (kèm số liệu EDA)

Mốc cơ sở `D00` (`FeatureBuilder` 44 cột + `BasicModel` cố định 300 cây LightGBM, `num_leaves=63`) đạt `rmsle = 0.864957` (khớp chính xác với `C06b`), nhưng còn tồn tại các nút thắt mô hình hóa rõ rệt:

1. **Độ chênh lệch cực lớn giữa 4 loại đồng hồ (`meter`):**
   - `Meter 0` (Điện — 12,06 triệu dòng, chiếm 59,7%): `rmsle = 0.524499` (ổn định theo chu kỳ giờ–ngày–tuần).
   - `Meter 1` (Nước lạnh — 4,18 triệu dòng): `rmsle = 1.119303` (biến động mạnh theo mùa nóng & độ ẩm).
   - `Meter 2` (Hơi nước — 2,71 triệu dòng): `rmsle = 1.224038` (có nhiều đỉnh lớn, phân phối lệch phải rất mạnh).
   - `Meter 3` (Nước nóng — 1,26 triệu dòng): `rmsle = 1.361630` (nhiễu cao và phản ứng phi tuyến với mùa lạnh).
2. **Hạn chế công suất của `BasicModel`:** 300 cây với `num_leaves=63` và không có điều chuẩn (`subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`) chưa khai thác hết tương tác bậc cao giữa `building_id` (1.449 tòa) với 41 đặc trưng thời tiết–mùa vụ–quán tính nhiệt.
3. **Nhu cầu đa dạng hóa họ mô hình (Model Diversity):** Một họ cây đơn lẻ (leaf-wise GBDT như LightGBM) có phương sai dự đoán cao trên các tháng chuyển mùa hoặc tòa nhà ít mẫu. Kết hợp với cây đối xứng (**CatBoost** — oblivious trees + mã hóa thống kê có thứ tự cho biến phân loại) và đối chiếu mô hình tuyến tính (**Ridge** trên one-hot sparse) giúp đánh giá rõ biên độ cải thiện phi tuyến và giảm phương sai qua Ensemble.
4. **Khoảng cách giữa CV (có `X_val`) và huấn luyện cuối (không có `X_val`):** Trong `run_cv`, các mô hình dùng `early_stopping` trên `X_val`; nhưng trong `scripts/predict.py` khi train trên toàn bộ năm 2016 để dự đoán 41,7 triệu dòng `test.csv` (2017–2018), không có `X_val` nên số cây tối ưu phải được chốt từ phân phối `best_iteration` của CV và đặt làm mặc định trong từng lớp mô hình.

---

## Các phương án đã thử

Toàn bộ mô hình được viết mới từ đầu trong `src/models.py` đúng giao diện mục 5 (`fit(X, y_log, categorical_cols, X_val=None, y_val=None) -> self`, `predict(X) -> np.ndarray` trên thang `log1p`), khởi tạo được **không cần tham số**, dùng chung 1 bộ tham số & trọng số cho cả 4 meter:

1. **`D00` (Mốc baseline):** `FeatureBuilder` (44 cột) + `BasicModel` (LightGBM 300 cây, `num_leaves=63`, không early stopping) + `make_clean_mask`. Lưu OOF `results/oof/D00.npy`.
2. **`D01` (`RidgeModel` — đối chiếu tuyến tính):** Tự xử lý đầy đủ bên trong lớp: thay `±inf` bằng `NaN`, điền trung vị (`SimpleImputer`), chuẩn hóa (`StandardScaler`) cho 41 cột số + mã hóa `OneHotEncoder(sparse_output=True, handle_unknown="ignore")` cho 3 cột phân loại, giải bằng `Ridge(alpha=10.0, solver="lsqr", max_iter=250, tol=1e-3)` trên ma trận thưa CSR. Lưu OOF `results/oof/D01.npy`.
3. **`D02` (`LGBMModel` mặc định):** `n_estimators=1000`, `learning_rate=0.05`, `num_leaves=127`, `min_child_samples=50`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_alpha=1.0`, `reg_lambda=5.0`, `early_stopping_rounds=80`. Lưu OOF `results/oof/D02.npy`.
4. **`D03` (`CatBoostModel` GPU mặc định):** Chạy trên GPU NVIDIA GeForce RTX 4060 (8 GB VRAM, có cơ chế tự động fallback CPU nếu thiếu VRAM/không có GPU), `iterations=1200`, `learning_rate=0.08`, `depth=7`, `l2_leaf_reg=5.0`, `one_hot_max_size=16`, `early_stopping_rounds=80`. Lưu OOF `results/oof/D03.npy`.
5. **Tinh chỉnh siêu tham số bằng Optuna (mẫu con 1/12 rải đều = 1.684.675 dòng, 4-fold CV, giới hạn 15 phút/mô hình):**
   - **LightGBM (`results/optuna_lgbm.json`, 7 trials trong 17,87 phút):** Không gian tìm kiếm: `learning_rate ∈ [0.03, 0.10]` (log), `num_leaves ∈ [63, 255]`, `min_child_samples ∈ [20, 150]`, `subsample ∈ [0.65, 1.0]`, `colsample_bytree ∈ [0.60, 1.0]`, `reg_alpha ∈ [1e-2, 10]` (log), `reg_lambda ∈ [1e-2, 20]` (log). Trial tốt nhất (Trial 0) đạt `sub_rmsle = 0.861982` với `num_leaves=246`, `lr=0.0471`, `min_child_samples=115`, `subsample=0.860`, `colsample_bytree=0.662`, `reg_alpha=0.0294`, `reg_lambda=0.0156`.
   - **CatBoost GPU (`results/optuna_catboost.json`, 3 trials trong 16,24 phút):** Không gian tìm kiếm: `learning_rate ∈ [0.06, 0.20]` (log), `depth ∈ [7, 9]`, `l2_leaf_reg ∈ [1, 20]` (log), `random_strength ∈ [0.2, 3.0]`, `bagging_temperature ∈ [0.0, 1.5]`. Trial tốt nhất (Trial 0) cho bước nhảy mạnh (`sub_rmsle = 0.889339` so với `0.922463` ở `depth=7`) với `depth=9`, `lr=0.0942`, `l2_leaf_reg=8.961`, `random_strength=1.876`, `bagging_temperature=0.234`.
6. **Xác nhận bằng Full 20,2M CV (`D04` & `D05`):**
   - **`D04` (`LGBMModel` tuned):** Dùng đúng bộ tham số Optuna tốt nhất, nâng trần `n_estimators=1600`, `early_stopping_rounds=80`.
   - **`D05` (`CatBoostModel` GPU tuned):** Dùng đúng bộ tham số Optuna tốt nhất (`depth=9`), nâng trần `iterations=1600`, `early_stopping_rounds=80`. Nhờ GPU RTX 4060 (sử dụng ~5,77/8,19 GB VRAM, 82–98% GPU), `D05` chạy trọn vẹn 100% tập train 20,2M dòng trong 55,63 phút mà **không cần lấy mẫu train hay giảm số cây**.
7. **`D06` (`EnsembleModel` tối ưu trên OOF):** Tìm **một bộ trọng số chung** `(w_lgbm, w_catboost, w_ridge)` trên đơn hình $w_i \ge 0, \sum w_i = 1$ tối thiểu hóa trực tiếp `rmsle` trên `eval_mask` của toàn bộ OOF (`D04`, `D05`, `D01`) bằng khởi tạo lưới 21×21 + tinh chỉnh `scipy.optimize.minimize(..., method="SLSQP")`.

---

## Kết quả (bảng ablation)

Toàn bộ kết quả chạy thật trên đủ 20.216.100 dòng (khớp 100% với `results/ablation_D.csv` và `results/details_D.json`):

| `exp_id` | Mô tả (`description`) | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `decision` | `runtime_min` |
|---|---|---:|---:|---:|---|---:|
| `D00` | Baseline: FeatureBuilder + BasicModel + make_clean_mask | 0.864957 | 1.104043 | 0.000000 | baseline | 13.12 |
| `D01` | RidgeModel (sparse OneHot + median impute + StandardScaler) | 1.090720 | 1.285312 | +0.225763 | reject | 12.70 |
| `D02` | LGBMModel (default params + early stopping 80) | 0.845174 | 1.088244 | -0.019783 | accept | 26.32 |
| `D03` | CatBoostModel (default params, GPU + early stopping 80) | 0.904564 | 1.131566 | +0.039607 | reject | 38.39 |
| `D04` | LGBMModel (Optuna-tuned params + early stopping 80, full CV) | 0.838345 | 1.083363 | -0.026612 | accept | 53.69 |
| `D05` | CatBoostModel (Optuna-tuned params, GPU + early stopping 80, full CV) | 0.864304 | 1.098092 | -0.000653 | reject | 55.63 |
| **`D06`** | **Ensemble (D04:0.738 + D05:0.262 + D01:0.000) shared across 4 meters** | **0.834470** | **1.078914** | **-0.030487** | **accept** | **3.77** |

### Chi tiết RMSLE theo từng loại meter và `best_iteration` CV (`results/details_D.json`)

| `exp_id` | M0 (Điện) | M1 (Nước lạnh) | M2 (Hơi nước) | M3 (Nước nóng) | Meter tốt (vs `D00`) | `best_iter` (trung vị / TB / min–max) |
|---|---:|---:|---:|---:|---:|---|
| `D00` | 0.524499 | 1.119303 | 1.224038 | 1.361630 | — | 300 (cố định) |
| `D01` | 0.639812 | 1.458855 | 1.566892 | 1.613226 | 0/4 | — |
| `D02` | 0.517846 | 1.077746 | 1.201032 | 1.344686 | 4/4 | `996` / 774.4 / 54–1000 |
| `D03` | 0.569889 | 1.163038 | 1.280893 | 1.363765 | 0/4 | `1199` / 1105.4 / 290–1200 |
| `D04` | 0.511705 | 1.068284 | 1.196508 | 1.332851 | 4/4 | **`1557`** / 1195.2 / 57–1600 |
| `D05` | 0.536871 | 1.102620 | 1.236204 | **1.331583** | 2/4 | **`1594`** / 1364.4 / 156–1600 |
| **`D06`** | **0.508359** | **1.063912** | **1.195074** | **1.320767** | **4/4** | Dùng mặc định `1557` & `1594` |

![So sánh hiệu năng tổng thể D00-D06 và RMSLE từng meter](figures/D_model_comparison.png)

![Phân tích Optuna tuning, best_iteration 16 fold, đường cong Ensemble OOF và tiến trình 4 task](figures/D_optuna_and_ensemble.png)

### Kết quả chạy thật `scripts/predict.py` và kiểm tra `submission.csv`

Đã chạy thật lệnh `python -m scripts.predict` (huấn luyện `EnsembleModel()` không có `X_val` trên toàn bộ năm 2016 đã làm sạch bằng `make_clean_mask`, sau đó dự đoán `data/raw/test.csv` theo 28 khối 1,5 triệu dòng, tổng thời gian **`53,89 phút`**, lưu tóm tắt tại `results/predict_summary.json`):

- **Huấn luyện cuối trên toàn bộ 2016 (đã lọc theo `make_clean_mask`):**
  - `Meter 0`: `11.688.669 / 12.060.910` dòng (loại `3,09%`) trong `24,11 phút`.
  - `Meter 1`: `4.145.699 / 4.182.440` dòng (loại `0,88%`) trong `7,72 phút`.
  - `Meter 2`: `2.687.370 / 2.708.713` dòng (loại `0,79%`) trong `4,82 phút`.
  - `Meter 3`: `1.260.375 / 1.264.037` dòng (loại `0,29%`) trong `2,31 phút`.
- **Kiểm tra toàn vẹn `submission.csv` (KHÔNG nộp lên Kaggle và KHÔNG đóng gói trong `task_D.zip`):**
  - Tổng số dòng dữ liệu: **`41.697.600`** == chính xác số dòng `data/raw/test.csv` (`41.697.600`).
  - Khớp `row_id`: **`True`** (liên tục tuyệt đối từ `0` đến `41.697.599`).
  - Số giá trị `NaN`: **`0`** | Số giá trị âm: **`0`** | Dung lượng file: **`713,16 MB`**.
  - Thống kê dự đoán theo từng meter (thang gốc sau `np.expm1` và kẹp $\ge 0$):
    - `Meter 0` (24.755.760 dòng): TB `171,99`, tỷ lệ bằng 0: `0,167%`, min `0,0`, max `20.863,16`.
    - `Meter 1` (8.724.960 dòng): TB `521,07`, tỷ lệ bằng 0: `4,370%`, min `0,0`, max `1.379.567,54`.
    - `Meter 2` (5.676.480 dòng): TB `8.868,39`, tỷ lệ bằng 0: `1,787%`, min `0,0`, max `25.905.502,85` *(phản ánh đúng tòa nhà tiêu thụ hơi nước siêu lớn cỡ $2 \times 10^7$ trong tập train)*.
    - `Meter 3` (2.540.400 dòng): TB `258,06`, tỷ lệ bằng 0: `6,303%`, min `0,0`, max `266.104,73`.

---

## Phương án chọn và lý do

Ta chốt **`EnsembleModel()` (`D06`)** với 1 bộ tham số và 1 bộ trọng số chung cho cả 4 meter làm mô hình cuối trong `src/models.py`:

1. **Cải thiện vượt trội và đồng đều trên cả 4/4 meter:**
   - `D06` đạt **`rmsle = 0.834470`**, giảm **`-0.030487`** so với mốc `D00` (`0.864957`) và giảm thêm **`-0.003875`** so với mô hình đơn tốt nhất `D04` (`0.838345` — gấp **7,75 lần** ngưỡng ý nghĩa `0.0005`).
   - Đáng chú ý, dù đứng đơn lẻ `D05` CatBoost (`0.864304`) kém `D04` LightGBM (`0.838345`) trên 3 meter đầu, `D05` lại **thắng `D04` trên Meter 3 (`1.33158` vs `1.33285`)** và nhờ kiến trúc cây đối xứng (oblivious trees) hoàn toàn khác cây leaf-wise của LightGBM, khi phối trộn với trọng số **`0.7381 × LGBM + 0.2619 × CatBoost`**, **`D06` đánh bại mọi mô hình đơn trên CẢ 4/4 meter**: M0 `-0.00335`, M1 `-0.00437`, M2 `-0.00143`, và đặc biệt **M3 giảm tới `-0.01082`**!
2. **Vì sao `RidgeModel` nhận trọng số `0.0000`:**
   - `D01` (`1.090720`, kém `D00` `+0.225763`) xác nhận mối quan hệ giữa tải năng lượng với `(building_id, thời tiết, chu kỳ giờ–mùa)` mang tính phi tuyến và tương tác bậc cao cực mạnh mà mô hình cộng tuyến tính không thể mô tả. Bộ tối ưu SLSQP tự đặt `w_ridge = 0.0`, và `EnsembleModel` tự bỏ qua bước fit/predict thành phần trọng số 0 giúp giảm RAM và tăng tốc suy luận.
3. **Lý do chốt số cây mặc định bằng trung vị `best_iteration` CV (`1557` cho LGBM, `1594` cho CatBoost):**
   - Trong `run_cv`, tập validation được giữ nguyên không lọc theo quy tắc hợp đồng; riêng **Fold 0 của Meter 0** chứa đoạn lỗi chuỗi 0 của Site 0 (`< 2016-05-21`) trong validation, khiến early stopping trên fold đó dừng sớm bất thường (cây 57 ở LGBM, 716 ở CatBoost) và kéo tụt giá trị trung bình (`1195.2` / `1364.4`).
   - Do đó lấy **trung vị (`median`)** của 16 fold CV (**`n_estimators = 1557`** cho `LGBMModel`, **`iterations = 1594`** cho `CatBoostModel`) vừa phản ánh đúng số cây hội tụ thực tế của đa số fold sạch, vừa bền vững với outlier validation khi train cuối trên 100% năm 2016 không có `X_val`.

---

## Khác gì so với báo cáo khóa trước

| Khía cạnh | Báo cáo khóa trước | Thiết kế của Task D (nhóm ta) |
|---|---|---|
| Phạm vi dự đoán | Chỉ dự đoán điện (`meter 0`) | Đủ **4 loại đồng hồ (`meter 0, 1, 2, 3`)** theo cấu hình hợp đồng và xuất được trọn vẹn `submission.csv` 41,7M dòng |
| Họ mô hình so sánh | Ridge, Random Forest, LightGBM | Ridge (sparse OneHot + chuẩn hóa), **LightGBM (Optuna-tuned)**, **CatBoost GPU `depth=9` (Optuna-tuned)** và **Ensemble OOF** |
| Tinh chỉnh siêu tham số | Dò thủ công / lưới nhỏ | **Optuna TPE** có ngân sách thời gian trên mẫu 1/12 (1,68M dòng) + xác nhận bắt buộc bằng **full 20,2M-row CV** |
| Cách chọn số cây & ghép cuối | Dễ lệch giữa số cây CV và train cuối | Tách rõ cơ chế early stopping khi có `X_val` và **chốt mặc định trung vị `best_iteration` CV (`1557`, `1594`)** khi train cuối không có `X_val` |
| Tổ hợp mô hình | Không có ensemble đa kiến trúc tối ưu trên OOF | Tối ưu 1 bộ trọng số chung trên OOF (`0.7381 LGBM + 0.2619 CatBoost`), giảm `-0.003875` so với mô hình đơn tốt nhất trên 4/4 meter |

---

## Hạn chế, việc chưa làm

1. **Độ lạc quan của điểm CV `0.834470` (cần nêu rõ khi báo cáo):**
   - Ba thao tác đều sử dụng thông tin từ tập validation của 4-fold CV: **(i) early stopping dựa trên `X_val, y_val`**, **(ii) tinh chỉnh siêu tham số bằng Optuna tối thiểu hóa CV RMSLE**, và **(iii) tối ưu trọng số ensemble trực tiếp trên OOF**. Cả ba yếu tố này (cộng với việc `sin_doy/cos_doy` ở Task C nội suy trên 4 fold xen kẽ tháng) khiến điểm CV `0.834470` **hơi lạc quan** so với sai số thật trên tập kiểm tra độc lập 2017–2018 (không có nested CV do giới hạn thời gian 6 giờ).
2. **Số lượng trial Optuna bị giới hạn bởi thời gian chạy CPU/GPU:**
   - Do mỗi trial trên mẫu 1/12 (1,68 triệu dòng × 4 fold × 4 meter = 16 lần fit) tốn ~2–6 phút, trong ngân sách 15 phút/mô hình, Optuna chạy được 7 trial cho LightGBM và 3 trial cho CatBoost GPU. Dù cả hai đều cải thiện rất mạnh khi xác nhận full CV (`-0.0068` cho LGBM và `-0.0403` cho CatBoost), một không gian tìm kiếm dài hơn (30–50 trial) có thể còn dư địa cải thiện thêm.
3. **Trần số cây `1600`:** Một số fold của `D04` và `D05` chạm sát trần `1600` cây (`median = 1557` và `1594`), gợi ý có thể giảm nhẹ `learning_rate` và tăng trần lên `2500–3000` cây nếu có ngân sách GPU/thời gian lớn hơn.
4. **Dùng một bộ tham số & trọng số chung cho 4 meter:** Theo yêu cầu đề bài, nhóm dùng chung `(0.7381, 0.2619, 0.0)` cho cả 4 meter; thực tế ở Meter 3, CatBoost mạnh hơn LightGBM nên trọng số tối ưu riêng cho Meter 3 sẽ nghiêng về CatBoost hơn (~0,50/0,50).
5. **Chưa nộp late submission lên Kaggle** (theo giới hạn của phiên làm việc); `submission.csv` đã được sinh thật và kiểm định đầy đủ định dạng, sẵn sàng nộp bất cứ lúc nào.

---

## Đề xuất thay đổi hợp đồng

*(Tuân thủ quy tắc: không chỉnh sửa `src/config.py`, `src/common.py`, `src/data.py`, `src/cleaning.py`.)*

1. **Lọc `eval_mask` trước khi truyền `X_val, y_val` cho early stopping ở `run_cv` (nếu có phiên bản v2 của hợp đồng):** Hiện tại `run_cv` truyền toàn bộ `va` thô (còn đoạn chuỗi 0 lỗi của Site 0 meter 0 ở Fold 0) vào `X_val, y_val`, khiến early stopping của Fold 0 dừng rất sớm (57 cây) dù khi chấm điểm cuối cùng `eval_mask` lại loại chính đoạn đó. Loại bỏ đoạn lỗi đã biết trước khi truyền `X_val` (vẫn giữ nguyên không chạm vào các dòng hợp lệ khác) sẽ làm early stopping đồng nhất với hàm mục tiêu đánh giá.
2. **Đánh giá bổ sung theo phép chia thời gian liên tiếp ở bước tổng hợp (Mục 7):** Giữ nguyên gợi ý chạy thêm phép chia khóa trước (train T1–T9, test T10–T12) để đo độ suy giảm khi dự đoán vượt ngoài khung tháng xen kẽ và đối chiếu trực tiếp hơn với kết quả khóa trước.
