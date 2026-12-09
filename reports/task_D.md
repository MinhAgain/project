# Task D: Mô hình hóa, Tinh chỉnh Siêu tham số và Kết hợp Mô hình

> **Dữ liệu & đặc trưng đầu vào:** Toàn bộ tập train thật Kaggle `ashrae-energy-prediction` (`20,216,100` dòng, 4 loại meter, `1,449` tòa nhà trên 16 site), qua pipeline đóng băng **`A09`** (`prepare_weather` → `add_weather_features` → `prepare_building` → `build_base`), làm sạch **`B05`** (chỉ chạy trên tập train ngoài: loại `433,987` dòng/năm = **`2.1467%`**, **không bật Hampel** theo `DEC-013`), và tập đặc trưng **`C07`** (`results/selected_features.json`: **`52` cột**, `[C01, C02, C03, C04]`, `categorical_cols = ["building_id", "site_id", "primary_use_code"]`).
> **Giao thức & tính trung thực độ đo (`DEC-006`, `DEC-011`, `DEC-024`):** 4-fold cross-validation theo tháng `fold_id = (month - 1) % 4` (`F0={1,5,9}`, `F1={2,6,10}`, `F2={3,7,11}`, `F3={4,8,12}`, `SEED=42`), giữ nguyên `src/config.py` và `src/common.py` **100% nguyên văn** (`DEC-003`). Mọi độ đo chính là **pooled OOF RMSLE** trên `eval_mask` (`19,867,540` dòng hợp lệ; loại `348,560` dòng lỗi điện Site 0 `< 2016-05-21`). Gắn nhãn tách bạch: **`reference_cv`** (không early stopping trên val), **`selection_cv`** (có outer-val early stopping hoặc fit trọng số trên cùng OOF — *có thiên lệch lạc quan nhẹ*), **`cross_fitted_blend_over_selection_cv_oof` / `selection_cv_cross_fitted_weights`** (trọng số đơn hình được cross-fit ở **tầng 8** trên OOF `selection_cv` — khử độ lạc quan fit trọng số same-OOF, **KHÔNG** phải fully nested independent CV; xem *8-Layer Non-Nested Dependency Disclosure* bên dưới), và **`DIAGNOSTIC`** (`independent = false` cho holdout `T1–9 → T10–12`).
> **Chính sách phần cứng & nộp bài (`DEC-010`, `DEC-022`):** Apple M1 Pro (`8P+2E`, `16.0 GiB` RAM), `threads = 6`, tuần tự theo `(meter, fold)`, `n_jobs = 1` cho Optuna (**0 song song lồng nhau**), mọi phiên đều dưới trần mềm **`6.5 GiB` RSS** (tối đa `6.2427 GiB`). Tổng `data/cache/` sau Phase 04: **`5.0035 GiB`** (`5.7467 GiB` sau Phase 05, `<= 25.0 GiB`). Trạng thái Kaggle: **`NOT SUBMITTED`**.
> **Truy xuất nguồn (Provenance):** `results/ablation_D.csv` (7 cột), `results/ablation_D_details.csv`, `results/best_params.json`, `results/ensemble_weights.json`, `results/cv_results.csv`, `results/ablation_pipeline{,_details}.csv`, `results/temporal_eval.{csv,json}`, `results/error_analysis_full.json`, `results/error_by_{meter,site,primary_use,month}.csv`, `artifacts/manifests/D0{0..6}_full.json`, `artifacts/manifests/optuna_{lgbm,catboost}_standard_trials.json`. Mốc nền cục bộ Phase 00–07 (offline commit `4f00d556`, `pipeline_code_fingerprint = 44e442cf9b7f...`): **`G4/G5/G6: PASS`** (`#56`, `#62`, `#69`; tổng **`G0–G11: 12/12 PASS`**). Đối chiếu nhánh `yuhmad`: **`R09-01–R09-07: PASS` (`7/7`)**, **Phase 11 `Q11-01–Q11-11: PENDING QA`**. *(Tái lập `DEC-022` bằng `python -m scripts.evaluate --profile full --weight-prune-threshold 0.005`; mặc định CLI giữ `0.0` theo `DEC-P09-06`.)*

---

## Vấn đề (kèm số liệu EDA)

Sau Phase 02, `C07` (`52` cột) với `BasicModel` (`LGBMRegressor` cố định `300` cây, `num_leaves = 63`, `colsample_bytree = 1.0`, không early stopping) đạt mốc nền **`D00 = C07 = 0.837973`** (`M0: 0.499047`, `M1: 1.087972`, `M2: 1.190159`, `M3: 1.333137`), nhưng còn **5 thách thức mô hình hóa chính**:

1. **Thiếu công suất & điều chuẩn đồng nhất cho 4 meter có bản chất khác hẳn nhau:** `300` cây cố định quá nhỏ cho bài toán `52` đặc trưng tương quan (nhất là tải nhiệt `M1` `4.18M`, `M2` `2.71M` và `M3` `1.26M` dòng — nơi `C07` từng kém `C02` `+0.004253` trên `M2` do không có `colsample_bytree`). Ngược lại, `M0` (`12.06M` dòng, điện phụ tải nền ổn định) cần kiểm soát overfitting khác với `M1–M3`.
2. **Đa dạng họ mô hình trên phần cứng giới hạn `16 GiB` RAM CPU:** Cần triển khai **đủ 3 họ mô hình độc lập** theo hợp đồng (`LightGBM`, `CatBoost`, `Ridge`) mà không tràn RAM:
   - **`CatBoost` CPU** trên `~8.75M` dòng `M0`/fold với `building_id` độ phân giải cao (`1,449` nhãn) có nguy cơ chạy hàng giờ nếu giữ mặc định `max_ctr_complexity = 4` và `border_count = 254`.
   - **`Ridge` tuyến tính** trên `~9M × (~1,500+)` sau one-hot encoding sẽ tràn bộ nhớ tức thì nếu bị dense hóa (`float64` dense `> 100 GiB`!).
3. **Thiên lệch sớm của outer-val early stopping trên `X_val` chưa gắn mặt nạ (`eval_mask`):** Theo `common.run_cv`, `X_val` truyền vào `model.fit` giữ nguyên **100% dòng**, bao gồm `348,560` dòng lỗi `0.0` ở Site 0 `M0 < 2016-05-21` (nằm trong `F0` T1/T5 và `F1` T2). Mô hình `M0` hội tụ quá nhanh trên dữ liệu sạch có thể bị **dừng sớm giả tạo** vì sai số tăng trên vùng `0.0` lỗi đó.
4. **Rủi ro overfitting trọng số ensemble & chi phí thừa từ nhiễu số học `SLSQP`:** Tối ưu trọng số trên cùng ma trận OOF (`selection_cv`) gây lạc quan nhẹ (`DEC-006`). Đồng thời, `scipy.optimize.minimize(SLSQP)` sinh các trọng số dư `~1e-18` (ví dụ `4.39e-18`) và trọng số `Ridge` `~0.001` trên `M1/M2`: nếu coi mọi `w > 0` là hoạt động sẽ ép chạy `18` mô hình/fold (`~8.5` giờ cho ablation toàn pipeline).
5. **Đánh giá sai số phân tầng & khoảng cách ngoại suy thời gian:** Modulo-4 CV cho phép `month`/`dayofyear` nội suy giữa các tháng liền kề trong năm 2016; cần bổ sung holdout **`T1–9 → T10–12` (`DIAGNOSTIC`)**, ablation **Leave-One-Component-Out (LOCO)** toàn pipeline, và phân tích phần dư theo site / `primary_use` / tháng / từng chuỗi `(building_id, meter)`.

---

## Các phương án đã thử

### 1. Kiến trúc 3 họ mô hình & lớp `EnsembleModel` (`src/models.py`, `0` dòng sửa sau `G4-code PASS`)

Tất cả các lớp tuân thủ **`DEC-018`** (hỗ trợ đồng thời constructor 0 tham số `Model()` cho `common.run_cv` nguyên văn và `Model(meter=m)` / `Model.for_meter(m)` cho cấu hình riêng theo meter; lưu/nạp nguyên tử `fsync + os.replace`; ném `ValueError` khi gặp `NaN/±inf` qua `assert_finite_predictions`, tuyệt đối không thay bằng `0`):

1. **`LGBMModel` (`D01` default, `D04` Optuna-tuned):** Cây lá bất đối xứng (leaf-wise GBDT), xử lý native categorical (`building_id`, `site_id`, `primary_use_code` mã hóa số nguyên không âm `high_sentinel=False`, `max_v + 1` để tránh phình histogram). Mặc định `D01`: `n_estimators = 2000`, `learning_rate = 0.05`, `num_leaves = 63`, `min_child_samples = 50`, `subsample = 0.8`, `subsample_freq = 1`, `colsample_bytree = 0.8`, `reg_alpha = 0.1`, `reg_lambda = 1.0`, `early_stopping_rounds = 50`, `n_jobs = 6`.
2. **`CatBoostModel` (`D02` default, `D05` Optuna-tuned):** Cây đối xứng (oblivious trees) giảm phương sai và tạo đa dạng mạnh với leaf-wise LightGBM; xử lý native `int32` categoricals với target-statistic nội bộ có hoán vị (`high_sentinel=True` `INT32_MAX`, `allow_writing_files = False` để không tạo thư mục `catboost_info/`).
   - **Thăm dò tốc độ CPU trước khi chạy full (`M0` fold 0: `tr = 8,747,613`, `va = 3,071,651`, `52` cột, `depth=6, bc=128, ctr=1, lr=0.08, thread_count=6`):**
     - Chuẩn bị dữ liệu + `FeatureBuilder`: `12.5s` (`RSS = 2.34 GiB`).
     - `50` vòng: **`44.50s`** (`0.890s/vòng`), `rmsle = 0.756309`, peak `3.60 GiB`.
     - `100` vòng: **`84.24s`** (`0.842s/vòng`), `rmsle = 0.716762`, peak `3.79 GiB`.
     - Tốc độ thuần gia tăng: **`(84.24 − 44.50) / 50 = 0.795 s/vòng`** (`~4.76s` khởi tạo) → chốt ngân sách `D02` là `iterations = 400, lr = 0.10, depth = 6, border_count = 128, max_ctr_complexity = 1, l2_leaf_reg = 5.0, random_strength = 1.0, bagging_temperature = 0.5, es = 50` (thực tế chạy **`31.78` phút**).
3. **`RidgeModel` (alias `Ridge = RidgeModel`, `DEC-008` — `D03`):** Mô hình tuyến tính điều chuẩn L2 (`alpha = 10.0`, `solver = "lsqr"`, `max_iter = 1000`, `tol = 1e-4`, `predict_chunk_size = 1,000,000`). Pipeline **thuần thưa (`float32 csr_matrix`)** dùng `OneHotEncoder(handle_unknown="ignore", sparse_output=True)` + điền trung vị & chuẩn hóa fit trên train; **0 lời gọi `.toarray()`/`.todense()`** (đã được bảo vệ bởi monkeypatch anti-densification test trong `tests/test_models.py`). **KHÔNG bật Hampel filter** (`use_hampel = False`, tuân thủ chặt `DEC-013`).
4. **`EnsembleModel` (`D06`):** Tổ hợp tuyến tính trong **không gian `log1p`** trên đơn hình xác suất ($w_k \ge 0,\; \sum_k w_k = 1$) tối ưu bằng SLSQP qua tích Gram phần dư theo chunk (tránh cấp phát ma trận $E^T E$ lớn). So sánh 4 chiến lược cho từng meter: *best single*, *equal-weight* (`D06_EQUAL`), *same-OOF SLSQP* (`D06_SELCV`, optimistic), và **cross-fitted out-of-fold SLSQP ở tầng trọng số thứ 8** (`D06_CF`: trọng số của fold $k$ chỉ fit trên 3 fold $j \ne k$ trên OOF `selection_cv`; chọn ensemble khi và chỉ khi `cf_rmsle < best_single_rmsle` — **không** phải nested independent CV, xem `REV-02` bên dưới). Áp dụng **làm thưa trọng số hậu kiểm `DEC-022` (`thr = 0.005`, truyền tường minh `--weight-prune-threshold 0.005` vì mặc định CLI giữ `0.0` theo `DEC-P09-06`)**: đưa các trọng số `< 0.005` về `0.0` rồi chuẩn hóa lại $\sum w_k = 1$ (`|sum - 1| <= 1e-9`), đồng thời **lưu cả trọng số thô lẫn trọng số đã cắt tỉa** trong `results/ensemble_weights.json`. *(Đính chính `DEC-P09-05`: chuỗi mô tả cũ `"unbiased"` trong trường `"selection_rule"` của hai tệp bất biến `results/ensemble_weights.json:15` & `results/ensemble_weights_smoke.json:12` đã được bác bỏ/giải trình tại `DEC-024`, không sửa JSON gốc.)*

### 2. Tinh chỉnh Optuna có giới hạn & lưu trữ bền vững trên `standard` (`5,475,543` dòng, `297` tòa, `16` site, `C07` `52` cột)

Lưu trữ SQLite bền vững tại `data/cache/standard/optuna/{lgbm,catboost}_m{0..3}.db`, chạy **tuần tự (`n_jobs = 1`)**, gài sẵn **Trial 0 (`enqueue_trial`)** bảo đảm không kém mốc nền, và **xác nhận lại trên đủ `20,216,100` dòng**:

#### Bảng sàng lọc Optuna — `D04` LightGBM *(tối đa `8` trial/m, `n_estimators = 1000`, `es = 40`, tổng `37.80` phút = `2,268.2s`, peak `2.92 GiB`)*

- **Tổng trial:** **`19` trial (`16` COMPLETE / `3` PRUNED / `0` FAIL)** — giới hạn bởi timeout `10 / 8 / 7 / 6` phút/meter; **4/4 meter** vượt mốc `t0` (`D01`).

| Meter | Timeout | Tổng / Xong / Pruned / Lỗi | Thời gian (s) | `t0` (`D01`) | Best Trial & Điểm | `Δ vs t0` | Siêu tham số tốt nhất (`full` dùng `n_estimators=3000, es=50`) |
|---|---:|:---:|---:|---:|---:|---:|---|
| `M0` | `10m` | `6 / 4 / 2 / 0` | 680.6 | 0.479571 | `t2`: **0.472900** | -0.006671 | `lr=0.0777, leaves=223, depth=16, mcs=110, sub=0.80, col=0.65, α=3.059, λ=0.201` |
| `M1` | `8m` | `3 / 3 / 0 / 0` | 636.4 | 1.019493 | `t1`: **1.006327** | -0.013166 | `lr=0.0336, leaves=175, depth=16, mcs=130, sub=0.85, col=0.55, α=3.669, λ=0.724` |
| `M2` | `7m` | `5 / 5 / 0 / 0` | 548.2 | 1.098136 | `t4`: **1.079100** | -0.019036 | `lr=0.0469, leaves=223, depth=-1, mcs=30, sub=0.90, col=0.55, α=4.413, λ=3.802` |
| `M3` | `6m` | `5 / 4 / 1 / 0` | 403.0 | 1.184257 | `t2`: **1.179056** | -0.005201 | `lr=0.0568, leaves=255, depth=16, mcs=130, sub=0.80, col=0.65, α=2.548, λ=0.176` |

*Xu hướng nhất quán:* Cả 4 meter đều chọn **cây lớn hơn (`num_leaves = 175–255` vs `63`)**, **lấy mẫu cột mạnh hơn (`colsample_bytree = 0.55–0.65` vs `0.80`)**, và **điều chuẩn L1 cao hơn (`reg_alpha = 2.55–4.41` vs `0.10`)** — phù hợp với `52` đặc trưng thời tiết có độ tương quan cao.

#### Bảng sàng lọc Optuna — `D05` CatBoost *(tối đa `5` trial/m, `iterations = 450`, `es = 35`, tổng `31.52` phút = `1,891.2s`, peak `3.90 GiB`)*

- **Tổng trial:** **`12` trial (`12` COMPLETE / `0` PRUNED / `0` FAIL)** — timeout `7 / 7 / 6 / 5` phút/meter; `t0` gài sẵn `depth=7, lr=0.10, rsm=0.80, ctr=1, l2=5.0, rs=1.0, bt=0.5`.

| Meter | Timeout | Tổng / Xong / Pruned / Lỗi | Thời gian (s) | `t0` | Best Trial & Điểm | `Δ vs t0` | Siêu tham số tốt nhất (`border_count=128`, `full` `eval-iters`) |
|---|---:|:---:|---:|---:|---:|---:|---|
| `M0` | `7m` | `2 / 2 / 0 / 0` | 568.8 | 0.496861 | `t1`: **0.486117** | -0.010744 | `d=8, lr=0.1343, rsm=0.75, ctr=1, l2=5.059, rs=0.305, bt=0.187` *(`iters=500`)* |
| `M1` | `7m` | `3 / 3 / 0 / 0` | 488.4 | 1.110422 | `t0`: **1.110422** | 0.000000 | `d=7, lr=0.1000, rsm=0.80, ctr=1, l2=5.000, rs=1.000, bt=0.500` *(`iters=700`)* |
| `M2` | `6m` | `3 / 3 / 0 / 0` | 469.3 | 1.153081 | `t0`: **1.153081** | 0.000000 | `d=7, lr=0.1000, rsm=0.80, ctr=1, l2=5.000, rs=1.000, bt=0.500` *(`iters=800`)* |
| `M3` | `5m` | `4 / 4 / 0 / 0` | 364.7 | 1.209850 | `t2`: **1.203792** | -0.006058 | `d=8, lr=0.1041, rsm=0.70, ctr=2, l2=3.574, rs=1.067, bt=0.339` *(`iters=800`)* |

*(Trần số cây xác nhận full `D05` `--eval-iters 0:500,1:700,2:800,3:800` được tính minh bạch từ tốc độ `standard` để giữ tổng thời gian ~1 giờ thay vì >2 giờ, đồng thời tăng dung lượng lá lên gấp `3.5–8×` so với `D02`.)*

---

## Kết quả (bảng ablation)

### 1. Xác minh parity `D00 == C07` (bit-exact `0.000e+00`, full `20,216,100` dòng)

- `rmsle_masked = 0.837973063965`, `rmsle_all_rows = 1.083597937122`, toàn bộ `M0–M3` (`0.499047 / 1.087972 / 1.190159 / 1.333137`) và `F0–F3` (`0.839872 / 0.894870 / 0.826640 / 0.789121`) đều khớp **`diff = 0.0`** giữa `D00_full.json` và `C07_full.json`.

### 2. Bảng ablation đầy đủ `D00–D06` — Hồ sơ `full` (`20,216,100` dòng, `19,867,540` masked)

*(Nguồn: `results/ablation_D.csv` & `results/ablation_D_details.csv`; tổng thời gian CV `D00–D06`: **`205.342` phút** = `12,320.517s`, chưa tính `69.32` phút sàng lọc Optuna `standard`.)*

| `exp_id` | Họ mô hình | `protocol_tag` | `rmsle` *(pooled OOF)* | `rmsle_all_rows` | `delta_vs_base` | `<=0` | `sig_0005` | `decision` | `runtime_min` | `peak_ram_gib` |
|---|---|---|---:|---:|---:|:---:|:---:|---|---:|---:|
| `D00` | `basic_lgbm` (300t, no ES) | `reference_cv` | 0.837973 | 1.083598 | 0.000000 | `4/4` | False | baseline | 9.4486 | 5.5437 |
| `D01` | `lgbm` default (2000t, ES50) | `selection_cv` | 0.811162 | 1.061330 | -0.026811 | `4/4` | True | **accept** | 27.7797 | 5.5437 |
| `D02` | `catboost` default (400t, d6, ES50) | `selection_cv` | 0.976574 | 1.190550 | +0.138601 | `0/4` | True | **reject** | 31.7784 | 6.1722 |
| `D03` | `ridge` sparse (`α=10`, no Hampel) | `reference_cv` | 1.087084 | 1.284187 | +0.249111 | `0/4` | True | **reject** | 26.2628 | 6.2427 |
| `D04` | `lgbm` Optuna (3000t, ES50) | `selection_cv` | 0.808523 | 1.061857 | -0.029450 | `4/4` | True | **accept** | 48.6745 | 4.7883 |
| `D05` | `catboost` Optuna (500–800t, ES50) | `selection_cv` | 0.897060 | 1.125447 | +0.059087 | `1/4` | True | **reject** | 61.2096 | 5.2041 |
| **`D06`** | **`ensemble` (`DEC-022`, `thr=0.005`)** | `selection_cv_cross_fitted_weights` | **0.802803** | **1.055476** | **-0.035170** | **`4/4`** | **True** | **accept** | **0.1884** | **2.5592** |

#### So sánh các biến thể blending (`results/cv_results.csv`) & chi tiết `M0–M3`, `F0–F3`

| `exp_id` | `protocol_tag` | `rmsle` | `rmsle_all_rows` | `M0` | `M1` | `M2` | `M3` | `F0 {1,5,9}` | `F1 {2,6,10}` | `F2 {3,7,11}` | `F3 {4,8,12}` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D00` | `reference_cv` | 0.837973 | 1.083598 | 0.499047 | 1.087972 | 1.190159 | 1.333137 | 0.839872 | 0.894870 | 0.826640 | 0.789121 |
| `D01` | `selection_cv` | 0.811162 | 1.061330 | 0.485590 | 1.047796 | 1.147399 | 1.305060 | 0.815271 | 0.862639 | 0.797956 | 0.767652 |
| `D02` | `selection_cv` | 0.976574 | 1.190550 | 0.641102 | 1.285828 | 1.327316 | 1.391220 | 0.966190 | 1.037311 | 0.967902 | 0.934159 |
| `D03` | `reference_cv` | 1.087084 | 1.284187 | 0.635589 | 1.455417 | 1.561420 | 1.611762 | 1.067846 | 1.138326 | 1.085117 | 1.057129 |
| `D04` | `selection_cv` | 0.808523 | 1.061857 | 0.496349 | 1.035293 | 1.135561 | 1.296996 | 0.818305 | 0.859827 | 0.791522 | 0.763018 |
| `D05` | `selection_cv` | 0.897060 | 1.125447 | 0.559908 | 1.194928 | 1.233622 | 1.325798 | 0.891376 | 0.954164 | 0.887586 | 0.854243 |
| `D06_EQUAL` | `selection_cv_equal_weights` | 0.858975 | 1.098114 | 0.524433 | 1.126672 | 1.203232 | 1.321377 | 0.852043 | 0.917755 | 0.851459 | 0.813522 |
| `D06_SELCV`* | `selection_cv` *(optimistic)* | 0.801895 | 1.055072 | 0.482251 | 1.033913 | 1.132870 | 1.290269 | 0.800698 | 0.855608 | 0.790188 | 0.759985 |
| `D06_CF` *(raw `#59`)* | `cross_fitted_blend_over_selection_cv_oof` | 0.802827 | 1.055493 | 0.483660 | 1.034289 | 1.133371 | 1.292546 | 0.803146 | 0.855968 | 0.790478 | 0.760600 |
| **`D06` (`D06_CF` pruned)** | `cross_fitted_blend_over_selection_cv_oof` | **0.802803** | **1.055476** | **0.483660** | **1.034224** | **1.133342** | **1.292546** | **0.803146** | **0.855968** | **0.790383** | **0.760600** |

*\*Khoảng cách lạc quan (optimism gap) ở tầng trọng số giữa same-OOF và cross-fitted: `D06_CF − D06_SELCV = +0.000909` (`0.802803 − 0.801895`). Các độ lệch cặp quan trọng: `D04 − D01 = -0.002639` (`3/4` meter: `M0 +0.010759, M1 -0.012504, M2 -0.011837, M3 -0.008064`); `D05 − D02 = -0.079515` (`4/4` meter: `M0 -0.081193, M1 -0.090900, M2 -0.093694, M3 -0.065422`); `D06 − D04 = -0.005720` (`4/4` meter); `D06 − A00 = -0.209187` (`-20.67%`).*

> **8-Layer Non-Nested Dependency Disclosure (`REV-02` / `DEC-024`):**
> `D06_CF` (`0.802803`) **CHỈ cross-fit tầng 8** (ước lượng trọng số đơn hình trên OOF `selection_cv`); **7 tầng phía trên vẫn non-nested** trên cùng 4 fold tháng năm 2016: **(1)** chọn `A00–A09` & nội suy thời tiết hai chiều *transductive* 2016–2018; **(2)** chọn luật làm sạch `B05`; **(3)** chọn `52` cột `C07`; **(4)** Optuna HPO trên `standard` dùng cùng 4 fold `F0..F3`; **(5)** early stopping chưa che `eval_mask` trên outer-val (inner-split ES `DEC-006` ở trạng thái **`DEFERRED`**); **(6)** chọn ngưỡng cắt tỉa `DEC-022` `thr = 0.005` hậu kiểm (`raw 0.802827 → pruned 0.802803`, **`Δ = -0.000023201`**); **(7)** cổng `cf_rmsle < best_single_rmsle`. Do đó `D06_CF` **KHÔNG** phải independent test score và vẫn tiềm ẩn thiên lệch chọn lọc & phụ thuộc chéo giữa các fold.

#### Số vòng dừng sớm `best_iteration` (1-based) trên 4 fold (`results/best_params.json`)

| `exp_id` | `M0` `[F0, F1, F2, F3]` (TB) | `M1` `[F0, F1, F2, F3]` (TB) | `M2` `[F0, F1, F2, F3]` (TB) | `M3` `[F0, F1, F2, F3]` (TB) |
|---|---|---|---|---|
| `D00` | `[300, 300, 300, 300]` (`300.0`) | `[300, 300, 300, 300]` (`300.0`) | `[300, 300, 300, 300]` (`300.0`) | `[300, 300, 300, 300]` (`300.0`) |
| `D01` | `[1020, 946, 1158, 848]` (`993.0`) | `[628, 2000, 2000, 2000]` (`1657.0`) | `[1999, 1354, 2000, 1236]` (`1647.25`) | `[822, 1710, 1244, 548]` (`1081.0`) |
| `D02` | `[400, 400, 400, 400]` (`400.0`) | `[400, 400, 400, 400]` (`400.0`) | `[399, 400, 400, 400]` (`399.75`) | `[391, 400, 400, 399]` (`397.5`) |
| `D03` | `null` *(tuyến tính)* | `null` *(tuyến tính)* | `null` *(tuyến tính)* | `null` *(tuyến tính)* |
| `D04` | **`[36, 175, 491, 647]`** (`337.25`) | `[1598, 3000, 3000, 3000]` (`2649.5`) | `[1612, 2336, 2696, 1496]` (`2035.0`) | `[319, 762, 599, 322]` (`500.5`) |
| `D05` | `[496, 499, 494, 500]` (`497.25`) | `[700, 700, 700, 700]` (`700.0`) | `[800, 800, 800, 800]` (`800.0`) | `[247, 800, 785, 785]` (`654.25`) |

![So sánh ablation các mô hình Task D (D00–D06)](figures/D_model_ablation.png)
*Hình D1 (`D_model_ablation.png`, `2007×782`, 150 DPI — Phạm vi: **Actual full** `20,216,100` dòng, `results/ablation_D*.csv`): Masked vs all-rows RMSLE, so sánh theo meter và thời gian chạy của `D00–D06`.*

![Heatmap RMSLE theo Mô hình x Meter và Mô hình x Fold](figures/P_meter_fold_heatmap.png)
*Hình D2 (`P_meter_fold_heatmap.png`, `1836×1083`, 150 DPI — Phạm vi: **Actual full**, `results/cv_results.csv`): Bản đồ nhiệt RMSLE trên 4 meter và 4 fold cho toàn bộ mô hình đơn và biến thể ensemble.*

### 3. Bảng trọng số Ensemble `D06`: Thô (`raw_unpruned`) vs Cắt tỉa `DEC-022` (`thr = 0.005`, `19 > 0.0` [`18 > 1e-18`] → `11` fits)

| Meter | Loại trọng số | `D01` (LGBM) | `D02` (CB) | `D03` (Ridge) | `D04` (LGBM*) | `D05` (CB*) | Active (`>0`) | RMSLE | `Δ vs Best Single` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M0`** | `raw_unpruned` CF | `0.644605` | `4.39e-18` | `2.31e-18` | `0.355395` | `3.92e-18` | `5` | 0.483660 | -0.001930 *(vs `D01`)* |
| **`M0`** | **`pruned` CF (`DEC-022`)** | **`0.644605`** | `0.000000` | `0.000000` | **`0.355395`** | `0.000000` | **`2`** | **0.483660** | **-0.001930** |
| **`M1`** | `raw_unpruned` CF | `0.239952` | `1.76e-18` | `0.001028` | `0.759020` | `0.000000` | `4` | 1.034289 | -0.001004 *(vs `D04`)* |
| **`M1`** | **`pruned` CF (`DEC-022`)** | **`0.240173`** | `0.000000` | `0.000000` | **`0.759827`** | `0.000000` | **`2`** | **1.034224** | **-0.001069** |
| **`M2`** | `raw_unpruned` CF | `0.303010` | `2.14e-18` | `0.000941` | `0.696049` | `6.28e-19` | `5` *(`4 > 1e-18`)* | 1.133371 | -0.002190 *(vs `D04`)* |
| **`M2`** | **`pruned` CF (`DEC-022`)** | **`0.303277`** | `0.000000` | `0.000000` | **`0.696723`** | `0.000000` | **`2`** | **1.133342** | **-0.002219** |
| **`M3`** | `raw_unpruned` CF | `0.209345` | `0.008976` | `0.011293` | `0.546799` | `0.223587` | `5` | 1.292546 | -0.004450 *(vs `D04`)* |
| **`M3`** | **`pruned` CF (`DEC-022`)** | **`0.209345`** | **`0.008976`** | **`0.011293`** | **`0.546799`** | **`0.223587`** | **`5`** | **1.292546** | **-0.004450** |

- **Trên `M3` (nước nóng), cả 3 họ mô hình đều đóng góp thực chất:** LightGBM `75.61%` (`D01 0.209345 + D04 0.546799`), CatBoost **`23.26%`** (`D05 0.223587 + D02 0.008976`), và Ridge **`1.13%`** (`D03 0.011293`).
- Cắt tỉa hậu kiểm `< 0.005` giảm **`19` trọng số `> 0.0` (`18` `> 1e-18`) → `11` mô hình hoạt động** (`-42.1%` vs `19` / `-38.9%` vs `18`) và cải thiện nhẹ pooled CF RMSLE **`Δ = -0.000023201`** (`0.802827 → 0.802803`) do loại nhiễu `D03` đơn fold trên `M1/M2` (`M1: -0.000065`, `M2: -0.000029`). Lệnh tái lập: `python -m scripts.evaluate --profile full --weight-prune-threshold 0.005` *(mặc định CLI là `0.0` theo `DEC-P09-06`)*.

![Trọng số ensemble theo meter và so sánh chiến lược kết hợp](figures/P_ensemble_weights.png)
*Hình D3 (`P_ensemble_weights.png`, `1798×866`, 150 DPI — Phạm vi: **Actual full**, `results/ensemble_weights.json`): Trọng số đơn hình `DEC-022` theo từng meter (`11` thành phần hoạt động) và so sánh `best single` vs `equal` vs `selection_cv` vs `cross_fitted` OOF.*

### 4. Tóm tắt Đánh giá Tích hợp (`W4-INTEGRATED-EVAL`: Conditional LOCO, Holdout `T1–9→T10–12`, Phân tích sai số)

#### 4.1 Conditional LOCO toàn pipeline (`20,216,100` dòng, `results/ablation_pipeline*.csv` — KHÔNG diễn giải nhân quả, `REV-03`)

| `exp_id` | Thành phần bỏ | Số cột | `rmsle` | `rmsle_all_rows` | `Δ vs FINAL` *(>0 = có ích)* | `M0` | `M1` | `M2` | `M3` | Meter xấu đi | `decision` | `runtime_min` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|---:|
| **`FINAL`** | *(đầy đủ A+B+C+D)* | 52 | **0.802803** | 1.055476 | 0.000000 | 0.483660 | 1.034224 | 1.133342 | 1.292546 | — | baseline | 0.1883 *(reuse)* |
| `NO_A` | Task A (data prep) | 52 | 0.807435 | 1.057038 | **+0.004631** | 0.485140 | 1.041721 | 1.143912 | 1.292874 | `4/4` | `component_helpful` | 80.8498 |
| `NO_B` | Task B (cleaning) | 52 | 0.816542 | **0.813198**† | **+0.013738** | 0.508182 | 1.044915 | 1.144254 | 1.291577 | `3/4` | `component_helpful` | 111.0313 |
| `NO_C` | Task C (features) | 7 | 0.954249 | 1.160036 | **+0.151446** | 0.604683 | 1.213918 | 1.358698 | 1.446549 | `4/4` | `component_helpful` | 18.9583 |
| `NO_D` | Task D (tuning/ens) | 52 | 0.837973 | 1.083598 | **+0.035170** | 0.499047 | 1.087972 | 1.190159 | 1.333137 | `4/4` | `component_helpful` | 9.4486 *(reuse)* |

- **Cả 4/4 biến thể có `Δ vs FINAL > 0`** (`NO_C +0.151446`, `NO_D +0.035170`, `NO_B +0.013738`, `NO_A +0.004631`). **Cấm diễn giải nhân quả:** Đây là **Conditional LOCO** (độ nhạy có điều kiện khi giữ nguyên cấu hình chọn trên `FINAL`), **không** phải đóng góp nhân quả thuần túy của từng task.
- **†Bẫy ghi nhớ trên `rmsle_all_rows` của `NO_B` (`0.813198` vs `FINAL` `1.055476`):** Trên `348,560` dòng lỗi `0.0` Site 0 `M0 < 2016-05-21`, `NO_B` (`clean_fn=None`) học thuộc `0.0` (`RMSLE = 0.592150` vs `D06 = 5.279875`); trên `eval_mask` sạch (`19,867,540` dòng), bỏ Task B làm tăng **`+0.013738`** (`M0 +0.024522`, `F0 +0.044537`; riêng `M3 -0.000969`).
- **7 điểm khác biệt giao thức giữa `FINAL` và `NO_A/B/C/D` (`REV-03` / `DEC-024`):** (1) `FINAL` dùng `cf_per_fold_w[k]` theo từng fold vs `NO_A/B/C` dùng vector trung bình cố định `selected_weights` (`cf_mean_w`); (2) `FINAL` clip `>= 0` **trước** blend vs `NO_A/B/C` clip **sau** blend; (3) `NO_A/B/C` chạy outer-val unmasked ES vs `NO_D` dùng lại `D00` cố định `300` cây không ES (`reference_cv`); (4) `NO_A` chạy rolling theo số dòng kéo giãn qua **`3,848` giờ khuyết** và fallback `isna()` giữ **`52` cột** thay vì `48`; (5) `NO_B` (`clean_fn=None`) gây ghi nhớ Site 0 (`0.592150` vs `5.279875`) và đổi điểm dừng ES `M0-F0/F1`; (6) `NO_C` chuyển siêu tham số tune cho `52` cột sang `7` cột `BasicFeatures`; (7) checkpoint `EnsembleModel` của `NO_A/B/C` ghi `best_iteration: null`.
- **Đối chứng chẩn đoán Phase 09 *(diagnostic evidence — KHÔNG phải thí nghiệm độc lập mới)*:** `FINAL@cf_mean_w = 0.801913` (`all_rows = 1.055154`, offset `-0.000890`); `NO_C (0.954249) vs AG-C00 (0.947198) = +0.007051` (thổi phồng chuyển siêu tham số); `NO_D_SINGLE_DEF = AG-D01 (0.811162) − 0.802803 = +0.008359`.

![Biểu đồ ablation toàn pipeline (Conditional LOCO: FINAL vs NO_A/B/C/D)](figures/P_pipeline_ablation.png)
*Hình D4 (`P_pipeline_ablation.png`, `1754×769`, 150 DPI — Phạm vi: **Actual full**, `results/ablation_pipeline.csv`): Độ nhạy Conditional LOCO khi loại bỏ từng task khỏi hệ thống `FINAL` (diễn giải không nhân quả theo `REV-03`).*

#### 4.2 Holdout thời gian `T1–9 → T10–12` — Nhãn **`DIAGNOSTIC`** (`independent = false`, `DEC-011`)

- Train: `T1–9` (`15,052,908` dòng thô → `B05` loại `2.7488%` còn `14,639,130` dòng); Validation: `T10–12` (**`5,163,192` dòng, giữ 100%** vì lỗi Site 0 kết thúc `2016-05-21`). **`used_early_stopping_on_val = false`** — cố định `round(mean_cv_best_iter)` (`11` fits: `M0: 993/337`, `M1: 1657/2650`, `M2: 1647/2035`, `M3: 1081/398/Ridge/500/654`) nên không nhìn trộm nhãn Q4 khi huấn luyện cây. Thời gian **`19.44` phút** (`1,166.477s`), peak **`5.3788 GiB`**.

| Nhóm | Train giữ (`B05`) | Val (`T10–12`) | Holdout RMSLE | 4-Fold CV `D06` | Khoảng cách (`Temp − CV`) |
|---|---:|---:|---:|---:|---:|
| **`ALL_METERS_POOLED`** | 14,639,130 | 5,163,192 | **1.032539** | 0.802803 | **+0.229736** |
| **`M0` *(mốc hợp đồng)*** | 8,634,159 | 3,060,976 | **0.591731** | 0.483660 | +0.108071 |
| `M1` (Nước lạnh) | 3,072,156 | 1,081,665 | 1.390007 | 1.034224 | +0.355783 |
| `M2` (Hơi nước) | 1,990,871 | 701,454 | 1.449256 | 1.133342 | +0.315914 |
| `M3` (Nước nóng) | 941,944 | 319,097 | 1.650888 | 1.292546 | +0.358342 |

*(Cảnh báo không độc lập: đặc trưng, siêu tham số, trọng số và số vòng lặp trung bình đều được chọn từ CV cả năm 2016. Khoảng cách `+0.2297` phản ánh đúng thách thức ngoại suy sang pha giao mùa thu/đông Q4 chưa thấy — trong đó riêng tháng 10 vốn đã là tháng khó nhất cả trên CV `1.0635`.)*

#### 4.3 Điểm nhấn phân tích sai số `D06` (`19,867,540` dòng masked, `2,380` chuỗi, `results/error_analysis_full.json`)

- **Phân vị phần dư trên thang `log1p`:** `|pred − y|`: `p25 = 0.0628`, **`p50 = 0.1518`**, `p75 = 0.3378`, `p90 = 0.7941`, **`p95 = 1.4686`**, **`p99 = 3.9965`**. Có dấu (`pred − y`): `p01 = -2.2230`, `p50 = -0.0157`, **`p99 = +3.5305`** (đuôi phải nặng do các giờ `0.0` đơn lẻ chưa làm sạch ở tòa cá biệt). Vùng bị loại Site 0 `M0 < 2016-05-21` (`348,560` dòng): **`RMSLE = 5.279875`** (đúng kỳ vọng vật lý).
- **Theo Site:** Khó nhất là **Site `14` (`1.2938`, `2,501,506` dòng)**, **Site `7` (`1.0939`)**, **Site `10` (`1.0526`)**, Site `9` (`1.0092`, `bias = +0.0981`); dễ nhất là **Site `4` (`0.2243`)**, **Site `3` (`0.3253`)**, **Site `12` (`0.4411`)**.
- **Theo `primary_use`:** Cao nhất **`Technology/science` (`1.0694`)**, **`Healthcare` (`0.9738`)**, `Entertainment/public assembly` (`0.8907`); thấp nhất **`Parking` (`0.3056`)**, `Religious worship` (`0.3180`), `Warehouse/storage` (`0.4083`).
- **Theo Tháng:** Cao nhất **Tháng 10 (`1.0635`, `bias = +0.1338`)** và Tháng 7 (`0.9053`, `bias = +0.0750`); thấp nhất **Tháng 2 (`0.7065`)**, Tháng 4 (`0.7116`), Tháng 3 (`0.7146`).
- **Chuỗi `(building_id, meter)` không chọn lọc thiên lệch (*worst* vs *median* vs *best*):**
  - *3 tệ nhất:* `(bldg 1021, M3, S10, RMSLE = 4.5549, n = 8,775)`, `(bldg 53, M0, S0, 4.1416, n = 207)`, `(bldg 783, M2, S6, 3.0805, n = 2,657)`.
  - *3 đại diện trung vị:* `(bldg 842, M0, S8, 0.4382, n = 7,895)`, `(bldg 1121, M2, S13, 0.4386, n = 8,784)`, `(bldg 704, M0, S5, 0.4408, n = 8,784)`.
  - *3 tốt nhất:* `(bldg 633, M0, S4, 0.0547, n = 8,780)`, `(bldg 750, M0, S6, 0.0616, n = 8,760)`, `(bldg 780, M0, S6, 0.0645, n = 8,775)`.

![Phân tích sai số và phần dư của D06 theo site, công năng, tháng và phân vị](figures/P_error_analysis_residuals.png)
*Hình D5 (`P_error_analysis_residuals.png`, `1879×1410`, 150 DPI — Phạm vi: **Actual full**, `19,867,540` dòng masked): Phân bố sai số `D06` theo site, `primary_use`, tháng và phân vị phần dư thang `log1p`. (Biểu đồ `P_feature_importance.png` được xuất ở bước sau `scripts/train.py --profile full`, xem `reports/final_report.md` Hình 11.)*

#### 4.4 Đối chiếu tóm tắt với Official Upstream `main` (`6c91f1f8`) *(Reported CV — khác phần cứng & giao thức)*

*(Tách `14` ID trùng bằng `GRP0-` [`070fa41c`, `ManhHaHuy06`], `GRP-` [`6c91f1f8`, `MinhAgain`, Windows + RTX 4060 GPU, shared same-OOF, 44 cột], `AG-` [nhánh `yuhmad`, macOS M1 Pro CPU, per-meter layer-8 CF, 52 cột], `SYN-` [dự trữ]. KHÔNG so thẳng như cùng giao thức; chi tiết đầy đủ tại `reports/final_report.md` §6.5.)*

- **Mốc neo chung:** `GRP0-C00 = GRP-C00 = AG-C00 = 0.947198` *(Task C v1 `ManhHaHuy06`: `GRP0-C03 = 0.934731`, lưu tại `archive/group_upstream_taskC_v1/`)*.
- **Task C:** `GRP-C06b` (44 cột) = **`0.864957`** vs `AG-C07` (52 cột) = **`0.837973`** (`Δ = -0.026984`, reported CV). **Không** diễn giải nhân quả tỷ số số học `85.2%` (`-0.026984 / -0.031667`): `AG-C07` giữ `month`/`dayofyear` nguyên (nội suy sắc hơn dưới CV xen kẽ modulo-4) vs upstream `GRP-C08` mượt `sin_doy/cos_doy = 0.873318`; trên Ridge chỉ lệch `-0.003636`.
- **CatBoost (Upstream GPU RTX 4060 vượt trội CPU):** `GRP-D03 = 0.904564` vs `AG-D02 = 0.976574` (`+0.072010`); `GRP-D05 = 0.864304` vs `AG-D05 = 0.897060` (`+0.032756`). Không chạy thêm CatBoost dưới Option A (`P1` trong hàng đợi `v2.0`).
- **Final Ensemble:** `GRP-D06` (shared same-OOF) = **`0.834470`** vs `AG-D06_CF` (per-meter layer-8 CF) = **`0.802803`** (`Δ = -0.031667`; tham chiếu same-OOF: `AG-D06_SELCV = 0.801895`). Holdout `T1–9 → T10–12 = 1.032539` (`M0 = 0.591731`, `DIAGNOSTIC`).

### 5. Bảng kiểm thử E2E cô lập — `SMOKE` *(KHÔNG so với full; `32` tòa, `608,203` dòng, `19` cột `C07` smoke)*

*(Nguồn: `results/ablation_D_details_smoke.csv`; `D00 = 0.965201 == C07 smoke`; `results/ablation_D.csv` không bị ảnh hưởng.)*

| Profile | `exp_id` | `protocol_tag` | `rmsle` | `rmsle_all_rows` | `delta_vs_base` | `<=0` | `decision` | `runtime_sec` | `peak_ram_gib` |
|---|---|---|---:|---:|---:|:---:|---|---:|---:|
| `SMOKE` | `D00` | `reference_cv` | 0.965201 | 1.436752 | 0.000000 | `4/4` | baseline | 7.235 | 0.6408 |
| `SMOKE` | `D01` | `selection_cv` | 0.886074 | 1.389825 | -0.079126 | `4/4` | accept | 5.492 | 0.6741 |
| `SMOKE` | `D02` | `selection_cv` | 1.045851 | 1.438981 | +0.080650 | `1/4` | reject | 5.522 | 0.8227 |
| `SMOKE` | `D03` | `reference_cv` | 1.063240 | 1.529369 | +0.098039 | `2/4` | reject | 4.800 | 1.0090 |
| `SMOKE` | `D04` | `selection_cv` | 1.069452 | 1.504054 | +0.104251 | `3/4` | reject | 8.479 | 1.0090 |
| `SMOKE` | `D05` | `selection_cv` | 0.997676 | 1.378716 | +0.032475 | `2/4` | reject | 6.689 | 1.0090 |
| `SMOKE` | `D06` | `selection_cv_cross_fitted_weights` | 0.866205 | 1.381283 | -0.098996 | `4/4` | accept | 0.465 | 0.3033 |

---

## Phương án chọn và lý do

Chốt **`D06` (`EnsembleModel` theo từng meter, trọng số cross-fitted làm thưa theo `DEC-022` `thr = 0.005`, `11` thành phần hoạt động)** với **`rmsle = 0.802803`** (`rmsle_all_rows = 1.055476`):

1. **Vượt mọi mô hình đơn trên cả 4/4 meter (`Δ_D00 = -0.035170`, `Δ_D04 = -0.005720`):**
   - `M0`: `0.483660` (giảm `-0.001930` so với `D01` tốt nhất `0.485590`).
   - `M1`: `1.034224` (giảm `-0.001069` so với `D04` tốt nhất `1.035293`).
   - `M2`: `1.133342` (giảm `-0.002219` so với `D04` tốt nhất `1.135561`).
   - `M3`: `1.292546` (giảm **`-0.004450`** so với `D04` tốt nhất `1.296996`).
2. **Giải quyết trọn vẹn hiện tượng dừng sớm kinh điển của `D04` trên `M0`:**
   - Khi chạy full 20.2M dòng, `D04` vượt mạnh `D01` trên `M1` (`-0.012504`), `M2` (`-0.011837`) và `M3` (`-0.008064`), nhưng tăng `+0.010759` trên `M0` (`0.496349` vs `0.485590`).
   - **Chẩn đoán:** Do cấu hình `M0` của `D04` học rất nhanh (`lr = 0.0777, num_leaves = 223`), trên 2 fold chứa nhiều dòng lỗi `0.0` Site 0 chưa bị che khỏi `X_val` là `F0` (`Jan, May, Sep`) và `F1` (`Feb, Jun, Oct`), RMSE unmasked bật tăng sớm khiến `D04` dừng ở chỉ **`36` cây (`0.5236` vs `D01` `0.4819` @ `1020`)** và **`175` cây (`0.5399` vs `D01` `0.5327` @ `946`)**! Ngược lại, trên hai fold ít lỗi hơn `F2` (`491` cây: `0.4934` vs `0.4981`) và `F3` (`647` cây: `0.4218` vs `0.4252`), `D04` thắng `D01`. Tổ hợp `0.6446 D01 + 0.3554 D04` khai thác đồng thời sự ổn định của `D01` và độ sắc của `D04`.
3. **Bứt phá của `D05` CatBoost (`-0.079515` vs `D02`) & giá trị đa dạng đa họ:** Dù `D02` (`0.976574`) bị underfit ở trần `400` cây depth-6, tinh chỉnh `D05` (`depth 7–8`, `rsm 0.7–0.8`, `ctr=2` trên `M3`, `500–800` cây) giảm **`-0.079515`** xuống `0.897060` (thắng `D03` `-0.190024` và **thắng `D00` trên `M3`: `1.325798` vs `1.333137`**). Nhờ sai số ít tương quan với leaf-wise LightGBM, CatBoost chiếm tới **`23.26%`** trọng số `M3` (cùng Ridge `1.13%`), đem lại mức giảm ensemble lớn nhất toàn hệ thống (`-0.004450` trên `M3`).
4. **Cơ sở của `D06_CF` vs `D06_SELCV` và `D06_EQUAL`:** `D06_EQUAL` (`0.858975`) kéo tụt điểm nặng (`+0.050452` so với `D04`) vì gán đều `20%` cho `Ridge`/`D02`. Báo cáo chọn `D06_CF` (`0.802803`) thay vì `D06_SELCV` (`0.801895`) để loại bỏ thiên lệch lạc quan tầng trọng số **`+0.000909`** (`DEC-006`) — đồng thời ghi nhận rõ 7 tầng phía trên vẫn non-nested (`REV-02`, không phải independent test score).
5. **Khép lại tiến trình `A → B → C → D`:** `A00` (`1.011990`, 14 cột) / `B00` (`1.017312`, 7 cột) → `B05 = C00` (`0.947198`) → `C07 = D00` (`0.837973`) → `D01` (`0.811162`) → `D04` (`0.808523`) → **`D06` (`0.802803`)** — giảm **`-0.209187` (`-20.67%`)** so với `A00` và **`-0.144395` (`-15.24%`)** so với `C00`!

---

## Khác gì so với báo cáo khóa trước

| Khía cạnh | Báo cáo khóa trước | Thiết kế tích hợp của Task D |
|---|---|---|
| Phạm vi meter & mô hình | Chủ yếu điện (`M0`), ít đa dạng | **Đủ 4 meter (`20.2M` dòng)** và **đủ 3 họ mô hình** (`LGBMModel`, `CatBoostModel`, sparse `RidgeModel`), tất cả tuân thủ trần `< 6.5 GiB` RAM |
| Tinh chỉnh siêu tham số | Thủ công hoặc grid hẹp | **Optuna lưu SQLite bền vững** (`standard` `5.48M` dòng, `n_jobs=1`, `31` trial `D04+D05`, gài sẵn `t0`, log cả trial pruned) + xác nhận lại trên **full `20.2M` dòng** |
| Kết hợp mô hình & tính trung thực | Trọng số cố định hoặc fit trên cùng OOF không cảnh báo | SLSQP đơn hình theo meter trong `log1p`, tách bạch **`D06_EQUAL` / `D06_SELCV` / `D06_CF`** (công bố 8 tầng non-nested `REV-02`), làm thưa **`DEC-022` (`19 > 0 / 18 > 1e-18 → 11` fits)**, gắn nhãn `selection_cv` vs `reference_cv` |
| Đánh giá toàn diện | Thiếu LOCO & phân tích phần dư sâu | Bổ sung **Conditional LOCO full 20.2M** (`FINAL` vs `NO_A/B/C/D`, không nhân quả), holdout **`T1–9→T10–12` `DIAGNOSTIC`** (số cây cố định, không nhìn nhãn Q4), và phân tích sai số không chọn lọc |

---

## Hạn chế, việc chưa làm

1. **Early stopping trên `X_val` chưa gắn `eval_mask`:** Đã gây dừng sớm ở `F0=36, F1=175` cho `D04 M0` (do giữ nguyên hợp đồng `common.run_cv` không sửa). Trong nghiên cứu tiếp theo có thể dùng **inner-split early stopping** hoặc truyền `sample_weight = eval_mask(va)` khi theo dõi metric dừng sớm.
2. **Trần số cây trên CPU cho `CatBoost` (`D05`) và `D04 M1`:** `D05` chạm trần `500/700/800` trên đa số fold `M0–M2`; `D04 M1` chạm trần `3000` cây trên `3/4` fold (`[1598, 3000, 3000, 3000]`). Tăng số cây trên GPU/CPU mạnh hơn có thể cải thiện thêm `M1` và CatBoost diversity.
3. **Số lượng trial Optuna giới hạn theo timeout:** `19` trial LGBM và `12` trial CatBoost (ví dụ `M1` LGBM `3` trial, `M0` CatBoost `2` trial) bị chặn bởi ngân sách thời gian trên laptop `16 GiB` RAM; vẫn đủ vượt `t0` trên đa số meter nhưng chưa vét cạn không gian tham số.
4. **Chưa chạy biến thể `D03b` (`Ridge + Hampel` / clipping ngoại lai `bldg 1099` `21.9M`):** Theo `DEC-013`, `D03` bắt buộc dùng `B05` (`use_hampel=False`); ảnh hưởng của `building_id 1099` lên `Ridge` vẫn là hướng kiểm chứng mở.
5. **Biểu đồ tầm quan trọng & điểm Kaggle chính thức:** `P_feature_importance.png` đã được xuất sau đó ở Phase 05 (`W5-FULL-TRAIN-PREDICT`, `G7 PASS` — xem `reports/final_report.md` Hình 11); tệp nộp bài giữ trạng thái **`NOT SUBMITTED`** (`DEC-010`).
7. **Tính non-nested của `D06_CF` (`REV-02`) & kiểm tra inner-split ES (`DEC-006`):** Cross-fitting chỉ áp dụng ở tầng 8; bước kiểm tra inner-split ES ở trạng thái `DEFERRED` dưới Option A (xem `DEC-024`).
6. **Sai số cao ở Site 14 (`1.2938`), tháng 10 (`1.0635`) và ngoại suy Q4 (`1.032539`):** Do các chuỗi dị thường đơn lẻ (`bldg 1021` `4.5549`, `bldg 53` `4.1416`, `bldg 783` `3.0805`) và chuyển mùa thu/đông chưa được lọc riêng hoặc mô hình hóa chuyển chế độ.

---

## Đề xuất thay đổi hợp đồng

*(Tuân thủ `DEC-003`: giữ nguyên **100% verbatim** `src/config.py` và `src/common.py`; mọi quyết định bổ sung đã khóa trong `DECISIONS.md`.)*

1. **Cho phép truyền `eval_mask` vào callback early stopping (hoặc inner-split ES) ở phiên bản v2:** Tránh lỗi dừng sớm `F0=36, F1=175` trên `M0` khi `X_val` chứa vùng `0.0` lỗi Site 0, đồng thời giảm thiên lệch lạc quan `selection_cv` (`DEC-006`).
2. **Chính thức hóa `DEC-022` (`prune_threshold = 0.005`) cho `EnsembleModel`:** Loại bỏ nhiễu số học `SLSQP` `~1e-18` và trọng số `< 0.5%`, luôn lưu song song `raw_unpruned_weights` và `pruned_weights` trong `ensemble_weights.json`.
3. **Cố định số cây từ CV (`round(mean_cv_best_iter)`) khi huấn luyện full 2016 (`DEC-009`) và holdout `T1–9→T10–12`:** Không bao giờ dùng nhãn validation/test để chọn điểm dừng trong bước huấn luyện cuối; tách rõ `scripts/train.py` (đóng băng `11` model + `4` preprocessor) và `scripts/predict.py` (suy luận chunk `1,000,000` dòng).
4. **Duy trì chuẩn nhãn trung thực (`reference_cv`, `selection_cv`, `cross_fitted`, `DIAGNOSTIC`, `NOT SUBMITTED`):** Tránh gộp nhầm điểm tối ưu cùng OOF (`0.801895`) với điểm cross-fitted (`0.802803`) hay điểm holdout không độc lập (`1.032539`).
