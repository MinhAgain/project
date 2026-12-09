# ASHRAE Great Energy Predictor III — Slide Trình chiếu Bảo vệ (18 Slides)

> **Định dạng:** Widescreen 16:9 · **Phiên bản PowerPoint đi kèm:** [presentation.pptx](presentation.pptx) (`python-pptx`) · **Nhánh:** `yuhmad` (*Personal Improved Edition — Proposed Candidate*, `DEC-P10-01`)
> **Ghi chú:** Mọi số liệu đều khớp 100% với `results/*.csv`, `results/*.json`, `artifacts/manifests/*.json`. Trạng thái Kaggle: **`NOT SUBMITTED`**. Nhánh `yuhmad` không thay thế nhánh `main` chính thức của nhóm.

---

## Slide 1 — Trang bìa
- **Tiêu đề:** Dự báo Tiêu thụ Năng lượng Tòa nhà — **ASHRAE Great Energy Predictor III**
- **Phụ đề:** Nhánh đề xuất `yuhmad` (*Personal Improved Edition — Proposed Candidate*, xây trên `MinhAgain/project@6c91f1f8`) · Pipeline đầu-cuối trên `20.22M` Train / `41.70M` Test (`4` loại công tơ)
- **KPI nổi bật:** **`0.802803`** `D06_CF` RMSLE *(tầng 8 CF trên `selection_cv` OOF, không phải nested CV; `-20.67%` vs `A00`)* · **`4/4`** Conditional LOCO `> 0` *(không nhân quả)* · **`<= 6.24 GiB`** RAM trên M1 Pro 16 GiB · **`41.70M`** dòng submission `PASS` (`NOT SUBMITTED`)
- **Thông tin nhóm (`DEC-P09-07`):** `[Chưa điền / Theo danh sách nhóm]` *(Git: `MinhAgain`, `ManhHaHuy06`, `yuhmad`)* · GVHD: `[Chưa điền / Theo danh sách lớp]` · Môn: *Nhập môn Học máy & Khai phá dữ liệu*

> **Speaker Notes:** Chào hội đồng/giảng viên. Hôm nay trình bày nhánh đề xuất yuhmad (Personal Improved Edition) của đề tài dự báo tiêu thụ năng lượng ASHRAE GEPIII, xây dựng trên repo chính thức của nhóm (MinhAgain/project@6c91f1f8, kế thừa đóng góp của MinhAgain và ManhHaHuy06; không thay thế nhánh main chính thức). Hệ thống chạy trên đủ 20.22 triệu dòng huấn luyện và 41.70 triệu dòng kiểm thử cho 4 loại công tơ, đạt D06_CF RMSLE 0.802803 (cross-fitted ở tầng trọng số thứ 8 trên OOF selection_cv, không phải independent nested CV) ngay trên Apple M1 Pro 16 GiB RAM. Trạng thái Kaggle là NOT SUBMITTED.

---

## Slide 2 — Bài toán & Quy mô Dữ liệu
- **Mục tiêu:** Hồi quy `meter_reading` theo giờ năm **2017–2018** từ lịch sử **2016** + thời tiết + metadata — **không có target lag** (`y_{t-1}`) ở test!
- **6 tệp CSV gốc (`2.4316 GiB`, symlink chỉ đọc `DEC-001`):**
  - `train.csv`: **`20,216,100`** dòng (`1,449` tòa, `16` site, **`2,380` chuỗi**)
  - `test.csv`: **`41,697,600`** dòng (đảo thứ tự timestamp theo khối site tại `row_id = 2,260,080`)
  - `weather_{train,test}`: `139,773 + 277,243 =` **`417,016`** dòng UTC (lưới đủ `420,864`)
- **4 loại công tơ (huấn luyện riêng, giữ nguyên đơn vị gốc incl. Site 0 `kBTU`):**
  - `M0` Điện: `12.06M` (`59.66%`) · `M1` Nước lạnh: `4.18M` (`20.69%`) · `M2` Hơi nước: `2.71M` (`13.40%`) · `M3` Nước nóng: `1.26M` (`6.25%`)

> **Speaker Notes:** Điểm khó của ASHRAE là 4 loại công tơ có chiều phản ứng nhiệt độ ngược nhau (nước lạnh tăng mùa hè, hơi nước/nước nóng tăng mùa đông), phạm vi từ 0 đến 21.9 triệu, và tập test dài trọn 2 năm không có lịch sử tiêu thụ nên tuyệt đối không dùng target lag.

---

## Slide 3 — Độ đo RMSLE, Giao thức CV & Mặt nạ `eval_mask`
- **Độ đo chính:** $\text{RMSLE} = \sqrt{\frac{1}{N}\sum(\ln(1+\hat{y}_i) - \ln(1+y_i))^2}$
  - Huấn luyện MSE trên `y_log = log1p(y)`; đảo `clip(expm1(pred_log), 0, None)` (nghiệm Bayes đúng, **không** cộng `½σ²`).
  - Tính **pooled OOF RMSLE** trên toàn bộ dòng (không trung bình cộng 4 fold).
- **CV cố định (`src/common.py` nguyên văn `DEC-003`):** 4-fold theo tháng `fold_id = (month - 1) % 4` (`F0={1,5,9}`, `F1={2,6,10}`, `F2={3,7,11}`, `F3={4,8,12}`, `SEED=42`).
- **`eval_mask`:** Chỉ loại `(site_id == 0) & (meter == 0) & (timestamp < 2016-05-21)` (**`348,560` dòng**; chấm **`19,867,540` dòng**). Không bao giờ xóa dòng validation/test.
- **Quy tắc `DEC-004`:** `ACCEPT` iff `delta < 0` **và** `>= 3/4` meter `<= 0.0` (kèm cờ `significant_0005`). Nhãn trung thực: `reference_cv` / `selection_cv` / `selection_cv_cross_fitted_weights` *(tầng 8 CF — không nested)* / `DIAGNOSTIC`.

> **Speaker Notes:** Nhấn mạnh hai điểm kỷ luật: giữ nguyên 100% file config.py và common.py của hợp đồng, và tách bạch nhãn giao thức để giảng viên thấy rõ chỗ nào có early stopping hay cross-fitting.

---

## Slide 4 — Kiến trúc Pipeline Đầu-Cuối
- ![Sơ đồ kiến trúc pipeline (minh họa)](figures/P_pipeline_architecture.png)
- **4 mô-đun ghép nối sạch:** `Task A` (`data.py`) → `Task B` (`cleaning.py`) → `Task C` (`features.py`) → `Task D` (`models.py`) + `pipeline.py` / `evaluation.py`.
- **Lưu ý hình:** *Sơ đồ minh họa kiến trúc (`[ILLUSTRATIVE DIAGRAM]`, không phải dữ liệu thực nghiệm).*

> **Speaker Notes:** Pipeline phân tầng rõ quyền sở hữu file, kết nối qua cache Parquet theo meter và file cấu hình đóng băng selected_features.json, best_params.json, ensemble_weights.json.

---

## Slide 5 — EDA & 4 "Cái bẫy" Dữ liệu Quan trọng
- ![Thiếu metadata, thời tiết & bẫy DEC-020](figures/E_missingness_metadata_weather.png)
- **Bẫy 1 — Mưa-rỗng (`DEC-020`):** `precip_depth_1_hr` có **`0` giá trị `0.0`** trên Sites **7 & 11 (`90.4%` NaN)** và **Site 15 (`77.7%` NaN)** → giờ khô mã hóa là `NaN`!
- **Bẫy 2 — Thiếu metadata theo site:** `year_built` thiếu `53.42%` (8 site 100%), `floor_count` thiếu `75.50%` (9 site 100%).
- **Bẫy 3 — Bước ngày `24h`:** Site 8 `M0` có **`91.86%`** dòng đứng yên đúng `24h`.
- **Bẫy 4 — Số `0` mùa vụ:** `M1` mùa đông `27.87%` (S11 `67.2%`), `M3` hè `39.29%` — tắt HVAC hợp lệ!

> **Speaker Notes:** Phát hiện DEC-020 rất đáng chú ý: ở Sites 7, 11, 15, mọi giờ khô đều là NaN nên nội suy tuyến tính sẽ nối thành số dương giả. Do đó giữ lại cờ precip_depth_1_hr_missing là bắt buộc.

---

## Slide 6 — Task A: Căn Múi giờ, Lưới Giờ & MICE (`A09`)
- ![Căn chỉnh múi giờ và độ nhạy PEAK=14 vs 15](figures/E_timezone_alignment.png)
- **Múi giờ (`DEC-012`):** `offset = 14 - peak_utc` — **16/16 site bất biến** giữa 2016, 2017–2018 & gộp. `PEAK=15` đẩy ngược Sites `0, 1, 4, 5, 8, 12`.
- **Lưới `420,864` dòng (`26,304h/site`) & `DEC-017`:** Xử lý **85 site-hour** dịch biên (`77` dropped `2015-12-31`, `79` kéo từ `weather_test`, `85` tail `2018-12-31` forward-fill). *Giả định `transductive`, không phải online causal!*
- **Nội suy vòng tròn** `(sin, cos)` cho `wind_direction` + **4 cờ `*_missing`** (`A03` trước interp `Δ=0.0`, `A08` sau interp **`-0.000281`**!).
- **MICE `IterativeImputer` & bug `sklearn 1.5.2`:** Né lỗi `keep_empty_features=True` suy biến về mean bằng lọc `active_cols` → bit-exact `8/8`.
- **Kết quả full:** `A00` **`1.011990`** → **`A09` `1.006462`** (**`-0.005528`**, `4/4` meter; `M2 -0.0124`, `M3 -0.0096`).

> **Speaker Notes:** Nhấn mạnh tương tác giữa nội suy và cờ missing (A03 vs A08) và việc nhóm phát hiện bug thật của scikit-learn 1.5.2 để giữ parity khớp từng bit.

---

## Slide 7 — Task B: Làm sạch Dị thường (`B05 = C00`)
- ![So sánh ablation Task B & tỷ lệ loại](figures/B_ablation_and_removal.png)
- **Chốt `B05 = B01 + B03a` (chỉ trên outer train):** loại **`433,987 / 20,216,100` (`2.1467%`)** — `M0 3.09%, M1 0.88%, M2 0.79%, M3 0.29%` (`0` lệch biên tháng giữa 4-fold & full 12 tháng!).
- **Vì sao `B05` (`0.947198`) thay `B03a` (`0.947184`)?** Lệch `+0.000014 << 0.0005`; `B05` dọn sạch `3,989` dòng sót ở Site 0 (`3,983` dương + **`6` dòng `0.0` của `bldg 45` lúc `2016-05-20 18..23h`**).
- **Loại bỏ trung thực:** Flatline (`B02a/b`) & Hampel (`B04a/b`) làm xấu validation giữ nguyên (`0/4–1/4` meter).
- **Cảnh báo `DEC-014`:** `B00` (`1.017312`) > `A09` (`1.006462`) vì `BasicFeatures` (`7` cột) vs `AFeatures` (`18` cột) — **không cộng `Δ` A + B!** Tái lập khớp **`0.000000`**!

> **Speaker Notes:** Chỉ loại 2.15% dữ liệu train nhưng giảm RMSLE tới -0.070114 trên cả 4 meter, đồng thời bảo toàn 100% số 0 mùa vụ M1-M3 (nhờ trần <=168h) và 100% bước ngày 24h của Site 8.

---

## Slide 8 — Task C: Thiết kế 52 Đặc trưng & Chống Rò rỉ (`G3 PASS`)
- **4 nhóm được chọn (`C07 = 52` cột, `results/selected_features.json`):**
  - `BASE` (`7`) + `C01` (`+15` metadata, thời tiết & **4 cờ `*_missing`** `DEC-020`)
  - `C02` (`+12` lịch, `hour_of_week`, LUT `sin/cos` **nhận biết năm nhuận `366/365`**)
  - `C03` (`+7` **Magnus–Tetens RH**, **Steadman BoM AT**, `DPD`, **`hdd/cdd_hourly` `°C·h` @ `18.3 °C`**, `wind_dir_{sin,cos}`)
  - `C04` (`+11` **rolling `24h/72h` chỉ quá khứ `center=False`, `ddof=0`**, tính trước khi chunk test)
- **Loại ngày lễ quốc gia (`DEC-019`):** CSV gốc có **0** cột `country/city/lat/lon` → không gán nhãn suy đoán.
- **Hybrid `FeatureBuilder` (`DEC-007`) — Gate `G3: PASS` (`27/27` test, `0` lỗi):**
  - Rule 0 (AST): `transform*` **0** truy cập `meter_reading`.
  - LOMO tường minh **`mask = (block_ids != b)`** + phương sai 2 lượt (thắng nhiễu **`+1e9`** với **`0.0` diff**!).
  - **BLAKE2b 32-byte** chỉ băm khóa + `hmac.compare_digest`; `freeze_for_inference()` / `__getstate__()` xóa `6/6` key tạm.

> **Speaker Notes:** Đây là điểm mạnh kỹ thuật lớn của nhóm: không suy luận train mode từ sự có mặt của meter_reading, không dùng phép trừ total - block (dễ triệt tiêu float64), và vượt 27/27 test rò rỉ độc lập với sai khác 0.0 từng bit.

---

## Slide 9 — Task C: Kết quả `C00–C07` & Phát hiện `C06` LOMO
- ![Ablation đặc trưng Task C](figures/C_feature_ablation.png)
- **`C00 == B05 = 0.947198`** (khớp 12 chữ số `0.000e+00`) → **`C07 = 0.837973`** (**`-0.109225`**, `4/4` meter; **`-0.004944` vs `C02`**, `3/4`).
- **Sắc thái `C02` (`-0.104281`):** Bắt mùa vụ thật **nhưng** modulo-4 CV cho phép `month/dayofyear` nội suy giữa hai tháng kề nhau → cần holdout `T1–9→T10–12`.
- **Vì sao `C05` (`+0.024228`) & `C06` (`+0.034367`) bị `REJECT`?**
  - `C06` LOMO sạch: phạt tăng **đơn điệu theo mùa vụ** — **`M0 +0.0010 << M1 +0.0356 < M2 +0.0607 < M3 +0.1253`** do dịch chuyển trung bình mùa ngược dấu + `te_bldg_log_count` lệch `ln(9/8) ≈ +0.1178`! *(Target encoding ngây thơ có rò rỉ sẽ đánh lừa CV!)*

> **Speaker Notes:** Kết quả C06 là bài học khoa học rất đắt giá: không phải bug, mà chính vì LOMO hoàn toàn sạch nên nó bộc lộ tương quan ngược dấu khi giữ ra tháng đỉnh mùa đông/hè.

---

## Slide 10 — Task D: 3 Họ Mô hình & Optuna (`D00–D05`)
- ![So sánh mô hình Task D](figures/D_model_ablation.png)
- **3 họ mô hình độc lập (`52` cột `C07`, `B05` **không Hampel** `DEC-013`):**
  - `D00` (`BasicModel` 300t, `reference_cv`): `0.837973` *(khớp `C07` `0.0`)*
  - `D01` (`LGBMModel` default ES): **`0.811162`** (`-0.026811`, `4/4`, giải quyết dip `M2`!)
  - `D02` (`CatBoost` d6/400t, probe `0.795s/iter`): `0.976574` → **`D05` tuned**: **`0.897060`** (**`-0.079515`**, **thắng `D00` ở `M3`: `1.3258` vs `1.3331`**!)
  - `D03` (`Ridge` thưa **`csr_matrix float32`**, `lsqr`, peak `6.24 GiB`): `1.087084`
  - **`D04` (`LGBMModel` Optuna ES):** **`0.808523`** (`-0.029450` vs `D00`, `-0.002639` vs `D01`, `3/4` meter!)
- **Optuna SQLite trên `standard` (`297` tòa nguyên vẹn, `n_jobs=1`):** `D04` `19` trial (`16/3/0`) + `D05` `12` trial (`12/0/0`).
- **Chẩn đoán kinh điển `D04 M0`:** Dừng sớm ở **`F0=36, F1=175` cây** vì `X_val` **chưa che Site 0 zeros** (`F2=491, F3=647` thắng `D01`!).

> **Speaker Notes:** Giải thích nhanh chẩn đoán D04 M0: không phải Optuna overfit mà vì lr=0.0777, num_leaves=223 học quá nhanh trên dữ liệu sạch, khiến RMSE trên vùng 0.0 lỗi chưa bị che trong X_val bật tăng sớm ở fold 0 và 1.

---

## Slide 11 — Ensemble `D06`, `DEC-022` & Công bố Non-Nested (`REV-02`)
- ![Trọng số ensemble theo meter](figures/P_ensemble_weights.png)
- **So sánh 4 chiến lược (không gian `log1p`, đơn hình $w \ge 0, \sum w = 1$):**
  - `D06_EQUAL`: `0.858975` *(thất bại vì chia đều cho `Ridge`/`D02`)*
  - `D06_SELCV` *(same-OOF, lạc quan)*: `0.801895` *(optimism gap `+0.000909`)*
  - `D06_CF_RAW` thô (`19 > 0` / `18 > 1e-18`): `0.802827` → **`D06_CF` pruned (`DEC-022`, `thr=0.005`, `11` fits): `0.802803`** (**`Δ = -0.000023201`**; tái lập CLI `--weight-prune-threshold 0.005`)
- **Thắng mô hình đơn trên `4/4` meter (`Δ_D04 = -0.005720`):**
  - `M0`: `0.6446 D01 + 0.3554 D04` (`0.483660`) · `M1`: `0.2402 D01 + 0.7598 D04` (`1.034224`) · `M2`: `0.3033 D01 + 0.6967 D04` (`1.133342`)
  - **`M3` (đủ cả 3 họ!):** LGBM **`75.61%`** + CatBoost **`23.26%`** + Ridge **`1.13%`** (`1.292546`, **`-0.004450`**!)
- **Lưu ý 8 tầng non-nested (`REV-02` / `DEC-024`):** Cross-fitting **chỉ áp dụng ở tầng 8** (trọng số đơn hình trên OOF `selection_cv`). **7 tầng trên vẫn non-nested** (A00–A09 + interp transductive, B05, C07 52 cột, Optuna `standard` cùng 4 fold tháng, outer-val ES chưa che mask [inner-ES `DEFERRED`], cắt tỉa hậu kiểm `thr=0.005`, cổng `cf < best_single`) → `D06_CF` **KHÔNG** phải independent test score. *(Erratum `DEC-P09-05`: chuỗi cũ `"unbiased"` trong `results/ensemble_weights*.json` bất biến đã được đính chính tại `DEC-024`.)*

> **Speaker Notes:** Trên M3, sự đa dạng giữa leaf-wise LightGBM (75.61%), oblivious CatBoost (23.26%) và Ridge (1.13%) đem lại mức giảm -0.004450. DEC-022 (thr=0.005, truyền tường minh --weight-prune-threshold 0.005) cắt 19 trọng số >0.0 (18 >1e-18) xuống 11 fits, cải thiện nhẹ Δ = -0.000023201 (0.802827 -> 0.802803). Cần công bố minh bạch theo REV-02: D06_CF KHÔNG phải fully nested independent CV — cross-fitting chỉ khử tầng 8 (optimism gap +0.000909 so với D06_SELCV = 0.801895), còn 7 tầng phía trên (A00–A09 transductive interp, B05, C07, Optuna standard cùng 4 fold tháng, outer-val unmasked ES, cắt tỉa hậu kiểm thr=0.005, và cổng cf_rmsle < best_single_rmsle) đều non-nested.

---

## Slide 12 — Conditional LOCO Toàn Pipeline (`REV-03`, Không Nhân Quả)
- ![Ablation toàn pipeline Conditional LOCO](figures/P_pipeline_ablation.png)
- **Full `20.22M` dòng Conditional LOCO (`211.08m`, peak `5.37 GiB`) — độ nhạy có điều kiện, KHÔNG diễn giải nhân quả:**

| Biến thể | `rmsle` | `rmsle_all_rows` | `Δ vs FINAL` | Xếp hạng |
|---|---:|---:|---:|---|
| **`FINAL`** | **0.802803** | 1.055476 | `0.000000` | baseline |
| `NO_C` (bỏ Task C) | 0.954249 | 1.160036 | **+0.151446** (`4/4`) | **#1** |
| `NO_D` (bỏ Task D) | 0.837973 | 1.083598 | **+0.035170** (`4/4`) | **#2** |
| `NO_B` (bỏ Task B) | 0.816542 | **0.813198**† | **+0.013738** (`3/4`) | **#3** |
| `NO_A` (bỏ Task A) | 0.807435 | 1.057038 | **+0.004631** (`4/4`) | **#4** |

- **†Bẫy `all_rows` của `NO_B`:** Trên `348,560` dòng lỗi Site 0, `NO_B` học thuộc `0.0` (`RMSLE = 0.592150` vs `D06 = 5.279875`)!
- **Đối chứng chẩn đoán Phase 09 *(7 điểm lệch giao thức, `REV-03` — 0 retrain)*:** `FINAL@cf_mean_w = 0.801913` (`all_rows = 1.055154`, offset `-0.000890`) · `NO_C 0.954249 vs AG-C00 0.947198` (**`+0.007051`**, chuyển HPs 52→7 cột) · `NO_D_SINGLE_DEF = AG-D01 0.811162 − 0.802803 = +0.008359`. *(Các điểm lệch khác: pre- vs post-blend clip, ES vs 300t không ES, `NO_A` rolling số dòng qua `3,848h` khuyết + `isna()` 52 cột, `best_iteration: null`.)*

> **Speaker Notes:** Đổi tên chuẩn thành Conditional LOCO theo REV-03: 4/4 biến thể đều tăng RMSLE khi rút khỏi FINAL, nhưng TUYỆT ĐỐI không diễn giải Δ là đóng góp nhân quả thuần túy vì tồn tại 7 điểm lệch giao thức (trọng số fold-specific vs fixed mean, clip trước vs sau blend, unmasked ES vs 300 cây D00 không ES, NO_A rolling theo số dòng qua 3,848 giờ khuyết + isna() 52 cột, NO_B ghi nhớ Site 0 0.592150 vs 5.279875 kéo all_rows = 0.813198, NO_C chuyển HPs 52 cột sang 7 cột làm tăng +0.007051 so với chính AG-C00 0.947198, và metadata best_iteration: null). Đối chứng chẩn đoán FINAL@cf_mean_w = 0.801913 (lệch -0.000890) giữ nguyên chiều và thứ hạng; NO_D_SINGLE_DEF = +0.008359.

---

## Slide 13 — Đánh giá Theo Thời gian (`T1–9 → T10–12`, `DIAGNOSTIC`)
- ![Heatmap RMSLE theo meter & fold](figures/P_meter_fold_heatmap.png)
- **Giao thức (`DEC-011`):** Train `T1–9` (`14.64M` sau `B05`) → Val `T10–12` (**`5,163,192` dòng, 100%**). **`used_early_stopping_on_val = false`** (số cây cố định `round(mean_cv_best_iter)`). Nhãn **`DIAGNOSTIC` (`independent = false`)**.

| Lát cắt | Holdout RMSLE | 4-Fold CV `D06` | `Temp − CV` |
|---|---:|---:|---:|
| **`ALL_METERS_POOLED`** | **1.032539** | 0.802803 | **+0.229735** |
| **`M0` (mốc hợp đồng)** | **0.591731** | 0.483660 | +0.108071 |
| `M1 / M2 / M3` | `1.3900 / 1.4493 / 1.6509` | `1.0342 / 1.1333 / 1.2925` | `+0.316..+0.358` |

- **Lý do gap `+0.2297`:** Ngoại suy sang Q4 chưa thấy (`month/dayofyear` không nội suy được) + Tháng 10 khó nhất (`1.0635`).

> **Speaker Notes:** Chúng tôi báo cáo trung thực khoảng cách +0.229735 của holdout Q4. Khi train mô hình cuối trên đủ 12 tháng 2016, mô hình có thấy trọn 4 mùa nhưng vẫn chịu rủi ro dịch chuyển thời tiết giữa 2016 và 2017–2018.

---

## Slide 14 — Phân tích Sai số & Phần dư (`D06`)
- ![Phân tích sai số D06](figures/P_error_analysis_residuals.png)
- **Phần dư `log1p` (`19.87M` dòng, `2,380` chuỗi):**
  - `|err|`: **`p50 = 0.1518`**, `p95 = 1.4686`, `p99 = 3.9965`.
  - Có dấu: `p01 = -2.2230`, `p50 = -0.0157`, **`p99 = +3.5305`** *(đuôi phải từ giờ `0.0` đơn tòa chưa lọc)*.
- **Phân tầng nổi bật:**
  - Site tệ: **`S14 (1.2938)`**, `S7 (1.0939)`, `S10 (1.0526)` vs tốt: `S4 (0.2243)`, `S3 (0.3253)`.
  - Công năng tệ: **`Technology/science (1.0694)`**, `Healthcare (0.9738)` vs tốt: `Parking (0.3056)`.
  - Tháng tệ: **`Tháng 10 (1.0635, bias +0.1338)`** vs tốt: `Tháng 2 (0.7065)`.
- **Không chọn lọc thiên lệch:** Tệ `bldg 1021 (4.5549)` · Trung vị `bldg 727/1289/1361 (0.441–0.442)` · Tốt `bldg 633 (0.0547)`.

> **Speaker Notes:** Hơn một nửa dự đoán có sai số tuyệt đối trên log <= 0.15 (tương đương ~16%), chứng tỏ phần lớn RMSLE 0.8028 đến từ một đuôi nhỏ các chuỗi dị thường như building 1021 hay chuyển mùa tháng 10.

---

## Slide 15 — Tầm quan trọng Đặc trưng (Full-2016)
- ![Top-20 đặc trưng quan trọng](figures/P_feature_importance.png)
- **Top-5 tổng thể** *(chuẩn hóa `100%/meter`, `10` GBDT hoạt động)*:
  1. `building_id` (`41.66%`) · 2. `square_feet` (`14.06%`) · 3. **`apparent_temperature` (`5.07%`)** · 4. `site_id` (`4.77%`) · 5. `sqft_per_floor` (`3.48%`).
- **Xác nhận vật lý HVAC theo meter:**
  - `M0` (điện): `building_id (39.29%)`, `square_feet (33.01%)`, `log_square_feet (6.34%)`.
  - `M1` (làm lạnh): **`apparent_temperature` đứng #2 (`15.15%`)**!
  - `M2` (hơi nước) & `M3` (nước nóng): **`air_temp_roll_mean_{24h,72h}`** vào Top-3/4 (`M3 72h = 5.43%`, `M2 24h = 4.61%`).

> **Speaker Notes:** Biểu đồ feature importance xác nhận trực tiếp vật lý tòa nhà: tải lạnh bị chi phối mạnh bởi nhiệt độ biểu kiến (tích hợp độ ẩm), còn tải sưởi bị chi phối bởi nhiệt độ trượt 24h và 72h (quán tính nhiệt).

---

## Slide 16 — Huấn luyện Cuối 2016 & Tệp Nộp bài `41.70M` Dòng
- **Huấn luyện full 2016 (`23.25m`, peak `5.3623 GiB`, `iter_scale = 1.15` `DEC-009`):**
  - `B05` 12 tháng: **`19,782,113 / 20,216,100`** dòng giữ (`-2.1467%`).
  - **`11/11` mô hình + `4/4` `FeatureBuilder` đóng băng:** **`177.61 MiB` (`186,237,146 B`)**, reload parity **`0.000e+00`**.
- **Suy luận `2017–2018` (`42` chunk × `1M`, `26.31m`, peak `2.6407 GiB`):**
  - **`outputs/submission.csv`**: **`41,697,600`** dòng · **`796,110,351 B` (`759.23 MiB`)**
  - SHA-256: `8e3f5ae3bffa...717a6b` · Streaming validator vs `test` & `sample_sub`: **`PASS` (`0` lỗi)**
  - Đảo timestamp `row_id 2,260,079 → 2,260,080` bảo toàn chính xác · **`kaggle_status: NOT SUBMITTED`**

| Meter | Dòng test | `p50` *(Sub / Train)* | `p99` *(Sub / Train)* | `zero_frac` *(Sub / Train)* |
|---:|---:|---:|---:|---:|
| `0` | `24,755,760` | `67.10 / 62.83` | `1,576.19 / 1,629.61` | `0.0022 / 0.0440` |
| `1` | `8,724,960` | `101.66 / 120.49` | `5,308.22 / 5,835.11` | `0.0479 / 0.1570` |
| `2` | `5,676,480` | `247.83 / 257.81` | `26,972.48 / 27,703.10` | `0.0184 / 0.1281` |
| `3` | `2,540,400` | `33.71 / 39.62` | `2,750.05 / 3,676.39` | `0.0565 / 0.2693` |

> **Speaker Notes:** Phân bố p50 và p99 của submission bám sát dữ liệu 2016 trên cả 4 meter; tỷ lệ số 0 của điện giảm từ 4.40% xuống 0.22% vì mô hình không còn đoán 0 giả cho Site 0. File được để sẵn cho chủ dự án tự tải lên nếu muốn late submission.

---

## Slide 17 — Kỹ nghệ Hệ thống, QA & Đối chiếu Upstream / Khóa trước
- **Kỷ luật tài nguyên (Apple M1 Pro `16 GiB` RAM):**
  - `float32` + Parquet theo meter (`5.75 GiB <= 25 GiB`), **`HeavyJobLock`**, `6` P-core, không song song lồng nhau; peak RSS **`<= 6.2427 GiB`** (`< 6.5 GiB` mềm); fail-fast `NaN/inf`.
- **Chất lượng, Tái lập & Trạng thái Gate (`DEC-001`–`DEC-024`, `REV-02`–`REV-06` đã đóng):**
  - **`10/10` `src/*.py` khóa nguyên bản:** `pipeline_code_fingerprint = 44e442cf9b7f...` (offline baseline `a1c1aac`..`4f00d556`, ngoài phả hệ Strategy G2); `config.py` / `common.py` `0` byte diff vs `6c91f1f8`. `REV-04` (`--validate-only` chỉ đọc) đã sửa.
  - **Mốc offline Phase 00–07:** **`G0–G11: PASS (12/12)`** (historical `G9` `pytest`: **`118 passed, 0 failed, 0 skipped`** [`18.41s`]; `73/73` JSON manifests; `15/15` hashes `177.61 MiB`; `41.70M` streaming `PASS`, **`NOT SUBMITTED`**).
  - **Phase 09:** **`R09-01–R09-07: PASS (7/7)`** · **Phase 11 (nhánh `yuhmad`):** **`Q11-01–Q11-11: PENDING QA`**. Lưu trữ `archive/`: `32` tệp (`6c91f1f8`) + `8` tệp (`070fa41c`, `ManhHaHuy06`).
- **Đối chiếu Reported CV: Upstream `main` (`6c91f1f8`, `MinhAgain`, GPU RTX 4060) vs `yuhmad` (CPU M1 Pro):**

| Mốc *(14 ID trùng tách tiền tố)* | Upstream `GRP-*` | `yuhmad` `AG-*` | `Δ` *(reported CV)* |
|---|---:|---:|---:|
| Neo `C00` *(cả `GRP0-C00`)* | `0.947198` | `0.947198` | `0.000000` |
| Best Task C (`C06b` 44 vs `C07` 52) | `0.864957` | `0.837973` | `-0.026984`* |
| Tuned CatBoost (`D05` GPU vs CPU) | **`0.864304`** | `0.897060` | **`+0.032756`** |
| Final Ensemble (`D06` vs `D06_CF`) | `0.834470` | `0.802803` | `-0.031667` |

  - *\*Không so thẳng / không quy công nhân quả:* Khác OS/GPU (`GRP-D03 = 0.904564` & `GRP-D05 = 0.864304` **thắng CPU**), shared same-OOF vs per-meter CF (`AG-D06_SELCV = 0.801895`); `AG-C07` giữ `month`/`dayofyear` nguyên dưới CV xen kẽ vs `GRP-C08` `sin_doy/cos_doy = 0.873318` (Ridge chỉ lệch `-0.003636`; Task C v1 `ManhHaHuy06` `GRP0-C03 = 0.934731`).
- **So sánh có điều kiện với nhóm khóa trước *(không bịa điểm thô)*:** Mở rộng `M0` → **4 meter**; thay IQR / `0 >= 48h` → `B05 ≤ 168h`; MICE + căn múi giờ `14h`; `CatBoost` + sparse `Ridge` + Optuna + `G3` chống rò rỉ.

> **Speaker Notes:** Mốc offline Phase 00–07 đạt 12/12 gate G0–G11 PASS (gồm historical Phase 06 pytest 118/118 trong 18.41s, 73/73 manifest JSON, pipeline_code_fingerprint 44e442cf9b7f...), Phase 09 đạt R09-01..07 PASS, REV-02 đến REV-06 đã được đóng trong DEC-024, và nhánh yuhmad đang chờ QA độc lập Phase 11 (Q11-01..Q11-11 PENDING). Khi đối chiếu reported CV với upstream main 6c91f1f8 (MinhAgain): cùng neo C00 = 0.947198 (cũng khớp ManhHaHuy06 070fa41c GRP0-C03 = 0.934731); AG-C07 0.837973 vs GRP-C06b 0.864957 và AG-D06_CF 0.802803 vs GRP-D06 0.834470 — nhưng KHÔNG diễn giải nhân quả do AG-C07 giữ month/dayofyear nguyên dưới CV xen kẽ (Ridge chỉ lệch -0.003636), và phải ghi nhận công bằng CatBoost GPU RTX 4060 của upstream vượt trội CPU (0.864304 vs 0.897060; default 0.904564 vs 0.976574). Trạng thái Kaggle: NOT SUBMITTED.

---

## Slide 18 — Hạn chế, Hướng phát triển & Kết luận
- **Hạn chế minh bạch:**
  1. **Non-nested CV (`REV-02`)** & unmasked ES (`D04 M0` `F0=36, F1=175`; inner-ES `DEFERRED`).
  2. `month`/`dayofyear` thô dưới CV xen kẽ (`T1–9→T10–12 = 1.032539` `DIAGNOSTIC`); Conditional LOCO không nhân quả (`REV-03`).
  3. Trần CPU CatBoost (`500–800` vòng, kém GPU upstream `0.864304`) & `D04 M1` (`3,000` vòng).
  4. Thời tiết **`transductive`** (`DEC-017`), chuỗi `0.0` đơn tòa & gai dài hạn (`bldg 1099` `21.9M`, `bldg 1021` `4.55`, T10 `1.0635`).
- **Hướng phát triển (`v2.0`):** CatBoost GPU trên `AG-C07` (`P1`) · bỏ `month`/`dayofyear` thô (`P2`) · masked/inner-split ES (`P3`) · `D03b` (`Ridge + clip`) · lọc `0.0` đơn tòa theo nhiệt độ · residualized LOMO.
- **Kết luận:** Nhánh đề xuất **`yuhmad`** (*không thay thế `main`*) sạch target leakage, giảm **`-20.67%` reported CV RMSLE** (`1.011990 → 0.802803`, layer-8 CF), `4/4` Conditional LOCO `> 0`, `41.70M` submission **`PASS`** (`NOT SUBMITTED`), bảo toàn đầy đủ đóng góp upstream (`archive/`).
- **Cảm ơn hội đồng — Sẵn sàng Q&A!** *(Tài liệu chuẩn bị: **`39 Q&A`** trong `reports/defense_guide.md`)*

> **Speaker Notes:** Cảm ơn thầy cô đã lắng nghe. Bộ tài liệu kèm 39 câu hỏi–đáp phản biện trong reports/defense_guide.md (bao gồm đối chiếu đa nhánh Q37, CatBoost GPU vs CPU Q38, và phân tích 8 tầng non-nested / 7 điểm lệch Conditional LOCO Q39). Sẵn sàng giải đáp các câu hỏi của hội đồng.
