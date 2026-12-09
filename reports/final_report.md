# Báo cáo Tổng kết: Dự báo Tiêu thụ Năng lượng Tòa nhà (ASHRAE Great Energy Predictor III)

> **Môn học:** Nhập môn Học máy và Khai phá dữ liệu · **Đề tài:** Kaggle `ashrae-energy-prediction`
> **Nhánh kho mã:** `yuhmad` (*Personal Improved Edition — Proposed Candidate*, `DEC-P10-01`: rẽ single-parent Strategy G2 từ upstream `main` `6c91f1f8`, **KHÔNG** thay thế nhánh `main` chính thức và **CHƯA** được cả nhóm phê duyệt)
> **Nhóm thực hiện:** `[Chưa điền / Theo danh sách nhóm]` *(danh tính Git xác minh: `MinhAgain`, `ManhHaHuy06`, `yuhmad` — `DEC-P09-07`)* · **Giảng viên hướng dẫn:** `[Chưa điền / Theo danh sách lớp]`
> **Phiên bản hệ thống:** `v1.0.0` (tích hợp Phase 10, `pipeline_code_fingerprint = 44e442cf9b7f...`) · **Trạng thái nộp Kaggle:** **`NOT SUBMITTED`** (`DEC-010`)
> **Báo cáo chi tiết từng thành phần:** [Task A](task_A.md) · [Task B](task_B.md) · [Task C](task_C.md) · [Task D](task_D.md) · [Bảng đồng bộ tự động](_generated_tables.md) · [Slide trình chiếu](presentation.md) · [Hướng dẫn bảo vệ (39 Q&A)](defense_guide.md) · [Danh mục artifact](artifact_inventory.md)

---

## 1. Tóm tắt (Abstract)

Nghiên cứu này xây dựng và kiểm chứng một pipeline học máy **đầu-cuối, chống rò rỉ dữ liệu, có khả năng tái lập đầy đủ** cho bài toán hồi quy chuỗi thời gian tiêu thụ năng lượng theo giờ **ASHRAE Great Energy Predictor III** (`20,216,100` dòng huấn luyện năm 2016; `41,697,600` dòng kiểm thử 2017–2018; `1,449` tòa nhà; `16` site; **`2,380` chuỗi `(building_id, meter)`** trên đủ **4 loại công tơ**: điện `M0`, nước lạnh `M1`, hơi nước `M2`, nước nóng `M3`). Hệ thống được vận hành hoàn toàn trên máy trạm giới hạn tài nguyên **Apple M1 Pro (`16.0 GiB` RAM)** với đỉnh RAM luôn giữ dưới trần mềm **`6.5 GiB`** (cao nhất đo được **`6.2427 GiB`**) và dung lượng cache Parquet **`5.7467 GiB`** (`<= 25.0 GiB`).

Sử dụng giao thức **4-fold cross-validation theo tháng** (`fold_id = (month - 1) % 4`, `SEED = 42`) và độ đo **pooled OOF RMSLE** trên mặt nạ đánh giá cố định `eval_mask` (`19,867,540` dòng sạch; chỉ loại `348,560` dòng lỗi cảm biến điện Site 0 `< 2016-05-21`), tiến trình cải thiện được xác minh trên **100% tập `20.22M` dòng**:

- **`A00`** *(dữ liệu thô + `AFeatures` 14 cột, `reference_cv`)*: **`1.011990`** *(lịch sử `1.011991`)* → **`A09`** *(căn múi giờ, lưới 26,304h/site, nội suy gió vòng tròn, 4 cờ `*_missing`, MICE)*: **`1.006462`** (`-0.005528`, `4/4` meter).
- **`B00`** *(`A09` + `BasicFeatures` 7 cột, chưa làm sạch)*: **`1.017312`** → **`B05` (`= C00`)** *(lọc lỗi Site 0 + outage đồng loạt `<= 168h`, loại `433,987` = **`2.1467%`**)*: **`0.947198`** (`-0.070114`, `4/4` meter, khớp lịch sử `0.000000`).
- **`C07` (`= D00`)** *(`52` đặc trưng chọn lọc `[C01, C02, C03, C04]`, loại `C05`/`C06`, `G3 PASS` `27/27`)*: **`0.837973`** (`-0.109225` vs `C00`, `4/4` meter).
- **`D01`** *(`LGBMModel` default ES, `selection_cv`)*: **`0.811162`** → **`D04`** *(`LGBMModel` Optuna ES)*: **`0.808523`** → **`D06` (`D06_CF`, cross-fitted ở tầng trọng số đơn hình thứ 8 trên OOF `selection_cv` — KHÔNG phải nested independent CV; cắt tỉa `DEC-022` `thr=0.005`, `11` fits từ `19 > 0` / `18 > 1e-18`)**: **`0.802803`** *(all-rows `1.055476`; raw unpruned `D06_CF_RAW = 0.802827`, `Δ = -0.000023201`; `D06_SELCV` lạc quan `0.801895`, optimism gap `+0.000909`)* — giảm **`-0.209187` (`-20.67%`)** so với `A00` và **`-0.144395` (`-15.24%`)** so với `C00`.
- **Ablation toàn pipeline (Conditional LOCO — độ nhạy có điều kiện, KHÔNG diễn giải nhân quả, `REV-03`):** Cả **4/4 biến thể** tăng RMSLE khi rút khỏi `FINAL` (`NO_C +0.151446`, `NO_D +0.035170`, `NO_B +0.013738`, `NO_A +0.004631`; xem 7 điểm lệch giao thức & bằng chứng chẩn đoán tại Mục 7).
- **Holdout thời gian `T1–9 → T10–12` (`DIAGNOSTIC`, `independent = false`):** Pooled **`1.032539`**, mốc `M0` **`0.591731`** (số cây cố định từ CV, không nhìn nhãn Q4).
- **Huấn luyện cuối, Tệp nộp bài & QA:** Đóng băng **`11/11` mô hình + `4/4` `FeatureBuilder`** (`177.61 MiB`, reload parity `0.000e+00`, **`G7: PASS`**); xuất **`outputs/submission.csv`** gồm **`41,697,600` dòng** (`796,110,351 B` = `759.23 MiB`, SHA-256 `8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`), kiểm định streaming độc lập **`PASS` (`G8: PASS`)**, trạng thái **`NOT SUBMITTED`**. Mốc nền cục bộ Phase 00–07 (offline commit `4f00d556`, `pipeline_code_fingerprint = 44e442cf9b7f...`): **`G0–G11: PASS` (`12/12` gate; historical Phase 06 `G9` `pytest`: `118 passed, 0 failed, 0 skipped` trong `18.41s`; `73/73` manifest JSON)**. Đối chiếu Phase 09: **`R09-01–R09-07: PASS` (`7/7`)**. Kiểm định nhánh `yuhmad`: **Phase 11 `Q11-01–Q11-11: PENDING QA`**.

---

## 2. Đặt vấn đề & Mục tiêu

Dự báo phụ tải năng lượng theo giờ của tòa nhà thương mại/giáo dục là nền tảng để đánh giá hiệu quả cải tạo tiết kiệm năng lượng (*counterfactual baseline*): sau khi nâng cấp HVAC/chiếu sáng, mô hình dự đoán lượng tiêu thụ *nếu không nâng cấp* dựa trên thời tiết và lịch vận hành. Khác với bài toán chuỗi thời gian ngắn hạn (có giá trị `y_{t-1}`), bài toán **ASHRAE GEPIII** yêu cầu dự báo suốt **2 năm liên tục (2017–2018)** mà **không có bất kỳ nhãn `meter_reading` lịch sử nào trong giai đoạn test**.

**Mục tiêu cụ thể của nhóm (`PROJECT_CONTRACT.md` v1.0):**
1. **Phủ trọn cả 4 loại công tơ (`M0–M3`) ở đơn vị gốc** (bao gồm `kBTU` của Site 0).
2. **Thiết kế 4 mô-đun độc lập, ghép nối chuẩn hóa** (`Task A` thời tiết/múi giờ/metadata, `Task B` làm sạch dị thường, `Task C` đặc trưng chống rò rỉ, `Task D` đa họ mô hình + Optuna + ensemble), giữ nguyên `src/config.py` và `src/common.py` **100% nguyên văn** (`DEC-003`).
3. **Kiểm chứng thực nghiệm trung thực:** Mọi lựa chọn đều qua ablation 1-đổi-1 trên `20.22M` dòng, tách bạch rõ **historical / reproduced**, **smoke / standard / full**, và gắn nhãn thẳng thắn mức độ lạc quan của giao thức (`reference_cv`, `selection_cv`, `selection_cv_cross_fitted_weights` [chỉ cross-fit tầng 8 — không phải nested CV], `DIAGNOSTIC`).
4. **An toàn tài nguyên & tái lập:** Vận hành bền bỉ trong `<= 6.5 GiB` RAM mềm, có bộ unit test tự động (`pytest`), manifest §11 JSON chuẩn (`null` cho chỉ số chưa chạy, không bao giờ ghi `0`), và kiểm định độc lập qua các cổng QA (`G0–G11`, `R09-01–R09-07`, `Q11-01–Q11-11`).

**Thông tin nhóm *(giữ placeholder cho thông tin hành chính chưa xác nhận theo `DEC-P09-07`)*:**
- Thành viên phụ trách Task A / B / C / D / Tích hợp: `[Chưa điền / Theo danh sách nhóm]` *(danh tính đóng góp xác minh qua Git: `MinhAgain`, `ManhHaHuy06`, `yuhmad` — xem `docs/YUHMAD-BRANCH-PROVENANCE.md`)*
- Giảng viên hướng dẫn / Học kỳ: `[Chưa điền / Theo danh sách lớp]`

---

## 3. Bộ dữ liệu & Giao thức đánh giá

### 3.1 Kiểm kê 6 tệp CSV gốc Kaggle (`data/raw/` → `ashrae-energy-prediction (2)/`, `DEC-001`)

| Tệp CSV | Số dòng | Dung lượng (Bytes / MiB) | SHA-256 *(12 ký tự đầu)* | Các cột chính |
|---|---:|---:|---|---|
| `train.csv` | `20,216,100` | `678,616,640` (`647.18`) | `2d75e0c4cfa9` | `building_id, meter, timestamp, meter_reading` |
| `test.csv` | `41,697,600` | `1,462,461,085` (`1,394.71`) | `3b3d9ce771a2` | `row_id, building_id, meter, timestamp` |
| `sample_submission.csv` | `41,697,600` | `447,562,511` (`426.83`) | `3f3eb7738f56` | `row_id, meter_reading` *(toàn bộ `0.0`)* |
| `building_metadata.csv` | `1,449` | `45,527` (`0.04`) | `357bf5850473` | `site_id, building_id, primary_use, square_feet, year_built, floor_count` |
| `weather_train.csv` | `139,773` | `7,450,075` (`7.10`) | `81022191f16d` | `site_id, timestamp` + 7 cột khí tượng (2016, UTC) |
| `weather_test.csv` | `277,243` | `14,787,908` (`14.10`) | `ba8021675ca9` | `site_id, timestamp` + 7 cột khí tượng (2017–2018, UTC) |
| **Tổng** | — | **`2,610,923,746` (`2.4316 GiB`)** | `af5ea67f68e5` | *Dữ liệu gốc chỉ đọc; gắn symlink tương đối trong `data/raw/`* |

- **Phân bổ 4 meter trong `train.csv` (`2,380` chuỗi, `1,873,976` số `0` = `9.27%`):**
  - `M0` (Điện): `12,060,910` dòng (`59.66%`, `1,413` tòa, `16` site; test: `24,755,760`).
  - `M1` (Nước lạnh): `4,182,440` dòng (`20.69%`, `498` tòa, `10` site; test: `8,724,960`).
  - `M2` (Hơi nước): `2,708,713` dòng (`13.40%`, `324` tòa, `6` site; test: `5,676,480`).
  - `M3` (Nước nóng): `1,264,037` dòng (`6.25%`, `145` tòa, `7` site; test: `2,540,400`).
- **Đơn vị gốc:** Điện và nước lạnh tại **Site 0** ghi theo `kBTU`; pipeline **giữ nguyên đơn vị gốc** vì Kaggle chấm theo đúng đơn vị này (`× 0.293071` chỉ dùng trên biểu đồ EDA có ghi nhãn).
- **Đặc thù thứ tự `test.csv`:** Không sắp đơn điệu theo `timestamp` toàn cục mà chia theo khối site — tại **`row_id = 2,260,080`** (bắt đầu Site 1 sau `129 × 17,520` dòng của Site 0), `timestamp` quay ngược từ `2018-12-31 23:00` về `2017-01-01 00:00`.

### 3.2 Độ đo RMSLE, biến đổi mục tiêu & Giao thức CV cố định

- **Độ đo chính:** $\text{RMSLE}(y, \hat{y}) = \sqrt{\frac{1}{N}\sum_{i=1}^N (\ln(1+\hat{y}_i) - \ln(1+y_i))^2}$. Huấn luyện **riêng từng meter** bằng hồi quy MSE trên `y_log = np.log1p(meter_reading)`; suy luận trên thang log rồi đảo ngược bằng `np.clip(np.expm1(pred_log), 0.0, None)` (tối ưu Bayes đúng cho RMSLE, **không** cộng hiệu chỉnh $+\frac{1}{2}\sigma^2$, không clip trần tùy tiện).
- **Pooled OOF RMSLE:** Luôn tính căn trung bình bình phương trên **toàn bộ `N` dòng gộp lại** (không lấy trung bình cộng của 4 RMSLE theo fold).
- **4-fold CV theo tháng (`SEED = 42`, `src/common.py`):** `fold_id = (month - 1) % 4` → `F0={1,5,9}`, `F1={2,6,10}`, `F2={3,7,11}`, `F3={4,8,12}`.
- **Mặt nạ đánh giá `eval_mask`:** Chỉ loại `(site_id == 0) & (meter == 0) & (timestamp < "2016-05-21")` (`348,560` dòng; giữ **`19,867,540` dòng**). Không bao giờ xóa dòng khỏi validation hoặc test; luôn báo song song `rmsle` (masked) và `rmsle_all_rows`.
- **Quy tắc chấp nhận ablation (`DEC-004`):** `ACCEPT` khi và chỉ khi `delta_vs_base < 0` **và** `>= 3/4` meter có `delta_meter <= 0.0`; kèm cờ `significant_0005` (`|delta| >= 0.0005`).
- **Tách bạch nhãn trung thực (`DEC-006`, `DEC-011`):**
  - `reference_cv`: cây cố định / tuyến tính, không dùng validation cho early stopping (`A00–A09`, `B00–B05`, `C00–C07`, `D00`, `D03`).
  - `selection_cv`: có outer-val early stopping (`D01, D02, D04, D05`) hoặc fit trọng số trên cùng OOF (`D06_SELCV`) — *thiên lệch lạc quan nhẹ*.
  - `selection_cv_cross_fitted_weights` / `cross_fitted_blend_over_selection_cv_oof`: trọng số ensemble `D06_CF` được cross-fit ngoài fold ở **tầng 8** trên OOF `selection_cv` — **KHÔNG** phải fully nested independent CV (xem hộp công bố 8 tầng bên dưới).
  - `DIAGNOSTIC` (`independent = false`): holdout `T1–9 → T10–12` (không dừng sớm trên Q4, nhưng đặc trưng/siêu tham số/trọng số đã nhìn CV 2016).

> **8-Layer Non-Nested Dependency Disclosure (`REV-02` / `DEC-006` / `DEC-024`):**
> Cross-fitting trọng số đơn hình `leave-one-fold-out` trong `D06_CF` (`0.802803`) **CHỈ áp dụng cho tầng 8** (ước lượng 5 trọng số tổ hợp trên mỗi meter, khử độ lạc quan same-OOF `D06_CF − D06_SELCV = 0.802803 − 0.801895 = +0.000909`). **Bảy tầng phía trên vẫn non-nested** (dùng chung 4 fold tháng năm 2016):
> 1. **Tầng 1 — Tiền xử lý dữ liệu (`A00–A09`):** lựa chọn cấu hình trên CV 2016 + nội suy thời tiết hai chiều *transductive* trên toàn lưới `2016–2018` (`DEC-017`).
> 2. **Tầng 2 — Luật làm sạch (`B05`):** lựa chọn quy tắc & ngưỡng trên CV 2016.
> 3. **Tầng 3 — Chọn đặc trưng (`AG-C07`, `52` cột):** chọn tổ hợp `[C01, C02, C03, C04]` và loại `C05`/`C06` trên cùng 4 fold tháng.
> 4. **Tầng 4 — Optuna HPO (`D04`, `D05`):** sàng lọc trên hồ sơ `standard` (`297` tòa) dùng **chính cùng** 4 fold chia tháng `F0..F3`.
> 5. **Tầng 5 — Early stopping:** dừng sớm trên tập outer-validation `X_va, y_va` chưa che `eval_mask` (`src/evaluation.py:435`; bước kiểm tra inner-split ES của `DEC-006` ở trạng thái **`DEFERRED`** dưới Option A).
> 6. **Tầng 6 — Cắt tỉa trọng số `DEC-022` (`thr = 0.005`):** ngưỡng được chọn **hậu kiểm (post-hoc)** sau khi quan sát ma trận trọng số OOF đầy đủ (`D06_CF_RAW = 0.802827 → D06_CF = 0.802803`, `Δ = -0.000023201`).
> 7. **Tầng 7 — Cổng chọn ensemble:** quyết định `cf_rmsle < best_single_rmsle` theo từng meter.
> 8. **Tầng 8 — Ước lượng trọng số đơn hình *(DUY NHẤT được cross-fit)*:** trọng số fold $k$ fit bằng SLSQP trên 3 fold $j \ne k$.
>
> **Hệ quả:** `D06_CF = 0.802803` **KHÔNG phải điểm kiểm thử độc lập (*independent test score*)** và vẫn tiềm ẩn thiên lệch chọn lọc cũng như phụ thuộc chéo giữa các fold. *(Đính chính `DEC-P09-05` Option A: hai tệp JSON bất biến `results/ensemble_weights.json:15` và `results/ensemble_weights_smoke.json:12` không bị sửa/chạy lại; cụm từ mô tả cũ `"unbiased"` trong trường `"selection_rule"` của hai tệp đó đã được đính chính chính thức là không chuẩn xác tại `DECISIONS.md` `DEC-024` và đã thay bằng diễn đạt chính xác trong `scripts/evaluate.py:586`.)*
- **Ba hồ sơ dữ liệu (tất định theo tòa nhà nguyên vẹn — *cấm* random row sampling):** `smoke` (`4` site, `32` tòa, `608,203` dòng), `standard` (`16` site, `297` tòa, `5,475,543` dòng — dùng sàng lọc Optuna), `full` (`16` site, `1,449` tòa, `20,216,100` dòng).

---

## 4. Khám phá dữ liệu (EDA)

> *Phân biệt EDA vs kiểm chứng xác nhận (confirmatory):* Các phát hiện EDA dưới đây (chi tiết trong `notebooks/01_eda.ipynb`, `reports/task_A.md`, `reports/task_B.md`) chỉ dùng để **đặt giả thuyết thiết kế**; mọi quy tắc đều được quyết định bằng **ablation có kiểm soát** trên full CV ở Mục 6.

1. **Lệch múi giờ UTC vs giờ địa phương:** Giờ đỉnh nhiệt độ UTC phân tán từ `14h UTC` (`Sites 1, 5, 12`) tới `23h UTC` (`Site 2`). **16/16 site** có `peak_hour_utc` **giống hệt nhau** trên 2016, 2017–2018 và gộp 2016–2018 (zero drift). Hai cặp trạm khí tượng giống hệt từng bit: **`(0, 8)`** và **`(7, 11)`**.
2. **Dữ liệu thiếu có hệ thống & phát hiện `DEC-020`:**
   - Thời tiết gốc (`417,016` dòng) khuyết **`3,848` giờ (`0.91%`)** so với lưới đủ `420,864` dòng (`26,304h/site`); nặng nhất tại Sites 7 & 11 (`1,117h` = `4.25%`/site, khuyết liên tiếp tới `202h`). Có **6 cặp `(site_id, col)` thiếu 100%**: `(7, cc)`, `(11, cc)`, `(1, pr)`, `(5, pr)`, `(12, pr)`, `(5, slp)`. Tỷ lệ thiếu trên lưới đã dịch: `cloud_coverage` `50.73%` (dài nhất `741h` S1), `precip_depth_1_hr` `35.59%`, `sea_level_pressure` `8.51%`, `wind_direction` **`5.36%`** *(vượt `5%` chỉ sau dựng lưới, gốc `4.47%`)*.
   - **Bẫy mã hóa mưa-rỗng (`DEC-020`):** Toàn bộ có `18,051` dòng trace `-1` (`4.33%`). Riêng **Site 7 & 11 (`90.4%` NaN, `2,528` non-null toàn bộ `>0`)** và **Site 15 (`77.7%` NaN, `3,987` trace `-1` + `1,882 >0`)** có **ĐÚNG `0` giá trị `0.0`** — giờ khô được mã hóa là `NaN`!
   - Metadata (`1,449` tòa, `16` công năng, `Education = 549` = `37.9%`): `year_built` thiếu **`53.42%`** (`774` tòa, 8 site thiếu 100%, `r = 0.0766` với `log1p(sqft)`); `floor_count` thiếu **`75.50%`** (`1,094` tòa, 9 site thiếu 100%, `r = 0.5665`).
3. **Ẩn danh địa lý (`DEC-019`):** Các tệp CSV gốc **không chứa** cột `country/city/state/lat/lon`; dấu hiệu làm tròn `°F→0.1°C` (11 site) vs SI (4 site) vs số nguyên °C (Site 5) không đủ phân biệt ngày lễ quốc gia/bang/tỉnh hay lịch nghỉ đại học.
4. **Dị thường & tính mùa vụ số `0`:**
   - **Site 0 `M0 < 2016-05-21`:** `348,560` dòng (`1.7242%` train, `98.86%` bằng `0.0`: `344,577` zeros + `3,983` positives), giảm đột ngột còn `0.33%` từ `2016-05-21`.
   - **Số `0` mùa vụ hợp lệ:** `M1` mùa đông lên tới `27.87%` (Site 10 `62.6%`, Site 11 `67.2%`); `M2` hè `20.90%`; `M3` hè `39.29%`.
   - **Bước ngày `24h` ở Site 8 `M0`:** `91.86%` dòng nằm trong chuỗi hằng số dương đúng `24h`.
   - **Outage đồng loạt & gai cực đoan:** Sọc đỏ mất dữ liệu toàn site tại Site 9 (`M0/M1/M2` T7 & T10), Site 14, Site 15; gai dài hạn `building_id 1099` (`M2`, `max = 21,904,700` suốt `3,067h`), `building_id 778` (`M1`, `880,374`).

![Tổng quan thiếu metadata, thời tiết và phân rã precip_depth_1_hr zero-0.0 trên Sites 7/11/15](figures/E_missingness_metadata_weather.png)
*Hình 1 (`E_missingness_metadata_weather.png`, `2059×1018`, **Actual full** `1,449` tòa + `417,016/420,864` dòng thời tiết): Tỷ lệ thiếu và phát hiện `DEC-020` (`0` giá trị `0.0` mưa tại Sites 7, 11, 15).*

![Kiểm toán căn chỉnh múi giờ và độ nhạy PEAK_LOCAL_HOUR=14 vs 15](figures/E_timezone_alignment.png)
*Hình 2 (`E_timezone_alignment.png`, `1978×824`, **Actual full** `417,016` dòng): Đường cong nhiệt độ UTC trước/sau dịch múi giờ `14h` và phân tích độ nhạy `PEAK_LOCAL_HOUR = 15` (`DEC-012`).*

![Minh họa lỗi Site 0, quy đổi kBTU sang kWh (chỉ EDA) và tính mùa vụ số 0 trên tập smoke](figures/E_site0_and_seasonal_zeros.png)
*Hình 3 (`E_site0_and_seasonal_zeros.png`, `1873×796`, **SMOKE SUBSET: `32` tòa, `608,203` dòng — ghi nhãn phạm vi rõ ràng; kèm quy đổi EDA-only `× 0.293071` `kBTU→kWh` cho Site 0**): Đối chiếu chu kỳ `0` theo tháng và phân bố Site 0. (Bản full 20.2M dòng: xem `figures/B_eda_zero_seasonality.png` & `figures/B_before_after_heatmap.png`.)*

---

## 5. Phương pháp & Cơ sở khoa học

![Sơ đồ kiến trúc pipeline đầu-cuối ASHRAE GEPIII](figures/P_pipeline_architecture.png)
*Hình 4 (`P_pipeline_architecture.png`, `1855×793`, **[ILLUSTRATIVE DIAGRAM — NOT EMPIRICAL DATA]**): Kiến trúc 4 giai đoạn từ 6 CSV gốc qua Task A → B → C → D đến đóng băng `11` mô hình và suy luận chunk `41.7M` dòng.*

### 5.1 Task A — Chuẩn hóa thời tiết, múi giờ & metadata (`src/data.py`, `A09`)
- **Căn múi giờ tự động (`DEC-012`):** `offset = ((14 - peak_hour_utc + 12) % 24) - 12 ∈ [-12, 11]` (giữ `PEAK_LOCAL_HOUR = 14` vì đổi sang `15` dịch cả 16 site `+1h`, làm lệch ngược Sites `0, 1, 4, 5, 8, 12`). Trên 13 site `offset < 0`, $\sum|\text{offset}| = \mathbf{85}$ site-hour: `77` dòng đầu 2016 rơi về `2015-12-31` bị loại, `79` dòng từ `weather_test` kéo vào tối `2016-12-31`, `85` giờ đuôi `2018-12-31` (+1 giờ S10 `04:00`) được forward-fill, và 9 site có cột nội suy bắc cầu biên `2016↔2017` (Site 5 cả 5 cột).
- **Giả định `transductive` (`DEC-017`):** `prepare_weather` nội suy hai chiều `linear(limit_direction="both")` trên toàn lưới ngoại sinh `2016–2018` (**0 target leakage**, nhưng **không phải dự báo nhân quả trực tuyến**). Giữ `NaN` 100% cho 6 cặp thiếu toàn site.
- **Nội suy vòng tròn hướng gió:** `_interpolate_circular_degrees` nội suy độc lập `sin θ`, `cos θ` trong `float64`, khôi phục `atan2 % 360°` (fallback `.ffill().bfill()` tại điểm đối cực `180°`) để tránh nhảy giả `350°→180°→10°`.
- **4 cờ `*_missing` (`int8`):** Ghi nhận *sau* dựng lưới và *trước* nội suy cho cột thiếu `>= 5%` (`cloud_coverage`, `precip_depth_1_hr`, `sea_level_pressure`, `wind_direction`), đặc biệt thiết yếu cho `DEC-020`.
- **Điền thiếu metadata bằng MICE & lỗi `sklearn 1.5.2`:** `IterativeImputer(max_iter=20, BayesianRidge)` trên `StandardScaler` + one-hot `primary_use` (loại `site_id`, không dùng `meter_reading`). Khi tích hợp đã bắt và sửa **lỗi `IterativeImputer(keep_empty_features=True)` của `scikit-learn 1.5.2`** (âm thầm suy biến về điền trung bình `year_built = 1968.0` ngay cả khi 0 cột rỗng!) và đổi stride tie-breaking của `KNNImputer` bằng cách **lọc `active_cols` trước imputer**, đạt **bit-exact parity `8/8`** với `task_A/src/data.py`.

### 5.2 Task B — Làm sạch dị thường chỉ trên outer train (`src/cleaning.py`, `B05`)
- **Cấu hình chọn `B05 = B01 + B03a`** (`use_site0_error=True, use_site_zero_outage=True, use_flatline=False, use_hampel=False`), loại **`433,987 / 20,216,100` dòng (`2.1467%`)**:
  - **`B01` (`rule_site0_error`):** Loại 100% `(site_id == 0) & (meter == 0) & (timestamp < "2016-05-21")` (`348,560` dòng).
  - **`B03a` (`SITE_ZERO_STRICT`):** Chỉ loại dòng `== 0` tại site-hour có `n_bldg >= 5`, `zero_frac >= {M0:0.80, M1:0.90, M2:0.85, M3:0.90}`, và độ dài chuỗi giờ liên tiếp (ngắt tại `dt != 3600s`) **`<= 168h` cho `M1–M3`** (không giới hạn cho `M0`). Bảo toàn hoàn toàn pha tắt HVAC dài ngày `M1–M3` và **100% bước ngày `24h` Site 8**.
- **Không lệch biên tháng CV:** `sum(4 folds) / 3 = 1,301,961 / 3 = 433,987.00` (**`Δ = 0`** trên cả 4/4 meter).
- **Đối soát vi mô 6 dòng (`B03a` vs `B05`):** Trong `348,560` dòng lỗi Site 0 (`344,577` zeros + `3,983` positives), `B03a` bỏ sót `3,989 = 3,983` positives + **6 dòng `0.0` chính xác của `building_id = 45` lúc `2016-05-20 18:00..23:00`** (`zero_frac = 1/102 < 0.80`; giờ `<0.80` thứ 7 là `2016-05-01 19:00`). `B05` dọn sạch toàn bộ `3,989` dòng này (`429,998 + 3,989 = 433,987`), được chọn thay `B03a` dù lệch `+0.000014 << 0.0005`.
- **Từ chối trung thực `B02a/b` (flatline) & `B04a/b` (Hampel 7d thực):** Làm xấu validation giữ nguyên do xóa mức nền tòa treo hằng số và đỉnh phụ tải thật.

### 5.3 Task C — Kỹ thuật đặc trưng & Hybrid `FeatureBuilder` chống rò rỉ (`src/features.py`, `C07`)
- **4 nhóm được chấp nhận → `C07` (`52` cột, `categorical_cols = ["building_id", "site_id", "primary_use_code"]`):**
  - `BASE` (`7`): 7 cột `BasicFeatures`.
  - `C01` (`+15`): `site_id`, `log_square_feet`, `year_built`, `building_age = 2016 - year_built`, `floor_count`, `sqft_per_floor`, 5 cột thời tiết bổ sung, **đủ 4 cờ `*_missing` (`DEC-020`)**.
  - `C02` (`+12`): `month`, `dayofyear`, `is_weekend`, `hour_of_week`, LUT `sin/cos` cho `hour/dow/month` và **`dayofyear` nhận biết năm nhuận** (`366` năm 2016; `365` năm 2017–2018).
  - `C03` (`+7`, `float32`, không `±inf`): Magnus–Tetens `relative_humidity` (`[0,100]%`, Alduchov & Eskridge 1996 `17.625/243.04`), Steadman (1994) BoM `apparent_temperature` (`°C`, `T + 0.33e - 0.70v - 4.00`), `dew_point_depression` (`°C`), `hdd_hourly`/`cdd_hourly` (`°C·h` tại **`18.3 °C` = `65 °F`**, phân biệt với daily `sum/24`), `wind_dir_{sin,cos}`.
  - `C04` (`+11`, **`center=False`, `ddof=0`, `min_periods=1`**): 11 biến trượt `24h/72h` và sai phân `1h/24h` tách theo `site_id`, tính **1 lần trên toàn lưới `420,864` dòng 2016–2018** *trước* khi chunk `test.csv`.
- **2 nhóm bị từ chối:** `C05` (`+8`, lịch vận hành kiểm chứng, **0 ngày lễ** theo `DEC-019` — bước nhảy cứng `+0.024228`, `0/4`) và **`C06` (`+7`, LOMO empirical-Bayes target stats — `+0.034367`, `0/4`)**. Mức phạt của `C06` tăng đơn điệu theo mùa vụ (`M0 +0.001044 << M1 +0.035618 < M2 +0.060668 < M3 +0.125255`) do **dịch chuyển trung bình mùa ngược dấu** dưới LOMO sạch và độ lệch `te_bldg_log_count` $\ln(9/8) \approx +0.1178$ — minh chứng vì sao target encoding ngây thơ có rò rỉ rất nguy hiểm!
- **Chống rò rỉ `DEC-007` (Gate `G3: PASS`, `27/27` test, `0` lỗi):** Rule 0 (`transform*` không đọc `meter_reading`, xác minh AST); LOMO tường minh `mask = (block_ids != b)` + phương sai 2 lượt có tâm (sai khác **`0.0` từng bit** dưới nhiễu đối kháng `+1e9` và `0/1e12`); BLAKE2b 32-byte chỉ trên khóa `(n_rows, has_meter, bldg, meter, ts_sec)` + `hmac.compare_digest`; `freeze_for_inference()` & `__getstate__()` xóa `6/6` thuộc tính tạm; không dùng target lag.

### 5.4 Task D — 3 họ mô hình, Optuna & Ensemble `DEC-022` (`src/models.py`, `D06`)
- **`LGBMModel` (`D01` default, `D04` tuned):** Leaf-wise histogram GBDT, native categoricals, `n_jobs=6`.
- **`CatBoostModel` (`D02` default, `D05` tuned):** Cây đối xứng oblivious, `allow_writing_files=False`. Thăm dò CPU trên `M0` fold 0 (`8.75M` dòng, `d6, bc=128, ctr=1`) đo được **`0.795 s/vòng`**, giúp thiết kế ngân sách hợp lý (`D02`: `400` vòng `31.78m`; `D05`: `500/700/800/800` vòng `61.21m`).
- **`RidgeModel` (`Ridge`, `DEC-008` — `D03`):** Tuyến tính L2 thuần thưa **`float32 csr_matrix`** (`OneHotEncoder`, `solver="lsqr"`, `alpha=10.0`, 0 `.toarray()`), **không bật Hampel** (`DEC-013`).
- **Optuna có giới hạn & bền vững trên `standard` (`5,475,543` dòng, SQLite, `n_jobs=1`, gài `t0`):** `D04` **`19` trial** (`16` xong / `3` pruned / `0` fail, `37.80m`, peak `2.92 GiB`); `D05` **`12` trial** (`12` xong / `0` pruned / `0` fail, `31.52m`, peak `3.90 GiB`) — sau đó **xác nhận trên đủ `20.22M` dòng**.
- **Chẩn đoán dừng sớm `D04 M0`:** Do `X_val` giữ nguyên chưa che `eval_mask`, cấu hình nhanh `lr=0.0777, leaves=223` bị dừng sớm ở **`F0 = 36` và `F1 = 175` cây** (vì RMSE tăng trên vùng `0.0` lỗi Site 0), trong khi thắng `D01` trên `F2` (`491`) và `F3` (`647`).
- **Ensemble `D06` & làm thưa `DEC-022` (`thr = 0.005`):** Tối ưu SLSQP đơn hình trong không gian **`log1p`**, chọn trọng số **cross-fitted ngoài fold ở tầng 8** trên OOF `selection_cv` (`D06_CF` — không phải nested CV; xem hộp 8 tầng ở Mục 3.2). Đưa trọng số `< 0.005` (loại số dư `~1e-18` và Ridge `~0.001` trên `M1/M2`) về `0.0` và chuẩn hóa lại (`|sum-1| <= 1.11e-16`), giảm **`19` trọng số `> 0.0` (`18` `> 1e-18`) → `11` mô hình hoạt động**, **cải thiện nhẹ `Δ = -0.000023201`** (`0.802827 → 0.802803`) và **giữ đủ cả 3 họ mô hình trên `M3`** (LGBM `75.61%`, CatBoost `23.26%`, Ridge `1.13%`). Để tái lập chính xác `DEC-022`, truyền tường minh `python -m scripts.evaluate --profile full --weight-prune-threshold 0.005` (mặc định CLI trong `scripts/evaluate.py` giữ `0.0` theo `DEC-P09-06`).

---

## 6. Kết quả thực nghiệm (Full `20,216,100` dòng — tách bạch Historical vs Reproduced)

> **Cảnh báo `DEC-014`:** Không cộng dồn trực tiếp `delta` giữa Task A (`AFeatures` 14/18 cột) và Task B (`BasicFeatures` 7 cột). Mọi điểm số hồ sơ `smoke` (`608,203` dòng) và `standard` (`5,475,543` dòng) được tách riêng khỏi bảng `full` dưới đây.

### 6.1 Bảng tổng hợp tiến trình `A00 → D06` (Full `20,216,100` dòng, `19,867,540` masked)

| Mốc | Giai đoạn | Cột | Nhãn giao thức | `rmsle` *(Repro)* | `rmsle` *(Hist)* | `rmsle_all_rows` | `M0` | `M1` | `M2` | `M3` | Peak RSS (GiB) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A00` | Raw + `AFeatures` | 14 | `reference_cv` | 1.011990 | 1.011991 | 1.058077 | 0.738156 | 1.222273 | 1.364239 | 1.454837 | 3.3634 |
| `A09` | Task A final (`AFeatures`) | 18 | `reference_cv` | 1.006462 | 1.006458 | 1.052721 | 0.735591 | 1.217244 | 1.351877 | 1.445240 | 3.3634 |
| `B00` | `A09` + `BasicFeatures` | 7 | `reference_cv` | 1.017312 | 1.017312 | 1.067771 | 0.751874 | 1.222530 | 1.361955 | 1.451950 | 2.8656 |
| `B05 = C00` | `A09 + B05` *(mốc tích hợp)* | 7 | `reference_cv` | **0.947198** | 0.947198 | 1.165051 | 0.584096 | 1.215302 | 1.357736 | 1.450178 | 2.9440 |
| `C07 = D00` | `+ C07` (`BasicModel` 300t) | 52 | `reference_cv` | **0.837973** | — | 1.083598 | 0.499047 | 1.087972 | 1.190159 | 1.333137 | 3.7108 |
| `D01` | `LGBMModel` default ES | 52 | `selection_cv` | 0.811162 | — | 1.061330 | 0.485590 | 1.047796 | 1.147399 | 1.305060 | 5.5437 |
| `D02` | `CatBoostModel` default ES | 52 | `selection_cv` | 0.976574 | — | 1.190550 | 0.641102 | 1.285828 | 1.327316 | 1.391220 | 6.1722 |
| `D03` | `RidgeModel` sparse (`α=10`) | 52 | `reference_cv` | 1.087084 | — | 1.284187 | 0.635589 | 1.455417 | 1.561420 | 1.611762 | 6.2427 |
| `D04` | `LGBMModel` Optuna ES | 52 | `selection_cv` | 0.808523 | — | 1.061857 | 0.496349 | 1.035293 | 1.135561 | 1.296996 | 4.7883 |
| `D05` | `CatBoostModel` Optuna ES | 52 | `selection_cv` | 0.897060 | — | 1.125447 | 0.559908 | 1.194928 | 1.233622 | 1.325798 | 5.2041 |
| `D06_EQUAL` | Blend đều 5 ứng viên | 52 | `selection_cv_equal_weights` | 0.858975 | — | 1.098114 | 0.524433 | 1.126672 | 1.203232 | 1.321377 | 2.5592 |
| `D06_SELCV` | Same-OOF SLSQP *(lạc quan)* | 52 | `selection_cv` | 0.801895 | — | 1.055072 | 0.482251 | 1.033913 | 1.132870 | 1.290269 | 2.5592 |
| **`D06` (`CF`)** | **Pruned CF (`DEC-022`, `11` fits)** | **52** | `selection_cv_cross_fitted_weights` | **0.802803** | — | **1.055476** | **0.483660** | **1.034224** | **1.133342** | **1.292546** | **2.5592** |

*(Độ khớp tái lập chéo nền tảng Windows `x86_64` vs macOS `arm64`: **`0.000000`** trên `B00/B03a/B05`, `-1e-6` trên `A00`, `+4e-6` trên `A09`, `-2e-6` trên `B01`. Parity giữa các task: **`C00 == B05`** và **`D00 == C07`** đều **`0.0` từng bit**. Bảng lịch sử đầy đủ `A00–A09` và `B00–B05` xem tại `reports/task_A.md`, `reports/task_B.md` và `reports/_generated_tables.md`.)*

### 6.2 Tóm tắt Ablation Task C (`C00–C07`, `48.126` phút)

| `exp_id` | Nhóm | Cột | `rmsle` | `delta_vs_base` | `M0 / M1 / M2 / M3` | `<=0` | `decision` |
|---|---|---:|---:|---:|---|:---:|---|
| `C00` | `BASE` (`=B05`) | 7 | 0.947198 | 0.000000 | `0.584096 / 1.215302 / 1.357736 / 1.450178` | `4/4` | baseline |
| `C01` | Expanded meta + 4 `*_missing` | 22 | 0.942642 | -0.004556 | `0.580547 / 1.212080 / 1.348323 / 1.444460` | `4/4` | **accept** |
| `C02` | Calendar & cyclic (`366/365`) | 19 | 0.842917 | -0.104281 | `0.507635 / 1.093753 / 1.185905 / 1.344507` | `4/4` | **accept** |
| `C03` | Physical weather (`18.3 °C`) | 14 | 0.946239 | -0.000959 | `0.585788 / 1.214059 / 1.353250 / 1.446442` | `3/4` | **accept** |
| `C04` | Trailing rolling `24h/72h` | 18 | 0.941733 | -0.005465 | `0.588786 / 1.200640 / 1.349558 / 1.433337` | `3/4` | **accept** |
| `C05` | Operating schedules *(0 lễ)* | 15 | 0.971426 | +0.024228 | `0.608866 / 1.232977 / 1.391118 / 1.489972` | `0/4` | reject |
| `C06` | LOMO target stats (`DEC-007`) | 14 | 0.981565 | +0.034367 | `0.585140 / 1.250920 / 1.418404 / 1.575434` | `0/4` | reject |
| **`C07`** | **`[C01, C02, C03, C04]`** | **52** | **0.837973** | **-0.109225** | **`0.499047 / 1.087972 / 1.190159 / 1.333137`** | **`4/4`** | **accept** *(vs `C02`: `-0.004944`, `3/4`)* |

![Biểu đồ ablation đặc trưng Task C](figures/C_feature_ablation.png)
*Hình 5 (`C_feature_ablation.png`, `2030×796`, **Actual full**): RMSLE `C00–C07` và heatmap mức cải thiện theo meter.*

### 6.3 Kết quả Task D & Trọng số Ensemble `D06` (`DEC-022`, `thr = 0.005`)

- **`D04` vs `D01`:** `-0.002639` (`3/4` meter: `M1 -0.012504, M2 -0.011837, M3 -0.008064`, `M0 +0.010759`).
- **`D05` vs `D02`:** **`-0.079515`** (`4/4` meter; vượt `D03` `-0.190024` và **thắng `D00` trên `M3`: `1.325798` vs `1.333137`**).
- **`D06_CF` pruned vs `D06_CF` raw:** `0.802803` vs `0.802827` (chính xác **`Δ = -0.000023201`**; hậu kiểm từ `19` trọng số `> 0.0` / `18` `> 1e-18` → `11` fits); optimism gap tầng trọng số `CF − SELCV = +0.000909`. *Tái lập CLI (`DEC-P09-06`):* `python -m scripts.evaluate --profile full --weight-prune-threshold 0.005` (default `0.0`). *Lưu ý `REV-02`:* `D06_CF` **không** phải independent nested CV (xem hộp 8 tầng ở Mục 3.2).
- **Trọng số hoạt động (`11` fits, `|sum - 1| <= 1.11e-16`):**
  - `M0` (`0.483660`, `-0.001930` vs `D01`): `D01 = 0.644605`, `D04 = 0.355395`.
  - `M1` (`1.034224`, `-0.001069` vs `D04`): `D01 = 0.240173`, `D04 = 0.759827`.
  - `M2` (`1.133342`, `-0.002219` vs `D04`): `D01 = 0.303277`, `D04 = 0.696723`.
  - `M3` (`1.292546`, **`-0.004450`** vs `D04`): `D01 = 0.209345`, `D02 = 0.008976`, `D03 = 0.011293`, `D04 = 0.546799`, `D05 = 0.223587`.
- **Theo fold của `D06`:** `F0 = 0.803146`, `F1 = 0.855968`, `F2 = 0.790383`, `F3 = 0.760600`.

![Biểu đồ so sánh mô hình Task D](figures/D_model_ablation.png)
*Hình 6 (`D_model_ablation.png`, `2007×782`, **Actual full**): So sánh masked vs all-rows RMSLE, theo meter và thời gian chạy `D00–D06`.*

![Heatmap RMSLE theo Mô hình x Meter và Mô hình x Fold](figures/P_meter_fold_heatmap.png)
*Hình 7 (`P_meter_fold_heatmap.png`, `1836×1083`, **Actual full**): `cv_results.csv` trên 4 meter × 4 fold.*

![Trọng số ensemble theo meter và so sánh chiến lược blending](figures/P_ensemble_weights.png)
*Hình 8 (`P_ensemble_weights.png`, `1798×866`, **Actual full**): Trọng số đơn hình `DEC-022` (`11` fits) và đối chiếu `best single / equal / selection_cv / cross_fitted`.*

### 6.4 Tóm tắt tách bạch hồ sơ `smoke` *(chỉ kiểm thử E2E — KHÔNG so với full)*
- `smoke` (`32` tòa, `608,203` dòng, `n_estimators=30`): `A00=1.172084 → A09=1.162055`; `B00=1.166465 → B05=C00=1.032697`; `C07=D00=0.965201` *(chỉ `C02` đạt trên 32 tòa!)*; `D06=0.866205`.
- `standard` (`297` tòa, `5,475,543` dòng): dùng sàng lọc Optuna `D04` (`19` trial: `M0 0.4729, M1 1.0063, M2 1.0791, M3 1.1791`) và `D05` (`12` trial: `M0 0.4861, M1 1.1104, M2 1.1531, M3 1.2038`).

### 6.5 Đối chiếu khoa học khách quan: Official Upstream `main` (`6c91f1f8`) vs Nhánh đề xuất `yuhmad` *(Reported CV)*

> **Cảnh báo so sánh công bằng:** Mọi con số dưới đây là **reported CV scores** từ hai môi trường & giao thức **không hoàn toàn giống nhau** — **không** được diễn giải như một thử nghiệm đối chứng phần cứng/giao thức đồng nhất:
> - **Môi trường & thư viện nền:** Upstream (`MinhAgain`, `6c91f1f8`) chạy Windows `x86_64` + **NVIDIA RTX 4060 8 GB GPU** (`numpy 2.5.4`, `pandas 3.1.0`, `sklearn 1.9.1`). Nhánh `yuhmad` (`AG-*`) chạy macOS `arm64` Apple M1 Pro **CPU-only** (`6` luồng, `numpy 1.26.4`, `pandas 2.2.3`, `sklearn 1.5.2`).
> - **Giao thức Task D & schema:** Upstream dùng HPO & 1 vector trọng số **dùng chung** fit **same-OOF** trên `44` cột (`GRP-C06b`); `yuhmad` dùng HPO & trọng số **riêng từng meter**, cross-fit trọng số tầng 8 (`DEC-022`), trên `52` cột (`AG-C07`).
> - **Tách định danh 14 ID trùng nhau (`C01–C07`, `D00–D06`):** Dùng tiền tố **`GRP0-`** (Task C v1 `070fa41c` của `ManhHaHuy06`, lưu tại `archive/group_upstream_taskC_v1/`), **`GRP-`** (upstream `main` `6c91f1f8` của `MinhAgain`, 32 tệp sai khác/độc lập lưu tại `archive/group_upstream/`), **`AG-`** (ứng viên `yuhmad`), và **`SYN-`** (dự trữ).

| Mốc thí nghiệm | Upstream `main` (`GRP-*`, `6c91f1f8`) | Ứng viên `yuhmad` (`AG-*`) | `Δ (AG − GRP)` *(reported CV)* | Ghi chú giao thức |
|---|---:|---:|---:|---|
| **Mốc neo chung (`C00`)** | `0.947198` (`GRP-C00`) | `0.947198` (`AG-C00`) | **`0.000000`** | Khớp 6 chữ số trên cả 3 nhánh *(gồm `ManhHaHuy06` `070fa41c`: `GRP0-C00 = 0.947198`, `GRP0-C03 = 0.934731`)* |
| **Best Task C (`BasicModel` 300t)** | `0.864957` (`GRP-C06b`, 44 cột) | `0.837973` (`AG-C07`, 52 cột) | **`-0.026984`** | Cùng `BasicModel` không ES, khác schema (`44` vs `52` cột) |
| **Default LightGBM** | `0.845174` (`GRP-D02`, 1000t) | `0.811162` (`AG-D01`, 2000t) | `-0.034012` | Khác schema, `num_leaves` & trần cây |
| **Tuned LightGBM** | `0.838345` (`GRP-D04`, shared) | `0.808523` (`AG-D04`, per-meter) | `-0.029822` | Khác schema, shared vs per-meter HPO |
| **Default CatBoost** | **`0.904564`** (`GRP-D03`, **GPU**) | `0.976574` (`AG-D02`, CPU) | **`+0.072010`** | **Upstream RTX 4060 GPU vượt trội** (1200t d7 vs 400t d6 CPU) |
| **Tuned CatBoost** | **`0.864304`** (`GRP-D05`, **GPU**) | `0.897060` (`AG-D05`, CPU) | **`+0.032756`** | **Upstream RTX 4060 GPU vượt trội** (1600t d9 vs 500–800t d7–8 CPU) |
| **Ridge tuyến tính** | `1.090720` (`GRP-D01`, 44 cột) | `1.087084` (`AG-D03`, 52 cột) | `-0.003636` | Chênh rất nhỏ (`7.4×` nhỏ hơn khoảng cách Task C trên GBDT) |
| **Final Ensemble** | `0.834470` (`GRP-D06`, shared same-OOF) | `0.802803` (`AG-D06_CF`, per-meter CF) | **`-0.031667`** | Tham chiếu cùng same-OOF: `AG-D06_SELCV = 0.801895`; `AG-D06_CF` không phải nested CV |

- **Cảnh báo KHÔNG diễn giải nhân quả cho chênh lệch Task C:** Về mặt số học, hiệu số Task C (`-0.026984`) tương đương `85.2%` hiệu số ensemble cuối (`-0.031667`), nhưng **KHÔNG được diễn giải đây là quy công nhân quả (causal attribution)** do các giai đoạn tương tác phi tuyến và môi trường/HPO khác nhau. Đặc biệt, động lực lớn giữa `AG-C07` và `GRP-C06b` nằm ở **biểu diễn lịch năm**: nhánh upstream `GRP-C08` chỉ dùng cặp mượt `sin_doy/cos_doy` (`0.873318`), trong khi `AG-C07` giữ thêm biến số nguyên thô `month` và `dayofyear`. Dưới **CV chia tháng xen kẽ `(month - 1) % 4`**, các split trục trên `month`/`dayofyear` trộn lẫn *hai* hiệu ứng: (a) chuyển pha mùa vụ / lịch học kỳ đại học có thật (`Education = 37.9%`) và (b) **nội suy trong năm sắc hơn** giữa hai tháng train kề sát mỗi tháng validation (chứng cứ đối chiếu: trên Ridge tuyến tính chỉ lệch **`-0.003636`**, còn holdout thời gian `T1–9 → T10–12` của `AG-D06_CF` đạt **`1.032539`**, `M0 = 0.591731`, nhãn `DIAGNOSTIC`, không độc lập — xem Mục 8).
- **Ghi nhận công bằng đóng góp CatBoost GPU của upstream:** Trên phần cứng GPU RTX 4060, CatBoost của `MinhAgain` vượt rõ rệt CatBoost CPU trên cả mặc định (`-0.072010`) lẫn tinh chỉnh (`-0.032756`). Dưới chính sách zero-retrain Option A (`DEC-023`/`DEC-P10-01`), không chạy thêm mô hình CatBoost ở Phase 10; hướng thử CatBoost GPU trên `AG-C07` và kiểm tra độ nhạy bỏ `month`/`dayofyear` thô được ghi nhận rõ trong hàng đợi `v2.0` (Mục 13).

---

## 7. Ablation toàn pipeline (Conditional LOCO — `REV-03`)

> **Khung diễn giải bắt buộc (`REV-03` / `DEC-024`):** Thí nghiệm dưới đây là **Conditional Leave-One-Component-Out (Conditional LOCO)** — phép kiểm định độ nhạy *có điều kiện* khi giữ nguyên công thức siêu tham số/trọng số chọn trên `FINAL`, **tuyệt đối KHÔNG diễn giải các `Δ vs FINAL` là đóng góp nhân quả (causal component contribution)**. Các con số thực nghiệm chuẩn trong `results/ablation_pipeline.csv` được giữ nguyên vẹn (`48/48` fold cho `NO_A/NO_B/NO_C`, tái sử dụng OOF đã xác minh cho `FINAL`/`NO_D`, tổng `211.08` phút, peak **`5.3714 GiB`**):

| `exp_id` | Bỏ thành phần | Cột | `rmsle` | `rmsle_all_rows` | `Δ vs FINAL` | `M0` | `M1` | `M2` | `M3` | Xấu đi | Xếp hạng |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **`FINAL`** | *(không)* | 52 | **0.802803** | 1.055476 | 0.000000 | 0.483660 | 1.034224 | 1.133342 | 1.292546 | — | baseline |
| `NO_C` | Task C (features) | 7 | 0.954249 | 1.160036 | **+0.151446** | 0.604683 | 1.213918 | 1.358698 | 1.446549 | `4/4` | **#1** `component_helpful` |
| `NO_D` | Task D (tune/ens) | 52 | 0.837973 | 1.083598 | **+0.035170** | 0.499047 | 1.087972 | 1.190159 | 1.333137 | `4/4` | **#2** `component_helpful` |
| `NO_B` | Task B (cleaning) | 52 | 0.816542 | **0.813198**† | **+0.013738** | 0.508182 | 1.044915 | 1.144254 | 1.291577 | `3/4` | **#3** `component_helpful` |
| `NO_A` | Task A (data prep) | 52 | 0.807435 | 1.057038 | **+0.004631** | 0.485140 | 1.041721 | 1.143912 | 1.292874 | `4/4` | **#4** `component_helpful` |

- **†Bằng chứng định lượng về bẫy ghi nhớ `NO_B` (xác minh bởi `qa-verifier`, `#69`):** Trên đúng **`348,560` dòng lỗi `0.0` Site 0 `M0 < 2016-05-21`** bị loại khỏi `eval_mask`, **`NO_B` đạt RMSLE = `0.592150`** (vì học thuộc `0.0` giả!) so với **`D06` = `5.279875`** (dự đoán phụ tải điện thật!). Điều này kéo `all_rows` của `NO_B` xuống `0.813198`, nhưng trên `19,867,540` dòng sạch `FINAL` thấp hơn **`-0.013738`** (`M0 -0.024522`; riêng `M3` cải thiện nhẹ `-0.000969`).
- **7 điểm khác biệt giao thức giữa `FINAL` và `NO_A/B/C/D` (kiểm toán mã nguồn `scripts/evaluate.py`, `REV-03`):**

| # | Trục giao thức | `FINAL` | `NO_A / NO_B / NO_C` | `NO_D` | Tác động diễn giải |
|---:|---|---|---|---|---|
| 1 | **Nguồn trọng số blend** | Trọng số riêng từng fold `cf_per_fold_w[k]` | 1 vector trung bình cố định `selected_weights` (`cf_mean_w`) | Mô hình đơn (`w=1.0`) | Tạo độ lệch mốc `-0.000890` (xem đối chứng chẩn đoán dưới đây) |
| 2 | **Thứ tự clip `>= 0`** | Clip `>= 0` **trước** khi blend | Cộng thô rồi clip `>= 0` **sau** khi blend | Clip trên `D00` | Sai khác biên nhỏ quanh `pred_log = 0` |
| 3 | **Điều kiện dừng (ES)** | Base OOF dùng outer-val ES chưa che mask | Chạy lại outer-val ES chưa che mask | `D00` cố định `300` cây, **không ES** (`reference_cv`) | `NO_D` gộp chung cả tác động bỏ ES, tuning lẫn ensemble |
| 4 | **`NO_A` rolling & cờ thiếu** | Lưới đều `26,304h/site`, cờ tạo trước nội suy | Rolling theo **số dòng** trải qua **`3,848` giờ khuyết**; fallback `isna()` giữ **`52` cột** | Như `FINAL` | Cửa sổ trượt giãn >24h/72h tại các site khuyết giờ |
| 5 | **`NO_B` `clean_fn = None`** | Làm sạch `B05` (`-2.1467%`) | Giữ vùng lỗi Site 0 → ghi nhớ `0.592150` vs `5.279875` (`all_rows = 0.813198`) | Như `FINAL` | Đồng thời làm thay đổi điểm dừng ES trên `M0-F0/F1` |
| 6 | **`NO_C` chuyển siêu tham số** | HPs tune cho `52` cột | Áp nguyên HPs `52` cột (`colsample 0.55–0.65`, `leaves 223–255`) lên **`7` cột** | Như `FINAL` | Thổi phồng `+0.007051` so với `AG-C00` (cận trên nhạy có điều kiện) |
| 7 | **Metadata checkpoint** | Lưu đủ `best_iteration` thành phần | Checkpoint `EnsembleModel` ghi `best_iteration: null` | `300` | Hạn chế siêu dữ liệu log, không đổi dự đoán |

- **Bằng chứng chẩn đoán Phase 09 *(diagnostic evidence — KHÔNG phải thí nghiệm độc lập mới, 0 retrain)*:**
  - `FINAL@cf_mean_w` = **`0.801913`** (`all_rows = 1.055154`, offset **`-0.000890`** so với `FINAL = 0.802803`; chiều và thứ hạng **không đổi**).
  - `NO_C` (`0.954249`) vs `AG-C00` (`0.947198`) = **`+0.007051`** (định lượng hiệu ứng thổi phồng do chuyển siêu tham số 52 cột sang 7 cột).
  - `NO_D_SINGLE_DEF` = `AG-D01 (0.811162) − FINAL (0.802803)` = **`+0.008359`** (tham chiếu tách tuning + ensemble khỏi mặc định LightGBM có ES).
- Các `Δ` Conditional LOCO **không** cộng tuyến tính thành `A00 − FINAL` do tương tác phi tuyến giữa các giai đoạn và 7 điểm lệch nêu trên.

![Ablation toàn pipeline Conditional LOCO](figures/P_pipeline_ablation.png)
*Hình 9 (`P_pipeline_ablation.png`, `1754×769`, **Actual full**): Độ lệch RMSLE Conditional LOCO khi rút từng thành phần khỏi `FINAL` (nhãn đồ thị gốc giữ nguyên từ Phase 04; diễn giải không nhân quả theo `REV-03`).*

---

## 8. Đánh giá theo thời gian (`T1–9 → T10–12` — `DIAGNOSTIC`)

Tuân thủ **`DEC-011`**, huấn luyện trên `T1–9` (`15,052,908` dòng → `B05` loại `2.7488%`, giữ `14,639,130` dòng) và chấm trên **`T10–12` (`5,163,192` dòng, giữ 100%)**. Cố định `round(mean_cv_best_iter)` (`used_early_stopping_on_val = false`, không nhìn nhãn Q4; `19.44` phút, peak `5.3788 GiB`), nhưng **gắn nhãn `DIAGNOSTIC` (`independent = false`)** vì đặc trưng/tham số/trọng số đã chọn qua CV cả năm 2016:

| Lát cắt | Train giữ (`B05`) | Val (`T10–12`) | Holdout RMSLE | 4-Fold CV `D06` | Chênh lệch (`Temp − CV`) |
|---|---:|---:|---:|---:|---:|
| **`ALL_METERS_POOLED`** | `14,639,130` | `5,163,192` | **1.032539** | `0.802803` | **`+0.229735`** *(full-precision)* |
| **`M0` *(mốc hợp đồng)*** | `8,634,159` | `3,060,976` | **0.591731** | `0.483660` | `+0.108071` |
| `M1` (Nước lạnh) | `3,072,156` | `1,081,665` | `1.390007` | `1.034224` | `+0.355783` |
| `M2` (Hơi nước) | `1,990,871` | `701,454` | `1.449256` | `1.133342` | `+0.315914` |
| `M3` (Nước nóng) | `941,944` | `319,097` | `1.650888` | `1.292546` | `+0.358342` |

*Giải thích khoảng cách **`+0.229735`** (`1.03253868 − 0.80280339`):* Trên modulo-4 CV, `month`/`dayofyear` nội suy mượt giữa hai tháng kề nhau; còn ở `T1–9 → T10–12`, mô hình phải **ngoại suy hoàn toàn** sang pha chuyển mùa thu–đông Q4 chưa từng thấy (trong đó riêng Tháng 10 đã là tháng sai số cao nhất trên CV: `1.0635`). Khi huấn luyện mô hình cuối trên **đủ 12 tháng 2016**, cả 4 mùa đều được bao phủ nhưng vẫn chịu rủi ro dịch chuyển thời tiết/vận hành liên năm 2017–2018.

---

## 9. Phân tích sai số & Tầm quan trọng đặc trưng

### 9.1 Phân tích sai số streaming `D06` (`19,867,540` dòng masked, `2,380` chuỗi)

- **Phân vị phần dư (`log1p`):** `|pred − y|`: `p25 = 0.0628`, **`p50 = 0.1518`**, `p75 = 0.3378`, `p90 = 0.7941`, **`p95 = 1.4686`**, **`p99 = 3.9965`**. Có dấu (`pred − y`): `p01 = -2.2230`, `p50 = -0.0157`, **`p99 = +3.5305`** (đuôi phải nặng do các giờ `0.0` đơn lẻ chưa lọc ở từng tòa cá biệt). Vùng loại Site 0 (`348,560` dòng): `RMSLE = 5.279875`.
- **Hiệu chuẩn trung bình theo meter (`error_by_meter.csv`):**

| Meter | Số dòng masked | `rmsle` | `mae_log` | `bias_log` (`pred−y`) | `mean_y_log` | `mean_pred_log` |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `11,712,350` | `0.483660` | `0.220587` | `+0.009331` | `4.094708` | `4.104038` |
| `1` | `4,182,440` | `1.034224` | `0.506140` | `+0.046725` | `4.246052` | `4.292777` |
| `2` | `2,708,713` | `1.133342` | `0.598746` | `+0.005779` | `5.123080` | `5.128859` |
| `3` | `1,264,037` | `1.292546` | `0.740912` | `+0.008357` | `3.324528` | `3.332886` |

- **Theo Site:** Tệ nhất **Site `14` (`1.2938`, `2.50M` dòng)**, **Site `7` (`1.0939`)**, **Site `10` (`1.0526`)**, Site `9` (`1.0092`, `bias +0.0981`); tốt nhất **Site `4` (`0.2243`)**, **Site `3` (`0.3253`)**, **Site `12` (`0.4411`)**.
- **Theo `primary_use`:** Tệ nhất **`Technology/science` (`1.0694`)**, **`Healthcare` (`0.9738`)**, `Entertainment/public assembly` (`0.8907`); tốt nhất **`Parking` (`0.3056`)**, `Religious worship` (`0.3180`), `Warehouse/storage` (`0.4083`).
- **Theo Tháng:** Tệ nhất **Tháng 10 (`1.0635`, `bias = +0.1338`)** và Tháng 7 (`0.9053`, `bias = +0.0750`); tốt nhất **Tháng 2 (`0.7065`)**, Tháng 4 (`0.7116`).
- **Ví dụ chuỗi không chọn lọc thiên lệch (*worst / median / best*, `error_analysis_full.json`):**
  - *Tệ nhất:* `bldg 1021` (`S10, M3, RMSLE=4.5549, n=8,775`), `bldg 53` (`S0, M0, 4.1416, n=207`), `bldg 783` (`S6, M2, 3.0805, n=2,657`).
  - *Trung vị đại diện (quanh `p50 ≈ 0.441` của `2,380` chuỗi):* `bldg 727` (`S5, M0, 0.4414`), `bldg 1289` (`S14, M0, 0.4416`), `bldg 1361` (`S15, M1, 0.4424`) *(trong 10 chuỗi trung vị `0.4382–0.4438`, bắt đầu từ `bldg 842` `0.4382`)*.
  - *Tốt nhất:* `bldg 633` (`S4, M0, 0.0547`), `bldg 750` (`S6, M0, 0.0616`), `bldg 780` (`S6, M0, 0.0645`).

![Phân tích sai số và phần dư D06](figures/P_error_analysis_residuals.png)
*Hình 10 (`P_error_analysis_residuals.png`, `1879×1410`, **Actual full**): Phân tầng sai số theo site, công năng, tháng và phân vị phần dư.*

### 9.2 Tầm quan trọng đặc trưng full-2016 (`results/feature_importance.csv`)

Chuẩn hóa về `100%/meter` trên `10` mô hình cây hoạt động (`8` LightGBM `gain` + `2` CatBoost `PredictionValuesChange`, tổng trọng số theo `DEC-022`; `M3 D03` Ridge `w=0.011293` tách riêng ngoài tree importance):

| Hạng | Đặc trưng | Tỷ trọng TB (`%`) | Nguồn | Vai trò vật lý theo meter |
|---:|---|---:|---|---|
| 1 | `building_id` | **41.659%** | `BASE` | Mức nền đặc trưng từng tòa (`M0 39.29%, M1 42.06%, M2 46.38%, M3 38.90%`) |
| 2 | `square_feet` | **14.057%** | `BASE` | Quy mô diện tích (rất mạnh ở `M0 33.01%`, `M2 9.40%`) |
| 3 | `apparent_temperature` | **5.070%** | `C03` | Đứng **#2 ở nước lạnh `M1` (`15.15%`)** — xác nhận tải ẩn nhiệt ẩm–nóng! |
| 4 | `site_id` | **4.772%** | `C01` | Khí hậu & đơn vị vùng (`M1 7.00%, M3 4.61%`) |
| 5 | `sqft_per_floor` | **3.482%** | `C01` | Hình học mặt sàn (`M3 4.95%, M2 4.71%`) |
| 6 | `floor_count` | **2.984%** | `A09 + C01` | Số tầng điền MICE (`M0 5.36%, M3 2.71%`) |
| 7 | `air_temp_roll_mean_24h` | **2.705%** | `C04` | Quán tính nhiệt 24h (**`M2 4.61%`, `M3 4.30%`**) |
| 8 | `air_temp_roll_mean_72h` | **2.469%** | `C04` | Quán tính nhiệt 72h (**#3 ở `M3 5.43%`**, `M2 3.14%`) |
| 9 | `year_built` | **2.382%** | `A09 + C01` | Năm xây điền MICE (`M3 3.81%, M2 2.48%`) |
| 10 | `log_square_feet` | **2.325%** | `C01` | Quy mô thang log (`M0 6.34%`) |

![Top-20 đặc trưng quan trọng nhất trên mô hình full-2016](figures/P_feature_importance.png)
*Hình 11 (`P_feature_importance.png`, `1390×860`, **Actual full** `results/feature_importance.csv`): Top-20 đặc trưng trung bình trên 4 meter (xác nhận trực tiếp vai trò của `C03` `apparent_temperature` và `C04` rolling `24h/72h`).*

---

## 10. So sánh có điều kiện với nhóm khóa trước

*(Chỉ căn cứ sự kiện ghi trong `PROJECT_CONTRACT.md` §0 — **tuyệt đối không bịa điểm RMSLE của nhóm khóa trước** và **không so thẳng điểm thô** vì khác phạm vi meter, khác giao thức chia tập và khác xử lý validation.)*

| Khía cạnh | Nhóm khóa trước *(theo `PROJECT_CONTRACT.md` §0)* | Hệ thống nhóm ta (`v1.0.0`) |
|---|---|---|
| Phạm vi công tơ | Chỉ điện (`meter 0`) | Đủ **4 công tơ (`0, 1, 2, 3`)** ở đơn vị gốc (`20.22M` dòng) |
| Thời tiết & múi giờ | Chưa căn múi giờ tự động; điền `floor_count` theo bậc | `offset = 14 - peak_utc` (16/16 bất biến), lưới `26,304h/site`, gió vòng tròn, 4 cờ `*_missing` (`DEC-020`), **MICE `IterativeImputer`** |
| Làm sạch dị thường | Lọc IQR theo tòa; bỏ mọi chuỗi `0 >= 48h` | `B05`: lỗi Site 0 + outage **đồng loạt cấp site `<= 168h`** (bảo vệ số `0` mùa vụ `M1–M3` & bước `24h` Site 8); **từ chối Hampel/flatline** bằng ablation CV |
| Đặc trưng & chống rò rỉ | Biến `sin/cos` cơ bản | `52` cột `C07` (vật lý nhiệt–ẩm, `HDD/CDD` `18.3 °C`, rolling `center=False`, năm nhuận `366/365`), Hybrid LOMO đạt **`G3 PASS`**, loại ngày lễ không nguồn (`DEC-019`) |
| Mô hình & kết hợp | Ridge / Random Forest / LightGBM | **LightGBM + CatBoost + sparse Ridge**, Optuna SQLite (`standard→full`), SLSQP **cross-fitted** `DEC-022` (`11` fits) |
| Giao thức đánh giá | Chia thời gian cố định `T1–9 / T10–12` | **4-fold CV theo tháng** + LOCO full 20.2M + **holdout `T1–9→T10–12` `DIAGNOSTIC`** (`M0 = 0.591731` tham chiếu) |

---

## 11. Huấn luyện mô hình cuối 2016 & Dự đoán 2017–2018

### 11.1 Đóng băng `11` mô hình + `4` preprocessor (`scripts/train.py --profile full`, `23.25m`, peak `5.3623 GiB`)

Áp dụng `B05` trên đủ 12 tháng 2016 (**`19,782,113 / 20,216,100` giữ lại; `433,987` = `2.1467%` loại**). Quy tắc số vòng cố định (**`DEC-009`**, không early stopping, 0 nhãn test): `round(mean_cv_best_iter × 1.15)`. Toàn bộ **`4/4` `FeatureBuilder`** xác nhận `is_frozen_ = True`, `_inner_oof_maps_ = None`; toàn bộ **`11/11` mô hình** đạt reload parity **`max_abs_diff = 0.000e+00`** (`256` dòng kiểm tra). Tổng dung lượng nhị phân: **`177.61 MiB` (`186,237,146 B`)** (`177.64 MiB` gồm JSON meta).

| Meter | Thành phần | Loại | Trọng số `DEC-022` | Số vòng (`×1.15`) | Fit (s) | Kích thước (MiB) | SHA-256 `[:12]` |
|---:|---|---|---:|---:|---:|---:|---|
| `0` | `D01` / `D04` | `lgbm` / `lgbm` | `0.644605` / `0.355395` | `1,142` / `388` | `178.5` / `109.1` | `9.077` / `9.533` | `e7d5e844e167` / `f797310431cf` |
| `1` | `D01` / `D04` | `lgbm` / `lgbm` | `0.240173` / `0.759827` | `1,906` / `3,047` | `121.1` / `306.6` | `13.479` / `53.697` | `a37b6ebf673a` / `bf4aead87136` |
| `2` | `D01` / `D04` | `lgbm` / `lgbm` | `0.303277` / `0.696723` | `1,894` / `2,340` | `95.8` / `261.8` | `13.049` / `48.462` | `be2fcccb5835` / `6993b4d753a9` |
| `3` | `D01` / `D04` | `lgbm` / `lgbm` | `0.209345` / `0.546799` | `1,243` / `576` | `44.0` / `56.5` | `8.363` / `14.689` | `536eb51a81b5` / `52bd933b7ad8` |
| `3` | `D02` / `D05` | `catboost` × 2 | `0.008976` / `0.223587` | `457` / `752` | `43.3` / `139.9` | `0.512` / `6.703` | `90b815054a44` / `9e434a4bfeaa` |
| `3` | `D03` | `ridge` (`α=10`) | `0.011293` | `None` | `19.3` | `0.005` | `20ed5e084c79` |

*(4 `feature_builder.joblib` đóng băng: `11,166 / 10,958 / 11,150 / 10,478 B` = `0.042 MiB` tổng.)*

### 11.2 Suy luận chunk `41,697,600` dòng & Kiểm định `outputs/submission.csv` (`26.31m`, peak `2.6407 GiB`)

- **Cơ chế:** Nạp trọn lưới `weather_features.parquet` (`420,864` dòng `2016–2018`) **trước** khi đọc `test.csv` theo **`42` chunk nguyên tử** (`41 × 1,000,000` + `1 × 697,600`), blend trong `log1p`, kiểm tra `assert_finite_predictions`, đảo `np.clip(np.expm1(pred_log), 0.0, None)`.
- **Kết quả kiểm định streaming (đối chiếu cả `test.csv` lẫn `sample_submission.csv`):** **`PASS` (`valid=True`, `0` lỗi)**:
  - **Số dòng:** **`41,697,600`** (`+1` header `row_id,meter_reading`; `0` NaN/inf/âm/trùng/lệch `row_id`, tăng nghiêm ngặt `0..41,697,599`).
  - **Dung lượng:** **`796,110,351` bytes (`759.23 MiB`)** · **Thời gian:** `24.52m` infer + `1.79m` validate = `26.31m`.
  - **SHA-256:** **`8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`**.
  - **Điểm đảo timestamp khối site (`row_id 2,260,079 → 2,260,080`):** `52.775214` (`bldg 102, 2018-12-31 23:00`) → `49.729027` (`bldg 105, 2017-01-01 00:00`), bảo toàn thứ tự chính xác.
  - **Xác minh độc lập `G8: PASS` (`#76`, `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md`):** Tại thời điểm Phase 06, QA chạy `src.pipeline.validate_submission_streaming` ở chế độ chỉ đọc (`104.75s`, peak `1.6042 GiB`, đối chiếu cả `test.csv` & `sample_submission.csv`) + `shasum -a 256` khớp bit-for-bit. *(Trạng thái **`REV-04` trên nhánh `yuhmad`: ĐÃ SỬA** — `scripts/predict.py --validate-only` nay **chỉ đọc nghiêm ngặt theo mặc định**, không ghi đè `submission_<profile>.json`, và bổ sung cờ tùy chọn `--write-validation-report <new_path>` từ chối symlink, tệp đã tồn tại và alias manifest.)*
  - **Trạng thái Kaggle:** **`NOT SUBMITTED`** *(chủ dự án kiểm tra checksum và tự tải lên thủ công nếu muốn late submission).*

| Meter | Số dòng test | `min` | `p50` *(Sub / Train)* | `mean` *(Sub / Train)* | `p99` *(Sub / Train)* | `max` *(Sub / Train)* | `zero_frac` *(Sub / Train)* |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `24,755,760` | `0.0` | `67.10 / 62.83` | `172.84 / 170.83` | `1,576.19 / 1,629.61` | `15,952.15 / 79,769.00` | `0.002229 / 0.043958` |
| `1` | `8,724,960` | `0.0` | `101.66 / 120.49` | `533.16 / 633.36` | `5,308.22 / 5,835.11` | `2,013,047.64 / 880,374.00` | `0.047930 / 0.156967` |
| `2` | `5,676,480` | `0.0` | `247.83 / 257.81` | `8,951.93 / 13,882.19` | `26,972.48 / 27,703.10` | `34,958,225.49 / 21,904,700.00` | `0.018400 / 0.128090` |
| `3` | `2,540,400` | `0.0` | `33.71 / 39.62` | `250.71 / 385.87` | `2,750.05 / 3,676.39` | `180,389.33 / 160,187.00` | `0.056508 / 0.269251` |

*Ghi chú phân bố:* `p50` và `p99` bám sát năm 2016 trên cả 4 meter; `M0 zero_frac` giảm từ `4.40% → 0.22%` nhờ `B05` làm sạch lỗi Site 0; `M2 max = 34.96M` (`log1p ≈ 17.37`, gần ngoại lai `bldg 1099` `21.90M`) phản ánh trung thực `DEC-013` / `DEC-009` (không clip trần tùy tiện).

---

## 12. Kỹ thuật hệ thống, Tái lập & Kiểm định QA

- **Môi trường khóa (`DEC-021`):** `.venv/` CPython `3.12.4 arm64` + Homebrew `libomp 23.1.7`, `numpy==1.26.4`, `pandas==2.2.3`, `pyarrow==19.0.1`, `scikit-learn==1.5.2`, `lightgbm==4.7.0`, `catboost==1.2.10`, `optuna==5.1.0`, `scipy==1.17.1`, `pytest==9.2.0` (`requirements.txt` + `requirements-lock.txt`).
- **Kiểm soát tài nguyên (Apple M1 Pro `8P+2E`, `16.0 GiB` RAM):**
  - Khóa PID độc quyền `logs/.heavy_job.lock` (tối đa 1 tác vụ nặng đồng thời), giới hạn `6` P-core, cấm song song lồng nhau; truyền tường minh `n_jobs=6` cho `lightgbm 4.7.0`.
  - Đỉnh RSS toàn dự án **`<= 6.2427 GiB`** (`< 6.5 GiB` mềm, `< 9.5 GiB` cứng); đo đúng `ru_maxrss` bằng **bytes** trên macOS `darwin`.
  - Tổng `data/cache/` sau đủ 6 pha: **`5.7467 GiB`** (`<= 25.0 GiB`, gồm `full/pred_chunks = 759.27 MiB`).
  - Ghi nguyên tử `.tmp.<pid>` + `os.replace()`, checkpoint tự hủy khi đổi `(dataset_fingerprint, code_version, config_hash)`.
- **Nhật ký quyết định `DEC-001`–`DEC-024`:** Khóa rõ mọi điểm tinh tế, bao gồm **`DEC-023`** — giữ nguyên `10/10` `src/*.py` (**`pipeline_code_fingerprint = 44e442cf9b7fa0d07304309dab7e346e5ae7206c7d7cf6415e97b2970bf8a7a7`**, `src/features.py` SHA-256 `f27659a5ee5c`) sau `G3/G7` dưới chính sách zero-retrain Option A (`FeatureBuilder()` mặc định lập trình 6 nhóm `True`, còn pipeline tự nạp chuẩn **`C07` `52` cột** từ `results/selected_features.json`) — và **`DEC-024`** (quản trị nhánh `yuhmad`, `DEC-P09-01`–`DEC-P09-07`, `DEC-P10-01`, khép `REV-02`–`REV-06` & đính chính `ensemble_weights*.json`). *(Lưu ý: các mã commit cục bộ `a1c1aac`, `5bdfd0a`, `4f00d556` là mốc nguồn gốc offline Phase 00–07 nằm ngoài phả hệ single-parent Strategy G2 của nhánh `yuhmad`; xem `docs/YUHMAD-BRANCH-PROVENANCE.md`.)*
- **Kiểm định tự động & cổng QA độc lập (`qa-verifier`):**
  - **Mốc nền cục bộ Phase 00–07 (`G0–G11`: `12/12 PASS`):**
    - **`G0–G6: PASS`**: **`G0`** (môi trường/symlink/verbatim `config.py`/`common.py` `0` byte diff), **`G1`** (tái lập A/B full), **`G2`** (Task C `C00–C07`), **`G3`** (rò rỉ `27/27`), **`G4`** (3 họ mô hình `D00–D03`), **`G5`** (Optuna + ensemble `DEC-022`), **`G6`** (Conditional LOCO + temporal + error analysis).
    - **`G7: PASS`** (`#76`): **`15/15`** tệp nhị phân (`11` `.artifact` + `4` `feature_builder.joblib`) khớp tuyệt đối kích thước & SHA-256 **`177.61 MiB` (`186,237,146 B`; `177.64 MiB` gồm 8 JSON meta)**; `10/10` GBDT khớp `round(mean_bi × 1.15)` không early stopping; nạp lại độc lập (`0.7927 GiB`): **`4/4`** `FeatureBuilder` đóng băng (`mode="train_oof"` ném `ValueError`) & **`11/11`** mô hình hữu hạn **`repeat_diff = 0.0`**; `feature_importance.csv` (`208×8`) tổng đúng `100.0000000000%`/meter.
    - **`G8: PASS`** (`#76`): `outputs/submission.csv` **`41,697,600`** dòng, **`796,110,351 B`**, SHA-256 **`8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`**, kiểm định streaming độc lập **`104.75s`** (peak `1.6042 GiB`) đối chiếu cả `test.csv` & `sample_submission.csv`, bảo toàn đảo timestamp `row_id = 2,260,080`, **`NOT SUBMITTED`**. *(`REV-04` về `scripts/predict.py --validate-only` đã được **SỬA** ở Phase 10 trên nhánh `yuhmad`: mặc định chỉ đọc + tùy chọn `--write-validation-report <new_path>`.)*
    - **`G9: PASS`** (`#76`, offline baseline commit `5bdfd0a` / `pipeline_code_fingerprint = 44e442cf9b7f...` — **historical Phase 06 baseline**): `pytest -q` **`118 passed, 0 failed, 0 skipped`** (`18.41s`, `OMP_NUM_THREADS=2`: `test_data` 28, `test_cleaning` 24, `test_features` 11, `test_leakage` 16, `test_models` 14, `test_pipeline` 25); **`73/73`** manifest JSON nghiêm ngặt hợp lệ (`53/53` status-bearing `PASS` + `20` metadata phụ, `0` lỗi parse, `0` thiếu mã hóa thành `0`); `src/{config,common}.py` `0` byte diff; `10/10` `src/*.py` **`0` diff so với `a1c1aac`** (`44e442cf9b7fa0d07304309dab7e346e5ae7206c7d7cf6415e97b2970bf8a7a7`, `src/features.py` SHA-256 `f27659a5ee5c...`); `results/historical/*` `4/4` `0o444`; đỉnh RAM full **`6.2427 GiB < 6.5 GiB`**; `data/cache/` **`5.7467 GiB <= 25.0 GiB`**.
    - **`G10 & G11: PASS`** (`#85`, offline baseline commit `4f00d556`, `logs/workers/qa-verifier/w7_g10_g11_signoff.md`): báo cáo/slide/notebook Phase 07 (`blocks=18 cells=839 pngs=22 errors=0`, hai notebook chạy `0` lỗi — *Phase 10–11 giữ nguyên output Phase 07, chỉ sanitize chuỗi đường dẫn hiển thị theo `DEC-P09-01`, không chạy lại*) và gói `ASHRAE-GEPIII-v1.0.0-Review.zip` (`240/240` tệp, `10,728,494 B`, SHA-256 `decbe95ac58f...7e4cf`).
  - **Đối chiếu Phase 09 (`R09-01–R09-07`): `7/7 PASS`** — đối chiếu chỉ đọc với `MinhAgain/project@6c91f1f8` & `070fa41c`.
  - **Kiểm định tích hợp nhánh `yuhmad` — Phase 11 (`Q11-01–Q11-11`): `PENDING QA`** — kết quả kiểm định cuối (gồm số lượng test `pytest` sau khi bổ sung regression test `REV-04`) do Coordinator cập nhật tại `PROGRESS.md` §1.3 trước commit hoàn tất.

---

## 13. Hạn chế, Hướng phát triển & Kết luận

**Hạn chế chính:** (1) **Non-nested CV (`REV-02`):** `D06_CF` chỉ cross-fit ở tầng 8 (trọng số đơn hình), trong khi 7 tầng phía trên vẫn non-nested và bước kiểm tra inner-split ES (`DEC-006`) ở trạng thái `DEFERRED`; (2) **Early stopping unmasked:** `X_val` chưa che `eval_mask` gây dừng sớm `F0=36, F1=175` trên `D04 M0`; (3) **Biểu diễn lịch dưới CV xen kẽ:** giữ `month`/`dayofyear` thô trộn lẫn mùa vụ/học kỳ thật với nội suy sắc giữa các tháng kề (vs `GRP-C08` `sin_doy/cos_doy = 0.873318`; `T1–9→T10–12` `DIAGNOSTIC = 1.032539`); (4) **Trần số cây CPU cho `CatBoost` (`D05`, `500–800`) và `D04 M1` (`3000`):** trên GPU RTX 4060, `GRP-D05` của upstream (`0.864304`) vượt `AG-D05` CPU (`0.897060`); (5) **Conditional LOCO (`REV-03`):** có 7 điểm lệch giao thức, không diễn giải nhân quả; (6) **Nội suy thời tiết hai chiều `DEC-017`** là *transductive*, chưa phải dự báo thời gian thực, và chưa xử lý DST hay khoảng khuyết dài (`741h`); (7) **Mưa-rỗng `DEC-020`** (Sites 7/11/15), dị thường đơn tòa (`bldg 1099` `21.9M`, `bldg 1021` `4.5549`, đuôi phải `p99 = +3.5305`, Tháng 10 `1.0635`), bỏ ngày lễ thiếu nguồn (`DEC-019`), và chưa có điểm Kaggle LB (`NOT SUBMITTED`).

**Hướng phát triển (`v2.0` — chưa chạy dưới Option A):** (`P1`) CatBoost GPU `depth=8–9, iter=2000–2500` trên `AG-C07` (kế thừa thế mạnh RTX 4060 từ upstream `GRP-D05`); (`P2`) ablation bỏ `{month, dayofyear}` thô trên cả 4-fold CV & `T1–9→T10–12`; (`P3`) masked / inner-split ES hoặc `median(best_iter)` sửa dừng sớm `D04 M0`; (`P4`) thử có kiểm soát `air_temp_minus_mean24`, `air_temp_{min,max}_72h`, `log_sqft_per_floor`; (`P5`) ngày lễ gắn nhãn `EXTERNAL-PRIOR / DIAGNOSTIC`; (`P6`) độ nhạy trọng số shared vs per-meter, `D03b` (`Ridge + clipping`), lọc `0.0` đơn tòa theo `air_temperature`, và residualized LOMO.

**Kết luận:** Hệ thống đã hoàn thành trọn vẹn mục tiêu khoa học và kỹ thuật trên đủ **`20.22M` dòng train / `41.70M` dòng test** và **cả 4 loại công tơ**, kéo RMSLE trên báo cáo CV từ `1.011990` (`A00`) / `0.947198` (`B05=C00`) xuống **`0.802803` (`D06_CF`, `-20.67%` vs `A00`; tầng 8 cross-fitted trên OOF `selection_cv` — không phải independent nested CV)**, cho thấy 4/4 biến thể Conditional LOCO tăng sai số khi rút khỏi `FINAL` (độ nhạy có điều kiện, không nhân quả), giữ kỷ luật **0 target leakage**, **0 bịa đặt**, bảo toàn nguyên bản đóng góp của nhóm tại `archive/`, và vận hành gọn nhẹ trong `<= 6.24 GiB` RAM.

---

## 14. Tài liệu tham khảo

1. **Kaggle ASHRAE — Great Energy Predictor III (2019).** *How much energy will a building consume?* Cuộc thi & bộ dữ liệu chính thức Kaggle (`ashrae-energy-prediction`).
2. **Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* Advances in Neural Information Processing Systems (NeurIPS).
3. **Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018).** *CatBoost: unbiased boosting with categorical features.* Advances in Neural Information Processing Systems (NeurIPS).
4. **Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019).** *Optuna: A Next-generation Hyperparameter Optimization Framework.* ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD).
5. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research (JMLR).
6. **Hoerl, A. E., & Kennard, R. W. (1970).** *Ridge Regression: Biased Estimation for Nonorthogonal Problems.* Technometrics.
7. **Alduchov, O. A., & Eskridge, R. E. (1996).** *Improved Magnus Form Approximation of Saturation Vapor Pressure.* (Cơ sở hằng số Magnus–Tetens `a = 17.625, b = 243.04` trong `src/features.py`.)
8. **Steadman, R. G. (1994).** *Norms of apparent temperature in Australia.* (Cơ sở công thức Australian BoM `apparent_temperature` trong `src/features.py`.)
9. **Báo cáo nội bộ & hợp đồng dự án:** `PROJECT_CONTRACT.md` (v1.0) và *[Báo cáo nhóm khóa trước, trích dẫn theo `PROJECT_CONTRACT.md` §0]*.
