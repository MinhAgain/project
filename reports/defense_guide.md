# Hướng dẫn Bảo vệ & Hỏi–Đáp Phản biện (Defense Guide — 39 Q&A)

> **Dự án:** ASHRAE Great Energy Predictor III (`ashrae-energy-prediction`) — Bài tập lớn *Nhập môn Học máy và Khai phá dữ liệu* (nhánh đề xuất `yuhmad`, `DEC-P10-01`).
> **Mục tiêu tài liệu:** Giúp từng thành viên nắm vững **cơ chế toán học, đánh đổi kỹ thuật và bằng chứng số liệu thực** (không học thuộc lòng máy móc) để trả lời trực diện các câu hỏi phản biện trong `20–30 giây` và sẵn sàng đào sâu khi giảng viên truy vấn.
> **Cấu trúc mỗi câu hỏi:** **(a)** Câu hỏi phản biện thực tế · **(b)** Trả lời ngắn gọn 20–30s · **(c)** Cơ chế toán học / bằng chứng số liệu & tệp nguồn · **(d)** Lỗi trả lời cần tránh *(red flag)*.
> **Lưu ý phạm vi & tính trung thực (`DEC-010`, `DEC-024`):** Toàn bộ số liệu CV/ablation/error analysis dưới đây được trích từ các kết quả **full `20,216,100` dòng** đã chạy và kiểm chứng (`results/*.csv`, `results/*.json`, `artifacts/manifests/*.json`). Các thông số của bước huấn luyện cuối & tệp nộp bài (`11` model + `4` preprocessor `177.61 MiB`, `outputs/submission.csv` `41,697,600` dòng / `759.23 MiB` / SHA-256 `8e3f5ae3...`, biểu đồ `P_feature_importance.png` — hoàn tất ở Phase 05 `G7/G8 PASS`) được tổng hợp đầy đủ tại **`reports/final_report.md`** Mục 9.2 & 11. Mốc nền offline Phase 00–07: **`G0–G11: 12/12 PASS`** (`pipeline_code_fingerprint = 44e442cf9b7f...`); kiểm định tích hợp nhánh `yuhmad`: **Phase 11 `Q11-01–Q11-11: PENDING QA`**. Trạng thái Kaggle: **`NOT SUBMITTED`**.

### Bản đồ nhanh 11 chủ đề & 39 câu hỏi

| # | Chủ đề | Phạm vi Q&A | Phụ trách chính |
|---:|---|---|---|
| 1 | Độ đo RMSLE, biến đổi `log1p` & đơn vị gốc | `Q1–Q4` | Toàn nhóm |
| 2 | Mô hình hóa theo meter & cấu trúc tập dữ liệu | `Q5–Q7` | Data / ML |
| 3 | Task A — Múi giờ, lưới giờ, hướng gió & dữ liệu thiếu | `Q8–Q11` | Task A |
| 4 | Task B — Số `0`, outage, flatline & `eval_mask` | `Q12–Q16` | Task B |
| 5 | Task C — Đặc trưng vật lý, ngày lễ, rolling & chống rò rỉ | `Q17–Q22` | Task C |
| 6 | Task D — 3 họ mô hình & tinh chỉnh Optuna | `Q23–Q27` | Task D |
| 7 | Ensemble `D06`, `DEC-022` & Conditional LOCO | `Q28–Q30` | Task D / Tích hợp |
| 8 | Thiết kế CV, holdout thời gian & khoảng cách Kaggle | `Q31–Q33` | Toàn nhóm |
| 9 | So sánh nhóm khóa trước & các hạn chế đã biết | `Q34–Q35` | Toàn nhóm |
| 10 | Kỹ nghệ hệ thống & độ lặp lại | `Q36` | Toàn nhóm |
| 11 | Đối chiếu đa nhánh & Phản biện phương pháp (`REV-02`/`REV-03`) | `Q37–Q39` + Bảng bẫy | Toàn nhóm |

---

## 1. Độ đo RMSLE, biến đổi `log1p` & đơn vị gốc (`Q1–Q4`)

### Q1 — Công thức RMSLE là gì và tại sao chọn RMSLE thay vì RMSE cho dữ liệu năng lượng?
- **(a) Câu hỏi:** *Tại sao đề tài dùng RMSLE thay vì RMSE hay MAE thông thường?*
- **(b) Trả lời ngắn (20–30s):** Vì `meter_reading` trải qua nhiều bậc độ lớn — từ `0` đến `21,904,700` (`building_id 1099`, `M2`). Nếu dùng RMSE trên thang gốc, một vài tòa nhà siêu lớn hoặc gai đột biến sẽ thống trị toàn bộ hàm mất mát, khiến mô hình bỏ mặc hàng trăm tòa nhà nhỏ. RMSLE đo sai số **tỷ đối (tương đối)** trong không gian log, giúp cân bằng công bằng giữa tòa nhỏ và tòa lớn và dùng `+1` để xác định tại `y = 0`.
- **(c) Cơ chế & bằng chứng:**
  $$\text{RMSLE}(y, \hat{y}) = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \bigl(\ln(1 + \hat{y}_i) - \ln(1 + y_i)\bigr)^2}, \quad y_i, \hat{y}_i \ge 0.$$
  Khi $y_i, \hat{y}_i \gg 1$, $\ln(1+\hat{y}_i) - \ln(1+y_i) \approx \ln(\hat{y}_i / y_i)$. Toàn tập có `max = 79,769` (`M0`), `880,374` (`M1`), `21,904,700` (`M2`), `160,187` (`M3`) và `1,873,976` dòng `0.0` (`9.27%`). *Nguồn:* `src/common.py`, `PROJECT_CONTRACT.md` §0, `reports/task_B.md`.
- **(d) Lỗi cần tránh (red flag):** Nói "RMSLE dùng $\log(y)$ nên không xử lý được số `0`" (sai — có `+1` trong `log1p`), hoặc nhầm pooled RMSLE với trung bình cộng RMSLE của 4 fold (sai vì $\sqrt{\text{mean}(e^2)} \ne \text{mean}(\sqrt{\text{mean}_f(e^2)})$).

### Q2 — Tại sao huấn luyện trên `y_log = log1p(y)` với MSE rồi đảo bằng `clip(expm1(pred), 0, None)`?
- **(a) Câu hỏi:** *Sao không train trực tiếp bằng objective RMSLE trên `y` gốc? Đảo `expm1` có gây thiên lệch không?*
- **(b) Trả lời ngắn (20–30s):** Vì MSE trên $z = \ln(1+y)$ có đúng nghiệm tối ưu bằng RMSLE trên $y$: cực tiểu hóa $\frac{1}{N}\sum(\hat{z}_i - z_i)^2$ tương đương cực tiểu hóa $\sqrt{\frac{1}{N}\sum(\hat{z}_i - z_i)^2}$. Khi suy luận, $\hat{y} = \max(0, e^{\hat{z}} - 1)$ cắt giá trị âm (nếu mô hình tuyến tính/cây dự đoán $\hat{z} < 0$) để `log1p(ŷ)` hợp lệ.
- **(c) Cơ chế & bằng chứng:** Nếu $\hat{z}^* = \mathbb{E}[\ln(1+Y)\mid X]$ (nghiệm Bayes tối ưu của MSE trên $z$), thì $\hat{y}^* = \exp(\hat{z}^*) - 1$ chính là **nghiệm Bayes tối ưu của RMSLE** — *không* cần cộng hiệu chỉnh phương sai $+\frac{1}{2}\sigma^2$ (phép hiệu chỉnh Jensen đó chỉ dùng khi muốn tối ưu kỳ vọng $\mathbb{E}[Y\mid X]$ cho RMSE/tổng sản lượng!). Dùng `np.log1p` và `np.expm1` tránh mất chính xác gần `0`; không clip trần tùy tiện. *Nguồn:* `src/common.py`, `src/evaluation.py`, `src/pipeline.py`.
- **(d) Lỗi cần tránh (red flag):** Đề xuất cộng $+\frac{1}{2}\sigma^2$ vào $\hat{z}$ trước `expm1` để "khử bias" — làm thế sẽ **tăng** RMSLE!

### Q3 — Tính bất đối xứng của RMSLE: dự đoán thiếu vs dự đoán thừa bị phạt khác nhau thế nào?
- **(a) Câu hỏi:** *Với cùng một sai số tuyệt đối `±50`, RMSLE phạt đoán thấp hay đoán cao nặng hơn?*
- **(b) Trả lời ngắn (20–30s):** Với cùng sai số **tuyệt đối**, RMSLE phạt **đoán thiếu (under-prediction)** nặng hơn đoán thừa. Ví dụ tại `y = 100`, đoán `50` chịu lỗi `0.6833`, gấp `1.70×` so với đoán `150` (`0.4022`). Tuy nhiên trên thang **tỷ số nhân**, RMSLE gần như đối xứng: đoán giảm một nửa (`50`: `0.6833`) tương đương đoán gấp đôi (`200`: `0.6882`).
- **(c) Cơ chế & bằng chứng:** Tính trực tiếp: $|\ln 51 - \ln 101| = 0.6833$, $|\ln 151 - \ln 101| = 0.4022$, $|\ln 201 - \ln 101| = 0.6882$. Trường hợp đặc biệt gần `0`: `(y=10, ŷ=0)` và `(y=0, ŷ=10)` cùng chịu `ln(11) = 2.3979` — đó là lý do các dòng `0.0` đột ngột của tòa lỗi đẩy `p99` phần dư có dấu của `D06` lên **`+3.5305`** (vs `p01 = -2.2230`). *Nguồn:* `results/error_analysis_full.json`.
- **(d) Lỗi cần tránh (red flag):** Tuyên bố chung chung "RMSLE luôn phạt đoán thiếu hơn mọi lúc" mà quên phân biệt *sai số cộng* (`y ± Δ`) với *sai số nhân* (`y × r` vs `y / r`).

### Q4 — Tại sao không quy đổi `Site 0` từ `kBTU` sang `kWh` trước khi huấn luyện?
- **(a) Câu hỏi:** *Site 0 dùng `kBTU` (`1 kBTU ≈ 0.293071 kWh`), giữ nguyên có làm hỏng mô hình không?*
- **(b) Trả lời ngắn (20–30s):** Không — và hợp đồng bắt buộc **giữ nguyên đơn vị gốc** vì tập test Kaggle chấm theo đúng đơn vị `kBTU` của Site 0. Trên thang `log1p`, nhân một hằng số `c` tương đương **cộng hằng số** `ln(c)` (`ln(0.293071) ≈ -1.227`), nên `building_id` / `site_id` dễ dàng hấp thụ độ dịch này trong cả LightGBM, CatBoost lẫn one-hot Ridge.
- **(c) Cơ chế & bằng chứng:** Chỉ quy đổi `× 0.293071` **duy nhất trên biểu đồ EDA có ghi nhãn rõ** (`notebooks/01_eda.ipynb`, `E_site0_and_seasonal_zeros.png`) để so sánh vật lý giữa Site 0 với các site khác. Nếu lỡ đổi trong train mà quên đảo ngược `÷ 0.293071` cho riêng Site 0 lúc predict, toàn bộ Site 0 sẽ bị sai lệch `~1.23` log-unit! *Nguồn:* `PROJECT_CONTRACT.md` §1 (L37), `CONTRIBUTING.md`.
- **(d) Lỗi cần tránh (red flag):** Nói "cần đổi hết về kWh cho chuẩn hóa rồi nộp luôn" (sẽ phá hỏng submission trên Site 0!).

---

## 2. Mô hình hóa theo meter & cấu trúc tập dữ liệu (`Q5–Q7`)

### Q5 — Tại sao huấn luyện 4 mô hình riêng theo `meter ∈ {0, 1, 2, 3}` thay vì 1 mô hình gộp?
- **(a) Câu hỏi:** *Gộp cả 4 meter vào 1 mô hình có tận dụng được thêm dữ liệu (`20.2M` dòng) không?*
- **(b) Trả lời ngắn (20–30s):** Tách riêng 4 meter tốt hơn cả về **vật lý, thống kê lẫn kỹ thuật RAM**. Bốn loại meter có chiều phản ứng nhiệt độ **ngược nhau** (`M1` nước lạnh tăng mùa hè, `M2/M3` sưởi tăng mùa đông), tỷ lệ số `0` khác hẳn (`4.40%` vs `26.93%`), và phân bố dòng rất lệch (`M0` chiếm `59.66%` còn `M3` chỉ `6.25%`). Một mô hình gộp sẽ để `M0` áp đảo chia nhánh và cần RAM nạp cả `20.2M` dòng cùng lúc.
- **(c) Cơ chế & bằng chứng:** Quy mô tập train (`20,216,100` dòng, `1,449` tòa, `2,380` chuỗi): `M0` `12,060,910` (`59.66%`, `1,413` tòa), `M1` `4,182,440` (`20.69%`, `498` tòa), `M2` `2,708,713` (`13.40%`, `324` tòa), `M3` `1,264,037` (`6.25%`, `145` tòa). Tách meter còn cho phép **siêu tham số, số vòng lặp và trọng số ensemble riêng**: `M0` cần `64.5% D01 + 35.5% D04`, còn `M3` tận dụng `23.26%` CatBoost + `1.13%` Ridge (`-0.004450`). *Nguồn:* `results/best_params.json`, `results/ensemble_weights.json`, `reports/task_B.md`.
- **(d) Lỗi cần tránh (red flag):** Nói "vì `src/common.py` bắt vậy" mà không giải thích sự trái dấu vật lý của tải sưởi vs tải lạnh và mất cân bằng `59.66%` vs `6.25%`.

### Q6 — Nếu không đưa cột hằng `meter` vào `X`, mô hình có bị mất thông tin chéo giữa các meter cùng tòa không?
- **(a) Câu hỏi:** *Tòa nhà dùng nhiều điện lúc nóng có thể cũng dùng nhiều nước lạnh — tách riêng có bỏ lỡ tương tác đó không?*
- **(b) Trả lời ngắn (20–30s):** Đúng là tách riêng không dùng trực tiếp `meter_reading` của meter khác làm đầu vào — nhưng trên tập test 2017–2018, ta cũng **không có** `meter_reading` của meter nào cả! Mọi thông tin chung giữa các meter của cùng tòa (diện tích, công năng, năm xây, thời tiết địa phương) đều đã có mặt đầy đủ trong `52` đặc trưng `C07`. Một cột `meter` hằng số trong từng mô hình con chỉ là rác vô nghĩa (`DEC-018`).
- **(c) Cơ chế & bằng chứng:** Có thể khai thác đa-nhiệm (multi-task) ở mức metadata (ví dụ cờ tòa có bao nhiêu meter, hay `has_chilled_water`), nhưng không thể dùng sản lượng meter khác vì sẽ rò rỉ/không có ở test. Trong `src/models.py`, cấu hình theo meter được định tuyến qua `Model.for_meter(m)` chứ không chèn cột hằng `meter`. *Nguồn:* `DECISIONS.md` (`DEC-018`).
- **(d) Lỗi cần tránh (red flag):** Đề xuất lấy `meter_reading` của `M0` làm feature dự đoán `M1` (không tồn tại ở test!).

### Q7 — Phát hiện đảo thứ tự timestamp ở `test.csv` tại `row_id = 2,260,080` ảnh hưởng gì?
- **(a) Câu hỏi:** *Tại sao không thể vừa đọc chunk `test.csv` vừa tính rolling weather trực tiếp trên chunk?*
- **(b) Trả lời ngắn (20–30s):** Có hai lý do: (1) `test.csv` (`41,697,600` dòng) **không sắp xếp đơn điệu toàn cục theo `timestamp`** mà xếp theo từng khối `site_id` — hết Site 0 (`2,260,080` dòng = `129` cặp × `17,520h`), tại **`row_id = 2,260,080`**, timestamp nhảy ngược từ `2018-12-31 23:00` về `2017-01-01 00:00` của Site 1; (2) biên cắt chunk `1,000,000` dòng sẽ cắt đứt cửa sổ `24h/72h` và mất lịch sử cuối năm 2016.
- **(c) Cơ chế & bằng chứng:** Ngoài `first_ts_inversion` ở `row_id = 2,260,080`, `test.csv` còn `first_pair_inv` tại `row_id = 129` (xếp theo timestamp trước, `(building_id, meter)` sau trong mỗi site). Vì vậy `scripts/predict.py` **nạp sẵn toàn bộ `weather_features.parquet` (`420,864` dòng liên tục 2016–2018)** *trước* khi chia chunk, join theo `(site_id, timestamp)`, và bảo toàn **chính xác thứ tự `row_id` `0..41,697,599`**. *Nguồn:* `logs/workers/data-eng/wave0_data_env_audit.md`, `src/pipeline.py`.
- **(d) Lỗi cần tránh (red flag):** Giả định `test.csv` sorted theo thời gian rồi sort lại mà quên trả về đúng thứ tự `row_id` khi xuất `submission.csv`.

---

## 3. Task A — Múi giờ, lưới giờ, hướng gió & dữ liệu thiếu (`Q8–Q11`)

### Q8 — Công thức ước lượng múi giờ hoạt động ra sao và độ nhạy với `PEAK_LOCAL_HOUR = 14` vs `15`?
- **(a) Câu hỏi:** *Tại sao lấy mốc `14h` địa phương? Nếu đỉnh nhiệt thực tế ở nhiều nơi là `15h–16h` thì đổi sang `15h` có tốt hơn không?*
- **(b) Trả lời ngắn (20–30s):** Ta ước lượng hoàn toàn từ dữ liệu: `offset = ((14 - peak_hour_utc + 12) % 24) - 12 ∈ [-12, 11]`. Cả **16/16 site** có `peak_hour_utc` **giống hệt nhau** trên train 2016, test 2017–2018 và gộp 2016–2018. Nếu đổi đồng loạt sang `15h`, đúng là 9 site Bắc Mỹ nhích gần giờ chuẩn hơn, nhưng đồng thời đẩy **Site 0 & 8 (`-5→-4`), Site 4 (`-8→-7`) và 3 site đỉnh phẳng `1, 5, 12` (`0→+1`, biên độ đỉnh chỉ `0.033–0.075 °C`)** lệch ngược chiều.
- **(c) Cơ chế & bằng chứng:** Trên `A00→A09`, căn múi giờ **đứng một mình** (`A01`) giảm `M2 -0.008825`, `M3 -0.007564` nhưng tăng nhẹ `M0/M1` (`2/4` meter → `reject` đơn lẻ); khi **ghép với lưới giờ & nội suy** (`A07`), hiệu ứng cộng hưởng giảm `-0.004865` và cải thiện **4/4 meter**. `DJF` vs `JJA` peak shift dao động `-2h..+1h` (do độ dài ban ngày mùa hè & quán tính nhiệt, chưa xử lý DST). Giữ `PEAK_LOCAL_HOUR = 14` theo `DEC-012`. *Nguồn:* `reports/task_A.md`, `DECISIONS.md` (`DEC-012`), `figures/E_timezone_alignment.png`.
- **(d) Lỗi cần tránh (red flag):** Tự sửa tay offset dựa theo tên thành phố suy đoán từ diễn đàn Kaggle (vi phạm hợp đồng & `DEC-019`).

### Q9 — 85 site-hour bị dịch qua biên xử lý thế nào? Tại sao gọi đây là giả định `transductive`?
- **(a) Câu hỏi:** *Nội suy thời tiết hai chiều xuyên `2016↔2017` có phải là data leakage không?*
- **(b) Trả lời ngắn (20–30s):** **Không phải target leakage** vì chỉ chạm biến ngoại sinh thời tiết (không bao giờ đụng `meter_reading`), và Kaggle cung cấp sẵn cả `weather_train` lẫn `weather_test`. Tuy nhiên về mặt học thuật đây là giả định **transductive** (ngoại tuyến), **không được gọi là dự báo nhân quả thời gian thực (online causal forecasting)** vì có dùng quan sát thời tiết tương lai để điền khuyết.
- **(c) Cơ chế & bằng chứng:** Tổng 13 site `offset < 0` có $\sum|\text{offset}| = \mathbf{85}$ site-hour: (1) đầu 2016 dịch về `2015-12-31` → **`77` dòng thực bị loại** (`8` vốn khuyết); (2) tối `2016-12-31` địa phương kéo **`79` dòng từ `weather_test.csv`** (`6` vốn khuyết); (3) đuôi `2018-12-31` có **`85` giờ khuyết cưỡng bức** (+1 giờ gốc Site 10 `04:00`) được forward-fill; (4) `2016-12-31 23:00 ↔ 2017-01-01 00:00` có **9 site** có cột bắc cầu qua biên (Site 5 nối cả 5 cột hoạt động). *Nguồn:* `DECISIONS.md` (`DEC-017`), `reports/task_A.md` §2.
- **(d) Lỗi cần tránh (red flag):** Khẳng định pipeline là "100% causal real-time" — sai vì `prepare_weather` dùng `interpolate(limit_direction="both")`.

### Q10 — Tại sao `wind_direction` cần nội suy vòng tròn `(sin, cos)` và phát hiện `DEC-020` ở `precip_depth_1_hr` là gì?
- **(a) Câu hỏi:** *Sao không nội suy tuyến tính thẳng cho mọi cột thời tiết? Có cột nào nội suy gây méo dữ liệu không?*
- **(b) Trả lời ngắn (20–30s):** Với `wind_direction` (`0°–360°`), nội suy tuyến tính giữa `350°` và `10°` sẽ ra **`180°` (ngược hoàn toàn hướng gió!)**, nên ta nội suy `(sin θ, cos θ)` rồi khôi phục bằng `atan2 % 360°` (có fallback `.ffill().bfill()` tại điểm đối cực `180°`). Còn với **`precip_depth_1_hr` (`DEC-020`)**, ta phát hiện **Site 7 & 11 (`90.4%` NaN) và Site 15 (`77.7%` NaN) có ĐÚNG `0` giá trị `0.0`** — giờ khô được mã hóa là `NaN`!
- **(c) Cơ chế & bằng chứng:** Trên `S7/S11`: `2,528` dòng non-null đều `> 0` (`0` trace `-1`, `0` số `0.0`). Trên `S15`: `5,869` non-null gồm `3,987` trace `-1`, **`0` số `0.0`**, `1,882 > 0`. Khi nội suy tuyến tính, các chuỗi giờ khô bị bắc cầu bởi số **khác `0`**. Thực nghiệm Task A chứng minh **4 cờ `*_missing` vô tác dụng trước nội suy (`A03`: `Δ = 0.000000`) nhưng giảm `-0.000281` *sau* nội suy (`A08` vs `A07`)** — và đặc biệt bắt buộc phải giữ **`precip_depth_1_hr_missing`** trong Task C (`DEC-020`). Ngoài ra, `6` cặp `(site_id, col)` thiếu 100% được giữ `NaN` nguyên vẹn. *Nguồn:* `src/data.py`, `DECISIONS.md` (`DEC-020`), `figures/E_missingness_metadata_weather.png`.
- **(d) Lỗi cần tránh (red flag):** Nội suy `precip_depth_1_hr` rồi xóa bỏ cờ `*_missing` hoặc tạo đặc trưng "tổng lượng mưa 72h" mà không nhận ra giờ khô của Sites 7/11/15 đã bị điền khác `0`.

### Q11 — Tại sao chọn MICE (`IterativeImputer`) cho metadata tòa nhà thay vì `KNN`, và lỗi `sklearn 1.5.2` nào đã bị bắt?
- **(a) Câu hỏi:** *`year_built` thiếu `53.42%`, `floor_count` thiếu `75.50%` — điền có tạo nhiễu không? Sao không để `NaN`?*
- **(b) Trả lời ngắn (20–30s):** Ta thử 4 chiến lược: giữ `NaN` (`A00`), nhóm không rõ (`A04`: `-0.000025`), `KNNImputer` (`A05`: **xấu đi `+0.000171`**, `1/4` meter tốt), và `IterativeImputer` MICE (`BayesianRidge` có điều chuẩn L2, `A06`: `-0.000239`; ghép vào `A08 → A09` giảm thêm `-0.000387` xuống `1.006462` repro). `KNN` nhiễu vì `year_built` tương quan rất yếu với `square_feet` (`r = 0.0766`), còn MICE tận dụng `r = 0.5665` cho `floor_count` và co `year_built` êm về trung bình `primary_use` (loại `site_id` vì 8–9 site thiếu 100%).
- **(c) Cơ chế & bằng chứng:** Khi tích hợp sang `scikit-learn==1.5.2`, ta bắt được lỗi thư viện: truyền **`IterativeImputer(keep_empty_features=True)` âm thầm suy biến về điền trung bình (`year_built = 1968.0`, ảnh hưởng `755` `year_built` & `882` `floor_count` dòng)** ngay cả khi 0 cột nào rỗng! Ngoài ra cấp phát buffer C-order đổi stride phá hòa của `KNNImputer` trên 5 tòa `Parking` đồng khoảng cách (`sqft=387,638`). Sửa bằng cách **lọc `active_cols` trước `StandardScaler`/imputer** (`keep_empty_features=False`), khôi phục **bit-exact parity `8/8`** với `task_A/src/data.py`. *Nguồn:* `src/data.py` L330–352, `logs/workers/data-eng/w1_data_core.md`.
- **(d) Lỗi cần tránh (red flag):** Đưa `meter_reading` vào imputer (gây target leakage!) hoặc đưa `site_id` vào khi 8/16 site thiếu 100% `year_built` và 9/16 site thiếu 100% `floor_count`.

---

## 4. Task B — Số `0`, outage, flatline & `eval_mask` (`Q12–Q16`)

### Q12 — Tại sao chọn `B05` (`0.947198`) dù `B03a` (`0.947184`) thấp hơn `0.000014`?
- **(a) Câu hỏi:** *Nếu `B03a` tốt hơn `B05` trên CV thì sao không chọn `B03a`?*
- **(b) Trả lời ngắn (20–30s):** Chênh lệch chỉ **`0.000014`** — nhỏ hơn **`35×`** ngưỡng ý nghĩa `0.0005` (`significant_0005 = False`, nhiễu thống kê), trong khi `M1, M2, M3` trùng khít 100%. Quan trọng hơn, `B03a` chỉ xóa dòng `== 0` nên để sót **`3,989` dòng nhiễu** bên trong cửa sổ lỗi Site 0 `M0 < 2016-05-21`; ghép `B01 + B03a` (`B05`) dọn sạch 100% cửa sổ lỗi đó, nhất quán hoàn toàn với `eval_mask` và test 2017–2018.
- **(c) Cơ chế & bằng chứng:** Full-2016 `B05` loại **`433,987 / 20,216,100` (`2.1467%`)**: `M0` `372,241` (`3.0863%`), `M1` `36,741` (`0.8785%`), `M2` `21,343` (`0.7879%`), `M3` `3,662` (`0.2897%`). So với `B00` (`1.017312`), `B05` giảm **`-0.070114`** (`4/4` meter: `M0 -0.167778, M1 -0.007228, M2 -0.004219, M3 -0.001771`). Tái lập khớp lịch sử **`0.000000` diff**! *Nguồn:* `results/ablation_B_details.csv`, `reports/task_B.md`.
- **(d) Lỗi cần tránh (red flag):** Che giấu việc `B03a` nhỉnh hơn `0.000014` hoặc nói `B05` loại ít dòng hơn `B03a` (sai: `433,987 > 429,998`).

### Q13 — Bẫy `rmsle_all_rows`: Tại sao `B05` (`1.165051`) và `FINAL` (`1.055476`) có `all_rows` CAO HƠN `NO_B` (`0.813198`)?
- **(a) Câu hỏi:** *Nhìn cột `rmsle_all_rows`, bỏ Task B (`NO_B`) được `0.813` còn giữ Task B (`FINAL`) tận `1.055` — chẳng phải làm sạch đang làm mô hình tệ đi sao?*
- **(b) Trả lời ngắn (20–30s):** **Ngược lại hoàn toàn — đây chính là bằng chứng sắc nét nhất giải thích vì sao `eval_mask` tồn tại!** Trong `NO_B`, mô hình **học thuộc `348,560` dòng lỗi `0.0`** của Site 0 `M0 < 2016-05-21` nên đoán đúng số `0` giả đó trên validation chưa che, kéo `all_rows` xuống `0.813198`. Còn `FINAL` loại đoạn lỗi khỏi train để dự đoán phụ tải điện **thật**, nên sai số trên vùng lỗi bị loại tăng lên **`5.279875`**, nhưng trên **`19,867,540` dòng sạch (`eval_mask`) lại tốt hơn hẳn (`0.802803` vs `0.816542`, giảm `-0.013738`)**!
- **(c) Cơ chế & bằng chứng:** Trên tập test 2017–2018, cảm biến điện Site 0 đã được sửa (tỷ lệ `== 0` sau `2016-05-21` rớt từ `98.86%` xuống `0.33%`). Nếu đánh giá theo `all_rows`, ta sẽ chọn nhầm mô hình đoán `0` cho Site 0 vào mùa xuân 2017–2018! Luôn báo cáo **song song** cả `rmsle` (`eval_mask`) và `rmsle_all_rows`. *Nguồn:* `results/ablation_pipeline_details.csv`, `results/error_analysis_full.json`.
- **(d) Lỗi cần tránh (red flag):** Xóa `348,560` dòng lỗi khỏi tập **validation** rồi gọi đó là `all_rows`, hoặc hoảng hốt tưởng `NO_B` thắng `FINAL`.

### Q14 — Làm sao phân biệt số `0` lỗi với số `0` tắt HVAC theo mùa hợp lệ và chuỗi `24h` của Site 8?
- **(a) Câu hỏi:** *Nhóm khóa trước xóa mọi chuỗi `0 >= 48h`; sao nhóm bạn không làm vậy?*
- **(b) Trả lời ngắn (20–30s):** Vì `M1–M3` có tỷ lệ tắt máy theo mùa cực cao: `M1` mùa đông lên tới `27.87%` (Site 10: `62.6%`, Site 11: `67.2%`), `M3` mùa hè `39.29%`, chuỗi `0 >= 48h` chiếm `5.63%–16.83%`. Xóa chúng sẽ hủy hoại hoàn toàn khả năng dự đoán mùa tắt máy! Còn ở **Site 8 `M0`**, **`91.86%`** dòng nằm trong chuỗi hằng số dương đúng **`24h`** (đồng hồ cập nhật theo bước ngày). `B05` chỉ xóa **outage đồng loạt toàn site** (`n_bldg >= 5`, `zero_frac >= {0.80, 0.90, 0.85, 0.90}`) kèm **trần độ dài `<= 168h` (7 ngày) cho `M1–M3`**, và **tắt hẳn flatline** (`0.00%` bị xóa ở Site 8).
- **(c) Cơ chế & bằng chứng:** Quy tắc 3 (`rule_site_zero_outage`) chỉ xóa dòng `== 0` (`bad = in_flag & is_zero`), **giữ nguyên** các dòng `> 0` của tòa không bị lỗi trong cùng site-hour. Các đợt outage thật kéo dài vài giờ đến vài ngày (như 2 sọc đỏ T7/T10 Site 9), còn pha tắt HVAC mùa đông/hè kéo dài nhiều tuần (`> 168h`) nên được bảo vệ. *Nguồn:* `src/cleaning.py`, `reports/task_B.md`, `figures/B_eda_zero_seasonality.png`, `figures/B_before_after_heatmap.png`.
- **(d) Lỗi cần tránh (red flag):** Nói "mọi số `0` là mất điện/lỗi cảm biến".

### Q15 — Tại sao `dt != 1h` phải ngắt chuỗi, có bị cắt đoạn biên tháng CV không, và sao loại Hampel/flatline?
- **(a) Câu hỏi:** *Trong 4-fold CV thiếu 3 tháng validation, ngắt tại `dt != 3600s` có cắt nhầm pha tắt HVAC dài thành `<= 168h` không? Và tại sao Hampel/flatline đều bị `reject`?*
- **(b) Trả lời ngắn (20–30s):** Phải ngắt tại `dt != 3600s` để không nối liền tháng 1 với tháng 3 qua tháng 2 bị giữ ra. Về lý thuyết có thể sinh "mẩu cụt" `<= 168h` ở biên tháng, nhưng ta đã **đối soát thực nghiệm trên đủ năm 2016: sai lệch bằng đúng `0` dòng trên cả 4/4 meter** (`sum(4 folds) / 3 = 1,301,961 / 3 = 433,987.00`). Còn flatline (`B02a/b`) và Hampel (`B04a/b`) bị `reject` vì trên **validation giữ nguyên**, các tòa treo hằng số xuyên nhiều tháng và các đỉnh phụ tải thực đều xuất hiện ở cả validation — cắt khỏi train làm mô hình mất mức nền hoặc dưới-ước lượng đỉnh.
- **(c) Cơ chế & bằng chứng:** `B02a` (`-0.029338`, chỉ `1/4` meter tốt, `M0=0.679305` kém `B01` `+0.091037`), `B02b` (`+0.005662`, `1/4`), `B04a` (`+0.002525`, `0/4`), `B04b` cực chặt (`0.01%` dòng, `+0.000489`, `0/4`). Bảng 4-fold `B05`: `M0 [241646, 292761, 284543, 297773]`, `M1 [27185, 21985, 26716, 34337]`, `M2 [16967, 13790, 13106, 20166]`, `M3 [2827, 2793, 3218, 2148]` → tổng `/ 3 == [372241, 36741, 21343, 3662]`. *Nguồn:* `logs/workers/data-eng/w1_full_ab_repro.md` §4.1, `reports/task_B.md`.
- **(d) Lỗi cần tránh (red flag):** Xóa outlier trên validation để ép Hampel "trông có vẻ cải thiện".

### Q16 — Giải thích kiểm chứng vi mô 6 dòng (`building_id=45`) và vì sao `B00` (`1.017312`) > `A09` (`1.006462`)?
- **(a) Câu hỏi:** *Hai con số chi tiết: (1) sao `3,983` dòng dương lại thành `3,989` dòng sót dưới `B03a`? (2) sao `B00` dùng dữ liệu đã chuẩn hóa `A09` mà lại tệ hơn cả `A00` thô (`1.011990`)?*
- **(b) Trả lời ngắn (20–30s):** (1) `3,989 − 3,983 = 6` dòng chính xác là **6 dòng `0.0` của `building_id = 45`** trong 6 giờ khôi phục `2016-05-20 18:00..23:00` (khi chỉ `1/102 = 0.98% < 80%` tòa bằng `0`, nên `B03a` giữ lại). (2) `B00` **không tệ vì dữ liệu `A09`** mà vì **đổi bộ đặc trưng**: `A00/A09` dùng `AFeatures` (**14 / 18 cột**), còn `B00` quay về `BasicFeatures` (**7 cột**, bỏ rơi 11 cột). Vì thế **tuyệt đối không cộng dồn `delta` của Task A và Task B!**
- **(c) Cơ chế & bằng chứng:** Cửa sổ Site 0 `M0 < 2016-05-21`: `348,560 = 344,577` zeros `+ 3,983` positives; `B03a` loại `344,571` zeros (`3,377/3,384h`; giờ thứ 7 `<0.80` là `2016-05-01 19:00` với `0/102` zero) → sót `3,989`; `429,998 + 3,989 = 433,987`. Chênh lệch baseline: `B00 − A09 = +0.010850` (mọi meter xấu đi); `B05` (7 cột) thậm chí kém `A09` (18 cột) trên `M2` (`+0.005859`) và `M3` (`+0.004939`) cho tới khi `C01` khôi phục đủ cột (`M2 → 1.348323`, `M3 → 1.444460`). *Nguồn:* `DECISIONS.md` (`DEC-014`), `reports/task_B.md`.
- **(d) Lỗi cần tránh (red flag):** Cộng `-0.005528 + (-0.070114) = -0.075642` rồi bảo đó là mức giảm từ `A00` đến `B05` (sai lệch `AFeatures` vs `BasicFeatures`!).

---

## 5. Task C — Đặc trưng vật lý, ngày lễ, rolling & chống rò rỉ (`Q17–Q22`)

### Q17 — Công thức & đơn vị của `relative_humidity`, `apparent_temperature`, và `hdd_hourly`/`cdd_hourly`?
- **(a) Câu hỏi:** *Hãy giải thích cơ sở vật lý của các đặc trưng thời tiết `C03` và phân biệt `hdd_hourly` với daily HDD.*
- **(b) Trả lời ngắn (20–30s):** Tải HVAC không chỉ phụ thuộc nhiệt độ bầu khô $T$ mà còn ẩm (tải ẩn nhiệt của `M1`) và gió (tổn thất nhiệt đối lưu). Ta tính `RH` (`[0,100]%`) theo Magnus–Tetens (`17.625 / 243.04`), nhiệt độ biểu kiến `AT` (`°C`) theo Steadman (1994) Australian BoM (`T + 0.33e - 0.70v - 4.00`), độ chênh điểm sương `T - Td`, và `hdd_hourly`/`cdd_hourly` quanh ngưỡng ASHRAE khóa sẵn **`18.3 °C` (`65 °F`)**. Điểm cần phân biệt: đơn vị ở đây là **`°C·h` (độ-giờ)**, còn **daily HDD/CDD (`°C·day`) bằng tổng 24 giờ chia 24**.
- **(c) Cơ chế & bằng chứng:** `HDD_h = max(0, 18.3 - T)`, `CDD_h = max(0, T - 18.3)`; `e = (RH/100) * 6.105 * exp(17.27*T / (237.7+T))` hPa (kẹp số mũ `[-50, 50]` chống tràn, mẫu số `> 1e-6`, `0` giá trị `±inf`). `C03` đơn lẻ giảm `-0.000959` (`3/4` meter nhiệt `M1/M2/M3` đều cải thiện: `-0.001243 / -0.004486 / -0.003737`). *Nguồn:* `src/features.py` L265–272, L370–436, `reports/task_C.md`.
- **(d) Lỗi cần tránh (red flag):** Nhầm `hdd_hourly` là `°C·day` hoặc tune `base_temp_c` trên tập validation rồi quên báo cáo.

### Q18 — Tại sao rolling weather `C04` dùng `center=False`, `ddof=0` và tính trước khi chunk test?
- **(a) Câu hỏi:** *Tại sao cần rolling `24h/72h` (`-0.005465`)? Khác gì với nội suy hai chiều ở Task A?*
- **(b) Trả lời ngắn (20–30s):** Tòa nhà có **quán tính nhiệt (thermal mass)** — tường bê tông giữ nóng/lạnh từ 1–3 ngày trước, nên tải `M1/M2/M3` phụ thuộc mạnh vào nhiệt độ quá khứ `24h/72h` (`M1 -0.014662`, `M3 -0.016841`). Ta bắt buộc **`center=False`** (chỉ nhìn hiện tại và quá khứ), **`ddof=0` + `min_periods=1`** (giờ đầu `std = 0.0`, không sinh `NaN` giả), tách biệt theo `site_id`, và chạy trên **toàn lưới 2016–2018 liên tục** *trước* khi chia chunk test để không đứt cửa sổ.
- **(c) Cơ chế & bằng chứng:** 11 cột `C04`: `air_temp_roll_{mean,std,min,max}_24h`, `air_temp_roll_{mean,std}_72h`, `dew_temp_roll_mean_{24h,72h}`, `air_temp_diff_{1h,24h}`, `air_temp_range_24h`. Kiểm định `G3` (`tests/test_leakage.py`) cộng **`+999.0 °C`** vào tương lai $t > t_0$ cho sai khác **`0.0` từng bit** tại mọi $t \le t_0$. *Lưu ý:* đầu vào `weather_prepared` vẫn có nội suy hai chiều (`DEC-017`). *Nguồn:* `src/features.py` L1161–1231, `reports/task_C.md`.
- **(d) Lỗi cần tránh (red flag):** Dùng `center=True` (nhìn tương lai trực tiếp) hoặc `ddof=1` tạo `NaN` tại giờ `0` mỗi site.

### Q19 — Tại sao nhóm LOẠI BỎ ngày lễ quốc gia (`DEC-019`) dù hợp đồng có gợi ý?
- **(a) Câu hỏi:** *Ngày lễ rất quan trọng cho tòa nhà văn phòng/trường học — sao lại bỏ?*
- **(b) Trả lời ngắn (20–30s):** Vì kiểm toán toàn bộ CSV gốc của Kaggle (`W0-SITE-EDA`) xác nhận có **0 cột `country`, `city`, `state`, `province` hay `lat/lon`**. Dữ liệu khí tượng chỉ chứng minh được 100% Bắc bán cầu và dấu vết làm tròn `°F→0.1°C` vs SI, **không đủ** để phân biệt duy nhất UK vs Ireland, ngày lễ cấp bang/tỉnh, hay lịch nghỉ đại học (trong khi `Education` chiếm **`37.9%`** tòa nhà). Chép suy đoán không chính thức từ diễn đàn làm nhãn sự thật là vi phạm tính nghiêm túc khoa học (`DEC-019`).
- **(c) Cơ chế & bằng chứng:** Thay vì ngày lễ suy đoán, `C05` thử nghiệm **8 chỉ báo lịch vận hành kiểm chứng được** (`is_business_hour`, `is_edu_summer`, `is_office_weekend`, ...), và giữ `holidays==0.110` ở trạng thái chưa dùng. Nếu sau này muốn thử nghiệm độ nhạy ngày lễ, phải trích dẫn nguồn sơ cấp xác thực và gắn nhãn `EXTERNAL-PRIOR / DIAGNOSTIC`. *Nguồn:* `DECISIONS.md` (`DEC-019`), `logs/workers/research-eda/wave0_site_metadata_summary.md` §5.
- **(d) Lỗi cần tránh (red flag):** Bịa tên thành phố cho 16 site như "sự thật chính thức của Kaggle".

### Q20 — Tại sao `C05` (`+0.024228`) bị từ chối và `C02` lại giảm rất mạnh (`-0.104281`)?
- **(a) Câu hỏi:** *`is_business_hour` hay `is_summer_break_season` nghe rất hợp lý, sao thêm vào lại làm mô hình tệ hơn tới `+0.024`?*
- **(b) Trả lời ngắn (20–30s):** Dưới ngân sách cố định `300` cây (`colsample_bytree = 1.0`), 8 cờ nhị phân **bước nhảy thô** (`month ∈ {6,7,8}` / `{12,1,2}`) tạo đứt gãy cứng ngay tại ranh giới tháng validation của modulo-4 CV và **cạnh tranh chia nhánh tham lam** với các ngưỡng mượt của `hour`/`dayofweek`, làm xấu `0/4` meter. Ngược lại `C02` (`12` đặc trưng lịch + tuần hoàn `sin/cos`, có nhận biết năm nhuận `366` vs `365`) giảm **`-0.104281` (`4/4` meter)** — nhưng ta phải ghi nhận trung thực rằng một phần đến từ **nội suy tháng liền kề** trong modulo-4 CV.
- **(c) Cơ chế & bằng chứng:** `C05` xấu cả 4 meter (`M0 +0.024770, M1 +0.017675, M2 +0.033382, M3 +0.039794`). Trong `C07` (`52` cols), `C02 + C01 + C03 + C04` đạt `0.837973` (**`-0.004944` tốt hơn `C02`**, `3/4` meter, `4/4` fold; riêng `M0` phá mốc `0.50` xuống `0.499047`). *Nguồn:* `results/ablation_C_details.csv`, `reports/task_C.md`.
- **(d) Lỗi cần tránh (red flag):** Khẳng định toàn bộ mức giảm `-0.104` của `C02` sẽ chuyển hóa 100% thành cải thiện khi ngoại suy sang năm mới chưa thấy.

### Q21 — Tại sao `C06` (LOMO target stats chống rò rỉ) lại XẤU ĐI (`+0.034367`)? Nếu dùng target encoding ngây thơ thì sao?
- **(a) Câu hỏi:** *Target encoding thường rất mạnh trên dữ liệu bảng; sao `C06` lại tệ nhất bảng (`0.981565`, `0/4` meter)? Có phải code bị lỗi không?*
- **(b) Trả lời ngắn (20–30s):** **Không phải lỗi code — mà chính vì code KHÔNG RÒ RỈ!** Mức phạt tăng **đơn điệu hoàn hảo theo độ mùa vụ của meter**: `M0` (`+0.0010`) `<<` `M1` (`+0.0356`) `<` `M2` (`+0.0607`) `<` `M3` (`+0.1253`). Dưới LOMO sạch (`block != m`), khi giữ ra một tháng đỉnh mùa đông (tải sưởi cao), trung bình `te_bldg_mean` tính từ 8 tháng còn lại bị **kéo tụt xuống thấp hơn** tháng mùa hè — tạo **dịch chuyển trung bình ngược dấu (anti-correlated seasonal mean-shift)** giữa train OOF và inference gộp đủ 9 tháng!
- **(c) Cơ chế & bằng chứng:** Ba nguyên nhân đồng thời: (1) LightGBM đã chia nhánh native trên `building_id` categorical nên trung bình tĩnh dư thừa; (2) dịch chuyển mùa ngược dấu ở LOMO; (3) `te_bldg_log_count = log1p(b_cnt)` lệch hằng số **$\ln(9/8) \approx +0.1178$** giữa 8 tháng LOMO và 9 tháng inference (và $\ln(12/11) \approx +0.0870$ trên full 2016). Nếu dùng target encoding **ngây thơ (fit trên cả train không cross-fit)**, mô hình sẽ nhìn thấy chính tháng đang dự đoán và báo **CV ảo cực đẹp rồi sụp đổ trên test**! *Nguồn:* `reports/task_C.md`, `logs/workers/qa-verifier/w2_g3_leakage_audit.md`.
- **(d) Lỗi cần tránh (red flag):** Bỏ LOMO đi để "ép `C06` cải thiện điểm CV" — đó là target leakage kinh điển!

### Q22 — Cơ chế chống rò rỉ của Hybrid `FeatureBuilder` (`DEC-007`) và tại sao không dùng target lag (`y_{t-1}`)?
- **(a) Câu hỏi:** *Làm sao `FeatureBuilder` vừa chạy được trong `common.run_cv` nguyên văn (truyền `meter_reading` vào cả `va`), vừa đảm bảo 0% leakage?*
- **(b) Trả lời ngắn (20–30s):** Qua 4 lớp bảo vệ đã đạt **Gate `G3: PASS` (`27/27` test, `0` lỗi)**: (1) **Rule 0 (quét AST)**: `transform*` không bao giờ đọc `meter_reading`; (2) **LOMO tường minh `mask = (block_ids != b)` + phương sai 2 lượt có tâm** trong `float64` (không dùng `total - block`, chống triệt tiêu số học khi nhiễu đối kháng `+1e9`); (3) **BLAKE2b 32-byte** chỉ băm `(n_rows, has_meter, building_id, meter, ts_sec)` + `hmac.compare_digest` (không bao giờ suy luận train mode từ sự có mặt của `meter_reading`); (4) **`freeze_for_inference()` & `__getstate__()`** xóa sạch `6/6` thuộc tính tạm. Không dùng **target lag (`y_{t-1}`)** vì tập test kéo dài **2 năm liên tục (2017–2018)** hoàn toàn không có lịch sử `meter_reading` thực!
- **(c) Cơ chế & bằng chứng:** Nếu dùng `total - block` trên `float64` khi một dòng có giá trị `1e9` hoặc `1e12`, phép cộng rồi trừ mất ~9–12 chữ số có nghĩa → rò rỉ thông tin qua sai số làm tròn! Vòng lặp `mask = (block_ids != b)` cho **sai khác `0.0` từng bit** trên test `1e9` và `0 / 1e12`. API nội bộ còn dùng `fit_transform_train → freeze_for_inference → transform_inference` (1 pass trên `va`, khớp `common.run_cv` với `max_oof_diff = 0.0`). *Nguồn:* `src/features.py`, `DECISIONS.md` (`DEC-007`), `logs/workers/qa-verifier/w2_g3_leakage_audit.md`.
- **(d) Lỗi cần tránh (red flag):** Viết `if "meter_reading" in df.columns: return oof_transform(df)` (sẽ vỡ ngay khi `common.run_cv` truyền `va` có sẵn cột `meter_reading`!).

---

## 6. Task D — 3 họ mô hình & tinh chỉnh Optuna (`Q23–Q27`)

### Q23 — So sánh cơ chế 3 họ mô hình: LightGBM vs CatBoost vs Ridge trên ASHRAE?
- **(a) Câu hỏi:** *Ba họ mô hình khác nhau về bản chất toán học thế nào và tại sao cần cả ba?*
- **(b) Trả lời ngắn (20–30s):** **LightGBM** xây cây **leaf-wise** (chọn lá giảm loss mạnh nhất) dựa trên histogram + phân hoạch Fisher tối ưu cho biến categorical → nhanh và sắc bén nhất (`D04 = 0.808523`). **CatBoost** xây cây **đối xứng (oblivious trees)** — mọi nút cùng độ sâu dùng chung một điều kiện chia → điều chuẩn cấu trúc mạnh, ít overfit, tạo sai số ít tương quan với LightGBM (`D05 = 0.897060`, chiếm **`23.26%`** trên `M3`). **Ridge** là mô hình **tuyến tính L2** trên ma trận thưa one-hot (`D03 = 1.087084`), không học được tương tác phi tuyến HVAC (`M1–M3`) nhưng rất mượt với intercept từng tòa nhà (`M0 = 0.635589`, đóng góp `1.13%` trên `M3`).
- **(c) Cơ chế & bằng chứng:** `D01` (`0.811162`) thắng `D00` (`0.837973`) `-0.026811` (`4/4` meter, đặc biệt giải quyết dứt điểm độ lùi `M2 +0.004253` của `C07` nhờ `2000` cây + `colsample_bytree=0.8`: `1.190159 → 1.147399`, `-0.042760`!). `D02` (`0.976574`) thắng `D03` `-0.110510` nhờ phi tuyến trên `M1–M3`. *Nguồn:* `src/models.py`, `results/ablation_D_details.csv`, `reports/task_D.md`.
- **(d) Lỗi cần tránh (red flag):** Gọi LightGBM và CatBoost là "giống nhau chỉ khác thư viện" (quên leaf-wise vs oblivious symmetric trees & target-stat CTR hoán vị).

### Q24 — Tại sao `RidgeModel` dùng `csr_matrix` `float32` + `lsqr` và không bật Hampel filter?
- **(a) Câu hỏi:** *Làm sao chạy Ridge trên `~9 triệu` dòng × `1,449` tòa mà chỉ tốn `6.24 GiB` RAM? Sao không bật Hampel riêng cho Ridge?*
- **(b) Trả lời ngắn (20–30s):** Nếu dense hóa one-hot `9M × 1,500` ở `float64` sẽ tốn `~108 GiB` RAM (tràn ngay!). `RidgeModel` giữ hoàn toàn **ma trận thưa `float32 csr_matrix`** (`OneHotEncoder(handle_unknown="ignore", sparse_output=True)`), giải bằng lặp **`solver="lsqr"`** (`alpha=10.0`, dự đoán theo chunk `1M` dòng), cấm `.toarray()`/`.todense()`. Theo **`DEC-013`**, không bật Hampel ngầm cho `D03` để bảo đảm **so sánh công bằng cùng dữ liệu làm sạch `B05`** với LightGBM và CatBoost.
- **(c) Cơ chế & bằng chứng:** Đỉnh RAM đo thật `D03`: **`6.2427 GiB`** (`< 6.5 GiB` trần mềm!), chạy `26.2628` phút. Kiểm thử `tests/test_models.py` gắn monkeypatch chặn mọi lời gọi `.toarray()`/`.todense()`. Nếu muốn thử `Ridge + Hampel` (vì `building_id 1099` có `max = 21.9M`), phải tách thành thí nghiệm riêng `D03b`. *Nguồn:* `DECISIONS.md` (`DEC-008`, `DEC-013`), `reports/task_D.md`.
- **(d) Lỗi cần tránh (red flag):** Tự ý làm sạch dữ liệu khác nhau cho từng mô hình rồi so bảng ablation chung.

### Q25 — Tại sao sàng lọc Optuna trên `standard` (`297` tòa nguyên vẹn) thay vì random row sampling hay chạy thẳng trên `full`?
- **(a) Câu hỏi:** *Tại sao không lấy ngẫu nhiên 20% số dòng để tune Optuna cho nhanh?*
- **(b) Trả lời ngắn (20–30s):** **Cấm random row sampling** trên chuỗi thời gian vì hai lý do: (1) phá vỡ chuỗi giờ liên tục khiến `B05` (`rule_site_zero_outage`, `n_bldg >= 5`, `dt == 3600s`) và `LOMO` thay đổi sai lệch; (2) cùng một tòa/ngày sẽ xuất hiện rải rác ở nhiều lát làm méo phương sai. Hồ sơ **`standard`** chọn **tất định phân tầng `297` tòa nhà nguyên vẹn** trên đủ 16 site × 4 meter (`5,475,543` dòng, **giữ đủ 8,784 giờ 2016/tòa**, dùng đúng schema `C07` `52` cột), lưu SQLite bền vững (`n_jobs=1`), rồi **bắt buộc xác nhận lại trên full `20,216,100` dòng**.
- **(c) Cơ chế & bằng chứng:** Sàng lọc `standard` tốn `37.80m` cho `D04` (`19` trial: `16` complete / `3` pruned / `0` fail, peak `2.92 GiB`) và `31.52m` cho `D05` (`12` trial: `12` complete / `0` pruned / `0` fail, peak `3.90 GiB`) — thay vì `>15 giờ` nếu tune trực tiếp trên `20.2M` dòng. Gài sẵn `enqueue_trial(t0)` để bảo đảm Optuna ít nhất bằng mốc nền. *Nguồn:* `configs/standard.yaml`, `artifacts/manifests/optuna_{lgbm,catboost}_standard_trials.json`.
- **(d) Lỗi cần tránh (red flag):** Báo điểm CV trên `standard` (ví dụ `M0 = 0.4729`) như thể là điểm full `20.2M` dòng!

### Q26 — Chẩn đoán kinh điển: Tại sao `D04` (tuned LightGBM) thắng `D01` trên `M1–M3` nhưng thua trên `M0` (`0.496349` vs `0.485590`)?
- **(a) Câu hỏi:** *Optuna đã giúp `M0` giảm từ `0.4796 → 0.4729` trên `standard`, sao lên `full` lại tệ hơn `D01` tới `+0.010759`?*
- **(b) Trả lời ngắn (20–30s):** Đây là phát hiện chẩn đoán cực hay: theo hợp đồng `common.run_cv`, **`X_val` truyền vào early stopping KHÔNG được che `eval_mask`**, nên fold `F0` (`T1, T5, T9`) và `F1` (`T2, T6, T10`) chứa hàng trăm nghìn dòng lỗi `0.0` của Site 0. Cấu hình `D04 M0` (`lr = 0.0777, num_leaves = 223`) hội tụ rất nhanh trên dữ liệu sạch, khiến RMSE trên vùng lỗi `0.0` bật tăng sớm — ép dừng ở chỉ **`36` cây (`F0`)** và **`175` cây (`F1`)**!
- **(c) Cơ chế & bằng chứng:** Chi tiết `best_iterations` `D04 M0`: **`[36, 175, 491, 647]`** (TB `337.25`) so với `D01 M0`: `[1020, 946, 1158, 848]` (TB `993.0`). Trên `F0/F1`, `D04` underfit (`0.5236` vs `0.4819`; `0.5399` vs `0.5327`), nhưng trên `F2/F3` ít lỗi Site 0 hơn, **`D04` thắng `D01`** (`0.4934` vs `0.4981`; `0.4218` vs `0.4252`). Tổng thể `D04` (`0.808523`) vẫn thắng `D01` (`0.811162`) **`-0.002639` (`3/4` meter: `M1 -0.012504, M2 -0.011837, M3 -0.008064`)**! *Nguồn:* `logs/workers/ml-eng/w3_task_d_tune.md` §2.3, `results/best_params.json`.
- **(d) Lỗi cần tránh (red flag):** Đổ lỗi cho "Optuna overfit" mà không kiểm tra mảng `best_iterations = [36, 175, 491, 647]`.

### Q27 — CatBoost `D02` chậm/yếu ra sao và tại sao `D05` bứt phá `-0.079515`?
- **(a) Câu hỏi:** *Làm sao khống chế CatBoost CPU không chạy 3–5 tiếng? Và tại sao `D05` tăng vọt so với `D02`?*
- **(b) Trả lời ngắn (20–30s):** Trước khi chạy full `D02`, ta thăm dò tốc độ trên `M0` fold 0 (`8.75M` dòng): hạ `border_count = 128` và `max_ctr_complexity = 1` cho tốc độ **`0.795 s/vòng`** (`50` vòng `44.5s`, `100` vòng `84.24s`), giúp `D02` (`400` vòng, `depth=6`) xong trong **`31.78` phút** nhưng bị underfit nặng (`400/400` trên mọi fold `M0/M1`, `0.976574`). Sang `D05`, nâng `depth = 7–8`, `rsm = 0.70–0.80`, **`max_ctr_complexity = 2` cho `M3`**, và trần `500/700/800/800` vòng kéo RMSLE giảm **`-0.079515`** xuống **`0.897060` (`4/4` meter)** — thậm chí **thắng `D00` trên `M3` (`1.325798` vs `1.333137`)**!
- **(c) Cơ chế & bằng chứng:** Cải thiện `D05 − D02`: `M0 -0.081193`, `M1 -0.090900`, `M2 -0.093694`, `M3 -0.065422` (`61.21` phút, peak `5.2041 GiB`). Vẫn còn dư địa vì `M1` (`700`) và `M2` (`800`) chạm trần số cây do giới hạn ngân sách CPU laptop. *Nguồn:* `logs/workers/ml-eng/w3_task_d_{base,tune}.md`, `reports/task_D.md`.
- **(d) Lỗi cần tránh (red flag):** Kết luận "CatBoost kém hơn LightGBM vĩnh viễn" mà không nêu rõ trần CPU `500–800` cây vs `3000` cây của LightGBM.

---

## 7. Ensemble `D06`, `DEC-022` & Conditional LOCO (`Q28–Q30`)

### Q28 — Tại sao blend trong không gian `log1p` trên đơn hình ($w_k \ge 0, \sum w_k = 1$), và sao `D06_EQUAL` thất bại?
- **(a) Câu hỏi:** *Sao không trung bình cộng `meter_reading` ở thang gốc hay gán trọng số đều `0.2` cho cả 5 mô hình?*
- **(b) Trả lời ngắn (20–30s):** Vì RMSLE là RMSE trên `log1p(y)` — **hàm lồi bậc hai** trên `z = log1p(y)`. Tổ hợp lồi $\hat{z}_{\text{ens}} = \sum w_k \hat{z}_k$ ($w_k \ge 0, \sum w_k = 1$, tương đương **trung bình nhân có trọng số** trên `1 + y`) bảo đảm về mặt toán học sai số không tệ hơn tổ hợp tệ nhất và không bao giờ suy ra giá trị âm/bùng nổ ngoài miền. `D06_EQUAL` (`0.858975`, tệ hơn `D04` tới **`+0.050452`**) thất bại vì chia đều `20%` cho các ứng viên yếu hơn rất nhiều (`Ridge 1.087`, `D02 0.977`).
- **(c) Cơ chế & bằng chứng:** Bài toán tối ưu SLSQP cực tiểu hóa $w^T (E^T E) w$ với $E_{ik} = \hat{z}_{ik} - z_i$ trên `eval_mask` (`E^T E` tính theo chunk để không tốn RAM). Nếu không ràng buộc $w_k \ge 0$, hồi quy không ràng buộc (stacking âm) dễ overfit đa cộng tuyến giữa `D01` và `D04`. *Nguồn:* `src/models.py`, `results/cv_results.csv`.
- **(d) Lỗi cần tránh (red flag):** Trung bình cộng `expm1(pred_log)` trên thang gốc — một mô hình dự đoán cao vọt sẽ kéo cả ensemble lên rất mạnh theo trung bình số học.

### Q29 — Phân biệt `D06_SELCV` (`0.801895`) vs `D06_CF` (`0.802803`) và lý do ra đời `DEC-022` (`thr = 0.005`)?
- **(a) Câu hỏi:** *Tại sao báo cáo chọn `0.802803` thay vì `0.801895` thấp hơn? Và cắt trọng số `< 0.005` có phải là "chỉnh tay" không?*
- **(b) Trả lời ngắn (20–30s):** `D06_SELCV` (`0.801895`) fit và chấm trọng số trên **cùng một tập OOF**, nên lạc quan giả ở tầng trọng số khoảng **`+0.000909`** (`DEC-006`). Ta chọn **`D06_CF` (`0.802803`)** vì trọng số đánh giá fold $k$ chỉ được fit trên **3 fold còn lại ($j \ne k$)** *(chú ý `REV-02`: cross-fit chỉ áp dụng ở tầng 8; 7 tầng phía trên vẫn non-nested nên **không** phải independent nested CV — xem `Q39`)*. Còn `DEC-022` (`thr = 0.005`) là quy tắc **làm thưa tất định (chọn hậu kiểm)** nhằm bỏ số dư dấu phẩy động `~1e-18` của `SLSQP` và trọng số `Ridge` `~0.001` nhiễu trên `M1/M2`: giảm **`19` trọng số `> 0.0` (`18` `> 1e-18`) → `11` fits**, **giữ đủ cả 3 họ trên `M3`**, và thay đổi **`Δ = -0.000023201`** (`0.802827 → 0.802803`).
- **(c) Cơ chế & bằng chứng:** Trọng số pruned (`11` fits): `M0 = 0.644605 D01 + 0.355395 D04`; `M1 = 0.240173 D01 + 0.759827 D04`; `M2 = 0.303277 D01 + 0.696723 D04`; `M3 = 0.209345 D01 + 0.008976 D02 + 0.011293 D03 + 0.546799 D04 + 0.223587 D05` (LGBM `75.61%` + CatBoost `23.26%` + Ridge `1.13%`). **Cả `raw_unpruned_weights` lẫn `pruned_weights`** đều được lưu minh bạch trong `results/ensemble_weights.json`. Khi tái lập CLI cần truyền tường minh `--weight-prune-threshold 0.005` (mặc định giữ `0.0` theo `DEC-P09-06`). Chuỗi mô tả cũ `"unbiased"` trong 2 tệp JSON bất biến `results/ensemble_weights{,_smoke}.json` đã được đính chính tại `DEC-024` (`DEC-P09-05`). *Nguồn:* `DECISIONS.md` (`DEC-006`, `DEC-022`, `DEC-024`), `figures/P_ensemble_weights.png`.
- **(d) Lỗi cần tránh (red flag):** Chỉ báo `0.801895`, gọi `D06_CF` là "independent nested CV", hoặc quên nêu rằng ngưỡng `thr = 0.005` được chọn hậu kiểm sau khi xem ma trận trọng số OOF.

### Q30 — Cách đọc bảng Conditional LOCO (`REV-03`) và tại sao tổng các `Δ` không bằng `A00 − FINAL`?
- **(a) Câu hỏi:** *Tổng `+0.0046 + 0.0137 + 0.1514 + 0.0352 = +0.2050`, sao không trùng khít `A00 − FINAL = 0.2092`? Có thể kết luận Task C "gây ra" đúng `-0.1514` không?*
- **(b) Trả lời ngắn (20–30s):** **Không — tuyệt đối không diễn giải nhân quả!** Bảng `results/ablation_pipeline.csv` là **Conditional LOCO** (kiểm định độ nhạy *có điều kiện* khi rút từng thành phần khỏi `FINAL` nhưng giữ nguyên siêu tham số/trọng số trung bình chọn trên `FINAL`). Tổng các `Δ` không bằng `A00 − FINAL` vì các task có **tương tác phi tuyến** (GBDT công suất lớn ở Task D tự bù một phần cho thiếu `B05` nên `NO_B` chỉ tăng `+0.0137`, nhỏ hơn `-0.0701` trên `BasicModel` 7 cột), `A00` dùng 14 cột `AFeatures`, và tồn tại **7 điểm lệch giao thức** giữa `FINAL` và `NO_A/B/C/D` (chi tiết ở `Q39`).
- **(c) Cơ chế & bằng chứng:** Kết quả chuẩn trên `FINAL = 0.802803`: `NO_C = 0.954249` (**`+0.151446`**, `4/4`), `NO_D = 0.837973` (**`+0.035170`**, `4/4`), `NO_B = 0.816542` (**`+0.013738`**, `3/4`; `all_rows = 0.813198` do ghi nhớ Site 0 `0.592150` vs `5.279875`), `NO_A = 0.807435` (**`+0.004631`**, `4/4`). Đối chứng chẩn đoán Phase 09 *(không phải thí nghiệm độc lập mới)*: `FINAL@cf_mean_w = 0.801913` (`all_rows = 1.055154`, offset `-0.000890`), `NO_C (0.954249) vs AG-C00 (0.947198) = +0.007051` (thổi phồng chuyển HPs 52→7 cột), và `NO_D_SINGLE_DEF = AG-D01 (0.811162) − 0.802803 = +0.008359`. *Nguồn:* `results/ablation_pipeline_details.csv`, `DECISIONS.md` (`DEC-024`), `figures/P_pipeline_ablation.png`.
- **(d) Lỗi cần tránh (red flag):** Giả sử các thành phần ML có tính cộng tuyến tính (additive), diễn giải `Δ` LOCO là đóng góp nhân quả, hoặc bỏ qua 7 điểm lệch giao thức (đặc biệt hiệu ứng chuyển HPs 52→7 cột ở `NO_C`).

---

## 8. Thiết kế CV, holdout thời gian & khoảng cách Kaggle (`Q31–Q33`)

### Q31 — Tại sao chọn 4-fold theo tháng modulo `fold_id = (month - 1) % 4` thay vì K-Fold ngẫu nhiên hay chỉ 1 split?
- **(a) Câu hỏi:** *Sao không dùng `KFold(shuffle=True)` hoặc `TimeSeriesSplit`?*
- **(b) Trả lời ngắn (20–30s):** **Cấm `KFold(shuffle=True)`** trên chuỗi thời gian theo giờ vì giờ `t-1` và `t+1` của cùng tòa sẽ lọt vào train khi dự đoán `t` (leakage nội suy cực nặng!). Ngược lại, **1 split `T1–9 → T10–12`** chỉ chấm được 3 tháng cuối năm (mất toàn bộ mùa xuân/hè). Chia **4-fold modulo-4** (`F0={1,5,9}, F1={2,6,10}, F2={3,7,11}, F3={4,8,12}`) giúp (1) mỗi khối val dài trọn 1 tháng (chặn leakage giờ kề), (2) **mỗi fold đều đại diện đủ 3 mùa**, và (3) chấm OOF được trên cả `12` tháng năm 2016.
- **(c) Cơ chế & bằng chứng:** Đây cũng là giao thức cố định trong `PROJECT_CONTRACT.md` §3 (`src/common.py`) đảm bảo 4 task ghép khớp trên cùng mặt bằng. Nhược điểm đã biết (nội suy giữa hai tháng liền kề) được bổ sung kiểm tra bằng holdout `T1–9 → T10–12`. *Nguồn:* `src/common.py`, `PROJECT_CONTRACT.md` §3.
- **(d) Lỗi cần tránh (red flag):** Tuyên bố modulo-4 CV hoàn toàn tương đương dự báo tương lai nhiều năm.

### Q32 — Phân biệt 3 nhãn `reference_cv`, `selection_cv` và `independent` score?
- **(a) Câu hỏi:** *Điểm `0.802803` của `D06` có phải là ước lượng hoàn toàn không thiên lệch cho dữ liệu chưa thấy không?*
- **(b) Trả lời ngắn (20–30s):** **Không.** Trọng số ensemble của `D06_CF` đã được **cross-fit ở tầng 8** (khử thiên lệch fit trọng số same-OOF `+0.000909` của `D06_SELCV`), **nhưng cả 7 tầng phía trên đều non-nested** (A00–A09 + nội suy transductive, B05, chọn `52` cột `C07`, Optuna `standard` trên cùng 4 fold tháng, outer-val ES chưa che mask [inner-split ES `DEFERRED`], cắt tỉa hậu kiểm `thr=0.005`, và cổng `cf_rmsle < best_single_rmsle` — xem bảng đủ 8 tầng ở `Q39`). Vì vậy ta gắn nhãn trung thực `selection_cv_cross_fitted_weights`, **không bao giờ** gọi là `"independent"`.
- **(c) Cơ chế & bằng chứng:** Ba cấp độ:
  - `reference_cv`: không dùng nhãn validation để dừng cây hay chọn trọng số (`A00–A09`, `B00–B05`, `C00–C07`, `D00`, `D03`).
  - `selection_cv`: có dùng outer-val ES (`D01, D02, D04, D05`) hoặc fit trọng số trên cùng OOF (`D06_SELCV`).
  - `selection_cv_cross_fitted_weights`: chỉ cross-fit tầng trọng số đơn hình thứ 8 trên OOF `selection_cv` (`D06_CF = 0.802803`).
  - `DIAGNOSTIC` (`independent = false`): holdout `T1–9 → T10–12` dù **không dùng ES trên Q4** (`used_early_stopping_on_val = false`) vẫn không độc lập vì feature/params/weights/mean-iters đã nhìn toàn 2016 CV. *Nguồn:* `DECISIONS.md` (`DEC-006`, `DEC-011`, `DEC-024`).
- **(d) Lỗi cần tránh (red flag):** Gọi điểm CV sau hàng chục vòng chọn feature + Optuna + outer-val ES + post-hoc pruning là *"independent, bias-free test estimate"* (ước lượng test độc lập không thiên lệch).

### Q33 — Vì sao `T1–9 → T10–12` (`1.032539`) cao hơn modulo-4 CV (`0.802803`) tới `+0.229735`, và sao local CV khác Kaggle LB?
- **(a) Câu hỏi:** *Chênh lệch `+0.23` RMSLE có nghĩa mô hình bị overfitting nghiêm trọng không? Và dự kiến điểm Kaggle 2017–2018 là bao nhiêu?*
- **(b) Trả lời ngắn (20–30s):** Chênh **`+0.229735`** (`1.03253868 − 0.80280339`; `M0`: `0.591731` vs `0.483660`, `+0.108071`; `M1–M3`: `+0.316..+0.358`) **không phải do rò rỉ**, mà do **3 nguyên nhân vật lý/thống kê**: (1) trên modulo-4 CV, `dayofyear`/`month` nội suy mượt giữa hai tháng kề nhau; (2) `T1–9` **chưa từng thấy** pha chuyển mùa thu–đông Q4 (`month 10, 11, 12` ngoài miền train); (3) riêng **Tháng 10** vốn đã là tháng khó nhất cả trên CV (`1.0635`, `bias = +0.1338`). Ta **không dự đoán/bịa điểm Kaggle LB** vì chưa nộp (`NOT SUBMITTED`).
- **(c) Cơ chế & bằng chứng:** Lưu ý thêm sự khác biệt giữa `T1–9→T10–12` với tập test **2017–2018**: khi train **đủ 12 tháng 2016**, mô hình *có* thấy trọn chu kỳ cả 4 mùa (`dayofyear 1..366`), nên ngoại suy năm không khắc nghiệt như cắt cụt Q4 — nhưng vẫn chịu dịch chuyển phân bố liên năm (biến động thời tiết cực đoan, đổi lịch sử dụng/cải tạo tòa, hỏng cảm biến mới, chia public/private LB). Ngoài ra, trong cuộc thi Kaggle 2019 thực tế, dữ liệu một số site từng có nguồn công khai ngoài cuộc thi khiến nhiều script LB lịch sử không thể so ngang với mô hình sạch không dùng dữ liệu ngoài. *Nguồn:* `results/temporal_eval.json`, `results/error_by_month.csv`, `DECISIONS.md` (`DEC-010`, `DEC-011`).
- **(d) Lỗi cần tránh (red flag):** Tự ước lượng/bịa một con số Kaggle Public/Private LB!

---

## 9. So sánh nhóm khóa trước & các hạn chế đã biết (`Q34–Q35`)

### Q34 — So sánh công bằng với báo cáo khóa trước: khác ở đâu và tại sao KHÔNG so thẳng điểm thô?
- **(a) Câu hỏi:** *Mô hình nhóm bạn có "tốt hơn hẳn" báo cáo khóa trước không?*
- **(b) Trả lời ngắn (20–30s):** **Ta không so thẳng điểm số thô** vì hai bài toán khác **phạm vi meter** (khóa trước chỉ `M0` điện; nhóm ta đủ **4 meter `0,1,2,3`**), khác **giao thức chia tập** (khóa trước `T1–9→T10–12`; nhóm ta **4-fold CV theo tháng** + bổ sung holdout `T1–9→T10–12` `M0 = 0.591731` để tham chiếu minh bạch), và khác **tập validation** (cần giữ nguyên 100%, không xóa outlier). Cải tiến chắc chắn của nhóm nằm ở **độ bao phủ, kiểm chứng ablation từng bước, chống rò rỉ và độ lặp lại**.
- **(c) Cơ chế & bằng chứng:** Các thiết kế khác biệt cụ thể (theo `PROJECT_CONTRACT.md` §0): (A) căn múi giờ tự động `14 - peak_utc`, lưới đủ 2016–2018, nội suy gió vòng tròn, 4 cờ `*_missing`, MICE `IterativeImputer` (thay cho điền `floor_count` theo bậc); (B) outage đồng loạt cấp site `<= 168h` bảo vệ số `0` mùa vụ & bước `24h` Site 8, kiểm chứng & từ chối Hampel/flatline (thay cho IQR toàn cục & xóa mọi chuỗi `0 >= 48h`); (C) vật lý nhiệt–ẩm, rolling `center=False`, Hybrid LOMO chống rò rỉ `G3 PASS`; (D) `CatBoost` + sparse `Ridge` + `LightGBM` (thay RF) + Optuna SQLite + SLSQP cross-fitted + `DEC-022`. *(Không bịa điểm số của nhóm khóa trước!)* *Nguồn:* `PROJECT_CONTRACT.md` L13, `reports/task_{A,B,C,D}.md`.
- **(d) Lỗi cần tránh (red flag):** Bịa điểm số hoặc hạ thấp báo cáo khóa trước khi chưa có phép đo trên cùng tập validation.

### Q35 — 5 hạn chế lớn nhất hiện tại của hệ thống và hướng cải tiến tiếp theo là gì?
- **(a) Câu hỏi:** *Nếu có thêm 2 tuần và GPU, bạn sẽ sửa gì trước tiên?*
- **(b) Trả lời ngắn (20–30s):** Năm điểm ưu tiên theo bằng chứng thực nghiệm: **(1)** truyền `eval_mask` (hoặc inner-split ES) vào early stopping để sửa triệt để lỗi dừng sớm `F0=36/F1=175` của `D04 M0`; **(2)** tăng trần số cây cho `D05` CatBoost (`M0–M2` đang chạm trần `500–800`) và `D04 M1` (chạm `3000`); **(3)** xử lý các **chuỗi `0.0` đơn lẻ & dị thường dài hạn** (như `bldg 1021` `4.5549`, `bldg 1099` `21.9M`, nguyên nhân đuôi phải `p99 = +3.5305` và gai Tháng 10 `1.0635`); **(4)** khắc phục mã hóa mưa-rỗng ở Sites 7/11/15 (`DEC-020`) & thử nghiệm `D03b` (`Ridge + clipping`); **(5)** kiểm định dịch chuyển liên năm & thử residualized LOMO target encoding.
- **(c) Cơ chế & bằng chứng:** Site tệ nhất là **Site `14` (`1.2938`, `2.50M` dòng)**, Site `7` (`1.0939`), Site `10` (`1.0526`); `primary_use` tệ nhất là `Technology/science` (`1.0694`) và `Healthcare` (`0.9738`); tháng tệ nhất là Tháng 10 (`1.0635`, `bias = +0.1338`). Chuỗi trung vị thực tế khá tốt (`0.438–0.441`), chứng tỏ **đuôi lỗi tập trung ở một nhóm nhỏ chuỗi dị thường**. *Nguồn:* `results/error_analysis_full.json`, `results/error_by_{site,primary_use,month}.csv`.
- **(d) Lỗi cần tránh (red flag):** Nói "hệ thống không còn hạn chế nào" hoặc chỉ liệt kê ý chung chung ("dùng Deep Learning") không gắn với error analysis.

---

## 10. Kỹ nghệ hệ thống & độ lặp lại (`Q36`)

### Q36 — Làm sao chạy trọn `20.2M` dòng train + `41.7M` dòng test trên laptop Apple M1 Pro `16 GiB` RAM mà không crash?
- **(a) Câu hỏi:** *Dữ liệu hơn 61.9 triệu dòng tổng cộng, làm sao tránh OOM/swap thrashing và đảm bảo tái lập được?*
- **(b) Trả lời ngắn (20–30s):** Bằng 6 kỷ luật kỹ nghệ hệ thống: **(1)** ép kiểu gọn (`float32` cho đặc trưng, `int8/16/32` cho ID/cờ, giữ `float64` cho `meter_reading`/OOF); **(2)** cache Parquet tách theo meter (`snappy`, `5.00 GiB` sau Phase 04 / `5.75 GiB` sau Phase 05, `<= 25 GiB`); **(3)** giải phóng bộ nhớ `del + gc.collect()` sau mỗi `(meter, fold)`; **(4)** **khóa PID `logs/.heavy_job.lock`** cấm chạy song song >1 tác vụ nặng, giới hạn **`6` P-core** (cấm song song lồng nhau); **(5)** ghi nguyên tử `.tmp.<pid>` + `os.replace()` và checkpoint gắn khóa `(dataset_fingerprint, code_version, config_hash)` tự hủy khi đổi code; **(6)** suy luận `test.csv` theo **chunk `1,000,000` dòng** (`42` chunk) và **fail-fast `ValueError`** nếu gặp `NaN/±inf` (không bao giờ thay ngầm bằng `0`).
- **(c) Cơ chế & bằng chứng:** Toàn bộ các phiên CV & huấn luyện nặng đều giữ đỉnh RSS **dưới trần mềm `6.5 GiB`** (`Task A: 3.3634`, `Task B: 2.9440`, `Task C: 3.7108`, `D00/D01: 5.5437`, `D02: 6.1722`, `D03: 6.2427`, `D04: 4.7883`, `D05: 5.2041`, `D06: 2.5592`, `Temporal: 5.3788`, `Conditional LOCO: 5.3714`, `Train: 5.3623`, `Predict: 2.6407 GiB`). Lưu ý đặc thù macOS: `ru_maxrss` trả về **bytes** (không phải KiB như Linux), và `lightgbm 4.7.0` bỏ qua `OMP_NUM_THREADS=6` khi `n_jobs=None` nên phải truyền tường minh `n_jobs=6`. Mốc **historical Phase 06 baseline `G9 PASS`** (`#76`, offline commit `5bdfd0a` / `pipeline_code_fingerprint = 44e442cf9b7f...`): `pytest -q` đạt **`118 passed, 0 failed, 0 skipped`** (`18.41s`); trên nhánh `yuhmad`, `scripts/predict.py --validate-only` đã được sửa sang chế độ chỉ đọc (`REV-04`, kèm `--write-validation-report <new_path>`), và bộ `pytest` mở rộng đang ở trạng thái **`PENDING QA` (`Q11-06`)**. *Nguồn:* `src/utils.py`, `MASTER_PLAN.md` §5, `CONTRIBUTING.md`, `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md`.
- **(d) Lỗi cần tránh (red flag):** Nạp thẳng `pd.read_csv("test.csv")` 41.7M dòng vào RAM, dùng `ctypes.windll` trên macOS, tự ý điền số lượng `pytest` mới trước khi `Q11-06` hoàn tất, hoặc thay `NaN` dự đoán bằng `0.0`.

---

## 11. Đối chiếu đa nhánh & Phản biện phương pháp (`Q37–Q39`)

### Q37 — So sánh khách quan reported CV giữa upstream `main` (`6c91f1f8`) và nhánh đề xuất `yuhmad`, kèm lưu ý `month`/`dayofyear`?
- **(a) Câu hỏi:** *Tại sao nhánh `yuhmad` báo `AG-D06_CF = 0.802803` thấp hơn `GRP-D06 = 0.834470` (`-0.031667`) của nhánh `main` chính thức (`MinhAgain`)? Có phải Task C đóng góp nhân quả 85.2% khoảng cách đó không?*
- **(b) Trả lời ngắn (20–30s):** **Không được so thẳng như cùng hoàn toàn giao thức và KHÔNG diễn giải nhân quả 85.2%!** Cả 3 nhánh (gồm cả Task C v1 `070fa41c` của `ManhHaHuy06`: `GRP0-C03 = 0.934731`) khớp **chính xác 6 chữ số** tại mốc neo chung **`GRP0-C00 = GRP-C00 = AG-C00 = 0.947198`**. Sau đó `AG-C07` (`52` cột, `0.837973`) thấp hơn `GRP-C06b` (`44` cột, `0.864957`) là **`-0.026984`** (về số học bằng `85.2%` của `-0.031667`). Tuy nhiên yếu tố lớn nhất là `AG-C07` giữ số nguyên thô `month`/`dayofyear` (vs `GRP-C08` của upstream chỉ dùng `sin_doy/cos_doy = 0.873318`), vốn trộn lẫn ngưỡng mùa/học kỳ thật (`Education = 37.9%`) với **nội suy trong năm sắc hơn** giữa hai tháng kề dưới CV modulo-4!
- **(c) Cơ chế & bằng chứng:** Bằng chứng đối chiếu trực tiếp: trên **Ridge tuyến tính**, hai bộ đặc trưng chỉ lệch **`-0.003636`** (`AG-D03 = 1.087084` vs `GRP-D01 = 1.090720`, nhỏ hơn `7.4×`), còn khi buộc ngoại suy sang Q4 chưa thấy (`T1–9 → T10–12`), `AG-D06_CF` tăng lên **`1.032539`** (`M0 = 0.591731`, nhãn `DIAGNOSTIC`, không độc lập). Ngoài ra hai nhánh khác OS/phần cứng (Windows `x86_64` + RTX 4060 GPU + `numpy 2.5.4/pandas 3.1.0/sklearn 1.9.1` vs macOS `arm64` CPU-only + `numpy 1.26.4/pandas 2.2.3/sklearn 1.5.2`), HPO/trọng số dùng chung same-OOF vs riêng theo meter cross-fit tầng 8 (`AG-D06_SELCV = 0.801895`), và có `14` ID trùng (`C01–C07`, `D00–D06`) được tách tiền tố `GRP0-`/`GRP-`/`AG-`/`SYN-`. Toàn bộ `32` tệp upstream `6c91f1f8` và `8` tệp `070fa41c` được lưu nguyên bản tại `archive/`. *Nguồn:* `reports/final_report.md` §6.5, `archive/README.md`, `docs/YUHMAD-BRANCH-PROVENANCE.md`.
- **(d) Lỗi cần tránh (red flag):** Tuyên bố nhánh `yuhmad` "thắng tuyệt đối" hay "đã thay thế nhánh `main`", trộn lẫn ID `D01/D02/D03` (upstream tráo thứ tự `Ridge/LGBM/CatBoost` so với `LGBM/CatBoost/Ridge`!), hoặc quy công nhân quả `85.2%` cho Task C mà quên caveats của `month`/`dayofyear`.

### Q38 — Tại sao CatBoost GPU của upstream `main` vượt trội CatBoost CPU trên `yuhmad`, và kế hoạch `v2.0` ra sao?
- **(a) Câu hỏi:** *Trong bảng đối chiếu, CatBoost của `MinhAgain` (`6c91f1f8`) tốt hơn hẳn nhánh `yuhmad` — tại sao không train lại CatBoost mạnh hơn?*
- **(b) Trả lời ngắn (20–30s):** Ta **ghi nhận hoàn toàn công bằng** lợi thế này: trên **NVIDIA RTX 4060 GPU**, upstream đạt **`GRP-D03 = 0.904564`** (1200 cây, `depth=7`) vs `AG-D02 = 0.976574` CPU (400 cây, `depth=6`, lệch `+0.072010`), và **`GRP-D05 = 0.864304`** (1600 cây, `depth=9`) vs `AG-D05 = 0.897060` CPU (500–800 cây, `depth=7–8`, lệch `+0.032756`). Trên nhánh `yuhmad`, ta áp dụng chính sách **Option A (Zero-Retrain Canonical Preservation, `DEC-023` / `DEC-P10-01`)** trên máy Apple M1 Pro CPU-only nên **không chạy thêm** mô hình CatBoost để giữ nguyên 100% `pipeline_code_fingerprint = 44e442cf9b7f...` và 11 model / submission đã kiểm chứng.
- **(c) Cơ chế & bằng chứng:** Bù cho khoảng cách đặc trưng `~-0.027`, ở cấp độ mô hình đơn, CatBoost GPU mạnh hơn đáng kể vì không bị chạm trần cây sớm (`AG-D05` chạm `700` cây trên `M1` và `800` cây trên `M2`). Hàng đợi nghiên cứu **`v2.0` (chưa chạy)** đặt ưu tiên số 1 (**`P1`**) là chạy CatBoost GPU (`depth=8–9, iter=2000–2500`) trên nền `AG-C07` (`52` cột) và blend với `AG-D01/D04`, cùng **`P2`** (bỏ `month`/`dayofyear` thô kiểm tra nội suy), **`P3`** (masked / inner-split ES hoặc `median(best_iter)` cho `D04 M0`), **`P4`** (thêm đặc trưng `air_temp_minus_mean24`, `air_temp_{min,max}_72h`, `log_sqft_per_floor`), **`P5`** (lịch ngày lễ pure-Python gắn nhãn `EXTERNAL-PRIOR / DIAGNOSTIC`), và **`P6`** (độ nhạy trọng số shared vs per-meter). *Nguồn:* `reports/final_report.md` §6.5 & §13, `DECISIONS.md` (`DEC-024`).
- **(d) Lỗi cần tránh (red flag):** Che giấu kết quả CatBoost yếu hơn của nhánh `yuhmad`, chê CatBoost kém LightGBM nói chung, hoặc bịa điểm dự kiến của `v2.0` như kết quả đã chạy.

### Q39 — Tại sao `D06_CF` (`0.802803`) KHÔNG phải fully nested CV (8 tầng `REV-02`), và tại sao LOCO là Conditional LOCO (7 điểm lệch `REV-03`)?
- **(a) Câu hỏi:** *Hội đồng phản biện hỏi sâu về phương pháp: (1) cross-fit trọng số ensemble đã đủ để gọi `D06_CF` là independent nested CV chưa? (2) 7 sai khác giao thức trong bảng LOCO là gì?*
- **(b) Trả lời ngắn (20–30s):** **(1) Chưa.** Cross-fitting trong `D06_CF` chỉ khử thiên lệch ở **tầng 8** (ước lượng trọng số đơn hình trên OOF, thu hẹp lạc quan `+0.000909` so với `D06_SELCV = 0.801895`), còn **7 tầng phía trên đều non-nested** trên cùng 4 fold tháng 2016 → `D06_CF` **không** phải independent test score. **(2) Bảng LOCO là Conditional LOCO** (độ nhạy có điều kiện, **cấm diễn giải nhân quả**) vì `FINAL` và `NO_A/B/C/D` khác nhau trên **7 trục giao thức** cụ thể trong `scripts/evaluate.py`.
- **(c) Cơ chế & bằng chứng:**
  - **8 tầng `REV-02`:** (1) `A00–A09` + nội suy thời tiết *transductive* `2016–2018`; (2) luật làm sạch `B05`; (3) chọn `52` cột `C07`; (4) Optuna HPO trên `standard` cùng 4 fold tháng `F0..F3`; (5) outer-val early stopping chưa che `eval_mask` (`inner-split ES` ở trạng thái **`DEFERRED`**); (6) cắt tỉa hậu kiểm `DEC-022` `thr = 0.005` (`0.802827 → 0.802803`, `Δ = -0.000023201`); (7) cổng chọn `cf_rmsle < best_single_rmsle`; (8) *duy nhất được cross-fit:* SLSQP trọng số đơn hình `leave-one-fold-out`. *(Erratum `DEC-P09-05`: chuỗi `"unbiased"` trong 2 tệp bất biến `results/ensemble_weights{,_smoke}.json` đã được giải trình/đính chính tại `DEC-024`; `scripts/evaluate.py:11,444,586` đã cập nhật.)*
  - **7 trục lệch giao thức `REV-03`:** (1) `FINAL` dùng `cf_per_fold_w[k]` vs `NO_A/B/C` dùng `selected_weights` cố định (`cf_mean_w`) — *đối chứng chẩn đoán:* `FINAL@cf_mean_w = 0.801913` (`all_rows = 1.055154`, offset `-0.000890`); (2) clip `>= 0` trước blend (`FINAL`) vs sau blend (`NO_A/B/C`); (3) outer-val unmasked ES (`NO_A/B/C`) vs `D00` cố định `300` cây không ES (`NO_D`) — *chẩn đoán:* `NO_D_SINGLE_DEF = AG-D01 0.811162 − 0.802803 = +0.008359`; (4) `NO_A` rolling theo số dòng trải qua `3,848` giờ khuyết + fallback `isna()` giữ `52` cột; (5) `NO_B` (`clean_fn=None`) ghi nhớ Site 0 (`0.592150` vs `5.279875`, `all_rows = 0.813198`) & đổi ES `M0-F0/F1`; (6) `NO_C` chuyển HPs `52` cột sang `7` cột — *chẩn đoán:* `0.954249 vs AG-C00 0.947198 = +0.007051`; (7) checkpoint `EnsembleModel` của `NO_A/B/C` ghi `best_iteration: null`. *Nguồn:* `DECISIONS.md` (`DEC-024`), `reports/final_report.md` §3.2 & §7, `scripts/evaluate.py`.
- **(d) Lỗi cần tránh (red flag):** Nhầm cross-fitting tầng 8 với nested CV toàn phần `4 × 3`, xem 3 con số chẩn đoán Phase 09 là "thí nghiệm mới đã retrain", hoặc khẳng định `Δ` LOCO là đóng góp nhân quả.

---

### Bảng chống bẫy nhanh — *Quick Trap-Answers Cheat Sheet*

| Câu bẫy của giảng viên | Sự thật & con số chốt | Câu trả lời 1 dòng an toàn |
|---|---|---|
| *"Cộng delta Task A (`-0.0055`) + Task B (`-0.0701`) = `-0.0756`?"* | **SAI (`DEC-014`).** `A00/A09` dùng `AFeatures` (14/18 cột); `B00/B05` dùng `BasicFeatures` (7 cột). | *"Không được cộng vì khác bộ đặc trưng; mốc tích hợp chung là `C00 = B05 = 0.947198`."* |
| *"`NO_B` có `all_rows = 0.813` < `FINAL 1.055`, vậy bỏ Task B tốt hơn?"* | **SAI.** `NO_B` học thuộc `348,560` dòng `0.0` lỗi Site 0; trên `eval_mask`, `NO_B` **tăng `+0.013738`**. | *"Đó là bẫy ghi nhớ vùng cảm biến lỗi; trên `19.87M` dòng sạch `FINAL` đạt `0.802803` vs `0.816542`."* |
| *"Pipeline của bạn là dự báo nhân quả thời gian thực (online causal)?"* | **SAI (`DEC-017`).** Rolling `C04` chỉ nhìn quá khứ, nhưng `prepare_weather` nội suy 2 chiều xuyên 2016–2018. | *"Rolling `C04` causal, nhưng thời tiết ngoại sinh dùng giả định `transductive` (nội suy 2 chiều)."* |
| *"`D06` đạt `0.801895` (hoặc `0.802803`) independent nested CV?"* | **SAI (`DEC-006`, `REV-02`).** `0.801895` là `D06_SELCV` (lạc quan `+0.000909`); `D06_CF = 0.802803` chỉ cross-fit tầng 8. | *"`D06_CF = 0.802803` chỉ cross-fit trọng số tầng 8 trên `selection_cv` OOF; 7 tầng trên non-nested, không phải test độc lập."* |
| *"LOCO chứng minh nhân quả Task C giúp giảm đúng `-0.1514`?"* | **SAI (`REV-03`).** Conditional LOCO có 7 điểm lệch giao thức (gồm `NO_C 0.954249 vs AG-C00 0.947198 = +0.007051`). | *"Đó là Conditional LOCO (độ nhạy có điều kiện, offset mốc `-0.000890`), tuyệt đối không diễn giải nhân quả."* |
| *"`yuhmad` (`0.802803`) thắng toàn diện `main` (`0.834470`) vì Task C?"* | **SAI (`DEC-P10-01`).** Khác phần cứng/giao thức; `GRP-D05` CatBoost GPU (`0.864304`) thắng CPU (`0.897060`); `month`/`dayofyear` nội suy CV xen kẽ. | *"Đây là reported CV khác giao thức trên nhánh đề xuất `yuhmad` (không thay `main`); không quy công nhân quả `85.2%`."* |
| *"Holdout `T1–9→T10–12` (`1.032539`) là test độc lập?"* | **SAI (`DEC-011`).** `independent = false`, gắn nhãn `DIAGNOSTIC`. | *"Không dừng sớm trên Q4, nhưng feature/params/weights đã chọn qua CV 2016 nên chỉ là `DIAGNOSTIC`."* |
| *"`C06` LOMO target stats tăng `+0.034` chắc do bug?"* | **SAI.** Đạt `G3 PASS` `27/27`; phạt tăng đơn điệu `M0 +0.001 << M3 +0.125`. | *"Chính vì không rò rỉ nên LOMO bộc lộ dịch chuyển trung bình mùa ngược dấu + `ln(9/8)` shift."* |
| *"Site 0 là Orlando, Site 1 là London, sao không dùng lễ Mỹ/Anh?"* | **SAI (`DEC-019`).** CSV Kaggle gốc có **0** cột quốc gia/thành phố/tọa độ. | *"Không gán nhãn địa lý từ tin đồn khi thiếu nguồn chính thức & lịch nghỉ đại học (`37.9%` `Education`)."* |
| *"Điền `precip_depth_1_hr` xong là sạch hoàn toàn?"* | **SAI (`DEC-020`).** Sites `7, 11, 15` có **`0` dòng `0.0`** (mã hóa khô = `NaN`). | *"Nội suy bắc cầu giờ khô bằng số `>0`, nên bắt buộc giữ cờ `precip_depth_1_hr_missing`."* |
| *"Đã nộp Kaggle chưa? Điểm LB bao nhiêu?"* | **`NOT SUBMITTED` (`DEC-010`).** | *"Hệ thống không tự nộp Kaggle; tệp nộp bài do chủ dự án kiểm tra & tải lên thủ công."* |
| *"`D04 M0` tệ hơn `D01` vì Optuna overfit?"* | **SAI.** `X_val` chưa che Site 0 zeros làm `D04` dừng sớm ở **`F0=36, F1=175`**. | *"Trên `F2/F3` ít lỗi, `D04` thắng `D01`; blend `0.6446 D01 + 0.3554 D04` đạt `0.483660`."* |
