# Wave 0 — Contract, Specification, Code Risk & QA Audit (`W0-QA`)

- **Task ID:** `W0-QA` | **Role:** `qa-verifier` | **Gate:** `G0` | **Mode:** Read-only audit
- **Workspace:** `<REPO_ROOT>`
- **Nguồn kiểm tra:**
  - `PROJECT_CONTRACT.md` (319 dòng) — **Source of Truth** về interface, fold, mask, metric, experimental policy.
  - `ASHRAE-GEPIII-Neon-Swarm-Master-Prompt.md` (237 dòng) — Đặc tả thực thi & swarm orchestration.
  - `task_A/src/data.py` (493 dòng), `task_A/results/ablation_A.csv`, `task_A/reports/task_A.md` (mục đề xuất), `task_A/scripts/task_A.py` (mục RAM/AFeatures).
  - `task_B/src/cleaning.py` (687 dòng), `task_B/results/ablation_B.csv`, `task_B/reports/task_B.md` (mục đề xuất), `task_B/scripts/task_B.py` (mục RAM/downcast).
- **Ghi chú môi trường phát hiện sớm:** `python3` mặc định trên PATH là `3.14.7` (Anaconda) và **chưa cài** `numpy/pandas/scipy/scikit-learn/lightgbm/catboost/optuna`. Cần tạo venv Python `3.11` hoặc `3.12` (đối chiếu báo cáo `W0-DATA`) để bảo đảm có prebuilt wheel tương thích trên macOS ARM64 cho CatBoost/LightGBM/PyArrow/Optuna.

---

## 1. Bảng Đối Chiếu & Hòa Giải Xung Đột (`PROJECT_CONTRACT.md` vs `Master Prompt`)

Nguyên tắc: **`PROJECT_CONTRACT.md` là source of truth** về interface, fold, mask, metric, experimental policy. Mọi mở rộng của Master Prompt phải giữ nguyên ngữ nghĩa hợp đồng gốc và được ghi vào `DECISIONS.md` (`DEC-001` → `DEC-018`).

| ID | Chủ đề | `PROJECT_CONTRACT.md` | `Master Prompt` / Historical A, B | Mức độ | Phương án hòa giải (chốt cho `DECISIONS.md`) |
|---|---|---|---|---|---|
| `DEC-001` | Đường dẫn raw data | `DATA_DIR = Path("data/raw")` (§2 L45, §3 L69) | Dữ liệu bàn giao ở `ashrae-energy-prediction (2)/` (§2 L55); gợi ý symlink/config (§4 L97) | HIGH | Giữ nguyên văn `DATA_DIR = Path("data/raw")` trong `src/config.py`. Symlink 6 file CSV từ `ashrae-energy-prediction (2)/` vào `data/raw/` (không nhân bản ~2.5 GiB, không sửa/xóa thư mục gốc). `.gitignore` chặn cả hai. |
| `DEC-002` | Cấu trúc thư mục & đường dẫn submission | `project/` tối thiểu; `scripts/predict.py` ghi `submission.csv` (§2 L43–57, §5 L280) | Root `Project ML/`; bổ sung `configs/`, `tests/`, `notebooks/`, `artifacts/`, `src/{evaluation,pipeline,utils}.py`, `scripts/{prepare,train,evaluate,run_all,generate_report}.py`, ghi `outputs/submission.csv` (§4 L78–95, §10 L179) | MEDIUM | Dùng superset layout tại `Project ML/` nhưng giữ đủ mọi file/path của contract. Mặc định ghi `outputs/submission.csv` (có cờ `--output`). Bảo toàn nguyên bản `task_A/`, `task_B/`; copy artifact lịch sử sang `results/historical/`. |
| `DEC-003` | Bất biến `src/config.py`, `src/common.py` vs tối ưu runtime | Cấm sửa `config.py`, `common.py` (§0 L17, §3 L63–191). `BasicModel` không giới hạn `n_jobs`; `run_cv` gọi `fb.transform(va)` 2 lần; `load_raw("test")` load cả 41.7M dòng vào RAM | Khôi phục nguyên văn từ contract; ưu tiên **wrapper + parity test**; mọi sửa shared files phải có decision + diff (§4 L97, §6 L122) | HIGH | Khôi phục `src/config.py` và `src/common.py` **100% nguyên văn** (0 dòng sửa). Đặt `run_cv_extended` (single `va` transform, checkpoint, per-fold/meter/pooled metrics, `gc.collect()`, thread cap, per-meter model routing) ở `src/evaluation.py` và chunked loader ở `src/pipeline.py`. Kiểm chứng parity số học với `common.run_cv`. |
| `DEC-004` | Quy tắc accept ablation & tolerance | Giảm `rmsle` và *"đa số meter không xấu đi"* (§4 L198; với 4 meter = ≥3/4). Không quy định epsilon | Giảm `rmsle` và `≥3/4` meter không xấu đi; tolerance chỉ dùng nếu **quy định trước** (§3 Rule 5 L71). Lịch sử `task_B.py:61` đặt `MIN_SIGNIFICANT_DELTA = 0.0005` và giữ `B05` (`0.947198`) dù `B03a` (`0.947184`) thấp hơn `0.000014` | HIGH | Chốt trước khi chạy Task C/D: `delta_rmsle < 0` VÀ `count(delta_meter <= 0.0) >= 3` (strict). Ghi nhận riêng nhãn *practically significant* nếu `|delta_rmsle| >= 0.0005` để minh bạch với lịch sử Task B (`B05` vs `B03a`). |
| `DEC-005` | Schema `ablation_X.csv` | Đúng 7 cột: `exp_id, description, rmsle, rmsle_all_rows, delta_vs_base, decision, runtime_min` (§4 L202–203) | Đòi hỏi thêm per-meter (`M0–M3`), per-fold, pooled OOF, row counts, profile, reference ID, hash, peak RAM, status (`null` nếu thiếu) (§3 Rule 2, §11 L189) | MEDIUM | Giữ đúng **7 cột contract** (đúng thứ tự) trong `results/ablation_{A,B,C,D}.csv`. Lưu đầy đủ trường mở rộng ở `results/ablation_{X}_details.csv`, `results/cv_results.csv` và `artifacts/manifests/<exp_id>.json`. |
| `DEC-006` | Early stopping trên outer `X_val` (Selection vs Independent) | Truyền `X_val` outer fold vào `model.fit`; ghi chú CV hơi lạc quan (§3 L178–180, §5 L278) | Bắt buộc dán nhãn **selection score** (optimistic bias); khuyến nghị inner split cho early stopping độc lập & cross-fit ensemble weights (§3 Rule 6, §8 L156, §9 L167) | HIGH | Chạy protocol contract (`X_val` outer) và dán nhãn rõ `selection_cv`. Bổ sung đánh giá `inner-split early stopping` (cho model cuối/tuning) và `cross-fitted OOF weights` để báo cáo song song điểm ít chệch hơn; tuyệt đối không gọi same-OOF score là "independent". |
| `DEC-007` | Cross-fitting target stats của Task C & `run_cv` | Chỉ yêu cầu `FeatureBuilder.fit(train_df)` / `transform(df)`, thống kê học trên train fold, không chứa `meter_reading` dòng đang dự đoán (§5 L252–261) | Bắt buộc **inner time-block cross-fitting** trên cleaned outer train; **cấm** suy ra mode train từ sự có mặt của cột `meter_reading` (§3 Rule 3, §7 L130, L135, L150) | CRITICAL | Master Prompt siết chặt chống leakage mà không phá chữ ký contract. Áp dụng thiết kế lai ở **Mục 3** (`fit_transform_train`/`transform_inference` tường minh + key-digest dispatch cho `run_cv` nguyên văn). |
| `DEC-008` | Tên lớp Ridge trong `src/models.py` | Ghi chung `mô hình tuyến tính (Ridge)` (§5 L267) | *"Ridge (class đúng contract, alias RidgeModel nếu cần)"* (§8 L154) | LOW | Import `from sklearn.linear_model import Ridge as SklearnRidge`; định nghĩa `class RidgeModel` và export alias `Ridge = RidgeModel` trong `src/models.py` (`__all__`). |
| `DEC-009` | Tách `train.py` / `predict.py` & số vòng lặp full 2016 | `scripts/predict.py` train full 2016 + predict chunked, fallback default A/B/C, từ chối nếu `METERS != [0,1,2,3]` (§5 L280) | Tách `scripts/train.py` (lưu artifacts) + `scripts/predict.py` (load artifacts, atomic chunk checkpoint, validator); iterations theo CV protocol (§10 L175–179) | MEDIUM | Triển khai cả `scripts/train.py` và `scripts/predict.py`. `predict.py` mặc định load artifacts đã đóng băng (hỗ trợ tùy chọn fallback train theo contract). Chặn nộp nếu `sorted(C.METERS) != [0,1,2,3]`. Khóa công thức `n_estimators` full-2016 trước Phase 05 (vd: `round(mean(best_iter_folds))` hoặc nhân `1.0–1.15`, tránh dùng `4/3` mù quáng). |
| `DEC-010` | Nộp Kaggle late submission | Nộp late submission để kiểm chứng cuối (§4 L201, §7 L319) | **Cấm** agent tự upload/submit Kaggle; nộp là tùy chọn thủ công bên ngoài, nếu chưa nộp ghi `NOT SUBMITTED` (§1.3 L49, §10 L179, §13 L225) | HIGH | Swarm tuyệt đối **không** submit Kaggle. Xuất `outputs/submission.csv` đạt full validator + SHA-256 + hướng dẫn để Product Owner tự nộp nếu muốn. Ghi rõ `NOT SUBMITTED` trong báo cáo. |
| `DEC-011` | Temporal holdout `T1–9 → T10–12` | Chỉ điện (`meter 0`) để tham khảo (§7 L318) | Tối thiểu `meter 0`, ưu tiên đủ **4 meter**; dán nhãn `diagnostic` nếu đã chọn feature/param/weight bằng full 2016 CV (§3 Rule 6, §9 L169) | MEDIUM | Chạy T1–9 → T10–12 cho **cả 4 meter** và in riêng `meter 0`. Dán nhãn rõ **DIAGNOSTIC (non-independent)** (ghi thêm hạn chế heuristic A/B lịch sử đã xem 2016). Lưu ý: trên T10–12, `eval_mask` giữ 100% dòng (`timestamp >= 2016-05-21`). |
| `DEC-012` | Mốc đỉnh nhiệt độ `14h` vs `15h` | Cố định `offset = 14 - giờ_đỉnh` (§5 L220) | `task_A.md:175` đề xuất thử `PEAK_LOCAL_HOUR = 15` khi ghép. Prompt giữ A09 mặc định (§6 L123) | LOW | Giữ mặc định `PEAK_LOCAL_HOUR = 14` theo contract/A09. Nếu thử `15h` thì chạy dưới dạng ablation phụ có kiểm soát, không âm thầm đổi mặc định. |
| `DEC-013` | Hampel filter riêng cho Ridge | Một hàm `make_clean_mask` chung; Ridge tự impute/scale/encode (§5 L243, L276) | `task_B.md:170` đề xuất thử `use_hampel=True` cho Ridge (vì spike `21.9M` ở `building_id=1099`, M2). Prompt **cấm** bật nếu chưa có thí nghiệm có kiểm soát (§8 L158) | MEDIUM | `D03` (Ridge chuẩn) **bắt buộc** dùng `B05` (`use_hampel=False`). Chỉ thử Ridge+Hampel ở mã tách biệt (`D03b`) nếu cần. |
| `DEC-014` | Khác biệt baseline A00 vs B00 & missing flags của building | Snippet Task A dùng `run_cv(base)` với `BasicFeatures` 7 cột (§5 L229–233) | Lịch sử A dùng `AFeatures` (A00 `1.011991` → A09 `1.006458`); lịch sử B dùng `BasicFeatures` (B00 `1.017312` → B05 `0.947198`). `prepare_building()` mặc định `add_missing_flags=False` | MEDIUM | Không cộng delta A+B trực tiếp. Tái lập A00/A09 bằng `AFeatures`, B00/B05 bằng `BasicFeatures`. Mốc tích hợp là **`C00 = A09 + B05 + BasicFeatures`**. Đánh giá thêm `year_built_missing`/`floor_count_missing` trong `C01`. |
| `DEC-015` | Danh sách thư viện & Python version | `Python >= 3.10`, `numpy pandas lightgbm catboost optuna matplotlib` (thiếu `scikit-learn` dù `task_A/src/data.py` import trực tiếp!) (§2 L59) | Bổ sung `scipy scikit-learn pyarrow joblib pytest psutil pyyaml` (`holidays` nếu có căn cứ); `requirements.txt` + lockfile; `ASHRAE-GEPIII-v1.0.0-Review.zip` thay vì `task_X.zip` (§5 L116, §12 L206) | HIGH | Cài đủ bộ thư viện trong venv riêng trên Python **3.11 hoặc 3.12** (tránh 3.14 chưa có wheel CatBoost/PyArrow). Lưu `requirements-lock.txt`. Đóng gói `ASHRAE-GEPIII-v1.0.0-Review.zip` (loại raw/cache/models lớn/submission/venv/`.git`/secrets). |
| `DEC-016` | Holiday & ánh xạ `site_id → country` | Gợi ý thử ngày lễ theo quốc gia, ghi rõ cách suy ra (§5 L260) | Chỉ đưa vào nếu mapping có nguồn đủ tin; không thì bỏ và ghi lý do (§7 L134) | LOW | Chốt trong `C05`: chỉ dùng mapping có nguồn kiểm chứng/offset nhất quán; site mơ hồ gán `unknown` (không gán bừa) hoặc bỏ holiday nếu thiếu căn cứ. |
| `DEC-017` | Nội suy thời tiết 2 chiều vs rolling chỉ nhìn quá khứ | `add_weather_features` rolling 24h/72h *"chỉ nhìn quá khứ"* (§5 L258); Task A nội suy `limit_direction="both"` (§5 L222) | Cho phép nội suy 2 chiều covariate Kaggle, nhưng **cấm** claim dự báo causal real-time; rolling mới phải trailing `center=False` (§3 Rule 4 L70) | MEDIUM | Rolling 24h/72h tính trailing (`center=False`, không `shift(-k)`) theo từng `site_id` trên toàn trục 2016–2018 *trước* chunking. Ghi rõ trong báo cáo rằng các điểm thiếu đã qua nội suy 2 chiều (setup transductive Kaggle, không online causal). |
| `DEC-018` | Tham số / trọng số riêng theo `meter` trong `run_cv` nguyên văn | `model()` khởi tạo **0 tham số** và `fit(X, y_log, categorical_cols, ...)` không nhận `meter` (§3 L178, §5 L275) | Train per meter, **params/iterations/ensemble weights có thể khác nhau theo meter** (§8 L159, §9 L167) | MEDIUM | Mọi model class hỗ trợ `cls()` (0 tham số, dùng global default cho `common.run_cv`) **và** `cls(meter=m)` / `cls.for_meter(m)` với bảng `params_by_meter` / `weights_by_meter` để `src/evaluation.py` và `scripts/train.py` định tuyến sạch từng meter (không thêm cột hằng `meter` vào `X` gây nhiễu). |

> **Xác minh số liệu lịch sử (`Master Prompt §2` vs CSV gốc):** `A00=1.011991`, `A09=1.006458`, `B00=1.017312`, `B01=0.951666`, `B03a=0.947184`, `B05=0.947198` khớp chính xác 6 chữ số thập phân với `ablation_A.csv` / `ablation_B.csv`. Con số `RMSLE all rows 1.1651` trong Master Prompt là làm tròn 4 chữ số của `1.165051` trong `ablation_B.csv` dòng 10. Lưu ý `A03` (`delta=0.0`, reject) vs `A07→A08` (`1.007126→1.006845`, `delta=-0.000281`, accept): cờ `*_missing` chỉ có ích **sau khi** nội suy xóa NaN.

---

## 2. Kiểm Toán Chất Lượng Mã Nguồn, Rò Rỉ, Edge-Case & Tương Thích (`task_A`, `task_B`, `common.py`)

Kiểm tra nhanh deprecation pandas 2.x/3.x: **Không có** `freq="H"`, `inplace=True`, `fillna(method=...)`, `iteritems`, `.append()`, `dt.week`, hay `np.bool/np.int/np.float` trong `task_A/src/data.py` và `task_B/src/cleaning.py`. Cả hai đã dùng `freq="h"` / `unit="h"` (tương thích pandas 2.2+/3.x) và copy input (`df = weather.copy()`, `df = building.copy()`, hoặc mảng NumPy mới) nên **không mutate input** và an toàn với pandas Copy-on-Write (CoW).

### 2.1. `task_A/src/data.py`

| Mức độ | Vị trí | Vấn đề / Rủi ro | Khuyến nghị xử lý (Wave 1) |
|---|---|---|---|
| **HIGH** | L118, L134–138 (và `common.py:106`) | **Lệch độ phân giải `datetime64` (`ns` vs `us` vs `s`) giữa pandas 2.x/3.x & Parquet:** `pd.to_datetime(weather["timestamp"])` và `pd.date_range(..., freq="h")` có thể khác unit với `df["timestamp"]` đọc từ CSV/Parquet; `merge` trên pandas 2.x ném `ValueError` hoặc upcast bất ngờ. | Chuẩn hóa cùng một đơn vị (vd: `as_unit("ns")` hoặc `"us"` nhất quán với `pd.read_csv(..., parse_dates=...)`) trong wrapper/cache và thêm test tương thích unit. |
| **HIGH** | L144–150 | **Schema `*_missing` không ổn định trên subset (smoke test):** `out[col].isna().mean() >= 0.05` tính *toàn cục trên grid hiện tại*. Trên full 16 site, 1 site thiếu 100% chiếm `1/16 = 6.25% >= 5%` nên luôn có cờ; nhưng trên smoke subset (vài site), cột như `sea_level_pressure_missing` có thể tụt `<5%` và **biến mất khỏi schema**, làm gãy `FeatureBuilder`! | Thêm tham số keyword-only tùy chọn `flag_cols: list[str] | None = None` (mặc định giữ nguyên ngưỡng `0.05` cho parity A09), và chốt danh sách cờ chính thức trong `FeatureBuilder` schema manifest. |
| **HIGH** | L211–245 (`_impute_building_metadata`) | **Silent column corruption khi 1 cột thiếu 100% trên subset:** `KNNImputer`/`IterativeImputer` mặc định `keep_empty_features=False` (sklearn ≥1.2) sẽ **bỏ** cột all-NaN → `X_imp[:, :3]` lấy nhầm cột dummy `use_*` vào vị trí `floor_count` rồi gọi `scaler.inverse_transform`! | Truyền `keep_empty_features=True` (hoặc guard `notna().any()` trước khi impute, giữ nguyên NaN nếu cả cột thiếu). |
| **MEDIUM** | L63, L126 (`estimate_site_offsets`) | **Crash với `air_temperature` all-NaN hoặc DataFrame rỗng:** Pandas ≥2.2/3.0 ném `ValueError` khi `.idxmax()` trên Series all-NaN; input rỗng trả `pd.DataFrame([])` không có cột `site_id` → `KeyError` tại L126. | Guard `if len(df) == 0` trả DataFrame đúng schema; nếu site all-NaN `air_temperature` gán `offset_hours = 0` + cảnh báo. |
| **MEDIUM** | L81–86, L162–170 | **Nội suy theo vị trí khi `build_grid=False`:** `interpolate(method="linear")` coi mọi bước liên tiếp cách đều 1 đơn vị; nếu `build_grid=False, interpolate=True`, khoảng trống 10h bị nội suy giống 1h. Ngoài ra nếu cột mang dtype `object` (vd `None` ở unit test) hoặc nullable `Float64`, pandas 3.0 ném `TypeError` khi `interpolate`. | Ép `out[col] = out[col].astype("float64")` trước khi nội suy; ghi rõ `interpolate=True` yêu cầu lưới đều (`build_grid=True`) hoặc dùng `method="time"` khi `build_grid=False`. |
| **MEDIUM** | L121–138 | **Leakage / Consistency khi gọi riêng `weather_train` vs `weather_test`:** Nếu gọi `prepare_weather` riêng cho từng file, `estimate_site_offsets` có thể ra offset khác nhau và mất điểm biên 2016↔2017. Dịch múi giờ cũng cắt bỏ vài giờ đầu `2016-01-01` (offset âm) hoặc cuối `2018-12-31` (offset dương) rồi ffill/bfill. | Luôn gọi `prepare_weather` trên **toàn bộ `weather_train + weather_test` (2016–2018)** một lần duy nhất trước khi join/chunk; lưu bảng `offsets_df` vào manifest. |
| **MEDIUM** | L390, L414–415 (`plot_temperature_alignment`) | **macOS headless matplotlib backend & thiếu giờ:** Import `matplotlib.pyplot` không set `Agg` backend dễ lỗi/mở cửa sổ GUI khi chạy background worker trên macOS. `before.loc[site_id]` giả định đủ 24 giờ `0..23` → crash trên subset thiếu giờ. | Set `matplotlib.use("Agg")` (hoặc `MPLBACKEND=Agg`) ở CLI/script; dùng `.reindex(columns=hours)` trước khi vẽ. |
| **LOW** | L187–200 (`_encode_unknown_groups`) | Index NumPy array bằng pandas Series bool sẽ crash `ValueError` nếu `year_built`/`floor_count` là nullable dtype (`Float32`/`Int64`). Ngoài ra `floor_count` có khoảng hở tại `0` hoặc số lẻ (`1.5`, `3.5`) rơi vào nhóm `0` ("không rõ"). | Chuyển `.to_numpy(dtype=np.float64, na_value=np.nan)`; dùng điều kiện khoảng liên tục nếu mở rộng (giữ nguyên cho integer gốc để parity). |
| **LOW** | L259 | `prepare_building` mặc định `add_missing_flags=False` → sau MICE, Task C mất thông tin tòa nào vốn thiếu `year_built`/`floor_count`. | Giữ default `False` để parity A09; kiểm nghiệm thêm cờ thiếu trong `C01`. |
| **LOW** | L274, L290, L326–335 | Dùng `assert` thay cho `raise ValueError` (bị bỏ qua khi chạy `python -O`). Trong `validate_weather`, site có 1 điểm đo duy nhất bị dịch khỏi lưới sau TZ align sẽ fail L333. | Đổi check đầu vào sang `raise ValueError` nếu harden; giữ nguyên test semantics. |
| **INFO** | L87, L92, L28 | `(-1e-17) % 360.0 == 360.0` (và làm tròn `float32` ra `360.0`) vẫn nằm trong `[0, 360]`, an toàn với `validate_weather` và `sin/cos`. Ghi chú thêm: `precip_depth_1_hr == -1` là mã mưa vết (trace) của NOAA — Task C cần biết. | Ghi chú trong `task_C.md` / `final_report.md`. |

### 2.2. `task_B/src/cleaning.py`

| Mức độ | Vị trí | Vấn đề / Rủi ro | Khuyến nghị xử lý (Wave 1) |
|---|---|---|---|
| **HIGH** | L217–242 (`rule_site_zero_outage`, **active trong B05**) | **Hiệu ứng biên tháng giữa 4-fold CV và Full 2016 train (không phải leakage, nhưng là chênh lệch phân phối cleaning!):** Với M1–M3 (`max_duration_hours=168`), một đợt tắt máy mùa vụ hợp lệ (vd: 1/1 → 5/2 = 840h > 168h) được **giữ** trên full 2016, nhưng ở Fold 0 (bỏ tháng 1), phần đuôi 1/2 → 5/2 chỉ dài **120h ≤ 168h** nên bị **loại nhầm** là outage ngắn! Tương tự, 1 giờ nhích xuống dưới ngưỡng (vd 1 tòa test máy làm `zero_frac=0.89 < 0.90`) sẽ chẻ đợt mùa vụ dài thành hai đợt ≤168h và xóa cả hai. | **Giữ nguyên logic B03a/B05** để bảo toàn parity contract & lịch sử (vì nhìn sang tháng held-out sẽ gây leakage!). Tuy nhiên **bắt buộc đo & báo cáo** chênh lệch số dòng bị loại giữa từng fold CV vs full 2016 (`B05` kỳ vọng ~2.15%) và ghi rõ vào mục Limitations. |
| **MEDIUM** | L74–89 (`_timestamps_to_epoch_seconds`) & L100 | **Timezone-aware dtype & `NaT`:** `np.datetime_data(ts.dtype)` ném `TypeError` với `DatetimeTZDtype` (tz-aware). Nếu có `NaT`, `ts.astype("int64")` ra `INT64_MIN` (`-9.22e18`), làm `t_span` phình lớn và nhánh fallback Hampel ném `OutOfBoundsDatetime`. | Guard `if ts.isna().any(): raise ValueError(...)` và kiểm tra tz-naive (dùng `ts.dtype.unit` hoặc `ts.dt.as_unit("s")`). |
| **MEDIUM** | L191–198 (`rule_site_zero_outage`) | **`n_bldg="count"` giả định không trùng khóa** `(building_id, meter, timestamp)`. Ngoài ra `z` là `int8`: pandas Cython `groupby().sum()` promote lên `int64` (an toàn cho site >127 tòa như Site 2/3/13), **nhưng** cần test thực tế trên pandas phiên bản cài đặt (đặc biệt nếu bật PyArrow backend). | Xác minh khóa `(building_id, meter, timestamp)` duy nhất ở `test_data.py`; cân nhắc dùng `z.astype(np.int32)` nếu harden và thêm unit test `n_bldg = 280 > 127`. |
| **MEDIUM** | L251–261 (`rule_site_zero_outage`) | **Thiếu guard số âm khi bit-pack `uint64`:** Chỉ kiểm `sids.max() < 256 and meters.max() < 16` mà **không** kiểm `sids.min() >= 0 and meters.min() >= 0` (số âm ép `uint64` thành `0xFFFF...` phá toàn bộ khóa bit!). | An toàn trên ASHRAE (`site_id 0..15`, `meter 0..3`); bổ sung `sids.min() >= 0 and meters.min() >= 0` khi harden để tránh bẫy synthetic test. |
| **MEDIUM** | L172, L212 | **Smoke subset `< 5` tòa/site làm B03a thành no-op:** `min_buildings=5` nên nếu profile `smoke` chọn ngẫu nhiên 2–3 tòa/site thì `rule_site_zero_outage` không bao giờ kích hoạt. | Profile `smoke` phải lấy **≥ 5–10 tòa nguyên vẹn trong cùng site** (theo block thời gian liên tục, **không** random row sampling). |
| **LOW** | L301–303 (`_hampel_single_meter_2d`, tắt mặc định) | Comment ghi *"Kiểm tra không trùng (building, hour)"* nhưng **không có code kiểm tra**; `mat[hour_idx, b_codes] = y_log` âm thầm ghi đè nếu trùng khóa. | Thêm check hoặc ghi chú (chỉ ảnh hưởng nếu bật Hampel). |
| **LOW** | L307–309, L324 (`_hampel_single_meter_2d`, tắt mặc định) | Công thức MAD là `median_j(|x_j - median_j|)` (xấp xỉ vector hóa nhanh) thay vì Hampel chuẩn `median_j(|x_j - median_t|)`. `vals < 0` bị âm thầm `maximum(vals, 0.0)`; `NaN` được giữ (`True`). | Ghi chính xác công thức nếu thử `D03b` (Ridge + Hampel). |
| **LOW** | L137 (`rule_flatline`, tắt mặc định) | Khóa trùng `dt == 0 != 3600` sẽ ngắt chuỗi flatline. (Đã kiểm tra IEEE-754 float boundary `n_zero / n_bldg >= thr` với `thr ∈ {0.80, 0.85, 0.90, 0.95}` trên `n_bldg ∈ [5, 299]`: **0 sai lệch**!) | An toàn nếu unique key được bảo đảm. |

### 2.3. Tính khả chuyển macOS & `src/common.py` nguyên văn

- **Windows-only API (`ctypes.windll.kernel32.GlobalMemoryStatusEx`):** **KHÔNG** nằm trong `task_A/src/data.py` hay `task_B/src/cleaning.py`, chỉ nằm trong `task_A/scripts/task_A.py:48-68` và `task_B/scripts/task_B.py:66-87`. Đều đã bọc `try/except Exception` → không crash trên macOS nhưng luôn trả `"RAM info unavailable"`. Khi tích hợp, dùng `psutil.virtual_memory()` + `resource.getrusage(RUSAGE_SELF).ru_maxrss` trong `src/utils.py` (**lưu ý:** trên macOS `ru_maxrss` tính bằng **bytes**, không phải KiB như Linux!).
- **`src/common.py` (contract L83–191):**
  - `load_raw("test")` (L93–100) load trọn `test.csv` (~41.7M dòng) → **không được gọi** trong `scripts/predict.py` (phải đọc chunked).
  - `build_base` (L109): `out["primary_use"].map(codes).astype("int8")` ném `IntCastingNaNError` nếu gặp `primary_use` lạ/NaN. L110 giữ `meter_reading` ở `float64` (tốt cho độ chính xác `log1p` và `rule_flatline`).
  - `BasicModel` (L147–150): không đặt `n_jobs` → LightGBM dùng hết logical cores trừ khi khống chế qua wrapper/env (`OMP_NUM_THREADS`, `n_jobs`).
  - `run_cv` (L177–181): gọi `fb.transform(base.iloc[va])` **2 lần** mỗi fold-meter; xem phân tích sâu ở Mục 3.

---

## 3. Thiết Kế Chống Leakage Cho `run_cv` (Contract L157–190) & Task C Cross-Fitting

### 3.1. Phân tích gốc rễ vấn đề trong `common.run_cv`

```python
# PROJECT_CONTRACT.md lines 175-181 (NGUYÊN VĂN)
if clean_fn is not None:
    tr = tr[clean_fn(base.iloc[tr].reset_index(drop=True))]
fb = features().fit(base.iloc[tr])
m = model().fit(
    fb.transform(base.iloc[tr]), y[tr], fb.categorical_cols,
    X_val=fb.transform(base.iloc[va]), y_val=y[va])
oof[va] = np.clip(m.predict(fb.transform(base.iloc[va])), 0, None)
```

Ba cạm bẫy chí mạng cần tránh:
1. **Cấm kiểm tra `"meter_reading" in df.columns`:** Cả `base.iloc[tr]` **lẫn** `base.iloc[va]` đều chứa cột `"meter_reading"`! Kiểm tra sự có mặt cột target sẽ làm `va` đi nhầm vào nhánh train → **rò rỉ nhãn validation** (vi phạm trực tiếp Master Prompt §3 Rule 3).
2. **Không được dùng `df is self._fit_df`:** Mỗi lệnh `base.iloc[tr]` tạo một `pd.DataFrame` mới nên `id()` luôn khác nhau → `tr` đi nhầm vào nhánh inference → **in-fold self-label leakage**!
3. **Không được dùng bộ đếm stateful ("lần gọi 1 = train, lần 2+ = val"):** Nếu unit test hoặc code inference gọi `fb.fit(tr); fb.transform(va)` (bỏ qua `transform(tr)`), `va` sẽ bị xử lý sai hoặc crash!
4. **Cạm bẫy sai số số học khi dùng công thức trừ `total - block`:** Nếu tính `sum_{-b} = sum_all - sum_b` bằng `float64`, một adversarial test đổi nhãn block `b` thành `1e9` sẽ gây *catastrophic cancellation* (`(100 + 1e9) - 1e9` lệch `~1e-7`) → **fail** kiểm thử invariance nghiêm ngặt!

### 3.2. Thiết kế đề xuất: Hybrid Explicit API + Row-Key Digest Dispatch (RAM thấp, Bitwise-Zero Leakage)

**Bất biến tuyệt đối (Rule 0):** `transform()` và `transform_inference()` **tuyệt đối KHÔNG BAO GIỜ đọc `df["meter_reading"]`**, kể cả khi cột đó tồn tại. Chỉ `fit()` đọc `train_df["meter_reading"]` (trên thang `log1p`).

**1. API công khai của `FeatureBuilder` (`src/features.py`):**
- Tương thích **100% nguyên văn** contract:
  - `fit(self, train_df: pd.DataFrame) -> FeatureBuilder`
  - `transform(self, df: pd.DataFrame, *, mode: Literal["auto", "train_oof", "inference"] = "auto") -> pd.DataFrame`
- API tường minh cho `src/evaluation.py`, `src/pipeline.py`, `scripts/train.py`, `scripts/predict.py`:
  - `fit_transform_train(self, train_df: pd.DataFrame) -> pd.DataFrame` — gọi `fit(train_df)` rồi trả về đặc trưng cross-fit (`mode="train_oof"`), đồng thời hỗ trợ `freeze_for_inference()` để giải phóng ngay inner maps.
  - `transform_inference(self, df: pd.DataFrame) -> pd.DataFrame` — **luôn** dùng `self.inference_maps_` (không bao giờ trả OOF maps, kể cả khi truyền `train_df`!).
  - `freeze_for_inference(self) -> FeatureBuilder` — xóa `_inner_oof_maps_`, `_fit_key_digest_`, `_fit_n_rows_` (cũng tự chạy trong `__getstate__` khi `joblib.dump`!).
  - Thuộc tính chẩn đoán: `self.last_transform_mode_: str` (`"train_oof"` hoặc `"inference"`) để unit test **khẳng định trực tiếp** đường dẫn đã chạy bên trong `common.run_cv`!

**2. Cơ chế Inner Time-Block Cross-Fitting bên trong `fit(train_df)`:**
- **Chia block thời gian (tránh tự tương quan giờ/ngày):**
  - Mặc định **Leave-One-Month-Out (LOMO)** theo `(year, month)`:
    - Trong 4-fold CV: outer train có 9 tháng → 9 inner block, mỗi inner fit dùng `8/9 = 88.9%` dữ liệu (sát phân phối `9/9` ở val).
    - Trong Full 2016 train: 12 tháng → 12 inner block, mỗi inner fit dùng `11/12 = 91.7%` (sát `12/12` ở test).
  - Fallback cho synthetic/smoke `train_df` chỉ có 1 `(year, month)`: chia ngày duy nhất (`floor("D")`) thành `min(3, n_days)` block liên tiếp theo thời gian; nếu `<2` ngày thì chia theo mốc timestamp duy nhất thành `min(3, n_ts)` block; nếu `<2` block thì raise `ValueError` (hoặc tắt target stats có cảnh báo rõ).
- **Tính bằng vòng lặp tường minh `mask = (block_ids != b)` (KHÔNG trừ từ tổng!):**
  - Với mỗi block `b`, tính **toàn bộ phân cấp empirical Bayes smoothing** chỉ trên `train_df[block_ids != b]`:
    1. `prior_global = mean(y_log)` (trong cùng `meter`)
    2. `prior_site = (sum_site + m_site * prior_global) / (cnt_site + m_site)`
    3. `prior_bldg = (sum_bldg + m_bldg * prior_site) / (cnt_bldg + m_bldg)`
    4. `stat_bldg_hour = (sum_bh + m_bh * prior_bldg) / (cnt_bh + m_bh)`
    5. `stat_bldg_dow` / `stat_bldg_how` tương tự với prior `prior_bldg`.
  - Đảm bảo **bitwise-identical (`max |diff| == 0.0`)** khi thay đổi bất kỳ nhãn nào trong block `b` (kể cả gán `1e12`!).
  - **Chuẩn hóa count (nếu dùng làm feature):** Thay vì raw `count` (bị lệch tỷ lệ `8/9` ở train vs `9/9` ở val), chuẩn hóa theo tỷ lệ `count / n_other_blocks` (hoặc mật độ quan sát trung bình/tháng) để loại bỏ distribution shift.
  - **Tòa nhà/nhóm chưa từng xuất hiện (unseen):** Rơi dần theo phân cấp `(building_id, hour) → building_id → (site_id, meter) → global_meter` (tất cả tính trên `block != b` ở train OOF, và 100% cleaned outer train ở inference).
- **Lưu `_inner_oof_maps_` thay vì mảng per-row:**
  - Mảng per-row (9M dòng × 5 cột × 4B) tốn ~180 MB RAM; bảng tra cứu per-block (~33k cặp `(building_id, hour)` × 4B × 9 block) chỉ tốn **~1–3 MB RAM**!
- **Freeze `self.inference_maps_`** trên **100%** `train_df` (cleaned outer train hoặc cleaned full 2016).

**3. Cơ chế Dispatch an toàn cho `transform(df, mode="auto")` trong `common.run_cv`:**
- Trong `fit(train_df)`, tính **BLAKE2b digest** (`self._fit_key_digest_`, ~80 ms cho 9M dòng) **chỉ trên cột khóa định danh** (KHÔNG dùng `meter_reading`!):
  ```python
  digest = blake2b(
      n_rows,
      np.ascontiguousarray(df["building_id"].to_numpy(np.int32)),
      np.ascontiguousarray(df["meter"].to_numpy(np.int16)),
      np.ascontiguousarray(timestamps_to_epoch_seconds(df["timestamp"])),  # int64
  ).digest()
  ```
- Khi `transform(df, mode="auto")` chạy:
  - Nếu `self._inner_oof_maps_ is not None` **VÀ** `len(df) == self._fit_n_rows_` **VÀ** `_row_key_digest(df) == self._fit_key_digest_`: dùng `_inner_oof_maps_` theo `block_id` của từng dòng (`last_transform_mode_ = "train_oof"`).
  - Ngược lại (`base.iloc[va]`, `test_df`, mọi subset khác, hoặc sau `freeze_for_inference()` / `joblib.load()`): dùng `self.inference_maps_` (`last_transform_mode_ = "inference"`).
- **Luồng thực thi trên cả hai đường dẫn:**
  - **Verbatim `common.run_cv`:** `fit(tr)` → `transform(tr)` (**khớp digest → `"train_oof"`**) → `transform(va)` lần 1 (**khác tháng → lệch digest → `"inference"`**) → `transform(va)` lần 2 (**`"inference"`**, bitwise identical lần 1).
  - **Extended `src/evaluation.py:run_cv_extended`:** `X_tr = fb.fit_transform_train(tr)` → `fb.freeze_for_inference()` → `X_va = fb.transform_inference(va)` (chỉ transform `va` **1 lần**!).
  - **Parity bắt buộc:** Trên cùng `base`, `run_cv_extended` và verbatim `common.run_cv` phải cho `X_tr`, `X_va`, `oof`, `scores` **giống hệt nhau** (kiểm chứng trong `tests/test_leakage.py` và `tests/test_pipeline.py`).
- **Lưu ý edge case duy nhất:** Nếu caller tự *xáo trộn* `tr_df` sau `fit(tr_df)` rồi gọi `transform(shuffled_tr, mode="auto")`, digest phụ thuộc thứ tự sẽ rơi sang `"inference"`. Do đó: (a) luôn dùng `fit_transform_train(tr_df)` trong code nội bộ; (b) `common.run_cv` luôn giữ nguyên thứ tự `base.iloc[tr]`; (c) tài liệu hóa rõ ràng trong docstring và cho phép gọi tường minh `transform(df, mode="train_oof")` nếu muốn kiểm tra dòng đã xáo trộn (sẽ raise `RuntimeError` nếu object đã `freeze_for_inference()`).

---

## 4. Ma Trận Nghiệm Thu Gate (G0–G11)

Trạng thái gate chỉ thuộc `{PASS, FAIL, BLOCKED, NOT RUN}`.
**Phân loại tổng thể dự án:**
- `COMPLETE`: **Chỉ khi** toàn bộ `G0–G11 = PASS` (Kaggle upload là tùy chọn thủ công bên ngoài).
- `CONDITIONAL`: Các pipeline cốt lõi đạt nhưng còn giới hạn/caveat tồn đọng.
- `PARTIAL`: Còn phase/gate chưa hoàn tất (`NOT RUN` hoặc `FAIL`).
- `BLOCKED`: Dependency/tài nguyên không thể tự giải quyết (tuyệt đối **không** đổi blocker thành `PASS`).

| Gate | Phase | Owner chính | Verifier độc lập | Artifact bắt buộc | Kiểm tra tự động (Exit code = 0) | Tiêu chí FAIL không thương lượng |
|---|---|---|---|---|---|---|
| **G0** | 00: Audit & Init | `coordinator`, `data-eng` | `qa-verifier` | `AGENTS.md`, `MASTER_PLAN.md`, `PROGRESS.md`, `DECISIONS.md`, `README.md`, `configs/{smoke,standard,full}.yaml`, `requirements.txt`, `requirements-lock.txt`, `.gitignore`, `logs/workers/*/wave0_*` | Verify imports toàn bộ stack trong venv; `data/raw/*.csv` symlink hợp lệ + SHA-256 + row counts khớp; `git status` không track raw/venv/cache; `python -m scripts.prepare --profile smoke` chạy sạch | Raw/original `task_A/`, `task_B/` bị sửa/xóa; thiếu thư viện ML/libomp không xử lý; `.gitignore` hở raw CSV hoặc `.venv` |
| **G1** | 01: A/B Integration | `data-eng` | `qa-verifier` | `src/{config,common,data,cleaning,utils}.py`, `results/historical/`, `results/ablation_{A,B}.csv`, reproduced evidence, full `C00` manifest | `diff` xác nhận `config.py`/`common.py` khớp nguyên văn contract; `pytest tests/test_data.py tests/test_cleaning.py -q`; chạy `cleaning.run_synthetic_tests()`; tái lập A00/A09/B00/B05 (hoặc giải thích định lượng chênh lệch); chạy full `C00 = A09+B05+BasicFeatures` | `config.py`/`common.py` bị sửa không có decision; trùng khóa `(site_id, timestamp)` hoặc sai 26,304h/site; `make_clean_mask` mutate input / xóa validation / không ngắt ở `dt != 1h`; ghi đè historical artifacts |
| **G2** | 02: Task C Features | `feature-eng` | `qa-verifier` | `src/features.py`, `scripts/task_C.py`, `results/ablation_C.csv`, `ablation_C_details.csv`, feature schema manifest, `reports/task_C.md`, `reports/figures/C_*.png` | `pytest tests/test_features.py -q`; full 4-fold CV cho `C00–C07` (C01–C06 so rõ với C00, không cumulative mơ hồ); `ablation_C.csv` đủ 7 cột contract + khớp manifest | Thiếu meter/fold ở full CV; có `inf`/`object` col/categorical âm; `transform` đổi số dòng hoặc thứ tự; thiếu C01–C07 hoặc bịa số liệu |
| **G3** | 02: Leakage Audit | `qa-verifier` | `qa-verifier` (độc lập với `feature-eng`) | `tests/test_leakage.py`, biên bản kiểm toán leakage độc lập trong `logs/workers/qa-verifier/` | `pytest tests/test_leakage.py -q` (100% PASS, 0 skipped): outer-val target perturbation, inner-block perturbation (`max |diff| == 0.0`), inference without target, verbatim `common.run_cv` mode assertion, rolling past-only & site boundary, reload frozen mode | **Bất kỳ** dấu hiệu rò rỉ nào (`max |diff| > 0`), suy ra train mode từ `"meter_reading" in df.columns`, target lag, centered/future rolling, hoặc test leakage bị skip |
| **G4** | 03: Models (LGBM/CB/Ridge) | `ml-eng` | `qa-verifier` | `src/models.py`, `scripts/task_D.py`, `results/ablation_D.csv` (D00–D03), manifests per-meter/fold | `pytest tests/test_models.py -q`; full 4-fold CV cho cả 3 họ model (`D01` LGBM, `D02` CatBoost, `D03` Ridge) + `D00` trên cùng C đã chốt | Bỏ sót bất kỳ họ model nào (LGBM, CatBoost, Ridge); Ridge tạo dense matrix OOM hoặc tự bật Hampel không kiểm soát; thiếu default 0-arg constructor; output NaN/inf; reload không parity |
| **G5** | 03–04: Tuning & Ensemble | `ml-eng` | `qa-verifier` | Optuna persistent study DB, `results/best_params.json`, `results/ensemble_weights.json`, `D04–D06` manifests | Verify constraints trọng số (`w >= 0`, `sum(w) == 1.0` per meter); so sánh equal-weight vs optimized vs best single; log cả `selection_cv` và `cross-fitted weights` / `inner-split` diagnostic | Tune trên test; thiếu Optuna storage/log trial lỗi; gọi same-OOF optimized score là "independent"; ép dùng ensemble khi tệ hơn best single |
| **G6** | 04: Integrated Eval | `ml-eng`, `research-eda` | `qa-verifier` | `results/cv_results.csv`, `results/ablation_pipeline.csv`, OOF parquet/npy, error analysis & temporal eval report/plots, frozen final config | Verify OOF 100% khớp `train.csv` (đúng 1 pred/row, no NaN/dup/inf); leave-one-component-out (`-A`, `-B`, `-C`, `-D`); temporal `T1–9 → T10–12` (đủ 4 meter + riêng M0); check parity `rmsle_from_log` | Thiếu component ablation hoặc tắt join thiết yếu; đánh nhãn sai diagnostic temporal thành independent; claim vượt nhóm khóa trước khi khác split/meter/mask |
| **G7** | 05: Final Full Train | `ml-eng` | `qa-verifier` | `artifacts/models/*`, `artifacts/preprocessors/*`, schema/config/versions/weights manifest | `python -m scripts.train --profile full`; verify log tỷ lệ loại B05 trên full 2016; reload toàn bộ model + preprocessor & assert prediction parity (`atol=1e-6`) | Train thiếu meter; không đóng băng preprocessor (`_inner_oof_maps_` còn trong file lưu); reload lỗi hoặc lệch dự đoán; không ghi code/data/config fingerprint |
| **G8** | 05: Submission Validation | `ml-eng` / `coordinator` | `qa-verifier` | `outputs/submission.csv`, chunk checkpoints/manifest, SHA-256 checksum, validation report | `python -m scripts.predict --profile full`; streaming validator: header đúng `row_id,meter_reading`, exact row count `== len(test) == len(sample_submission)`, `row_id == 0..N-1` unique/đúng thứ tự, 0 NaN/inf/negative/extra index, đủ 4 meter; chunk-vs-batch parity test | Dùng sample thay thế; âm thầm thay NaN/inf thành 0; thiếu dòng/sai `row_id`/cột thừa; `METERS != [0,1,2,3]`; upper clip chưa kiểm chứng; tự động upload Kaggle |
| **G9** | 06: QA & Reproducibility | `qa-verifier` | `qa-verifier` (độc lập review full diff) | Full pytest log, smoke E2E log, final experiment manifests, resource telemetry (`psutil`/peak RAM/threads) | `python -m pytest -q` (ALL mandatory tests PASS, **0 failed, 0 mandatory skipped**); `python -m scripts.run_all --profile smoke`; check cache invalidation & resume guard; kiểm tra không còn heavy job song song | Xóa assertion/sửa expected value để pass; bất kỳ mandatory test nào `SKIPPED` hoặc `FAILED`; metric thiếu bị điền `0` thay vì `null`; thiếu command/exit code evidence |
| **G10** | 07: Academic Delivery | `academic-writer`, `research-eda` | `qa-verifier` | `reports/{task_A,task_B,task_C,task_D,final_report,presentation,defense_guide}.md`, `reports/figures/*.png`, `notebooks/{01_eda,02_results_demo}.ipynb`, `README.md` | Automated table/number consistency check (so mọi số trong `.md` với `.csv`/manifest); `presentation.md` 15–20 slide; `defense_guide.md` ≥30 Q&A; notebook execute sạch không duplicate pipeline; README phân biệt lệnh verified vs unrun | Bịa bất kỳ số liệu/biểu đồ/tác giả/leaderboard/tham khảo nào; lẫn lộn historical vs reproduced / smoke vs full; hình không từ dữ liệu thật mà không gắn nhãn illustrative |
| **G11** | 07: Packaging | `coordinator` | `qa-verifier` | `ASHRAE-GEPIII-v1.0.0-Review.zip`, artifact inventory (exact path/bytes/SHA-256), qualification report | `zipfile` integrity (`testzip() is None`); scan nội dung ZIP: **0** raw CSV, `.venv`, `__pycache__`, cache lớn, model binary lớn, `submission.csv` lớn, `.git`, secrets/tokens; verify size hợp lý | Rò rỉ file raw/submission/model nặng/credentials/venv vào ZIP; ZIP hỏng; thiếu qualification report hoặc checksum file local |

---

## 5. Danh Mục Test Bắt Buộc Cho `tests/test_*.py`

Quy tắc cứng: **Mọi test liệt kê dưới đây đều là MANDATORY.** `pytest.skip` không được tính là `PASS` cho G9. Dùng dữ liệu tổng hợp nhỏ, deterministic (`seed=42`) để suite chạy nhanh (`< 30s`) mà không phụ thuộc load 20M dòng (kèm marker riêng nếu có test nhẹ đọc header/slice của raw CSV).

### 5.1. `tests/test_data.py`
1. `test_config_and_common_verbatim_contract`: Kiểm tra tồn tại `DATA_DIR`, `SEED=42`, `METERS=[0,1,2,3]`, `N_FOLDS=4`, 16 `PRIMARY_USES`; kiểm tra chữ ký & hành vi `fold_id` (F0={1,5,9}, F1={2,6,10}, F2={3,7,11}, F3={4,8,12}), `eval_mask` (Site 0 M0 `< 2016-05-21` = False, `== 2016-05-21 00:00` = True, M1/Site 1 = True), `rmsle_from_log`.
2. `test_estimate_site_offsets_range_and_peak`: Đỉnh UTC tại `{0, 2, 3, 14, 19, 23}` → offset nằm trong `[-12, 11]` và `(peak_utc + offset) % 24 == 14`.
3. `test_estimate_site_offsets_empty_and_all_nan_site`: Xử lý an toàn DataFrame rỗng và site có `air_temperature` toàn NaN (không crash `ValueError`/`KeyError` sau khi harden, hoặc ghi rõ contract).
4. `test_prepare_weather_grid_unique_keys_and_bounds`: Đủ `n_sites * 26_304` dòng, `2016-01-01 00:00` → `2018-12-31 23:00`, 0 trùng `(site_id, timestamp)`, giữ đủ `WEATHER_BASE_COLS`, không mutate input.
5. `test_prepare_weather_missing_flags_computed_before_interp`: Cờ `*_missing` (int8, giá trị ∈ `{0,1}`) phản ánh NaN **trước** nội suy, không phải toàn `0` sau nội suy; test tham số ổn định schema `flag_cols` trên subset.
6. `test_prepare_weather_circular_wind_interpolation`: Nội suy giữa `350°` và `10°` đi qua `0°/360°` (không qua `180°`!); cặp đối diện `0°` & `180°` (suy biến) không tạo `NaN`; giá trị quan sát thật (`360.0`, `12.5`) được giữ nguyên; mọi giá trị ∈ `[0, 360]`.
7. `test_prepare_weather_all_missing_site_column_stays_nan`: Site có cột thiếu 100% giữ nguyên 100% NaN; site khác có dữ liệu được nội suy hết NaN (0 NaN còn lại).
8. `test_prepare_weather_datetime_resolution_and_object_dtype`: Tương thích `datetime64[s/ms/us/ns]` và string timestamp; join với `build_base` không lỗi unit mismatch, giữ nguyên số dòng & thứ tự dòng.
9. `test_prepare_building_all_strategies_and_immutability`: Cả 4 chiến lược (`keep_nan`, `unknown_group`, `knn`, `iterative`) giữ nguyên số dòng, thứ tự `building_id`, unique `building_id`, không sửa `site_id/primary_use/square_feet`, không mutate input, `year_built`/`floor_count` nằm trong `[min, max]` gốc và không dùng `meter_reading`.
10. `test_prepare_building_all_nan_column_guard`: Subset có `floor_count` toàn NaN không bị `IterativeImputer`/`KNNImputer` dịch cột nhầm sang dummy `use_*`.
11. `test_build_base_preserves_order_and_meter_reading_float64`: Kiểm tra `len(out) == len(df)`, thứ tự dòng bảo toàn kể cả khi xáo trộn, `meter_reading` giữ `float64`, float khác xuống `float32`, `primary_use_code` là `int8` trong `0..15`.

### 5.2. `tests/test_cleaning.py`
1. `test_make_clean_mask_contract_and_immutability`: Gọi 1 tham số `make_clean_mask(df)` trả `np.ndarray` `dtype=bool`, cùng độ dài, không sửa values/dtypes/index/columns của `df`; test DataFrame rỗng → length 0 `bool`.
2. `test_non_range_index_and_shuffled_order_parity`: `df` có index không liên tục `[100, 5, 999, ...]` (giống `base.iloc[tr]`) và bị xáo trộn `perm` → `mask_shuf == mask_orig[perm]`.
3. `test_rule_site0_error_exact_boundary`: `2016-05-20 23:00` (`False`) vs `2016-05-21 00:00` (`True`); Site 0 M0 giá trị `> 0` trước cutoff vẫn `False`; Site 0 M1–M3 và Site ≠ 0 vẫn `True`.
4. `test_rule_site_zero_outage_thresholds_and_min_buildings`: `n_bldg = 4 < 5` (giữ); `n_bldg = 5` với `0.80` (M0), `0.90` (M1), `0.85` (M2), `0.90` (M3) đúng biên drop vs dưới biên keep; tòa `> 0` trong giờ outage luôn được giữ.
5. `test_rule_site_zero_outage_duration_cap_m1_m3_vs_m0`: M1/M2/M3 `run_len == 168` (loại) vs `run_len == 169` (giữ — bảo vệ mùa vụ); M0 `run_len == 500` (loại vì `max_duration_hours[0] = None`).
6. `test_rule_site_zero_outage_month_gap_break`: 100h M1 zeros cuối T1 + khuyết T2 + 100h M1 zeros đầu T3 → ngắt tại `dt != 1h` (ghi nhận rõ hành vi từng fold).
7. `test_rule_site_zero_outage_large_site_no_int8_overflow`: Site có `n_bldg = 280` (>127) với 260 tòa `== 0` → `zero_frac = 260/280 ≈ 0.9286` (không bị tràn `int8`).
8. `test_rule_site_zero_outage_bitpack_vs_fallback_parity`: Kết quả nhánh `uint64` bit-pack khớp 100% nhánh `pd.MultiIndex` fallback (kể cả guard khi `site_id`/`meter` biên lớn).
9. `test_b05_default_protects_site8_24h_step_and_seasonal_zeros_and_keeps_flatline_hampel_off`: B05 mặc định giữ bước 24h Site 8, giữ chuỗi 0 mùa vụ M1–M3 (>168h), giữ chuỗi flatline dương 80h (`use_flatline=False`), giữ gai dương 500k (`use_hampel=False`), loại Site 0 M0 non-zero trước `2016-05-21`.
10. `test_rule_flatline_and_hampel_time_gap_and_seasonal_zero`: Tích hợp đủ kiểm tra cho `B02a/b` và `B04a/b` (ngắt ở `dt != 1h`, bảo vệ 24h Site 8, bảo vệ 0 mùa vụ M1–M3, nhánh fallback non-hourly của Hampel).
11. `test_timestamp_resolutions_and_nan_target`: `datetime64[s/ms/us/ns]` và string trả mask giống hệt nhau; `meter_reading = NaN` không crash.

### 5.3. `tests/test_features.py`
1. `test_add_weather_features_schema_and_formulas`: Kiểm tra công thức vật lý (RH ∈ `[0, 100]`, apparent temp đúng đơn vị °C, HDD/CDD `>= 0` theo base temperature đã chốt, `wind_sin^2 + wind_cos^2 ≈ 1`, NaN tại site thiếu 100% vẫn hợp lệ không thành `inf`).
2. `test_add_weather_features_rolling_exact_values_and_no_future`: Giá trị rolling 24h/72h khớp tính tay tại biên và giữa chuỗi; thay đổi weather tương lai (`t > t0`) không đổi feature tại `t0`; không chảy dữ liệu giữa 2 `site_id` liền kề.
3. `test_add_weather_features_chunk_invariance`: Tính trên toàn trục thời tiết trước khi join cho kết quả giống hệt dù `test` được chia chunk bất kỳ.
4. `test_feature_builder_contract_schema_dtypes_order`: `fit(tr)` trả `self`; `transform(df)` giữ đúng `len(df)` và thứ tự dòng (kể cả khi xáo trộn hoặc non-RangeIndex); 100% cột numeric; **0** `inf`/`-inf`; **0** cột `meter_reading`; `categorical_cols` đều tồn tại, kiểu nguyên, **không âm** (`>= 0`).
5. `test_feature_builder_calendar_ranges`: `hour ∈ [0,23]`, `dayofweek ∈ [0,6]`, `month ∈ [1,12]`, `hour_of_week ∈ [0,167]`, `sin^2 + cos^2 ≈ 1`.
6. `test_feature_builder_unseen_and_missing_groups`: `building_id` mới, `(building_id, hour)` mới, `site_id` mới, `primary_use` thiếu/lạ, `year_built`/`floor_count` NaN → fallback đúng phân cấp (`bldg → site → global`), không crash, không `inf`, categorical code vẫn nguyên `>= 0`.
7. `test_feature_builder_inference_without_target_column`: `transform(test_df)` và `transform_inference(test_df)` (không có cột `meter_reading`) chạy thành công, schema khớp hệt train (`list(X_tr.columns) == list(X_te.columns)` và dtypes khớp).
8. `test_feature_builder_serialization_reload_parity`: `joblib.dump/load` giữ nguyên output `transform(va)` / `transform(test)` bitwise-identical, và xác nhận `_inner_oof_maps_` / `_fit_key_digest_` đã bị strip khỏi file lưu.
9. `test_feature_builder_no_input_mutation_and_determinism`: Không mutate `tr_df`, `va_df`, `test_df`; gọi lặp `transform` ra kết quả giống hệt nhau.

### 5.4. `tests/test_leakage.py` (**Gate G3 — Independent Verifier**)
1. `test_outer_validation_target_perturbation_zero_effect`: Đổi `va_df["meter_reading"]` thành `0.0`, `1e9`, và xóa hẳn cột `meter_reading` → `fb.transform(va_df)` và `fb.transform_inference(va_df)` **bitwise identical (`max |diff| == 0.0`)**; `fb.inference_maps_` không đổi.
2. `test_inner_block_target_perturbation_zero_effect`: Với **mọi** inner block `b`, đổi nhãn `tr_df` trong block `b` sang `1e9` (và `0.0`), fit lại `fb2` → mọi cột feature của các dòng thuộc block `b` trong `fb2.transform(tr_df)` và `fb2.fit_transform_train(tr_df)` **bitwise identical (`max |diff| == 0.0`)** với `fb`! (Bắt chết cả self-label leakage lẫn float cancellation `total - block`!)
3. `test_no_mode_inference_from_target_column_presence`:
   - `va_df` **CÓ** cột `meter_reading` → `fb.transform(va_df)` vẫn phải vào `mode == "inference"` (`fb.last_transform_mode_ == "inference"`).
   - `tr_df` **ĐÃ XÓA** cột `meter_reading` → `fb.transform(tr_df_no_y)` vẫn phải vào `mode == "train_oof"` (khớp `fit_transform_train`).
   - `va_df` có **cùng `len()`** với `tr_df` (split 50/50) nhưng khác timestamp → vẫn vào `mode == "inference"`.
4. `test_verbatim_run_cv_uses_correct_dispatch_modes`: Monkeypatch/spy `FeatureBuilder` chạy qua **`src.common.run_cv` nguyên văn**: khẳng định ở mỗi `(meter, fold)`, lệnh gọi trên `tr` chạy `"train_oof"`, cả **2** lệnh gọi trên `va` đều chạy `"inference"`, `va` không bị `clean_fn` loại dòng, và `fit` chỉ nhận các dòng **đã clean** của outer train (`tr` sau `clean_fn`, không chứa dòng Site 0 `< 2016-05-21`).
5. `test_reloaded_feature_builder_never_enters_train_oof`: Sau `joblib.load()` (hoặc `freeze_for_inference()`), ngay cả khi gọi `fb.transform(tr_df)` vẫn chạy `"inference"` (`inference_maps_`).
6. `test_no_direct_target_or_lag_columns`: Kiểm tra tên cột (không có `meter_reading`, `y_log`, `lag_target`) và kiểm tra khi đổi nhãn tại `t-1` (trong cùng inner block) không đổi feature tại `t`.
7. `test_weather_rolling_no_future_leakage_and_site_isolation`: Đổi toàn bộ weather `t > t0` thành `999.0` → rolling features tại `t <= t0` **không đổi (`0.0` diff)**; đổi weather `site_id=1` thành `-999.0` → features `site_id=0` **không đổi**.
8. `test_cleaning_only_applied_to_outer_train`: Chèn outlier/Site-0-error vào outer validation fold → `run_cv` và `run_cv_extended` giữ đủ 100% số dòng validation trong `oof` (không drop, không NaN), và `clean_fn` chỉ nhận đúng chỉ số `tr` (`tr ∩ va == ∅`).
9. `test_single_block_and_unseen_month_building_fallback`: Tòa nhà chỉ xuất hiện trong duy nhất 1 inner block `b` → ở block `b`, `target_stat` của nó **không** dùng nhãn của chính nó mà fallback về `site/global` của `block != b`.

### 5.5. `tests/test_models.py`
1. `test_zero_arg_constructors_and_contract_interface`: `LGBMModel()`, `CatBoostModel()`, `RidgeModel()`, `Ridge()`, `EnsembleModel()` khởi tạo không tham số; `fit(X, y_log, categorical_cols, X_val=..., y_val=...)` trả `self`; `predict(X)` trả 1D `np.ndarray` độ dài `len(X)`, hữu hạn (0 NaN/inf).
2. `test_fit_without_validation_set`: Cả 3 họ model + Ensemble fit được khi `X_val=None, y_val=None` (bắt buộc cho final full-2016 training!).
3. `test_categorical_and_missing_handling`: Xử lý `NaN` numeric, unseen category ở test, và native categorical dtype (đặc biệt CatBoost int/str sentinel & LightGBM categorical) mà không crash.
4. `test_ridge_uses_sparse_encoding_no_dense_explosion`: Xác nhận pipeline Ridge dùng `OneHotEncoder(handle_unknown="ignore", sparse_output=True)` (giữ ma trận sparse `scipy.sparse.issparse`).
5. `test_model_save_reload_prediction_parity`: Lưu & tải lại từng họ model + Ensemble → `np.allclose(pred_before, pred_after, atol=1e-6)`.
6. `test_ensemble_weight_constraints_and_log_space_blend`: Trọng số `w >= 0`, `abs(sum(w) - 1.0) < 1e-9` cho từng meter; reject trọng số âm hoặc tổng ≠ 1; dự đoán bằng đúng tổ hợp tuyến tính `sum(w_i * pred_log_i)` trên thang `log1p`.
7. `test_per_meter_routing_and_thread_cap`: `model(meter=m)` / `for_meter(m)` áp dụng đúng config theo meter và tuân thủ `n_jobs` / `thread_count` cap.

### 5.6. `tests/test_pipeline.py`
1. `test_run_cv_extended_matches_verbatim_common_run_cv`: Trên synthetic 4-fold 4-meter dataset (có `clean_fn=make_clean_mask`, `features=FeatureBuilder`), `scores` và `oof` của `src/evaluation.py:run_cv_extended` khớp **sát/hệt** `src/common.py:run_cv`.
2. `test_oof_alignment_split_disjoint_and_pooled_rmsle`: Với mọi meter, `union(va_k) == all_meter_rows`, `va_i ∩ va_j == ∅`, không NaN/dup; `rmsle` tính từ **pooled OOF** (không phải trung bình cộng RMSLE các fold!).
3. `test_eval_mask_reference_parity`: So sánh `rmsle` (masked) vs `rmsle_all_rows` khi chèn sai số lớn vào Site 0 M0 `< 2016-05-21` → `rmsle` **không đổi**, `rmsle_all_rows` tăng!
4. `test_chunked_vs_batch_prediction_parity`: Dự đoán `test` bằng chunk size nhỏ (`chunk_size=17`, `100`) khớp **bitwise/atol=1e-6** với full batch prediction, bảo toàn `row_id`, `expm1` và clip `>= 0`.
5. `test_non_finite_prediction_raises_not_silently_zeroed`: Nếu model giả trả `NaN` hoặc `inf`, pipeline **phải raise `ValueError`**, cấm âm thầm thay bằng `0`.
6. `test_submission_validator_catches_all_defects`: Validator PASS trên file hợp lệ và **FAIL** trên từng lỗi: sai header, thiếu/thừa dòng, sai thứ tự `row_id`, trùng `row_id`, có cột index thừa, `NaN`, `inf`, giá trị âm, thiếu 1 meter (khi có test mapping), hoặc `METERS != [0,1,2,3]`.
7. `test_e2e_smoke_pipeline_and_atomic_checkpoint_resume`: Chạy E2E smoke (prepare → cv → train → predict → validate); kiểm tra atomic write (file `.tmp` → `os.replace`), resume bỏ qua phase đã hoàn tất khi fingerprint khớp, và **tự invalidate cache / rerun** khi thay đổi config hash hoặc schema!
8. `test_manifest_schema_and_null_not_zero`: Manifest chứa đủ trường bắt buộc; trạng thái `NOT RUN`/`PENDING` có metric `null` (`None`), **không** ghi `0.0`.
9. `test_resource_lock_prevents_concurrent_heavy_jobs`: Kiểm tra lockfile owner/PID chặn 2 heavy job chạy song song và dọn lock khi kết thúc/lỗi (không kill tiến trình người dùng).
10. `test_ablation_csv_contract_columns_and_acceptance_rule`: Kiểm tra `ablation_X.csv` đúng 7 cột contract và hàm ra quyết định `accept`/`reject` đúng quy tắc `delta < 0` & `≥3/4` meter không xấu đi.

---

## 6. Tiêu Chí Từ Chối Cứng (Non-Negotiable Failure Criteria)

Bất kỳ vi phạm nào dưới đây tự động đặt gate tương ứng thành **`FAIL`** (không ngoại lệ):
1. **Rò rỉ dữ liệu:** Bất kỳ test nào trong `test_leakage.py` fail; suy ra train mode từ cột `meter_reading`; dùng target lag; làm sạch validation/test; fit target stats trên dữ liệu chưa clean hoặc gồm validation.
2. **Vi phạm hợp đồng ngầm:** Sửa `src/config.py`, `src/common.py`, `fold_id`, `eval_mask`, metric `rmsle`, hoặc ngưỡng B01/B03a mà không có `DECISIONS.md` + diff + parity test.
3. **Bịa đặt / Che giấu:** Ghi số liệu, timing, test count, plot, leaderboard hoặc reference không có artifact chạy thật; biến blocker/quota thành `PASS`; xóa assertion để pass test; điền `0` cho metric chưa chạy; âm thầm thay `NaN`/`inf` bằng `0` ở submission.
4. **Hỏng tính nguyên vẹn bàn giao:** Sửa/xóa `ashrae-energy-prediction (2)/`, `task_A/`, `task_B/` gốc, hoặc ghi đè `results/historical/`; commit/ZIP raw CSV, model binary lớn, `submission.csv`, `.venv`, `.git` hoặc credentials.
5. **Bỏ qua phạm vi:** Bỏ meter (`METERS != [0,1,2,3]`), bỏ fold, bỏ họ model bắt buộc (LGBM/CatBoost/Ridge), dùng sample thay full submission, hoặc skip mandatory tests rồi claim `COMPLETE`.
6. **Sai lệch trung thực khoa học:** Gọi same-OOF weight / outer-val early stopping / full-2016-selected temporal holdout là `"independent"`; cộng thẳng delta A09 và B05; tuyên bố hơn nhóm khóa trước khi khác điều kiện; tự động nộp Kaggle/push remote.
7. **Vi phạm tài nguyên:** Chạy đồng thời ≥2 heavy jobs hoặc nested parallelism không giới hạn threads.
