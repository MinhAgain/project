# ASHRAE Great Energy Predictor III — Pipeline Tích Hợp (Branch `yuhmad` — Proposed Candidate)

Bài tập lớn môn **Nhập môn Học máy và Khai phá dữ liệu** trên bộ dữ liệu Kaggle `ashrae-energy-prediction`: hồi quy phụ tải năng lượng theo giờ (`meter_reading`) cho **1.449 tòa nhà** thuộc **16 site** trên **đủ 4 loại công tơ (meter)** (`0`: điện, `1`: nước lạnh, `2`: hơi nước, `3`: nước nóng).

> **Giới thiệu nhánh cá nhân `yuhmad` (*Personal Improved Edition — Proposed Candidate*, `DEC-P10-01`):**
> Nhánh **`yuhmad`** do thành viên **`yuhmad`** đề xuất, xây dựng trên nền kho lưu trữ chính thức của nhóm (`https://github.com/MinhAgain/project.git`, nhánh `main` tại `6c91f1f8`) và **kế thừa đóng góp của các thành viên trong nhóm** (`MinhAgain` — Task A/B `f86797dd` & Task C/D `db58a5be`/`6c91f1f8`; `ManhHaHuy06` — Task C v1 `070fa41c`; *thông tin họ tên/MSSV/vai trò/GVHD chưa xác nhận được giữ nguyên placeholder theo `DEC-P09-07`*).
> - **Tình trạng quản trị:** Nhánh này **KHÔNG thay thế nhánh `main` chính thức** và **CHƯA được cả nhóm phê duyệt làm phiên bản chính thức**. Chủ kho nhóm (`MinhAgain`) toàn quyền xem xét, kiểm thử, mở Pull Request, merge toàn bộ/một phần, hoặc từ chối.
> - **Tóm tắt cải tiến tích hợp (Strategy G2 single-parent selective snapshot, zero-retrain Option A):** Tích hợp pipeline đầu-cuối cho cả 4 meter (`20,22M` train / `41,70M` test) trong trần mềm `6,5 GiB` RAM, mở rộng bộ đặc trưng `AG-C07` (`52` cột, Hybrid `FeatureBuilder` chống rò rỉ `G3 PASS`), tinh chỉnh Optuna & cắt tỉa trọng số đơn hình cross-fitted theo từng meter (`DEC-018`, `DEC-022`, `11` mô hình hoạt động), bổ sung Conditional LOCO, holdout `T1–9 → T10–12` (`DIAGNOSTIC`), phân tích sai số `2.380` chuỗi, bộ kiểm thử tự động `pytest`, sửa `--validate-only` chỉ đọc (`REV-04`), bộ tài liệu/slide/hướng dẫn bảo vệ (`39` Q&A), vệ sinh đường dẫn cá nhân (`DEC-P09-01`), và lưu trữ nguyên bản toàn bộ tệp upstream tại **`archive/group_upstream/`** (`32` tệp từ `6c91f1f8`) và **`archive/group_upstream_taskC_v1/`** (`8` tệp từ `070fa41c`). Chi tiết phả hệ & quy công: xem `docs/YUHMAD-BRANCH-PROVENANCE.md` và `archive/README.md`.
> - **Trạng thái cổng QA:** Mốc nền cục bộ Phase 00–07 (offline commit `4f00d556`, `pipeline_code_fingerprint = 44e442cf9b7f...`): **`G0–G11 PASS` (`12/12` gate)**. Đối chiếu Phase 09: **`R09-01–R09-07 PASS` (`7/7`)**. Kiểm định tích hợp nhánh `yuhmad` (Phase 11, commit `2469290d`): **`Q11-01–Q11-11 PASS` (`11/11` gate)** — gồm **`pytest`: `130 passed, 0 failed, 0 skipped`** (`20,50s` pytest / `21,40s` wall, peak RSS `0,4847 GiB`; mốc lịch sử Phase 06 `G9`: `118 passed`, `18,41s`), `73/73` manifest JSON (`0` sai lệch khi khôi phục `<REPO_ROOT>`), `15/15` full-2016 binary SHA-256 (`177,61 MiB`, reload `max_abs_diff = 0.0`), và streaming read-only `outputs/submission.csv` (`41.697.600` dòng, `759,23 MiB`, `112,00s`, manifest bất biến) — xem `PROGRESS.md` và `logs/workers/qa-verifier/p11_final_qualification.md`.
> - **Trạng thái nộp Kaggle:** **`NOT SUBMITTED`** (`DEC-010` — không tự động upload/submit; không tuyên bố điểm Public/Private LB).

### Đối chiếu nhanh: Official Upstream `main` (`6c91f1f8`) vs Nhánh đề xuất `yuhmad` *(Reported CV)*

> **Lưu ý giao thức (KHÔNG so thẳng như cùng hoàn toàn điều kiện):** Hai chuỗi kết quả dưới đây là **reported CV scores** chạy trên môi trường & giao thức khác nhau: upstream (`MinhAgain`, `6c91f1f8`) chạy Windows `x86_64` + **NVIDIA RTX 4060 GPU** (`numpy 2.5.4 / pandas 3.1.0 / sklearn 1.9.1`), dùng HPO & vector trọng số **dùng chung** fit **same-OOF**, `44` cột (`GRP-C06b`); nhánh `yuhmad` (`AG-*`) chạy macOS `arm64` Apple M1 Pro **CPU-only** (`numpy 1.26.4 / pandas 2.2.3 / sklearn 1.5.2`), HPO & trọng số **riêng từng meter**, cross-fit trọng số tầng 8 (`DEC-022`), `52` cột (`AG-C07`). Các ID trùng nhau (`C01–C07`, `D00–D06`, tổng `14` xung đột) được tách bằng tiền tố **`GRP0-`** (`070fa41c`, `ManhHaHuy06`), **`GRP-`** (`6c91f1f8`, `MinhAgain`), **`AG-`** (`yuhmad`), và **`SYN-`** (dự trữ).

| Hạng mục / Mốc thí nghiệm | Official upstream `main` (`6c91f1f8`, `MinhAgain`) | Nhánh đề xuất `yuhmad` (`AG-*`) | Chênh lệch (`AG − GRP`, reported CV) | Ghi chú công bằng |
|---|---:|---:|---:|---|
| **Mốc neo chung (`C00`)** | `0.947198` (`GRP-C00`) *(và `GRP0-C00 = 0.947198`)* | `0.947198` (`AG-C00`) | **`0.000000`** | Khớp 6 chữ số trên cả 3 nhánh *(Task C v1 `ManhHaHuy06` `070fa41c`: `GRP0-C03 = 0.934731`)* |
| **Best Task C (`BasicModel` 300t)** | `0.864957` (`GRP-C06b`, 44 cột) | `0.837973` (`AG-C07`, 52 cột) | **`-0.026984`** | **Không diễn giải nhân quả** (`85,2%` hiệu số cuối): `AG-C07` giữ `month`/`dayofyear` nguyên dưới CV xen kẽ vs `GRP-C08` chỉ dùng `sin_doy/cos_doy` (`0.873318`); trên Ridge chỉ lệch `-0.003636` |
| **Default CatBoost** | **`0.904564`** (`GRP-D03`, RTX 4060 GPU) | `0.976574` (`AG-D02`, M1 Pro CPU) | **`+0.072010`** | **Upstream GPU vượt trội** (1200t d7 GPU vs 400t d6 CPU) |
| **Tuned CatBoost** | **`0.864304`** (`GRP-D05`, RTX 4060 GPU) | `0.897060` (`AG-D05`, M1 Pro CPU) | **`+0.032756`** | **Upstream GPU vượt trội** (1600t d9 GPU vs 500–800t d7–8 CPU; không chạy thêm CatBoost dưới Option A) |
| **Final Ensemble** | `0.834470` (`GRP-D06`, shared same-OOF) | `0.802803` (`AG-D06_CF`, per-meter CF) | **`-0.031667`** | Tham chiếu cùng same-OOF: `AG-D06_SELCV = 0.801895`; `D06_CF` **không** phải nested independent CV (`REV-02`) |
| **Temporal Holdout `T1–9→T10–12`** | Chưa chạy | `1.032539` (`M0 = 0.591731`) | — | Nhãn **`DIAGNOSTIC`** (không độc lập, `DEC-011`) |
| **Kỹ nghệ, kiểm thử & lưu trữ** | 47 tệp theo dõi; `predict.py` train+infer inline | Freeze `11` model + `4` prep, chunk `1M`, `73` manifests, read-only `--validate-only`, `archive/` (`32+8` tệp) | — | Chi tiết kỹ thuật & 6 hướng cải tiến `v2.0` (gồm CatBoost GPU): xem `reports/final_report.md` §6.5 & §13 |

---

## 1. Tổng quan bài toán & kết quả chính (Verified Headline Results)

- **Dữ liệu gốc (`ashrae-energy-prediction (2)/`, 6 CSV, `2,4316 GiB` / `2.610.923.746 B`):**
  - `train.csv`: **`20.216.100` dòng** (`2016`, `0` NaN/inf/âm, `1.873.976` số `0` = `9,27%`, `max = 21.904.700,0` tại `building_id=1099, meter=2`): `M0` `12.060.910` (`1.413` tòa) | `M1` `4.182.440` (`498`) | `M2` `2.708.713` (`324`) | `M3` `1.264.037` (`145`) — `2.380` cặp `(building_id, meter)`.
  - `test.csv` & `sample_submission.csv`: **`41.697.600` dòng** (`2017–2018`, `row_id` nghiêm ngặt `0..41.697.599`, `2.380 × 17.520` giờ; đảo chiều timestamp giữa block site tại `row_id=2.260.080`, Site 0→1).
  - `building_metadata.csv`: **`1.449` dòng** (thiếu `year_built` `53,42%`, `floor_count` `75,50%`).
  - `weather_train.csv` (`139.773` dòng, khuyết `771` giờ lưới) + `weather_test.csv` (`277.243` dòng, khuyết `3.077` giờ lưới) → lưới đầy đủ `420.864` dòng (`16 × 26.304` giờ).
- **Độ đo & CV chuẩn (`PROJECT_CONTRACT.md` §3–4, `src/config.py` & `src/common.py` nguyên văn):**
  - Huấn luyện riêng từng meter trên `y_log = np.log1p(meter_reading)`; nghịch biến `np.clip(np.expm1(pred_log), 0, None)`. Giữ nguyên đơn vị gốc (kể cả `kBTU` của Site 0; chỉ quy đổi `× 0.293071` trong biểu đồ EDA có gắn nhãn).
  - **4-fold CV theo tháng** (`SEED=42`, `fold_id = (month - 1) % 4`: F0 `T1/5/9`, F1 `T2/6/10`, F2 `T3/7/11`, F3 `T4/8/12`).
  - Độ đo chính: **Masked pooled OOF RMSLE** với `eval_mask` chỉ loại `(site_id == 0) & (meter == 0) & (timestamp < "2016-05-21")` (`348.560` dòng → chấm trên `19.867.540` dòng). Validation & test **không bao giờ** bị xóa dòng.

### 1.1. Đối chiếu **Historical** (chỉ đọc) vs **Reproduced Full 20.2M CV** (`Task A & B`)

| `exp_id` | Đặc trưng / Mô tả | Historical `rmsle` | Reproduced `rmsle` | Chênh lệch | Reproduced `all_rows` | Protocol Tag |
|---|---|---:|---:|---:|---:|---|
| `A00` | Raw + `AFeatures` (14 cột) + `BasicModel` | `1.011991` | `1.011990` | `-0.000001` | `1.058077` | `reference_cv` |
| `A09` | TZ align `14h` + grid `26.304h` + interp + 4 flags + MICE (18 cột) | `1.006458` | `1.006462` | `+0.000004` | `1.052721` | `reference_cv` |
| `B00` | Dữ liệu `A09` + `BasicFeatures` (7 cột, không clean) | `1.017312` | `1.017312` | `0.000000` | `1.067771` | `reference_cv` |
| `B01` | Rule 1: Site 0 `M0 < 2016-05-21` (`1,7242%` loại) | `0.951666` | `0.951664` | `-0.000002` | `1.167403` | `reference_cv` |
| `B03a` | Rule 3: site simultaneous zeros `≤168h` M1–M3 (`2,1270%`) | `0.947184` | `0.947184` | `0.000000` | `1.164176` | `reference_cv` |
| `B05` | **`B01 + B03a`** (`433.987` dòng = **`2,1467%`** loại) | `0.947198` | **`0.947198`** | **`0.000000`** | `1.165051` | `reference_cv` |

> *Lưu ý (`DEC-014`):* **Không cộng thẳng** delta `A09` và `B05` vì `A00/A09` dùng `AFeatures` (14/18 cột) còn `B00/B05` quay về `BasicFeatures` (7 cột). `results/ablation_B_details.csv` đã được tái tạo bằng chạy thật tại Phase 01, và bản gốc lịch sử từ upstream `f86797dd` (cùng `reports/progress_B.md`) cũng được lưu trữ tại `archive/group_upstream/`.

### 1.2. Kết quả tích hợp **Full 20.2M CV** (`Task C`, `Task D`, `LOCO`, `Temporal`)

| `exp_id` | Mô tả | `rmsle` (masked) | `all_rows` | `M0` | `M1` | `M2` | `M3` | Quyết định | Protocol Tag |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `C00` | `A09 + B05 + BasicFeatures` (7 cột, `== B05`) | `0.947198` | `1.165051` | `0.584096` | `1.215302` | `1.357736` | `1.450178` | baseline | `reference_cv` |
| `C01` | `+` Metadata mở rộng, 7 cột thời tiết & 4 cờ `*_missing` (22) | `0.942642` | `1.167290` | `0.580547` | `1.212080` | `1.348323` | `1.444460` | accept | `reference_cv` |
| `C02` | `+` Lịch & mã hóa tuần hoàn `hour/dow/doy/month/how` (19) | `0.842917` | `1.081218` | `0.507635` | `1.093753` | `1.185905` | `1.344507` | accept | `reference_cv` |
| `C03` | `+` Thời tiết vật lý: RH, AT, DPD, HDD/CDD `@18.3°C`, wind (14) | `0.946239` | `1.163491` | `0.585788` | `1.214059` | `1.353250` | `1.446442` | accept | `reference_cv` |
| `C04` | `+` Rolling thời tiết trailing 24h/72h theo site (18) | `0.941733` | `1.158747` | `0.588786` | `1.200640` | `1.349558` | `1.433337` | accept | `reference_cv` |
| `C05` | `+` Lịch vận hành (không ngày lễ, `DEC-019`) (15) | `0.971426` | `1.184490` | `0.608866` | `1.232977` | `1.391118` | `1.489972` | reject | `reference_cv` |
| `C06` | `+` LOMO target stats (`block != b`, `DEC-007`) (14) | `0.981565` | `1.199379` | `0.585140` | `1.250920` | `1.418404` | `1.575434` | reject | `reference_cv` |
| **`C07 / D00`** | **Tổ hợp `[C01, C02, C03, C04]` (`52` cột) + `BasicModel`** | **`0.837973`** | `1.083598` | `0.499047` | `1.087972` | `1.190159` | `1.333137` | **accept** | `reference_cv` |
| `D01` | `LGBMModel` mặc định (outer-val early stopping) | `0.811162` | `1.061330` | `0.485590` | `1.047796` | `1.147399` | `1.305060` | accept | `selection_cv` |
| `D02` | `CatBoostModel` mặc định (CPU, native int32 cats) | `0.976574` | `1.190550` | `0.641102` | `1.285828` | `1.327316` | `1.391220` | reject | `selection_cv` |
| `D03` | `RidgeModel` thưa (sparse OHE, `B05`, không Hampel, `DEC-013`) | `1.087084` | `1.284187` | `0.635589` | `1.455417` | `1.561420` | `1.611762` | reject | `reference_cv` |
| `D04` | `LGBMModel` Optuna-tuned (19 trials `standard` → full CV) | `0.808523` | `1.061857` | `0.496349` | `1.035293` | `1.135561` | `1.296996` | accept | `selection_cv` |
| `D05` | `CatBoostModel` Optuna-tuned (12 trials `standard` → full CV) | `0.897060` | `1.125447` | `0.559908` | `1.194928` | `1.233622` | `1.325798` | reject | `selection_cv` |
| `D06_EQUAL` | Blend trung bình đều (`D01..D05`) | `0.858975` | `1.098114` | `0.524433` | `1.126672` | `1.203232` | `1.321377` | ref | `selection_cv` |
| `D06_SELCV` | Blend SLSQP trên cùng OOF *(lạc quan — `DEC-006`)* | `0.801895` | `1.055072` | `0.482251` | `1.033913` | `1.132870` | `1.290269` | ref | `selection_cv` |
| **`D06_CF`** | **Ensemble chọn cuối (`DEC-022`, `11` fits từ `19 > 0` / `18 > 1e-18`)** | **`0.802803`** | **`1.055476`** | **`0.483660`** | **`1.034224`** | **`1.133342`** | **`1.292546`** | **accept** | **`selection_cv_cross_fitted_weights`** *(chỉ CF tầng 8 — không phải nested CV)* |

- **Lưu ý `REV-02` & đính chính `DEC-P09-05`:** `D06_CF` (`0.802803`; raw unpruned `D06_CF_RAW = 0.802827`, `Δ = -0.000023201`; optimism gap vs `D06_SELCV = +0.000909`) chỉ cross-fit ở **tầng 8** (ước lượng trọng số đơn hình trên OOF `selection_cv`); **7 tầng phía trên vẫn non-nested** (xem hộp *8-Layer Non-Nested Dependency Disclosure* tại `reports/final_report.md` §3.2 & `reports/task_D.md`). Do đó `D06_CF` **KHÔNG** phải điểm kiểm thử độc lập (*independent test score*). Chuỗi mô tả cũ `"unbiased"` trong 2 tệp JSON bất biến `results/ensemble_weights{,_smoke}.json` đã được đính chính chính thức tại `DECISIONS.md` (`DEC-024`, không sửa/chạy lại JSON theo `DEC-P09-05`).
- **Trọng số simplex `DEC-022` (ngưỡng tỉa `< 0.005`, `Σw = 1.0`, `11` model hoạt động):**
  - `M0` (2): `D01: 0.6446`, `D04: 0.3554`
  - `M1` (2): `D01: 0.2402`, `D04: 0.7598`
  - `M2` (2): `D01: 0.3033`, `D04: 0.6967`
  - `M3` (5 — **đủ cả 3 họ `LGBM + CatBoost + Ridge`**): `D01: 0.2093`, `D02: 0.0090`, `D03: 0.0113`, `D04: 0.5468`, `D05: 0.2236`
- **Conditional LOCO (`results/ablation_pipeline.csv`, so với `FINAL = 0.802803`, `all_rows = 1.055476` — kiểm định độ nhạy có điều kiện, KHÔNG diễn giải nhân quả `REV-03`):**
  - `NO_A`: `0.807435` (**`+0.004631`**, `all_rows = 1.057038`) | `NO_B`: `0.816542` (**`+0.013738`**, `all_rows = 0.813198`†) | `NO_C`: `0.954249` (**`+0.151446`**, `all_rows = 1.160036`) | `NO_D`: `0.837973` (**`+0.035170`**, `all_rows = 1.083598`).
  - *Bằng chứng chẩn đoán Phase 09 (không phải thí nghiệm độc lập mới; xem đủ 7 điểm lệch giao thức tại `reports/final_report.md` §7):* `FINAL@cf_mean_w = 0.801913` (`all_rows = 1.055154`, offset `-0.000890`), `NO_C 0.954249 vs AG-C00 0.947198` (`+0.007051`, thổi phồng chuyển siêu tham số 52 → 7 cột), và `NO_D_SINGLE_DEF = AG-D01 (0.811162) − 0.802803 = +0.008359`. †`NO_B` ghi nhớ `348.560` dòng lỗi `0.0` Site 0 (`0.592150` vs `5.279875`).
- **Temporal Holdout `T1–9 → T10–12` (`results/temporal_eval.csv`, nhãn `DIAGNOSTIC` — không độc lập, `DEC-011`):**
  - Pooled 4 meters: **`1.032539`** (`M0`: **`0.591731`**, `M1`: `1.390007`, `M2`: `1.449256`, `M3`: `1.650888`; `14.639.130` train kept / `5.163.192` val).

---

## 2. Phần cứng & thiết lập môi trường (macOS Apple Silicon `arm64`)

Đã kiểm chứng trên **macOS `26.0.1` (`Darwin 25.0.0 arm64`), Apple M1 Pro `10c` (`8P + 2E`, không SMT), `16,0 GiB` unified RAM, `393,84 GiB` đĩa trống**:

1. **Cài OpenMP cho LightGBM:**
   ```bash
   /opt/homebrew/bin/brew install libomp   # Đã kiểm chứng: libomp 23.1.7
   ```
2. **Tạo môi trường ảo Python `3.12.4` cô lập (`.venv/`):** Không dùng Python hệ thống `3.14.7`.
   - Các gói chính đã khóa (`requirements.txt`: 19 gói; `requirements-lock.txt`: 88 gói):
     `numpy==1.26.4`, `pandas==2.2.3`, **`pyarrow==19.0.1`** *(pin `pyarrow>=17,<20` do `pyarrow==26.0.1` lỗi ABI NumPy 2 — `DEC-021`)*, `scipy==1.17.1`, `scikit-learn==1.5.2`, `lightgbm==4.7.0`, `catboost==1.2.10`, `optuna==5.1.0`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `joblib==1.6.0`, `pytest==9.2.0`, `psutil==7.2.2`, `pyyaml==6.0.4`, `holidays==0.110` *(không dùng mặc định — `DEC-019`)*, `python-pptx==1.0.2` *(optional)*.
   ```bash
   python3.12 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

---

## 3. Cấu trúc thư mục & chính sách bảo toàn chỉ đọc

- **Dữ liệu gốc bất biến:** 6 CSV nằm tại `ashrae-energy-prediction (2)/`; `data/raw/` chỉ chứa **6 relative symlinks** (`../../ashrae-energy-prediction (2)/<file>.csv`) để giữ nguyên văn `DATA_DIR = Path("data/raw")` (`DEC-001`).
- **Bài nộp lịch sử bất biến:** `task_A/` và `task_B/` giữ nguyên; 4 bản sao chỉ đọc (`mode 0o444`, byte-identical) đặt tại `results/historical/*_historical.{csv,md}`.

```text
<REPO_ROOT>/
├── PROJECT_CONTRACT.md         # Hợp đồng gốc v1.0 (Source of Truth, khớp upstream 6c91f1f8)
├── CONTRIBUTING.md             # Quy ước đóng góp công khai cho repo nhóm (DEC-P09-02)
├── MASTER_PLAN.md              # Lộ trình Phase 00–07, DAG, Gate Matrix G0–G11 & Addendum Phase 09–11
├── DECISIONS.md                # Nhật ký quyết định DEC-001–DEC-024 (gồm DEC-P09-01..07, DEC-P10-01)
├── PROGRESS.md                 # Bảng trạng thái G0–G11 (lịch sử), R09-01–R09-07 & Q11-01–Q11-11
├── docs/
│   └── YUHMAD-BRANCH-PROVENANCE.md  # Phả hệ nhánh yuhmad, Strategy G2, quy công & bảng 58 tệp sanitized
├── archive/
│   ├── README.md               # Mục lục lưu trữ & quy ước ID GRP0-/GRP-/AG-/SYN-
│   ├── group_upstream/         # 32 tệp upstream sai khác/độc lập nguyên bản từ 6c91f1f8 (MinhAgain)
│   └── group_upstream_taskC_v1/# 8 tệp Task C v1 nguyên bản từ 070fa41c (ManhHaHuy06)
├── requirements.txt / requirements-lock.txt / .gitignore
├── configs/                    # smoke.yaml, standard.yaml, full.yaml
├── data/{raw,processed,cache}/ # Symlinks raw + Parquet cache (5.75 GiB, ignored bởi git)
├── src/                        # config, common (nguyên văn), data, cleaning, features, models, evaluation, pipeline, utils
├── scripts/                    # prepare, task_{A,B,C,D}, evaluate, train, predict, run_all, generate_report
├── tests/                      # test_{data,cleaning,features,leakage,models,pipeline}.py + conftest.py
├── notebooks/                  # 01_eda.ipynb, 02_results_demo.ipynb (giữ output Phase 07, đường dẫn đã sanitize)
├── artifacts/{models,preprocessors,manifests}/  # 11 model + 4 preprocessor full (177.61 MiB, ignored) + 73 JSON manifests
├── results/                    # historical/ (4 tệp 0o444), ablation_{A,B,C,D,pipeline}*.csv, cv_results.csv, JSON, feature_importance.csv
├── reports/                    # task_{A..D}.md, final_report.md, presentation.{md,pptx}, defense_guide.md (39 Q&A), artifact_inventory.md, _generated_tables.md, figures/ (22 PNGs)
├── outputs/                    # submission.csv (759.23 MiB, local), submission_smoke.csv (1.80 MiB, ignored)
└── logs/                       # logs/workers/<role>/ (biên bản kiểm toán & thực thi, đã sanitize đường dẫn)
```

---

## 4. Ba profile thực thi & kiểm soát tài nguyên (M1 Pro 16 GiB RAM)

> **Không random row sampling:** Mọi subset đều chọn tòa nhà tất định và **giữ nguyên toàn bộ trục giờ 2016** để bảo toàn logic `dt != 1h` của Task B và rolling 24h/72h của Task C.

| Profile | Tòa nhà | Dòng train | Dòng test | Mục đích |
|---|---:|---:|---:|---|
| **`smoke`** | `32` (4 site) | `608.203` | `101.952` | Kiểm tra E2E nhanh (`≥5` tòa/meter để kích hoạt `B03a`) |
| **`standard`** | `297` (16 site) | `5.475.543` | — | Sàng lọc & tuning Optuna SQLite (`19` LGBM + `12` CB trials) |
| **`full`** | `1.449` (16 site) | `20.216.100` | `41.697.600` | CV xác nhận cuối, full-2016 train, chunked prediction `1M`/chunk |

- **Cơ chế bảo vệ RAM/CPU (`src/utils.py`):** Khóa độc quyền `HeavyJobLock` (`logs/.heavy_job.lock`, tối đa **1 `HEAVY` job**), giới hạn **`6` threads mặc định** (`8` max exclusive, `2` cho `LIGHT`), không nested parallelism, ngưỡng mềm **`6,5 GiB`** / cứng **`9,5 GiB`** RSS.
- **Số đo thực tế:** Peak RSS lớn nhất toàn dự án là **`6,24 GiB`** (`6.2427 GiB` tại `D03` Ridge; full train `5.3623 GiB`; full predict `2.6407 GiB` — luôn dưới ngưỡng mềm `6,5 GiB`!). Dung lượng `data/cache/`: **`5,75 GiB`** (`5.7467 GiB` `<= 25,0 GiB`).

---

## 5. Lệnh CLI thực thi (Phân tách trung thực **Verified** vs **Unrun**)

### 5.1. Lệnh **ĐÃ kiểm chứng** (`exit 0`)

Các lệnh từng pha sau đây **đã thực sự chạy thành công (`exit 0`)** trên `.venv` trong quá trình thực thi:

```bash
# 0. Kiểm tra môi trường & symlinks (W0-ENV)
.venv/bin/pip check
ls -lh data/raw/

# 1. Chuẩn bị Parquet cache theo meter (W1)
.venv/bin/python -m scripts.prepare --profile smoke
.venv/bin/python -m scripts.prepare --profile standard
.venv/bin/python -m scripts.prepare --profile full

# 2. Tái lập Task A & Task B trên đủ 20.2M dòng (G1 PASS)
.venv/bin/python -m scripts.task_A --profile full --exps A00,A09 --resume
.venv/bin/python -m scripts.task_B --profile full --exps B00,B01,B03a,B05 --resume

# 3. Ablation Task C C00–C07 full 20.2M dòng (G2 PASS; G3 Leakage PASS)
.venv/bin/python -m scripts.task_C --profile full --exps all --resume

# 4. Task D: 3 họ model, tuning Optuna (standard) & xác nhận full 20.2M (G4/G5 PASS)
.venv/bin/python -m scripts.task_D --profile full --exps D00,D01,D02,D03 --resume
.venv/bin/python -m scripts.task_D --profile standard --exps D04,D05 --resume
.venv/bin/python -m scripts.task_D --profile full --exps D04,D05 --eval-params results/best_params_standard.json --resume

# 5. Ensemble DEC-022 (D06, thr=0.005), Conditional LOCO, Temporal T1–9->T10–12 & Error Analysis (G5/G6 PASS)
#    (Mặc định CLI trong code giữ 0.0 để tương thích ngược — truyền tường minh 0.005 theo DEC-P09-06)
python -m scripts.evaluate --profile full --weight-prune-threshold 0.005

# 6. Huấn luyện full 2016 (11 models, 23.25m) & dự đoán chunked 41.7M dòng (26.31m)
.venv/bin/python -m scripts.train --profile full
.venv/bin/python -m scripts.predict --profile full

# 7. Smoke E2E cô lập & dry-run orchestrator
.venv/bin/python -m scripts.run_all --profile smoke --skip-report --dry-run
.venv/bin/python -m scripts.run_all --profile smoke --from-step train --to-step predict --resume

# 8. Sinh biểu đồ, bảng đồng bộ & kiểm tra nhất quán số liệu ([CHECK:PASS] blocks=18 cells=839 pngs=22 errors=0)
OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -m scripts.generate_report --profile full --threads 2
OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -m scripts.generate_report --profile full --check-consistency --threads 2

# 9. Thực thi 2 notebook headless (đã chạy Phase 07: 0 errors; Phase 10–11 KHÔNG chạy lại, chỉ sanitize chuỗi đường dẫn hiển thị theo DEC-P09-01)
OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
OMP_NUM_THREADS=1 MPLBACKEND=Agg .venv/bin/python -m jupyter nbconvert --to notebook --execute --inplace notebooks/02_results_demo.ipynb

# 10. Bộ pytest tự động (Phase 11 Q11-06 PASS: 130 passed, 0 failed, 0 skipped trong 20.50s pytest / 21.40s wall; historical Phase 06 G9 baseline: 118 passed trong 18.41s)
OMP_NUM_THREADS=2 MPLBACKEND=Agg .venv/bin/python -m pytest -q

# 11. Kiểm định submission chỉ đọc (REV-04 đã vá trên nhánh yuhmad; không chạm submission_<profile>.json)
.venv/bin/python -m scripts.predict --profile full --validate-only
#     Hoặc ghi báo cáo riêng ra đường dẫn mới (từ chối symlink, tệp đã tồn tại và alias manifest):
.venv/bin/python -m scripts.predict --profile full --validate-only --write-validation-report /path/to/new_validation_report.json
```

> **Kiểm định read-only (`REV-04` — ĐÃ SỬA trên nhánh `yuhmad`):** Cờ `scripts/predict.py --validate-only` nay **chỉ đọc nghiêm ngặt theo mặc định** (không tạo/ghi đè `artifacts/manifests/submission_<profile>.json` và không tạo `logs/.heavy_job.lock` trừ khi truyền `--lock`). Cờ tùy chọn `--write-validation-report <new_path>` cho phép xuất báo cáo JSON riêng và từ chối mọi symlink, tệp đã tồn tại, hoặc đường dẫn trùng/alias với manifest chuẩn và tệp đầu vào.

### 5.2. Sai khác CLI so với `PROJECT_CONTRACT.md` gốc (`DEC-P09-04`, `DEC-P09-06`)

| Thành phần | `PROJECT_CONTRACT.md` gốc | Nhánh `yuhmad` | Lý do & tham chiếu |
|---|---|---|---|
| `scripts/predict.py --profile` | Lệnh không tham số `python -m scripts.predict` | **`--profile {smoke,standard,full}` bắt buộc (`required=True`)** | Tránh vô tình kích hoạt suy luận `41,7M` dòng (`DEC-P09-04` Option A) |
| Tách `train` & `predict` | Gộp train full + predict trong `scripts/predict.py` | Tách `scripts/train.py` (đóng băng artifact) & `scripts/predict.py` (nạp mặc định; có `--train-if-missing` theo hợp đồng) | Tái sử dụng model đóng băng, tách kiểm định `G7` và `G8` (`DEC-009`) |
| Đường dẫn xuất submission | `submission.csv` | Mặc định `outputs/submission.csv` (đổi qua `--output`) | Gọn thư mục gốc, khớp `.gitignore` (`DEC-002`) |
| Chế độ kiểm định submission | Không quy định chi tiết cờ | `--validate-only` (chỉ đọc mặc định) + `--write-validation-report <new_path>` | Khép `REV-04`, bảo vệ `submission_<profile>.json` |
| `scripts/evaluate.py --weight-prune-threshold` | Không quy định ngưỡng làm thưa | Mặc định CLI giữ **`0.0`**; truyền tường minh **`--weight-prune-threshold 0.005`** để tái lập `DEC-022` | Bảo toàn tương thích ngược + tái lập chính xác `D06_CF = 0.802803` (`DEC-P09-06` Option A) |

### 5.3. Ghi chú trung thực về lệnh orchestrator **CHƯA chạy đơn lẻ**

- Toàn bộ pipeline **`--profile full`** được chạy **từng pha độc lập** (`prepare` → `task_A` → `task_B` → `task_C` → `task_D` → `evaluate` → `train` → `predict` → `generate_report`) để có cổng QA độc lập (`G0–G8`) giữa các pha.
- Hai lệnh gộp đơn lẻ sau **KHÔNG** được chạy từ đầu đến cuối trong một lần gọi duy nhất (không tuyên bố đã chạy nguyên khối):
  - `.venv/bin/python -m scripts.run_all --profile full --resume` *(CHƯA chạy monolithic)*
  - `.venv/bin/python -m scripts.run_all --profile standard --resume` *(CHƯA chạy monolithic)*
- Với `smoke`, `scripts.run_all --profile smoke` đã chạy xác minh **`--dry-run`** và **`--from-step train --to-step predict --resume`** (`PASS`, kiểm chứng resume hit `0.0s`).

---

## 6. Danh mục sản phẩm & đầu ra (Deliverables)

| Nhóm | Đường dẫn | Ghi chú / Kích thước / Trạng thái |
|---|---|---|
| **Báo cáo Task A–D** | `reports/task_A.md`, `reports/task_B.md`, `reports/task_C.md`, `reports/task_D.md` | Tiếng Việt, đối chiếu tự động 0 sai số với CSV |
| **Báo cáo tổng hợp** | `reports/final_report.md` | `14` mục tiếng Việt, `11` hình nhúng *(Phase 07 `G10 PASS`; đã cập nhật `REV-02`–`REV-06`, Phase 11 `Q11-07 PASS`)* |
| **Slide & Bảo vệ** | `reports/presentation.md`, `reports/presentation.pptx`, `reports/defense_guide.md` (`39` Q&A) | `presentation.pptx`: **`18` slide (`16:9`), `2,00 MiB`** (`11` hình nhúng, `14` bảng native, `18` speaker notes); `defense_guide.md` (**`39` Q&A** `Q1–Q39`) *(Phase 11 `Q11-07 PASS`)* |
| **Danh mục artifact & phả hệ** | `reports/artifact_inventory.md`, `docs/YUHMAD-BRANCH-PROVENANCE.md` | SHA-256 đầy đủ cho artifact cục bộ, sản phẩm đóng gói (đã làm mới §7), và phân biệt `58` tệp sanitized vs bản offline gốc |
| **Lưu trữ upstream** | `archive/README.md`, `archive/group_upstream/` (`32`), `archive/group_upstream_taskC_v1/` (`8`) | Nguyên bản verbatim từ `6c91f1f8` (`MinhAgain`) & `070fa41c` (`ManhHaHuy06`), phục hồi `ablation_B_details.csv` & `progress_B.md` |
| **Bảng & Hình** | `reports/_generated_tables.md`, `reports/figures/*.png` | **`22` PNG** (`11` sinh mới + `11` lịch sử, hợp lệ IHDR); `839` ô bảng khớp `0` lỗi |
| **Notebooks** | `notebooks/01_eda.ipynb`, `notebooks/02_results_demo.ipynb` | Giữ nguyên output đã execute sạch ở Phase 07 (`5,75s` & `4,24s`, `0` lỗi; Phase 10–11 chỉ sanitize đường dẫn hiển thị theo `DEC-P09-01`, không chạy lại) |
| **Biên bản QA G0–G11 & Q11** | `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md`, `w7_g10_g11_signoff.md`, `p11_final_qualification.md` | Mốc nền offline Phase 00–07: **`G0–G11 PASS` (`12/12`)** (historical `G9`: `118/118` pytest `18,41s`); Phase 11 nhánh `yuhmad`: **`Q11-01–Q11-11 PASS` (`11/11`)** (`130/130` pytest `20,50s`, `41,7M` streaming `112,00s`, `DEF-Q11-01` đã đóng) |
| **Model full 2016** | `artifacts/models/full/m{0..3}/*.artifact` + `artifacts/preprocessors/full/m{0..3}/feature_builder.joblib` | **`G7 PASS`** — `11` model + `4` preprocessor = **`177,61 MiB`** (`186.237.146 B`; `177,64 MiB` gồm JSON meta), **`15/15` SHA-256 khớp**, reload diff `0.0` *(local, ignored)* |
| **Feature importance** | `results/feature_importance.csv` (`208×8`), `results/feature_importance_components.csv` (`520×10`) | Chuẩn hóa `100%/meter` theo trọng số `DEC-022` trên `10` GBDT |
| **Submission full** | `outputs/submission.csv` *(local, ignored)* | **`G8 PASS`** — **`41.697.600` dòng**, **`796.110.351 B` (`759,23 MiB`)**, SHA-256 `8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b`, **`NOT SUBMITTED`** |
| **Review ZIP (offline v1.0.0)** | `ASHRAE-GEPIII-v1.0.0-Review.zip` *(local, ignored — `G11 PASS` lịch sử)* | Bản đóng gói offline Phase 07 (`240` tệp, `10,728,494 B` / `10,23 MiB`, SHA-256 `decbe95ac58f...7e4cf`); loại trừ raw CSV, `.venv`, `data/cache/`, model binaries lớn, `outputs/submission*.csv`, `.git`, secrets (liệt kê tại `reports/artifact_inventory.md`) |

---

## 7. Lưu ý `FeatureBuilder()` mặc định vs `results/selected_features.json` (`DEC-023`)

Để bảo toàn nguyên vẹn dấu vân tay kiểm toán `src/*.py` (**`pipeline_code_fingerprint = 44e442cf9b7fa0d07304309dab7e346e5ae7206c7d7cf6415e97b2970bf8a7a7`**, mốc offline commit `a1c1aac` ngoài phả hệ Strategy G2, bao gồm `src/features.py` đã ký **`G3 PASS`**), tham số mặc định trong constructor `FeatureBuilder()` **không bị sửa** (`use_operating_schedule=True`, `use_target_stats=True`). Toàn bộ script tích hợp (`src/pipeline.py`, `scripts/{task_D,evaluate,train,predict}.py`) **tự động** nạp cấu hình `C07` **52 đặc trưng** từ `results/selected_features.json`. Khi gọi `FeatureBuilder` trực tiếp từ Python để tái lập `C07`:

```python
import json
from src.features import FeatureBuilder

cfg_c07 = json.loads(open("results/selected_features.json", encoding="utf-8").read())
fb = FeatureBuilder(**cfg_c07["feature_builder_kwargs"])  # 52 cols: [C01, C02, C03, C04]
```

---

## 8. Hạn chế trung thực & thông báo Kaggle

1. **Non-nested CV & thiên lệch chọn lọc (`DEC-006`, `REV-02`):** `D06_CF` (`0.802803`) chỉ cross-fit ở **tầng 8** (trọng số đơn hình, khử `D06_CF − D06_SELCV = +0.000909`); **7 tầng phía trên vẫn non-nested** (tiền xử lý `A00–A09` + nội suy transductive, luật `B05`, chọn `52` cột `C07`, Optuna trên `standard` cùng 4 fold tháng, outer-val ES chưa che `eval_mask`, cắt tỉa hậu kiểm `DEC-022` `thr = 0.005`, cổng chọn `cf_rmsle < best_single_rmsle`; kiểm tra inner-split ES được đánh dấu **`DEFERRED`**). Không coi `D06_CF` là điểm kiểm thử độc lập.
2. **Conditional LOCO không mang nghĩa nhân quả (`REV-03`):** Bảng `results/ablation_pipeline.csv` phản ánh độ nhạy có điều kiện dưới `7` sai khác giao thức giữa `FINAL` và `NO_A/B/C/D` (gồm offset trọng số `FINAL@cf_mean_w = 0.801913` và chuyển siêu tham số 52→7 cột ở `NO_C = 0.954249` vs `AG-C00 = 0.947198`).
3. **Rủi ro nội suy `month`/`dayofyear` & holdout thời gian (`DEC-011`):** Giữ `month`/`dayofyear` nguyên giúp `AG-C07` đạt `0.837973` (vs upstream `GRP-C08` `sin_doy/cos_doy` `0.873318`), nhưng trộn lẫn ngưỡng mùa/học kỳ thật với nội suy sắc hơn giữa các tháng kề trong CV modulo-4. Holdout `T1–9 → T10–12` (`1.032539`, `M0 = 0.591731`) mang nhãn **`DIAGNOSTIC`** (không độc lập).
4. **Giới hạn phần cứng CPU vs GPU (`CatBoost`):** Trên CPU M1 Pro, `AG-D05` CatBoost (`0.897060`) bị giới hạn `500–800` cây và kém `GRP-D05` CatBoost GPU RTX 4060 của upstream (`0.864304`); kết hợp CatBoost GPU trên `AG-C07` được đưa vào hàng đợi `v2.0` (không chạy dưới Option A).
5. **Giả định thời tiết transductive (`DEC-017`):** `prepare_weather` nội suy hai chiều trên toàn trục `2016–2018` (bắc cầu biên `2016-12-31 ↔ 2017-01-01`, rõ nhất tại Site 5, và forward-fill `85` site-hour cuối `2018-12-31`). Hợp lệ cho bài toán Kaggle, nhưng **không** phải dự báo causal thời gian thực. Mọi rolling 24h/72h mới của Task C đều **trailing (`center=False`)**.
6. **Mưa mã hóa `NaN` (`DEC-020`) & không dùng ngày lễ chưa kiểm chứng (`DEC-019`):** Sites `7, 11` (`90,4%` NaN) và Site `15` (`77,7%` NaN) không có dòng `precip_depth_1_hr == 0.0` (giờ khô là `NaN`), nên nội suy tuyến tính nối giá trị dương qua khoảng khô; cả 4 cờ `*_missing` được giữ trong `C07`. CSV Kaggle không có nhãn quốc gia/tỉnh/thành phố nên bỏ ngày lễ khỏi `C05` mặc định (và `C05` lịch vận hành bị reject).
7. **Cắt biên tháng của `Rule 3 (B03a)` & ngoại lai dài hạn (`DEC-013`):** Ngắt chuỗi tại `dt != 1h` (để chống leakage CV) về lý thuyết có thể cắt ngắn đợt tắt HVAC mùa vụ giáp tháng validation (đối soát 2016 thực tế `Δ = 0` dòng). Ngoại lai nhiều tháng như `building_id=1099` (`M2`, train `max = 21.904.700`) không bị `B05` loại và không áp dụng cắt trần tùy tiện trên test (`M2` test `max = 34.958.225,49`).
8. **Trạng thái sửa `REV-04`:** Cờ `scripts/predict.py --validate-only` đã được sửa sang **chỉ đọc nghiêm ngặt** mặc định trên nhánh `yuhmad` (kèm `--write-validation-report <new_path>`).
9. **Nộp Kaggle (`DEC-010`):** **`NOT SUBMITTED`**. Không có điểm Public/Private Leaderboard nào được tuyên bố. Nếu Product Owner muốn nộp thủ công: kiểm tra `shasum -a 256 outputs/submission.csv` khớp `8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b` rồi upload lên trang `ashrae-energy-prediction` (late submission).

---

## 9. Quy công đóng góp & thông tin nhóm (`DEC-P09-07`)

- **Thành viên (họ tên / MSSV / vai trò chi tiết):** `[Chưa điền / Theo danh sách nhóm]`
- **Giảng viên hướng dẫn / Học kỳ:** `[Chưa điền / Theo danh sách lớp]`
- **Danh tính đóng góp đã xác minh qua lịch sử Git:** `MinhAgain` (upstream `f86797dd`, `db58a5be`, `6c91f1f8`), `ManhHaHuy06` (upstream Task C v1 `070fa41c`), `yuhmad` (đề xuất nhánh tích hợp `yuhmad`). Xem chi tiết tại `docs/YUHMAD-BRANCH-PROVENANCE.md` và `CONTRIBUTING.md`.
