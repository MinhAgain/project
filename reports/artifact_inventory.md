# Danh mục Artifact & Kiểm kê Đóng gói (`ASHRAE-GEPIII-v1.0.0-Review.zip`)

> **Phiên bản hệ thống:** `v1.0.0` · **Ngày kiểm kê:** `2026-12-09` · **Mốc commit QA `G7–G9`:** `5bdfd0ac8a1b408094bd63e61377a96dbabea7ca` (`#76`)
> **Mục đích (`G11`):** Ghi nhận đầy đủ đường dẫn, kích thước chính xác (bytes / MiB / GiB) và mã băm **`SHA-256`** đã xác minh cho **toàn bộ artifact dung lượng lớn được loại trừ** khỏi gói review `ASHRAE-GEPIII-v1.0.0-Review.zip` (nhằm giữ gói gọn nhẹ, không phát tán lại dữ liệu Kaggle gốc), đồng thời liệt kê checksum các sản phẩm học thuật & QA chính **được đóng gói**.
> **Trạng thái nộp Kaggle:** **`NOT SUBMITTED`** (`DEC-010`) · **Trạng thái cổng QA:** `G0–G9: PASS` (`#76`), **`G10–G11: PENDING QA SIGN-OFF`**.
> **Nguồn dữ liệu băm (chỉ đọc, không tải lại tệp đa-GB):** SHA-256 của tệp lớn được trích trực tiếp từ manifest đã kiểm toán (`logs/workers/data-eng/wave0_data_env_audit.json`, `artifacts/manifests/train_full.json`, `artifacts/manifests/submission_full.json`, `artifacts/manifests/submission_smoke.json`) và đối chiếu khớp **100% `stat().st_size`** trên đĩa. Các tệp nhỏ được đóng gói (`reports/*`, `notebooks/*`, biên bản QA, 8 JSON meta) được tính SHA-256 trực tiếp sau khi đồng bộ `G7–G9`.

---

## Tổng hợp nhanh các nhóm Artifact loại trừ khỏi Review ZIP

| Nhóm loại trừ | Đường dẫn | Số tệp | Kích thước (Bytes) | MiB | GiB | `.gitignore` | Lý do loại trừ |
|---|---|---:|---:|---:|---:|---|---|
| Dữ liệu Kaggle gốc *(chỉ đọc)* | `ashrae-energy-prediction (2)/` | `6` | `2,610,923,746` | `2,489.97` | `2.4316` | Ignored | Dữ liệu thô bên thứ ba (tải trực tiếp từ Kaggle) |
| Symlink dữ liệu gốc | `data/raw/*.csv` | `6` *(symlink)* | `0` *(trỏ tới trên)* | `0.00` | `0.0000` | Ignored | Tránh đóng gói liên kết gãy / nhân bản 2.43 GiB |
| Tệp dự đoán nộp bài | `outputs/` (`full` + `smoke`) | `2` | `797,997,567` | `761.03` | `0.7432` | Ignored | `submission.csv` 759.23 MiB (`NOT SUBMITTED`); tái tạo qua `scripts/predict.py` |
| Model + Preprocessor `full` (`G7`) | `artifacts/{models,preprocessors}/full/` | `23` *(15 bin + 8 JSON)* | `186,271,520` | `177.64` | `0.1735` | Ignored | Nhị phân lớn (`177.61 MiB` bin + `0.03 MiB` meta); tái tạo qua `scripts/train.py` |
| Model + Preprocessor `smoke` | `artifacts/{models,preprocessors}/smoke/` | `28` | `1,558,768` | `1.49` | `0.0015` | Ignored | Artifact chạy thử nhanh (`32` tòa); tái tạo trong vài giây |
| Cache Parquet / OOF / Checkpoints | `data/cache/` (`<= 25.0 GiB` limit) | `1,591` | `6,170,501,119` | `5,884.65` | `5.7467` | Ignored | Tệp trung gian cục bộ (`full/smoke/standard`) |
| Môi trường ảo Python | `.venv/` (`Python 3.12.4 arm64`) | `23,564` | `671,102,171` | `640.01` | `0.6250` | Ignored | Phụ thuộc OS/arch; cài lại qua `requirements-lock.txt` |
| Kho Git nội bộ | `.git/` | `344` | `8,434,170` | `8.04` | `0.0079` | N/A | Lịch sử VCS cục bộ |
| Thư mục tạm CatBoost | `catboost_info/` | `4` | `1,928` | `0.00` | `0.0000` | Ignored | Log huấn luyện tạm của CatBoost |
| Cache kiểm thử Pytest | `.pytest_cache/` | `4` | `10,618` | `0.01` | `0.0000` | Ignored | Cache chạy `pytest` cục bộ |
| Bytecode Python | `**/__pycache__/` *(ngoài `.venv`)* | `41` | `1,830,776` | `1.75` | `0.0017` | Ignored | Bytecode biên dịch tạm (gồm `task_{A,B}/src/__pycache__/`) |
| **Tổng loại trừ cục bộ** *(không đếm trùng symlink)* | — | **`25,607`** | **`10,448,632,383`** | **`9,964.59`** | **`9.7310`** | — | **Giữ nguyên cục bộ, không đưa vào ZIP** |

*Ghi chú gói nén & bản gốc lịch sử:* Tệp `ASHRAE-GEPIII-v1.0.0-Review.zip` nằm trong `.gitignore` (tránh nén đệ quy). Các thư mục bài nộp lịch sử gốc `task_A/` (`10` tệp, `904,516` B / `0.86` MiB) và `task_B/` (`13` tệp, `4,202,197` B / `4.01` MiB) là **chỉ đọc (read-only)**; 4 tệp lịch sử chuẩn (`ablation_{A,B}_historical.csv`, `task_{A,B}_historical.md`, quyền `0o444`) nằm trong `results/historical/` và 11 biểu đồ gốc khớp từng byte nằm trong `reports/figures/`.

---

## 1. Dữ liệu Kaggle thô (`ashrae-energy-prediction (2)/`, chỉ đọc) & Symlink `data/raw/`

Nguồn SHA-256: `logs/workers/data-eng/wave0_data_env_audit.json` (đã xác minh `stat().st_size` khớp **6/6** tệp trên đĩa).

| # | Đường dẫn | Số dòng dữ liệu | Bytes | MiB | GiB | SHA-256 (64 hex) |
|---:|---|---:|---:|---:|---:|---|
| 1 | `ashrae-energy-prediction (2)/building_metadata.csv` | `1,449` | `45,527` | `0.04` | `0.0000` | `357bf585047359e9dfbaef2935453429f8ec19e5e80c08a8eb066789f28c4070` |
| 2 | `ashrae-energy-prediction (2)/weather_train.csv` | `139,773` | `7,450,075` | `7.10` | `0.0069` | `81022191f16dacc21494c15dac7975611cb39922fc7332e419a857cbb00cc125` |
| 3 | `ashrae-energy-prediction (2)/weather_test.csv` | `277,243` | `14,787,908` | `14.10` | `0.0138` | `ba8021675ca99796e4bf9087793b955c84822a0cef24a15d7ecc7dc63dcd1423` |
| 4 | `ashrae-energy-prediction (2)/train.csv` | `20,216,100` | `678,616,640` | `647.18` | `0.6320` | `2d75e0c4cfa93818647cf5272ef8d48f9cf8e9d3479dde357faae381d1abbcb3` |
| 5 | `ashrae-energy-prediction (2)/test.csv` | `41,697,600` | `1,462,461,085` | `1,394.71` | `1.3620` | `3b3d9ce771a2266500e085717d9959bd37674fb3573397955953523d06d6aa2b` |
| 6 | `ashrae-energy-prediction (2)/sample_submission.csv` | `41,697,600` | `447,562,511` | `426.83` | `0.4168` | `3f3eb7738f5649203e603fa4c6bad89c7c560e360ede3c94d5c726d813009f28` |
| — | **Tổng `ashrae-energy-prediction (2)/` (`6` CSV)** | — | **`2,610,923,746`** | **`2,489.97`** | **`2.4316`** | — |

### Liên kết mềm (Symlinks) trong `data/raw/` (`6/6` hợp lệ)

| Symlink | Đích tương đối (`os.readlink`) | Trạng thái | Kích thước đích (Bytes) |
|---|---|---|---:|
| `data/raw/building_metadata.csv` | `../../ashrae-energy-prediction (2)/building_metadata.csv` | `VALID` | `45,527` |
| `data/raw/weather_train.csv` | `../../ashrae-energy-prediction (2)/weather_train.csv` | `VALID` | `7,450,075` |
| `data/raw/weather_test.csv` | `../../ashrae-energy-prediction (2)/weather_test.csv` | `VALID` | `14,787,908` |
| `data/raw/train.csv` | `../../ashrae-energy-prediction (2)/train.csv` | `VALID` | `678,616,640` |
| `data/raw/test.csv` | `../../ashrae-energy-prediction (2)/test.csv` | `VALID` | `1,462,461,085` |
| `data/raw/sample_submission.csv` | `../../ashrae-energy-prediction (2)/sample_submission.csv` | `VALID` | `447,562,511` |

---

## 2. Tệp dự đoán nộp bài (`outputs/`, **LOẠI TRỪ**)

Nguồn SHA-256: `artifacts/manifests/submission_full.json` & `artifacts/manifests/submission_smoke.json`; `outputs/submission.csv` đã được `qa-verifier` xác minh độc lập `shasum -a 256` + `validate_submission_streaming` (`104.75s`, peak `1.6042 GiB`, đối chiếu cả `test.csv` & `sample_submission.csv`, **`G8: PASS`**, `#76`).

| Profile | Đường dẫn | Số dòng *(+1 header)* | Bytes | MiB | GiB | Kaggle Status | SHA-256 (64 hex) |
|---|---|---:|---:|---:|---:|---|---|
| `full` | `outputs/submission.csv` | `41,697,600` | `796,110,351` | `759.23` | `0.7414` | **`NOT SUBMITTED`** | `8e3f5ae3bffaf05311157d62a0d771b22390ca80ddefad20a96033800d717a6b` |
| `smoke` | `outputs/submission_smoke.csv` | `101,952` | `1,887,216` | `1.80` | `0.0018` | **`NOT SUBMITTED`** | `872bb5c0f4d67ae41966f09dbdda43c6e2a460828d262329e0778ea0d4bc4fa2` |
| — | **Tổng `outputs/` (`2` tệp)** | — | **`797,997,567`** | **`761.03`** | **`0.7432`** | **`NOT SUBMITTED`** | — |

*Lưu ý kiểm định chỉ đọc (`LOW`, `#76`):* Lệnh `python -m scripts.predict --profile full --validate-only` hiện ghi đè `artifacts/manifests/submission_full.json` với `params.prediction = null` (`scripts/predict.py:240-277`). Để kiểm định lại mà không ghi đè manifest, hãy gọi trực tiếp `src.pipeline.validate_submission_streaming` (xem Mục 8).

---

## 3. Mô hình & Preprocessor Full-2016 (`artifacts/{models,preprocessors}/full/m{0..3}/`, `G7: PASS`)

Nguồn SHA-256: `artifacts/manifests/train_full.json` (khớp **`15/15`** với `meter_meta.json`, `results/feature_importance.json` và kiểm toán độc lập `#76`: `repeat_diff = 0.0`, `4/4` `FeatureBuilder` đóng băng `is_frozen_ = True`, `mode='train_oof'` ném `ValueError`). Quy tắc số vòng: `round(mean_cv_best_iter × 1.15)` (`DEC-009`), `early_stopping_rounds = None`.

### 3.1 Toàn bộ `15` tệp nhị phân (`11` `.artifact` + `4` `feature_builder.joblib`)

| # | Meter | Loại | Đường dẫn | Họ / Thành phần | Trọng số `DEC-022` | Vòng cố định | Bytes | MiB | SHA-256 (64 hex) |
|---:|---|---|---|---|---:|---:|---:|---:|---|
| 1 | `M0` | `prep` | `artifacts/preprocessors/full/m0/feature_builder.joblib` | frozen `FeatureBuilder` | — | — | `11,166` | `0.01` | `2bb687d4c6c3880d992a5fe4916c1b835ece6d7330c31fbb07ab0543350b6eb1` |
| 2 | `M0` | `model` | `artifacts/models/full/m0/D01.artifact` | `lgbm` (D01) | `0.644605` | `1142` | `9,517,879` | `9.08` | `e7d5e844e1676db8154bd69502780f357991579d64ba0ca1997de7aeb7b73a50` |
| 3 | `M0` | `model` | `artifacts/models/full/m0/D04.artifact` | `lgbm` (D04) | `0.355395` | `388` | `9,996,188` | `9.53` | `f797310431cfc6f643e4a94d87b3d04858c27d93c03f45cc0ab24119fbbb360e` |
| 4 | `M1` | `prep` | `artifacts/preprocessors/full/m1/feature_builder.joblib` | frozen `FeatureBuilder` | — | — | `10,958` | `0.01` | `c97200238de88e726dc294ca982b9e5f546908d3dbce0396cd47a17fbafba34d` |
| 5 | `M1` | `model` | `artifacts/models/full/m1/D01.artifact` | `lgbm` (D01) | `0.240173` | `1906` | `14,133,294` | `13.48` | `a37b6ebf673aec136a63c5ee016f614e345f1ce886f4bebf296d33a3de438741` |
| 6 | `M1` | `model` | `artifacts/models/full/m1/D04.artifact` | `lgbm` (D04) | `0.759827` | `3047` | `56,305,230` | `53.70` | `bf4aead871363263fe24afd501631e3028160531c87b7e3ab0bf70428ee530a3` |
| 7 | `M2` | `prep` | `artifacts/preprocessors/full/m2/feature_builder.joblib` | frozen `FeatureBuilder` | — | — | `11,150` | `0.01` | `838f53cd822a07cecdb0f72c948d19bd8a42ed51508e02f93a643f06bcfc42ee` |
| 8 | `M2` | `model` | `artifacts/models/full/m2/D01.artifact` | `lgbm` (D01) | `0.303277` | `1894` | `13,682,455` | `13.05` | `be2fcccb5835a9fa885c6fe01389fa6988d58b0e320e42dbe72f9eec616c3f92` |
| 9 | `M2` | `model` | `artifacts/models/full/m2/D04.artifact` | `lgbm` (D04) | `0.696723` | `2340` | `50,815,963` | `48.46` | `6993b4d753a97d77bc1a7c154bfbd188112d38c3d711bd3c81692c19b411836f` |
| 10 | `M3` | `prep` | `artifacts/preprocessors/full/m3/feature_builder.joblib` | frozen `FeatureBuilder` | — | — | `10,478` | `0.01` | `8a0c696f4128726217c75cc3f9a0ab224418f4bf3036708c2f7b8d251a5646b7` |
| 11 | `M3` | `model` | `artifacts/models/full/m3/D01.artifact` | `lgbm` (D01) | `0.209345` | `1243` | `8,769,148` | `8.36` | `536eb51a81b579f3c0426d21f8ca3c003ea7ce50f789d3f5a6854a5136675361` |
| 12 | `M3` | `model` | `artifacts/models/full/m3/D02.artifact` | `catboost` (D02) | `0.008976` | `457` | `536,935` | `0.51` | `90b815054a4405aabfdf429bbb65ce4e4a3be906b686031939475f8ba318d324` |
| 13 | `M3` | `model` | `artifacts/models/full/m3/D03.artifact` | `ridge` (D03) | `0.011293` | `None` | `5,054` | `0.00` | `20ed5e084c793ca7ced896d1b7d3aab09e5ba3dfdc004eb891221a199bb61203` |
| 14 | `M3` | `model` | `artifacts/models/full/m3/D04.artifact` | `lgbm` (D04) | `0.546799` | `576` | `15,402,698` | `14.69` | `52bd933b7ad8b31306e2e3d565c5dfaf82f752082059481b276644727f9a69f7` |
| 15 | `M3` | `model` | `artifacts/models/full/m3/D05.artifact` | `catboost` (D05) | `0.223587` | `752` | `7,028,550` | `6.70` | `9e434a4bfeaa54515aa468ca453de50f61478c8ccc27fdad2f2fc30faa3ec3d8` |
| — | — | `model` | **Tổng `11` tệp `.artifact`** | — | — | — | **`186,193,394`** | **`177.57`** | — |
| — | — | `prep` | **Tổng `4` tệp `feature_builder.joblib`** | — | — | — | **`43,752`** | **`0.04`** | — |
| — | — | **All bin** | **Tổng `15` tệp nhị phân** | — | — | — | **`186,237,146`** | **`177.61`** | *(`0.1734` GiB)* |

### 3.2 `8` tệp JSON metadata đi kèm trong `full/m{0..3}/`

| Meter | Đường dẫn | Bytes | SHA-256 (64 hex) |
|---|---|---:|---|
| `M0` | `artifacts/models/full/m0/meter_meta.json` | `4,224` | `4cbf538926feaabb43395ce757d653da7b2bafd03ccfc1fd09ad4b612dc466d2` |
| `M0` | `artifacts/preprocessors/full/m0/feature_schema.json` | `3,528` | `e3467c61549fcb41df7bd6c0b4589af19b2a34a8c6b8b1e78a90d8858c10bcb3` |
| `M1` | `artifacts/models/full/m1/meter_meta.json` | `4,219` | `036dca070b012d6e7ff6a6ba641f6de3cbf59f1c1b009fe94c756ff3ea967d32` |
| `M1` | `artifacts/preprocessors/full/m1/feature_schema.json` | `3,528` | `41f0611f8cda45f8fe6f1163dd91671856eed3e6a0b5ac0905c0999e3c878acb` |
| `M2` | `artifacts/models/full/m2/meter_meta.json` | `4,233` | `c360efe54fe434dd1644c92f6524c68172e899afd23a476ee42b8d28a618fcc3` |
| `M2` | `artifacts/preprocessors/full/m2/feature_schema.json` | `3,528` | `d75e7a6af75359aee85045fd4f06bd384f99fe9d965ff13e6bdebf890d7832a8` |
| `M3` | `artifacts/models/full/m3/meter_meta.json` | `7,586` | `0bb03c3a52602fdd98e1e38a303b8a2f059b59a4b30b3c73c0e773776685d0a7` |
| `M3` | `artifacts/preprocessors/full/m3/feature_schema.json` | `3,528` | `3845f4630d41b9615cab5d0cbad94c4c6c86bf00ac2b459515225e4e724a8419` |
| — | **Tổng `8` JSON metadata** | **`34,374`** | *(`0.03` MiB)* |
| — | **Tổng cộng `artifacts/{models,preprocessors}/full/` (`23` tệp)** | **`186,271,520`** | *(`177.64` MiB / `0.1735` GiB)* |

*Ghi chú đính chính (`INFO`, `#76` §4.2):* Trong văn bản `logs/workers/ml-eng/w5_train_predict.md:38`, hash của `m1/D01.artifact` thiếu 1 ký tự hex `6` (`63` ký tự). Toàn bộ tệp JSON máy đọc (`train_full.json`, `m1/meter_meta.json`, `results/feature_importance.json`) và bảng trên ghi đúng chuỗi **64 hex**: `a37b6ebf673aec136a63c5ee016f614e345f1ce886f4bebf296d33a3de438741`.

---

## 4. Mô hình & Preprocessor Smoke (`artifacts/{models,preprocessors}/smoke/`, **LOẠI TRỪ**)

| Thư mục | Số tệp | Bytes | MiB | GiB |
|---|---:|---:|---:|---:|
| `artifacts/models/smoke/m0/` | `6` | `477,993` | `0.46` | `0.0004` |
| `artifacts/models/smoke/m1/` | `6` | `360,138` | `0.34` | `0.0003` |
| `artifacts/models/smoke/m2/` | `2` | `162,822` | `0.16` | `0.0002` |
| `artifacts/models/smoke/m3/` | `6` | `524,361` | `0.50` | `0.0005` |
| `artifacts/preprocessors/smoke/m0/` | `2` | `9,755` | `0.01` | `0.0000` |
| `artifacts/preprocessors/smoke/m1/` | `2` | `9,755` | `0.01` | `0.0000` |
| `artifacts/preprocessors/smoke/m2/` | `2` | `9,755` | `0.01` | `0.0000` |
| `artifacts/preprocessors/smoke/m3/` | `2` | `4,189` | `0.00` | `0.0000` |
| **Tổng `artifacts/models/smoke/`** | **`20`** | **`1,525,314`** | **`1.45`** | **`0.0014`** |
| **Tổng `artifacts/preprocessors/smoke/`** | **`8`** | **`33,454`** | **`0.03`** | **`0.0000`** |
| **Tổng cộng `smoke` (`models` + `preprocessors`)** | **`28`** | **`1,558,768`** | **`1.49`** | **`0.0015`** |

*(Không có `artifacts/{models,preprocessors}/standard/`; profile `standard` chỉ phục vụ Optuna tuning cho `D04`/`D05`.)*

---

## 5. Chi tiết `data/cache/` (**`5.7467 GiB <= 25.0 GiB`** trần dự án, **LOẠI TRỪ**)

### 5.1 Phân rã theo profile & thư mục con

| Thư mục | Profile | Nhóm | Số tệp | Bytes | MiB | GiB | Tỷ trọng |
|---|---|---|---:|---:|---:|---:|---:|
| `data/cache/smoke/checkpoints/` | `smoke` | `checkpoints` | `640` | `97,590,128` | `93.07` | `0.0909` | `1.58%` |
| `data/cache/smoke/oof/` | `smoke` | `oof` | `38` | `38,941,997` | `37.14` | `0.0363` | `0.63%` |
| `data/cache/smoke/optuna/` | `smoke` | `optuna` | `8` | `917,504` | `0.88` | `0.0009` | `0.01%` |
| `data/cache/smoke/pred_chunks/` | `smoke` | `pred_chunks` | `3` | `1,888,713` | `1.80` | `0.0018` | `0.03%` |
| `data/cache/smoke/ *(top-level)*` | `smoke` | `top_level` | `13` | `30,694,293` | `29.27` | `0.0286` | `0.50%` |
| `data/cache/standard/optuna/` | `standard` | `optuna` | `8` | `942,080` | `0.90` | `0.0009` | `0.02%` |
| `data/cache/standard/ *(top-level)*` | `standard` | `top_level` | `10` | `40,236,397` | `38.37` | `0.0375` | `0.65%` |
| `data/cache/full/checkpoints/` | `full` | `checkpoints` | `736` | `3,720,204,686` | `3,547.86` | `3.4647` | `60.29%` |
| `data/cache/full/oof/` | `full` | `oof` | `38` | `1,293,847,610` | `1,233.91` | `1.2050` | `20.97%` |
| `data/cache/full/pred_chunks/` | `full` | `pred_chunks` | `85` | `796,153,904` | `759.27` | `0.7415` | `12.90%` |
| `data/cache/full/ *(top-level)*` | `full` | `top_level` | `12` | `149,083,807` | `142.18` | `0.1388` | `2.42%` |
| **Tổng `data/cache/`** | **all** | **all** | **`1,591`** | **`6,170,501,119`** | **`5,884.65`** | **`5.7467`** | **`100.00%`** |

### 5.2 Tổng hợp chéo profile theo loại cache

| Profile / Nhóm | Số tệp | Bytes | MiB | GiB | Tỷ trọng |
|---|---:|---:|---:|---:|---:|
| Profile `data/cache/full/` | `871` | `5,959,290,007` | `5,683.22` | `5.5500` | `96.58%` |
| Profile `data/cache/smoke/` | `702` | `170,032,635` | `162.16` | `0.1584` | `2.76%` |
| Profile `data/cache/standard/` | `18` | `41,178,477` | `39.27` | `0.0384` | `0.67%` |
| — | — | — | — | — | — |
| Nhóm `checkpoints/` (`full` + `smoke`) | `1,376` | `3,817,794,814` | `3,640.93` | `3.5556` | `61.87%` |
| Nhóm `oof/` (`full` + `smoke`) | `76` | `1,332,789,607` | `1,271.05` | `1.2413` | `21.60%` |
| Nhóm `pred_chunks/` (`full` + `smoke`) | `88` | `798,042,617` | `761.07` | `0.7432` | `12.93%` |
| Tệp Parquet/JSON cấp gốc (`full` + `smoke` + `standard`) | `35` | `220,014,497` | `209.82` | `0.2049` | `3.57%` |
| Nhóm `optuna/` SQLite (`standard` + `smoke`) | `16` | `1,859,584` | `1.77` | `0.0017` | `0.03%` |

### 5.3 Chi tiết `12` tệp cấp gốc trong `data/cache/full/`

| Tệp | Bytes | MiB |
|---|---:|---:|
| `data/cache/full/building_prepared.parquet` | `23,038` | `0.02` |
| `data/cache/full/building_raw.parquet` | `21,898` | `0.02` |
| `data/cache/full/manifest.json` | `5,996` | `0.01` |
| `data/cache/full/selected_buildings.json` | `13,466` | `0.01` |
| `data/cache/full/train_base_a09_m0.parquet` | `79,586,539` | `75.90` |
| `data/cache/full/train_base_a09_m1.parquet` | `23,566,426` | `22.47` |
| `data/cache/full/train_base_a09_m2.parquet` | `13,526,673` | `12.90` |
| `data/cache/full/train_base_a09_m3.parquet` | `6,729,227` | `6.42` |
| `data/cache/full/weather_features.meta.json` | `1,083` | `0.00` |
| `data/cache/full/weather_features.parquet` | `18,195,132` | `17.35` |
| `data/cache/full/weather_prepared.parquet` | `4,131,878` | `3.94` |
| `data/cache/full/weather_raw.parquet` | `3,282,451` | `3.13` |
| **Tổng `12` tệp cấp gốc `full/`** | **`149,083,807`** | **`142.18`** |

---

## 6. Môi trường, VCS & Thư mục tạm bị loại trừ

| Đường dẫn | Số tệp | Bytes | MiB | GiB | Ghi chú |
|---|---:|---:|---:|---:|---|
| `.venv/` | `23,564` | `671,102,171` | `640.01` | `0.6250` | CPython `3.12.4 arm64` + thư viện khóa (`requirements-lock.txt`) |
| `.git/` | `344` | `8,434,170` | `8.04` | `0.0079` | Lịch sử Git cục bộ (không đóng gói trong review ZIP) |
| `catboost_info/` | `4` | `1,928` | `0.00` | `0.0000` | Log huấn luyện CatBoost mặc định |
| `.pytest_cache/` | `4` | `10,618` | `0.01` | `0.0000` | Cache chạy `pytest` (`118 passed`) |
| `src/__pycache__/` | `10` | `458,917` | `0.44` | `0.0004` | Bytecode Python tạm *(loại theo `#76` §4.2)* |
| `scripts/__pycache__/` | `11` | `418,177` | `0.40` | `0.0004` | Bytecode Python tạm *(loại theo `#76` §4.2)* |
| `tests/__pycache__/` | `18` | `893,783` | `0.85` | `0.0008` | Bytecode Python tạm *(loại theo `#76` §4.2)* |
| `task_A/src/__pycache__/` | `1` | `28,194` | `0.03` | `0.0000` | Bytecode Python tạm *(loại theo `#76` §4.2)* |
| `task_B/src/__pycache__/` | `1` | `31,705` | `0.03` | `0.0000` | Bytecode Python tạm *(loại theo `#76` §4.2)* |
| **Tổng Mục 6** | **`23,957`** | **`681,379,663`** | **`649.81`** | **`0.6346`** | — |

---

## 7. Tóm tắt các Sản phẩm Học thuật & QA Chính **ĐƯỢC ĐÓNG GÓI** (SHA-256 sau đồng bộ `G7–G9`)

| # | Đường dẫn | Quy mô | Bytes | MiB | SHA-256 (64 hex) | Vai trò |
|---:|---|---|---:|---:|---|---|
| 1 | `reports/task_A.md` | 262 dòng | `39,885` | `0.04` | `62593001a487841d6d171a34c041f93a4c8a0a4cb595da1d81e7c54413243bc6` | Báo cáo Task A (7 mục hợp đồng, historical vs reproduced full) |
| 2 | `reports/task_B.md` | 276 dòng | `34,399` | `0.03` | `23df02038209a0d747ee1f2683228b93d7c186b8822e3fdd14e79569a002e2a1` | Báo cáo Task B (7 mục hợp đồng, đối soát 6 dòng `B05=C00`) |
| 3 | `reports/task_C.md` | 210 dòng | `33,635` | `0.03` | `fac428ce24b32cd4b2357f355eb788df0d932c97b399516534b934a97607f913` | Báo cáo Task C (`C00–C07`, `52` đặc trưng, `G3 PASS`) |
| 4 | `reports/task_D.md` | 255 dòng | `36,538` | `0.03` | `cfb44bbca6c79464fc10abe1ffab31a6440f735f741453cc3cdd4ef95b6eb888` | Báo cáo Task D (3 họ mô hình, Optuna, `DEC-022`, LOCO, Temporal) |
| 5 | `reports/final_report.md` | 390 dòng | `53,191` | `0.05` | `e81790058c9b0b5c50832d2e3d15fb3235e08f4bf7ee72e3a5b398a79c0e9ca7` | Báo cáo tổng kết 14 mục (đã đồng bộ `G0–G9: PASS` `#76`) |
| 6 | `reports/presentation.md` | 248 dòng | `21,800` | `0.02` | `a423f2bbb36f55fc4ad3f8aa8df72d4f0b120fe73ce5d1380901336ffcc8f43c` | Kịch bản 18 slide trình chiếu + speaker notes (đã đồng bộ `G0–G9`) |
| 7 | `reports/presentation.pptx` | 18 slide | `2,097,136` | `2.00` | `6f3ec2f8773347544ca5074d1420efc36c8c98b395a92adddc07f141c408d5a9` | Bộ slide PowerPoint 16:9 (`18` slide, `11` PNG, `13` bảng native) |
| 8 | `reports/defense_guide.md` | 299 dòng | `64,244` | `0.06` | `5f1221ec30b79004d4b6def27566d7c78399f2f67d4638312bb1a50bf6b7eee7` | Hướng dẫn bảo vệ (`36` Q&A `Q1–Q36` + bảng bẫy phản biện) |
| 9 | `reports/_generated_tables.md` | 344 dòng | `28,199` | `0.03` | `ff4a3ca484266497cec848689c5deda32fcf7784d3dbffb127ebccb732aa3ac1` | 18 khối bảng đồng bộ tự động (`839` ô, `errors=0`) |
| 10 | `notebooks/01_eda.ipynb` | 17 cell | `755,770` | `0.72` | `588f85e28fae7b2e91865dbc0f8f29081cf037f2668c92b4bd07c80e34728f9c` | Notebook EDA & đối soát lỗi Site 0 / múi giờ / thời tiết |
| 11 | `notebooks/02_results_demo.ipynb` | 15 cell | `458,813` | `0.44` | `f3d7b812b26f3735b7a20a9822aa207d2a1658aaa1bbf2658f2d13b9fd6f80f5` | Notebook demo kết quả + live inference frozen full-2016 (`15` cell) |
| 12 | `logs/workers/qa-verifier/w6_g7_g8_g9_qualification.md` | 170 dòng | `19,998` | `0.02` | `b6e1655d859174e10a28ad27f65ff5f041cf960ae8ba45b037a8a3838df40c86` | Biên bản QA độc lập ký duyệt `G7`, `G8`, `G9: PASS` (`#76`) |
| — | **Tổng `12` tệp chính trên** | — | **`3,643,608`** | **`3.47`** | — | — |
| — | `reports/figures/*.png` | **`22` PNG** *(11 mới + 11 lịch sử)* | **`7,088,257`** | **`6.76`** | *(`IHDR` `22/22` hợp lệ; 11 lịch sử `cmp -s` khớp gốc)* | Biểu đồ báo cáo & slide |

*Ghi chú:*
- `reports/artifact_inventory.md` (chính tệp này) không thể tự chứa mã băm SHA-256 của bản thân; kiểm tra bằng `shasum -a 256 reports/artifact_inventory.md` khi đóng gói `G11`.
- `README.md` và `PROGRESS.md` được đồng bộ độc lập bởi `research-eda` (`#79`) và `coordinator` nên không đóng băng SHA-256 tại đây; checksum cuối cùng của cả hai và của `ASHRAE-GEPIII-v1.0.0-Review.zip` được ghi nhận trong biên bản `G11`.

---

## 8. Lệnh kiểm tra nhanh & tái tạo cục bộ

```bash
# 1. Kiểm tra SHA-256 submission.csv và dữ liệu gốc (chỉ đọc)
shasum -a 256 outputs/submission.csv "ashrae-energy-prediction (2)"/*.csv

# 2. Kiểm định streaming submission.csv ở chế độ CHỈ ĐỌC (không ghi đè submission_full.json)
OMP_NUM_THREADS=1 .venv/bin/python -c "from pathlib import Path; from src.pipeline import validate_submission_streaming; print(validate_submission_streaming(Path('outputs/submission.csv'), Path('data/raw/test.csv'), sample_sub_path=Path('data/raw/sample_submission.csv'), chunk_size=1_000_000, require_all_four_meters=True, raise_on_error=False)['status'])"

# 3. Tái tạo cache, mô hình full-2016 và submission 41.7M dòng (tuần tự, 6 P-core)
OMP_NUM_THREADS=6 .venv/bin/python -m scripts.prepare --profile full --threads 6
OMP_NUM_THREADS=6 .venv/bin/python -m scripts.train --profile full --threads 6
OMP_NUM_THREADS=6 .venv/bin/python -m scripts.predict --profile full --threads 6 --chunk-size 1000000
```
