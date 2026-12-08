# ASHRAE GEPIII: Khung dự án và hợp đồng làm việc (v1.0)

> **Cách dùng:** gửi **toàn bộ file này** cho Claude của mỗi thành viên, kèm một câu:
> `Bạn phụ trách Task X (A/B/C/D). Đọc hết hợp đồng rồi làm đúng phần của bạn.`

---

## 0. Bối cảnh (dành cho AI nhận task)

- Bài tập lớn môn Nhập môn Học máy và khai phá dữ liệu. Đề tài: Kaggle `ashrae-energy-prediction`.
- Hồi quy `meter_reading` theo giờ. Độ đo: **RMSLE**.
- Train: năm 2016. Test Kaggle: 2017–2018.
- Một nhóm khóa trước đã làm đề tài này (chỉ điện, Ridge/RF/LightGBM, IQR theo tòa, bỏ chuỗi 0 ≥48h, sin/cos, điền `floor_count` theo bậc). Nhóm ta **tự thiết kế cách xử lý khác**, tự chạy số liệu, và trích dẫn báo cáo đó trong tài liệu tham khảo.

### Quy tắc bắt buộc cho AI
1. Chỉ làm task được giao. Không viết lại module của người khác.
2. Không sửa `src/config.py` và `src/common.py`. Cần đổi thì ghi vào mục "Đề xuất thay đổi" trong báo cáo task.
3. **Không bịa số liệu.** Chỉ ghi kết quả đã thực sự chạy. Chưa chạy được thì ghi `CHƯA CHẠY`.
4. Nếu không chạy được trên dữ liệu thật, đưa code cho người dùng chạy và nhờ họ gửi lại output.
5. Giải thích để người phụ trách hiểu và bảo vệ được trước giảng viên.

---

## 1. Dữ liệu

| File | Cột |
|---|---|
| `train.csv` | building_id, meter, timestamp, meter_reading |
| `test.csv` | row_id, building_id, meter, timestamp |
| `building_metadata.csv` | site_id, building_id, primary_use, square_feet, year_built, floor_count |
| `weather_train.csv`, `weather_test.csv` | site_id, timestamp, air_temperature, cloud_coverage, dew_temperature, precip_depth_1_hr, sea_level_pressure, wind_direction, wind_speed |

`meter`: 0 điện, 1 nước lạnh, 2 hơi nước, 3 nước nóng.

Hai điểm phải biết:
- **Thời tiết ghi theo UTC**, số đo năng lượng theo giờ địa phương. Task A phải căn lại.
- **Site 0**: điện và nước lạnh đo bằng kBTU. Pipeline **giữ nguyên đơn vị gốc** (Kaggle chấm theo đơn vị này). Chỉ đổi (`× 0.293071`) khi vẽ biểu đồ EDA, và ghi rõ.

---

## 2. Cấu trúc thư mục

```
project/
├── data/raw/              # CSV từ Kaggle (không commit)
├── src/
│   ├── config.py          # CHUNG, không sửa
│   ├── common.py          # CHUNG, không sửa
│   ├── data.py            # Task A
│   ├── cleaning.py        # Task B
│   ├── features.py        # Task C
│   └── models.py          # Task D
├── scripts/predict.py     # Task D
├── reports/task_X.md
├── reports/figures/X_*.png
└── results/ablation_X.csv
```

Môi trường: Python ≥3.10, `numpy pandas lightgbm catboost optuna matplotlib`. Chạy từ thư mục `project/` (script chạy bằng `python -m scripts.predict`). Máy yếu thì dùng Kaggle Notebook.

---

## 3. Code dùng chung (chép nguyên văn)

### `src/config.py`
```python
from pathlib import Path

DATA_DIR = Path("data/raw")
SEED = 42
METERS = [0, 1, 2, 3]   # cả nhóm đổi cùng lúc nếu chỉ làm điện: [0]
N_FOLDS = 4

PRIMARY_USES = [
    "Education", "Entertainment/public assembly", "Food sales and service",
    "Healthcare", "Lodging/residential", "Manufacturing/industrial", "Office",
    "Other", "Parking", "Public services", "Religious worship", "Retail",
    "Services", "Technology/science", "Utility", "Warehouse/storage",
]
```

### `src/common.py`
```python
import numpy as np
import pandas as pd
from src import config as C


def rmsle_from_log(y_log, pred_log):
    return float(np.sqrt(np.mean((np.asarray(y_log) - np.asarray(pred_log)) ** 2)))


def load_raw(split="train"):
    df = pd.read_csv(C.DATA_DIR / f"{split}.csv", parse_dates=["timestamp"])
    df = df[df["meter"].isin(C.METERS)].reset_index(drop=True)
    building = pd.read_csv(C.DATA_DIR / "building_metadata.csv")
    weather = pd.concat(
        [pd.read_csv(C.DATA_DIR / f"weather_{s}.csv", parse_dates=["timestamp"])
         for s in ("train", "test")], ignore_index=True)
    return df, building, weather


def build_base(df, building, weather):
    """Nối 3 bảng, giữ nguyên số dòng và thứ tự dòng của df."""
    out = df.merge(building, on="building_id", how="left", validate="m:1")
    out = out.merge(weather, on=["site_id", "timestamp"], how="left", validate="m:1")
    assert len(out) == len(df)
    codes = {name: i for i, name in enumerate(C.PRIMARY_USES)}
    out["primary_use_code"] = out["primary_use"].map(codes).astype("int8")
    floats = out.select_dtypes("float64").columns.drop("meter_reading", errors="ignore")
    out[floats] = out[floats].astype("float32")
    return out


def fold_id(timestamp):
    """Fold 0: tháng 1,5,9. Fold 1: 2,6,10. Fold 2: 3,7,11. Fold 3: 4,8,12."""
    return ((timestamp.dt.month - 1) % C.N_FOLDS).to_numpy()


def eval_mask(df):
    """Mặt nạ chấm điểm CỐ ĐỊNH: bỏ đoạn lỗi đã biết của điện site 0."""
    bad = ((df["site_id"] == 0) & (df["meter"] == 0)
           & (df["timestamp"] < "2016-05-21"))
    return (~bad).to_numpy()


class BasicFeatures:
    """Đặc trưng tối thiểu, dùng làm mốc."""
    categorical_cols = ["building_id", "primary_use_code"]

    def fit(self, df):
        return self

    def transform(self, df):
        X = df[["building_id", "primary_use_code", "square_feet",
                "air_temperature", "dew_temperature"]].copy()
        X["hour"] = df["timestamp"].dt.hour
        X["dayofweek"] = df["timestamp"].dt.dayofweek
        return X


class BasicModel:
    """LightGBM cố định, dùng làm mốc."""

    def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None):
        import lightgbm as lgb
        self.model = lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=63,
            random_state=C.SEED, verbose=-1)
        self.model.fit(X, y_log, categorical_feature=categorical_cols)
        return self

    def predict(self, X):
        return self.model.predict(X)


def run_cv(base, clean_fn=None, features=BasicFeatures, model=BasicModel):
    """CV theo tháng, huấn luyện riêng từng meter.

    base: output của build_base trên train.
    Chỉ dữ liệu train của mỗi fold được làm sạch; validation giữ nguyên.
    Trả về (dict điểm, mảng dự đoán out-of-fold trên thang log1p).
    """
    base = base.reset_index(drop=True)
    y = np.log1p(base["meter_reading"].to_numpy())
    folds = fold_id(base["timestamp"])
    oof = np.full(len(base), np.nan)
    for meter in sorted(base["meter"].unique()):
        is_meter = (base["meter"] == meter).to_numpy()
        for k in range(C.N_FOLDS):
            tr = np.where(is_meter & (folds != k))[0]
            va = np.where(is_meter & (folds == k))[0]
            if len(va) == 0:
                continue
            if clean_fn is not None:
                tr = tr[clean_fn(base.iloc[tr].reset_index(drop=True))]
            fb = features().fit(base.iloc[tr])
            m = model().fit(
                fb.transform(base.iloc[tr]), y[tr], fb.categorical_cols,
                X_val=fb.transform(base.iloc[va]), y_val=y[va])
            oof[va] = np.clip(m.predict(fb.transform(base.iloc[va])), 0, None)
    keep = eval_mask(base)
    scores = {
        "rmsle": rmsle_from_log(y[keep], oof[keep]),
        "rmsle_all_rows": rmsle_from_log(y, oof),
    }
    for meter in sorted(base["meter"].unique()):
        sel = keep & (base["meter"] == meter).to_numpy()
        scores[f"rmsle_meter{meter}"] = rmsle_from_log(y[sel], oof[sel])
    return scores, oof
```

---

## 4. Giao thức đánh giá

- Mọi quyết định dựa trên **`rmsle`** của `run_cv` (4 fold theo tháng).
- Mỗi lần chỉ đổi **một thứ** so với mốc. Nhận thay đổi nếu `rmsle` giảm và đa số meter không xấu đi.
- Không xóa dòng nào của validation hay test.
- Mọi thống kê tính từ `meter_reading` chỉ được học trên train của fold.
- Test cuối: nộp **late submission** lên Kaggle với mô hình đã chốt (kiểm tra trang cuộc thi còn nhận không). Không dùng điểm này để chỉnh tiếp.
- `results/ablation_X.csv` có các cột:
  `exp_id, description, rmsle, rmsle_all_rows, delta_vs_base, decision, runtime_min`
- `exp_id`: `A01`, `B01`, ... Mốc của mỗi task là `X00`.

---

## 5. Bốn task

Bốn task làm **song song**. Module chưa có thì dùng mặc định trong `common.py`.

### Task A: Dữ liệu, múi giờ, thời tiết (`src/data.py`)

```python
def prepare_weather(weather: pd.DataFrame) -> pd.DataFrame: ...
def prepare_building(building: pd.DataFrame) -> pd.DataFrame: ...
```

`prepare_weather` phải:
- Ước lượng độ lệch giờ từng site từ dữ liệu: tìm giờ UTC có nhiệt độ trung bình cao nhất, `offset = 14 - giờ_đỉnh`, đưa về khoảng [-12, 11], rồi `timestamp_local = timestamp_utc + offset`. In bảng offset và vẽ đường nhiệt độ theo giờ trước/sau.
- Tạo đủ lưới giờ cho từng site, từ 2016-01-01 00:00 đến 2018-12-31 23:00, không trùng khóa `(site_id, timestamp)`.
- Nội suy theo từng site. Cột thiếu cả site thì để NaN. Thêm cờ `<cột>_missing` cho cột thiếu nhiều.
- Giữ nguyên tên các cột gốc.

`prepare_building` phải: giữ đúng 1 dòng mỗi `building_id`, giữ các cột gốc, xử lý thiếu `year_built`/`floor_count` theo cách khác nhóm trước (thử: giữ NaN, nhóm "không rõ", KNN/Iterative).

Ablation tối thiểu: không căn giờ / có căn giờ; không nội suy / có nội suy; các cách xử lý thiếu.

```python
df, building, weather = load_raw("train")
base = build_base(df, prepare_building(building), prepare_weather(weather))
scores, _ = run_cv(base)
```

### Task B: Làm sạch dị thường (`src/cleaning.py`)

```python
def make_clean_mask(train_df: pd.DataFrame) -> np.ndarray:  # bool, True = giữ
```

- Input là output của `build_base` (chỉ phần train của một fold, một meter). Trả mảng cùng độ dài, cùng thứ tự. Không sửa giá trị.
- Xử lý theo `(building_id, meter)`. Dữ liệu train của fold bị khuyết tháng, nên cửa sổ trượt phải tính theo **thời gian**, không theo số dòng, và chuỗi liên tiếp phải ngắt ở chỗ khuyết.
- Thử và so sánh: Hampel filter trên `log1p`; chuỗi giá trị đứng yên (gồm cả số 0); nhiều tòa cùng site về 0 cùng lúc; đoạn lỗi site 0.
- Lưu ý: nước lạnh, hơi, nước nóng có số 0 theo mùa hợp lệ, nên ngưỡng phải khác theo meter.
- Báo cáo: tỷ lệ dòng bị loại theo meter và site, heatmap trước/sau.

### Task C: Đặc trưng (`src/features.py`)

```python
def add_weather_features(weather_prepared: pd.DataFrame) -> pd.DataFrame: ...

class FeatureBuilder:
    categorical_cols: list[str]
    def fit(self, train_df): ...            # trả self
    def transform(self, df) -> pd.DataFrame: ...
```

- `add_weather_features` chạy **trước** `build_base`: độ ẩm tương đối, nhiệt độ cảm nhận, độ giờ sưởi/làm mát, trung bình trượt 24h và 72h (chỉ nhìn quá khứ).
- `transform`: cùng số dòng và thứ tự với input; chỉ gồm cột số; cột phân loại là số nguyên không âm; không chứa `meter_reading` của dòng đang dự đoán. Phải chạy được trên test (không có `meter_reading`).
- Thử: giờ trong tuần (0–167), ngày lễ theo quốc gia của site (ghi rõ cách suy ra quốc gia), thống kê tiêu thụ của tòa theo giờ và thứ.
- Không dùng lag của `meter_reading`, vì test dài 2 năm không có giá trị quá khứ.
- Khi chưa có code của Task A thì dùng thời tiết thô (chưa căn giờ), và ghi chú rằng ablation thời tiết cần chạy lại khi ghép.

### Task D: Mô hình, tuning, ensemble (`src/models.py`, `scripts/predict.py`)

```python
class LGBMModel:      # và CatBoostModel, thêm một mô hình tuyến tính (Ridge) để đối chiếu
    def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None): ...  # trả self
    def predict(self, X) -> np.ndarray: ...   # thang log1p

class EnsembleModel:  # cùng giao diện
    ...
```

- Mỗi lớp khởi tạo được không cần tham số (tham số tốt nhất làm mặc định).
- Mô hình tuyến tính phải tự xử lý NaN, chuẩn hóa, mã hóa biến phân loại.
- Tune bằng Optuna. Có thể tune trên mẫu con, nhưng chốt bằng full CV.
- Early stopping dùng `X_val`. Ghi nhận trong báo cáo rằng điểm CV vì thế hơi lạc quan.
- Trọng số ensemble tìm trên dự đoán out-of-fold.
- `scripts/predict.py`: train trên toàn bộ 2016 (đã làm sạch) theo từng meter, dự đoán test theo từng khối, `np.expm1`, cắt âm, ghi `submission.csv` gồm `row_id,meter_reading`. Nhận các hàm của A, B, C nếu có, không thì dùng mặc định. Nếu `METERS` không đủ 4 thì không nộp được, ghi rõ.

---

## 6. Bàn giao

Mỗi người nộp một file zip `task_X.zip`, giữ đúng đường dẫn:

- [ ] File code của task trong `src/` (D thêm `scripts/predict.py`)
- [ ] `results/ablation_X.csv` với số thật
- [ ] `reports/task_X.md` theo mẫu dưới
- [ ] Hình trong `reports/figures/`

Mẫu báo cáo task:

```
# Task X
## Vấn đề (kèm số liệu EDA)
## Các phương án đã thử
## Kết quả (bảng ablation)
## Phương án chọn và lý do
## Khác gì so với báo cáo khóa trước
## Hạn chế, việc chưa làm
## Đề xuất thay đổi hợp đồng
```

**Hoàn thành khi:** code import được, đúng chữ ký hàm, `run_cv` chạy hết không lỗi với module của mình, số trong báo cáo khớp CSV.

---

## 7. Ghép dự án (người tổng hợp)

Gửi lại cho Claude tổng hợp: file hợp đồng này và 4 file zip. Thứ tự ghép:

1. `prepare_weather` → `add_weather_features` → `prepare_building` → `build_base`
2. `run_cv(base, clean_fn=make_clean_mask, features=FeatureBuilder, model=EnsembleModel)`
3. Ablation toàn pipeline: bỏ lần lượt từng phần A, B, C, D để đo đóng góp.
4. Chạy lại các ablation phụ thuộc nhau (thời tiết của C sau khi A căn giờ).
5. Chạy thêm một lần chia kiểu khóa trước (train tháng 1–9, test 10–12, chỉ điện) để tham khảo. Không so trực tiếp như cùng điều kiện nếu cách tiền xử lý hoặc tập meter khác.
6. Late submission, viết báo cáo và slide.
