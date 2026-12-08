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
