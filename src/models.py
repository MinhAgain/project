"""Task D: Các mô hình dự đoán năng lượng (Ridge, LightGBM, CatBoost, Ensemble).

Giao diện bắt buộc theo PROJECT_CONTRACT.md (mục 5):
    class LGBMModel / CatBoostModel / RidgeModel / EnsembleModel:
        def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None): ...  # trả self
        def predict(self, X) -> np.ndarray: ...                                  # thang log1p

Nguyên tắc thiết kế:
- Khởi tạo được KHÔNG cần tham số (tham số tốt nhất & số cây từ CV làm mặc định).
- Một bộ tham số và trọng số ensemble dùng chung cho cả 4 meter.
- Khi có X_val/y_val (trong CV): dùng early stopping và lưu best_iteration_.
- Khi không có X_val (train cuối trong scripts/predict.py): train đúng số cây mặc định
  đã chốt từ best_iteration trung vị của CV.
"""

from __future__ import annotations

import gc
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config as C

# --- Tham số mặc định đã chốt từ Optuna tuning & Full 4-fold CV (Task D) ---
# Số cây (n_estimators / iterations) đặt đúng bằng best_iteration trung vị trên 16 fold CV
# (D04: median=1557; D05: median=1594) để dùng khi train cuối không có X_val.
DEFAULT_RIDGE_PARAMS: dict = {
    "alpha": 10.0,
    "max_iter": 250,
    "tol": 1e-3,
}

DEFAULT_LGBM_PARAMS: dict = {
    "n_estimators": 1557,
    "learning_rate": 0.04709342990753529,
    "num_leaves": 246,
    "min_child_samples": 115,
    "subsample": 0.8595304694689628,
    "subsample_freq": 1,
    "colsample_bytree": 0.6624074561769746,
    "reg_alpha": 0.029375384576328288,
    "reg_lambda": 0.01555019165426488,
    "n_jobs": -1,
    "random_state": C.SEED,
    "verbose": -1,
}

DEFAULT_CATBOOST_PARAMS: dict = {
    "iterations": 1594,
    "learning_rate": 0.09418685981507055,
    "depth": 9,
    "l2_leaf_reg": 8.960785365368121,
    "random_strength": 1.8762437557517024,
    "bagging_temperature": 0.23402796066365478,
    "random_seed": C.SEED,
    "loss_function": "RMSE",
    "eval_metric": "RMSE",
    "one_hot_max_size": 16,
    "allow_writing_files": False,
    "verbose": False,
}

# Trọng số ensemble tối ưu trên OOF (D06), 1 bộ trọng số chung cho cả 4 meter:
# (w_lgbm=0.7381, w_catboost=0.2619, w_ridge=0.0000), tổng = 1.0
DEFAULT_ENSEMBLE_WEIGHTS: tuple[float, float, float] = (0.7381, 0.2619, 0.0)


class RidgeModel:
    """Mô hình tuyến tính Ridge đối chiếu: OneHot sparse + điền NaN trung vị + chuẩn hóa."""

    def __init__(self, **params) -> None:
        cfg = {**DEFAULT_RIDGE_PARAMS, **params}
        self.alpha = float(cfg["alpha"])
        self.max_iter = int(cfg["max_iter"])
        self.tol = float(cfg["tol"])

        self.cat_cols_: list[str] = []
        self.num_cols_: list[str] = []
        self.ohe_: OneHotEncoder | None = None
        self.imputer_: SimpleImputer | None = None
        self.scaler_: StandardScaler | None = None
        self.model_: Ridge | None = None

    def _build_matrix(self, X: pd.DataFrame, *, fit: bool) -> sparse.csr_matrix:
        parts: list[sparse.csr_matrix] = []

        if self.num_cols_:
            X_num = X[self.num_cols_].to_numpy(dtype=np.float32, copy=True)
            # Thay +-inf bằng NaN trước khi điền trung vị
            X_num[~np.isfinite(X_num)] = np.nan
            if fit:
                # Cột thiếu 100% ở một fold (vd cột chỉ có ở vài site) -> điền 0 trước imputer
                all_nan = np.all(np.isnan(X_num), axis=0)
                if all_nan.any():
                    X_num[:, all_nan] = 0.0
                self.imputer_ = SimpleImputer(strategy="median")
                X_num = self.imputer_.fit_transform(X_num)
                X_num = np.nan_to_num(X_num, nan=0.0, posinf=0.0, neginf=0.0)
                self.scaler_ = StandardScaler()
                X_num = self.scaler_.fit_transform(X_num).astype(np.float32)
            else:
                X_num = self.imputer_.transform(X_num)
                X_num = np.nan_to_num(X_num, nan=0.0, posinf=0.0, neginf=0.0)
                X_num = self.scaler_.transform(X_num).astype(np.float32)
            parts.append(sparse.csr_matrix(X_num))

        if self.cat_cols_:
            X_cat = X[self.cat_cols_].to_numpy(dtype=np.int32)
            if fit:
                self.ohe_ = OneHotEncoder(
                    handle_unknown="ignore", sparse_output=True, dtype=np.float32
                )
                parts.append(self.ohe_.fit_transform(X_cat))
            else:
                parts.append(self.ohe_.transform(X_cat))

        if len(parts) == 1:
            return parts[0]
        return sparse.hstack(parts, format="csr", dtype=np.float32)

    def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None) -> "RidgeModel":
        self.cat_cols_ = [c for c in categorical_cols if c in X.columns]
        self.num_cols_ = [c for c in X.columns if c not in self.cat_cols_]
        X_sp = self._build_matrix(X, fit=True)
        y = np.asarray(y_log, dtype=np.float32)
        self.model_ = Ridge(
            alpha=self.alpha,
            solver="lsqr",
            tol=self.tol,
            max_iter=self.max_iter,
        )
        self.model_.fit(X_sp, y)
        del X_sp
        gc.collect()
        return self

    def predict(self, X) -> np.ndarray:
        X_sp = self._build_matrix(X, fit=False)
        pred = self.model_.predict(X_sp).astype(np.float64)
        del X_sp
        return pred


class LGBMModel:
    """LightGBM Regressor với early stopping khi có X_val và lưu best_iteration_."""

    # Ghi nhận lịch sử best_iteration qua các fold CV (tùy chọn bật bởi scripts/task_D.py)
    last_best_iterations: list[int] = []

    def __init__(self, early_stopping_rounds: int = 80, **params) -> None:
        self.params = {**DEFAULT_LGBM_PARAMS, **params}
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.model_ = None
        self.best_iteration_: int = int(self.params["n_estimators"])

    def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None) -> "LGBMModel":
        import lightgbm as lgb

        self.model_ = lgb.LGBMRegressor(**self.params)
        cat_cols = [c for c in categorical_cols if c in X.columns]
        fit_kwargs: dict = {"categorical_feature": cat_cols}

        if X_val is not None and y_val is not None and len(X_val) > 0:
            fit_kwargs["eval_set"] = [(X_val, y_val)]
            fit_kwargs["eval_metric"] = "rmse"
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(self.early_stopping_rounds, verbose=False)
            ]

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")
            self.model_.fit(X, y_log, **fit_kwargs)
        bi = getattr(self.model_, "best_iteration_", None)
        self.best_iteration_ = int(bi) if (bi is not None and bi > 0) else int(self.params["n_estimators"])
        LGBMModel.last_best_iterations.append(self.best_iteration_)
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(self.model_.predict(X), dtype=np.float64)


class CatBoostModel:
    """CatBoost Regressor hỗ trợ GPU (tự động fallback CPU) và lưu best_iteration_."""

    last_best_iterations: list[int] = []

    def __init__(
        self,
        early_stopping_rounds: int = 80,
        use_gpu: bool = True,
        max_train_rows: int | None = None,
        **params,
    ) -> None:
        self.params = {**DEFAULT_CATBOOST_PARAMS, **params}
        self.early_stopping_rounds = int(early_stopping_rounds)
        self.use_gpu = bool(use_gpu)
        self.max_train_rows = max_train_rows
        self.model_ = None
        self.best_iteration_: int = int(self.params["iterations"])
        self.device_used_: str = "CPU"

    @staticmethod
    def _prep_frame(X: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
        # Đảm bảo cột phân loại là kiểu int32 sạch không NaN cho CatBoost Pool
        out = X.copy()
        for c in cat_cols:
            out[c] = out[c].astype(np.int32)
        return out

    def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None) -> "CatBoostModel":
        from catboost import CatBoostError, CatBoostRegressor, Pool

        cat_cols = [c for c in categorical_cols if c in X.columns]
        X_tr = X
        y_tr = np.asarray(y_log, dtype=np.float32)

        # Hỗ trợ lấy mẫu có chủ đích nếu quá chậm/thiếu VRAM (ghi rõ trong báo cáo nếu bật)
        if self.max_train_rows is not None and len(X_tr) > self.max_train_rows:
            rng = np.random.default_rng(C.SEED)
            idx = np.sort(rng.choice(len(X_tr), size=self.max_train_rows, replace=False))
            X_tr = X_tr.iloc[idx]
            y_tr = y_tr[idx]

        X_tr_cb = self._prep_frame(X_tr, cat_cols)
        tr_pool = Pool(X_tr_cb, label=y_tr, cat_features=cat_cols)
        del X_tr_cb

        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        val_pool = None
        if has_val:
            X_va_cb = self._prep_frame(X_val, cat_cols)
            val_pool = Pool(X_va_cb, label=np.asarray(y_val, dtype=np.float32), cat_features=cat_cols)
            del X_va_cb

        devices = ["GPU", "CPU"] if self.use_gpu else ["CPU"]
        last_err: Exception | None = None
        for dev in devices:
            cb_params = dict(self.params)
            if dev == "GPU":
                cb_params["task_type"] = "GPU"
                cb_params["gpu_ram_part"] = 0.80
                # Tránh lỗi GPU với một số tham số CPU-only nếu có
                cb_params.pop("rsm", None)
                cb_params.pop("colsample_bylevel", None)
            else:
                cb_params["task_type"] = "CPU"
                cb_params["thread_count"] = -1

            try:
                model = CatBoostRegressor(**cb_params)
                if has_val:
                    model.fit(
                        tr_pool,
                        eval_set=val_pool,
                        early_stopping_rounds=self.early_stopping_rounds,
                        use_best_model=True,
                        verbose=False,
                    )
                else:
                    model.fit(tr_pool, verbose=False)
                self.model_ = model
                self.device_used_ = dev
                break
            except CatBoostError as exc:
                last_err = exc
                if dev == "GPU":
                    warnings.warn(f"CatBoost GPU fallback sang CPU do: {exc}", RuntimeWarning)
                    gc.collect()
                    continue
                raise
        else:
            raise RuntimeError(f"CatBoost fit thất bại trên mọi thiết bị: {last_err}")

        bi = self.model_.get_best_iteration()
        self.best_iteration_ = (
            int(bi) + 1 if (bi is not None and bi >= 0) else int(self.params["iterations"])
        )
        CatBoostModel.last_best_iterations.append(self.best_iteration_)
        del tr_pool, val_pool
        gc.collect()
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(self.model_.predict(X, thread_count=-1), dtype=np.float64)


class EnsembleModel:
    """Kết hợp tuyến tính (LGBMModel, CatBoostModel, RidgeModel) với 1 bộ trọng số chung."""

    def __init__(
        self,
        weights: tuple[float, float, float] | None = None,
        lgbm_params: dict | None = None,
        catboost_params: dict | None = None,
        ridge_params: dict | None = None,
    ) -> None:
        w = DEFAULT_ENSEMBLE_WEIGHTS if weights is None else weights
        w_arr = np.asarray(w, dtype=np.float64)
        assert len(w_arr) == 3 and (w_arr >= 0).all() and w_arr.sum() > 0
        self.weights = tuple(float(x) for x in (w_arr / w_arr.sum()))
        self.lgbm_params = lgbm_params or {}
        self.catboost_params = catboost_params or {}
        self.ridge_params = ridge_params or {}

        self.lgbm_: LGBMModel | None = None
        self.catboost_: CatBoostModel | None = None
        self.ridge_: RidgeModel | None = None

    def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None) -> "EnsembleModel":
        w_lgb, w_cb, w_rdg = self.weights
        if w_lgb > 0:
            self.lgbm_ = LGBMModel(**self.lgbm_params).fit(
                X, y_log, categorical_cols, X_val=X_val, y_val=y_val
            )
            gc.collect()
        if w_cb > 0:
            self.catboost_ = CatBoostModel(**self.catboost_params).fit(
                X, y_log, categorical_cols, X_val=X_val, y_val=y_val
            )
            gc.collect()
        if w_rdg > 0:
            self.ridge_ = RidgeModel(**self.ridge_params).fit(
                X, y_log, categorical_cols, X_val=X_val, y_val=y_val
            )
            gc.collect()
        return self

    def predict(self, X) -> np.ndarray:
        w_lgb, w_cb, w_rdg = self.weights
        pred = np.zeros(len(X), dtype=np.float64)
        if w_lgb > 0 and self.lgbm_ is not None:
            pred += w_lgb * self.lgbm_.predict(X)
        if w_cb > 0 and self.catboost_ is not None:
            pred += w_cb * self.catboost_.predict(X)
        if w_rdg > 0 and self.ridge_ is not None:
            pred += w_rdg * self.ridge_.predict(X)
        return pred
