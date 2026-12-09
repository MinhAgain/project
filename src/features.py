"""Task C: Weather feature derivation and leakage-proof FeatureBuilder.

Implements the locked Task C interface from `PROJECT_CONTRACT.md` §5,
`DECISIONS.md` (`DEC-007`, `DEC-017`, `DEC-019`, `DEC-020`), and Swarm spec `#16`:

    add_weather_features(
        weather_prepared: pd.DataFrame,
        *,
        base_temp_c: float = 18.3,
        include_physical: bool = True,
        include_rolling: bool = True,
    ) -> pd.DataFrame

    class FeatureBuilder:
        categorical_cols: list[str]
        feature_names_: list[str]
        last_transform_mode_: str | None
        is_frozen_: bool

        def fit(self, train_df: pd.DataFrame) -> FeatureBuilder: ...
        def fit_transform_train(self, train_df: pd.DataFrame) -> pd.DataFrame: ...
        def freeze_for_inference(self) -> FeatureBuilder: ...
        def transform_inference(self, df: pd.DataFrame) -> pd.DataFrame: ...
        def transform(self, df: pd.DataFrame, mode: str = "auto") -> pd.DataFrame: ...
        def get_schema(self) -> dict[str, Any]: ...

Key guarantees
--------------
1. Zero target leakage (`DEC-007`):
   - `transform()` and `transform_inference()` NEVER inspect `meter_reading`.
   - Target statistics (`C06`) use inner Leave-One-Month-Out (LOMO) cross-fitting
     by `(year, month)` (deterministic contiguous timestamp-block fallback when
     fewer than 2 months exist).
   - Every inner block map is computed via an explicit `mask = (block_ids != b)`
     filter loop (NEVER `total - block` subtraction) and two-pass centered
     squared residuals `(y - mean)^2` for `te_bldg_std` so adversarial `+1e9`
     target perturbations yield bitwise-identical (`0.0` diff) held-out features.
   - `transform(df, mode="auto")` hashes ONLY `(n_rows, building_id, meter,
     timestamp_epoch_sec)` via chunked BLAKE2b (`digest_size=32`).
   - `freeze_for_inference()` and `__getstate__()` strip all inner OOF maps,
     block boundaries, and the train key digest, setting `is_frozen_ = True`.
2. Strictly causal (current & past only) rolling weather (`DEC-017`):
   - `add_weather_features()` sorts per `site_id` by `timestamp`, uses
     `center=False` and positive backward shifts (`shift(1)`, `shift(24)`),
     uses `ddof=0` for rolling std (`min_periods=1`, so index 0 is `0.0`,
     avoiding spurious single-point NaNs), and restores exact original row order.
   - Must be run on the full 2016–2018 prepared weather timeline BEFORE
     `build_base()` and BEFORE chunked test inference.
3. No country-specific public holidays (`DEC-019`):
   - `C05` uses verifiable operating-schedule indicators only.
4. Canonical Task A missing flags preserved (`DEC-020`):
   - `C01` retains `cloud_coverage_missing`, `precip_depth_1_hr_missing`,
     `sea_level_pressure_missing`, and `wind_direction_missing` (falling back
     to `df[base_col].isna().astype(int8)` if a flag column is absent on raw or
     synthetic DataFrames, or `0` if the base column is also absent).
"""

from __future__ import annotations

import hashlib
import hmac
import math
import struct
from typing import Any

import numpy as np
import pandas as pd

from src import config as C

# ---------------------------------------------------------------------------
# Public constants & feature group definitions
# ---------------------------------------------------------------------------

DEFAULT_BASE_TEMP_C: float = 18.3  # 65 °F ASHRAE standard (locked pre-ablation)
REFERENCE_BUILDING_YEAR: float = 2016.0

BASE_COLS: tuple[str, ...] = (
    "building_id",
    "primary_use_code",
    "square_feet",
    "air_temperature",
    "dew_temperature",
    "hour",
    "dayofweek",
)

WEATHER_MISSING_FLAG_COLS: tuple[str, ...] = (
    "cloud_coverage_missing",
    "precip_depth_1_hr_missing",
    "sea_level_pressure_missing",
    "wind_direction_missing",
)

EXPANDED_META_COLS: tuple[str, ...] = (
    "site_id",
    "log_square_feet",
    "year_built",
    "building_age",
    "floor_count",
    "sqft_per_floor",
    "cloud_coverage",
    "precip_depth_1_hr",
    "sea_level_pressure",
    "wind_speed",
    "wind_direction",
    *WEATHER_MISSING_FLAG_COLS,
)

CALENDAR_COLS: tuple[str, ...] = (
    "month",
    "dayofyear",
    "is_weekend",
    "hour_of_week",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "month_sin",
    "month_cos",
)

PHYSICAL_WEATHER_COLS: tuple[str, ...] = (
    "relative_humidity",
    "apparent_temperature",
    "dew_point_depression",
    "hdd_hourly",
    "cdd_hourly",
    "wind_dir_sin",
    "wind_dir_cos",
)

ROLLING_WEATHER_COLS: tuple[str, ...] = (
    "air_temp_roll_mean_24h",
    "air_temp_roll_std_24h",
    "air_temp_roll_min_24h",
    "air_temp_roll_max_24h",
    "air_temp_roll_mean_72h",
    "air_temp_roll_std_72h",
    "dew_temp_roll_mean_24h",
    "dew_temp_roll_mean_72h",
    "air_temp_diff_1h",
    "air_temp_diff_24h",
    "air_temp_range_24h",
)

OPERATING_SCHEDULE_COLS: tuple[str, ...] = (
    "is_business_hour",
    "is_extended_work_hour",
    "is_night",
    "is_peak_cooling_hour",
    "is_summer_break_season",
    "is_winter_season",
    "is_edu_summer",
    "is_office_weekend",
)

TARGET_STAT_COLS: tuple[str, ...] = (
    "te_bldg_mean",
    "te_bldg_std",
    "te_bldg_hour_mean",
    "te_bldg_dow_mean",
    "te_bldg_how_mean",
    "te_site_hour_mean",
    "te_bldg_log_count",
)

EXPERIMENT_CONFIGS: dict[str, dict[str, bool]] = {
    "C00": {
        "use_expanded_meta": False,
        "use_calendar": False,
        "use_physical_weather": False,
        "use_rolling_weather": False,
        "use_operating_schedule": False,
        "use_target_stats": False,
    },
    "C01": {
        "use_expanded_meta": True,
        "use_calendar": False,
        "use_physical_weather": False,
        "use_rolling_weather": False,
        "use_operating_schedule": False,
        "use_target_stats": False,
    },
    "C02": {
        "use_expanded_meta": False,
        "use_calendar": True,
        "use_physical_weather": False,
        "use_rolling_weather": False,
        "use_operating_schedule": False,
        "use_target_stats": False,
    },
    "C03": {
        "use_expanded_meta": False,
        "use_calendar": False,
        "use_physical_weather": True,
        "use_rolling_weather": False,
        "use_operating_schedule": False,
        "use_target_stats": False,
    },
    "C04": {
        "use_expanded_meta": False,
        "use_calendar": False,
        "use_physical_weather": False,
        "use_rolling_weather": True,
        "use_operating_schedule": False,
        "use_target_stats": False,
    },
    "C05": {
        "use_expanded_meta": False,
        "use_calendar": False,
        "use_physical_weather": False,
        "use_rolling_weather": False,
        "use_operating_schedule": True,
        "use_target_stats": False,
    },
    "C06": {
        "use_expanded_meta": False,
        "use_calendar": False,
        "use_physical_weather": False,
        "use_rolling_weather": False,
        "use_operating_schedule": False,
        "use_target_stats": True,
    },
    "C07": {
        "use_expanded_meta": True,
        "use_calendar": True,
        "use_physical_weather": True,
        "use_rolling_weather": True,
        "use_operating_schedule": True,
        "use_target_stats": True,
    },
}

_PRIMARY_USE_TO_CODE: dict[str, int] = {
    name: idx for idx, name in enumerate(C.PRIMARY_USES)
}
UNKNOWN_PRIMARY_USE_CODE: int = len(C.PRIMARY_USES)  # 16
_EDUCATION_USE_CODE: int = _PRIMARY_USE_TO_CODE["Education"]  # 0
_OFFICE_USE_CODE: int = _PRIMARY_USE_TO_CODE["Office"]  # 6

_DT64_NS = np.dtype("datetime64[ns]")
_DT64_US = np.dtype("datetime64[us]")
_DT64_MS = np.dtype("datetime64[ms]")
_DT64_S = np.dtype("datetime64[s]")
_INT64_MIN: int = int(np.iinfo(np.int64).min)
_MAX_IDENTITY_CAT_ID: int = 32766  # keeps unknown_code <= 32767 (int16)
_DIGEST_CHUNK_ROWS: int = 500_000
_TWO_PI: float = 2.0 * math.pi

# Precomputed L1-cache trigonometric LUTs (float64 accuracy rounded to float32)
_HOUR_SIN_LUT: np.ndarray = np.sin(_TWO_PI * (np.arange(24, dtype=np.float64) / 24.0)).astype(np.float32)
_HOUR_COS_LUT: np.ndarray = np.cos(_TWO_PI * (np.arange(24, dtype=np.float64) / 24.0)).astype(np.float32)
_DOW_SIN_LUT: np.ndarray = np.sin(_TWO_PI * (np.arange(7, dtype=np.float64) / 7.0)).astype(np.float32)
_DOW_COS_LUT: np.ndarray = np.cos(_TWO_PI * (np.arange(7, dtype=np.float64) / 7.0)).astype(np.float32)
_MONTH_SIN_LUT: np.ndarray = np.sin(_TWO_PI * (np.arange(12, dtype=np.float64) / 12.0)).astype(np.float32)
_MONTH_COS_LUT: np.ndarray = np.cos(_TWO_PI * (np.arange(12, dtype=np.float64) / 12.0)).astype(np.float32)
_DOY_SIN_365_LUT: np.ndarray = np.sin(_TWO_PI * (np.arange(365, dtype=np.float64) / 365.0)).astype(np.float32)
_DOY_COS_365_LUT: np.ndarray = np.cos(_TWO_PI * (np.arange(365, dtype=np.float64) / 365.0)).astype(np.float32)
_DOY_SIN_366_LUT: np.ndarray = np.sin(_TWO_PI * (np.arange(366, dtype=np.float64) / 366.0)).astype(np.float32)
_DOY_COS_366_LUT: np.ndarray = np.cos(_TWO_PI * (np.arange(366, dtype=np.float64) / 366.0)).astype(np.float32)

# Magnus-Tetens constants (Alduchov & Eskridge 1996)
_MAGNUS_A: float = 17.625
_MAGNUS_B: float = 243.04
# Steadman (1994) Australian BoM vapor-pressure constants
_BOM_A: float = 17.27
_BOM_B: float = 237.7
_DENOM_EPS: float = 1e-6
_EXP_CLIP: float = 50.0


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _require_dataframe(obj: Any, name: str) -> None:
    if not isinstance(obj, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame, got {type(obj).__name__}.")


def _canonicalize_timestamp_ns(series: pd.Series) -> np.ndarray:
    """Return tz-naive int64 epoch nanoseconds; raise ValueError if any NaT."""
    dtype = series.dtype
    if dtype == _DT64_NS:
        ts_ns = series.to_numpy(dtype=np.int64, copy=False)
    else:
        ts = pd.to_datetime(series, errors="raise")
        if isinstance(ts.dtype, pd.DatetimeTZDtype):
            ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        ts_ns = ts.dt.as_unit("ns").to_numpy(dtype=np.int64, copy=False)
    if len(ts_ns) > 0 and (ts_ns == _INT64_MIN).any():
        raise ValueError("Input 'timestamp' column contains NaT values.")
    return ts_ns


def _to_finite_or_nan_f64(series: pd.Series) -> np.ndarray:
    """Convert Series to float64 with +/-inf replaced by NaN."""
    dtype = series.dtype
    if isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.number):
        arr = series.to_numpy(dtype=np.float64, copy=True)
    else:
        arr = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
    if len(arr) > 0:
        inf_mask = np.isinf(arr)
        if inf_mask.any():
            arr[inf_mask] = np.nan
    return arr


def _cast_finite_or_nan_f32(arr: np.ndarray) -> np.ndarray:
    """Cast numeric array to float32, converting any +/-inf (incl. overflow) to NaN."""
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.asarray(arr, dtype=np.float32)
    if out is arr:
        out = out.copy()
    if len(out) > 0:
        inf_mask = np.isinf(out)
        if inf_mask.any():
            out[inf_mask] = np.nan
    return out


def _series_to_clean_f32(series: pd.Series) -> np.ndarray:
    """Fast conversion of a DataFrame column to an owned float32 array without +/-inf."""
    dtype = series.dtype
    if dtype == np.float32:
        arr = series.to_numpy(copy=True)
        if len(arr) > 0:
            inf_mask = np.isinf(arr)
            if inf_mask.any():
                arr[inf_mask] = np.nan
        return arr
    if isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.number):
        with np.errstate(over="ignore", invalid="ignore"):
            arr = series.to_numpy(dtype=np.float32, copy=True)
        if len(arr) > 0:
            inf_mask = np.isinf(arr)
            if inf_mask.any():
                arr[inf_mask] = np.nan
        return arr
    vals = pd.to_numeric(series, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    return _cast_finite_or_nan_f32(vals)


def _series_to_flag_i8(series: pd.Series) -> np.ndarray:
    """Convert missing-flag Series to compact int8 (0/1), mapping NaN to 0."""
    dtype = series.dtype
    if dtype == np.int8 or dtype == np.bool_:
        return (series.to_numpy(copy=False) != 0).astype(np.int8)
    vals = pd.to_numeric(series, errors="coerce").to_numpy(
        dtype=np.float64, na_value=0.0
    )
    return (np.isfinite(vals) & (vals != 0.0)).astype(np.int8)


def _safe_div(num: np.ndarray, den: np.ndarray, fallback: np.ndarray | float) -> np.ndarray:
    """Elementwise division returning `fallback` wherever `den <= 0`."""
    safe_den = np.where(den > 0.0, den, 1.0)
    return np.where(den > 0.0, num / safe_den, fallback)


def _compute_physical_weather_arrays(
    air_temp: np.ndarray,
    dew_temp: np.ndarray,
    wind_speed: np.ndarray,
    wind_direction: np.ndarray,
    *,
    base_temp_c: float = DEFAULT_BASE_TEMP_C,
) -> dict[str, np.ndarray]:
    """Compute the 7 physical weather arrays (`float32`, zero +/-inf) from `float64` inputs."""
    n = len(air_temp)
    base_t = float(base_temp_c)

    # 1. Relative humidity (Magnus-Tetens, clamped [0, 100]; exact 100.0 when T == Td)
    denom_t = _MAGNUS_B + air_temp
    denom_d = _MAGNUS_B + dew_temp
    rh_valid = (
        np.isfinite(air_temp)
        & np.isfinite(dew_temp)
        & (denom_t > _DENOM_EPS)
        & (denom_d > _DENOM_EPS)
    )
    rh = np.full(n, np.nan, dtype=np.float64)
    if rh_valid.any():
        t_v = air_temp[rh_valid]
        d_v = dew_temp[rh_valid]
        gamma_t = (_MAGNUS_A * t_v) / (_MAGNUS_B + t_v)
        gamma_d = (_MAGNUS_A * d_v) / (_MAGNUS_B + d_v)
        exponent = np.clip(gamma_d - gamma_t, -_EXP_CLIP, _EXP_CLIP)
        rh[rh_valid] = np.clip(100.0 * np.exp(exponent), 0.0, 100.0)

    # 2. Apparent temperature (Steadman 1994 Australian BoM formula, °C)
    denom_bom = _BOM_B + air_temp
    at_valid = (
        np.isfinite(air_temp)
        & np.isfinite(rh)
        & np.isfinite(wind_speed)
        & (denom_bom > _DENOM_EPS)
    )
    app_temp = np.full(n, np.nan, dtype=np.float64)
    if at_valid.any():
        t_v = air_temp[at_valid]
        rh_v = rh[at_valid]
        ws_v = wind_speed[at_valid]
        exp_arg = np.clip((_BOM_A * t_v) / (_BOM_B + t_v), -_EXP_CLIP, _EXP_CLIP)
        vapor_e = (rh_v / 100.0) * 6.105 * np.exp(exp_arg)
        app_temp[at_valid] = t_v + 0.33 * vapor_e - 0.70 * ws_v - 4.00

    # 3. Dew point depression, hourly HDD & CDD (preserve NaN on missing inputs)
    with np.errstate(over="ignore", invalid="ignore"):
        dpd = air_temp - dew_temp
        hdd = np.maximum(0.0, base_t - air_temp)
        cdd = np.maximum(0.0, air_temp - base_t)

    # 4. Wind direction cyclic components
    wd_rad = np.deg2rad(wind_direction)
    wd_sin = np.sin(wd_rad)
    wd_cos = np.cos(wd_rad)

    return {
        "relative_humidity": _cast_finite_or_nan_f32(rh),
        "apparent_temperature": _cast_finite_or_nan_f32(app_temp),
        "dew_point_depression": _cast_finite_or_nan_f32(dpd),
        "hdd_hourly": _cast_finite_or_nan_f32(hdd),
        "cdd_hourly": _cast_finite_or_nan_f32(cdd),
        "wind_dir_sin": _cast_finite_or_nan_f32(wd_sin),
        "wind_dir_cos": _cast_finite_or_nan_f32(wd_cos),
    }


def _choose_int_dtype(max_code: int, min_dtype: np.dtype) -> np.dtype:
    """Choose smallest signed integer dtype >= `min_dtype` holding `max_code`."""
    candidates = (np.dtype(np.int8), np.dtype(np.int16), np.dtype(np.int32), np.dtype(np.int64))
    for cand in candidates:
        if cand.itemsize >= min_dtype.itemsize and max_code <= int(np.iinfo(cand).max):
            return cand
    return np.dtype(np.int64)


class _IntCategoryEncoder:
    """Fast non-negative integer encoder mapping unseen/negative/NaN IDs to a sentinel.

    When all valid non-negative training IDs satisfy `id <= 32766` (true for all
    ASHRAE `building_id` `0..1448` and `site_id` `0..15`), preserves identity
    codes (`id -> id`) with `unknown_code = max_seen + 1`, maintaining exact
    value parity with `common.BasicFeatures`. For sparse synthetic IDs above
    `32766`, compresses seen IDs densely to `0..K-1` with `unknown_code = K`.

    Also exposes `encode_dense()` mapping seen IDs to `0..n_seen-1` and unseen
    to `n_seen` so target-statistic lookup tables stay compact regardless of ID gaps.
    """

    def __init__(self, min_dtype: type[np.integer] = np.int16) -> None:
        self._min_dtype = np.dtype(min_dtype)
        self.dtype: np.dtype = self._min_dtype
        self.unknown_code: int = 0
        self.n_seen: int = 0
        self._mode: str = "empty"
        self._max_seen: int = -1
        self._lut: np.ndarray | None = None
        self._dense_lut: np.ndarray | None = None
        self._sorted_ids: np.ndarray | None = None

    def fit(self, series: pd.Series) -> "_IntCategoryEncoder":
        valid_ids = self._extract_valid_nonneg_int64(series)
        if len(valid_ids) == 0:
            self._mode = "empty"
            self.n_seen = 0
            self.unknown_code = 0
            self._max_seen = -1
            self.dtype = self._min_dtype
            self._lut = None
            self._dense_lut = None
            self._sorted_ids = None
            return self

        uniq = np.unique(valid_ids)
        self.n_seen = int(len(uniq))
        max_id = int(uniq[-1])
        self._max_seen = max_id

        if max_id <= _MAX_IDENTITY_CAT_ID:
            self._mode = "identity_lut"
            self.unknown_code = max_id + 1
            self.dtype = _choose_int_dtype(self.unknown_code, self._min_dtype)
            lut = np.full(max_id + 1, self.unknown_code, dtype=self.dtype)
            lut[uniq] = uniq.astype(self.dtype)
            dense_lut = np.full(max_id + 1, self.n_seen, dtype=np.int32)
            dense_lut[uniq] = np.arange(self.n_seen, dtype=np.int32)
            self._lut = lut
            self._dense_lut = dense_lut
            self._sorted_ids = None
        else:
            self._mode = "sorted_search"
            self.unknown_code = self.n_seen
            self.dtype = _choose_int_dtype(self.unknown_code, self._min_dtype)
            self._sorted_ids = uniq.astype(np.int64, copy=True)
            self._lut = None
            self._dense_lut = None
        return self

    @staticmethod
    def _extract_valid_nonneg_int64(series: pd.Series) -> np.ndarray:
        dtype = series.dtype
        if isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.integer):
            if np.issubdtype(dtype, np.unsignedinteger) and dtype.itemsize >= 8:
                raw_u = series.to_numpy(copy=False)
                ok = raw_u <= np.uint64(np.iinfo(np.int64).max)
                return raw_u[ok].astype(np.int64)
            raw = series.to_numpy(copy=False)
            if np.issubdtype(dtype, np.unsignedinteger):
                return raw.astype(np.int64, copy=False)
            return raw[raw >= 0].astype(np.int64, copy=False)

        vals = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        ok = (
            np.isfinite(vals)
            & (vals >= 0.0)
            & (vals <= float(np.iinfo(np.int64).max - 1024))
            & (vals == np.floor(vals))
        )
        return vals[ok].astype(np.int64)

    def encode_both(self, series: pd.Series, *, need_dense: bool) -> tuple[np.ndarray, np.ndarray | None]:
        """Return `(cat_codes, dense_codes_or_None)` in a single pass."""
        n = len(series)
        if n == 0:
            cat_empty = np.empty(0, dtype=self.dtype)
            dense_empty = np.empty(0, dtype=np.int32) if need_dense else None
            return cat_empty, dense_empty

        if self._mode == "empty":
            cat_out = np.full(n, self.unknown_code, dtype=self.dtype)
            dense_out = np.zeros(n, dtype=np.int32) if need_dense else None
            return cat_out, dense_out

        dtype = series.dtype
        fast_int = (
            isinstance(dtype, np.dtype)
            and np.issubdtype(dtype, np.integer)
            and not (np.issubdtype(dtype, np.unsignedinteger) and dtype.itemsize >= 8)
        )

        if self._mode == "identity_lut":
            assert self._lut is not None and self._dense_lut is not None
            cat_out = np.full(n, self.unknown_code, dtype=self.dtype)
            dense_out = np.full(n, self.n_seen, dtype=np.int32) if need_dense else None
            if fast_int:
                raw = series.to_numpy(copy=False)
                if np.issubdtype(dtype, np.unsignedinteger):
                    valid = raw <= self._max_seen
                else:
                    valid = (raw >= 0) & (raw <= self._max_seen)
                if valid.all():
                    cat_out = self._lut[raw]
                    if need_dense:
                        dense_out = self._dense_lut[raw]
                elif valid.any():
                    idx = raw[valid]
                    cat_out[valid] = self._lut[idx]
                    if need_dense and dense_out is not None:
                        dense_out[valid] = self._dense_lut[idx]
            else:
                vals = pd.to_numeric(series, errors="coerce").to_numpy(
                    dtype=np.float64, na_value=np.nan
                )
                valid = (
                    np.isfinite(vals)
                    & (vals >= 0.0)
                    & (vals <= float(self._max_seen))
                    & (vals == np.floor(vals))
                )
                if valid.any():
                    idx = vals[valid].astype(np.int64)
                    cat_out[valid] = self._lut[idx]
                    if need_dense and dense_out is not None:
                        dense_out[valid] = self._dense_lut[idx]
            return cat_out, dense_out

        # sorted_search mode (large sparse synthetic IDs)
        assert self._sorted_ids is not None
        cat_out = np.full(n, self.unknown_code, dtype=self.dtype)
        dense_out = np.full(n, self.n_seen, dtype=np.int32) if need_dense else None

        if fast_int:
            raw_i64 = series.to_numpy(dtype=np.int64, copy=False)
            valid = raw_i64 >= 0
            cand = raw_i64[valid]
        else:
            vals = pd.to_numeric(series, errors="coerce").to_numpy(
                dtype=np.float64, na_value=np.nan
            )
            valid = (
                np.isfinite(vals)
                & (vals >= 0.0)
                & (vals <= float(np.iinfo(np.int64).max - 1024))
                & (vals == np.floor(vals))
            )
            cand = vals[valid].astype(np.int64)

        if len(cand) > 0:
            pos = np.searchsorted(self._sorted_ids, cand)
            in_bounds = pos < self.n_seen
            matched = np.zeros(len(cand), dtype=bool)
            if in_bounds.any():
                matched[in_bounds] = self._sorted_ids[pos[in_bounds]] == cand[in_bounds]
            if matched.any():
                full_idx = np.flatnonzero(valid)[matched]
                hit_pos = pos[matched]
                cat_out[full_idx] = hit_pos.astype(self.dtype)
                if need_dense and dense_out is not None:
                    dense_out[full_idx] = hit_pos.astype(np.int32)
        return cat_out, dense_out


def _encode_primary_use_code(df: pd.DataFrame) -> np.ndarray:
    """Encode `primary_use_code` to int8 in `[0, 16]` (`16` = unknown sentinel)."""
    if "primary_use_code" in df.columns:
        series = df["primary_use_code"]
        n = len(series)
        if n == 0:
            return np.empty(0, dtype=np.int8)
        dtype = series.dtype
        if isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.integer):
            raw = series.to_numpy(copy=False)
            if np.issubdtype(dtype, np.unsignedinteger):
                valid = raw < UNKNOWN_PRIMARY_USE_CODE
            else:
                valid = (raw >= 0) & (raw < UNKNOWN_PRIMARY_USE_CODE)
            if valid.all():
                return raw.astype(np.int8, copy=True)
            out = np.full(n, UNKNOWN_PRIMARY_USE_CODE, dtype=np.int8)
            out[valid] = raw[valid].astype(np.int8)
            return out
        vals = pd.to_numeric(series, errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        valid = (
            np.isfinite(vals)
            & (vals >= 0.0)
            & (vals < float(UNKNOWN_PRIMARY_USE_CODE))
            & (vals == np.floor(vals))
        )
        out = np.full(n, UNKNOWN_PRIMARY_USE_CODE, dtype=np.int8)
        if valid.any():
            out[valid] = vals[valid].astype(np.int8)
        return out

    if "primary_use" in df.columns:
        mapped = df["primary_use"].map(_PRIMARY_USE_TO_CODE).fillna(UNKNOWN_PRIMARY_USE_CODE)
        return mapped.to_numpy(dtype=np.int8, copy=True)

    raise KeyError("Input DataFrame must contain 'primary_use_code' (or 'primary_use').")


def _chunk_to_le_int64(series: pd.Series, start: int, end: int) -> np.ndarray:
    """Convert slice `[start:end]` of an ID series to little-endian int64."""
    dtype = series.dtype
    if isinstance(dtype, np.dtype) and np.issubdtype(dtype, np.integer):
        if np.issubdtype(dtype, np.unsignedinteger) and dtype.itemsize >= 8:
            raw_u = series.to_numpy(copy=False)[start:end]
            out = np.full(len(raw_u), _INT64_MIN, dtype="<i8")
            ok = raw_u <= np.uint64(np.iinfo(np.int64).max)
            out[ok] = raw_u[ok].astype("<i8")
            return out
        return np.ascontiguousarray(series.to_numpy(copy=False)[start:end], dtype="<i8")

    vals = pd.to_numeric(series.iloc[start:end], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    out = np.full(len(vals), _INT64_MIN, dtype="<i8")
    ok = (
        np.isfinite(vals)
        & (vals >= float(_INT64_MIN + 1024))
        & (vals <= float(np.iinfo(np.int64).max - 1024))
    )
    if ok.any():
        out[ok] = vals[ok].astype("<i8")
    return out


def _compute_key_digest(df: pd.DataFrame) -> bytes:
    """Compute chunked 32-byte BLAKE2b digest of `(n_rows, building_id, meter, ts_sec)`.

    Strictly NEVER accesses or checks for `meter_reading`.
    """
    n = len(df)
    hasher = hashlib.blake2b(digest_size=32)
    has_meter = "meter" in df.columns
    hasher.update(struct.pack("<Q?", n, has_meter))
    if n == 0:
        return hasher.digest()

    b_col = df["building_id"]
    m_col = df["meter"] if has_meter else None
    t_col = df["timestamp"]
    t_dtype = t_col.dtype

    # Fast zero-copy divisor path for standard tz-naive numpy datetime64 resolutions
    ts_raw_i64: np.ndarray | None = None
    ts_divisor: int = 0
    if t_dtype == _DT64_NS:
        ts_raw_i64 = t_col.to_numpy(dtype=np.int64, copy=False)
        ts_divisor = 1_000_000_000
    elif t_dtype == _DT64_US:
        ts_raw_i64 = t_col.to_numpy(dtype=np.int64, copy=False)
        ts_divisor = 1_000_000
    elif t_dtype == _DT64_MS:
        ts_raw_i64 = t_col.to_numpy(dtype=np.int64, copy=False)
        ts_divisor = 1_000
    elif t_dtype == _DT64_S:
        ts_raw_i64 = t_col.to_numpy(dtype=np.int64, copy=False)
        ts_divisor = 1

    for start in range(0, n, _DIGEST_CHUNK_ROWS):
        end = min(start + _DIGEST_CHUNK_ROWS, n)
        chunk_len = end - start

        b_chunk = _chunk_to_le_int64(b_col, start, end)
        hasher.update(b_chunk.tobytes())

        if m_col is not None:
            m_chunk = _chunk_to_le_int64(m_col, start, end)
        else:
            m_chunk = np.full(chunk_len, -1, dtype="<i8")
        hasher.update(m_chunk.tobytes())

        if ts_raw_i64 is not None:
            t_slice = ts_raw_i64[start:end]
            if (t_slice == _INT64_MIN).any():
                raise ValueError("Input 'timestamp' column contains NaT values.")
            t_sec = t_slice if ts_divisor == 1 else (t_slice // ts_divisor)
            t_chunk = np.ascontiguousarray(t_sec, dtype="<i8")
        else:
            t_ns = _canonicalize_timestamp_ns(t_col.iloc[start:end])
            t_chunk = np.ascontiguousarray(t_ns // 1_000_000_000, dtype="<i8")
        hasher.update(t_chunk.tobytes())

    return hasher.digest()


def _extract_year_month(ts_ns: np.ndarray) -> np.ndarray:
    """Compute compact `year * 12 + (month - 1)` int32 keys from epoch nanoseconds."""
    dti = pd.DatetimeIndex(ts_ns)
    return (dti.year.to_numpy(dtype=np.int32) * 12 + (dti.month.to_numpy(dtype=np.int32) - 1)).astype(
        np.int32, copy=False
    )


def _compute_stat_map(
    y_log: np.ndarray,
    b_dense: np.ndarray,
    s_dense: np.ndarray,
    hour: np.ndarray,
    dow: np.ndarray,
    how: np.ndarray,
    mask: np.ndarray,
    *,
    n_bldg: int,
    n_site: int,
    bldg_to_site: np.ndarray,
    smoothing_m: float,
    smoothing_m_hour: float,
    smoothing_m_dow: float,
    smoothing_m_how: float,
    smoothing_m_site: float,
) -> dict[str, np.ndarray | float]:
    """Compute one empirical-Bayes target-stat lookup table strictly from `mask` rows.

    IMPORTANT: Never subtracts a held-out block from a full-train total. Every
    statistic (including two-pass centered variance for `te_bldg_std`) is
    accumulated strictly on `rows[mask]` in `float64` and compacted to `float32`.
    """
    y_sub = y_log[mask]
    if len(y_sub) == 0:
        global_mean = 0.0
        global_std = 0.0
        return {
            "global_mean": global_mean,
            "global_std": global_std,
            "site_mean": np.zeros(n_site + 1, dtype=np.float32),
            "site_std": np.zeros(n_site + 1, dtype=np.float32),
            "site_hour_mean": np.zeros((n_site + 1) * 24, dtype=np.float32),
            "bldg_mean": np.zeros(n_bldg, dtype=np.float32),
            "bldg_std": np.zeros(n_bldg, dtype=np.float32),
            "bldg_log_count": np.zeros(n_bldg, dtype=np.float32),
            "bldg_hour_mean": np.zeros(n_bldg * 24, dtype=np.float32),
            "bldg_dow_mean": np.zeros(n_bldg * 7, dtype=np.float32),
            "bldg_how_mean": np.zeros(n_bldg * 168, dtype=np.float32),
        }

    s_sub = s_dense[mask]
    b_sub = b_dense[mask]
    h_sub = hour[mask]
    d_sub = dow[mask]
    how_sub = how[mask]

    # 1. Global meter prior (two-pass centered std strictly on y_sub)
    global_mean = float(np.mean(y_sub))
    global_var = float(np.mean((y_sub - global_mean) ** 2))
    global_std = math.sqrt(max(global_var, 0.0))

    # 2. Site level -> global_meter
    site_mean = np.full(n_site + 1, global_mean, dtype=np.float64)
    site_var = np.full(n_site + 1, global_var, dtype=np.float64)
    site_hour_mean = np.full((n_site + 1, 24), global_mean, dtype=np.float64)

    if n_site > 0:
        s_cnt = np.bincount(s_sub, minlength=n_site + 1)[:n_site].astype(np.float64)
        s_sum = np.bincount(s_sub, weights=y_sub, minlength=n_site + 1)[:n_site]
        s_mean_seen = _safe_div(
            s_sum + smoothing_m_site * global_mean,
            s_cnt + smoothing_m_site,
            global_mean,
        )
        site_mean[:n_site] = s_mean_seen

        # Two-pass centered variance per site
        s_raw_mean = _safe_div(s_sum, s_cnt, global_mean)
        valid_s = s_sub < n_site
        if valid_s.any():
            s_valid_ids = s_sub[valid_s]
            s_resid_sq = (y_sub[valid_s] - s_raw_mean[s_valid_ids]) ** 2
            s_sse = np.bincount(s_valid_ids, weights=s_resid_sq, minlength=n_site)
        else:
            s_sse = np.zeros(n_site, dtype=np.float64)
        site_var[:n_site] = np.maximum(
            _safe_div(
                s_sse + smoothing_m_site * global_var,
                s_cnt + smoothing_m_site,
                global_var,
            ),
            0.0,
        )

        # Site x hour -> site
        sh_key = s_sub.astype(np.int32) * 24 + h_sub
        sh_total = (n_site + 1) * 24
        sh_cnt = (
            np.bincount(sh_key, minlength=sh_total)[: n_site * 24]
            .reshape(n_site, 24)
            .astype(np.float64)
        )
        sh_sum = np.bincount(sh_key, weights=y_sub, minlength=sh_total)[
            : n_site * 24
        ].reshape(n_site, 24)
        s_prior_2d = s_mean_seen[:, None]
        site_hour_mean[:n_site, :] = _safe_div(
            sh_sum + smoothing_m_site * s_prior_2d,
            sh_cnt + smoothing_m_site,
            s_prior_2d,
        )

    site_std = np.sqrt(np.maximum(site_var, 0.0))

    # 3. Building level -> site -> global_meter
    if n_bldg == 0:
        return {
            "global_mean": global_mean,
            "global_std": global_std,
            "site_mean": site_mean.astype(np.float32),
            "site_std": site_std.astype(np.float32),
            "site_hour_mean": site_hour_mean.ravel().astype(np.float32),
            "bldg_mean": np.empty(0, dtype=np.float32),
            "bldg_std": np.empty(0, dtype=np.float32),
            "bldg_log_count": np.empty(0, dtype=np.float32),
            "bldg_hour_mean": np.empty(0, dtype=np.float32),
            "bldg_dow_mean": np.empty(0, dtype=np.float32),
            "bldg_how_mean": np.empty(0, dtype=np.float32),
        }

    b_cnt = np.bincount(b_sub, minlength=n_bldg + 1)[:n_bldg].astype(np.float64)
    b_sum = np.bincount(b_sub, weights=y_sub, minlength=n_bldg + 1)[:n_bldg]
    b_prior_mean = site_mean[bldg_to_site]
    b_prior_var = site_var[bldg_to_site]

    b_mean = _safe_div(
        b_sum + smoothing_m * b_prior_mean,
        b_cnt + smoothing_m,
        b_prior_mean,
    )
    b_log_cnt = np.log1p(b_cnt)

    # Two-pass centered variance per building -> site_var -> global_var
    b_raw_mean = _safe_div(b_sum, b_cnt, b_prior_mean)
    valid_b = b_sub < n_bldg
    if valid_b.any():
        b_valid_ids = b_sub[valid_b]
        b_resid_sq = (y_sub[valid_b] - b_raw_mean[b_valid_ids]) ** 2
        b_sse = np.bincount(b_valid_ids, weights=b_resid_sq, minlength=n_bldg)
    else:
        b_sse = np.zeros(n_bldg, dtype=np.float64)
    b_var = np.maximum(
        _safe_div(
            b_sse + smoothing_m * b_prior_var,
            b_cnt + smoothing_m,
            b_prior_var,
        ),
        0.0,
    )
    b_std = np.sqrt(b_var)

    # 4. Building x slot levels -> building -> site -> global_meter
    b_sub_i64 = b_sub.astype(np.int64, copy=False)
    b_prior_2d = b_mean[:, None]

    # (bldg, hour)
    bh_total = (n_bldg + 1) * 24
    bh_key = b_sub_i64 * 24 + h_sub
    bh_cnt = (
        np.bincount(bh_key, minlength=bh_total)[: n_bldg * 24]
        .reshape(n_bldg, 24)
        .astype(np.float64)
    )
    bh_sum = np.bincount(bh_key, weights=y_sub, minlength=bh_total)[
        : n_bldg * 24
    ].reshape(n_bldg, 24)
    b_hour_mean = _safe_div(
        bh_sum + smoothing_m_hour * b_prior_2d,
        bh_cnt + smoothing_m_hour,
        b_prior_2d,
    )

    # (bldg, dayofweek)
    bd_total = (n_bldg + 1) * 7
    bd_key = b_sub_i64 * 7 + d_sub
    bd_cnt = (
        np.bincount(bd_key, minlength=bd_total)[: n_bldg * 7]
        .reshape(n_bldg, 7)
        .astype(np.float64)
    )
    bd_sum = np.bincount(bd_key, weights=y_sub, minlength=bd_total)[
        : n_bldg * 7
    ].reshape(n_bldg, 7)
    b_dow_mean = _safe_div(
        bd_sum + smoothing_m_dow * b_prior_2d,
        bd_cnt + smoothing_m_dow,
        b_prior_2d,
    )

    # (bldg, hour_of_week)
    bhow_total = (n_bldg + 1) * 168
    bhow_key = b_sub_i64 * 168 + how_sub
    bhow_cnt = (
        np.bincount(bhow_key, minlength=bhow_total)[: n_bldg * 168]
        .reshape(n_bldg, 168)
        .astype(np.float64)
    )
    bhow_sum = np.bincount(bhow_key, weights=y_sub, minlength=bhow_total)[
        : n_bldg * 168
    ].reshape(n_bldg, 168)
    b_how_mean = _safe_div(
        bhow_sum + smoothing_m_how * b_prior_2d,
        bhow_cnt + smoothing_m_how,
        b_prior_2d,
    )

    return {
        "global_mean": global_mean,
        "global_std": global_std,
        "site_mean": site_mean.astype(np.float32),
        "site_std": site_std.astype(np.float32),
        "site_hour_mean": site_hour_mean.ravel().astype(np.float32),
        "bldg_mean": b_mean.astype(np.float32),
        "bldg_std": b_std.astype(np.float32),
        "bldg_log_count": b_log_cnt.astype(np.float32),
        "bldg_hour_mean": b_hour_mean.ravel().astype(np.float32),
        "bldg_dow_mean": b_dow_mean.ravel().astype(np.float32),
        "bldg_how_mean": b_how_mean.ravel().astype(np.float32),
    }


def _lookup_stat_map(
    stat_map: dict[str, np.ndarray | float],
    b_dense: np.ndarray,
    s_dense: np.ndarray,
    hour_i32: np.ndarray,
    dow_i32: np.ndarray,
    how_i32: np.ndarray,
    *,
    n_bldg: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized lookup of the 7 `te_*` arrays (`float32`, always finite)."""
    s_hour_arr = stat_map["site_hour_mean"]
    assert isinstance(s_hour_arr, np.ndarray)
    te_site_hour = s_hour_arr[s_dense * 24 + hour_i32]

    b_mean_arr = stat_map["bldg_mean"]
    b_std_arr = stat_map["bldg_std"]
    b_lcnt_arr = stat_map["bldg_log_count"]
    b_hour_arr = stat_map["bldg_hour_mean"]
    b_dow_arr = stat_map["bldg_dow_mean"]
    b_how_arr = stat_map["bldg_how_mean"]
    s_mean_arr = stat_map["site_mean"]
    s_std_arr = stat_map["site_std"]
    assert isinstance(b_mean_arr, np.ndarray)
    assert isinstance(b_std_arr, np.ndarray)
    assert isinstance(b_lcnt_arr, np.ndarray)
    assert isinstance(b_hour_arr, np.ndarray)
    assert isinstance(b_dow_arr, np.ndarray)
    assert isinstance(b_how_arr, np.ndarray)
    assert isinstance(s_mean_arr, np.ndarray)
    assert isinstance(s_std_arr, np.ndarray)

    use_i64 = n_bldg * 168 > 2_000_000_000
    seen_mask = b_dense < n_bldg
    if n_bldg > 0 and seen_mask.all():
        b_key = b_dense.astype(np.int64, copy=False) if use_i64 else b_dense
        return (
            b_mean_arr[b_dense],
            b_std_arr[b_dense],
            b_hour_arr[b_key * 24 + hour_i32],
            b_dow_arr[b_key * 7 + dow_i32],
            b_how_arr[b_key * 168 + how_i32],
            te_site_hour,
            b_lcnt_arr[b_dense],
        )

    n = len(b_dense)
    te_b_mean = np.empty(n, dtype=np.float32)
    te_b_std = np.empty(n, dtype=np.float32)
    te_b_hour = np.empty(n, dtype=np.float32)
    te_b_dow = np.empty(n, dtype=np.float32)
    te_b_how = np.empty(n, dtype=np.float32)
    te_b_lcnt = np.zeros(n, dtype=np.float32)

    if n_bldg > 0 and seen_mask.any():
        b_s = b_dense[seen_mask]
        b_key = b_s.astype(np.int64, copy=False) if use_i64 else b_s
        te_b_mean[seen_mask] = b_mean_arr[b_s]
        te_b_std[seen_mask] = b_std_arr[b_s]
        te_b_hour[seen_mask] = b_hour_arr[b_key * 24 + hour_i32[seen_mask]]
        te_b_dow[seen_mask] = b_dow_arr[b_key * 7 + dow_i32[seen_mask]]
        te_b_how[seen_mask] = b_how_arr[b_key * 168 + how_i32[seen_mask]]
        te_b_lcnt[seen_mask] = b_lcnt_arr[b_s]

    unseen_mask = ~seen_mask
    if unseen_mask.any():
        fb_mean = s_mean_arr[s_dense[unseen_mask]]
        fb_std = s_std_arr[s_dense[unseen_mask]]
        te_b_mean[unseen_mask] = fb_mean
        te_b_std[unseen_mask] = fb_std
        te_b_hour[unseen_mask] = fb_mean
        te_b_dow[unseen_mask] = fb_mean
        te_b_how[unseen_mask] = fb_mean
        # te_b_lcnt already 0.0 (log1p(0))

    return (
        te_b_mean,
        te_b_std,
        te_b_hour,
        te_b_dow,
        te_b_how,
        te_site_hour,
        te_b_lcnt,
    )


# ---------------------------------------------------------------------------
# Public API 1: add_weather_features
# ---------------------------------------------------------------------------


def add_weather_features(
    weather_prepared: pd.DataFrame,
    *,
    base_temp_c: float = DEFAULT_BASE_TEMP_C,
    include_physical: bool = True,
    include_rolling: bool = True,
) -> pd.DataFrame:
    """Derive physical and strictly trailing (past-only) rolling weather features.

    Must be run on the full per-site prepared weather timeline (2016–2018)
    BEFORE `build_base()` and BEFORE test chunking.

    Parameters
    ----------
    weather_prepared : pd.DataFrame
        Output of `prepare_weather(weather)` (or raw hourly weather DataFrame).
        Never mutated.
    base_temp_c : float, default 18.3
        ASHRAE 65 °F base temperature (`°C`) for `hdd_hourly` and `cdd_hourly`.
    include_physical : bool, default True
        Add the 7 physical weather columns (`float32`).
    include_rolling : bool, default True
        Add the 11 strictly trailing (`center=False`) per-site rolling columns
        (`float32`). Rolling standard deviations use `ddof=0` with
        `min_periods=1` so the first valid hour of each site has `std = 0.0`
        instead of a spurious `NaN`.

    Returns
    -------
    pd.DataFrame
        Copy preserving exact row count, original row order, index, and all
        input columns, with requested `float32` columns appended (zero `±inf`).
    """
    _require_dataframe(weather_prepared, "weather_prepared")
    if not math.isfinite(float(base_temp_c)):
        raise ValueError(f"base_temp_c must be finite, got {base_temp_c!r}.")

    required: list[str] = []
    if include_physical:
        required.extend(("air_temperature", "dew_temperature"))
    if include_rolling:
        required.extend(("site_id", "timestamp", "air_temperature", "dew_temperature"))
    missing = [col for col in dict.fromkeys(required) if col not in weather_prepared.columns]
    if missing:
        raise ValueError(f"weather_prepared is missing required column(s): {missing}.")

    out = weather_prepared.copy(deep=True)
    n = len(out)

    if n == 0:
        if include_physical:
            for col in PHYSICAL_WEATHER_COLS:
                out[col] = np.empty(0, dtype=np.float32)
        if include_rolling:
            for col in ROLLING_WEATHER_COLS:
                out[col] = np.empty(0, dtype=np.float32)
        return out

    air_f64 = (
        _to_finite_or_nan_f64(weather_prepared["air_temperature"])
        if (include_physical or include_rolling)
        else None
    )
    dew_f64 = (
        _to_finite_or_nan_f64(weather_prepared["dew_temperature"])
        if (include_physical or include_rolling)
        else None
    )

    if include_physical:
        assert air_f64 is not None and dew_f64 is not None
        ws_f64 = (
            _to_finite_or_nan_f64(weather_prepared["wind_speed"])
            if "wind_speed" in weather_prepared.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        wd_f64 = (
            _to_finite_or_nan_f64(weather_prepared["wind_direction"])
            if "wind_direction" in weather_prepared.columns
            else np.full(n, np.nan, dtype=np.float64)
        )
        phys = _compute_physical_weather_arrays(
            air_f64, dew_f64, ws_f64, wd_f64, base_temp_c=base_temp_c
        )
        for col in PHYSICAL_WEATHER_COLS:
            out[col] = phys[col]

    if include_rolling:
        assert air_f64 is not None and dew_f64 is not None
        ts_ns = _canonicalize_timestamp_ns(weather_prepared["timestamp"])
        site_codes, _ = pd.factorize(weather_prepared["site_id"], sort=True)
        # Deterministic stable sort by (site_id, timestamp, original_pos)
        order = np.lexsort((np.arange(n, dtype=np.int64), ts_ns, site_codes))
        sorted_sites = site_codes[order]
        sorted_air = air_f64[order]
        sorted_dew = dew_f64[order]

        roll_out: dict[str, np.ndarray] = {
            col: np.full(n, np.nan, dtype=np.float32) for col in ROLLING_WEATHER_COLS
        }

        boundaries = np.flatnonzero(np.diff(sorted_sites) != 0) + 1
        starts = np.concatenate(([0], boundaries))
        ends = np.concatenate((boundaries, [n]))

        for start, end in zip(starts, ends):
            if sorted_sites[start] < 0:
                # Rows with NaN site_id stay NaN and never mix with valid sites
                continue
            orig_idx = order[start:end]
            s_air = pd.Series(sorted_air[start:end], dtype=np.float64)
            s_dew = pd.Series(sorted_dew[start:end], dtype=np.float64)

            r24 = s_air.rolling(window=24, min_periods=1, center=False)
            mean_24 = r24.mean().to_numpy(dtype=np.float64, copy=False)
            std_24 = np.maximum(
                r24.std(ddof=0).to_numpy(dtype=np.float64, copy=False), 0.0
            )
            min_24 = r24.min().to_numpy(dtype=np.float64, copy=False)
            max_24 = r24.max().to_numpy(dtype=np.float64, copy=False)
            with np.errstate(over="ignore", invalid="ignore"):
                range_24 = np.maximum(max_24 - min_24, 0.0)
                diff_1 = (s_air - s_air.shift(1)).to_numpy(dtype=np.float64, copy=False)
                diff_24 = (s_air - s_air.shift(24)).to_numpy(dtype=np.float64, copy=False)

            r72 = s_air.rolling(window=72, min_periods=1, center=False)
            mean_72 = r72.mean().to_numpy(dtype=np.float64, copy=False)
            std_72 = np.maximum(
                r72.std(ddof=0).to_numpy(dtype=np.float64, copy=False), 0.0
            )

            dew_mean_24 = (
                s_dew.rolling(window=24, min_periods=1, center=False)
                .mean()
                .to_numpy(dtype=np.float64, copy=False)
            )
            dew_mean_72 = (
                s_dew.rolling(window=72, min_periods=1, center=False)
                .mean()
                .to_numpy(dtype=np.float64, copy=False)
            )

            roll_out["air_temp_roll_mean_24h"][orig_idx] = _cast_finite_or_nan_f32(mean_24)
            roll_out["air_temp_roll_std_24h"][orig_idx] = _cast_finite_or_nan_f32(std_24)
            roll_out["air_temp_roll_min_24h"][orig_idx] = _cast_finite_or_nan_f32(min_24)
            roll_out["air_temp_roll_max_24h"][orig_idx] = _cast_finite_or_nan_f32(max_24)
            roll_out["air_temp_roll_mean_72h"][orig_idx] = _cast_finite_or_nan_f32(mean_72)
            roll_out["air_temp_roll_std_72h"][orig_idx] = _cast_finite_or_nan_f32(std_72)
            roll_out["dew_temp_roll_mean_24h"][orig_idx] = _cast_finite_or_nan_f32(dew_mean_24)
            roll_out["dew_temp_roll_mean_72h"][orig_idx] = _cast_finite_or_nan_f32(dew_mean_72)
            roll_out["air_temp_diff_1h"][orig_idx] = _cast_finite_or_nan_f32(diff_1)
            roll_out["air_temp_diff_24h"][orig_idx] = _cast_finite_or_nan_f32(diff_24)
            roll_out["air_temp_range_24h"][orig_idx] = _cast_finite_or_nan_f32(range_24)

        for col in ROLLING_WEATHER_COLS:
            out[col] = roll_out[col]

    return out


# ---------------------------------------------------------------------------
# Public API 2: FeatureBuilder
# ---------------------------------------------------------------------------


class FeatureBuilder:
    """Hybrid leakage-proof ASHRAE GEPIII feature builder (`C00`–`C07`).

    All 6 feature groups default to `True` initially (to be frozen to the
    accepted subset after full CV ablation). Supports both verbatim
    `common.run_cv` (`fit` + `transform(df, mode="auto")`) and explicit internal
    single-pass usage (`fit_transform_train` -> `freeze_for_inference` ->
    `transform_inference`).
    """

    EXPERIMENT_CONFIGS: dict[str, dict[str, bool]] = EXPERIMENT_CONFIGS

    def __init__(
        self,
        *,
        use_expanded_meta: bool = True,
        use_calendar: bool = True,
        use_physical_weather: bool = True,
        use_rolling_weather: bool = True,
        use_operating_schedule: bool = True,
        use_target_stats: bool = True,
        smoothing_m: float = 10.0,
        smoothing_m_hour: float = 20.0,
        smoothing_m_dow: float = 20.0,
        smoothing_m_how: float = 30.0,
        smoothing_m_site: float = 10.0,
        base_temp_c: float = DEFAULT_BASE_TEMP_C,
        allow_auto_train_match: bool = True,
    ) -> None:
        for pname, pval in (
            ("smoothing_m", smoothing_m),
            ("smoothing_m_hour", smoothing_m_hour),
            ("smoothing_m_dow", smoothing_m_dow),
            ("smoothing_m_how", smoothing_m_how),
            ("smoothing_m_site", smoothing_m_site),
        ):
            fval = float(pval)
            if not math.isfinite(fval) or fval < 0.0:
                raise ValueError(f"{pname} must be finite and >= 0, got {pval!r}.")
        if not math.isfinite(float(base_temp_c)):
            raise ValueError(f"base_temp_c must be finite, got {base_temp_c!r}.")

        self.use_expanded_meta = bool(use_expanded_meta)
        self.use_calendar = bool(use_calendar)
        self.use_physical_weather = bool(use_physical_weather)
        self.use_rolling_weather = bool(use_rolling_weather)
        self.use_operating_schedule = bool(use_operating_schedule)
        self.use_target_stats = bool(use_target_stats)

        self.smoothing_m = float(smoothing_m)
        self.smoothing_m_hour = float(smoothing_m_hour)
        self.smoothing_m_dow = float(smoothing_m_dow)
        self.smoothing_m_how = float(smoothing_m_how)
        self.smoothing_m_site = float(smoothing_m_site)
        self.base_temp_c = float(base_temp_c)
        self.allow_auto_train_match = bool(allow_auto_train_match)

        self.categorical_cols: list[str] = (
            ["building_id", "site_id", "primary_use_code"]
            if self.use_expanded_meta
            else ["building_id", "primary_use_code"]
        )
        self.feature_names_: list[str] = self._build_feature_names()
        self._unknown_bldg_code_: int = 0
        self._unknown_site_code_: int = 0
        self._unknown_use_code_: int = UNKNOWN_PRIMARY_USE_CODE

        self._bldg_encoder = _IntCategoryEncoder(min_dtype=np.int16)
        self._site_encoder = _IntCategoryEncoder(min_dtype=np.int8)
        self._feature_dtypes_: dict[str, str] = self._build_feature_dtypes()

        self.inference_maps_: dict[str, np.ndarray | float] | None = None
        self._inner_oof_maps_: list[dict[str, np.ndarray | float]] | None = None
        self._inner_block_strategy_: str | None = None
        self._inner_block_keys_: np.ndarray | None = None
        self._inner_block_edges_ns_: np.ndarray | None = None
        self._fit_key_digest_: bytes | None = None
        self._fit_n_rows_: int | None = None

        self._is_fitted_: bool = False
        self.is_frozen_: bool = False
        self.last_transform_mode_: str | None = None

    @classmethod
    def from_experiment(cls, exp_id: str, **overrides: Any) -> "FeatureBuilder":
        """Instantiate a `FeatureBuilder` from `EXPERIMENT_CONFIGS[exp_id]`."""
        if exp_id not in EXPERIMENT_CONFIGS:
            valid = ", ".join(sorted(EXPERIMENT_CONFIGS))
            raise ValueError(f"Unknown exp_id={exp_id!r}. Valid keys: {valid}.")
        cfg: dict[str, Any] = dict(EXPERIMENT_CONFIGS[exp_id])
        cfg.update(overrides)
        return cls(**cfg)

    def _build_feature_names(self) -> list[str]:
        cols: list[str] = list(BASE_COLS)
        if self.use_expanded_meta:
            cols.extend(EXPANDED_META_COLS)
        if self.use_calendar:
            cols.extend(CALENDAR_COLS)
        if self.use_physical_weather:
            cols.extend(PHYSICAL_WEATHER_COLS)
        if self.use_rolling_weather:
            cols.extend(ROLLING_WEATHER_COLS)
        if self.use_operating_schedule:
            cols.extend(OPERATING_SCHEDULE_COLS)
        if self.use_target_stats:
            cols.extend(TARGET_STAT_COLS)
        return cols

    def _build_feature_dtypes(self) -> dict[str, str]:
        dtypes: dict[str, str] = {
            "building_id": self._bldg_encoder.dtype.name,
            "primary_use_code": "int8",
            "square_feet": "float32",
            "air_temperature": "float32",
            "dew_temperature": "float32",
            "hour": "int8",
            "dayofweek": "int8",
        }
        if self.use_expanded_meta:
            dtypes["site_id"] = self._site_encoder.dtype.name
            for col in (
                "log_square_feet",
                "year_built",
                "building_age",
                "floor_count",
                "sqft_per_floor",
                "cloud_coverage",
                "precip_depth_1_hr",
                "sea_level_pressure",
                "wind_speed",
                "wind_direction",
            ):
                dtypes[col] = "float32"
            for col in WEATHER_MISSING_FLAG_COLS:
                dtypes[col] = "int8"
        if self.use_calendar:
            dtypes["month"] = "int8"
            dtypes["dayofyear"] = "int16"
            dtypes["is_weekend"] = "int8"
            dtypes["hour_of_week"] = "int16"
            for col in (
                "hour_sin",
                "hour_cos",
                "dow_sin",
                "dow_cos",
                "doy_sin",
                "doy_cos",
                "month_sin",
                "month_cos",
            ):
                dtypes[col] = "float32"
        if self.use_physical_weather:
            for col in PHYSICAL_WEATHER_COLS:
                dtypes[col] = "float32"
        if self.use_rolling_weather:
            for col in ROLLING_WEATHER_COLS:
                dtypes[col] = "float32"
        if self.use_operating_schedule:
            for col in OPERATING_SCHEDULE_COLS:
                dtypes[col] = "int8"
        if self.use_target_stats:
            for col in TARGET_STAT_COLS:
                dtypes[col] = "float32"
        return dtypes

    def _validate_base_columns(self, df: pd.DataFrame) -> None:
        required = ("building_id", "timestamp", "square_feet", "air_temperature", "dew_temperature")
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Input DataFrame is missing required column(s): {missing}.")
        if "primary_use_code" not in df.columns and "primary_use" not in df.columns:
            raise ValueError(
                "Input DataFrame must contain 'primary_use_code' (or 'primary_use')."
            )
        if self.use_expanded_meta and "site_id" not in df.columns:
            raise ValueError(
                "Input DataFrame must contain 'site_id' when use_expanded_meta=True."
            )
        if self.use_rolling_weather:
            missing_roll = [c for c in ROLLING_WEATHER_COLS if c not in df.columns]
            if missing_roll:
                raise ValueError(
                    f"Missing rolling weather column(s) {missing_roll}. "
                    "Run add_weather_features(weather_prepared, include_rolling=True) "
                    "on the full per-site weather timeline BEFORE build_base() / test chunking."
                )

    def _fit_inner_block_partition(self, ts_ns: np.ndarray) -> tuple[np.ndarray, int]:
        """Partition training timestamps into disjoint inner cross-fitting blocks."""
        n = len(ts_ns)
        if n == 0:
            self._inner_block_strategy_ = "single_ts"
            self._inner_block_keys_ = None
            self._inner_block_edges_ns_ = None
            return np.empty(0, dtype=np.int32), 1

        ym = _extract_year_month(ts_ns)
        uniq_ym = np.unique(ym)
        if len(uniq_ym) >= 2:
            self._inner_block_strategy_ = "lomo_ym"
            self._inner_block_keys_ = uniq_ym.astype(np.int32, copy=True)
            self._inner_block_edges_ns_ = None
            block_ids = np.searchsorted(self._inner_block_keys_, ym).astype(np.int32)
            return block_ids, int(len(uniq_ym))

        # Single (year, month) fallback: deterministic contiguous timestamp blocks
        uniq_ts = np.unique(ts_ns)
        if len(uniq_ts) >= 2:
            n_blocks = min(4, int(len(uniq_ts)))
            chunks = np.array_split(uniq_ts, n_blocks)
            edges = np.array([int(chunk[0]) for chunk in chunks[1:]], dtype=np.int64)
            self._inner_block_strategy_ = "time_blocks"
            self._inner_block_keys_ = None
            self._inner_block_edges_ns_ = edges
            block_ids = np.searchsorted(edges, ts_ns, side="right").astype(np.int32)
            return block_ids, n_blocks

        # Degenerate <2 unique timestamps: single held-out block -> neutral 0.0 prior
        self._inner_block_strategy_ = "single_ts"
        self._inner_block_keys_ = None
        self._inner_block_edges_ns_ = None
        return np.zeros(n, dtype=np.int32), 1

    def _assign_inner_blocks(self, ts_ns: np.ndarray) -> np.ndarray:
        """Recompute inner block IDs from timestamps without storing row-level IDs."""
        strategy = self._inner_block_strategy_
        if strategy == "lomo_ym":
            assert self._inner_block_keys_ is not None
            ym = _extract_year_month(ts_ns)
            return np.searchsorted(self._inner_block_keys_, ym).astype(np.int32)
        if strategy == "time_blocks":
            assert self._inner_block_edges_ns_ is not None
            return np.searchsorted(
                self._inner_block_edges_ns_, ts_ns, side="right"
            ).astype(np.int32)
        return np.zeros(len(ts_ns), dtype=np.int32)

    def fit(self, train_df: pd.DataFrame) -> "FeatureBuilder":
        """Fit encoders and (when enabled) inner LOMO + full-train target stats."""
        _require_dataframe(train_df, "train_df")
        self._validate_base_columns(train_df)

        # Reset frozen / transient state cleanly so refitting is safe
        self.is_frozen_ = False
        self.last_transform_mode_ = None
        self.inference_maps_ = None
        self._inner_oof_maps_ = None
        self._inner_block_strategy_ = None
        self._inner_block_keys_ = None
        self._inner_block_edges_ns_ = None

        ts_ns = _canonicalize_timestamp_ns(train_df["timestamp"])

        self._bldg_encoder = _IntCategoryEncoder(min_dtype=np.int16).fit(
            train_df["building_id"]
        )
        self._unknown_bldg_code_ = int(self._bldg_encoder.unknown_code)

        if "site_id" in train_df.columns:
            self._site_encoder = _IntCategoryEncoder(min_dtype=np.int8).fit(
                train_df["site_id"]
            )
        else:
            self._site_encoder = _IntCategoryEncoder(min_dtype=np.int8)
        self._unknown_site_code_ = int(self._site_encoder.unknown_code)

        self._feature_dtypes_ = self._build_feature_dtypes()
        self._fit_n_rows_ = int(len(train_df))
        self._fit_key_digest_ = _compute_key_digest(train_df)

        if self.use_target_stats:
            if "meter_reading" not in train_df.columns:
                raise ValueError(
                    "train_df must contain 'meter_reading' when use_target_stats=True."
                )
            y_raw = pd.to_numeric(train_df["meter_reading"], errors="coerce").to_numpy(
                dtype=np.float64, na_value=np.nan
            )
            valid_y = np.isfinite(y_raw) & (y_raw >= 0.0)
            y_log = np.zeros(len(y_raw), dtype=np.float64)
            if valid_y.any():
                y_log[valid_y] = np.log1p(y_raw[valid_y])

            _, b_dense = self._bldg_encoder.encode_both(
                train_df["building_id"], need_dense=True
            )
            assert b_dense is not None
            n_bldg = self._bldg_encoder.n_seen

            if "site_id" in train_df.columns:
                _, s_dense = self._site_encoder.encode_both(
                    train_df["site_id"], need_dense=True
                )
                assert s_dense is not None
                n_site = self._site_encoder.n_seen
            else:
                s_dense = np.zeros(len(train_df), dtype=np.int32)
                n_site = 0

            bldg_to_site = np.full(n_bldg, n_site, dtype=np.int32)
            if n_bldg > 0 and n_site > 0:
                valid_pair = (b_dense < n_bldg) & (s_dense < n_site)
                if valid_pair.any():
                    bldg_to_site[b_dense[valid_pair]] = s_dense[valid_pair]

            epoch_hour = (ts_ns // 1_000_000_000) // 3600
            hour_i32 = (epoch_hour % 24).astype(np.int32)
            dow_i32 = (((epoch_hour // 24) + 3) % 7).astype(np.int32)
            how_i32 = dow_i32 * 24 + hour_i32

            common_kw = dict(
                n_bldg=n_bldg,
                n_site=n_site,
                bldg_to_site=bldg_to_site,
                smoothing_m=self.smoothing_m,
                smoothing_m_hour=self.smoothing_m_hour,
                smoothing_m_dow=self.smoothing_m_dow,
                smoothing_m_how=self.smoothing_m_how,
                smoothing_m_site=self.smoothing_m_site,
            )

            # Full-train inference lookup table
            self.inference_maps_ = _compute_stat_map(
                y_log, b_dense, s_dense, hour_i32, dow_i32, how_i32, valid_y, **common_kw
            )

            # Inner cross-fitted lookup tables via EXPLICIT (block_ids != b) loop
            block_ids, n_blocks = self._fit_inner_block_partition(ts_ns)
            inner_maps: list[dict[str, np.ndarray | float]] = []
            for b in range(n_blocks):
                mask = (block_ids != b) & valid_y
                inner_maps.append(
                    _compute_stat_map(
                        y_log,
                        b_dense,
                        s_dense,
                        hour_i32,
                        dow_i32,
                        how_i32,
                        mask,
                        **common_kw,
                    )
                )
            self._inner_oof_maps_ = inner_maps

        self._is_fitted_ = True
        return self

    def fit_transform_train(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on `train_df` and return inner out-of-fold transformed training features."""
        self.fit(train_df)
        return self._transform_resolved(train_df, resolved_mode="train_oof")

    def freeze_for_inference(self) -> "FeatureBuilder":
        """Strip inner OOF maps and train key digest; force inference-only mode."""
        if not self._is_fitted_:
            raise RuntimeError(
                "FeatureBuilder must be fitted before calling freeze_for_inference()."
            )
        self._inner_oof_maps_ = None
        self._inner_block_strategy_ = None
        self._inner_block_keys_ = None
        self._inner_block_edges_ns_ = None
        self._fit_key_digest_ = None
        self._fit_n_rows_ = None
        self.is_frozen_ = True
        return self

    def transform_inference(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform validation or test data strictly using full-train inference maps."""
        return self.transform(df, mode="inference")

    def transform(self, df: pd.DataFrame, mode: str = "auto") -> pd.DataFrame:
        """Transform `df` into numeric features without ever reading `meter_reading`.

        Parameters
        ----------
        df : pd.DataFrame
            Input merged DataFrame (with or without `meter_reading`).
        mode : {"auto", "train_oof", "inference"}, default "auto"
            - `"auto"`: uses `"train_oof"` iff not frozen, `allow_auto_train_match`
              is True, and the BLAKE2b digest of `(n_rows, building_id, meter,
              timestamp_epoch_sec)` matches the fitted training DataFrame;
              otherwise uses `"inference"`.
            - `"train_oof"`: requires an unfrozen builder and matching training keys.
            - `"inference"`: always uses full-train `inference_maps_`.
        """
        if not self._is_fitted_:
            raise RuntimeError("FeatureBuilder must be fitted before calling transform().")
        _require_dataframe(df, "df")
        if mode not in ("auto", "train_oof", "inference"):
            raise ValueError(
                f"Invalid mode={mode!r}. Expected one of 'auto', 'train_oof', 'inference'."
            )

        if mode == "inference":
            resolved = "inference"
        elif mode == "train_oof":
            if self.is_frozen_ or self._fit_key_digest_ is None:
                raise ValueError(
                    "Cannot call transform(..., mode='train_oof') on a frozen FeatureBuilder."
                )
            self._validate_base_columns(df)
            if len(df) != self._fit_n_rows_ or not hmac.compare_digest(
                _compute_key_digest(df), self._fit_key_digest_
            ):
                raise ValueError(
                    "mode='train_oof' requires exact fitted training keys "
                    "(row count, order, building_id, meter, timestamp_epoch_sec)."
                )
            resolved = "train_oof"
        else:
            # mode == "auto" — NEVER inspects meter_reading
            self._validate_base_columns(df)
            if (
                not self.is_frozen_
                and self.allow_auto_train_match
                and self._fit_key_digest_ is not None
                and len(df) == self._fit_n_rows_
                and hmac.compare_digest(_compute_key_digest(df), self._fit_key_digest_)
            ):
                resolved = "train_oof"
            else:
                resolved = "inference"

        return self._transform_resolved(df, resolved_mode=resolved)

    def _transform_resolved(
        self, df: pd.DataFrame, *, resolved_mode: str
    ) -> pd.DataFrame:
        self._validate_base_columns(df)
        n = len(df)
        self.last_transform_mode_ = resolved_mode

        if n == 0:
            empty_cols = {
                col: np.empty(0, dtype=np.dtype(self._feature_dtypes_[col]))
                for col in self.feature_names_
            }
            return pd.DataFrame(empty_cols, index=df.index)

        ts_ns = _canonicalize_timestamp_ns(df["timestamp"])
        epoch_hour = (ts_ns // 1_000_000_000) // 3600
        hour_i8 = (epoch_hour % 24).astype(np.int8)
        dow_i8 = (((epoch_hour // 24) + 3) % 7).astype(np.int8)

        need_bldg_dense = self.use_target_stats
        bldg_codes, b_dense = self._bldg_encoder.encode_both(
            df["building_id"], need_dense=need_bldg_dense
        )
        use_codes = _encode_primary_use_code(df)
        sqft_f32 = _series_to_clean_f32(df["square_feet"])
        air_f32 = _series_to_clean_f32(df["air_temperature"])
        dew_f32 = _series_to_clean_f32(df["dew_temperature"])

        cols: dict[str, np.ndarray] = {
            "building_id": bldg_codes,
            "primary_use_code": use_codes,
            "square_feet": sqft_f32,
            "air_temperature": air_f32,
            "dew_temperature": dew_f32,
            "hour": hour_i8,
            "dayofweek": dow_i8,
        }

        need_site_dense = self.use_target_stats
        site_codes: np.ndarray | None = None
        s_dense: np.ndarray | None = None
        if self.use_expanded_meta or need_site_dense:
            if "site_id" in df.columns:
                site_codes, s_dense = self._site_encoder.encode_both(
                    df["site_id"], need_dense=need_site_dense
                )
            else:
                s_dense = np.full(n, self._site_encoder.n_seen, dtype=np.int32)

        # C01: Expanded metadata, raw weather, and 4 canonical Task A missing flags
        if self.use_expanded_meta:
            assert site_codes is not None
            cols["site_id"] = site_codes
            sqft_f64 = sqft_f32.astype(np.float64)
            with np.errstate(invalid="ignore"):
                log_sqft = np.log1p(np.clip(sqft_f64, 0.0, None))
            cols["log_square_feet"] = _cast_finite_or_nan_f32(log_sqft)

            year_built = (
                _series_to_clean_f32(df["year_built"])
                if "year_built" in df.columns
                else np.full(n, np.nan, dtype=np.float32)
            )
            cols["year_built"] = year_built
            with np.errstate(over="ignore", invalid="ignore"):
                cols["building_age"] = _cast_finite_or_nan_f32(
                    REFERENCE_BUILDING_YEAR - year_built.astype(np.float64)
                )

            floor_count = (
                _series_to_clean_f32(df["floor_count"])
                if "floor_count" in df.columns
                else np.full(n, np.nan, dtype=np.float32)
            )
            cols["floor_count"] = floor_count
            fc_f64 = floor_count.astype(np.float64)
            valid_fc = np.isfinite(fc_f64) & (fc_f64 > 0.0) & np.isfinite(sqft_f64)
            sqft_pf = np.full(n, np.nan, dtype=np.float64)
            if valid_fc.any():
                sqft_pf[valid_fc] = sqft_f64[valid_fc] / fc_f64[valid_fc]
            cols["sqft_per_floor"] = _cast_finite_or_nan_f32(sqft_pf)

            for wcol in (
                "cloud_coverage",
                "precip_depth_1_hr",
                "sea_level_pressure",
                "wind_speed",
                "wind_direction",
            ):
                cols[wcol] = (
                    _series_to_clean_f32(df[wcol])
                    if wcol in df.columns
                    else np.full(n, np.nan, dtype=np.float32)
                )

            for flag_col in WEATHER_MISSING_FLAG_COLS:
                if flag_col in df.columns:
                    cols[flag_col] = _series_to_flag_i8(df[flag_col])
                else:
                    base_col = flag_col[: -len("_missing")]
                    if base_col in df.columns:
                        cols[flag_col] = df[base_col].isna().to_numpy(dtype=np.int8)
                    else:
                        cols[flag_col] = np.zeros(n, dtype=np.int8)

        # Shared calendar arrays for C02 / C05
        month_i8: np.ndarray | None = None
        is_weekend_i8: np.ndarray | None = None
        if self.use_calendar or self.use_operating_schedule:
            dti = pd.DatetimeIndex(ts_ns)
            month_i8 = dti.month.to_numpy(dtype=np.int8)
            is_weekend_i8 = (dow_i8 >= 5).astype(np.int8)

        # C02: Calendar & cyclic time features
        if self.use_calendar:
            assert month_i8 is not None and is_weekend_i8 is not None
            doy_i16 = dti.dayofyear.to_numpy(dtype=np.int16)
            how_i16 = (dow_i8.astype(np.int16) * 24 + hour_i8.astype(np.int16)).astype(
                np.int16, copy=False
            )
            doy_idx = doy_i16 - 1
            is_leap = np.asarray(dti.is_leap_year, dtype=bool)
            if is_leap.all():
                doy_sin = _DOY_SIN_366_LUT[doy_idx]
                doy_cos = _DOY_COS_366_LUT[doy_idx]
            elif not is_leap.any():
                doy_sin = _DOY_SIN_365_LUT[doy_idx]
                doy_cos = _DOY_COS_365_LUT[doy_idx]
            else:
                doy_sin = np.empty(n, dtype=np.float32)
                doy_cos = np.empty(n, dtype=np.float32)
                doy_sin[is_leap] = _DOY_SIN_366_LUT[doy_idx[is_leap]]
                doy_cos[is_leap] = _DOY_COS_366_LUT[doy_idx[is_leap]]
                non_leap = ~is_leap
                doy_sin[non_leap] = _DOY_SIN_365_LUT[doy_idx[non_leap]]
                doy_cos[non_leap] = _DOY_COS_365_LUT[doy_idx[non_leap]]

            m_idx = month_i8 - 1
            cols["month"] = month_i8
            cols["dayofyear"] = doy_i16
            cols["is_weekend"] = is_weekend_i8
            cols["hour_of_week"] = how_i16
            cols["hour_sin"] = _HOUR_SIN_LUT[hour_i8]
            cols["hour_cos"] = _HOUR_COS_LUT[hour_i8]
            cols["dow_sin"] = _DOW_SIN_LUT[dow_i8]
            cols["dow_cos"] = _DOW_COS_LUT[dow_i8]
            cols["doy_sin"] = doy_sin
            cols["doy_cos"] = doy_cos
            cols["month_sin"] = _MONTH_SIN_LUT[m_idx]
            cols["month_cos"] = _MONTH_COS_LUT[m_idx]

        # C03: Physical weather (reuse precomputed columns; compute missing row-wise)
        if self.use_physical_weather:
            missing_phys = [c for c in PHYSICAL_WEATHER_COLS if c not in df.columns]
            computed_phys: dict[str, np.ndarray] | None = None
            if missing_phys:
                air_f64 = _to_finite_or_nan_f64(df["air_temperature"])
                dew_f64 = _to_finite_or_nan_f64(df["dew_temperature"])
                ws_f64 = (
                    _to_finite_or_nan_f64(df["wind_speed"])
                    if "wind_speed" in df.columns
                    else np.full(n, np.nan, dtype=np.float64)
                )
                wd_f64 = (
                    _to_finite_or_nan_f64(df["wind_direction"])
                    if "wind_direction" in df.columns
                    else np.full(n, np.nan, dtype=np.float64)
                )
                computed_phys = _compute_physical_weather_arrays(
                    air_f64, dew_f64, ws_f64, wd_f64, base_temp_c=self.base_temp_c
                )
            for col in PHYSICAL_WEATHER_COLS:
                if col in df.columns:
                    cols[col] = _series_to_clean_f32(df[col])
                else:
                    assert computed_phys is not None
                    cols[col] = computed_phys[col]

        # C04: Trailing rolling weather (already validated present)
        if self.use_rolling_weather:
            for col in ROLLING_WEATHER_COLS:
                cols[col] = _series_to_clean_f32(df[col])

        # C05: Verifiable operating-schedule indicators (no country holidays, DEC-019)
        if self.use_operating_schedule:
            assert month_i8 is not None and is_weekend_i8 is not None
            is_weekday = dow_i8 < 5
            is_summer = (month_i8 >= 6) & (month_i8 <= 8)
            is_winter = (month_i8 == 12) | (month_i8 <= 2)
            cols["is_business_hour"] = (
                is_weekday & (hour_i8 >= 8) & (hour_i8 <= 17)
            ).astype(np.int8)
            cols["is_extended_work_hour"] = (
                is_weekday & (hour_i8 >= 6) & (hour_i8 <= 20)
            ).astype(np.int8)
            cols["is_night"] = ((hour_i8 < 6) | (hour_i8 >= 22)).astype(np.int8)
            cols["is_peak_cooling_hour"] = (
                (hour_i8 >= 12) & (hour_i8 <= 17)
            ).astype(np.int8)
            cols["is_summer_break_season"] = is_summer.astype(np.int8)
            cols["is_winter_season"] = is_winter.astype(np.int8)
            cols["is_edu_summer"] = (
                (use_codes == _EDUCATION_USE_CODE) & is_summer
            ).astype(np.int8)
            cols["is_office_weekend"] = (
                (use_codes == _OFFICE_USE_CODE) & (is_weekend_i8 == 1)
            ).astype(np.int8)

        # C06: Smoothed hierarchical log1p target statistics
        if self.use_target_stats:
            assert b_dense is not None and s_dense is not None
            hour_i32 = hour_i8.astype(np.int32)
            dow_i32 = dow_i8.astype(np.int32)
            how_i32 = dow_i32 * 24 + hour_i32
            n_bldg = self._bldg_encoder.n_seen

            if resolved_mode == "train_oof":
                assert self._inner_oof_maps_ is not None
                te_arrays = [np.empty(n, dtype=np.float32) for _ in range(7)]
                block_ids = self._assign_inner_blocks(ts_ns)
                for b, b_map in enumerate(self._inner_oof_maps_):
                    idx = np.flatnonzero(block_ids == b)
                    if len(idx) == 0:
                        continue
                    vals = _lookup_stat_map(
                        b_map,
                        b_dense[idx],
                        s_dense[idx],
                        hour_i32[idx],
                        dow_i32[idx],
                        how_i32[idx],
                        n_bldg=n_bldg,
                    )
                    for j in range(7):
                        te_arrays[j][idx] = vals[j]
                for col, arr in zip(TARGET_STAT_COLS, te_arrays):
                    cols[col] = arr
            else:
                assert self.inference_maps_ is not None
                vals = _lookup_stat_map(
                    self.inference_maps_,
                    b_dense,
                    s_dense,
                    hour_i32,
                    dow_i32,
                    how_i32,
                    n_bldg=n_bldg,
                )
                for col, arr in zip(TARGET_STAT_COLS, vals):
                    cols[col] = arr

        return pd.DataFrame(cols, index=df.index, copy=False)

    def get_schema(self) -> dict[str, Any]:
        """Return stable, JSON-serializable feature schema metadata."""
        return {
            "feature_names": list(self.feature_names_),
            "n_features": len(self.feature_names_),
            "dtypes": dict(self._feature_dtypes_),
            "categorical_cols": list(self.categorical_cols),
            "unknown_codes": {
                "building_id": int(self._unknown_bldg_code_),
                "site_id": int(self._unknown_site_code_),
                "primary_use_code": int(self._unknown_use_code_),
            },
            "groups": {
                "use_expanded_meta": self.use_expanded_meta,
                "use_calendar": self.use_calendar,
                "use_physical_weather": self.use_physical_weather,
                "use_rolling_weather": self.use_rolling_weather,
                "use_operating_schedule": self.use_operating_schedule,
                "use_target_stats": self.use_target_stats,
            },
            "base_temp_c": float(self.base_temp_c),
            "smoothing": {
                "smoothing_m": float(self.smoothing_m),
                "smoothing_m_hour": float(self.smoothing_m_hour),
                "smoothing_m_dow": float(self.smoothing_m_dow),
                "smoothing_m_how": float(self.smoothing_m_how),
                "smoothing_m_site": float(self.smoothing_m_site),
            },
            "allow_auto_train_match": self.allow_auto_train_match,
        }

    def __getstate__(self) -> dict[str, Any]:
        """Strip inner OOF maps and train key digest on serialization (`DEC-007`)."""
        state = self.__dict__.copy()
        for key in (
            "_inner_oof_maps_",
            "_inner_block_strategy_",
            "_inner_block_keys_",
            "_inner_block_edges_ns_",
            "_fit_key_digest_",
            "_fit_n_rows_",
        ):
            state.pop(key, None)
        state["is_frozen_"] = True
        state["last_transform_mode_"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._inner_oof_maps_ = None
        self._inner_block_strategy_ = None
        self._inner_block_keys_ = None
        self._inner_block_edges_ns_ = None
        self._fit_key_digest_ = None
        self._fit_n_rows_ = None
        self.is_frozen_ = True
        self.last_transform_mode_ = None


__all__ = [
    "BASE_COLS",
    "CALENDAR_COLS",
    "DEFAULT_BASE_TEMP_C",
    "EXPANDED_META_COLS",
    "EXPERIMENT_CONFIGS",
    "FeatureBuilder",
    "OPERATING_SCHEDULE_COLS",
    "PHYSICAL_WEATHER_COLS",
    "ROLLING_WEATHER_COLS",
    "TARGET_STAT_COLS",
    "UNKNOWN_PRIMARY_USE_CODE",
    "WEATHER_MISSING_FLAG_COLS",
    "add_weather_features",
]
