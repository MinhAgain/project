"""Đặc trưng tòa nhà, thời tiết và lịch cho ASHRAE GEPIII."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd


SELECTED_GROUPS: tuple[str, ...] = ("rolling",)
_THERMAL_COLUMNS = ("relative_humidity", "apparent_temperature", "heating_degree_hours", "cooling_degree_hours")
_WINDOW_COLUMNS = ("air_temperature", "dew_temperature", "wind_speed")
_ROLLING_COLUMNS = tuple(f"{column}_mean_{hours}h" for hours in (24, 72) for column in _WINDOW_COLUMNS)
_PROFILE_COLUMNS = ("usage_log_mean_hour_of_week", "usage_log_mean_hour", "usage_log_mean_dayofweek")
_COUNTRY_SITES = {"US": (0, 2, 3, 4, 6, 8, 9, 10, 13, 14, 15), "GB": (1, 5), "IE": (12,), "CA": (7, 11)}
_GROUP_NAMES = {"thermal", "rolling", "holidays", "profiles"}
_DEGREE_BASE_C = (65 - 32) * 5 / 9
_REQUIRED_CATEGORIES = ("building_id", "primary_use_code")
_OPTIONAL_CATEGORIES = ("site_id", "meter", "year_built_group", "floor_count_group")
_NUMERIC_COLUMNS = (
    "square_feet",
    "year_built",
    "floor_count",
    "air_temperature",
    "cloud_coverage",
    "dew_temperature",
    "precip_depth_1_hr",
    "sea_level_pressure",
    "wind_direction",
    "wind_speed",
)
_MISSING_FLAGS = tuple(f"{column}_missing" for column in _NUMERIC_COLUMNS)


def add_weather_features(
    weather_prepared: pd.DataFrame, *, groups: tuple[str, ...] | None = None,
    rolling_observations: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Bổ sung các nhóm thời tiết trước build_base.

    rolling_observations là lưới giờ Task A trước nội suy, nếu có.
    """
    groups = SELECTED_GROUPS if groups is None else groups
    if "thermal" not in groups and "rolling" not in groups:
        return weather_prepared

    out = weather_prepared.copy()
    if "thermal" in groups:
        temperature = out["air_temperature"]
        dew = out["dew_temperature"]
        vapor_pressure = 6.1094 * np.exp(17.625 * dew / (243.04 + dew))
        saturation = 6.1094 * np.exp(17.625 * temperature / (243.04 + temperature))
        out["relative_humidity"] = (100 * vapor_pressure / saturation).clip(0, 100).astype("float32")
        out["apparent_temperature"] = (temperature + 0.33 * vapor_pressure - 0.70 * out["wind_speed"] - 4).astype("float32")
        out["heating_degree_hours"] = (_DEGREE_BASE_C - temperature).clip(lower=0).astype("float32")
        out["cooling_degree_hours"] = (temperature - _DEGREE_BASE_C).clip(lower=0).astype("float32")

    if "rolling" in groups:
        key_columns = ["site_id", "timestamp"]
        if rolling_observations is None:
            hourly = out[[*key_columns, *_WINDOW_COLUMNS]].reset_index(drop=True)
            for column in _WINDOW_COLUMNS:
                flag = f"{column}_missing"
                if flag in out:
                    hourly[column] = hourly[column].mask(out[flag].to_numpy() == 1)
        else:
            hourly = out[key_columns].merge(
                rolling_observations[[*key_columns, *_WINDOW_COLUMNS]], on=key_columns,
                how="left", sort=False, validate="1:1",
            )
        hourly = hourly.sort_values(["site_id", "timestamp"])
        for hours in (24, 72):
            # [timestamp - hours, timestamp), tách site và không dùng chính giờ hiện tại.
            averages = hourly.groupby("site_id", sort=False).rolling(
                f"{hours}h", on="timestamp", closed="left", min_periods=1,
            ).mean()
            averages.index = averages.index.droplevel("site_id")
            for column in _WINDOW_COLUMNS:
                out[f"{column}_mean_{hours}h"] = averages[column].sort_index().to_numpy(dtype="float32")
    return out


@lru_cache(maxsize=24)
def _public_holidays(country: str, years: tuple[int, ...]) -> np.ndarray:
    from holidays import country_holidays

    calendar = country_holidays(country, years=years, observed=True, expand=False)
    return np.array(sorted(calendar), dtype="datetime64[D]")


def _holiday_indicator(df: pd.DataFrame) -> np.ndarray:
    dates = df["timestamp"].to_numpy(dtype="datetime64[D]")
    years = tuple((np.unique(dates.astype("datetime64[Y]")).astype(int) + 1970).tolist())
    sites = df["site_id"].to_numpy()
    holiday = np.zeros(len(df), dtype=np.int8)
    for country, site_ids in _COUNTRY_SITES.items():
        positions = np.isin(sites, site_ids)
        holiday[positions] = np.isin(dates[positions], _public_holidays(country, years))
    return holiday


def _period_codes(timestamp: pd.Series) -> np.ndarray:
    return timestamp.to_numpy(dtype="datetime64[M]").astype(np.int32)


def _meter_keys(df: pd.DataFrame) -> np.ndarray:
    return 4 * df["building_id"].to_numpy(dtype="int32") + df["meter"].to_numpy(dtype="int32")


def _profile_means(totals: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, ...]:
    """Trả profile kết hợp giờ/thứ và hai profile theo từng chiều."""
    def mean(values, sizes):
        result = np.full(values.shape, np.nan, dtype=np.float32)
        np.divide(values, sizes, out=result, where=sizes > 0)
        return result.ravel()

    return (
        mean(totals, counts),
        mean(totals.sum(axis=1), counts.sum(axis=1)),
        mean(totals.sum(axis=2), counts.sum(axis=2)),
    )


class _UsageProfile:
    def __init__(self, df: pd.DataFrame) -> None:
        timestamp = df["timestamp"]
        periods = _period_codes(timestamp)
        unique_periods = np.unique(periods)
        keys = _meter_keys(df)
        self.size = int(keys.max()) + 1
        hour = timestamp.dt.hour.to_numpy(dtype=np.int32)
        day = timestamp.dt.day_of_week.to_numpy(dtype=np.int32)
        bins = (keys * 7 + day) * 24 + hour
        usage_log = np.log1p(df["meter_reading"].to_numpy(dtype=np.float64))
        shape = (self.size, 7, 24)
        size = self.size * 168
        totals = np.bincount(bins, weights=usage_log, minlength=size).reshape(shape)
        counts = np.bincount(bins, minlength=size).reshape(shape)
        self.overall = _profile_means(totals, counts)
        self.excluding_period = {}
        for period in unique_periods:
            current = periods == period
            period_bins = bins[current]
            period_totals = np.bincount(period_bins, weights=usage_log[current], minlength=size).reshape(shape)
            period_counts = np.bincount(period_bins, minlength=size).reshape(shape)
            # Không cho target của một dòng tác động lên đặc trưng của chính dòng đó.
            self.excluding_period[period] = _profile_means(totals - period_totals, counts - period_counts)

    def transform(self, df: pd.DataFrame, hour: pd.Series, day: pd.Series) -> dict:
        periods = _period_codes(df["timestamp"])
        keys = _meter_keys(df)
        key_valid = (keys >= 0) & (keys < self.size)
        hour = hour.to_numpy(dtype=np.int32)
        day = day.to_numpy(dtype=np.int32)
        result = [np.full(len(df), np.nan, dtype=np.float32) for _ in _PROFILE_COLUMNS]
        for period in np.unique(periods):
            selected = key_valid & (periods == period)
            selected_keys = keys[selected]
            selected_hour = hour[selected]
            selected_day = day[selected]
            indexes = (
                (selected_keys * 7 + selected_day) * 24 + selected_hour,
                selected_keys * 24 + selected_hour,
                selected_keys * 7 + selected_day,
            )
            profiles = self.excluding_period.get(period, self.overall)
            for output, means, indexer in zip(result, profiles, indexes):
                output[selected] = means[indexer]
        return dict(zip(_PROFILE_COLUMNS, result))


class FeatureBuilder:
    """Chuyển bảng đã ghép của build_base thành ma trận đặc trưng số."""

    def __init__(self, *, groups: tuple[str, ...] | None = None) -> None:
        self.groups = SELECTED_GROUPS if groups is None else tuple(groups)
        if unknown := set(self.groups).difference(_GROUP_NAMES):
            raise ValueError(f"Nhóm đặc trưng không hỗ trợ: {sorted(unknown)}")
        self.categorical_cols: list[str] = list(_REQUIRED_CATEGORIES)
        self._numeric_cols: list[str] = []
        self._flag_cols: list[str] = []
        self._profile: _UsageProfile | None = None

    def fit(self, train_df: pd.DataFrame, *, profile_train: pd.DataFrame | None = None) -> FeatureBuilder:
        """Ghi nhận các cột đầu vào của train để giữ schema khi dự đoán."""
        self.categorical_cols = list(_REQUIRED_CATEGORIES) + [
            column for column in _OPTIONAL_CATEGORIES if column in train_df
        ]
        self._numeric_cols = [column for column in _NUMERIC_COLUMNS if column in train_df]
        self._flag_cols = [column for column in _MISSING_FLAGS if column in train_df]
        if "thermal" in self.groups:
            self._numeric_cols.extend(_THERMAL_COLUMNS)
        if "rolling" in self.groups:
            self._numeric_cols.extend(_ROLLING_COLUMNS)
        if "profiles" in self.groups:
            self._profile = _UsageProfile(train_df if profile_train is None else profile_train)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Giữ nguyên thứ tự dòng và index, dùng được khi thiếu meter_reading."""
        features = {}
        for column in self.categorical_cols:
            values = df.get(column)
            if values is None:
                features[column] = np.zeros(len(df), dtype=np.int32)
            else:
                # Dành mã 0 cho giá trị thiếu. Mã gốc 0 vẫn phân biệt được.
                features[column] = values.where(values.ge(0), -1).astype("int32") + 1

        for column in self._numeric_cols:
            values = df.get(column)
            features[column] = (
                np.full(len(df), np.nan, dtype=np.float32)
                if values is None
                else values.astype("float32", copy=False)
            )
        for column in self._flag_cols:
            values = df.get(column)
            features[column] = (
                np.ones(len(df), dtype=np.int8)
                if values is None
                else values.fillna(1).astype("int8", copy=False)
            )

        square_feet = df["square_feet"].astype("float32", copy=False)
        features["log_square_feet"] = np.log1p(square_feet)
        hour = df["timestamp"].dt.hour
        dayofweek = df["timestamp"].dt.day_of_week
        features["hour"] = hour.astype("int8")
        features["dayofweek"] = dayofweek.astype("int8")
        features["hour_of_week"] = (dayofweek * 24 + hour).astype("int16")
        if "holidays" in self.groups:
            features["is_public_holiday"] = _holiday_indicator(df)
        if self._profile is not None:
            features.update(self._profile.transform(df, hour, dayofweek))
        return pd.DataFrame(features, index=df.index)
