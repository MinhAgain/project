"""Task C: Kỹ thuật đặc trưng (Feature Engineering) cho bài toán ASHRAE GEPIII.

Giao diện bắt buộc theo PROJECT_CONTRACT.md (mục 5):
    add_weather_features(weather_prepared: pd.DataFrame) -> pd.DataFrame

    class FeatureBuilder:
        categorical_cols: list[str]
        def fit(self, train_df): ...              # trả self
        def transform(self, df) -> pd.DataFrame: ...

Nguyên tắc thiết kế:
- add_weather_features chạy TRƯỚC build_base và chạy được với duy nhất 1 tham số.
- Mọi đặc trưng trượt thời tiết chỉ nhìn quá khứ [t - w + 1h, ..., t] trên lưới giờ từng site.
- Thống kê mục tiêu (nhóm C05) chỉ học trong fit(), áp dụng Leave-One-Month-Out (LOMO) cho
  tập train để dòng train không thấy giá trị của chính nó hay cùng tháng; tổ hợp chưa gặp trả NaN.
- transform() trả hoàn toàn cột số (float32 / int8 / int16 / int32), giữ nguyên số dòng & thứ tự,
  cột phân loại là số nguyên không âm không NaN, không chứa meter_reading và chạy được trên test.
"""

from __future__ import annotations

import datetime as dt
from functools import partial

import numpy as np
import pandas as pd

WEATHER_RAW_COLS = [
    "air_temperature",
    "cloud_coverage",
    "dew_temperature",
    "precip_depth_1_hr",
    "sea_level_pressure",
    "wind_direction",
    "wind_speed",
]

# Bản đồ quốc gia cho 16 site (theo dữ liệu ASHRAE & giả định ghi rõ):
# - Mỹ (đã biết): 0, 2, 3, 4, 9, 14, 15
# - Anh (UK): 1, 5
# - Ireland (IE): 12
# - Canada (CA): 7, 11
# - Ẩn danh (6, 8, 10, 13): giả định Mỹ (US) do cùng múi giờ Bắc Mỹ (-5 đến -8)
SITE_COUNTRY: dict[int, str] = {
    0: "US",
    1: "UK",
    2: "US",
    3: "US",
    4: "US",
    5: "UK",
    6: "US",   # ẩn danh -> giả định Mỹ
    7: "CA",
    8: "US",   # ẩn danh -> giả định Mỹ
    9: "US",
    10: "US",  # ẩn danh -> giả định Mỹ
    11: "CA",
    12: "IE",
    13: "US",  # ẩn danh -> giả định Mỹ
    14: "US",
    15: "US",
}

# Cấu hình mặc định đã chốt theo tổ hợp thắng cuộc C06b (rmsle = 0.864957, 44 đặc trưng)
DEFAULT_WEATHER_CFG = {
    "use_physics": True,
    "rolling_windows": (24, 72),
    "use_dynamics": True,
}
DEFAULT_BUILDER_CFG = {
    "use_holidays": True,
    "use_target_stats": False,
    "use_interactions": True,
    "use_cyclical_doy": True,
}

# Nhiệt độ cơ sở tính độ giờ sưởi/làm mát chuẩn ASHRAE (65°F ≈ 18.3°C)
ASHRAE_BASE_TEMP_C = 18.3


# =============================================================================
# 1. Lịch ngày lễ chính thức theo quốc gia (US, UK, IE, CA) bằng Python thuần
# =============================================================================

def _easter_sunday(year: int) -> dt.date:
    """Thuật toán Gregorian tính ngày Chủ Nhật Phục Sinh."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """Trả về ngày thứ `weekday` (0=T2..6=CN) lần thứ `n` trong tháng."""
    first = dt.date(year, month, 1)
    delta = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=delta + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    """Trả về ngày thứ `weekday` cuối cùng trong tháng."""
    if month == 12:
        last = dt.date(year, 12, 31)
    else:
        last = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
    delta = (last.weekday() - weekday) % 7
    return last - dt.timedelta(days=delta)


def _add_observed(dates: set[dt.date], d: dt.date, *, us_rule: bool = True) -> None:
    """Thêm ngày lễ chính và ngày nghỉ bù nếu rơi vào cuối tuần."""
    dates.add(d)
    if d.weekday() == 5:  # Thứ 7
        dates.add(d - dt.timedelta(days=1) if us_rule else d + dt.timedelta(days=2))
    elif d.weekday() == 6:  # Chủ Nhật
        dates.add(d + dt.timedelta(days=1))


def get_country_holidays(country: str, years: tuple[int, ...] = (2016, 2017, 2018)) -> set[dt.date]:
    """Sinh tập ngày lễ chính thức (gồm ngày nghỉ bù) cho US, UK, IE, CA."""
    out: set[dt.date] = set()
    for y in years:
        easter = _easter_sunday(y)
        good_friday = easter - dt.timedelta(days=2)
        easter_mon = easter + dt.timedelta(days=1)

        if country == "US":
            _add_observed(out, dt.date(y, 1, 1), us_rule=True)          # New Year's Day
            out.add(_nth_weekday(y, 1, 0, 3))                           # MLK Jr. Day
            out.add(_nth_weekday(y, 2, 0, 3))                           # Presidents' Day
            out.add(_last_weekday(y, 5, 0))                             # Memorial Day
            _add_observed(out, dt.date(y, 7, 4), us_rule=True)          # Independence Day
            out.add(_nth_weekday(y, 9, 0, 1))                           # Labor Day
            out.add(_nth_weekday(y, 10, 0, 2))                          # Columbus Day
            _add_observed(out, dt.date(y, 11, 11), us_rule=True)        # Veterans Day
            thanksgiving = _nth_weekday(y, 11, 3, 4)                    # Thanksgiving (4th Thu)
            out.add(thanksgiving)
            out.add(thanksgiving + dt.timedelta(days=1))                # Day after Thanksgiving
            out.add(dt.date(y, 12, 24))                                 # Christmas Eve
            _add_observed(out, dt.date(y, 12, 25), us_rule=True)        # Christmas Day
        elif country == "UK":
            _add_observed(out, dt.date(y, 1, 1), us_rule=False)         # New Year's Day
            out.add(good_friday)
            out.add(easter_mon)
            out.add(_nth_weekday(y, 5, 0, 1))                           # Early May Bank Holiday
            out.add(_last_weekday(y, 5, 0))                             # Spring Bank Holiday
            out.add(_last_weekday(y, 8, 0))                             # Summer Bank Holiday
            # Christmas & Boxing Day (+ nghỉ bù nếu trùng T7/CN)
            xmas = dt.date(y, 12, 25)
            boxing = dt.date(y, 12, 26)
            out.update({xmas, boxing})
            if xmas.weekday() == 5:
                out.update({dt.date(y, 12, 27), dt.date(y, 12, 28)})
            elif xmas.weekday() == 6:
                out.update({dt.date(y, 12, 27)})
            elif boxing.weekday() == 5:
                out.add(dt.date(y, 12, 28))
        elif country == "IE":
            _add_observed(out, dt.date(y, 1, 1), us_rule=False)         # New Year's Day
            _add_observed(out, dt.date(y, 3, 17), us_rule=False)        # St Patrick's Day
            out.add(easter_mon)
            out.add(_nth_weekday(y, 5, 0, 1))                           # May Day
            out.add(_nth_weekday(y, 6, 0, 1))                           # June Bank Holiday
            out.add(_nth_weekday(y, 8, 0, 1))                           # August Bank Holiday
            out.add(_last_weekday(y, 10, 0))                            # October Bank Holiday
            out.update({dt.date(y, 12, 25), dt.date(y, 12, 26)})
            if dt.date(y, 12, 25).weekday() in (5, 6):
                out.add(dt.date(y, 12, 27))
        elif country == "CA":
            _add_observed(out, dt.date(y, 1, 1), us_rule=False)         # New Year's Day
            out.add(_nth_weekday(y, 2, 0, 3))                           # Family Day (Ontario)
            out.add(good_friday)
            # Victoria Day: Thứ 2 ngay trước 25/5
            may24 = dt.date(y, 5, 24)
            out.add(may24 - dt.timedelta(days=may24.weekday()))
            _add_observed(out, dt.date(y, 7, 1), us_rule=False)         # Canada Day
            out.add(_nth_weekday(y, 8, 0, 1))                           # Civic Holiday
            out.add(_nth_weekday(y, 9, 0, 1))                           # Labour Day
            out.add(_nth_weekday(y, 10, 0, 2))                          # Thanksgiving (CA)
            out.add(dt.date(y, 11, 11))                                 # Remembrance Day
            out.update({dt.date(y, 12, 25), dt.date(y, 12, 26)})
            if dt.date(y, 12, 25).weekday() in (5, 6):
                out.add(dt.date(y, 12, 27))
        else:
            raise ValueError(f"Unknown country code: {country}")
    return out


# =============================================================================
# 2. Hàm add_weather_features(weather_prepared) -> pd.DataFrame (chạy trước build_base)
# =============================================================================

def add_weather_features(
    weather_prepared: pd.DataFrame,
    *,
    use_physics: bool | None = None,
    rolling_windows: tuple[int, ...] | None = None,
    use_dynamics: bool | None = None,
) -> pd.DataFrame:
    """Tạo đặc trưng thời tiết theo site TRƯỚC khi gọi common.build_base.

    Chạy được chỉ với MỘT tham số: `add_weather_features(weather_prepared)`.
    Khi không truyền cờ tùy chọn, dùng cấu hình mặc định `DEFAULT_WEATHER_CFG`
    đã chốt từ ablation Task C.
    """
    do_physics = DEFAULT_WEATHER_CFG["use_physics"] if use_physics is None else use_physics
    windows = DEFAULT_WEATHER_CFG["rolling_windows"] if rolling_windows is None else tuple(rolling_windows)
    do_dynamics = DEFAULT_WEATHER_CFG["use_dynamics"] if use_dynamics is None else use_dynamics

    out = weather_prepared.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
    assert not out.duplicated(subset=["site_id", "timestamp"]).any(), (
        "weather_prepared có khóa (site_id, timestamp) bị trùng!"
    )

    T = out["air_temperature"].to_numpy(dtype=np.float64)
    Td = out["dew_temperature"].to_numpy(dtype=np.float64)
    ws = out["wind_speed"].to_numpy(dtype=np.float64)

    # Nhóm C02: Đặc trưng vật lý nhiệt ẩm (độ ẩm tương đối, nhiệt độ cảm nhận, HDD, CDD)
    if do_physics:
        with np.errstate(over="ignore", invalid="ignore"):
            rh = 100.0 * np.exp((17.625 * Td) / (243.04 + Td) - (17.625 * T) / (243.04 + T))
            rh = np.clip(rh, 0.0, 100.0)
            # Australian BOM Apparent Temperature (mượt trên mọi khoảng nhiệt độ nóng/lạnh)
            e_vapor = (rh / 100.0) * 6.105 * np.exp((17.27 * T) / (237.7 + T))
            feels_like = T + 0.33 * e_vapor - 0.70 * ws - 4.00

        out["relative_humidity"] = rh.astype(np.float32)
        out["feels_like"] = feels_like.astype(np.float32)
        out["hdd"] = np.maximum(ASHRAE_BASE_TEMP_C - T, 0.0).astype(np.float32)
        out["cdd"] = np.maximum(T - ASHRAE_BASE_TEMP_C, 0.0).astype(np.float32)

    # Nhóm C03: Thống kê trượt quá khứ theo site (CHỈ nhìn quá khứ [t - w + 1h, ..., t])
    if windows:
        grp = out.groupby("site_id", sort=False)
        for w in windows:
            w_int = int(w)
            roll_t = grp["air_temperature"].rolling(window=w_int, min_periods=1)
            out[f"air_temp_mean_{w_int}h"] = roll_t.mean().reset_index(level=0, drop=True).astype(np.float32)
            out[f"air_temp_min_{w_int}h"] = roll_t.min().reset_index(level=0, drop=True).astype(np.float32)
            out[f"air_temp_max_{w_int}h"] = roll_t.max().reset_index(level=0, drop=True).astype(np.float32)

            roll_d = grp["dew_temperature"].rolling(window=w_int, min_periods=1)
            out[f"dew_temp_mean_{w_int}h"] = roll_d.mean().reset_index(level=0, drop=True).astype(np.float32)

    # Nhóm ý tưởng C07: Động lực biến thiên nhiệt độ quá khứ & độ chênh điểm sương
    if do_dynamics:
        grp = out.groupby("site_id", sort=False)
        out["dew_depression"] = (T - Td).astype(np.float32)
        out["air_temp_diff_1h"] = grp["air_temperature"].diff(1).fillna(0.0).astype(np.float32)
        out["air_temp_diff_24h"] = grp["air_temperature"].diff(24).fillna(0.0).astype(np.float32)
        mean24 = (
            out["air_temp_mean_24h"].to_numpy(dtype=np.float32)
            if "air_temp_mean_24h" in out.columns
            else grp["air_temperature"].rolling(window=24, min_periods=1).mean().reset_index(level=0, drop=True).to_numpy(dtype=np.float32)
        )
        out["air_temp_minus_mean24"] = (out["air_temperature"].to_numpy(dtype=np.float32) - mean24).astype(np.float32)

    return out


# =============================================================================
# 3. Lớp FeatureBuilder (đúng giao diện mục 5, hỗ trợ LOMO chống rò rỉ cho C05)
# =============================================================================

# Danh sách tên cột thời tiết mở rộng có thể sinh bởi add_weather_features
EXTRA_WEATHER_PREFIXES = (
    "relative_humidity",
    "feels_like",
    "hdd",
    "cdd",
    "air_temp_mean_",
    "air_temp_min_",
    "air_temp_max_",
    "dew_temp_mean_",
    "dew_depression",
    "air_temp_diff_",
    "air_temp_minus_",
)


class FeatureBuilder:
    """Bộ tạo đặc trưng chuẩn cho toàn bộ pipeline Task C & Task D.

    Khởi tạo không cần tham số (`FeatureBuilder()`) để tái tạo đúng cấu hình đã chốt.
    """

    categorical_cols: list[str] = ["building_id", "site_id", "primary_use_code"]

    def __init__(
        self,
        *,
        use_holidays: bool | None = None,
        use_target_stats: bool | None = None,
        use_interactions: bool | None = None,
        use_cyclical_doy: bool | None = None,
    ) -> None:
        self.use_holidays = DEFAULT_BUILDER_CFG["use_holidays"] if use_holidays is None else use_holidays
        self.use_target_stats = (
            DEFAULT_BUILDER_CFG["use_target_stats"] if use_target_stats is None else use_target_stats
        )
        self.use_interactions = (
            DEFAULT_BUILDER_CFG["use_interactions"] if use_interactions is None else use_interactions
        )
        self.use_cyclical_doy = (
            DEFAULT_BUILDER_CFG["use_cyclical_doy"] if use_cyclical_doy is None else use_cyclical_doy
        )

        self.categorical_cols = ["building_id", "site_id", "primary_use_code"]
        self._weather_cols: list[str] = []
        self._extra_weather_cols: list[str] = []
        self._missing_cols: list[str] = []

        # Trạng thái học từ fit() cho nhóm C05 (chỉ lưu bảng tổng hợp gọn nhẹ ~10 MB)
        self._max_bid: int = 0
        self._train_sig: tuple | None = None
        self._bm_sum: np.ndarray | None = None
        self._bm_sq: np.ndarray | None = None
        self._bm_cnt: np.ndarray | None = None
        self._bm_mo_sum: np.ndarray | None = None
        self._bm_mo_sq: np.ndarray | None = None
        self._bm_mo_cnt: np.ndarray | None = None

        self._bmh_sum: np.ndarray | None = None
        self._bmh_sq: np.ndarray | None = None
        self._bmh_cnt: np.ndarray | None = None
        self._bmh_mo_sum: np.ndarray | None = None
        self._bmh_mo_sq: np.ndarray | None = None
        self._bmh_mo_cnt: np.ndarray | None = None

        self._bmd_sum: np.ndarray | None = None
        self._bmd_cnt: np.ndarray | None = None
        self._bmd_mo_sum: np.ndarray | None = None
        self._bmd_mo_cnt: np.ndarray | None = None

        self._holiday_lookup: dict[int, set[int]] | None = None

    @staticmethod
    def _df_signature(df: pd.DataFrame) -> tuple:
        """Dấu vân tay gọn nhẹ (<1ms) nhận diện chính xác train_df (KHÔNG dùng meter_reading)."""
        n = len(df)
        if n == 0:
            return (0,)
        idx = np.unique(np.linspace(0, n - 1, min(n, 64), dtype=np.int64))
        bids = df["building_id"].to_numpy()
        ts = pd.to_datetime(df["timestamp"]).astype("int64").to_numpy()
        return (
            n,
            int(bids.sum()),
            tuple(int(x) for x in bids[idx]),
            tuple(int(x) for x in ts[idx]),
        )

    def _fit_target_stats(self, train_df: pd.DataFrame) -> None:
        """Học bảng tổng & đếm log1p(meter_reading) trên train_df cho LOMO & validation/test."""
        bids = train_df["building_id"].to_numpy(dtype=np.int32)
        meters = train_df["meter"].to_numpy(dtype=np.int32)
        ts = pd.to_datetime(train_df["timestamp"])
        months = ts.dt.month.to_numpy(dtype=np.int32)      # 1..12
        hours = ts.dt.hour.to_numpy(dtype=np.int32)        # 0..23
        dows = ts.dt.day_of_week.to_numpy(dtype=np.int32)  # 0..6
        y = np.log1p(np.maximum(train_df["meter_reading"].to_numpy(dtype=np.float64), 0.0))
        y2 = y * y

        max_bid = int(bids.max()) + 1 if len(bids) > 0 else 1
        self._max_bid = max_bid
        self._train_sig = self._df_signature(train_df)

        # 1. Cấp (building_id, meter, month) -> gộp sang (building_id, meter)
        n_bm_mo = max_bid * 4 * 13
        flat_bm_mo = (bids * 4 + meters) * 13 + months
        bm_mo_cnt = np.bincount(flat_bm_mo, minlength=n_bm_mo).reshape(max_bid, 4, 13).astype(np.int32)
        bm_mo_sum = np.bincount(flat_bm_mo, weights=y, minlength=n_bm_mo).reshape(max_bid, 4, 13)
        bm_mo_sq = np.bincount(flat_bm_mo, weights=y2, minlength=n_bm_mo).reshape(max_bid, 4, 13)
        self._bm_mo_cnt, self._bm_mo_sum, self._bm_mo_sq = bm_mo_cnt, bm_mo_sum, bm_mo_sq
        self._bm_cnt = bm_mo_cnt.sum(axis=2)
        self._bm_sum = bm_mo_sum.sum(axis=2)
        self._bm_sq = bm_mo_sq.sum(axis=2)

        # 2. Cấp (building_id, meter, month, hour) -> gộp sang (building_id, meter, hour)
        n_bmh_mo = max_bid * 4 * 13 * 24
        flat_bmh_mo = ((bids * 4 + meters) * 13 + months) * 24 + hours
        bmh_mo_cnt = np.bincount(flat_bmh_mo, minlength=n_bmh_mo).reshape(max_bid, 4, 13, 24).astype(np.int32)
        bmh_mo_sum = np.bincount(flat_bmh_mo, weights=y, minlength=n_bmh_mo).reshape(max_bid, 4, 13, 24)
        bmh_mo_sq = np.bincount(flat_bmh_mo, weights=y2, minlength=n_bmh_mo).reshape(max_bid, 4, 13, 24)
        self._bmh_mo_cnt, self._bmh_mo_sum, self._bmh_mo_sq = bmh_mo_cnt, bmh_mo_sum, bmh_mo_sq
        self._bmh_cnt = bmh_mo_cnt.sum(axis=2)
        self._bmh_sum = bmh_mo_sum.sum(axis=2)
        self._bmh_sq = bmh_mo_sq.sum(axis=2)

        # 3. Cấp (building_id, meter, month, dow) -> gộp sang (building_id, meter, dow)
        n_bmd_mo = max_bid * 4 * 13 * 7
        flat_bmd_mo = ((bids * 4 + meters) * 13 + months) * 7 + dows
        bmd_mo_cnt = np.bincount(flat_bmd_mo, minlength=n_bmd_mo).reshape(max_bid, 4, 13, 7).astype(np.int32)
        bmd_mo_sum = np.bincount(flat_bmd_mo, weights=y, minlength=n_bmd_mo).reshape(max_bid, 4, 13, 7)
        self._bmd_mo_cnt, self._bmd_mo_sum = bmd_mo_cnt, bmd_mo_sum
        self._bmd_cnt = bmd_mo_cnt.sum(axis=2)
        self._bmd_sum = bmd_mo_sum.sum(axis=2)

    def _transform_target_stats(
        self, df: pd.DataFrame, ts: pd.Series, hours: np.ndarray, dows: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Tra cứu thống kê mục tiêu (LOMO cho train_df để chống rò rỉ; full-train cho val/test)."""
        n = len(df)
        out = {
            "bm_log_mean": np.full(n, np.nan, dtype=np.float32),
            "bm_log_std": np.full(n, np.nan, dtype=np.float32),
            "bm_hour_log_mean": np.full(n, np.nan, dtype=np.float32),
            "bm_hour_log_std": np.full(n, np.nan, dtype=np.float32),
            "bm_dow_log_mean": np.full(n, np.nan, dtype=np.float32),
        }
        if self._bm_cnt is None or n == 0:
            return out

        bids = df["building_id"].to_numpy(dtype=np.int32)
        meters = df["meter"].to_numpy(dtype=np.int32)
        in_bounds = (bids >= 0) & (bids < self._max_bid) & (meters >= 0) & (meters < 4)
        if not in_bounds.any():
            return out

        b_ok = bids[in_bounds]
        m_ok = meters[in_bounds]
        h_ok = hours[in_bounds].astype(np.int32)
        d_ok = dows[in_bounds].astype(np.int32)

        is_train_self = (self._train_sig is not None) and (self._df_signature(df) == self._train_sig)

        if is_train_self:
            # Leave-One-Month-Out: dòng tháng m chỉ dùng thống kê từ các tháng m' != m trong train
            mo_ok = ts.dt.month.to_numpy(dtype=np.int32)[in_bounds]
            bm_c = self._bm_cnt[b_ok, m_ok] - self._bm_mo_cnt[b_ok, m_ok, mo_ok]
            bm_s = self._bm_sum[b_ok, m_ok] - self._bm_mo_sum[b_ok, m_ok, mo_ok]
            bm_q = self._bm_sq[b_ok, m_ok] - self._bm_mo_sq[b_ok, m_ok, mo_ok]

            bmh_c = self._bmh_cnt[b_ok, m_ok, h_ok] - self._bmh_mo_cnt[b_ok, m_ok, mo_ok, h_ok]
            bmh_s = self._bmh_sum[b_ok, m_ok, h_ok] - self._bmh_mo_sum[b_ok, m_ok, mo_ok, h_ok]
            bmh_q = self._bmh_sq[b_ok, m_ok, h_ok] - self._bmh_mo_sq[b_ok, m_ok, mo_ok, h_ok]

            bmd_c = self._bmd_cnt[b_ok, m_ok, d_ok] - self._bmd_mo_cnt[b_ok, m_ok, mo_ok, d_ok]
            bmd_s = self._bmd_sum[b_ok, m_ok, d_ok] - self._bmd_mo_sum[b_ok, m_ok, mo_ok, d_ok]
        else:
            # Validation hoặc Test: dùng toàn bộ bảng học từ train_df (KHÔNG chạm meter_reading!)
            bm_c = self._bm_cnt[b_ok, m_ok]
            bm_s = self._bm_sum[b_ok, m_ok]
            bm_q = self._bm_sq[b_ok, m_ok]

            bmh_c = self._bmh_cnt[b_ok, m_ok, h_ok]
            bmh_s = self._bmh_sum[b_ok, m_ok, h_ok]
            bmh_q = self._bmh_sq[b_ok, m_ok, h_ok]

            bmd_c = self._bmd_cnt[b_ok, m_ok, d_ok]
            bmd_s = self._bmd_sum[b_ok, m_ok, d_ok]

        with np.errstate(divide="ignore", invalid="ignore"):
            bm_mean = np.where(bm_c > 0, bm_s / bm_c, np.nan)
            bm_var = np.where(bm_c >= 2, np.maximum(0.0, bm_q / bm_c - bm_mean * bm_mean), np.nan)
            bm_std = np.sqrt(bm_var)

            bmh_mean = np.where(bmh_c > 0, bmh_s / bmh_c, np.nan)
            bmh_var = np.where(bmh_c >= 2, np.maximum(0.0, bmh_q / bmh_c - bmh_mean * bmh_mean), np.nan)
            bmh_std = np.sqrt(bmh_var)

            bmd_mean = np.where(bmd_c > 0, bmd_s / bmd_c, np.nan)

        out["bm_log_mean"][in_bounds] = bm_mean.astype(np.float32)
        out["bm_log_std"][in_bounds] = bm_std.astype(np.float32)
        out["bm_hour_log_mean"][in_bounds] = bmh_mean.astype(np.float32)
        out["bm_hour_log_std"][in_bounds] = bmh_std.astype(np.float32)
        out["bm_dow_log_mean"][in_bounds] = bmd_mean.astype(np.float32)
        return out

    def _compute_holidays(self, site_ids: np.ndarray, ts: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        """Tính cờ ngày lễ theo quốc gia từng site (hỗ trợ mọi năm 2016–2018+)."""
        years = tuple(sorted(int(y) for y in ts.dt.year.unique()))
        # Mã hóa ngày thành số nguyên YYYYMMDD để kiểm tra tập hợp cực nhanh bằng np.isin
        date_int = (
            ts.dt.year.to_numpy(dtype=np.int32) * 10000
            + ts.dt.month.to_numpy(dtype=np.int32) * 100
            + ts.dt.day.to_numpy(dtype=np.int32)
        )
        country_cache: dict[str, np.ndarray] = {}
        for ctry in ("US", "UK", "IE", "CA"):
            hdates = get_country_holidays(ctry, years)
            country_cache[ctry] = np.array(
                [d.year * 10000 + d.month * 100 + d.day for d in hdates], dtype=np.int32
            )

        is_hol = np.zeros(len(site_ids), dtype=np.int8)
        for ctry, h_arr in country_cache.items():
            sites_in_ctry = [s for s, c in SITE_COUNTRY.items() if c == ctry]
            sel = np.isin(site_ids, sites_in_ctry)
            if sel.any():
                is_hol[sel] = np.isin(date_int[sel], h_arr).astype(np.int8)

        is_wknd = (ts.dt.day_of_week.to_numpy(dtype=np.int8) >= 5).astype(np.int8)
        is_wknd_or_hol = np.maximum(is_wknd, is_hol).astype(np.int8)
        return is_hol, is_wknd_or_hol

    def fit(self, train_df: pd.DataFrame) -> "FeatureBuilder":
        """Học danh sách cột nhất quán và (nếu bật C05) bảng thống kê mục tiêu trên train_df."""
        self._weather_cols = [c for c in WEATHER_RAW_COLS if c in train_df.columns]
        self._extra_weather_cols = sorted(
            c for c in train_df.columns if c.startswith(EXTRA_WEATHER_PREFIXES)
        )
        self._missing_cols = sorted(c for c in train_df.columns if c.endswith("_missing"))

        if self.use_target_stats:
            if "meter_reading" not in train_df.columns:
                raise ValueError("use_target_stats=True yêu cầu train_df có cột meter_reading!")
            self._fit_target_stats(train_df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Biến đổi train hoặc test thành ma trận đặc trưng hoàn toàn số (float32 / int)."""
        weather_cols = (
            self._weather_cols
            if self._weather_cols
            else [c for c in WEATHER_RAW_COLS if c in df.columns]
        )
        extra_weather_cols = (
            self._extra_weather_cols
            if self._extra_weather_cols
            else sorted(c for c in df.columns if c.startswith(EXTRA_WEATHER_PREFIXES))
        )
        missing_cols = (
            self._missing_cols
            if self._missing_cols
            else sorted(c for c in df.columns if c.endswith("_missing"))
        )

        # Kiểm tra cột phân loại: số nguyên không âm, 0 NaN
        for cat in self.categorical_cols:
            s = df[cat]
            if s.isna().any():
                raise ValueError(f"Cột phân loại {cat!r} chứa NaN!")
            if (s.to_numpy() < 0).any():
                raise ValueError(f"Cột phân loại {cat!r} chứa giá trị âm!")

        ts = pd.to_datetime(df["timestamp"])
        hour = ts.dt.hour.to_numpy(dtype=np.int8)
        dayofweek = ts.dt.day_of_week.to_numpy(dtype=np.int8)
        hour_of_week = (dayofweek.astype(np.int16) * np.int16(24) + hour.astype(np.int16)).astype(
            np.int16
        )

        sqft = df["square_feet"].to_numpy(dtype=np.int32)
        log_sqft = np.log1p(sqft.astype(np.float64)).astype(np.float32)
        yb = df["year_built"].to_numpy(dtype=np.float32)
        fc = df["floor_count"].to_numpy(dtype=np.float32)
        sids = df["site_id"].to_numpy(dtype=np.int8)

        cols: dict[str, np.ndarray] = {
            "building_id": df["building_id"].to_numpy(dtype=np.int16),
            "site_id": sids,
            "primary_use_code": df["primary_use_code"].to_numpy(dtype=np.int8),
            "square_feet": sqft,
            "log_square_feet": log_sqft,
            "year_built": yb,
            "floor_count": fc,
            "hour": hour,
            "dayofweek": dayofweek,
            "hour_of_week": hour_of_week,
        }

        for c in weather_cols:
            cols[c] = df[c].to_numpy(dtype=np.float32)

        for c in missing_cols:
            cols[c] = (
                df[c].to_numpy(dtype=np.int8)
                if c in df.columns
                else np.zeros(len(df), dtype=np.int8)
            )

        for c in extra_weather_cols:
            cols[c] = (
                df[c].to_numpy(dtype=np.float32)
                if c in df.columns
                else np.full(len(df), np.nan, dtype=np.float32)
            )

        if self.use_holidays:
            is_hol, is_wknd_hol = self._compute_holidays(sids, ts)
            cols["is_holiday"] = is_hol
            cols["is_weekend_or_holiday"] = is_wknd_hol

        if self.use_interactions:
            safe_fc = np.where(np.isfinite(fc) & (fc > 0), fc, np.nan)
            with np.errstate(divide="ignore", invalid="ignore"):
                sqft_per_floor = np.log1p(sqft.astype(np.float64) / safe_fc).astype(np.float32)
            cols["log_sqft_per_floor"] = sqft_per_floor
            cols["building_age"] = (np.float32(2016.0) - yb).astype(np.float32)
            cols["is_weekend"] = (dayofweek >= 5).astype(np.int8)

        if self.use_cyclical_doy:
            # Mã hóa mùa vụ mượt bằng sin/cos ngày trong năm (tránh gãy ở tháng khuyết của CV)
            doy = ts.dt.day_of_year.to_numpy(dtype=np.float64)
            angle = 2.0 * np.pi * (doy - 1.0) / 365.25
            cols["sin_doy"] = np.sin(angle).astype(np.float32)
            cols["cos_doy"] = np.cos(angle).astype(np.float32)

        if self.use_target_stats:
            tstats = self._transform_target_stats(df, ts, hour, dayofweek)
            cols.update(tstats)

        X = pd.DataFrame(cols, index=df.index)
        assert len(X) == len(df), "FeatureBuilder.transform làm thay đổi số dòng!"
        return X


# =============================================================================
# 4. Danh mục ablation Task C (dùng bởi scripts/task_C.py)
# =============================================================================

def _make_builder_cls(**kwargs) -> type[FeatureBuilder]:
    """Tạo lớp con động kế thừa FeatureBuilder với cấu hình cố định để truyền vào run_cv."""
    class ConfiguredFeatureBuilder(FeatureBuilder):
        def __init__(self) -> None:
            super().__init__(**kwargs)

    return ConfiguredFeatureBuilder


def get_ablation_config(exp_id: str) -> dict:
    """Trả về cấu hình từng thí nghiệm ablation Task C (C01–C08)."""
    v1_weather = dict(use_physics=False, rolling_windows=(), use_dynamics=False)
    v1_builder = dict(use_holidays=False, use_target_stats=False, use_interactions=False, use_cyclical_doy=False)

    registry: dict[str, dict] = {
        "C01": {
            "description": "v1: building + weather (+ _missing) + log1p(sqft) + hour/dow/hour_of_week",
            "use_add_weather": True,
            "weather_kwargs": v1_weather,
            "feature_cls": _make_builder_cls(**v1_builder),
            "compare_against": "C00",
        },
        "C02": {
            "description": "C01 + weather physics (relative_humidity, feels_like, hdd, cdd)",
            "use_add_weather": True,
            "weather_kwargs": dict(use_physics=True, rolling_windows=(), use_dynamics=False),
            "feature_cls": _make_builder_cls(**v1_builder),
            "compare_against": "C01",
        },
        "C03a": {
            "description": "C01 + past-only weather rolling 24h & 72h (mean/min/max temp, mean dew)",
            "use_add_weather": True,
            "weather_kwargs": dict(use_physics=False, rolling_windows=(24, 72), use_dynamics=False),
            "feature_cls": _make_builder_cls(**v1_builder),
            "compare_against": "C01",
        },
        "C03b": {
            "description": "C01 + past-only weather rolling 24h, 72h & 168h (7d)",
            "use_add_weather": True,
            "weather_kwargs": dict(use_physics=False, rolling_windows=(24, 72, 168), use_dynamics=False),
            "feature_cls": _make_builder_cls(**v1_builder),
            "compare_against": "C01",
        },
        "C04": {
            "description": "C01 + country public holidays (US/UK/IE/CA, anon sites assumed US)",
            "use_add_weather": True,
            "weather_kwargs": v1_weather,
            "feature_cls": _make_builder_cls(use_holidays=True, use_target_stats=False, use_interactions=False, use_cyclical_doy=False),
            "compare_against": "C01",
        },
        "C05": {
            "description": "C01 + leak-free LOMO log1p(meter_reading) stats by building x meter x hour/dow",
            "use_add_weather": True,
            "weather_kwargs": v1_weather,
            "feature_cls": _make_builder_cls(use_holidays=False, use_target_stats=True, use_interactions=False, use_cyclical_doy=False),
            "compare_against": "C01",
        },
        # Ý tưởng bổ sung (tối đa 3 thí nghiệm)
        "C07": {
            "description": "Extra 1: C01 + weather dynamics (1h/24h temp diff, dew depression) & bldg ratios",
            "use_add_weather": True,
            "weather_kwargs": dict(use_physics=False, rolling_windows=(), use_dynamics=True),
            "feature_cls": _make_builder_cls(use_holidays=False, use_target_stats=False, use_interactions=True, use_cyclical_doy=False),
            "compare_against": "C01",
        },
        "C08": {
            "description": "Extra 2: C01 + smooth cyclical day-of-year (sin_doy, cos_doy instead of raw month)",
            "use_add_weather": True,
            "weather_kwargs": v1_weather,
            "feature_cls": _make_builder_cls(use_holidays=False, use_target_stats=False, use_interactions=False, use_cyclical_doy=True),
            "compare_against": "C01",
        },
        "C06": {
            "description": "Combined accepted (C01 + C03a rolling 24/72h + C07 dynamics/ratios + C08 sin/cos doy)",
            "use_add_weather": True,
            "weather_kwargs": dict(use_physics=False, rolling_windows=(24, 72), use_dynamics=True),
            "feature_cls": _make_builder_cls(use_holidays=False, use_target_stats=False, use_interactions=True, use_cyclical_doy=True),
            "compare_against": "C01",
        },
        "C06b": {
            "description": "Combined extended (C06 + C02 weather physics + C04 country holidays)",
            "use_add_weather": True,
            "weather_kwargs": dict(use_physics=True, rolling_windows=(24, 72), use_dynamics=True),
            "feature_cls": _make_builder_cls(use_holidays=True, use_target_stats=False, use_interactions=True, use_cyclical_doy=True),
            "compare_against": "C01",
        },
    }
    if exp_id not in registry:
        raise ValueError(f"exp_id={exp_id!r} chưa có trong registry Task C: {sorted(registry)}")
    return registry[exp_id]


def run_feature_unit_tests() -> None:
    """Kiểm thử toàn diện: chống rò rỉ C05, không nhìn tương lai C03, ngày lễ C04, chạy được trên test."""
    # 1. Test C03: chỉ nhìn quá khứ (đổi tương lai không ảnh hưởng quá khứ!)
    ts = pd.date_range("2016-01-01 00:00", periods=100, freq="h")
    w1 = pd.DataFrame(
        {
            "site_id": 0,
            "timestamp": ts,
            "air_temperature": np.linspace(10.0, 30.0, 100),
            "dew_temperature": np.linspace(5.0, 15.0, 100),
            "cloud_coverage": 2.0,
            "precip_depth_1_hr": 0.0,
            "sea_level_pressure": 1015.0,
            "wind_direction": 180.0,
            "wind_speed": 3.0,
        }
    )
    w2 = w1.copy()
    w2.loc[60:, "air_temperature"] = 99.0  # biến đổi tương lai sau giờ 60
    f1 = add_weather_features(w1, use_physics=True, rolling_windows=(24, 72), use_dynamics=True)
    f2 = add_weather_features(w2, use_physics=True, rolling_windows=(24, 72), use_dynamics=True)
    pd.testing.assert_frame_equal(f1.iloc[:60], f2.iloc[:60])
    assert ((f1["relative_humidity"] >= 0) & (f1["relative_humidity"] <= 100)).all()

    # 2. Test C05: chống rò rỉ tuyệt đối trên train (LOMO) và trên val/test
    rows = []
    for mo in (1, 2, 3):
        t_mo = pd.date_range(f"2016-{mo:02d}-01 00:00", periods=48, freq="h")
        rows.append(
            pd.DataFrame(
                {
                    "building_id": 0,
                    "site_id": 0,
                    "primary_use_code": 0,
                    "meter": 0,
                    "timestamp": t_mo,
                    "square_feet": 10000,
                    "year_built": 1990.0,
                    "floor_count": 3.0,
                    "air_temperature": 20.0,
                    "dew_temperature": 10.0,
                    "cloud_coverage": 0.0,
                    "precip_depth_1_hr": 0.0,
                    "sea_level_pressure": 1015.0,
                    "wind_direction": 90.0,
                    "wind_speed": 2.0,
                    "meter_reading": 100.0 * mo,  # tháng 1=100, tháng 2=200, tháng 3=300
                }
            )
        )
    tr_syn = pd.concat(rows, ignore_index=True)
    tr_perturbed = tr_syn.copy()
    tr_perturbed.loc[tr_perturbed["timestamp"].dt.month == 1, "meter_reading"] = 999999.0

    fb_a = FeatureBuilder(use_holidays=True, use_target_stats=True, use_interactions=True, use_cyclical_doy=True).fit(tr_syn)
    fb_b = FeatureBuilder(use_holidays=True, use_target_stats=True, use_interactions=True, use_cyclical_doy=True).fit(tr_perturbed)
    Xa = fb_a.transform(tr_syn)
    Xb = fb_b.transform(tr_perturbed)

    # Các dòng tháng 1 phải có đặc trưng target stats GIỐNG HỆT NHAU dù meter_reading tháng 1 bị đổi!
    m1_mask = (tr_syn["timestamp"].dt.month == 1).to_numpy()
    for col in ("bm_log_mean", "bm_log_std", "bm_hour_log_mean", "bm_dow_log_mean"):
        np.testing.assert_allclose(Xa.loc[m1_mask, col], Xb.loc[m1_mask, col], rtol=0, atol=1e-6)

    # Validation/test không có meter_reading (hoặc bị đổi meter_reading) cho output giống hệt, tòa lạ -> NaN
    val_syn = tr_syn.iloc[:10].copy()
    val_syn["timestamp"] = pd.date_range("2017-07-04 00:00", periods=10, freq="h")
    val_syn.loc[9, "building_id"] = 999  # tòa chưa gặp trong fit()
    val_no_y = val_syn.drop(columns=["meter_reading"])
    val_bogus_y = val_syn.assign(meter_reading=1e9)
    X_v1 = fb_a.transform(val_no_y)
    X_v2 = fb_a.transform(val_bogus_y)
    pd.testing.assert_frame_equal(X_v1, X_v2)
    assert np.isnan(X_v1.loc[9, "bm_log_mean"]), "Tổ hợp chưa gặp phải trả NaN!"
    assert int(X_v1.loc[0, "is_holiday"]) == 1, "2017-07-04 ở site 0 (Mỹ) phải là ngày lễ!"

    print("[PASS] All Task C unit tests passed (past-only rolling, zero-leakage LOMO, holidays, unseen NaN)!")


if __name__ == "__main__":
    run_feature_unit_tests()
