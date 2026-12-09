"""Task B: Làm sạch dị thường (anomaly cleaning) trên tập train từng fold.

Chữ ký bắt buộc theo PROJECT_CONTRACT.md (mục 5):
    make_clean_mask(train_df: pd.DataFrame) -> np.ndarray   # bool, True = giữ

Nguyên tắc thiết kế (khác hoàn toàn nhóm khóa trước):
- Không sửa giá trị, trả mảng bool cùng độ dài và thứ tự dòng với train_df.
- Xử lý theo (building_id, meter) và (site_id, meter).
- Cửa sổ trượt tính theo THỜI GIAN thực; chuỗi liên tiếp ngắt tại mọi khoảng khuyết giờ/tháng.
- Ngưỡng khác nhau theo meter, bảo vệ số 0 theo mùa hợp lệ của nước lạnh/hơi/nước nóng.
- Toàn bộ 4 quy tắc bật/tắt độc lập và vector hóa để chạy nhanh qua 16 fold/thí nghiệm.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

import numpy as np
import pandas as pd

SITE0_CUTOFF = pd.Timestamp("2016-05-21 00:00:00")
ONE_HOUR_SEC = np.int64(3600)

# --- Các bộ ngưỡng theo meter rút ra từ EDA Bước 1 (tối đa 2 mức/quy tắc) ---

# Quy tắc 2: Chuỗi giá trị đứng yên (ngắt tại dt != 1h)
# Tránh ngưỡng 24h ở M0 vì Site 8 cập nhật theo bước 24h (91.9% dòng);
# bảo vệ tuyệt đối chuỗi 0 mùa vụ của M1, M2, M3 (không loại chuỗi 0 đơn tòa).
FLATLINE_STRICT = {
    "pos_min_hours": {0: 72, 1: 72, 2: 72, 3: 72},
    "zero_min_hours": {0: 168, 1: None, 2: None, 3: None},
}
# Mức 2 (bảo thủ hơn sau kết quả B02a): chỉ loại cảm biến dương treo >= 7 ngày, không loại số 0
FLATLINE_POS_ONLY_168H = {
    "pos_min_hours": {0: 168, 1: 168, 2: 168, 3: 168},
    "zero_min_hours": {0: None, 1: None, 2: None, 3: None},
}

# Quy tắc 3: Nhiều tòa cùng site về 0 cùng lúc (n_bldg >= 5)
# M1-M3 chỉ loại các đợt ngắn đột ngột (<= max_duration_hours) để bảo vệ mùa đông/mùa hè.
SITE_ZERO_STRICT = {
    "frac_thresholds": {0: 0.80, 1: 0.90, 2: 0.85, 3: 0.90},
    "max_duration_hours": {0: None, 1: 168, 2: 168, 3: 168},
    "min_buildings": 5,
}
SITE_ZERO_TIGHT = {
    "frac_thresholds": {0: 0.80, 1: 0.95, 2: 0.90, 3: 0.95},
    "max_duration_hours": {0: None, 1: 120, 2: 120, 3: 120},
    "min_buildings": 5,
}

# Quy tắc 4: Hampel filter theo thời gian trên log1p(meter_reading)
# Cửa sổ 169h (±3.5 ngày = 7 ngày); sàn sigma theo meter để không gắn cờ vùng tắt/bật HVAC.
HAMPEL_STRICT = {
    "window_hours": 169,
    "min_periods": 24,
    "k_by_meter": {0: 8.0, 1: 10.0, 2: 10.0, 3: 10.0},
    "sigma_floor_by_meter": {0: 0.25, 1: 0.50, 2: 0.50, 3: 0.60},
    "protect_seasonal_zeros": True,
    "upper_only": False,
}
# Mức 2 (cực chặt sau kết quả B04a): chỉ cắt gai dương đột biến cực đoan, không cắt điểm thấp
HAMPEL_EXTREME_UPPER = {
    "window_hours": 169,
    "min_periods": 24,
    "k_by_meter": {0: 12.0, 1: 15.0, 2: 15.0, 3: 15.0},
    "sigma_floor_by_meter": {0: 0.35, 1: 0.60, 2: 0.60, 3: 0.70},
    "protect_seasonal_zeros": True,
    "upper_only": True,
}


def _timestamps_to_epoch_seconds(ts_series: pd.Series) -> np.ndarray:
    """Chuyển Series timestamp sang int64 giây từ epoch (an toàn mọi độ phân giải pandas 2/3)."""
    ts = pd.to_datetime(ts_series)
    # Chia theo đơn vị gốc của dtype datetime64 để tránh lệ thuộc ns vs us
    unit = np.datetime_data(ts.dtype)[0]
    raw = ts.astype("int64").to_numpy()
    if unit == "ns":
        return raw // np.int64(1_000_000_000)
    if unit == "us":
        return raw // np.int64(1_000_000)
    if unit == "ms":
        return raw // np.int64(1_000)
    if unit == "s":
        return raw
    # Fallback tổng quát
    return (ts - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=np.int64)


def rule_site0_error(train_df: pd.DataFrame) -> np.ndarray:
    """Quy tắc 1: Loại đoạn lỗi điện Site 0 trước 2016-05-21. Trả bool True = giữ."""
    if len(train_df) == 0:
        return np.ones(0, dtype=bool)
    ts = pd.to_datetime(train_df["timestamp"])
    bad = (
        (train_df["site_id"].to_numpy() == 0)
        & (train_df["meter"].to_numpy() == 0)
        & (ts.to_numpy() < np.datetime64(SITE0_CUTOFF))
    )
    return ~bad


def rule_flatline(
    train_df: pd.DataFrame,
    pos_min_hours: dict[int, int | None],
    zero_min_hours: dict[int, int | None],
) -> np.ndarray:
    """Quy tắc 2: Loại chuỗi giá trị đứng yên liên tục (ngắt tại mọi khoảng khuyết dt != 1h).

    Tách riêng ngưỡng cho hằng số dương (val > 0) và chuỗi 0 (val == 0) theo từng meter.
    Trả mảng bool cùng độ dài và thứ tự với train_df (True = giữ).
    """
    n = len(train_df)
    if n == 0:
        return np.ones(0, dtype=bool)

    meters = train_df["meter"].to_numpy(dtype=np.int16)
    bids = train_df["building_id"].to_numpy(dtype=np.int32)
    ts_sec = _timestamps_to_epoch_seconds(train_df["timestamp"])
    vals = train_df["meter_reading"].to_numpy(dtype=np.float64)

    # Sắp xếp ổn định theo (meter, building_id, timestamp)
    order = np.lexsort((ts_sec, bids, meters))
    m_s = meters[order]
    b_s = bids[order]
    t_s = ts_sec[order]
    v_s = vals[order]

    # Ngắt chuỗi khi đổi meter, đổi tòa, khuyết giờ/khuyết tháng (dt != 3600s), hoặc đổi giá trị
    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = (
        (m_s[1:] != m_s[:-1])
        | (b_s[1:] != b_s[:-1])
        | ((t_s[1:] - t_s[:-1]) != ONE_HOUR_SEC)
        | (v_s[1:] != v_s[:-1])
        | np.isnan(v_s[1:])
        | np.isnan(v_s[:-1])
    )

    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = n
    lengths = (ends - starts).astype(np.int32)
    run_len = np.repeat(lengths, lengths)

    bad_sorted = np.zeros(n, dtype=bool)
    for m_val in np.unique(m_s):
        m_int = int(m_val)
        is_m = m_s == m_val

        p_thr = pos_min_hours.get(m_int)
        if p_thr is not None:
            bad_sorted |= is_m & (v_s > 0.0) & (run_len >= int(p_thr))

        z_thr = zero_min_hours.get(m_int)
        if z_thr is not None:
            bad_sorted |= is_m & (v_s == 0.0) & (run_len >= int(z_thr))

    keep = np.ones(n, dtype=bool)
    keep[order] = ~bad_sorted
    return keep


def rule_site_zero_outage(
    train_df: pd.DataFrame,
    frac_thresholds: dict[int, float | None],
    max_duration_hours: dict[int, int | None],
    min_buildings: int = 5,
) -> np.ndarray:
    """Quy tắc 3: Loại các thời điểm nhiều tòa cùng site đồng loạt về 0.

    - Chỉ xét site-giờ có ít nhất `min_buildings` tòa đang có bản ghi.
    - Với meter có `max_duration_hours[m]` hữu hạn (M1–M3), chỉ loại các đợt đột ngột ngắn
      (độ dài liên tiếp theo giờ <= max_duration_hours) để tránh xóa tắt máy theo mùa.
    - Chỉ loại dòng có `meter_reading == 0` tại các site-giờ bị gắn cờ.
    """
    n = len(train_df)
    if n == 0:
        return np.ones(0, dtype=bool)

    meters = train_df["meter"].to_numpy(dtype=np.int16)
    sids = train_df["site_id"].to_numpy(dtype=np.int16)
    ts_sec = _timestamps_to_epoch_seconds(train_df["timestamp"])
    is_zero = (train_df["meter_reading"].to_numpy(dtype=np.float64) == 0.0)

    # Nhóm theo khóa duy nhất (meter, site_id, ts_sec) bằng pandas factorize/groupby vector hóa
    tmp = pd.DataFrame(
        {"m": meters, "s": sids, "t": ts_sec, "z": is_zero.astype(np.int8)}
    )
    agg = (
        tmp.groupby(["m", "s", "t"], sort=True)["z"]
        .agg(n_bldg="count", n_zero="sum")
        .reset_index()
    )
    agg["zero_frac"] = agg["n_zero"] / agg["n_bldg"]

    # Lọc các site-giờ vượt ngưỡng tỷ lệ về 0 theo từng meter
    agg_m = agg["m"].to_numpy()
    agg_s = agg["s"].to_numpy()
    agg_t = agg["t"].to_numpy()
    agg_nb = agg["n_bldg"].to_numpy()
    agg_zf = agg["zero_frac"].to_numpy()

    cand = np.zeros(len(agg), dtype=bool)
    for m_val in np.unique(agg_m):
        thr = frac_thresholds.get(int(m_val))
        if thr is not None:
            cand |= (agg_m == m_val) & (agg_nb >= int(min_buildings)) & (agg_zf >= float(thr))

    if not cand.any():
        return np.ones(n, dtype=bool)

    # Trên các site-giờ ứng viên (đã sort theo m, s, t), tính độ dài đợt liên tiếp (ngắt ở dt != 1h)
    c_m = agg_m[cand]
    c_s = agg_s[cand]
    c_t = agg_t[cand]
    nc = len(c_t)

    is_new = np.empty(nc, dtype=bool)
    is_new[0] = True
    is_new[1:] = (
        (c_m[1:] != c_m[:-1])
        | (c_s[1:] != c_s[:-1])
        | ((c_t[1:] - c_t[:-1]) != ONE_HOUR_SEC)
    )
    starts = np.flatnonzero(is_new)
    ends = np.empty_like(starts)
    ends[:-1] = starts[1:]
    ends[-1] = nc
    run_len = np.repeat((ends - starts).astype(np.int32), (ends - starts).astype(np.int32))

    # Chỉ giữ cờ outage với các đợt có độ dài <= max_duration_hours[m] (nếu giới hạn)
    flagged = np.ones(nc, dtype=bool)
    for m_val in np.unique(c_m):
        max_dur = max_duration_hours.get(int(m_val))
        if max_dur is not None:
            flagged &= ~((c_m == m_val) & (run_len > int(max_dur)))

    if not flagged.any():
        return np.ones(n, dtype=bool)

    # Đánh dấu ngược về mảng gốc bằng tìm kiếm nhị phân O(N log K) siêu nhanh trên khóa int64 đóng gói
    # Khóa đóng gói: vì ts_sec dương và < 2^35, dùng MultiIndex isin hoặc khóa composite an toàn
    # Dùng composite uint64 nếu không tràn: (t_rel << 12) | (s << 4) | m
    t_min = int(ts_sec.min())
    t_span = int(ts_sec.max()) - t_min
    if t_span < (1 << 46) and int(sids.max()) < 256 and int(meters.max()) < 16:
        flag_keys = (
            ((c_t[flagged] - t_min).astype(np.uint64) << np.uint64(12))
            | (c_s[flagged].astype(np.uint64) << np.uint64(4))
            | c_m[flagged].astype(np.uint64)
        )
        row_keys = (
            ((ts_sec - t_min).astype(np.uint64) << np.uint64(12))
            | (sids.astype(np.uint64) << np.uint64(4))
            | meters.astype(np.uint64)
        )
        flag_keys.sort()
        pos = np.searchsorted(flag_keys, row_keys)
        in_flag = (pos < len(flag_keys)) & (flag_keys[np.minimum(pos, len(flag_keys) - 1)] == row_keys)
    else:
        flag_idx = pd.MultiIndex.from_arrays([c_m[flagged], c_s[flagged], c_t[flagged]])
        row_idx = pd.MultiIndex.from_arrays([meters, sids, ts_sec])
        in_flag = row_idx.isin(flag_idx)

    bad = in_flag & is_zero
    return ~bad


def _hampel_single_meter_2d(
    bids: np.ndarray,
    ts_sec: np.ndarray,
    vals: np.ndarray,
    window_hours: int,
    min_periods: int,
    k: float,
    sigma_floor: float,
    protect_zeros: bool,
    upper_only: bool = False,
) -> np.ndarray:
    """Hampel filter trên lưới thời gian 2D (n_hours × n_buildings), chuẩn theo thời gian thực."""
    n = len(vals)
    y_log = np.log1p(np.maximum(vals, 0.0)).astype(np.float32)

    t_min = int(ts_sec.min())
    t_max = int(ts_sec.max())
    offsets = ts_sec - t_min
    is_hourly = bool(((offsets % ONE_HOUR_SEC) == 0).all())
    n_hours = int((t_max - t_min) // ONE_HOUR_SEC) + 1

    # Nhánh nhanh 2D khi dữ liệu là bội của 1 giờ và trải dài <= 30.000 giờ (~3,4 năm)
    if is_hourly and n_hours <= 30_000:
        hour_idx = (offsets // ONE_HOUR_SEC).astype(np.int32)
        b_codes, b_uniques = pd.factorize(bids, sort=True)
        n_b = len(b_uniques)

        # Kiểm tra không trùng (building, hour) trong cùng 1 meter
        mat = np.full((n_hours, n_b), np.nan, dtype=np.float32)
        mat[hour_idx, b_codes] = y_log

        pdf = pd.DataFrame(mat)
        med = pdf.rolling(window=window_hours, min_periods=min_periods, center=True).median()
        mad = (pdf - med).abs().rolling(
            window=window_hours, min_periods=min_periods, center=True
        ).median()

        med_vals = med.to_numpy(dtype=np.float32)[hour_idx, b_codes]
        mad_vals = mad.to_numpy(dtype=np.float32)[hour_idx, b_codes]
    else:
        # Fallback tổng quát theo DatetimeIndex cho dữ liệu phút lẻ hoặc kéo dài bất kỳ
        med_vals = np.full(n, np.nan, dtype=np.float32)
        mad_vals = np.full(n, np.nan, dtype=np.float32)
        ts_dt = pd.to_datetime(ts_sec, unit="s")
        win_str = f"{window_hours}h"
        for b_val in np.unique(bids):
            idx = np.flatnonzero(bids == b_val)
            ord_i = idx[np.argsort(ts_sec[idx])]
            s = pd.Series(y_log[ord_i], index=ts_dt[ord_i])
            r_med = s.rolling(win_str, min_periods=min_periods, center=True).median()
            r_mad = (s - r_med).abs().rolling(win_str, min_periods=min_periods, center=True).median()
            med_vals[ord_i] = r_med.to_numpy(dtype=np.float32)
            mad_vals[ord_i] = r_mad.to_numpy(dtype=np.float32)

    valid = np.isfinite(med_vals) & np.isfinite(mad_vals)
    eff_sigma = np.maximum(np.float32(1.4826) * mad_vals, np.float32(sigma_floor))
    diff = y_log - med_vals

    if upper_only:
        bad = valid & (diff > np.float32(k) * eff_sigma)
    else:
        bad = valid & (np.abs(diff) > np.float32(k) * eff_sigma)
    if protect_zeros:
        # Không loại các điểm meter_reading == 0 của M1–M3 (bảo vệ số 0 theo mùa)
        bad &= vals > 0.0

    return ~bad


def rule_hampel_log1p(
    train_df: pd.DataFrame,
    window_hours: int = 169,
    min_periods: int = 24,
    k_by_meter: dict[int, float | None] | None = None,
    sigma_floor_by_meter: dict[int, float] | None = None,
    protect_seasonal_zeros: bool = True,
    upper_only: bool = False,
) -> np.ndarray:
    """Quy tắc 4: Hampel filter trên thang log1p theo cửa sổ thời gian thực."""
    n = len(train_df)
    if n == 0:
        return np.ones(0, dtype=bool)

    k_map = k_by_meter if k_by_meter is not None else HAMPEL_STRICT["k_by_meter"]
    floor_map = (
        sigma_floor_by_meter
        if sigma_floor_by_meter is not None
        else HAMPEL_STRICT["sigma_floor_by_meter"]
    )

    meters = train_df["meter"].to_numpy(dtype=np.int16)
    bids = train_df["building_id"].to_numpy(dtype=np.int32)
    ts_sec = _timestamps_to_epoch_seconds(train_df["timestamp"])
    vals = train_df["meter_reading"].to_numpy(dtype=np.float64)

    keep = np.ones(n, dtype=bool)
    for m_val in np.unique(meters):
        m_int = int(m_val)
        k_val = k_map.get(m_int)
        if k_val is None:
            continue
        sel = np.flatnonzero(meters == m_val)
        protect_z = bool(protect_seasonal_zeros and m_int != 0)
        keep[sel] = _hampel_single_meter_2d(
            bids=bids[sel],
            ts_sec=ts_sec[sel],
            vals=vals[sel],
            window_hours=window_hours,
            min_periods=min_periods,
            k=float(k_val),
            sigma_floor=float(floor_map.get(m_int, 0.3)),
            protect_zeros=protect_z,
            upper_only=upper_only,
        )
    return keep


def make_clean_mask(
    train_df: pd.DataFrame,
    *,
    use_site0_error: bool = True,
    use_flatline: bool = False,
    flatline_cfg: dict | None = None,
    use_site_zero_outage: bool = True,
    site_zero_cfg: dict | None = None,
    use_hampel: bool = False,
    hampel_cfg: dict | None = None,
) -> np.ndarray:
    """Tạo mặt nạ bool (True = giữ, False = loại) cho tập train của một fold.

    Cấu hình mặc định đã chốt theo kết quả Ablation Bước 4 (tổ hợp B05 = B01 + B03a):
    - Bật Quy tắc 1 (đoạn lỗi điện Site 0 < 2016-05-21) và Quy tắc 3 (nhiều tòa cùng site
      về 0 đồng loạt, SITE_ZERO_STRICT: bảo vệ mùa vụ M1–M3 với giới hạn đợt ngắn <= 168h).
    - Tắt Quy tắc 2 (chuỗi đứng yên) và Quy tắc 4 (Hampel) do đều bị reject ở cả 2 mức ngưỡng.
    """
    n = len(train_df)
    if n == 0:
        return np.ones(0, dtype=bool)

    keep = np.ones(n, dtype=bool)

    if use_site0_error:
        keep &= rule_site0_error(train_df)

    if use_flatline:
        cfg = flatline_cfg if flatline_cfg is not None else FLATLINE_STRICT
        keep &= rule_flatline(
            train_df,
            pos_min_hours=cfg["pos_min_hours"],
            zero_min_hours=cfg["zero_min_hours"],
        )

    if use_site_zero_outage:
        cfg = site_zero_cfg if site_zero_cfg is not None else SITE_ZERO_STRICT
        keep &= rule_site_zero_outage(
            train_df,
            frac_thresholds=cfg["frac_thresholds"],
            max_duration_hours=cfg["max_duration_hours"],
            min_buildings=cfg["min_buildings"],
        )

    if use_hampel:
        cfg = hampel_cfg if hampel_cfg is not None else HAMPEL_STRICT
        keep &= rule_hampel_log1p(
            train_df,
            window_hours=cfg["window_hours"],
            min_periods=cfg["min_periods"],
            k_by_meter=cfg["k_by_meter"],
            sigma_floor_by_meter=cfg["sigma_floor_by_meter"],
            protect_seasonal_zeros=cfg["protect_seasonal_zeros"],
            upper_only=cfg.get("upper_only", False),
        )

    return keep


# --- Danh mục thí nghiệm ablation cho scripts/task_B.py (Bước 4) ---
# Mỗi quy tắc thử tối đa 2 mức ngưỡng dựa trên EDA Bước 1 & kết quả Đợt 1.
ABLATION_REGISTRY: dict[str, tuple[str, Callable[[pd.DataFrame], np.ndarray]]] = {
    "B01": (
        "Rule 1 only: Site 0 meter 0 error window (< 2016-05-21)",
        partial(
            make_clean_mask,
            use_site0_error=True,
            use_flatline=False,
            use_site_zero_outage=False,
            use_hampel=False,
        ),
    ),
    "B02a": (
        "Rule 2 (strict): flatline pos>=72h all meters, zero>=168h M0 only",
        partial(
            make_clean_mask,
            use_site0_error=False,
            use_flatline=True,
            flatline_cfg=FLATLINE_STRICT,
            use_site_zero_outage=False,
            use_hampel=False,
        ),
    ),
    "B02b": (
        "Rule 2 (pos-only 168h): flatline pos>=168h all meters, no zero removal",
        partial(
            make_clean_mask,
            use_site0_error=False,
            use_flatline=True,
            flatline_cfg=FLATLINE_POS_ONLY_168H,
            use_site_zero_outage=False,
            use_hampel=False,
        ),
    ),
    "B03a": (
        "Rule 3 (strict): site simultaneous zeros M0>=0.8, M1-3>=0.85-0.9 (<=168h)",
        partial(
            make_clean_mask,
            use_site0_error=False,
            use_flatline=False,
            use_site_zero_outage=True,
            site_zero_cfg=SITE_ZERO_STRICT,
            use_hampel=False,
        ),
    ),
    "B03b": (
        "Rule 3 (tight): site simultaneous zeros M0>=0.8, M1-3>=0.9-0.95 (<=120h)",
        partial(
            make_clean_mask,
            use_site0_error=False,
            use_flatline=False,
            use_site_zero_outage=True,
            site_zero_cfg=SITE_ZERO_TIGHT,
            use_hampel=False,
        ),
    ),
    "B04a": (
        "Rule 4 (strict): Hampel 7d log1p (k=8 M0, k=10 M1-3, protect seasonal 0)",
        partial(
            make_clean_mask,
            use_site0_error=False,
            use_flatline=False,
            use_site_zero_outage=False,
            use_hampel=True,
            hampel_cfg=HAMPEL_STRICT,
        ),
    ),
    "B04b": (
        "Rule 4 (extreme upper): Hampel 7d log1p upper-only (k=12 M0, k=15 M1-3)",
        partial(
            make_clean_mask,
            use_site0_error=False,
            use_flatline=False,
            use_site_zero_outage=False,
            use_hampel=True,
            hampel_cfg=HAMPEL_EXTREME_UPPER,
        ),
    ),
    "B05": (
        "Combined accepted (B01 + B03a): Site 0 error + site simultaneous zeros (strict)",
        partial(
            make_clean_mask,
            use_site0_error=True,
            use_flatline=False,
            use_site_zero_outage=True,
            site_zero_cfg=SITE_ZERO_STRICT,
            use_hampel=False,
        ),
    ),
    "B05b": (
        "Combined (B01 + B03b): Site 0 error + site simultaneous zeros (tight)",
        partial(
            make_clean_mask,
            use_site0_error=True,
            use_flatline=False,
            use_site_zero_outage=True,
            site_zero_cfg=SITE_ZERO_TIGHT,
            use_hampel=False,
        ),
    ),
}


def get_ablation_clean_fn(exp_id: str) -> tuple[str, Callable[[pd.DataFrame], np.ndarray]]:
    """Trả về (mô tả, hàm clean_fn) cho một mã thí nghiệm Task B."""
    if exp_id not in ABLATION_REGISTRY:
        raise ValueError(f"Chưa định nghĩa exp_id={exp_id!r}. Hiện có: {sorted(ABLATION_REGISTRY)}")
    return ABLATION_REGISTRY[exp_id]


def run_synthetic_tests() -> None:
    """Bộ kiểm thử dữ liệu giả cho cả 4 quy tắc, tính ngắt khuyết tháng, và thứ tự dòng."""
    # --- Test 1: Quy tắc 1 (đoạn lỗi điện Site 0) + giữ nguyên thứ tự & không sửa input ---
    df1 = pd.DataFrame(
        {
            "building_id": [0, 0, 0, 100],
            "site_id": [0, 0, 0, 1],
            "meter": [0, 0, 1, 0],
            "timestamp": pd.to_datetime(
                ["2016-05-20 23:00", "2016-05-21 00:00", "2016-03-01 00:00", "2016-03-01 00:00"]
            ),
            "meter_reading": [0.0, 50.0, 0.0, 0.0],
        }
    )
    df1_copy = df1.copy()
    m1 = rule_site0_error(df1)
    assert m1.dtype == bool and list(m1) == [False, True, True, True], f"Test 1 fail: {m1}"
    pd.testing.assert_frame_equal(df1, df1_copy)
    print("[PASS] Test 1: Quy tắc 1 (đoạn lỗi Site 0 M0) & bất biến input")

    # --- Test 2: Quy tắc 2 (chuỗi đứng yên + ngắt khuyết tháng + bảo vệ bước 24h & 0 mùa vụ) ---
    # a) 40h hằng số cuối tháng 1 + 40h cùng hằng số đầu tháng 3 (khuyết tháng 2!) -> phải giữ (40 < 72)
    t_jan = pd.date_range("2016-01-30 08:00", periods=40, freq="h")
    t_mar = pd.date_range("2016-03-01 00:00", periods=40, freq="h")
    # b) 80h hằng số liên tiếp -> phải loại (>= 72)
    t_stuck = pd.date_range("2016-04-01 00:00", periods=80, freq="h")
    # c) 24h bước ngày (kiểu Site 8) đổi giá trị mỗi ngày trong 4 ngày -> phải giữ
    t_step = pd.date_range("2016-05-01 00:00", periods=96, freq="h")
    v_step = np.repeat([10.0, 12.0, 11.0, 13.0], 24)
    # d) 200h bằng 0 liên tiếp trên M0 (loại >= 168) và M1 (giữ vì bảo vệ mùa vụ)
    t_zero = pd.date_range("2016-06-01 00:00", periods=200, freq="h")

    df2 = pd.concat(
        [
            pd.DataFrame({"building_id": 1, "site_id": 1, "meter": 0, "timestamp": t_jan, "meter_reading": 55.0}),
            pd.DataFrame({"building_id": 1, "site_id": 1, "meter": 0, "timestamp": t_mar, "meter_reading": 55.0}),
            pd.DataFrame({"building_id": 2, "site_id": 1, "meter": 0, "timestamp": t_stuck, "meter_reading": 99.0}),
            pd.DataFrame({"building_id": 3, "site_id": 8, "meter": 0, "timestamp": t_step, "meter_reading": v_step}),
            pd.DataFrame({"building_id": 4, "site_id": 2, "meter": 0, "timestamp": t_zero, "meter_reading": 0.0}),
            pd.DataFrame({"building_id": 4, "site_id": 2, "meter": 1, "timestamp": t_zero, "meter_reading": 0.0}),
        ],
        ignore_index=True,
    )
    # Xáo trộn thứ tự dòng để kiểm tra giữ đúng thứ tự gốc
    perm = np.random.default_rng(42).permutation(len(df2))
    df2_shuf = df2.iloc[perm].reset_index(drop=True)
    m2 = rule_flatline(df2_shuf, **FLATLINE_STRICT)
    df2_shuf["keep"] = m2
    assert df2_shuf[df2_shuf["building_id"] == 1]["keep"].all(), "Khuyết tháng không được nối chuỗi!"
    assert (~df2_shuf[df2_shuf["building_id"] == 2]["keep"]).all(), "Chuỗi treo 80h phải bị loại!"
    assert df2_shuf[df2_shuf["building_id"] == 3]["keep"].all(), "Bước 24h kiểu Site 8 phải được giữ!"
    assert (~df2_shuf[(df2_shuf["building_id"] == 4) & (df2_shuf["meter"] == 0)]["keep"]).all(), "Chuỗi 0 200h M0 phải bị loại!"
    assert df2_shuf[(df2_shuf["building_id"] == 4) & (df2_shuf["meter"] == 1)]["keep"].all(), "Chuỗi 0 mùa vụ M1 phải được giữ!"
    print("[PASS] Test 2: Quy tắc 2 (ngắt khuyết tháng, bảo vệ Site 8 24h & 0 mùa vụ M1-3, giữ thứ tự)")

    # --- Test 3: Quy tắc 3 (nhiều tòa cùng site về 0 + bảo vệ đợt dài mùa vụ M1) ---
    # Site 9 có 5 tòa M0 về 0 suốt 48h (1 tòa vẫn > 0 giờ đầu); Site 6 có 5 tòa M1 về 0 suốt 200h (mùa đông)
    rows3 = []
    t_out = pd.date_range("2016-07-01 00:00", periods=48, freq="h")
    for b in range(5):
        vals_b = np.zeros(48)
        if b == 4:
            vals_b[0] = 100.0  # giờ 0 chỉ 4/5 = 0.8 về 0, riêng tòa 4 vẫn > 0 -> tòa 4 phải được giữ
        rows3.append(pd.DataFrame({"building_id": b, "site_id": 9, "meter": 0, "timestamp": t_out, "meter_reading": vals_b}))

    t_win = pd.date_range("2016-01-01 00:00", periods=200, freq="h")
    for b in range(10, 15):
        rows3.append(pd.DataFrame({"building_id": b, "site_id": 6, "meter": 1, "timestamp": t_win, "meter_reading": 0.0}))

    t_short_m2 = pd.date_range("2016-06-01 00:00", periods=36, freq="h")
    for b in range(20, 25):
        rows3.append(pd.DataFrame({"building_id": b, "site_id": 15, "meter": 2, "timestamp": t_short_m2, "meter_reading": 0.0}))

    df3 = pd.concat(rows3, ignore_index=True)
    m3 = rule_site_zero_outage(df3, **SITE_ZERO_STRICT)
    df3["keep"] = m3
    # Site 9 M0: toàn bộ dòng == 0 bị loại, riêng dòng b=4 giờ 0 (>0) được giữ
    s9 = df3[df3["site_id"] == 9]
    assert (~s9[s9["meter_reading"] == 0]["keep"]).all(), "Outage Site 9 M0 phải bị loại!"
    assert s9[s9["meter_reading"] > 0]["keep"].all(), "Tòa > 0 trong giờ outage không được bị loại!"
    # Site 6 M1 (200h > 168h): mùa đông phải được giữ 100%
    assert df3[df3["site_id"] == 6]["keep"].all(), "Đợt mùa đông 200h M1 phải được giữ!"
    # Site 15 M2 (36h <= 168h, 100% tòa về 0): phải bị loại
    assert (~df3[df3["site_id"] == 15]["keep"]).all(), "Đợt outage ngắn 36h Site 15 M2 phải bị loại!"
    print("[PASS] Test 3: Quy tắc 3 (outage đồng loạt toàn site & bảo vệ mùa vụ dài M1-3)")

    # --- Test 4: Quy tắc 4 (Hampel theo thời gian thực + khuyết tháng + bảo vệ 0 mùa vụ) ---
    rng = np.random.default_rng(7)
    # Tháng 1 mức ~10 (log1p≈2.4), khuyết tháng 2, Tháng 3 mức ~400 (log1p≈6.0) + 1 gai cực đại 500.000
    t_m1 = pd.date_range("2016-01-01 00:00", periods=240, freq="h")
    t_m3 = pd.date_range("2016-03-01 00:00", periods=240, freq="h")
    v_m1 = 10.0 + rng.normal(0, 0.5, size=240)
    v_m3 = 400.0 + rng.normal(0, 15.0, size=240)
    v_m3[100] = 500_000.0  # gai đột biến rõ rệt
    v_m3[120] = 0.0        # tụt đơn lẻ về 0

    df4 = pd.concat(
        [
            pd.DataFrame({"building_id": 1, "site_id": 1, "meter": 0, "timestamp": t_m1, "meter_reading": v_m1}),
            pd.DataFrame({"building_id": 1, "site_id": 1, "meter": 0, "timestamp": t_m3, "meter_reading": v_m3}),
            pd.DataFrame({"building_id": 2, "site_id": 1, "meter": 1, "timestamp": t_m3, "meter_reading": v_m3}),
        ],
        ignore_index=True,
    )
    m4 = rule_hampel_log1p(df4, **HAMPEL_STRICT)
    df4["keep"] = m4
    b1_m3 = df4[(df4["building_id"] == 1) & (df4["timestamp"] >= "2016-03-01")].reset_index(drop=True)
    b2_m3 = df4[(df4["building_id"] == 2) & (df4["timestamp"] >= "2016-03-01")].reset_index(drop=True)
    # Đầu tháng 3 không bị nhiễu từ tháng 1 nhờ cửa sổ theo thời gian thực
    assert b1_m3.loc[:20, "keep"].all(), "Cửa sổ theo thời gian không được nối tháng 1 sang tháng 3!"
    assert not b1_m3.loc[100, "keep"], "Gai 500k ở M0 phải bị Hampel loại!"
    assert not b1_m3.loc[120, "keep"], "Điểm tụt đơn lẻ về 0 ở M0 phải bị Hampel loại!"
    assert not b2_m3.loc[100, "keep"], "Gai 500k ở M1 phải bị Hampel loại!"
    assert b2_m3.loc[120, "keep"], "Điểm == 0 ở M1 phải được bảo vệ (protect_seasonal_zeros)!"
    print("[PASS] Test 4: Quy tắc 4 (Hampel theo thời gian, ngắt khuyết tháng, bảo vệ 0 mùa vụ)")

    # --- Test 5: Giao diện chuẩn 1 tham số make_clean_mask(df) + DataFrame rỗng ---
    m_def = make_clean_mask(df1)
    assert isinstance(m_def, np.ndarray) and m_def.dtype == bool and len(m_def) == len(df1)
    m_empty = make_clean_mask(df1.iloc[:0])
    assert len(m_empty) == 0 and m_empty.dtype == bool
    print("[PASS] Test 5: Chữ ký chuẩn make_clean_mask(df) & edge case DataFrame rỗng")
    print("TẤT CẢ UNIT TEST DỮ LIỆU GIẢ ĐỀU ĐẠT!")


if __name__ == "__main__":
    run_synthetic_tests()
