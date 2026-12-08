"""Task A: Chuẩn hóa thời tiết, căn chỉnh múi giờ và xử lý metadata tòa nhà.

Giao diện bắt buộc theo PROJECT_CONTRACT.md (mục 5):
    prepare_weather(weather: pd.DataFrame) -> pd.DataFrame
    prepare_building(building: pd.DataFrame) -> pd.DataFrame
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.preprocessing import StandardScaler

from src import config as C

WEATHER_VALUE_COLS = [
    "air_temperature",
    "cloud_coverage",
    "dew_temperature",
    "precip_depth_1_hr",
    "sea_level_pressure",
    "wind_direction",
    "wind_speed",
]
WEATHER_BASE_COLS = ["site_id", "timestamp"] + WEATHER_VALUE_COLS
BUILDING_BASE_COLS = [
    "site_id",
    "building_id",
    "primary_use",
    "square_feet",
    "year_built",
    "floor_count",
]

GRID_START = "2016-01-01 00:00:00"
GRID_END = "2018-12-31 23:00:00"
EXPECTED_HOURS_PER_SITE = 26304  # 2016 (nhuận: 8784h) + 2017 (8760h) + 2018 (8760h)
PEAK_LOCAL_HOUR = 14


def estimate_site_offsets(weather: pd.DataFrame) -> pd.DataFrame:
    """Ước lượng độ lệch múi giờ từng site từ nhiệt độ trung bình theo giờ UTC.

    Công thức hợp đồng:
        giờ_đỉnh = argmax_h mean(air_temperature | site_id, hour_utc = h)
        offset   = ((14 - giờ_đỉnh + 12) % 24) - 12   (đưa về [-12, 11])
        timestamp_local = timestamp_utc + offset
    """
    ts = pd.to_datetime(weather["timestamp"])
    hourly_mean = (
        weather.assign(_hour_utc=ts.dt.hour)
        .groupby(["site_id", "_hour_utc"], sort=True)["air_temperature"]
        .mean()
        .unstack("_hour_utc")
    )

    rows = []
    for site_id, series in hourly_mean.iterrows():
        peak_utc = int(series.idxmax())
        offset = int(((PEAK_LOCAL_HOUR - peak_utc + 12) % 24) - 12)
        rows.append(
            {
                "site_id": int(site_id),
                "peak_hour_utc": peak_utc,
                "peak_mean_temp": round(float(series.loc[peak_utc]), 2),
                "offset_hours": offset,
            }
        )
    return pd.DataFrame(rows)


def _interpolate_circular_degrees(series: pd.Series) -> pd.Series:
    """Nội suy góc phương vị [0, 360] theo thành phần (sin, cos), giữ nguyên điểm đo thật."""
    if series.isna().all() or series.notna().all():
        return series
    rad = np.deg2rad(series.to_numpy(dtype=np.float64))
    sin_s = pd.Series(np.sin(rad), index=series.index).interpolate(
        method="linear", limit_direction="both"
    )
    cos_s = pd.Series(np.cos(rad), index=series.index).interpolate(
        method="linear", limit_direction="both"
    )
    deg = np.rad2deg(np.arctan2(sin_s, cos_s)) % 360.0
    # Trường hợp hiếm hai đầu đối diện đúng 180 độ khiến sin ≈ 0 và cos ≈ 0
    degenerate = (sin_s.abs() < 1e-9) & (cos_s.abs() < 1e-9)
    if degenerate.any():
        deg = deg.mask(degenerate).ffill().bfill()
    return series.where(series.notna(), deg)


def prepare_weather(
    weather: pd.DataFrame,
    *,
    align_tz: bool = True,
    build_grid: bool = True,
    interpolate: bool = True,
    add_missing_flags: bool = True,
    missing_flag_threshold: float = 0.05,
    verbose: bool = True,
) -> pd.DataFrame:
    """Chuẩn hóa bảng thời tiết (2016–2018) theo yêu cầu Task A.

    Các bước thực hiện:
    1. Căn chỉnh múi giờ từ UTC sang giờ địa phương ước lượng theo đỉnh nhiệt độ 14h.
    2. Tạo đủ lưới giờ liên tục 2016-01-01 00:00 -> 2018-12-31 23:00 cho từng site,
       bảo đảm không trùng khóa (site_id, timestamp).
    3. Ghi nhận cờ `<cột>_missing` (int8) trước khi nội suy cho các cột thiếu nhiều
       (tỷ lệ thiếu trên lưới >= missing_flag_threshold, mặc định 5%).
    4. Nội suy tuyến tính theo từng site (nội suy vòng tròn sin/cos cho `wind_direction`);
       cột thiếu 100% ở một site được giữ nguyên NaN.
    5. Giữ nguyên đầy đủ tên các cột gốc.
    """
    df = weather.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.drop_duplicates(subset=["site_id", "timestamp"], keep="first")

    if align_tz:
        offsets_df = estimate_site_offsets(df)
        if verbose:
            print("[Task A] Bảng độ lệch múi giờ ước lượng (offset = 14 - peak_hour_utc):")
            print(offsets_df.to_string(index=False))
        offset_map = offsets_df.set_index("site_id")["offset_hours"]
        df["timestamp"] = df["timestamp"] + pd.to_timedelta(
            df["site_id"].map(offset_map), unit="h"
        )
        df = df.drop_duplicates(subset=["site_id", "timestamp"], keep="first")

    sites = sorted(df["site_id"].unique())
    if build_grid:
        full_ts = pd.date_range(GRID_START, GRID_END, freq="h")
        grid = pd.MultiIndex.from_product(
            [sites, full_ts], names=["site_id", "timestamp"]
        ).to_frame(index=False)
        out = grid.merge(df, on=["site_id", "timestamp"], how="left", validate="1:1")
    else:
        out = df.sort_values(["site_id", "timestamp"]).reset_index(drop=True)

    # Ghi nhận cờ thiếu TRƯỚC khi nội suy
    flag_cols: list[str] = []
    if add_missing_flags:
        for col in WEATHER_VALUE_COLS:
            if out[col].isna().mean() >= missing_flag_threshold:
                flag_name = f"{col}_missing"
                out[flag_name] = out[col].isna().astype("int8")
                flag_cols.append(flag_name)

    # Nội suy theo từng site; cột thiếu 100% cả site tự động giữ NaN
    if interpolate:
        out = out.sort_values(["site_id", "timestamp"]).reset_index(drop=True)
        for col in WEATHER_VALUE_COLS:
            if col == "wind_direction":
                out[col] = (
                    out.groupby("site_id", sort=False)[col]
                    .transform(_interpolate_circular_degrees)
                    .astype("float32")
                )
            else:
                out[col] = (
                    out.groupby("site_id", sort=False)[col]
                    .transform(
                        lambda s: s
                        if s.isna().all()
                        else s.interpolate(method="linear", limit_direction="both")
                    )
                    .astype("float32")
                )
    else:
        for col in WEATHER_VALUE_COLS:
            out[col] = out[col].astype("float32")

    ordered_cols = WEATHER_BASE_COLS + flag_cols
    return out[ordered_cols].reset_index(drop=True)


def _encode_unknown_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo cột phân nhóm rời rạc có nhóm 0='không rõ' cho year_built và floor_count.

    Giữ nguyên giá trị gốc trong `year_built` và `floor_count` để không làm lệch
    các phép toán số học ở bước tạo đặc trưng (Task C).
    """
    yb = df["year_built"]
    yb_group = np.zeros(len(df), dtype=np.int8)
    yb_group[(yb < 1930)] = 1
    yb_group[(yb >= 1930) & (yb < 1950)] = 2
    yb_group[(yb >= 1950) & (yb < 1970)] = 3
    yb_group[(yb >= 1970) & (yb < 1990)] = 4
    yb_group[(yb >= 1990) & (yb < 2010)] = 5
    yb_group[(yb >= 2010)] = 6
    df["year_built_group"] = yb_group

    fc = df["floor_count"]
    fc_group = np.zeros(len(df), dtype=np.int8)
    fc_group[(fc == 1)] = 1
    fc_group[(fc >= 2) & (fc <= 3)] = 2
    fc_group[(fc >= 4) & (fc <= 6)] = 3
    fc_group[(fc >= 7)] = 4
    df["floor_count_group"] = fc_group
    return df


def _impute_building_metadata(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Điền thiếu year_built và floor_count bằng KNN hoặc IterativeImputer (MICE).

    Chỉ dùng metadata tòa nhà (log1p(square_feet), one-hot primary_use, year_built,
    floor_count) — tuyệt đối không dùng meter_reading để tránh rò rỉ dữ liệu.
    """
    yb_min, yb_max = float(df["year_built"].min()), float(df["year_built"].max())
    fc_min, fc_max = float(df["floor_count"].min()), float(df["floor_count"].max())

    num_df = pd.DataFrame(
        {
            "log_sqft": np.log1p(df["square_feet"].astype(np.float64)),
            "year_built": df["year_built"].astype(np.float64),
            "floor_count": df["floor_count"].astype(np.float64),
        },
        index=df.index,
    )
    use_dummies = pd.get_dummies(
        pd.Categorical(df["primary_use"], categories=C.PRIMARY_USES),
        prefix="use",
        dtype=np.float64,
    )
    use_dummies.index = df.index

    scaler = StandardScaler()
    scaled_num = scaler.fit_transform(num_df)
    X_in = np.hstack([scaled_num, use_dummies.to_numpy()])

    if method == "knn":
        imputer = KNNImputer(n_neighbors=5, weights="distance")
    elif method == "iterative":
        imputer = IterativeImputer(max_iter=20, random_state=C.SEED)
    else:
        raise ValueError(f"Unsupported imputation method: {method}")

    X_imp = imputer.fit_transform(X_in)
    num_imp = scaler.inverse_transform(X_imp[:, :3])

    yb_filled = np.clip(np.rint(num_imp[:, 1]), yb_min, yb_max)
    fc_filled = np.clip(np.rint(num_imp[:, 2]), fc_min, fc_max)

    df["year_built"] = np.where(df["year_built"].notna(), df["year_built"], yb_filled).astype(
        "float32"
    )
    df["floor_count"] = np.where(df["floor_count"].notna(), df["floor_count"], fc_filled).astype(
        "float32"
    )
    return df


def prepare_building(
    building: pd.DataFrame,
    *,
    strategy: str = "iterative",
    add_missing_flags: bool = False,
) -> pd.DataFrame:
    """Chuẩn hóa bảng metadata tòa nhà theo yêu cầu Task A.

    Các chiến lược xử lý thiếu year_built / floor_count (khác phương pháp nhóm trước):
    - 'keep_nan':      giữ nguyên NaN để mô hình cây tự rẽ nhánh.
    - 'unknown_group': giữ cột gốc và thêm nhóm rời rạc có nhãn 0='không rõ'.
    - 'knn':           điền bằng KNNImputer trên log1p(square_feet) và primary_use.
    - 'iterative':     điền bằng IterativeImputer (MICE / BayesianRidge).
    """
    valid_strategies = {"keep_nan", "unknown_group", "knn", "iterative"}
    if strategy not in valid_strategies:
        raise ValueError(f"strategy phải thuộc {valid_strategies}, nhận được: {strategy!r}")

    df = building.copy()
    assert df["building_id"].is_unique, "building_metadata có building_id bị trùng!"

    if add_missing_flags:
        df["year_built_missing"] = df["year_built"].isna().astype("int8")
        df["floor_count_missing"] = df["floor_count"].isna().astype("int8")

    if strategy == "keep_nan":
        df["year_built"] = df["year_built"].astype("float32")
        df["floor_count"] = df["floor_count"].astype("float32")
    elif strategy == "unknown_group":
        df["year_built"] = df["year_built"].astype("float32")
        df["floor_count"] = df["floor_count"].astype("float32")
        df = _encode_unknown_groups(df)
    elif strategy in {"knn", "iterative"}:
        df = _impute_building_metadata(df, method=strategy)

    assert len(df) == len(building), "prepare_building làm thay đổi số dòng!"
    return df


def validate_weather(
    weather_prepared: pd.DataFrame,
    weather_raw: pd.DataFrame | None = None,
    *,
    expect_full_grid: bool = True,
    expect_interpolated: bool = True,
) -> dict:
    """Kiểm tra toàn vẹn bảng thời tiết sau prepare_weather."""
    missing_base = [c for c in WEATHER_BASE_COLS if c not in weather_prepared.columns]
    assert not missing_base, f"Thiếu cột thời tiết gốc: {missing_base}"

    n_dup = int(weather_prepared.duplicated(subset=["site_id", "timestamp"]).sum())
    assert n_dup == 0, f"Phát hiện {n_dup} khóa (site_id, timestamp) bị trùng!"

    n_sites = int(weather_prepared["site_id"].nunique())
    if expect_full_grid:
        expected_rows = n_sites * EXPECTED_HOURS_PER_SITE
        assert len(weather_prepared) == expected_rows, (
            f"Sai số dòng lưới giờ: {len(weather_prepared)} != {expected_rows}"
        )
        per_site_counts = weather_prepared.groupby("site_id")["timestamp"].nunique()
        assert (per_site_counts == EXPECTED_HOURS_PER_SITE).all(), (
            f"Có site không đủ {EXPECTED_HOURS_PER_SITE} giờ!"
        )
        assert weather_prepared["timestamp"].min() == pd.Timestamp(GRID_START)
        assert weather_prepared["timestamp"].max() == pd.Timestamp(GRID_END)

    all_nan_pairs: list[tuple[int, str]] = []
    if weather_raw is not None:
        for site_id, g_raw in weather_raw.groupby("site_id"):
            g_prep = weather_prepared[weather_prepared["site_id"] == site_id]
            for col in WEATHER_VALUE_COLS:
                if g_raw[col].isna().all():
                    assert g_prep[col].isna().all(), (
                        f"Cột {col} thiếu 100% ở site {site_id} nhưng đã bị điền!"
                    )
                    all_nan_pairs.append((int(site_id), col))
                elif expect_interpolated:
                    n_na = int(g_prep[col].isna().sum())
                    assert n_na == 0, (
                        f"Site {site_id}, cột {col} vẫn còn {n_na} NaN sau nội suy!"
                    )

    wd = weather_prepared["wind_direction"].dropna()
    assert (wd >= 0).all() and (wd <= 360).all(), "wind_direction vượt khỏi [0, 360]!"

    flag_cols = [c for c in weather_prepared.columns if c.endswith("_missing")]
    for c in flag_cols:
        vals = set(weather_prepared[c].unique())
        assert vals.issubset({0, 1}), f"Cờ {c} chứa giá trị ngoài {{0, 1}}: {vals}"

    return {
        "rows": len(weather_prepared),
        "n_sites": n_sites,
        "duplicates": n_dup,
        "flag_cols": flag_cols,
        "all_nan_site_cols": all_nan_pairs,
    }


def validate_building(
    building_prepared: pd.DataFrame,
    building_raw: pd.DataFrame,
) -> dict:
    """Kiểm tra toàn vẹn bảng tòa nhà sau prepare_building."""
    missing_base = [c for c in BUILDING_BASE_COLS if c not in building_prepared.columns]
    assert not missing_base, f"Thiếu cột tòa nhà gốc: {missing_base}"

    assert len(building_prepared) == len(building_raw), (
        f"Thay đổi số dòng building: {len(building_prepared)} != {len(building_raw)}"
    )
    assert building_prepared["building_id"].is_unique, "Trùng building_id sau prepare_building!"
    assert (
        building_prepared["building_id"].to_numpy() == building_raw["building_id"].to_numpy()
    ).all(), "Thứ tự hoặc tập building_id bị thay đổi!"

    for col in ["site_id", "primary_use", "square_feet"]:
        assert (building_prepared[col].to_numpy() == building_raw[col].to_numpy()).all(), (
            f"Cột gốc {col} bị sửa đổi!"
        )

    return {
        "rows": len(building_prepared),
        "unique_buildings": int(building_prepared["building_id"].nunique()),
        "columns": list(building_prepared.columns),
        "year_built_na": int(building_prepared["year_built"].isna().sum()),
        "floor_count_na": int(building_prepared["floor_count"].isna().sum()),
    }


def plot_temperature_alignment(
    weather_raw: pd.DataFrame,
    weather_aligned: pd.DataFrame,
    save_path: str | Path,
) -> Path:
    """Vẽ đường nhiệt độ trung bình theo giờ trong ngày trước và sau khi căn múi giờ."""
    import matplotlib.pyplot as plt

    raw_ts = pd.to_datetime(weather_raw["timestamp"])
    aln_ts = pd.to_datetime(weather_aligned["timestamp"])

    before = (
        weather_raw.assign(_h=raw_ts.dt.hour)
        .groupby(["site_id", "_h"])["air_temperature"]
        .mean()
        .unstack("_h")
    )
    after = (
        weather_aligned.assign(_h=aln_ts.dt.hour)
        .groupby(["site_id", "_h"])["air_temperature"]
        .mean()
        .unstack("_h")
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    cmap = plt.get_cmap("tab20")
    hours = np.arange(24)

    for idx, site_id in enumerate(before.index):
        color = cmap(idx / max(1, len(before.index)))
        axes[0].plot(hours, before.loc[site_id], color=color, alpha=0.85, linewidth=1.6, label=f"Site {site_id}")
        axes[1].plot(hours, after.loc[site_id], color=color, alpha=0.85, linewidth=1.6, label=f"Site {site_id}")

    axes[0].axvline(14, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="Mốc 14h")
    axes[1].axvline(14, color="black", linestyle="--", linewidth=1.2, alpha=0.7, label="Mốc 14h")

    axes[0].set_title("Trước căn múi giờ (Giờ UTC gốc)", fontsize=12, fontweight="bold")
    axes[1].set_title("Sau căn múi giờ (Giờ địa phương ước lượng)", fontsize=12, fontweight="bold")
    for ax in axes:
        ax.set_xlabel("Giờ trong ngày (0–23)")
        ax.set_xticks(range(0, 24, 2))
        ax.grid(True, linestyle=":", alpha=0.5)
    axes[0].set_ylabel("Nhiệt độ không khí trung bình (°C)")
    axes[1].legend(ncol=2, fontsize=8, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    fig.suptitle("Nhiệt độ trung bình theo giờ của 16 site trước và sau căn múi giờ", fontsize=13, fontweight="bold")
    fig.tight_layout()

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run_self_checks() -> None:
    """Chạy toàn bộ kiểm tra toàn vẹn dữ liệu Task A trên dữ liệu thật."""
    from src.common import build_base

    bldg_raw = pd.read_csv(C.DATA_DIR / "building_metadata.csv")
    w_raw = pd.concat(
        [
            pd.read_csv(C.DATA_DIR / f"weather_{s}.csv", parse_dates=["timestamp"])
            for s in ("train", "test")
        ],
        ignore_index=True,
    )

    print("=== 1. Kiểm tra prepare_weather(weather) ===")
    w_prep = prepare_weather(w_raw)
    w_info = validate_weather(w_prep, w_raw, expect_full_grid=True, expect_interpolated=True)
    print("validate_weather PASSED:", w_info)

    after_peak = (
        w_prep.assign(_h=w_prep["timestamp"].dt.hour)
        .groupby(["site_id", "_h"])["air_temperature"]
        .mean()
        .unstack("_h")
        .idxmax(axis=1)
    )
    print("Giờ đỉnh nhiệt độ sau căn múi giờ (16 site):", after_peak.to_dict())
    assert (after_peak == PEAK_LOCAL_HOUR).all(), f"Có site không đạt đỉnh tại {PEAK_LOCAL_HOUR}h!"

    print("\n=== 2. Kiểm tra prepare_building(building) trên 4 chiến lược ===")
    for strat in ("keep_nan", "unknown_group", "knn", "iterative"):
        b_prep = prepare_building(bldg_raw, strategy=strat, add_missing_flags=True)
        b_info = validate_building(b_prep, bldg_raw)
        yb = b_prep["year_built"]
        fc = b_prep["floor_count"]
        print(
            f"  strategy={strat:13s} | rows={b_info['rows']} | "
            f"yb_na={b_info['year_built_na']:4d} (min={yb.min():.0f}, med={yb.median():.0f}, max={yb.max():.0f}) | "
            f"fc_na={b_info['floor_count_na']:4d} (min={fc.min():.0f}, med={fc.median():.0f}, max={fc.max():.0f}) | "
            f"cols={len(b_prep.columns)}"
        )

    b_default = prepare_building(bldg_raw)
    validate_building(b_default, bldg_raw)

    print("\n=== 3. Kiểm tra ghép với common.build_base ===")
    df_sample = pd.read_csv(C.DATA_DIR / "train.csv", nrows=50_000, parse_dates=["timestamp"])
    base = build_base(df_sample, b_default, w_prep)
    assert len(base) == len(df_sample)
    print(f"build_base PASSED: shape={base.shape}, giữ nguyên {len(base):,} dòng.")
    print("TẤT CẢ KIỂM TRA ĐỀU ĐẠT!")


if __name__ == "__main__":
    run_self_checks()

