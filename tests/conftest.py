"""Reusable deterministic synthetic data builders and fixtures for QA tests.

All generators run strictly in memory with zero dependency on multi-GB raw CSVs.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import pytest

PRIMARY_USES_CONTRACT: list[str] = [
    "Education",
    "Entertainment/public assembly",
    "Food sales and service",
    "Healthcare",
    "Lodging/residential",
    "Manufacturing/industrial",
    "Office",
    "Other",
    "Parking",
    "Public services",
    "Religious worship",
    "Retail",
    "Services",
    "Technology/science",
    "Utility",
    "Warehouse/storage",
]

WEATHER_VALUE_COLS: list[str] = [
    "air_temperature",
    "cloud_coverage",
    "dew_temperature",
    "precip_depth_1_hr",
    "sea_level_pressure",
    "wind_direction",
    "wind_speed",
]

DEFAULT_PEAK_UTC_BY_SITE: dict[int, int] = {
    0: 19,  # offset = -5 (US East-like)
    1: 14,  # offset =  0 (UTC/UK-like)
    8: 20,  # offset = -6 (US Central-like)
}


def make_synthetic_building(
    sites: Sequence[int] = (0, 1, 8),
    buildings_per_site: int = 6,
    *,
    seed: int = 42,
    missing_yb_frac: float = 0.45,
    missing_fc_frac: float = 0.55,
) -> pd.DataFrame:
    """Create a deterministic building_metadata DataFrame with >=6 buildings/site."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    bid = 0
    for site_id in sites:
        for j in range(buildings_per_site):
            primary_use = PRIMARY_USES_CONTRACT[(bid + j) % len(PRIMARY_USES_CONTRACT)]
            sqft = int(rng.integers(5_000, 250_000))
            yb = float(rng.integers(1920, 2016))
            fc = float(rng.integers(1, 15))
            rows.append(
                {
                    "site_id": int(site_id),
                    "building_id": bid,
                    "primary_use": primary_use,
                    "square_feet": sqft,
                    "year_built": yb,
                    "floor_count": fc,
                }
            )
            bid += 1

    df = pd.DataFrame(rows)
    n = len(df)
    if n >= 4:
        # Leave at least 2 observed rows per column so imputers remain well-posed.
        n_yb_na = min(max(0, int(round(n * missing_yb_frac))), n - 2)
        n_fc_na = min(max(0, int(round(n * missing_fc_frac))), n - 2)
        if n_yb_na > 0:
            yb_idx = rng.choice(n, size=n_yb_na, replace=False)
            df.loc[yb_idx, "year_built"] = np.nan
        if n_fc_na > 0:
            fc_idx = rng.choice(n, size=n_fc_na, replace=False)
            df.loc[fc_idx, "floor_count"] = np.nan
    return df


def make_synthetic_weather(
    sites: Sequence[int] = (0, 1, 8),
    *,
    peak_utc_by_site: Mapping[int, int] | None = None,
    start: str = "2016-01-01 00:00:00",
    end: str = "2018-12-31 23:00:00",
    all_nan_site_cols: Iterable[tuple[int, str]] = ((8, "cloud_coverage"),),
    missing_rates: Mapping[str, float] | None = None,
    drop_rows_per_site: int = 0,
    seed: int = 42,
) -> pd.DataFrame:
    """Create deterministic hourly weather DataFrame (UTC) with known temp peaks."""
    rng = np.random.default_rng(seed)
    peaks = dict(DEFAULT_PEAK_UTC_BY_SITE)
    if peak_utc_by_site is not None:
        peaks.update({int(k): int(v) for k, v in peak_utc_by_site.items()})

    rates: dict[str, float] = {
        "air_temperature": 0.005,
        "dew_temperature": 0.005,
        "wind_speed": 0.01,
        "cloud_coverage": 0.25,
        "precip_depth_1_hr": 0.20,
        "sea_level_pressure": 0.12,
        "wind_direction": 0.10,
    }
    if missing_rates is not None:
        rates.update({str(k): float(v) for k, v in missing_rates.items()})

    all_nan_set = {(int(s), str(c)) for s, c in all_nan_site_cols}
    timestamps = pd.date_range(start, end, freq="h")
    n_t = len(timestamps)
    hours_utc = timestamps.hour.to_numpy(dtype=np.float64)
    doy = timestamps.dayofyear.to_numpy(dtype=np.float64)

    frames: list[pd.DataFrame] = []
    for s_idx, site_id in enumerate(sites):
        sid = int(site_id)
        peak_utc = peaks.get(sid, (14 + sid) % 24)
        # Strong unique cosine peak at peak_utc (margin > 0.34 C vs adjacent hours).
        seasonal = 8.0 * np.sin(2.0 * np.pi * (doy - 90.0) / 366.0)
        diurnal = 10.0 * np.cos(2.0 * np.pi * (hours_utc - peak_utc) / 24.0)
        air_temp = 18.0 + s_idx * 1.5 + seasonal + diurnal + rng.normal(0.0, 0.2, n_t)
        dew_temp = air_temp - rng.uniform(2.0, 8.0, n_t)
        cloud = rng.integers(0, 10, size=n_t).astype(np.float64)
        precip = rng.choice([-1.0, 0.0, 0.0, 0.0, 3.0, 12.0], size=n_t)
        pressure = 1013.25 + rng.normal(0.0, 5.0, n_t)
        wind_dir = (np.linspace(0.0, 360.0 * 30, n_t) + s_idx * 45.0) % 360.0
        wind_spd = np.abs(rng.normal(3.5, 1.5, n_t))

        site_df = pd.DataFrame(
            {
                "site_id": np.full(n_t, sid, dtype=np.int64),
                "timestamp": timestamps,
                "air_temperature": air_temp,
                "cloud_coverage": cloud,
                "dew_temperature": dew_temp,
                "precip_depth_1_hr": precip,
                "sea_level_pressure": pressure,
                "wind_direction": wind_dir,
                "wind_speed": wind_spd,
            }
        )

        for col in WEATHER_VALUE_COLS:
            if (sid, col) in all_nan_set:
                site_df[col] = np.nan
            else:
                rate = rates.get(col, 0.0)
                if rate > 0.0 and n_t > 4:
                    mask = rng.random(n_t) < rate
                    # Always preserve first/last observed points if rate < 1.
                    mask[0] = False
                    mask[-1] = False
                    site_df.loc[mask, col] = np.nan

        if drop_rows_per_site > 0 and n_t > drop_rows_per_site + 2:
            drop_idx = rng.choice(np.arange(1, n_t - 1), size=drop_rows_per_site, replace=False)
            site_df = site_df.drop(index=drop_idx).reset_index(drop=True)

        frames.append(site_df)

    return pd.concat(frames, ignore_index=True)


def make_synthetic_train(
    building_df: pd.DataFrame | None = None,
    *,
    meters: Sequence[int] = (0, 1, 2, 3),
    months: Sequence[int] = tuple(range(1, 13)),
    hours_per_month: int = 48,
    seed: int = 42,
    inject_site0_error: bool = True,
    inject_site8_24h_step: bool = True,
    inject_outage: bool = True,
) -> pd.DataFrame:
    """Create deterministic 2016 train rows spanning all 4 meters and all 4 CV folds.

    Includes >=6 buildings per site (by default) so B03a simultaneous-zero outage
    thresholds trigger cleanly, Site 0 meter 0 < 2016-05-21 error readings, and
    Site 8 meter 0 daily 24h step flatlines.
    """
    rng = np.random.default_rng(seed)
    if building_df is None:
        building_df = make_synthetic_building(sites=(0, 1, 8), buildings_per_site=6, seed=seed)

    ts_blocks = [
        pd.date_range(f"2016-{m:02d}-01 00:00:00", periods=hours_per_month, freq="h")
        for m in months
    ]
    timestamps = pd.DatetimeIndex(np.concatenate([t.to_numpy() for t in ts_blocks]))
    n_t = len(timestamps)
    hours = timestamps.hour.to_numpy(dtype=np.float64)

    frames: list[pd.DataFrame] = []
    for row in building_df.itertuples(index=False):
        bid = int(row.building_id)
        sid = int(row.site_id)
        base_scale = 20.0 + (float(row.square_feet) / 5_000.0)
        for meter in meters:
            m_int = int(meter)
            diurnal = 1.0 + 0.35 * np.sin(2.0 * np.pi * (hours - 6.0) / 24.0)
            reading = np.maximum(
                1.0,
                base_scale * (1.0 + 0.25 * m_int) * diurnal + rng.normal(0.0, 2.0, n_t),
            )

            # Site 8 meter 0: legitimate 24h daily stepped flatline pattern.
            if inject_site8_24h_step and sid == 8 and m_int == 0:
                n_days = (n_t + 23) // 24
                daily_vals = rng.uniform(40.0, 95.0, size=n_days)
                reading = np.repeat(daily_vals, 24)[:n_t].astype(np.float64)

            # Site 0 meter 0 < 2016-05-21: sensor fault window (mostly 0 + small non-zero ramp).
            if inject_site0_error and sid == 0 and m_int == 0:
                before_cutoff = timestamps < pd.Timestamp("2016-05-21 00:00:00")
                reading = np.where(before_cutoff, 0.0, reading)
                if bid == 0 and before_cutoff.any():
                    # Inject one erroneous non-zero reading before cutoff to test B01.
                    first_pos = int(np.flatnonzero(before_cutoff)[0])
                    reading[first_pos] = 7.5

            frames.append(
                pd.DataFrame(
                    {
                        "building_id": np.full(n_t, bid, dtype=np.int64),
                        "meter": np.full(n_t, m_int, dtype=np.int64),
                        "timestamp": timestamps,
                        "meter_reading": reading.astype(np.float64),
                    }
                )
            )

    train_df = pd.concat(frames, ignore_index=True)

    # Simultaneous site-1 meter-0 outage during first 12h of July (6/6 buildings = 1.0 >= 0.80).
    if inject_outage and 1 in set(building_df["site_id"]) and 0 in set(meters) and 7 in set(months):
        site1_bids = set(building_df.loc[building_df["site_id"] == 1, "building_id"].tolist())
        outage_mask = (
            train_df["building_id"].isin(site1_bids)
            & (train_df["meter"] == 0)
            & (train_df["timestamp"] >= pd.Timestamp("2016-07-01 00:00:00"))
            & (train_df["timestamp"] < pd.Timestamp("2016-07-01 12:00:00"))
        )
        train_df.loc[outage_mask, "meter_reading"] = 0.0

    return train_df.reset_index(drop=True)


def make_synthetic_base(
    train_df: pd.DataFrame | None = None,
    building_df: pd.DataFrame | None = None,
    weather_df: pd.DataFrame | None = None,
    *,
    prepare: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    """Join synthetic train, building, and weather via verbatim src.common.build_base."""
    from src.common import build_base

    if building_df is None:
        building_df = make_synthetic_building(seed=seed)
    if weather_df is None:
        weather_df = make_synthetic_weather(
            sites=tuple(sorted(building_df["site_id"].unique().tolist())),
            start="2016-01-01 00:00:00",
            end="2018-12-31 23:00:00" if prepare else "2016-12-31 23:00:00",
            seed=seed,
        )
    if train_df is None:
        train_df = make_synthetic_train(building_df, seed=seed)

    if prepare:
        from src.data import prepare_building, prepare_weather

        building_df = prepare_building(building_df)
        weather_df = prepare_weather(weather_df, verbose=False)

    return build_base(train_df, building_df, weather_df)


def cast_timestamp_unit(df: pd.DataFrame, unit: str, col: str = "timestamp") -> pd.DataFrame:
    """Return a copy of df with datetime column cast to datetime64[unit]."""
    out = df.copy()
    out[col] = pd.to_datetime(out[col]).astype(f"datetime64[{unit}]")
    return out


def assert_frame_unmodified(df: pd.DataFrame, snapshot: pd.DataFrame) -> None:
    """Assert DataFrame values, dtypes, columns, and index are completely unchanged."""
    assert list(df.columns) == list(snapshot.columns), "Columns were modified!"
    pd.testing.assert_index_equal(df.index, snapshot.index, exact=True)
    pd.testing.assert_frame_equal(df, snapshot, check_dtype=True, check_exact=True)


@pytest.fixture(scope="module")
def _weather_full_cache() -> pd.DataFrame:
    return make_synthetic_weather(
        sites=(0, 1, 8),
        start="2016-01-01 00:00:00",
        end="2018-12-31 23:00:00",
        drop_rows_per_site=24,
        seed=42,
    )


@pytest.fixture
def synthetic_building() -> pd.DataFrame:
    return make_synthetic_building(sites=(0, 1, 8), buildings_per_site=6, seed=42)


@pytest.fixture
def synthetic_weather_full(_weather_full_cache: pd.DataFrame) -> pd.DataFrame:
    return _weather_full_cache.copy(deep=True)


@pytest.fixture
def synthetic_weather_2016() -> pd.DataFrame:
    return make_synthetic_weather(
        sites=(0, 1, 8),
        start="2016-01-01 00:00:00",
        end="2016-12-31 23:00:00",
        seed=42,
    )


@pytest.fixture
def synthetic_train(synthetic_building: pd.DataFrame) -> pd.DataFrame:
    return make_synthetic_train(synthetic_building, hours_per_month=48, seed=42)


@pytest.fixture(params=["ns", "us", "s"])
def datetime_unit(request: pytest.FixtureRequest) -> str:
    return str(request.param)
