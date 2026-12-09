"""Mandatory feature-engineering contract tests for src.features (Task C).

Gate coverage: G2 (Task C functionality & schema), G9 (QA regression).
"""

from __future__ import annotations

import inspect
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import common, data as data_mod, features as feat_mod
from tests.conftest import (
    assert_frame_unmodified,
    make_synthetic_building,
    make_synthetic_train,
    make_synthetic_weather,
)

CANONICAL_MISSING_FLAGS = [
    "cloud_coverage_missing",
    "precip_depth_1_hr_missing",
    "sea_level_pressure_missing",
    "wind_direction_missing",
]

PHYSICAL_WEATHER_COLS = [
    "relative_humidity",
    "apparent_temperature",
    "dew_point_depression",
    "hdd_hourly",
    "cdd_hourly",
    "wind_dir_sin",
    "wind_dir_cos",
]

ROLLING_WEATHER_COLS = [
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
]

TARGET_STAT_COLS = [
    "te_bldg_mean",
    "te_bldg_std",
    "te_bldg_hour_mean",
    "te_bldg_dow_mean",
    "te_bldg_how_mean",
    "te_site_hour_mean",
    "te_bldg_log_count",
]

BASIC_FEATURE_COLS = [
    "building_id",
    "primary_use_code",
    "square_feet",
    "air_temperature",
    "dew_temperature",
    "hour",
    "dayofweek",
]


def _make_enriched_base(
    *,
    hours_per_month: int = 36,
    months: tuple[int, ...] = tuple(range(1, 13)),
    meters: tuple[int, ...] = (0,),
    seed: int = 42,
) -> pd.DataFrame:
    """Build a small realistic base DataFrame already joined with prepared + enriched weather."""
    bldg_raw = make_synthetic_building(sites=(0, 1, 8), buildings_per_site=6, seed=seed)
    bldg = data_mod.prepare_building(bldg_raw)
    w_raw = make_synthetic_weather(
        sites=(0, 1, 8),
        start="2016-01-01 00:00:00",
        end="2016-12-31 23:00:00",
        drop_rows_per_site=0,
        seed=seed,
    )
    w_prep = data_mod.prepare_weather(w_raw, build_grid=False, verbose=False)
    w_feat = feat_mod.add_weather_features(w_prep)
    tr = make_synthetic_train(
        bldg_raw,
        meters=meters,
        months=months,
        hours_per_month=hours_per_month,
        seed=seed,
    )
    # Add clear seasonal contrast across months so target statistics vary meaningfully.
    month_factor = 1.0 + 0.15 * np.sin(2.0 * np.pi * (tr["timestamp"].dt.month.to_numpy() - 1) / 12.0)
    tr["meter_reading"] = tr["meter_reading"] * month_factor
    return common.build_base(tr, bldg, w_feat)


def _all_off_kwargs() -> dict[str, bool]:
    return {
        "use_expanded_meta": False,
        "use_calendar": False,
        "use_physical_weather": False,
        "use_rolling_weather": False,
        "use_operating_schedule": False,
        "use_target_stats": False,
    }


def _all_on_kwargs() -> dict[str, bool]:
    return {k: True for k in _all_off_kwargs()}


def _assert_valid_feature_matrix(
    X: pd.DataFrame,
    expected_len: int,
    categorical_cols: list[str],
    fb: feat_mod.FeatureBuilder,
) -> None:
    assert isinstance(X, pd.DataFrame)
    assert len(X) == expected_len
    assert X.columns.is_unique, "Duplicate feature column names!"
    assert list(X.columns) == list(fb.feature_names_)

    forbidden = {"meter_reading", "row_id", "timestamp", "primary_use"}
    assert forbidden.isdisjoint(set(X.columns)), f"Forbidden cols found: {forbidden & set(X.columns)}"

    for col in X.columns:
        assert pd.api.types.is_numeric_dtype(X[col].dtype), f"Non-numeric column {col}: {X[col].dtype}"
        arr = X[col].to_numpy(dtype=np.float64)
        assert not np.isinf(arr).any(), f"Infinite values in feature column {col}"

    for ccol in categorical_cols:
        assert ccol in X.columns, f"Missing categorical col {ccol}"
        assert pd.api.types.is_integer_dtype(
            X[ccol].dtype
        ), f"Categorical col {ccol} must be integer dtype, got {X[ccol].dtype}"
        assert (X[ccol].to_numpy() >= 0).all(), f"Negative code in categorical col {ccol}"


# ---------------------------------------------------------------------------
# 1. add_weather_features Tests
# ---------------------------------------------------------------------------


def test_add_weather_features_signature_and_no_mutation() -> None:
    sig = inspect.signature(feat_mod.add_weather_features)
    required = [
        p.name for p in sig.parameters.values() if p.default is inspect.Parameter.empty
    ]
    assert required == ["weather_prepared"]
    assert sig.parameters["base_temp_c"].default == pytest.approx(18.3)
    assert sig.parameters["include_physical"].default is True
    assert sig.parameters["include_rolling"].default is True

    ts = pd.date_range("2016-05-01 00:00:00", periods=80, freq="h")
    w = pd.DataFrame(
        {
            "site_id": 0,
            "timestamp": ts,
            "air_temperature": np.linspace(10.0, 30.0, 80, dtype=np.float32),
            "cloud_coverage": np.float32(3.0),
            "dew_temperature": np.linspace(5.0, 20.0, 80, dtype=np.float32),
            "precip_depth_1_hr": np.float32(0.0),
            "sea_level_pressure": np.float32(1013.0),
            "wind_direction": np.linspace(0.0, 359.0, 80, dtype=np.float32),
            "wind_speed": np.float32(4.0),
        }
    )
    snap = w.copy(deep=True)
    out = feat_mod.add_weather_features(w)
    assert_frame_unmodified(w, snap)
    assert len(out) == len(w)
    for col in w.columns:
        assert col in out.columns


def test_add_weather_features_physical_formulas_and_bounds() -> None:
    ts = pd.date_range("2016-07-01 00:00:00", periods=7, freq="h")
    air = np.array([20.0, 20.0, 20.0, 10.3, 18.3, 25.3, 22.0], dtype=np.float32)
    dew = np.array([20.0, 15.0, 5.0, 5.0, 10.0, 15.0, 24.0], dtype=np.float32)  # last: Td > T
    wdir = np.array([0.0, 90.0, 180.0, 270.0, 360.0, 45.0, np.nan], dtype=np.float32)
    wspd = np.array([2.0, 2.0, 2.0, 5.0, 0.0, 10.0, 3.0], dtype=np.float32)

    w = pd.DataFrame(
        {
            "site_id": 0,
            "timestamp": ts,
            "air_temperature": air,
            "cloud_coverage": np.float32(1.0),
            "dew_temperature": dew,
            "precip_depth_1_hr": np.float32(0.0),
            "sea_level_pressure": np.float32(1013.0),
            "wind_direction": wdir,
            "wind_speed": wspd,
        }
    )
    out = feat_mod.add_weather_features(w, include_physical=True, include_rolling=False)

    for col in PHYSICAL_WEATHER_COLS:
        assert col in out.columns
        assert out[col].dtype == np.float32, f"{col} should be float32, got {out[col].dtype}"
        vals = out[col].to_numpy(dtype=np.float64)
        assert not np.isinf(vals).any(), f"{col} contains inf"
    for col in ROLLING_WEATHER_COLS:
        assert col not in out.columns

    rh = out["relative_humidity"].to_numpy()
    assert np.all((rh >= 0.0) & (rh <= 100.0))
    assert np.isclose(rh[0], 100.0, atol=1e-3), "Saturated air (T == Td) must have RH == 100"
    assert rh[0] > rh[1] > rh[2], "RH must decrease as dew point drops at fixed T"
    assert np.isclose(rh[6], 100.0, atol=1e-3), "Supersaturated Td > T must clip RH to 100"

    # Steadman BoM apparent temperature (°C): check formula closeness & humidity monotonicity.
    at = out["apparent_temperature"].to_numpy()
    assert at[0] > at[1] > at[2], "Apparent temperature must increase with humidity at fixed T & wind"
    e0 = (rh[0] / 100.0) * 6.105 * np.exp(17.27 * 20.0 / (237.7 + 20.0))
    at0_expected = 20.0 + 0.33 * e0 - 0.70 * 2.0 - 4.00
    assert np.isclose(at[0], at0_expected, atol=0.5)

    # Dew point depression = T - Td
    np.testing.assert_allclose(out["dew_point_depression"].to_numpy(), air - dew, atol=1e-5)

    # HDD / CDD at default base_temp_c = 18.3 C
    np.testing.assert_allclose(
        out["hdd_hourly"].to_numpy()[[3, 4, 5]],
        np.array([8.0, 0.0, 0.0], dtype=np.float32),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        out["cdd_hourly"].to_numpy()[[3, 4, 5]],
        np.array([0.0, 0.0, 7.0], dtype=np.float32),
        atol=1e-4,
    )
    assert (out["hdd_hourly"] >= 0.0).all() and (out["cdd_hourly"] >= 0.0).all()

    # Custom base_temp_c = 20.0 C
    out_20 = feat_mod.add_weather_features(
        w, base_temp_c=20.0, include_physical=True, include_rolling=False
    )
    assert np.isclose(out_20["hdd_hourly"].iloc[4], 1.7, atol=1e-4)
    assert np.isclose(out_20["cdd_hourly"].iloc[5], 5.3, atol=1e-4)

    # Circular wind components
    wsin = out["wind_dir_sin"].to_numpy()
    wcos = out["wind_dir_cos"].to_numpy()
    np.testing.assert_allclose(wsin[:6] ** 2 + wcos[:6] ** 2, 1.0, atol=1e-5)
    np.testing.assert_allclose([wsin[0], wcos[0]], [0.0, 1.0], atol=1e-5)
    np.testing.assert_allclose([wsin[1], wcos[1]], [1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose([wsin[2], wcos[2]], [0.0, -1.0], atol=1e-5)
    np.testing.assert_allclose([wsin[3], wcos[3]], [-1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose([wsin[4], wcos[4]], [0.0, 1.0], atol=1e-5)  # 360 == 0
    assert np.isnan(wsin[6]) and np.isnan(wcos[6])


def test_add_weather_features_rolling_accuracy_and_unsorted_order_preserved() -> None:
    ts = pd.date_range("2016-03-01 00:00:00", periods=96, freq="h")
    s0_temp = np.arange(96, dtype=np.float32) * 0.5
    s0_dew = np.arange(96, dtype=np.float32) * 0.25
    s1_temp = np.full(96, 15.0, dtype=np.float32)
    s1_dew = np.full(96, 10.0, dtype=np.float32)

    df_sorted = pd.concat(
        [
            pd.DataFrame(
                {
                    "site_id": 0,
                    "timestamp": ts,
                    "air_temperature": s0_temp,
                    "cloud_coverage": np.float32(0.0),
                    "dew_temperature": s0_dew,
                    "precip_depth_1_hr": np.float32(0.0),
                    "sea_level_pressure": np.float32(1012.0),
                    "wind_direction": np.float32(90.0),
                    "wind_speed": np.float32(2.0),
                }
            ),
            pd.DataFrame(
                {
                    "site_id": 1,
                    "timestamp": ts,
                    "air_temperature": s1_temp,
                    "cloud_coverage": np.float32(0.0),
                    "dew_temperature": s1_dew,
                    "precip_depth_1_hr": np.float32(0.0),
                    "sea_level_pressure": np.float32(1012.0),
                    "wind_direction": np.float32(180.0),
                    "wind_speed": np.float32(3.0),
                }
            ),
        ],
        ignore_index=True,
    )

    out_sorted = feat_mod.add_weather_features(
        df_sorted, include_physical=False, include_rolling=True
    )
    for col in PHYSICAL_WEATHER_COLS:
        assert col not in out_sorted.columns
    for col in ROLLING_WEATHER_COLS:
        assert col in out_sorted.columns
        assert out_sorted[col].dtype == np.float32
        assert not np.isinf(out_sorted[col].to_numpy(dtype=np.float64)).any()

    # Verify exact trailing rolling stats at full-window indices on site 0 (rows 0..95).
    idx_80 = 80
    w24 = s0_temp[idx_80 - 23 : idx_80 + 1]
    w72 = s0_temp[idx_80 - 71 : idx_80 + 1]
    assert np.isclose(out_sorted.loc[idx_80, "air_temp_roll_mean_24h"], w24.mean(), atol=1e-4)
    assert np.isclose(out_sorted.loc[idx_80, "air_temp_roll_min_24h"], w24.min(), atol=1e-4)
    assert np.isclose(out_sorted.loc[idx_80, "air_temp_roll_max_24h"], w24.max(), atol=1e-4)
    assert np.isclose(
        out_sorted.loc[idx_80, "air_temp_range_24h"], w24.max() - w24.min(), atol=1e-4
    )
    assert np.isclose(out_sorted.loc[idx_80, "air_temp_roll_mean_72h"], w72.mean(), atol=1e-4)
    assert np.isclose(
        out_sorted.loc[idx_80, "dew_temp_roll_mean_24h"],
        s0_dew[idx_80 - 23 : idx_80 + 1].mean(),
        atol=1e-4,
    )
    assert np.isclose(
        out_sorted.loc[idx_80, "dew_temp_roll_mean_72h"],
        s0_dew[idx_80 - 71 : idx_80 + 1].mean(),
        atol=1e-4,
    )
    assert np.isclose(out_sorted.loc[idx_80, "air_temp_diff_1h"], 0.5, atol=1e-5)
    assert np.isclose(out_sorted.loc[idx_80, "air_temp_diff_24h"], 12.0, atol=1e-5)

    # Constant site 1 must have std == 0.0, range == 0.0, diff == 0.0 (zero bleed from site 0!).
    s1_row = out_sorted.iloc[96 + 75]
    assert np.isclose(s1_row["air_temp_roll_mean_24h"], 15.0, atol=1e-5)
    assert np.isclose(s1_row["air_temp_roll_std_24h"], 0.0, atol=1e-5)
    assert np.isclose(s1_row["air_temp_roll_std_72h"], 0.0, atol=1e-5)
    assert np.isclose(s1_row["air_temp_range_24h"], 0.0, atol=1e-5)
    assert np.isclose(s1_row["air_temp_diff_1h"], 0.0, atol=1e-5)
    assert np.isclose(s1_row["air_temp_diff_24h"], 0.0, atol=1e-5)

    # Unsorted input with non-default index must restore exact input row order!
    perm = np.random.default_rng(321).permutation(len(df_sorted))
    df_shuf = df_sorted.iloc[perm].copy()
    df_shuf.index = pd.Index(500 + np.arange(len(df_shuf)) * 2)
    snap = df_shuf.copy(deep=True)

    out_shuf = feat_mod.add_weather_features(
        df_shuf, include_physical=False, include_rolling=True
    )
    assert_frame_unmodified(df_shuf, snap)
    np.testing.assert_array_equal(out_shuf["site_id"].to_numpy(), df_shuf["site_id"].to_numpy())
    np.testing.assert_array_equal(out_shuf["timestamp"].to_numpy(), df_shuf["timestamp"].to_numpy())
    for col in ROLLING_WEATHER_COLS:
        np.testing.assert_array_equal(
            out_shuf[col].to_numpy(),
            out_sorted[col].to_numpy()[perm],
            err_msg=f"Order mismatch in {col} for unsorted input",
        )


def test_add_weather_features_all_nan_site_safe_and_chunk_invariant() -> None:
    w_raw = make_synthetic_weather(
        sites=(0, 8),
        start="2016-01-01 00:00:00",
        end="2016-01-15 23:00:00",
        all_nan_site_cols=((8, "cloud_coverage"), (8, "wind_direction")),
        drop_rows_per_site=0,
        seed=13,
    )
    w_prep = data_mod.prepare_weather(w_raw, build_grid=False, verbose=False)
    w_feat = feat_mod.add_weather_features(w_prep)
    assert w_feat.loc[w_feat["site_id"] == 8, "wind_dir_sin"].isna().all()
    assert w_feat.loc[w_feat["site_id"] == 8, "wind_dir_cos"].isna().all()
    for col in PHYSICAL_WEATHER_COLS + ROLLING_WEATHER_COLS:
        assert not np.isinf(w_feat[col].to_numpy(dtype=np.float64)).any()

    # Precomputed weather timeline guarantees chunked test join == batch test join.
    bldg = data_mod.prepare_building(make_synthetic_building(sites=(0, 8), buildings_per_site=2))
    ts = pd.date_range("2016-01-01 00:00:00", periods=200, freq="h")
    test_df = pd.DataFrame(
        {
            "row_id": np.arange(200),
            "building_id": np.where(np.arange(200) % 2 == 0, 0, 2),
            "meter": 0,
            "timestamp": ts,
        }
    )
    batch = common.build_base(test_df, bldg, w_feat)
    chunks = pd.concat(
        [common.build_base(test_df.iloc[i : i + 37], bldg, w_feat) for i in range(0, 200, 37)],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(batch, chunks, check_exact=True)


# ---------------------------------------------------------------------------
# 2. FeatureBuilder Contract & Toggle Tests (C00..C07)
# ---------------------------------------------------------------------------


def test_feature_builder_zero_arg_constructor_and_no_mutation() -> None:
    base = _make_enriched_base(hours_per_month=24, months=(1, 2, 5, 6, 9, 10))
    tr = base[base["timestamp"].dt.month.isin([2, 5, 6, 9, 10])].copy()
    va = base[base["timestamp"].dt.month == 1].copy()
    test_no_y = va.drop(columns=["meter_reading"]).copy()

    snap_tr = tr.copy(deep=True)
    snap_va = va.copy(deep=True)
    snap_te = test_no_y.copy(deep=True)

    fb = feat_mod.FeatureBuilder()
    ret = fb.fit(tr)
    assert ret is fb
    assert hasattr(fb, "categorical_cols") and isinstance(fb.categorical_cols, list)
    assert hasattr(fb, "feature_names_") and isinstance(fb.feature_names_, list)
    assert fb.is_frozen_ is False

    X_tr = fb.transform(tr)
    X_va = fb.transform(va)
    X_te = fb.transform(test_no_y)

    _assert_valid_feature_matrix(X_tr, len(tr), fb.categorical_cols, fb)
    _assert_valid_feature_matrix(X_va, len(va), fb.categorical_cols, fb)
    _assert_valid_feature_matrix(X_te, len(test_no_y), fb.categorical_cols, fb)
    assert list(X_tr.columns) == list(X_va.columns) == list(X_te.columns)
    assert [X_tr[c].dtype for c in X_tr.columns] == [X_te[c].dtype for c in X_te.columns]

    assert_frame_unmodified(tr, snap_tr)
    assert_frame_unmodified(va, snap_va)
    assert_frame_unmodified(test_no_y, snap_te)


def test_feature_builder_c00_matches_basic_features_exact_7_columns() -> None:
    base = _make_enriched_base(hours_per_month=24, months=(1, 2, 3, 4))
    fb = feat_mod.FeatureBuilder(**_all_off_kwargs())
    X_c00 = fb.fit_transform_train(base)
    X_basic = common.BasicFeatures().fit(base).transform(base)

    assert list(X_c00.columns) == BASIC_FEATURE_COLS
    assert list(X_c00.columns) == list(X_basic.columns)
    for col in BASIC_FEATURE_COLS:
        np.testing.assert_allclose(
            X_c00[col].to_numpy(dtype=np.float64),
            X_basic[col].to_numpy(dtype=np.float64),
            rtol=0.0,
            atol=1e-6,
            equal_nan=True,
        )


def test_feature_builder_per_group_toggles_c01_through_c07() -> None:
    base = _make_enriched_base(hours_per_month=24, months=(1, 2, 3, 4, 6, 7))
    tr = base[base["timestamp"].dt.month != 1].copy()
    va = base[base["timestamp"].dt.month == 1].drop(columns=["meter_reading"]).copy()

    # C01: expanded meta + canonical 4 Task A missing flags (DEC-020: precip_depth_1_hr_missing!)
    kw_c01 = {**_all_off_kwargs(), "use_expanded_meta": True}
    fb_c01 = feat_mod.FeatureBuilder(**kw_c01)
    X_c01 = fb_c01.fit_transform_train(tr)
    _assert_valid_feature_matrix(X_c01, len(tr), fb_c01.categorical_cols, fb_c01)
    for flag in CANONICAL_MISSING_FLAGS:
        assert flag in X_c01.columns, f"Missing canonical Task A flag {flag} in C01 (DEC-020)"
    for meta_col in ("year_built", "floor_count", "cloud_coverage", "precip_depth_1_hr"):
        assert meta_col in X_c01.columns

    # C02: calendar / cyclical
    kw_c02 = {**_all_off_kwargs(), "use_calendar": True}
    fb_c02 = feat_mod.FeatureBuilder(**kw_c02)
    X_c02 = fb_c02.fit_transform_train(tr)
    _assert_valid_feature_matrix(X_c02, len(tr), fb_c02.categorical_cols, fb_c02)
    assert set(X_c02.columns) > set(BASIC_FEATURE_COLS)
    if "hour_of_week" in X_c02.columns:
        assert int(X_c02["hour_of_week"].min()) >= 0
        assert int(X_c02["hour_of_week"].max()) <= 167
    if "month" in X_c02.columns:
        assert int(X_c02["month"].min()) >= 1 and int(X_c02["month"].max()) <= 12

    # C03: physical derived weather
    kw_c03 = {**_all_off_kwargs(), "use_physical_weather": True}
    fb_c03 = feat_mod.FeatureBuilder(**kw_c03)
    X_c03 = fb_c03.fit_transform_train(tr)
    _assert_valid_feature_matrix(X_c03, len(tr), fb_c03.categorical_cols, fb_c03)
    for col in PHYSICAL_WEATHER_COLS:
        assert col in X_c03.columns

    # C04: rolling weather
    kw_c04 = {**_all_off_kwargs(), "use_rolling_weather": True}
    fb_c04 = feat_mod.FeatureBuilder(**kw_c04)
    X_c04 = fb_c04.fit_transform_train(tr)
    _assert_valid_feature_matrix(X_c04, len(tr), fb_c04.categorical_cols, fb_c04)
    for col in ROLLING_WEATHER_COLS:
        assert col in X_c04.columns

    # C05: verifiable operating schedules ONLY — NO country-specific public holidays (DEC-019)
    kw_c05 = {**_all_off_kwargs(), "use_operating_schedule": True}
    fb_c05 = feat_mod.FeatureBuilder(**kw_c05)
    X_c05 = fb_c05.fit_transform_train(tr)
    _assert_valid_feature_matrix(X_c05, len(tr), fb_c05.categorical_cols, fb_c05)
    assert set(X_c05.columns) > set(BASIC_FEATURE_COLS)
    holiday_cols = [c for c in X_c05.columns if "holiday" in c.lower()]
    assert not holiday_cols, f"Country holidays must be omitted per DEC-019, found {holiday_cols}"

    # C06: smoothed log1p target statistics
    kw_c06 = {**_all_off_kwargs(), "use_target_stats": True}
    fb_c06 = feat_mod.FeatureBuilder(**kw_c06)
    X_c06 = fb_c06.fit_transform_train(tr)
    _assert_valid_feature_matrix(X_c06, len(tr), fb_c06.categorical_cols, fb_c06)
    for col in TARGET_STAT_COLS:
        assert col in X_c06.columns, f"Missing locked C06 column {col}"
        assert np.isfinite(X_c06[col].to_numpy(dtype=np.float64)).all(), f"NaN/inf in {col}"

    # C07: all groups combined
    fb_c07 = feat_mod.FeatureBuilder(**_all_on_kwargs())
    X_c07_tr = fb_c07.fit_transform_train(tr)
    X_c07_va = fb_c07.transform_inference(va)
    _assert_valid_feature_matrix(X_c07_tr, len(tr), fb_c07.categorical_cols, fb_c07)
    _assert_valid_feature_matrix(X_c07_va, len(va), fb_c07.categorical_cols, fb_c07)
    assert list(X_c07_tr.columns) == list(X_c07_va.columns)
    for col in CANONICAL_MISSING_FLAGS + PHYSICAL_WEATHER_COLS + ROLLING_WEATHER_COLS + TARGET_STAT_COLS:
        assert col in X_c07_tr.columns


def test_feature_builder_smoothing_ordering_and_row_order_preserved() -> None:
    base = _make_enriched_base(hours_per_month=24, months=(2, 3, 4, 6), seed=21)
    # Give building 0 very high consumption and building 1 very low consumption.
    base.loc[base["building_id"] == 0, "meter_reading"] = 5_000.0
    base.loc[base["building_id"] == 1, "meter_reading"] = 2.0

    perm = np.random.default_rng(99).permutation(len(base))
    shuf = base.iloc[perm].copy()
    shuf.index = pd.Index(1000 + np.arange(len(shuf)) * 5)

    fb_low_m = feat_mod.FeatureBuilder(
        **{**_all_off_kwargs(), "use_target_stats": True},
        smoothing_m=1.0,
        smoothing_m_hour=1.0,
        smoothing_m_dow=1.0,
        smoothing_m_how=1.0,
    )
    fb_high_m = feat_mod.FeatureBuilder(
        **{**_all_off_kwargs(), "use_target_stats": True},
        smoothing_m=500.0,
        smoothing_m_hour=500.0,
        smoothing_m_dow=500.0,
        smoothing_m_how=500.0,
    )
    X_low = fb_low_m.fit_transform_train(shuf)
    X_high = fb_high_m.fit_transform_train(shuf)

    # Row order preserved even with custom index and shuffled rows.
    b0_mask = shuf["building_id"].to_numpy() == 0
    b1_mask = shuf["building_id"].to_numpy() == 1
    assert X_low.loc[b0_mask, "te_bldg_mean"].mean() > X_low.loc[b1_mask, "te_bldg_mean"].mean()
    # Larger smoothing_m shrinks building 0's high estimate further toward site/global prior.
    assert X_high.loc[b0_mask, "te_bldg_mean"].mean() < X_low.loc[b0_mask, "te_bldg_mean"].mean()


def test_feature_builder_unseen_and_missing_categories_fallback() -> None:
    base = _make_enriched_base(hours_per_month=24, months=(2, 3, 4, 6, 7), seed=17)
    fb = feat_mod.FeatureBuilder(**_all_on_kwargs()).fit(base)

    unseen = base.iloc[:4].drop(columns=["meter_reading"]).copy().reset_index(drop=True)
    unseen.loc[0, "building_id"] = 9_999       # unseen building on seen site
    unseen.loc[1, "building_id"] = 9_998       # unseen building on unseen site
    unseen.loc[1, "site_id"] = 99
    unseen.loc[2, "primary_use_code"] = 99     # unseen category code
    unseen.loc[3, "primary_use_code"] = -1     # negative sentinel in raw input
    unseen.loc[3, "year_built"] = np.nan
    unseen.loc[3, "floor_count"] = np.nan

    X_unseen = fb.transform_inference(unseen)
    _assert_valid_feature_matrix(X_unseen, len(unseen), fb.categorical_cols, fb)
    for col in TARGET_STAT_COLS:
        assert np.isfinite(
            X_unseen[col].to_numpy(dtype=np.float64)
        ).all(), f"Unseen group produced NaN/inf in {col}"

    # Verify NaN primary_use_code also maps cleanly to a non-negative integer code.
    unseen_na = base.iloc[:2].drop(columns=["meter_reading"]).copy().reset_index(drop=True)
    unseen_na["primary_use_code"] = unseen_na["primary_use_code"].astype("float32")
    unseen_na.loc[0, "primary_use_code"] = np.nan
    X_na = fb.transform_inference(unseen_na)
    _assert_valid_feature_matrix(X_na, len(unseen_na), fb.categorical_cols, fb)


def test_feature_builder_invalid_mode_and_allow_auto_flag() -> None:
    base = _make_enriched_base(hours_per_month=24, months=(2, 3, 4), seed=8)
    fb = feat_mod.FeatureBuilder(**_all_on_kwargs()).fit(base)
    with pytest.raises(ValueError):
        fb.transform(base, mode="not_a_valid_mode")

    fb_no_auto = feat_mod.FeatureBuilder(**_all_on_kwargs(), allow_auto_train_match=False).fit(base)
    X_auto = fb_no_auto.transform(base)
    assert fb_no_auto.last_transform_mode_ == "inference"
    X_inf = fb_no_auto.transform_inference(base)
    pd.testing.assert_frame_equal(X_auto, X_inf, check_exact=True)


def test_feature_builder_get_schema_and_joblib_reload_parity(tmp_path: Path) -> None:
    base = _make_enriched_base(hours_per_month=24, months=(1, 2, 3, 4, 6), seed=55)
    tr = base[base["timestamp"].dt.month != 1].copy()
    te = base[base["timestamp"].dt.month == 1].drop(columns=["meter_reading"]).copy()

    fb = feat_mod.FeatureBuilder(**_all_on_kwargs())
    X_tr_a = fb.fit_transform_train(tr)
    schema_before = fb.get_schema()
    assert isinstance(schema_before, dict) and len(schema_before) > 0
    X_te_before = fb.transform_inference(te)

    # Repeated fit_transform_train is deterministic.
    fb2 = feat_mod.FeatureBuilder(**_all_on_kwargs())
    X_tr_b = fb2.fit_transform_train(tr)
    pd.testing.assert_frame_equal(X_tr_a, X_tr_b, check_exact=True)
    assert fb2.get_schema() == schema_before

    # Save & reload via joblib; output must match bitwise and be frozen.
    pkl_path = tmp_path / "feature_builder.joblib"
    joblib.dump(fb, pkl_path)
    fb_loaded = joblib.load(pkl_path)

    assert fb_loaded.is_frozen_ is True
    assert list(fb_loaded.feature_names_) == list(fb.feature_names_)
    assert list(fb_loaded.categorical_cols) == list(fb.categorical_cols)
    assert fb_loaded.get_schema() == schema_before

    X_te_after = fb_loaded.transform(te)
    assert fb_loaded.last_transform_mode_ == "inference"
    pd.testing.assert_frame_equal(X_te_before, X_te_after, check_exact=True)
