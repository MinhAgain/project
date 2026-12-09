"""Mandatory contract and data-preparation tests for src.config, src.common, and src.data.

Gate coverage: G1 (Task A integration & shared contract parity), G9 (QA regression).
"""

from __future__ import annotations

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import common, config as C
from src import data as data_mod
from tests.conftest import (
    PRIMARY_USES_CONTRACT,
    WEATHER_VALUE_COLS,
    assert_frame_unmodified,
    cast_timestamp_unit,
    make_synthetic_building,
    make_synthetic_train,
    make_synthetic_weather,
)


# ---------------------------------------------------------------------------
# 1. Shared Contract Tests: src.config & src.common
# ---------------------------------------------------------------------------


def test_config_contract_constants() -> None:
    assert C.DATA_DIR == Path("data/raw")
    assert C.SEED == 42
    assert C.METERS == [0, 1, 2, 3]
    assert C.N_FOLDS == 4
    assert isinstance(C.PRIMARY_USES, list)
    assert len(C.PRIMARY_USES) == 16
    assert C.PRIMARY_USES == PRIMARY_USES_CONTRACT


def test_common_public_signatures() -> None:
    assert list(inspect.signature(common.rmsle_from_log).parameters) == ["y_log", "pred_log"]
    assert list(inspect.signature(common.load_raw).parameters) == ["split"]
    assert inspect.signature(common.load_raw).parameters["split"].default == "train"
    assert list(inspect.signature(common.build_base).parameters) == ["df", "building", "weather"]
    assert list(inspect.signature(common.fold_id).parameters) == ["timestamp"]
    assert list(inspect.signature(common.eval_mask).parameters) == ["df"]
    assert list(inspect.signature(common.run_cv).parameters) == [
        "base",
        "clean_fn",
        "features",
        "model",
    ]
    assert common.BasicFeatures.categorical_cols == ["building_id", "primary_use_code"]
    assert list(inspect.signature(common.BasicModel.fit).parameters) == [
        "self",
        "X",
        "y_log",
        "categorical_cols",
        "X_val",
        "y_val",
    ]


def test_fold_id_monthly_mapping() -> None:
    ts = pd.Series(pd.to_datetime([f"2016-{m:02d}-15 12:00:00" for m in range(1, 13)]))
    fids = common.fold_id(ts)
    assert isinstance(fids, np.ndarray)
    expected = np.array([0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3])
    np.testing.assert_array_equal(fids, expected)
    for k, expected_months in {
        0: [1, 5, 9],
        1: [2, 6, 10],
        2: [3, 7, 11],
        3: [4, 8, 12],
    }.items():
        actual_months = ts.dt.month[fids == k].tolist()
        assert actual_months == expected_months


def test_eval_mask_excludes_only_site0_meter0_before_cutoff() -> None:
    df = pd.DataFrame(
        {
            "site_id": [0, 0, 0, 0, 0, 0, 1, 8],
            "meter": [0, 0, 0, 1, 2, 3, 0, 0],
            "timestamp": pd.to_datetime(
                [
                    "2016-01-01 00:00:00",  # drop: site 0, m0, < cutoff
                    "2016-05-20 23:00:00",  # drop: exact hour before cutoff
                    "2016-05-21 00:00:00",  # keep: exact cutoff
                    "2016-03-10 12:00:00",  # keep: meter 1
                    "2016-03-10 12:00:00",  # keep: meter 2
                    "2016-03-10 12:00:00",  # keep: meter 3
                    "2016-03-10 12:00:00",  # keep: site 1
                    "2016-02-01 00:00:00",  # keep: site 8
                ]
            ),
        }
    )
    mask = common.eval_mask(df)
    assert isinstance(mask, np.ndarray) and mask.dtype == bool
    np.testing.assert_array_equal(
        mask, np.array([False, False, True, True, True, True, True, True])
    )


def test_rmsle_from_log_matches_manual_and_sklearn() -> None:
    from sklearn.metrics import root_mean_squared_log_error

    y_raw = np.array([0.0, 1.0, 10.5, 250.0, 10_000.0], dtype=np.float64)
    p_raw = np.array([0.2, 0.8, 12.0, 200.0, 9_500.0], dtype=np.float64)
    y_log = np.log1p(y_raw)
    p_log = np.log1p(p_raw)

    score = common.rmsle_from_log(y_log, p_log)
    manual = float(np.sqrt(np.mean((y_log - p_log) ** 2)))
    sk = float(root_mean_squared_log_error(y_raw, p_raw))

    assert isinstance(score, float)
    assert np.isclose(score, manual, rtol=0.0, atol=1e-12)
    assert np.isclose(score, sk, rtol=0.0, atol=1e-12)
    assert common.rmsle_from_log(y_log, y_log) == 0.0


def test_build_base_preserves_rows_order_and_dtypes(
    synthetic_building: pd.DataFrame,
    synthetic_weather_2016: pd.DataFrame,
    synthetic_train: pd.DataFrame,
) -> None:
    perm = np.random.default_rng(123).permutation(len(synthetic_train))
    shuf_train = synthetic_train.iloc[perm].reset_index(drop=True)
    snap_tr = shuf_train.copy(deep=True)
    snap_b = synthetic_building.copy(deep=True)
    snap_w = synthetic_weather_2016.copy(deep=True)

    base = common.build_base(shuf_train, synthetic_building, synthetic_weather_2016)
    assert len(base) == len(shuf_train)
    np.testing.assert_array_equal(base["building_id"].to_numpy(), shuf_train["building_id"].to_numpy())
    np.testing.assert_array_equal(base["meter"].to_numpy(), shuf_train["meter"].to_numpy())
    np.testing.assert_array_equal(base["timestamp"].to_numpy(), shuf_train["timestamp"].to_numpy())
    np.testing.assert_array_equal(
        base["meter_reading"].to_numpy(), shuf_train["meter_reading"].to_numpy()
    )

    assert base["primary_use_code"].dtype == np.int8
    assert base["primary_use_code"].min() >= 0
    assert base["primary_use_code"].max() < len(C.PRIMARY_USES)
    assert base["meter_reading"].dtype == np.float64
    for col in WEATHER_VALUE_COLS + ["year_built", "floor_count"]:
        assert base[col].dtype == np.float32, f"Expected float32 for {col}, got {base[col].dtype}"

    # Also verify test-like input (no meter_reading column).
    test_like = shuf_train.drop(columns=["meter_reading"]).assign(row_id=np.arange(len(shuf_train)))
    base_test = common.build_base(test_like, synthetic_building, synthetic_weather_2016)
    assert len(base_test) == len(test_like)
    assert "meter_reading" not in base_test.columns
    np.testing.assert_array_equal(base_test["row_id"].to_numpy(), test_like["row_id"].to_numpy())

    assert_frame_unmodified(shuf_train, snap_tr)
    assert_frame_unmodified(synthetic_building, snap_b)
    assert_frame_unmodified(synthetic_weather_2016, snap_w)


def test_build_base_rejects_unseen_primary_use(
    synthetic_weather_2016: pd.DataFrame,
) -> None:
    bldg = pd.DataFrame(
        {
            "site_id": [0],
            "building_id": [0],
            "primary_use": ["UnknownCategoryNotInContract"],
            "square_feet": [10_000],
            "year_built": [2000.0],
            "floor_count": [2.0],
        }
    )
    df = pd.DataFrame(
        {
            "building_id": [0],
            "meter": [0],
            "timestamp": pd.to_datetime(["2016-01-01 00:00:00"]),
            "meter_reading": [12.3],
        }
    )
    with pytest.raises((ValueError, TypeError)):
        common.build_base(df, bldg, synthetic_weather_2016)


# ---------------------------------------------------------------------------
# 2. Task A Tests: prepare_weather & estimate_site_offsets
# ---------------------------------------------------------------------------


def test_prepare_weather_single_arg_signature_and_no_mutation(
    synthetic_weather_full: pd.DataFrame,
) -> None:
    sig = inspect.signature(data_mod.prepare_weather)
    required = [
        p.name
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
    ]
    assert required == ["weather"]

    snapshot = synthetic_weather_full.copy(deep=True)
    # Invoke with strictly 1 positional argument per PROJECT_CONTRACT.md.
    out = data_mod.prepare_weather(synthetic_weather_full)
    assert isinstance(out, pd.DataFrame)
    assert_frame_unmodified(synthetic_weather_full, snapshot)


def test_estimate_site_offsets_formula_and_wrap_range() -> None:
    # Covers wrap boundaries: 14-0 -> -10, 14-2 -> -12, 14-3 -> +11, 14-14 -> 0, 14-19 -> -5, 14-23 -> -9.
    expected_peaks = {0: 0, 1: 2, 2: 3, 3: 14, 4: 19, 5: 23}
    expected_offsets = {0: -10, 1: -12, 2: 11, 3: 0, 4: -5, 5: -9}

    w = make_synthetic_weather(
        sites=tuple(expected_peaks.keys()),
        peak_utc_by_site=expected_peaks,
        start="2016-06-01 00:00:00",
        end="2016-06-15 23:00:00",
        all_nan_site_cols=(),
        missing_rates={c: 0.0 for c in WEATHER_VALUE_COLS},
        seed=7,
    )
    offsets_df = data_mod.estimate_site_offsets(w)
    got = dict(zip(offsets_df["site_id"].tolist(), offsets_df["offset_hours"].tolist()))
    assert got == expected_offsets
    for sid, off in got.items():
        assert -12 <= off <= 11
        assert (expected_peaks[sid] + off) % 24 == 14


def test_prepare_weather_full_hourly_grid_unique_keys_and_peak_alignment(
    synthetic_weather_full: pd.DataFrame,
) -> None:
    # Inject duplicate raw (site_id, timestamp) rows to confirm deduplication.
    w_with_dups = pd.concat(
        [synthetic_weather_full, synthetic_weather_full.iloc[:5]], ignore_index=True
    )
    out = data_mod.prepare_weather(w_with_dups, verbose=False)

    n_sites = synthetic_weather_full["site_id"].nunique()
    assert len(out) == n_sites * 26_304
    assert out.duplicated(subset=["site_id", "timestamp"]).sum() == 0
    assert out["timestamp"].min() == pd.Timestamp("2016-01-01 00:00:00")
    assert out["timestamp"].max() == pd.Timestamp("2018-12-31 23:00:00")
    assert (out.groupby("site_id")["timestamp"].nunique() == 26_304).all()

    for col in ["site_id", "timestamp"] + WEATHER_VALUE_COLS:
        assert col in out.columns

    # After timezone alignment, every site's mean air_temperature peaks at 14h local.
    after_peak = (
        out.assign(_h=out["timestamp"].dt.hour)
        .groupby(["site_id", "_h"])["air_temperature"]
        .mean()
        .unstack("_h")
        .idxmax(axis=1)
    )
    assert (after_peak == 14).all(), f"Expected all sites peaking at 14h, got {after_peak.to_dict()}"


def test_prepare_weather_missing_flags_computed_before_interpolation() -> None:
    w = make_synthetic_weather(
        sites=(0, 1, 8),
        start="2016-01-01 00:00:00",
        end="2018-12-31 23:00:00",
        drop_rows_per_site=0,
        seed=42,
    )
    # Site 0 peak_utc=19 -> offset=-5h: UTC 2016-06-15 17:00 shifts to local 2016-06-15 12:00.
    utc_na = pd.Timestamp("2016-06-15 17:00:00")
    utc_obs = pd.Timestamp("2016-06-15 16:00:00")
    utc_next = pd.Timestamp("2016-06-15 18:00:00")
    w.loc[(w["site_id"] == 0) & (w["timestamp"] == utc_na), "cloud_coverage"] = np.nan
    w.loc[(w["site_id"] == 0) & (w["timestamp"] == utc_obs), "cloud_coverage"] = 4.0
    w.loc[(w["site_id"] == 0) & (w["timestamp"] == utc_next), "cloud_coverage"] = 6.0

    out = data_mod.prepare_weather(w, verbose=False)

    expected_flags = {
        "cloud_coverage_missing",
        "precip_depth_1_hr_missing",
        "sea_level_pressure_missing",
        "wind_direction_missing",
    }
    actual_flags = {c for c in out.columns if c.endswith("_missing")}
    assert actual_flags == expected_flags

    for fcol in actual_flags:
        assert out[fcol].dtype == np.int8
        assert set(out[fcol].unique()).issubset({0, 1})
        assert int(out[fcol].sum()) > 0, f"{fcol} should record pre-interpolation NaNs!"

    local_na = pd.Timestamp("2016-06-15 12:00:00")
    local_obs = pd.Timestamp("2016-06-15 11:00:00")
    row_na = out[(out["site_id"] == 0) & (out["timestamp"] == local_na)].iloc[0]
    row_obs = out[(out["site_id"] == 0) & (out["timestamp"] == local_obs)].iloc[0]
    assert int(row_na["cloud_coverage_missing"]) == 1
    assert np.isfinite(row_na["cloud_coverage"]) and np.isclose(row_na["cloud_coverage"], 5.0, atol=1e-4)
    assert int(row_obs["cloud_coverage_missing"]) == 0
    assert np.isclose(row_obs["cloud_coverage"], 4.0, atol=1e-4)


def test_prepare_weather_circular_wind_interpolation() -> None:
    ts = pd.date_range("2016-05-01 00:00:00", periods=10, freq="h")
    wd_in = np.array(
        [
            350.0,
            np.nan,  # 1h wrap gap between 350 and 10 -> ~0/360 deg (NOT 180)
            10.0,
            350.0,
            np.nan,  # 2h asymmetric wrap gap between 350 and 20 -> ~0 deg
            np.nan,  # -> ~10 deg
            20.0,
            0.0,
            np.nan,  # exact 180-deg opposite degenerate pair -> must stay finite
            180.0,
        ],
        dtype=np.float64,
    )
    w = pd.DataFrame(
        {
            "site_id": 0,
            "timestamp": ts,
            "air_temperature": np.linspace(15.0, 24.0, 10),
            "cloud_coverage": 2.0,
            "dew_temperature": 10.0,
            "precip_depth_1_hr": 0.0,
            "sea_level_pressure": 1013.0,
            "wind_direction": wd_in,
            "wind_speed": 3.0,
        }
    )
    out = data_mod.prepare_weather(
        w,
        align_tz=False,
        build_grid=False,
        interpolate=True,
        add_missing_flags=False,
        verbose=False,
    )
    wd = out["wind_direction"].to_numpy()
    assert np.isfinite(wd).all()
    assert (wd >= 0.0).all() and (wd <= 360.0).all()

    # Exact midpoint of 350 and 10 passes through North (0/360), not South (180).
    assert min(abs(wd[1] - 0.0), abs(wd[1] - 360.0)) < 1e-3, f"Got {wd[1]} instead of ~0/360"
    assert abs(wd[1] - 180.0) > 170.0

    # Asymmetric 2h gap 350 -> NaN -> NaN -> 20 passes through North (~0, ~10).
    assert np.cos(np.deg2rad(wd[4])) > 0.98
    assert np.cos(np.deg2rad(wd[5])) > 0.98
    assert abs(((wd[4] - 0.0 + 180.0) % 360.0) - 180.0) < 1.0
    assert abs(((wd[5] - 10.0 + 180.0) % 360.0) - 180.0) < 1.0

    # Observed boundary points preserved untouched.
    assert np.isclose(wd[0], 350.0)
    assert np.isclose(wd[2], 10.0)
    assert np.isclose(wd[7], 0.0)
    assert np.isclose(wd[9], 180.0)

    # Observed 360.0 stays intact.
    w360 = w.copy()
    w360.loc[0, "wind_direction"] = 360.0
    out360 = data_mod.prepare_weather(
        w360, align_tz=False, build_grid=False, add_missing_flags=False, verbose=False
    )
    assert np.isclose(out360.loc[0, "wind_direction"], 360.0)


def test_prepare_weather_all_missing_site_column_stays_nan(
    synthetic_weather_full: pd.DataFrame,
) -> None:
    out = data_mod.prepare_weather(synthetic_weather_full, verbose=False)

    # Site 8 cloud_coverage was 100% NaN in input -> MUST remain 100% NaN.
    s8_cloud = out.loc[out["site_id"] == 8, "cloud_coverage"]
    assert s8_cloud.isna().all()

    # Sites 0 and 1 had partial observations -> MUST have 0 NaNs after interpolation.
    for sid in (0, 1):
        for col in WEATHER_VALUE_COLS:
            n_na = int(out.loc[out["site_id"] == sid, col].isna().sum())
            assert n_na == 0, f"Site {sid} col {col} still has {n_na} NaNs"

    # Non-missing columns at site 8 also fully interpolated.
    for col in WEATHER_VALUE_COLS:
        if col != "cloud_coverage":
            assert int(out.loc[out["site_id"] == 8, col].isna().sum()) == 0


def test_prepare_weather_datetime_resolution_and_build_base_parity(
    synthetic_building: pd.DataFrame,
    synthetic_train: pd.DataFrame,
    datetime_unit: str,
) -> None:
    w_raw = make_synthetic_weather(
        sites=(0, 1, 8),
        start="2016-01-01 00:00:00",
        end="2018-12-31 23:00:00",
        seed=99,
    )
    w_ref = data_mod.prepare_weather(w_raw, verbose=False)
    base_ref = common.build_base(synthetic_train, synthetic_building, w_ref)

    w_cast = cast_timestamp_unit(w_raw, datetime_unit)
    tr_cast = cast_timestamp_unit(synthetic_train, datetime_unit)
    w_out = data_mod.prepare_weather(w_cast, verbose=False)
    base_out = common.build_base(tr_cast, synthetic_building, w_out)

    assert len(base_out) == len(synthetic_train)
    assert base_out["air_temperature"].isna().sum() == 0
    np.testing.assert_allclose(
        base_out["air_temperature"].to_numpy(),
        base_ref["air_temperature"].to_numpy(),
        rtol=0.0,
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        base_out["building_id"].to_numpy(), synthetic_train["building_id"].to_numpy()
    )


def test_prepare_weather_object_dtype_column_interpolation() -> None:
    ts = pd.date_range("2016-04-01 00:00:00", periods=4, freq="h")
    w = pd.DataFrame(
        {
            "site_id": 0,
            "timestamp": ts,
            "air_temperature": pd.Series([10.0, None, None, 16.0], dtype="object"),
            "cloud_coverage": 0.0,
            "dew_temperature": 5.0,
            "precip_depth_1_hr": 0.0,
            "sea_level_pressure": 1012.0,
            "wind_direction": 90.0,
            "wind_speed": 2.0,
        }
    )
    out = data_mod.prepare_weather(
        w, align_tz=False, build_grid=False, add_missing_flags=False, verbose=False
    )
    np.testing.assert_allclose(
        out["air_temperature"].to_numpy(), np.array([10.0, 12.0, 14.0, 16.0], dtype=np.float32)
    )


# ---------------------------------------------------------------------------
# 3. Task A Tests: prepare_building & End-to-End Integration
# ---------------------------------------------------------------------------


def test_prepare_building_single_arg_signature_no_target_and_no_mutation(
    synthetic_building: pd.DataFrame,
) -> None:
    sig = inspect.signature(data_mod.prepare_building)
    required = [
        p.name
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
    ]
    assert required == ["building"]
    assert "meter_reading" not in synthetic_building.columns

    snapshot = synthetic_building.copy(deep=True)
    out = data_mod.prepare_building(synthetic_building)
    assert_frame_unmodified(synthetic_building, snapshot)
    assert len(out) == len(synthetic_building)
    assert out["building_id"].is_unique
    assert int(out["year_built"].isna().sum()) == 0
    assert int(out["floor_count"].isna().sum()) == 0


@pytest.mark.parametrize("strategy", ["keep_nan", "unknown_group", "knn", "iterative"])
def test_prepare_building_all_strategies_preserve_keys_and_bounds(
    synthetic_building: pd.DataFrame,
    strategy: str,
) -> None:
    snap = synthetic_building.copy(deep=True)
    yb_obs = synthetic_building["year_built"].notna()
    fc_obs = synthetic_building["floor_count"].notna()
    yb_min, yb_max = float(synthetic_building["year_built"].min()), float(
        synthetic_building["year_built"].max()
    )
    fc_min, fc_max = float(synthetic_building["floor_count"].min()), float(
        synthetic_building["floor_count"].max()
    )

    out = data_mod.prepare_building(synthetic_building, strategy=strategy, add_missing_flags=True)
    assert_frame_unmodified(synthetic_building, snap)

    assert len(out) == len(synthetic_building)
    assert out["building_id"].is_unique
    for col in ["site_id", "building_id", "primary_use", "square_feet"]:
        np.testing.assert_array_equal(out[col].to_numpy(), synthetic_building[col].to_numpy())

    # Observed entries must never be altered.
    np.testing.assert_allclose(
        out.loc[yb_obs, "year_built"].to_numpy(),
        synthetic_building.loc[yb_obs, "year_built"].to_numpy(),
    )
    np.testing.assert_allclose(
        out.loc[fc_obs, "floor_count"].to_numpy(),
        synthetic_building.loc[fc_obs, "floor_count"].to_numpy(),
    )

    assert set(out["year_built_missing"].unique()).issubset({0, 1})
    assert set(out["floor_count_missing"].unique()).issubset({0, 1})

    if strategy in {"knn", "iterative"}:
        assert int(out["year_built"].isna().sum()) == 0
        assert int(out["floor_count"].isna().sum()) == 0
        assert (out["year_built"] >= yb_min).all() and (out["year_built"] <= yb_max).all()
        assert (out["floor_count"] >= fc_min).all() and (out["floor_count"] <= fc_max).all()
    elif strategy == "keep_nan":
        assert int(out["year_built"].isna().sum()) == int(synthetic_building["year_built"].isna().sum())
        assert int(out["floor_count"].isna().sum()) == int(synthetic_building["floor_count"].isna().sum())
    elif strategy == "unknown_group":
        assert "year_built_group" in out.columns and "floor_count_group" in out.columns
        assert (out.loc[~yb_obs, "year_built_group"] == 0).all()
        assert (out.loc[~fc_obs, "floor_count_group"] == 0).all()


def test_prepare_building_invalid_strategy_and_duplicate_id_rejected(
    synthetic_building: pd.DataFrame,
) -> None:
    with pytest.raises(ValueError):
        data_mod.prepare_building(synthetic_building, strategy="unsupported_method")

    dup = pd.concat([synthetic_building, synthetic_building.iloc[:1]], ignore_index=True)
    with pytest.raises((AssertionError, ValueError)):
        data_mod.prepare_building(dup)


@pytest.mark.parametrize("strategy", ["keep_nan", "unknown_group", "knn", "iterative"])
def test_prepare_building_all_nan_column_guard(strategy: str) -> None:
    """When floor_count is 100% NaN on a small subset, imputers must NOT shift columns."""
    bldg = make_synthetic_building(sites=(0, 1), buildings_per_site=6, seed=11)
    bldg["floor_count"] = np.nan
    yb_obs = bldg["year_built"].notna()
    yb_min, yb_max = float(bldg["year_built"].min()), float(bldg["year_built"].max())

    out = data_mod.prepare_building(bldg, strategy=strategy)
    assert len(out) == len(bldg)
    assert out["floor_count"].isna().all(), "100%-missing floor_count must stay NaN (no column shift)"
    np.testing.assert_allclose(
        out.loc[yb_obs, "year_built"].to_numpy(),
        bldg.loc[yb_obs, "year_built"].to_numpy(),
    )
    if strategy in {"knn", "iterative"}:
        assert int(out["year_built"].isna().sum()) == 0
        assert (out["year_built"] >= yb_min).all() and (out["year_built"] <= yb_max).all()


def test_build_base_end_to_end_with_prepared_task_a_outputs(
    synthetic_building: pd.DataFrame,
    synthetic_weather_full: pd.DataFrame,
    synthetic_train: pd.DataFrame,
) -> None:
    w_prep = data_mod.prepare_weather(synthetic_weather_full, verbose=False)
    b_prep = data_mod.prepare_building(synthetic_building)

    w_info = data_mod.validate_weather(
        w_prep, synthetic_weather_full, expect_full_grid=True, expect_interpolated=True
    )
    b_info = data_mod.validate_building(b_prep, synthetic_building)
    assert w_info["duplicates"] == 0
    assert (8, "cloud_coverage") in w_info["all_nan_site_cols"]
    assert b_info["year_built_na"] == 0 and b_info["floor_count_na"] == 0

    perm = np.random.default_rng(77).permutation(len(synthetic_train))
    tr_shuf = synthetic_train.iloc[perm].reset_index(drop=True)
    base = common.build_base(tr_shuf, b_prep, w_prep)

    assert len(base) == len(tr_shuf)
    np.testing.assert_array_equal(base["building_id"].to_numpy(), tr_shuf["building_id"].to_numpy())
    np.testing.assert_array_equal(base["timestamp"].to_numpy(), tr_shuf["timestamp"].to_numpy())
    assert int(base["air_temperature"].isna().sum()) == 0
    assert int(base["year_built"].isna().sum()) == 0
    assert int(base["floor_count"].isna().sum()) == 0
    assert base.loc[base["site_id"] == 8, "cloud_coverage"].isna().all()
