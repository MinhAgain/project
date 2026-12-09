"""Mandatory contract and anomaly-cleaning tests for src.cleaning (Task B).

Gate coverage: G1 (Task B integration & B05 verification), G9 (QA regression).
"""

from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from src import cleaning, common
from tests.conftest import (
    assert_frame_unmodified,
    cast_timestamp_unit,
    make_synthetic_base,
    make_synthetic_building,
    make_synthetic_train,
    make_synthetic_weather,
)


def _make_site_panel(
    *,
    site_id: int,
    meter: int,
    n_buildings: int,
    n_zero_buildings: int,
    timestamps: pd.DatetimeIndex,
    pos_value: float = 100.0,
    bid_offset: int = 0,
) -> pd.DataFrame:
    """Helper producing a site-meter hourly panel with exact count of zero-reading buildings."""
    frames: list[pd.DataFrame] = []
    for i in range(n_buildings):
        val = 0.0 if i < n_zero_buildings else pos_value
        frames.append(
            pd.DataFrame(
                {
                    "building_id": np.full(len(timestamps), bid_offset + i, dtype=np.int64),
                    "site_id": np.full(len(timestamps), site_id, dtype=np.int64),
                    "meter": np.full(len(timestamps), meter, dtype=np.int64),
                    "timestamp": timestamps,
                    "meter_reading": np.full(len(timestamps), val, dtype=np.float64),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 1. Contract, Signature, Immutability & Upstream Synthetic Suite
# ---------------------------------------------------------------------------


def test_make_clean_mask_single_arg_signature_empty_and_no_mutation() -> None:
    sig = inspect.signature(cleaning.make_clean_mask)
    required = [
        p.name
        for p in sig.parameters.values()
        if p.default is inspect.Parameter.empty
    ]
    assert required == ["train_df"]

    df = pd.DataFrame(
        {
            "building_id": [0, 0, 1, 2],
            "site_id": [0, 0, 0, 2],
            "meter": [0, 0, 1, 0],
            "timestamp": pd.to_datetime(
                [
                    "2016-05-20 23:00:00",
                    "2016-05-21 00:00:00",
                    "2016-03-01 00:00:00",
                    "2016-03-01 00:00:00",
                ]
            ),
            "meter_reading": [0.0, 50.0, 0.0, 25.0],
        },
        index=pd.Index([42, 7, 99, 13], name="orig_row"),
    )
    snapshot = df.copy(deep=True)
    mask = cleaning.make_clean_mask(df)
    assert isinstance(mask, np.ndarray)
    assert mask.ndim == 1
    assert mask.dtype == bool
    assert len(mask) == len(df)
    np.testing.assert_array_equal(mask, np.array([False, True, True, True]))
    assert_frame_unmodified(df, snapshot)

    empty = df.iloc[:0].copy()
    empty_mask = cleaning.make_clean_mask(empty)
    assert isinstance(empty_mask, np.ndarray)
    assert empty_mask.dtype == bool
    assert empty_mask.shape == (0,)


def test_upstream_run_synthetic_tests() -> None:
    assert callable(getattr(cleaning, "run_synthetic_tests", None))
    cleaning.run_synthetic_tests()


# ---------------------------------------------------------------------------
# 2. Rule B01: Site 0 Meter 0 Error Window (< 2016-05-21)
# ---------------------------------------------------------------------------


def test_b01_site0_error_exact_boundary_and_scope() -> None:
    df = pd.DataFrame(
        {
            "building_id": [0, 0, 0, 1, 2, 3, 4, 5],
            "site_id": [0, 0, 0, 0, 0, 0, 1, 8],
            "meter": [0, 0, 0, 1, 2, 3, 0, 0],
            "timestamp": pd.to_datetime(
                [
                    "2016-05-20 23:00:00",  # drop (zero before cutoff)
                    "2016-04-15 12:00:00",  # drop (NON-ZERO ramp before cutoff!)
                    "2016-05-21 00:00:00",  # keep (exact cutoff)
                    "2016-02-01 00:00:00",  # keep (meter 1)
                    "2016-02-01 00:00:00",  # keep (meter 2)
                    "2016-02-01 00:00:00",  # keep (meter 3)
                    "2016-02-01 00:00:00",  # keep (site 1)
                    "2016-02-01 00:00:00",  # keep (site 8)
                ]
            ),
            "meter_reading": [0.0, 123.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    expected = np.array([False, False, True, True, True, True, True, True])
    np.testing.assert_array_equal(cleaning.rule_site0_error(df), expected)
    np.testing.assert_array_equal(cleaning.make_clean_mask(df), expected)


# ---------------------------------------------------------------------------
# 3. Rule B03a: Simultaneous Site Zero Outage & Seasonal Zero Protection
# ---------------------------------------------------------------------------


def test_b03a_min_buildings_guard() -> None:
    ts = pd.date_range("2016-07-01 00:00:00", periods=24, freq="h")
    # 4 buildings (< min_buildings=5) all zero -> MUST be kept.
    df_small = _make_site_panel(
        site_id=4, meter=0, n_buildings=4, n_zero_buildings=4, timestamps=ts
    )
    assert cleaning.make_clean_mask(df_small).all()

    # 5 buildings (== min_buildings=5) all zero -> MUST be dropped.
    df_min = _make_site_panel(
        site_id=4, meter=0, n_buildings=5, n_zero_buildings=5, timestamps=ts
    )
    assert (~cleaning.make_clean_mask(df_min)).all()


@pytest.mark.parametrize(
    ("meter", "n_bldg", "n_zero_below", "n_zero_at"),
    [
        (0, 5, 3, 4),    # threshold 0.80: 0.60 keep, 0.80 drop
        (1, 10, 8, 9),   # threshold 0.90: 0.80 keep, 0.90 drop
        (2, 20, 16, 17), # threshold 0.85: 0.80 keep, 0.85 drop
        (3, 10, 8, 9),   # threshold 0.90: 0.80 keep, 0.90 drop
    ],
)
def test_b03a_per_meter_thresholds_and_positive_row_kept(
    meter: int,
    n_bldg: int,
    n_zero_below: int,
    n_zero_at: int,
) -> None:
    ts_below = pd.date_range("2016-06-01 00:00:00", periods=12, freq="h")
    ts_at = pd.date_range("2016-06-10 00:00:00", periods=12, freq="h")
    df_below = _make_site_panel(
        site_id=2,
        meter=meter,
        n_buildings=n_bldg,
        n_zero_buildings=n_zero_below,
        timestamps=ts_below,
    )
    df_at = _make_site_panel(
        site_id=2,
        meter=meter,
        n_buildings=n_bldg,
        n_zero_buildings=n_zero_at,
        timestamps=ts_at,
    )
    df = pd.concat([df_below, df_at], ignore_index=True)
    mask = cleaning.make_clean_mask(df)

    # Below threshold: 100% kept.
    assert mask[: len(df_below)].all()
    # At exact threshold: only zero readings dropped; positive buildings kept.
    at_part = df_at.copy()
    at_part["keep"] = mask[len(df_below) :]
    assert (~at_part.loc[at_part["meter_reading"] == 0.0, "keep"]).all()
    assert at_part.loc[at_part["meter_reading"] > 0.0, "keep"].all()


@pytest.mark.parametrize("meter", [1, 2, 3])
def test_b03a_duration_cap_168h_protects_seasonal_zeros_m1_m3(meter: int) -> None:
    # Exactly 168h (<= cap): treated as short outage -> dropped.
    ts_168 = pd.date_range("2016-06-01 00:00:00", periods=168, freq="h")
    df_168 = _make_site_panel(
        site_id=6, meter=meter, n_buildings=6, n_zero_buildings=6, timestamps=ts_168
    )
    assert (~cleaning.make_clean_mask(df_168)).all()

    # Exactly 169h (> cap): treated as legitimate seasonal shutdown -> PROTECTED (kept).
    ts_169 = pd.date_range("2016-01-01 00:00:00", periods=169, freq="h")
    df_169 = _make_site_panel(
        site_id=6, meter=meter, n_buildings=6, n_zero_buildings=6, timestamps=ts_169
    )
    assert cleaning.make_clean_mask(df_169).all()


def test_b03a_meter0_has_no_upper_duration_cap() -> None:
    # Meter 0 max_duration_hours is None -> even a 500h site-wide zero blackout is dropped.
    ts_500 = pd.date_range("2016-07-01 00:00:00", periods=500, freq="h")
    df_m0 = _make_site_panel(
        site_id=9, meter=0, n_buildings=6, n_zero_buildings=6, timestamps=ts_500
    )
    assert (~cleaning.make_clean_mask(df_m0)).all()


def test_b03a_time_gap_breaks_across_held_out_cv_month() -> None:
    """Consecutive outage runs MUST break at dt != 1h (e.g., held-out CV month gap)."""
    # 100h M1 zeros at end of Jan + missing Feb + 100h M1 zeros at start of Mar.
    # Because dt > 1h breaks the run, each segment is 100h <= 168h (dropped),
    # unlike a contiguous 200h seasonal zero spell (kept).
    t_jan = pd.date_range("2016-01-27 20:00:00", periods=100, freq="h")
    t_mar = pd.date_range("2016-03-01 00:00:00", periods=100, freq="h")
    df_gapped = _make_site_panel(
        site_id=6, meter=1, n_buildings=6, n_zero_buildings=6, timestamps=t_jan.append(t_mar)
    )
    assert (~cleaning.make_clean_mask(df_gapped)).all()

    t_contig = pd.date_range("2016-01-01 00:00:00", periods=200, freq="h")
    df_contig = _make_site_panel(
        site_id=6, meter=1, n_buildings=6, n_zero_buildings=6, timestamps=t_contig
    )
    assert cleaning.make_clean_mask(df_contig).all()


def test_b03a_large_site_no_int8_overflow() -> None:
    """Real sites have up to 274 buildings (>127 int8 max); groupby sum must not overflow."""
    ts = pd.date_range("2016-08-01 00:00:00", periods=6, freq="h")
    df_big = _make_site_panel(
        site_id=3, meter=1, n_buildings=280, n_zero_buildings=260, timestamps=ts
    )
    mask = cleaning.make_clean_mask(df_big)
    assert (~mask[df_big["meter_reading"].to_numpy() == 0.0]).all()
    assert mask[df_big["meter_reading"].to_numpy() > 0.0].all()


def test_b03a_bitpack_vs_multiindex_fallback_parity() -> None:
    ts = pd.date_range("2016-08-10 00:00:00", periods=18, freq="h")
    df_fast = _make_site_panel(
        site_id=5, meter=0, n_buildings=6, n_zero_buildings=5, timestamps=ts
    )
    # site_id=300 (>= 256) forces the pd.MultiIndex fallback branch in rule_site_zero_outage.
    df_fallback = df_fast.copy()
    df_fallback["site_id"] = 300

    m_fast = cleaning.rule_site_zero_outage(df_fast, **cleaning.SITE_ZERO_STRICT)
    m_fallback = cleaning.rule_site_zero_outage(df_fallback, **cleaning.SITE_ZERO_STRICT)
    np.testing.assert_array_equal(m_fast, m_fallback)


# ---------------------------------------------------------------------------
# 4. Site 8 Protection, B05 Combination & Alignment
# ---------------------------------------------------------------------------


def test_site8_meter0_daily_24h_flatline_protected() -> None:
    ts = pd.date_range("2016-05-01 00:00:00", periods=24 * 10, freq="h")
    daily = np.array([42.0, 51.5, 48.0, 63.2, 55.0, 39.8, 41.1, 58.4, 60.0, 49.9])
    vals = np.repeat(daily, 24)
    df_s8 = pd.DataFrame(
        {
            "building_id": 800,
            "site_id": 8,
            "meter": 0,
            "timestamp": ts,
            "meter_reading": vals,
        }
    )
    assert cleaning.make_clean_mask(df_s8).all()
    assert cleaning.rule_flatline(df_s8, **cleaning.FLATLINE_STRICT).all()


def test_b05_exact_combination_and_rejected_rules_off_by_default() -> None:
    rng = np.random.default_rng(7)
    # 1) Site 0 M0 before cutoff (non-zero & zero) -> DROPPED by B01
    t_s0 = pd.date_range("2016-04-01 00:00:00", periods=12, freq="h")
    df_s0 = pd.DataFrame(
        {
            "building_id": 0,
            "site_id": 0,
            "meter": 0,
            "timestamp": t_s0,
            "meter_reading": np.where(np.arange(12) == 0, 15.0, 0.0),
        }
    )
    # 2) Site 9 M0 simultaneous outage (6/6 zero for 24h) -> DROPPED by B03a
    t_out = pd.date_range("2016-07-01 00:00:00", periods=24, freq="h")
    df_out = _make_site_panel(
        site_id=9, meter=0, n_buildings=6, n_zero_buildings=6, timestamps=t_out, bid_offset=100
    )
    # 3) Single-building 80h stuck positive sensor -> KEPT (flatline OFF in B05)
    t_flat = pd.date_range("2016-06-01 00:00:00", periods=80, freq="h")
    df_flat = pd.DataFrame(
        {
            "building_id": 200,
            "site_id": 2,
            "meter": 0,
            "timestamp": t_flat,
            "meter_reading": 77.7,
        }
    )
    # 4) Single-building 200h zero on M0 -> KEPT (flatline OFF, only 1 bldg < 5)
    t_z = pd.date_range("2016-08-01 00:00:00", periods=200, freq="h")
    df_z = pd.DataFrame(
        {
            "building_id": 201,
            "site_id": 2,
            "meter": 0,
            "timestamp": t_z,
            "meter_reading": 0.0,
        }
    )
    # 5) Extreme 500k spike on M2 -> KEPT (Hampel OFF in B05)
    t_sp = pd.date_range("2016-09-01 00:00:00", periods=200, freq="h")
    v_sp = 300.0 + rng.normal(0.0, 10.0, 200)
    v_sp[100] = 500_000.0
    df_sp = pd.DataFrame(
        {
            "building_id": 300,
            "site_id": 13,
            "meter": 2,
            "timestamp": t_sp,
            "meter_reading": v_sp,
        }
    )

    df = pd.concat([df_s0, df_out, df_flat, df_z, df_sp], ignore_index=True)
    m_b05 = cleaning.make_clean_mask(df)
    m_b01 = cleaning.rule_site0_error(df)
    m_b03a = cleaning.rule_site_zero_outage(df, **cleaning.SITE_ZERO_STRICT)

    np.testing.assert_array_equal(m_b05, m_b01 & m_b03a)
    assert (~m_b05[df["building_id"].to_numpy() == 0]).all()
    assert (~m_b05[df["site_id"].to_numpy() == 9]).all()
    assert m_b05[df["building_id"].to_numpy() == 200].all()
    assert m_b05[df["building_id"].to_numpy() == 201].all()
    assert m_b05[df["building_id"].to_numpy() == 300].all()


def test_unsorted_rows_and_non_zero_index_alignment() -> None:
    bldg = make_synthetic_building(sites=(0, 1, 8), buildings_per_site=6, seed=42)
    tr = make_synthetic_train(bldg, months=(1, 5, 7, 10), hours_per_month=36, seed=42)
    df = tr.merge(bldg[["building_id", "site_id"]], on="building_id", how="left")

    mask_orig = cleaning.make_clean_mask(df)
    assert (~mask_orig).any(), "Expected at least some B01/B03a anomalies in synthetic train"

    perm = np.random.default_rng(2026).permutation(len(df))
    custom_index = pd.Index(10_000 + np.arange(len(df)) * 3)
    df_shuf = df.iloc[perm].copy()
    df_shuf.index = custom_index
    snap = df_shuf.copy(deep=True)

    mask_shuf = cleaning.make_clean_mask(df_shuf)
    assert_frame_unmodified(df_shuf, snap)
    np.testing.assert_array_equal(mask_shuf, mask_orig[perm])


def test_timestamp_resolution_parity(datetime_unit: str) -> None:
    bldg = make_synthetic_building(sites=(0, 1), buildings_per_site=6, seed=5)
    tr = make_synthetic_train(bldg, meters=(0, 1), months=(1, 7), hours_per_month=24, seed=5)
    df_ns = tr.merge(bldg[["building_id", "site_id"]], on="building_id", how="left")
    ref = cleaning.make_clean_mask(df_ns)

    df_cast = cast_timestamp_unit(df_ns, datetime_unit)
    np.testing.assert_array_equal(cleaning.make_clean_mask(df_cast), ref)

    df_str = df_ns.copy()
    df_str["timestamp"] = df_ns["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    np.testing.assert_array_equal(cleaning.make_clean_mask(df_str), ref)


def test_nan_meter_reading_handled_without_crash() -> None:
    ts = pd.date_range("2016-06-01 00:00:00", periods=80, freq="h")
    vals = np.full(80, 50.0, dtype=np.float64)
    vals[10:15] = np.nan
    df = pd.DataFrame(
        {
            "building_id": 1,
            "site_id": 1,
            "meter": 0,
            "timestamp": ts,
            "meter_reading": vals,
        }
    )
    for fn in (
        cleaning.make_clean_mask,
        lambda d: cleaning.rule_flatline(d, **cleaning.FLATLINE_STRICT),
        lambda d: cleaning.rule_hampel_log1p(d, **cleaning.HAMPEL_STRICT),
    ):
        m = fn(df)
        assert isinstance(m, np.ndarray) and m.dtype == bool and len(m) == len(df)
        # NaN interrupts flatline run (10h + 65h < 72h) and is not falsely flagged by Hampel.
        assert m[10:15].all()


def test_ablation_registry_and_optional_hampel_non_hourly_fallback() -> None:
    expected_ids = {"B01", "B02a", "B02b", "B03a", "B03b", "B04a", "B04b", "B05", "B05b"}
    assert expected_ids.issubset(set(cleaning.ABLATION_REGISTRY.keys()))
    desc, fn = cleaning.get_ablation_clean_fn("B05")
    assert isinstance(desc, str) and callable(fn)
    with pytest.raises(ValueError):
        cleaning.get_ablation_clean_fn("B99_UNKNOWN")

    # Non-hourly timestamps (30-min intervals) trigger the DatetimeIndex rolling fallback.
    rng = np.random.default_rng(19)
    ts = pd.date_range("2016-06-01 00:00:00", periods=200, freq="30min")
    vals = 100.0 + rng.normal(0.0, 3.0, size=200)
    vals[100] = 500_000.0
    df = pd.DataFrame(
        {
            "building_id": 1,
            "site_id": 1,
            "meter": 0,
            "timestamp": ts,
            "meter_reading": vals,
        }
    )
    mask = cleaning.rule_hampel_log1p(df, **cleaning.HAMPEL_STRICT)
    assert mask.dtype == bool and len(mask) == len(df)
    assert not mask[100], "Extreme spike should be flagged in non-hourly Hampel fallback"


# ---------------------------------------------------------------------------
# 5. Integration with Verbatim src.common.run_cv
# ---------------------------------------------------------------------------


class _FastConstantModel:
    """Tiny deterministic model for fast run_cv contract checks (no LightGBM overhead)."""

    def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None):
        self.mean_ = float(np.mean(y_log)) if len(y_log) > 0 else 0.0
        return self

    def predict(self, X) -> np.ndarray:
        return np.full(len(X), self.mean_, dtype=np.float64)


def test_run_cv_cleans_only_outer_train_and_never_drops_validation_rows() -> None:
    bldg = make_synthetic_building(sites=(0, 1, 8), buildings_per_site=6, seed=42)
    weather = make_synthetic_weather(
        sites=(0, 1, 8),
        start="2016-01-01 00:00:00",
        end="2016-12-31 23:00:00",
        seed=42,
    )
    train = make_synthetic_train(
        bldg,
        meters=(0, 1, 2, 3),
        months=tuple(range(1, 13)),
        hours_per_month=24,
        seed=42,
    )
    base = make_synthetic_base(train, bldg, weather, prepare=False)

    call_log: list[tuple[int, int, int, set[int]]] = []

    def spy_clean(tr_df: pd.DataFrame) -> np.ndarray:
        mask = cleaning.make_clean_mask(tr_df)
        months_seen = set(tr_df["timestamp"].dt.month.unique().tolist())
        call_log.append((int(tr_df["meter"].iloc[0]), len(tr_df), int((~mask).sum()), months_seen))
        return mask

    scores, oof = common.run_cv(
        base,
        clean_fn=spy_clean,
        features=common.BasicFeatures,
        model=_FastConstantModel,
    )

    # Validation rows must NEVER be dropped from OOF predictions.
    assert len(oof) == len(base)
    assert np.isfinite(oof).all(), "OOF contains NaN or inf!"
    assert (oof >= 0.0).all(), "OOF must be clipped >= 0 on log1p scale"

    # 4 meters x 4 folds = 16 clean_fn invocations; each receives strictly 9 outer-train months.
    assert len(call_log) == 16
    total_dropped = sum(dropped for _, _, dropped, _ in call_log)
    assert total_dropped > 0, "Expected B05 to drop injected Site 0 / outage anomalies on train"
    for _, _, _, months_seen in call_log:
        assert len(months_seen) == 9

    for key in ("rmsle", "rmsle_all_rows", "rmsle_meter0", "rmsle_meter1", "rmsle_meter2", "rmsle_meter3"):
        assert key in scores and np.isfinite(scores[key])

    # Verify eval_mask excludes Site 0 M0 < 2016-05-21 from masked `rmsle`, NOT `rmsle_all_rows`.
    y_log = np.log1p(base["meter_reading"].to_numpy())
    keep = common.eval_mask(base)
    assert (~keep).any()
    assert np.isclose(scores["rmsle"], common.rmsle_from_log(y_log[keep], oof[keep]), atol=1e-12)
    assert np.isclose(scores["rmsle_all_rows"], common.rmsle_from_log(y_log, oof), atol=1e-12)
    assert not np.isclose(scores["rmsle"], scores["rmsle_all_rows"])
