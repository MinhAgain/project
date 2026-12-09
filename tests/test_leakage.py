"""Mandatory adversarial leakage-verification test suite (Gate G3).

Every test here is NON-NEGOTIABLE: zero skips allowed, bitwise 0.0 diff required
on all label-perturbation and future-perturbation checks.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import cleaning, common, data as data_mod, features as feat_mod
from tests.conftest import (
    make_synthetic_building,
    make_synthetic_train,
    make_synthetic_weather,
)

TARGET_STAT_COLS = [
    "te_bldg_mean",
    "te_bldg_std",
    "te_bldg_hour_mean",
    "te_bldg_dow_mean",
    "te_bldg_how_mean",
    "te_site_hour_mean",
    "te_bldg_log_count",
]

ALL_GROUPS = {
    "use_expanded_meta": True,
    "use_calendar": True,
    "use_physical_weather": True,
    "use_rolling_weather": True,
    "use_operating_schedule": True,
    "use_target_stats": True,
}


def _build_cv_base(
    *,
    months: tuple[int, ...] = tuple(range(1, 13)),
    meters: tuple[int, ...] = (0,),
    hours_per_month: int = 24,
    seed: int = 42,
) -> pd.DataFrame:
    """Build multi-month base DataFrame with strong seasonal contrast across months."""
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
    # Strong month-varying scale guarantees LOMO target stats strictly differ from full-train stats.
    m_arr = tr["timestamp"].dt.month.to_numpy(dtype=np.float64)
    tr["meter_reading"] = tr["meter_reading"] * (0.4 + 0.3 * m_arr)
    return common.build_base(tr, bldg, w_feat)


def _assert_bitwise_equal(a: pd.DataFrame, b: pd.DataFrame, context: str = "") -> None:
    assert list(a.columns) == list(b.columns), f"Column mismatch {context}"
    assert len(a) == len(b), f"Length mismatch {context}"
    for col in a.columns:
        va = a[col].to_numpy()
        vb = b[col].to_numpy()
        assert np.array_equal(va, vb, equal_nan=True), (
            f"LEAKAGE DETECTED in column {col!r} ({context}): "
            f"max_abs_diff={np.nanmax(np.abs(va.astype(np.float64) - vb.astype(np.float64)))}"
        )


# ---------------------------------------------------------------------------
# 1. Outer Validation Target Perturbation
# ---------------------------------------------------------------------------


def test_outer_validation_target_perturbation_bitwise_zero_diff() -> None:
    base = _build_cv_base(months=tuple(range(1, 13)), meters=(0,), hours_per_month=24, seed=42)
    folds = common.fold_id(base["timestamp"])
    tr = base.loc[folds != 0].copy()
    va = base.loc[folds == 0].copy()

    fb = feat_mod.FeatureBuilder(**ALL_GROUPS).fit(tr)
    X_va_orig = fb.transform(va)
    assert fb.last_transform_mode_ == "inference"
    X_va_inf = fb.transform_inference(va)
    _assert_bitwise_equal(X_va_orig, X_va_inf, "va auto vs transform_inference")

    # Perturb validation labels with extreme +1e9 shift.
    va_huge = va.copy()
    va_huge["meter_reading"] = va_huge["meter_reading"] + 1e9
    X_va_huge = fb.transform(va_huge)
    assert fb.last_transform_mode_ == "inference"
    _assert_bitwise_equal(X_va_orig, X_va_huge, "va +1e9 perturbation")

    # Perturb validation labels with random values spanning many orders of magnitude.
    rng = np.random.default_rng(999)
    va_rand = va.copy()
    va_rand["meter_reading"] = np.exp(rng.uniform(0.0, 20.0, size=len(va_rand)))
    X_va_rand = fb.transform(va_rand)
    assert fb.last_transform_mode_ == "inference"
    _assert_bitwise_equal(X_va_orig, X_va_rand, "va random perturbation")

    # Drop meter_reading entirely from validation.
    va_no_y = va.drop(columns=["meter_reading"])
    X_va_no_y = fb.transform(va_no_y)
    assert fb.last_transform_mode_ == "inference"
    _assert_bitwise_equal(X_va_orig, X_va_no_y, "va without target column")

    # Also verify inference maps themselves are untouched by validation labels in base.
    base_adv = base.copy()
    base_adv.loc[folds == 0, "meter_reading"] = 1e11
    fb_adv = feat_mod.FeatureBuilder(**ALL_GROUPS).fit(base_adv.loc[folds != 0].copy())
    _assert_bitwise_equal(
        fb.transform_inference(va_no_y),
        fb_adv.transform_inference(va_no_y),
        "inference maps invariant to outer validation labels",
    )


# ---------------------------------------------------------------------------
# 2. Inner LOMO Block Target Perturbation (Defeats `total - block` Cancellation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("held_month", [2, 4, 7, 10, 12])
def test_inner_lomo_block_perturbation_bitwise_zero_diff(held_month: int) -> None:
    """Perturbing month `held_month` to 1e9/1e12 MUST produce 0.0 diff on `held_month` rows."""
    base = _build_cv_base(months=tuple(range(1, 13)), meters=(0,), hours_per_month=24, seed=42)
    folds = common.fold_id(base["timestamp"])
    tr = base.loc[folds != 0].copy().reset_index(drop=True)  # 9 months: 2,3,4,6,7,8,10,11,12

    in_block = (tr["timestamp"].dt.month == held_month).to_numpy()
    out_block = ~in_block
    assert in_block.any() and out_block.any()

    X_ref = feat_mod.FeatureBuilder(**ALL_GROUPS).fit_transform_train(tr)
    for col in TARGET_STAT_COLS:
        assert np.isfinite(X_ref[col].to_numpy(dtype=np.float64)).all()

    # Adversarial #1: massive 1e9 constant (destroys float64 `total - block` subtraction!).
    tr_huge = tr.copy()
    tr_huge.loc[in_block, "meter_reading"] = 1e9
    X_huge = feat_mod.FeatureBuilder(**ALL_GROUPS).fit_transform_train(tr_huge)
    _assert_bitwise_equal(
        X_ref.loc[in_block], X_huge.loc[in_block], f"LOMO month={held_month} set to 1e9"
    )
    # Sanity: OTHER months MUST reflect the perturbation (proving te_* are genuinely active).
    assert not np.allclose(
        X_ref.loc[out_block, "te_bldg_mean"].to_numpy(),
        X_huge.loc[out_block, "te_bldg_mean"].to_numpy(),
    ), "Target stats outside held-out block did not respond to 1e9 perturbation!"

    # Adversarial #2: alternating 0.0 and 1e12 inside held-out block (tests variance/std leakage).
    tr_alt = tr.copy()
    alt_vals = np.where(np.arange(int(in_block.sum())) % 2 == 0, 0.0, 1e12)
    tr_alt.loc[in_block, "meter_reading"] = alt_vals
    X_alt = feat_mod.FeatureBuilder(**ALL_GROUPS).fit_transform_train(tr_alt)
    _assert_bitwise_equal(
        X_ref.loc[in_block], X_alt.loc[in_block], f"LOMO month={held_month} alternating 0/1e12"
    )


def test_inner_lomo_perturbation_via_fit_then_transform_auto() -> None:
    """Two-step verbatim run_cv pattern fit(tr) -> transform(tr) must also be 0.0-diff leak-free."""
    base = _build_cv_base(months=(2, 3, 4, 6, 7, 8), meters=(0,), hours_per_month=24, seed=11)
    in_m6 = (base["timestamp"].dt.month == 6).to_numpy()

    fb_ref = feat_mod.FeatureBuilder(**ALL_GROUPS).fit(base)
    X_ref = fb_ref.transform(base)
    assert fb_ref.last_transform_mode_ == "train_oof"

    base_adv = base.copy()
    base_adv.loc[in_m6, "meter_reading"] = 1e9
    fb_adv = feat_mod.FeatureBuilder(**ALL_GROUPS).fit(base_adv)
    X_adv = fb_adv.transform(base_adv)
    assert fb_adv.last_transform_mode_ == "train_oof"

    _assert_bitwise_equal(X_ref.loc[in_m6], X_adv.loc[in_m6], "fit->transform auto month=6")
    # Also confirm exact equivalence with fit_transform_train.
    X_explicit = feat_mod.FeatureBuilder(**ALL_GROUPS).fit_transform_train(base)
    _assert_bitwise_equal(X_ref, X_explicit, "fit->transform(tr) vs fit_transform_train(tr)")


def test_single_month_fallback_sequential_block_perturbation_zero_diff() -> None:
    """When train_df has <2 months, sequential time-block fallback must still give 0.0 diff."""
    bldg_raw = make_synthetic_building(sites=(0, 1), buildings_per_site=3, seed=33)
    bldg = data_mod.prepare_building(bldg_raw)
    w_raw = make_synthetic_weather(
        sites=(0, 1),
        start="2016-06-01 00:00:00",
        end="2016-06-15 23:00:00",
        all_nan_site_cols=(),
        drop_rows_per_site=0,
        seed=33,
    )
    w_prep = data_mod.prepare_weather(w_raw, build_grid=False, verbose=False)
    w_feat = feat_mod.add_weather_features(w_prep)
    # 12 full days inside June 2016 (single year-month).
    tr = make_synthetic_train(
        bldg_raw,
        meters=(0,),
        months=(6,),
        hours_per_month=24 * 12,
        seed=33,
        inject_site0_error=False,
        inject_outage=False,
    )
    base = common.build_base(tr, bldg, w_feat)
    assert base["timestamp"].dt.month.nunique() == 1

    day = base["timestamp"].dt.day.to_numpy()
    first_day = day == 1
    last_day = day == 12

    X_ref = feat_mod.FeatureBuilder(**ALL_GROUPS).fit_transform_train(base)
    for col in TARGET_STAT_COLS:
        assert np.isfinite(X_ref[col].to_numpy(dtype=np.float64)).all()

    # Perturb ONLY day 1 (strictly in the earliest sequential block for any K >= 2).
    adv_first = base.copy()
    adv_first.loc[first_day, "meter_reading"] = 1e9
    X_first = feat_mod.FeatureBuilder(**ALL_GROUPS).fit_transform_train(adv_first)
    _assert_bitwise_equal(
        X_ref.loc[first_day], X_first.loc[first_day], "single-month fallback first day"
    )
    assert (
        X_first.loc[last_day, "te_bldg_mean"].mean() > X_ref.loc[last_day, "te_bldg_mean"].mean()
    )

    # Symmetrically perturb ONLY day 12 (strictly in the latest sequential block for any K >= 2).
    adv_last = base.copy()
    adv_last.loc[last_day, "meter_reading"] = 1e9
    X_last = feat_mod.FeatureBuilder(**ALL_GROUPS).fit_transform_train(adv_last)
    _assert_bitwise_equal(
        X_ref.loc[last_day], X_last.loc[last_day], "single-month fallback last day"
    )
    assert (
        X_last.loc[first_day, "te_bldg_mean"].mean() > X_ref.loc[first_day, "te_bldg_mean"].mean()
    )


def test_single_month_building_falls_back_without_self_leakage() -> None:
    """A building appearing in only 1 outer-train month must fall back to site/global prior."""
    base = _build_cv_base(months=(2, 3, 4, 6), meters=(0,), hours_per_month=24, seed=44)
    # Keep building 0 ONLY in month 6.
    drop_b0_other = (base["building_id"] == 0) & (base["timestamp"].dt.month != 6)
    tr = base.loc[~drop_b0_other].copy().reset_index(drop=True)
    b0_m6 = (tr["building_id"] == 0).to_numpy()
    assert b0_m6.any()

    tr_low = tr.copy()
    tr_low.loc[b0_m6, "meter_reading"] = 5.0
    tr_high = tr.copy()
    tr_high.loc[b0_m6, "meter_reading"] = 1e9

    X_low = feat_mod.FeatureBuilder(**ALL_GROUPS).fit_transform_train(tr_low)
    X_high = feat_mod.FeatureBuilder(**ALL_GROUPS).fit_transform_train(tr_high)

    for col in TARGET_STAT_COLS:
        assert np.isfinite(X_low.loc[b0_m6, col].to_numpy(dtype=np.float64)).all()
    _assert_bitwise_equal(
        X_low.loc[b0_m6], X_high.loc[b0_m6], "building present in single inner block"
    )


# ---------------------------------------------------------------------------
# 3. Mode-Detection Invariance (NEVER Infer from Target Column Presence!)
# ---------------------------------------------------------------------------


def test_mode_detection_never_infers_from_target_column_presence() -> None:
    base = _build_cv_base(months=(1, 2, 3, 4), meters=(0,), hours_per_month=24, seed=19)
    # Deliberately create an equal-length 50/50 split (len(tr) == len(va))!
    tr = base[base["timestamp"].dt.month.isin([1, 2])].copy().reset_index(drop=True)
    va = base[base["timestamp"].dt.month.isin([3, 4])].copy().reset_index(drop=True)
    assert len(tr) == len(va)

    fb = feat_mod.FeatureBuilder(**ALL_GROUPS).fit(tr)

    # 1) Validation WITH meter_reading column (and same length as tr!) -> MUST be inference.
    X_va_with_y = fb.transform(va)
    assert fb.last_transform_mode_ == "inference"
    X_va_no_y = fb.transform(va.drop(columns=["meter_reading"]))
    assert fb.last_transform_mode_ == "inference"
    _assert_bitwise_equal(X_va_with_y, X_va_no_y, "va with vs without meter_reading")

    # 2) Train keys WITHOUT meter_reading column -> MUST STILL match digest -> train_oof!
    X_tr_with_y = fb.transform(tr)
    assert fb.last_transform_mode_ == "train_oof"
    X_tr_no_y = fb.transform(tr.drop(columns=["meter_reading"]))
    assert fb.last_transform_mode_ == "train_oof"
    _assert_bitwise_equal(X_tr_with_y, X_tr_no_y, "tr with vs without meter_reading")

    # 3) Future year (2017) with identical month-of-year (Jan/Feb) -> MUST be inference!
    test_2017 = tr.drop(columns=["meter_reading"]).copy()
    test_2017["timestamp"] = test_2017["timestamp"] + pd.DateOffset(years=1)
    _ = fb.transform(test_2017)
    assert fb.last_transform_mode_ == "inference"


# ---------------------------------------------------------------------------
# 4. Verbatim src.common.run_cv Spy Test
# ---------------------------------------------------------------------------


class _DummyMeanModel:
    def fit(self, X, y_log, categorical_cols, X_val=None, y_val=None):
        self.val_ = float(np.mean(y_log))
        return self

    def predict(self, X) -> np.ndarray:
        return np.full(len(X), self.val_, dtype=np.float64)


def test_verbatim_common_run_cv_dispatch_modes_and_clean_train_only() -> None:
    base = _build_cv_base(
        months=tuple(range(1, 13)),
        meters=(0, 1, 2, 3),
        hours_per_month=24,
        seed=42,
    )
    records: list[dict] = []

    class _SpyFeatureBuilder(feat_mod.FeatureBuilder):
        def __init__(self) -> None:
            super().__init__(**ALL_GROUPS)
            self._rec: dict = {"calls": []}
            records.append(self._rec)

        def fit(self, train_df: pd.DataFrame):
            # Confirm outer train passed to fit() is ALREADY cleaned by B05!
            site0_bad = (
                (train_df["site_id"] == 0)
                & (train_df["meter"] == 0)
                & (train_df["timestamp"] < pd.Timestamp("2016-05-21 00:00:00"))
            )
            assert not site0_bad.any(), "FeatureBuilder.fit received uncleaned Site 0 M0 error rows!"
            self._rec["fit_len"] = len(train_df)
            self._rec["fit_months"] = set(train_df["timestamp"].dt.month.unique().tolist())
            return super().fit(train_df)

        def transform(self, df: pd.DataFrame, mode: str = "auto") -> pd.DataFrame:
            out = super().transform(df, mode=mode)
            self._rec["calls"].append(
                (self.last_transform_mode_, len(df), set(df["timestamp"].dt.month.unique().tolist()), out)
            )
            return out

    scores, oof = common.run_cv(
        base,
        clean_fn=cleaning.make_clean_mask,
        features=_SpyFeatureBuilder,
        model=_DummyMeanModel,
    )

    assert len(oof) == len(base)
    assert np.isfinite(oof).all() and (oof >= 0.0).all()
    assert np.isfinite(scores["rmsle"]) and np.isfinite(scores["rmsle_all_rows"])

    # 4 meters x 4 folds = 16 FeatureBuilder instances.
    assert len(records) == 16
    for i, rec in enumerate(records):
        assert len(rec["fit_months"]) == 9, f"Fold instance {i} did not fit on 9 months"
        assert len(rec["calls"]) == 3, f"Expected 3 transform calls in verbatim run_cv, got {len(rec['calls'])}"

        mode_tr, len_tr, m_tr, _ = rec["calls"][0]
        mode_va1, len_va1, m_va1, X_va1 = rec["calls"][1]
        mode_va2, len_va2, m_va2, X_va2 = rec["calls"][2]

        assert mode_tr == "train_oof", f"Instance {i}: train call used {mode_tr!r}!"
        assert len_tr == rec["fit_len"] and m_tr == rec["fit_months"]
        assert mode_va1 == "inference", f"Instance {i}: first val call used {mode_va1!r}!"
        assert mode_va2 == "inference", f"Instance {i}: second val call used {mode_va2!r}!"
        assert len_va1 == len_va2
        assert m_va1 == m_va2 and len(m_va1) == 3
        assert rec["fit_months"].isdisjoint(m_va1), "Train and val months overlap!"
        _assert_bitwise_equal(X_va1, X_va2, f"verbatim run_cv duplicate val call #{i}")


# ---------------------------------------------------------------------------
# 5. freeze_for_inference & Serialization Strip Inner OOF Maps
# ---------------------------------------------------------------------------


def test_freeze_and_serialization_force_inference_even_on_train_keys(tmp_path: Path) -> None:
    base = _build_cv_base(months=(2, 3, 4, 6, 7, 8), meters=(0,), hours_per_month=24, seed=61)
    fb = feat_mod.FeatureBuilder(**ALL_GROUPS).fit(base)
    assert fb.is_frozen_ is False

    X_oof = fb.transform(base)
    assert fb.last_transform_mode_ == "train_oof"
    X_inf_ref = fb.transform_inference(base)
    assert fb.last_transform_mode_ == "inference"

    # Strong seasonal trend ensures LOMO OOF strictly differs from full-train inference map.
    assert not np.allclose(
        X_oof["te_bldg_mean"].to_numpy(), X_inf_ref["te_bldg_mean"].to_numpy()
    ), "Expected LOMO OOF target stats to differ from full-train inference maps"

    # 1) pickle reload of UNFROZEN builder MUST strip inner maps and force inference mode.
    fb_pickled = pickle.loads(pickle.dumps(fb))
    assert fb_pickled.is_frozen_ is True
    X_pkl = fb_pickled.transform(base)
    assert fb_pickled.last_transform_mode_ == "inference"
    _assert_bitwise_equal(X_pkl, X_inf_ref, "pickle reload on exact train keys")
    with pytest.raises((RuntimeError, ValueError)):
        fb_pickled.transform(base, mode="train_oof")

    # 2) joblib reload of UNFROZEN builder MUST strip inner maps and force inference mode.
    path = tmp_path / "fb_unfrozen.joblib"
    joblib.dump(fb, path)
    fb_joblib = joblib.load(path)
    assert fb_joblib.is_frozen_ is True
    X_jbl = fb_joblib.transform(base)
    assert fb_joblib.last_transform_mode_ == "inference"
    _assert_bitwise_equal(X_jbl, X_inf_ref, "joblib reload on exact train keys")
    with pytest.raises((RuntimeError, ValueError)):
        fb_joblib.transform(base, mode="train_oof")

    # 3) Explicit freeze_for_inference() on live instance forces inference mode.
    ret = fb.freeze_for_inference()
    assert ret is fb and fb.is_frozen_ is True
    X_frozen = fb.transform(base)
    assert fb.last_transform_mode_ == "inference"
    _assert_bitwise_equal(X_frozen, X_inf_ref, "frozen live builder on exact train keys")
    with pytest.raises((RuntimeError, ValueError)):
        fb.transform(base, mode="train_oof")


# ---------------------------------------------------------------------------
# 6. Weather Rolling Causality & Site-Boundary Isolation
# ---------------------------------------------------------------------------


def test_add_weather_features_past_only_rolling_future_perturbation_zero_diff() -> None:
    w_raw = make_synthetic_weather(
        sites=(0, 1),
        start="2016-05-01 00:00:00",
        end="2016-05-10 23:00:00",
        all_nan_site_cols=(),
        drop_rows_per_site=0,
        seed=7,
    )
    w_prep = data_mod.prepare_weather(w_raw, build_grid=False, verbose=False)
    cutoff = pd.Timestamp("2016-05-06 00:00:00")

    w_future_adv = w_prep.copy()
    is_future = w_future_adv["timestamp"] > cutoff
    assert is_future.any()
    for col in ("air_temperature", "dew_temperature", "cloud_coverage", "wind_speed"):
        w_future_adv.loc[is_future, col] = w_future_adv.loc[is_future, col] + np.float32(999.0)
    w_future_adv.loc[is_future, "wind_direction"] = (
        w_future_adv.loc[is_future, "wind_direction"] + np.float32(180.0)
    ) % np.float32(360.0)

    out_ref = feat_mod.add_weather_features(w_prep)
    out_adv = feat_mod.add_weather_features(w_future_adv)

    past_or_now = (w_prep["timestamp"] <= cutoff).to_numpy()
    _assert_bitwise_equal(
        out_ref.loc[past_or_now],
        out_adv.loc[past_or_now],
        "weather rolling future perturbation at t <= cutoff",
    )

    # Sanity check: the very next hour (t == cutoff + 1h) DOES change.
    next_hr = (w_prep["timestamp"] == cutoff + pd.Timedelta(hours=1)).to_numpy()
    assert not np.allclose(
        out_ref.loc[next_hr, "air_temp_roll_mean_24h"].to_numpy(),
        out_adv.loc[next_hr, "air_temp_roll_mean_24h"].to_numpy(),
    )


def test_add_weather_features_site_boundary_isolation() -> None:
    w_raw = make_synthetic_weather(
        sites=(0, 1, 8),
        start="2016-05-01 00:00:00",
        end="2016-05-08 23:00:00",
        all_nan_site_cols=(),
        drop_rows_per_site=0,
        seed=15,
    )
    w_prep = data_mod.prepare_weather(w_raw, build_grid=False, verbose=False)
    # Shuffle so different site_ids are tightly interleaved.
    perm = np.random.default_rng(15).permutation(len(w_prep))
    w_shuf = w_prep.iloc[perm].reset_index(drop=True)

    w_adv = w_shuf.copy()
    is_s1 = w_adv["site_id"] == 1
    w_adv.loc[is_s1, "air_temperature"] = np.float32(-999.0)
    w_adv.loc[is_s1, "dew_temperature"] = np.float32(-999.0)
    w_adv.loc[is_s1, "wind_speed"] = np.float32(500.0)

    out_ref = feat_mod.add_weather_features(w_shuf)
    out_adv = feat_mod.add_weather_features(w_adv)

    other_sites = (w_shuf["site_id"] != 1).to_numpy()
    _assert_bitwise_equal(
        out_ref.loc[other_sites],
        out_adv.loc[other_sites],
        "site 1 weather perturbation leaking into sites 0/8",
    )


# ---------------------------------------------------------------------------
# 7. Column Hygiene, Target Lag Absence & Outer CV Disjointness
# ---------------------------------------------------------------------------


def test_no_target_id_or_target_lag_columns_and_no_behavioral_lag() -> None:
    base = _build_cv_base(months=(2, 3, 4, 6), meters=(0,), hours_per_month=24, seed=29)
    fb = feat_mod.FeatureBuilder(**ALL_GROUPS)
    X_ref = fb.fit_transform_train(base)

    forbidden_exact = {
        "meter_reading",
        "y",
        "y_log",
        "target",
        "row_id",
        "timestamp",
        "primary_use",
        "fold",
        "fold_id",
        "eval_mask",
    }
    assert forbidden_exact.isdisjoint(set(X_ref.columns))

    target_lag_pattern = re.compile(
        r"(meter_reading|y_log|target).*?(lag|shift|diff|roll)"
        r"|(lag|shift).*?(meter_reading|y_log|target)",
        flags=re.IGNORECASE,
    )
    bad_cols = [c for c in X_ref.columns if target_lag_pattern.search(c)]
    assert not bad_cols, f"Suspicious target-lag columns detected: {bad_cols}"

    # Behavioral check: changing t-1 meter_reading inside month 3 leaves row at t unchanged!
    target_t = pd.Timestamp("2016-03-01 12:00:00")
    prev_t = target_t - pd.Timedelta(hours=1)
    base_adv = base.copy()
    mask_prev = (base_adv["building_id"] == 0) & (base_adv["timestamp"] == prev_t)
    mask_curr = (base_adv["building_id"] == 0) & (base_adv["timestamp"] == target_t)
    assert mask_prev.sum() == 1 and mask_curr.sum() == 1
    base_adv.loc[mask_prev, "meter_reading"] = 1e9

    X_adv = feat_mod.FeatureBuilder(**ALL_GROUPS).fit_transform_train(base_adv)
    _assert_bitwise_equal(
        X_ref.loc[mask_curr.to_numpy()],
        X_adv.loc[mask_curr.to_numpy()],
        "behavioral t-1 target lag check",
    )


def test_outer_cv_fold_disjointness_and_cleaning_isolation() -> None:
    base = _build_cv_base(
        months=tuple(range(1, 13)), meters=(0, 1, 2, 3), hours_per_month=12, seed=5
    )
    folds = common.fold_id(base["timestamp"])
    expected_months = {0: {1, 5, 9}, 1: {2, 6, 10}, 2: {3, 7, 11}, 3: {4, 8, 12}}

    for meter in sorted(base["meter"].unique()):
        is_m = (base["meter"] == meter).to_numpy()
        all_idx = set(np.flatnonzero(is_m).tolist())
        seen_va: set[int] = set()
        for k in range(4):
            tr_idx = set(np.flatnonzero(is_m & (folds != k)).tolist())
            va_idx = set(np.flatnonzero(is_m & (folds == k)).tolist())
            assert tr_idx.isdisjoint(va_idx)
            assert (tr_idx | va_idx) == all_idx
            assert seen_va.isdisjoint(va_idx)
            seen_va |= va_idx
            assert set(base.iloc[sorted(va_idx)]["timestamp"].dt.month.unique()) == expected_months[k]
        assert seen_va == all_idx

    # Perturbing an outer validation fold's targets into an outage/spike leaves cleaned outer train
    # and its fitted FeatureBuilder 100% unchanged.
    m0 = base[base["meter"] == 0].reset_index(drop=True)
    f0 = common.fold_id(m0["timestamp"])
    tr_idx = np.flatnonzero(f0 != 2)
    va_idx = np.flatnonzero(f0 == 2)

    m0_adv = m0.copy()
    m0_adv.loc[va_idx, "meter_reading"] = 0.0
    m0_adv.loc[va_idx[:3], "meter_reading"] = 1e10

    keep_ref = cleaning.make_clean_mask(m0.iloc[tr_idx].reset_index(drop=True))
    keep_adv = cleaning.make_clean_mask(m0_adv.iloc[tr_idx].reset_index(drop=True))
    np.testing.assert_array_equal(keep_ref, keep_adv)

    fb_ref = feat_mod.FeatureBuilder(**ALL_GROUPS).fit(m0.iloc[tr_idx[keep_ref]])
    fb_adv = feat_mod.FeatureBuilder(**ALL_GROUPS).fit(m0_adv.iloc[tr_idx[keep_adv]])
    _assert_bitwise_equal(
        fb_ref.transform(m0.iloc[va_idx]),
        fb_adv.transform(m0_adv.iloc[va_idx]),
        "cleaning & FeatureBuilder isolated from val target outages",
    )
