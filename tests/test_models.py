"""Mandatory independent QA tests for src.models (Task D model wrappers & blending).

Gate coverage: G4 (model families), G5 (blend weight constraints), G9 (QA regression).
Always runs with tiny synthetic datasets and thread cap = 2 (LIGHT resource class).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src import common, models
from tests.conftest import (
    assert_frame_unmodified,
    make_synthetic_base,
    make_synthetic_building,
    make_synthetic_train,
    make_synthetic_weather,
)


def _make_regression_data(
    n_train: int = 160,
    n_val: int = 60,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, list[str]]:
    """Deterministic tiny regression dataset with numeric + non-negative int categoricals."""
    rng = np.random.default_rng(seed)

    def _build(n: int) -> tuple[pd.DataFrame, np.ndarray]:
        bldg = rng.integers(0, 8, size=n, dtype=np.int32)
        use = rng.integers(0, 4, size=n, dtype=np.int8)
        x1 = rng.normal(20.0, 5.0, size=n).astype(np.float32)
        x2 = rng.uniform(0.0, 100.0, size=n).astype(np.float32)
        x3 = rng.normal(0.0, 1.0, size=n).astype(np.float32)
        # Inject a few realistic missing values in numeric column x2.
        x2[rng.random(n) < 0.08] = np.nan
        y = (
            2.5
            + 0.15 * bldg
            + 0.3 * use
            + 0.05 * x1
            - 0.2 * x3
            + rng.normal(0.0, 0.15, size=n)
        ).astype(np.float64)
        y = np.clip(y, 0.0, None)
        X = pd.DataFrame(
            {
                "building_id": bldg,
                "primary_use_code": use,
                "air_temperature": x1,
                "cloud_coverage": x2,
                "scaled_signal": x3,
            }
        )
        return X, y

    X_tr, y_tr = _build(n_train)
    X_va, y_va = _build(n_val)
    return X_tr, y_tr, X_va, y_va, ["building_id", "primary_use_code"]


def _make_fast_model(kind: str):
    if kind == "lgbm":
        return models.LGBMModel(
            n_estimators=12,
            learning_rate=0.1,
            num_leaves=15,
            min_child_samples=5,
            n_jobs=2,
            random_state=42,
            early_stopping_rounds=5,
        )
    if kind == "catboost":
        return models.CatBoostModel(
            iterations=12,
            learning_rate=0.15,
            depth=4,
            thread_count=2,
            random_seed=42,
            early_stopping_rounds=5,
            allow_writing_files=False,
        )
    if kind == "ridge":
        return models.RidgeModel(alpha=1.0, random_state=42)
    if kind == "ensemble":
        return models.EnsembleModel(
            model_specs=[
                ("lgbm", lambda: _make_fast_model("lgbm")),
                ("catboost", lambda: _make_fast_model("catboost")),
                ("ridge", lambda: _make_fast_model("ridge")),
            ],
            weights=[0.5, 0.3, 0.2],
        )
    raise ValueError(f"Unknown model kind: {kind}")


# ---------------------------------------------------------------------------
# 1. Constructors, Contract Alias & Registry
# ---------------------------------------------------------------------------


def test_zero_arg_constructors_alias_and_registry() -> None:
    assert models.Ridge is models.RidgeModel
    assert models.MODEL_REGISTRY == {
        "lgbm": models.LGBMModel,
        "catboost": models.CatBoostModel,
        "ridge": models.RidgeModel,
        "ensemble": models.EnsembleModel,
    }

    lgbm = models.LGBMModel()
    cb = models.CatBoostModel()
    ridge = models.RidgeModel()
    ridge_alias = models.Ridge()
    ens = models.EnsembleModel()

    assert isinstance(ridge_alias, models.RidgeModel)
    assert lgbm.n_jobs == 6
    assert cb.thread_count == 6
    assert cb.allow_writing_files is False
    assert np.isclose(np.sum(ens.weights_), 1.0, atol=1e-9)
    assert np.all(ens.weights_ >= 0.0)
    assert len(ens.model_names_) == 3


# ---------------------------------------------------------------------------
# 2. Fit/Predict Contract, Immutability & Column Alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["lgbm", "catboost", "ridge", "ensemble"])
def test_fit_predict_shape_immutability_and_column_checks(kind: str) -> None:
    X_tr, y_tr, X_va, y_va, cat_cols = _make_regression_data()
    snap_tr = X_tr.copy(deep=True)
    snap_va = X_va.copy(deep=True)
    snap_y_tr = y_tr.copy()
    snap_y_va = y_va.copy()

    m = _make_fast_model(kind)
    with pytest.raises(RuntimeError):
        m.predict(X_va)

    ret = m.fit(X_tr, y_tr, cat_cols, X_val=X_va, y_val=y_va)
    assert ret is m

    preds = m.predict(X_va)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (len(X_va),)
    assert preds.dtype == np.float64
    assert np.all(np.isfinite(preds))

    # Caller inputs must never be mutated.
    assert_frame_unmodified(X_tr, snap_tr)
    assert_frame_unmodified(X_va, snap_va)
    np.testing.assert_array_equal(y_tr, snap_y_tr)
    np.testing.assert_array_equal(y_va, snap_y_va)

    # Reordered columns must yield identical predictions.
    reordered = X_va[list(reversed(X_va.columns))].copy()
    preds_reord = m.predict(reordered)
    np.testing.assert_allclose(preds_reord, preds, rtol=0.0, atol=1e-12)

    # Column mismatch (missing or extra) must raise ValueError.
    with pytest.raises(ValueError):
        m.predict(X_va.drop(columns=["scaled_signal"]))
    with pytest.raises(ValueError):
        m.predict(X_va.assign(unexpected_extra_col=1.0))

    # Empty predict frame returns empty 1D array cleanly.
    preds_empty = m.predict(X_va.iloc[:0])
    assert isinstance(preds_empty, np.ndarray) and preds_empty.shape == (0,)


def test_early_stopping_metadata_and_feature_importance() -> None:
    X_tr, y_tr, X_va, y_va, cat_cols = _make_regression_data()

    for kind in ("lgbm", "catboost"):
        m_es = _make_fast_model(kind).fit(X_tr, y_tr, cat_cols, X_val=X_va, y_val=y_va)
        assert m_es.used_early_stopping_ is True
        assert isinstance(m_es.best_iteration_, int) and m_es.best_iteration_ >= 1

        m_no_es = _make_fast_model(kind).fit(X_tr, y_tr, cat_cols, X_val=None, y_val=None)
        assert m_no_es.used_early_stopping_ is False
        assert isinstance(m_no_es.best_iteration_, int) and m_no_es.best_iteration_ == 12

        # Mismatched (X_val, None) or (None, y_val) must fail explicitly.
        with pytest.raises(ValueError):
            _make_fast_model(kind).fit(X_tr, y_tr, cat_cols, X_val=X_va, y_val=None)
        with pytest.raises(ValueError):
            _make_fast_model(kind).fit(X_tr, y_tr, cat_cols, X_val=None, y_val=y_va)

        imp = m_es.feature_importance()
        assert isinstance(imp, pd.Series)
        assert list(imp.index) == list(X_tr.columns)
        assert np.all(np.isfinite(imp.to_numpy()))
        assert np.all(imp.to_numpy() >= 0.0)

    # LightGBM also supports split importance.
    m_lgb = _make_fast_model("lgbm").fit(X_tr, y_tr, cat_cols)
    imp_split = m_lgb.feature_importance(importance_type="split")
    assert list(imp_split.index) == list(X_tr.columns)

    # Ridge ignores validation set and records used_early_stopping_ == False.
    m_ridge = _make_fast_model("ridge").fit(X_tr, y_tr, cat_cols, X_val=X_va, y_val=y_va)
    assert m_ridge.used_early_stopping_ is False


# ---------------------------------------------------------------------------
# 3. RidgeModel Sparse Guarantee, Edge Cases & Chunk Parity
# ---------------------------------------------------------------------------


def test_ridge_sparse_no_densification_edge_cases_and_chunk_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    X_tr, y_tr, X_va, _, cat_cols = _make_regression_data(n_train=140, n_val=55, seed=7)
    X_tr = X_tr.assign(all_nan_col=np.float32(np.nan), const_col=np.float32(42.0))
    X_va = X_va.assign(all_nan_col=np.float32(np.nan), const_col=np.float32(42.0))
    # Inject unseen categorical values, negative sentinel, and NaN categorical at predict time.
    X_va.loc[0, "building_id"] = 9999
    X_va.loc[1, "building_id"] = -1
    X_va["primary_use_code"] = X_va["primary_use_code"].astype("float32")
    X_va.loc[2, "primary_use_code"] = np.nan
    X_va.loc[3, "primary_use_code"] = 77.0

    def _forbid_dense(self, *args, **kwargs):
        raise AssertionError("RidgeModel must NEVER densify sparse matrices!")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", _forbid_dense)
    monkeypatch.setattr(sparse.csr_matrix, "todense", _forbid_dense)
    monkeypatch.setattr(sparse.csc_matrix, "toarray", _forbid_dense)
    monkeypatch.setattr(sparse.csc_matrix, "todense", _forbid_dense)

    r_unchunked = models.RidgeModel(alpha=2.0, predict_chunk_size=10_000, random_state=42)
    r_unchunked.fit(X_tr, y_tr, cat_cols)

    csr = r_unchunked.transform_features(X_va)
    assert isinstance(csr, sparse.csr_matrix)
    assert csr.dtype == np.float32
    assert csr.shape[0] == len(X_va)

    p_full = r_unchunked.predict(X_va)
    assert np.all(np.isfinite(p_full))

    r_chunked = models.RidgeModel(alpha=2.0, predict_chunk_size=13, random_state=42)
    r_chunked.fit(X_tr, y_tr, cat_cols)
    p_chunked = r_chunked.predict(X_va)
    np.testing.assert_allclose(p_chunked, p_full, rtol=0.0, atol=1e-6)

    # 0 numeric columns (categorical only).
    r_cat_only = models.RidgeModel(alpha=1.0).fit(X_tr[cat_cols], y_tr, cat_cols)
    p_cat = r_cat_only.predict(X_va[cat_cols])
    assert p_cat.shape == (len(X_va),) and np.all(np.isfinite(p_cat))

    # 0 categorical columns (numeric only).
    num_cols = [c for c in X_tr.columns if c not in cat_cols]
    r_num_only = models.RidgeModel(alpha=1.0).fit(X_tr[num_cols], y_tr, [])
    p_num = r_num_only.predict(X_va[num_cols])
    assert p_num.shape == (len(X_va),) and np.all(np.isfinite(p_num))

    # No silent Hampel filtering (DEC-013): an extreme target outlier affects OLS/Ridge fit.
    y_spike = y_tr.copy()
    y_spike[0] = 500.0
    r_spike = models.RidgeModel(alpha=1.0).fit(X_tr, y_spike, cat_cols)
    assert not np.allclose(r_spike.predict(X_va), p_full)


# ---------------------------------------------------------------------------
# 4. CatBoostModel No Disk Spam & Categorical Sentinels
# ---------------------------------------------------------------------------


def test_catboost_no_catboost_info_written_and_categorical_sentinels(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_dir = tmp_path / "clean_cwd"
    work_dir.mkdir()
    monkeypatch.chdir(work_dir)

    X_tr, y_tr, X_va, y_va, cat_cols = _make_regression_data(n_train=100, n_val=30, seed=13)
    X_tr["building_id"] = X_tr["building_id"].astype("float32")
    X_tr.loc[0, "building_id"] = np.nan
    X_tr.loc[1, "building_id"] = -3.0
    X_va["building_id"] = X_va["building_id"].astype("float32")
    X_va.loc[0, "building_id"] = np.nan
    X_va.loc[1, "building_id"] = -99.0
    X_va.loc[2, "building_id"] = 404.0  # unseen positive code

    cb = _make_fast_model("catboost")
    cb.fit(X_tr, y_tr, cat_cols, X_val=X_va, y_val=y_va)
    preds = cb.predict(X_va)
    assert preds.shape == (len(X_va),) and np.all(np.isfinite(preds))
    assert all(isinstance(v, int) and v >= 0 for v in cb._cat_sentinels_.values())

    # Zero catboost_info/ directory or stray files created in cwd.
    assert not (work_dir / "catboost_info").exists()
    assert list(work_dir.iterdir()) == []


# ---------------------------------------------------------------------------
# 5. Finite Predictions Validation
# ---------------------------------------------------------------------------


def test_assert_finite_predictions_rejects_non_finite() -> None:
    ok_1d = models.assert_finite_predictions(np.array([0.0, 1.5, 3.2], dtype=np.float32))
    assert ok_1d.dtype == np.float64 and ok_1d.shape == (3,)

    ok_col = models.assert_finite_predictions(np.array([[1.0], [2.0]]))
    assert ok_col.shape == (2,)

    for bad in (
        np.array([1.0, np.nan, 2.0]),
        np.array([1.0, np.inf, 2.0]),
        np.array([-np.inf, 0.0, 2.0]),
        np.array([[1.0, 2.0], [3.0, 4.0]]),
    ):
        with pytest.raises(ValueError):
            models.assert_finite_predictions(bad, context="unit_test")


# ---------------------------------------------------------------------------
# 6. Atomic Save / Load Round-Trip Exact Parity
# ---------------------------------------------------------------------------


def test_save_load_atomic_roundtrip_parity(tmp_path: Path) -> None:
    X_tr, y_tr, X_va, y_va, cat_cols = _make_regression_data(n_train=120, n_val=40, seed=29)

    for kind, cls, fname in (
        ("lgbm", models.LGBMModel, "lgbm.joblib"),
        ("catboost", models.CatBoostModel, "catboost.cbm"),
        ("ridge", models.RidgeModel, "ridge.joblib"),
    ):
        m = _make_fast_model(kind).fit(X_tr, y_tr, cat_cols, X_val=X_va, y_val=y_va)
        p_before = m.predict(X_va)
        out = tmp_path / fname
        m.save(out)
        assert out.exists()
        reloaded = cls.load(out)
        p_after = reloaded.predict(X_va)
        assert float(np.max(np.abs(p_before - p_after))) <= 1e-6

    # EnsembleModel directory save + overwrite + component log-space blend check.
    ens = _make_fast_model("ensemble").fit(X_tr, y_tr, cat_cols, X_val=X_va, y_val=y_va)
    comps = ens.predict_components(X_va)
    manual_blend = 0.5 * comps["lgbm"] + 0.3 * comps["catboost"] + 0.2 * comps["ridge"]
    p_ens = ens.predict(X_va)
    np.testing.assert_allclose(p_ens, manual_blend, rtol=0.0, atol=1e-12)

    ens_dir = tmp_path / "ensemble_bundle"
    ens.save(ens_dir)
    ens.save(ens_dir)  # overwrite existing directory atomically
    ens_reloaded = models.EnsembleModel.load(ens_dir)
    assert float(np.max(np.abs(p_ens - ens_reloaded.predict(X_va)))) <= 1e-6

    # EnsembleModel tar bundle save/load parity.
    ens_tar = tmp_path / "ensemble_bundle.tar"
    ens.save(ens_tar)
    ens_tar_reloaded = models.EnsembleModel.load(ens_tar)
    assert float(np.max(np.abs(p_ens - ens_tar_reloaded.predict(X_va)))) <= 1e-6

    # EnsembleModel with skip_zero_weight=True skips fitting zero-weight model.
    ens_skip = models.EnsembleModel(
        model_specs=[
            ("lgbm", lambda: _make_fast_model("lgbm")),
            ("catboost", lambda: _make_fast_model("catboost")),
            ("ridge", lambda: _make_fast_model("ridge")),
        ],
        weights=[0.7, 0.0, 0.3],
        skip_zero_weight=True,
    ).fit(X_tr, y_tr, cat_cols, X_val=X_va, y_val=y_va)
    assert "catboost" not in ens_skip.fitted_models_
    assert "catboost" in ens_skip.skipped_models_
    p_skip = ens_skip.predict(X_va)
    skip_dir = tmp_path / "ensemble_skip"
    ens_skip.save(skip_dir)
    ens_skip_loaded = models.EnsembleModel.load(skip_dir)
    assert "catboost" not in ens_skip_loaded.fitted_models_
    assert float(np.max(np.abs(p_skip - ens_skip_loaded.predict(X_va)))) <= 1e-6

    # Confirm zero leftover .tmp.* or .bak.* staging files in tmp_path.
    leftovers = [p.name for p in tmp_path.iterdir() if ".tmp." in p.name or ".bak." in p.name]
    assert leftovers == [], f"Leftover atomic staging artifacts: {leftovers}"


# ---------------------------------------------------------------------------
# 7. Weight Validation, Simplex Optimization & Cross-Fitted Weights
# ---------------------------------------------------------------------------


def test_validate_weights_constraints() -> None:
    w_ok = models.validate_weights([0.5, 0.3, 0.2], n_models=3)
    np.testing.assert_allclose(w_ok, [0.5, 0.3, 0.2])

    w_neg_zero = models.validate_weights([1.0, -0.0], n_models=2)
    assert not np.signbit(w_neg_zero[1])

    for bad_w, n_m in (
        ([-0.1, 1.1], 2),
        ([np.nan, 1.0], 2),
        ([np.inf, -np.inf], 2),
        ([0.5, 0.5], 3),
        ([0.5, 0.4], 2),
        ([0.6, 0.6], 2),
        (None, 2),
        ([[0.5, 0.5]], 2),
    ):
        with pytest.raises(ValueError):
            models.validate_weights(bad_w, n_models=n_m)


def test_optimize_blend_weights_simplex_optimality_determinism_and_mask() -> None:
    rng = np.random.default_rng(101)
    n = 400
    y = rng.uniform(1.0, 6.0, size=n)
    # Complementary error directions so a convex blend strictly beats each single model.
    e1 = rng.normal(0.0, 0.40, size=n)
    e2 = -0.6 * e1 + rng.normal(0.0, 0.25, size=n)
    e3 = rng.normal(0.0, 0.80, size=n)
    oof = {"lgbm": y + e1, "catboost": y + e2, "ridge": y + e3}

    w1, r1 = models.optimize_blend_weights(oof, y)
    w2, r2 = models.optimize_blend_weights(oof, y)
    assert w1 == w2 and r1 == r2  # exact determinism

    w_vec = np.array([w1["lgbm"], w1["catboost"], w1["ridge"]])
    assert np.all(w_vec >= 0.0)
    assert np.isclose(np.sum(w_vec), 1.0, atol=1e-9)

    best_single = min(common.rmsle_from_log(y, arr) for arr in oof.values())
    assert r1 <= best_single
    assert r1 < best_single  # strictly better here due to negatively correlated errors

    # Mask test: corrupting masked-out rows to +1e9 produces bitwise 0.0 diff!
    mask = np.ones(n, dtype=bool)
    mask[:40] = False
    w_m1, r_m1 = models.optimize_blend_weights(oof, y, mask=mask)
    y_adv = y.copy()
    y_adv[:40] = 1e9
    w_m2, r_m2 = models.optimize_blend_weights(oof, y_adv, mask=mask)
    assert w_m1 == w_m2 and r_m1 == r_m2


def test_cross_fitted_blend_weights_adversarial_fold_isolation() -> None:
    rng = np.random.default_rng(202)
    n = 400
    folds = np.arange(n) % 4
    y = rng.uniform(1.0, 6.0, size=n)
    e1 = rng.normal(0.0, 0.35, size=n)
    e2 = -0.5 * e1 + rng.normal(0.0, 0.30, size=n)
    e3 = rng.normal(0.0, 0.60, size=n)
    oof = {"lgbm": y + e1, "catboost": y + e2, "ridge": y + e3}
    mask = np.ones(n, dtype=bool)
    mask[::25] = False

    cf_ref, pfw_ref, mean_ref = models.cross_fitted_blend_weights(oof, y, folds, mask=mask)
    assert cf_ref.shape == (n,) and np.all(np.isfinite(cf_ref))
    assert set(pfw_ref.keys()) == {0, 1, 2, 3}
    assert np.isclose(sum(mean_ref.values()), 1.0, atol=1e-9)
    assert all(v >= 0.0 for v in mean_ref.values())

    # Perturbing fold k's target by +1e9 must cause EXACT 0.0 diff in fold k's weights & cf_oof[k]!
    for k in (0, 1, 2, 3):
        y_adv = y.copy()
        y_adv[folds == k] = y_adv[folds == k] + 1e9
        cf_adv, pfw_adv, _ = models.cross_fitted_blend_weights(oof, y_adv, folds, mask=mask)
        for name in oof:
            assert pfw_adv[k][name] == pfw_ref[k][name], (
                f"LEAKAGE in cross_fitted_blend_weights fold={k} model={name}: "
                f"{pfw_adv[k][name]} != {pfw_ref[k][name]}"
            )
        np.testing.assert_array_equal(cf_adv[folds == k], cf_ref[folds == k])


# ---------------------------------------------------------------------------
# 8. Per-Meter Routing (DEC-018) & Verbatim src.common.run_cv Compatibility
# ---------------------------------------------------------------------------


def test_per_meter_routing_and_verbatim_common_run_cv() -> None:
    lgb_m2 = models.LGBMModel.for_meter(2, params_by_meter={2: {"num_leaves": 19, "n_jobs": 2}})
    assert lgb_m2.meter == 2 and lgb_m2.num_leaves == 19 and lgb_m2.n_jobs == 2

    ens_m1 = models.EnsembleModel.for_meter(
        1, weights_by_meter={1: {"lgbm": 0.6, "catboost": 0.3, "ridge": 0.1}}
    )
    assert ens_m1.meter == 1
    np.testing.assert_allclose(ens_m1.weights_, [0.6, 0.3, 0.1])

    bldg = make_synthetic_building(sites=(0, 1), buildings_per_site=2, seed=42)
    weather = make_synthetic_weather(
        sites=(0, 1),
        start="2016-01-01 00:00:00",
        end="2016-12-31 23:00:00",
        all_nan_site_cols=(),
        seed=42,
    )
    train = make_synthetic_train(
        bldg,
        meters=(0, 1, 2, 3),
        months=tuple(range(1, 13)),
        hours_per_month=4,
        seed=42,
        inject_outage=False,
    )
    base = make_synthetic_base(train, bldg, weather, prepare=False)

    for factory in (
        lambda: models.LGBMModel(n_estimators=5, num_leaves=7, min_child_samples=2, n_jobs=2, early_stopping_rounds=3),
        lambda: models.CatBoostModel(iterations=5, depth=3, thread_count=2, early_stopping_rounds=3),
        lambda: models.Ridge(alpha=5.0),
        lambda: models.EnsembleModel(
            model_specs=[
                ("lgbm", lambda: models.LGBMModel(n_estimators=5, num_leaves=7, min_child_samples=2, n_jobs=2)),
                ("catboost", lambda: models.CatBoostModel(iterations=5, depth=3, thread_count=2)),
                ("ridge", lambda: models.Ridge(alpha=5.0)),
            ],
            weights=[0.5, 0.3, 0.2],
        ),
    ):
        scores, oof = common.run_cv(base, clean_fn=None, features=common.BasicFeatures, model=factory)
        assert oof.shape == (len(base),)
        assert np.all(np.isfinite(oof)) and np.all(oof >= 0.0)
        for key in ("rmsle", "rmsle_all_rows", "rmsle_meter0", "rmsle_meter1", "rmsle_meter2", "rmsle_meter3"):
            assert np.isfinite(scores[key])
