"""Mandatory synthetic end-to-end pipeline, locking, manifest & validator tests.

Gate coverage: G6 (CV/temporal/OOF), G7 (frozen artifacts), G8 (submission validator),
G9 (reproducibility, atomic IO, cache invalidation, resource lock).

All tests run strictly inside `tmp_path` with `OMP_NUM_THREADS=2` — never touching
real `logs/.heavy_job.lock`, `data/raw/`, `results/`, `artifacts/`, or `outputs/`.
"""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

from src import cleaning, common, data as data_mod, evaluation, features as feat_mod, pipeline, utils
from scripts import predict as predict_mod, run_all as run_all_mod
from tests.conftest import (
    make_synthetic_building,
    make_synthetic_train,
    make_synthetic_weather,
)


def _find_dead_pid() -> int:
    """Return a positive integer PID confirmed not alive on this host."""
    for candidate in (99_999_999, 4_194_300, 999_983, 888_877):
        try:
            os.kill(candidate, 0)
        except ProcessLookupError:
            return candidate
        except PermissionError:
            continue
        except OverflowError:
            continue
    return 999_991


def _build_tmp_pipeline_env(tmp_path: Path) -> tuple[dict[str, Any], Path, Path]:
    """Create a self-contained tiny 4-meter workspace strictly inside `tmp_path`.

    Includes a multi-site `test.csv` ordered in site blocks (intentional timestamp
    inversion between Site 0 and Site 1, mirroring real ASHRAE `test.csv`).
    """
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache" / "smoke"
    artifacts_dir = tmp_path / "artifacts"
    manifests_dir = artifacts_dir / "manifests"
    models_dir = artifacts_dir / "models" / "smoke"
    preprocessors_dir = artifacts_dir / "preprocessors" / "smoke"
    results_dir = tmp_path / "results"
    outputs_dir = tmp_path / "outputs"
    logs_dir = tmp_path / "logs"
    for d in (
        raw_dir,
        cache_dir,
        manifests_dir,
        models_dir,
        preprocessors_dir,
        results_dir,
        outputs_dir,
        logs_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    bldg_raw = make_synthetic_building(sites=(0, 1), buildings_per_site=6, seed=42)
    # Cover full 2016 + Jan 2017 continuously for rolling weather features.
    w_2016 = make_synthetic_weather(
        sites=(0, 1),
        start="2016-01-01 00:00:00",
        end="2016-12-31 23:00:00",
        all_nan_site_cols=(),
        drop_rows_per_site=0,
        seed=42,
    )
    w_2017 = make_synthetic_weather(
        sites=(0, 1),
        start="2017-01-01 00:00:00",
        end="2017-01-15 23:00:00",
        all_nan_site_cols=(),
        drop_rows_per_site=0,
        seed=43,
    )
    w_all = pd.concat([w_2016, w_2017], ignore_index=True)

    train_raw = make_synthetic_train(
        bldg_raw,
        meters=(0, 1, 2, 3),
        months=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
        hours_per_month=8,
        seed=42,
    )

    # Site-block ordered test.csv -> timestamp resets from 2017-01-03 back to 2017-01-02
    # when crossing from Site 0 to Site 1 (mirrors real Kaggle test.csv!).
    test_ts = pd.date_range("2017-01-02 00:00:00", periods=10, freq="h")
    test_rows: list[pd.DataFrame] = []
    for sid in (0, 1):
        site_bids = bldg_raw.loc[bldg_raw["site_id"] == sid, "building_id"].tolist()[:2]
        for bid in site_bids:
            for meter in (0, 1, 2, 3):
                test_rows.append(
                    pd.DataFrame(
                        {
                            "building_id": np.full(len(test_ts), int(bid), dtype=np.int64),
                            "meter": np.full(len(test_ts), int(meter), dtype=np.int64),
                            "timestamp": test_ts,
                        }
                    )
                )
    test_df = pd.concat(test_rows, ignore_index=True)
    test_df.insert(0, "row_id", np.arange(len(test_df), dtype=np.int64))
    # Confirm actual timestamp inversion exists in test_df!
    ts_i64 = test_df["timestamp"].astype("int64").to_numpy()
    assert bool((np.diff(ts_i64) < 0).any()), "Expected site-block timestamp inversion in test_df"

    sample_sub = pd.DataFrame(
        {"row_id": test_df["row_id"], "meter_reading": np.zeros(len(test_df), dtype=np.float64)}
    )

    # Write 6 tiny synthetic raw CSVs so dataset_fingerprint(raw_dir) computes real SHA-256s.
    bldg_raw.to_csv(raw_dir / "building_metadata.csv", index=False)
    w_2016.to_csv(raw_dir / "weather_train.csv", index=False)
    w_2017.to_csv(raw_dir / "weather_test.csv", index=False)
    train_raw.to_csv(raw_dir / "train.csv", index=False)
    test_csv = raw_dir / "test.csv"
    sample_csv = raw_dir / "sample_submission.csv"
    test_df.to_csv(test_csv, index=False)
    sample_sub.to_csv(sample_csv, index=False)

    # Prepare cached Parquets under tmp_path/cache/smoke (matching prepare.py layout).
    bldg_prep = data_mod.prepare_building(bldg_raw)
    w_prep = data_mod.prepare_weather(w_all, build_grid=False, verbose=False)
    bldg_prep.to_parquet(cache_dir / "building_prepared.parquet", index=False)
    w_prep.to_parquet(cache_dir / "weather_prepared.parquet", index=False)
    base_all = common.build_base(train_raw, bldg_prep, w_prep)
    for m in (0, 1, 2, 3):
        mdf = base_all[base_all["meter"] == m].reset_index(drop=True)
        mdf.to_parquet(cache_dir / f"train_base_a09_m{m}.parquet", index=False)

    ds_fp = utils.dataset_fingerprint(raw_dir)
    utils.atomic_write_json(
        cache_dir / "manifest.json",
        {
            "status": "PASS",
            "profile": "smoke",
            "dataset_fingerprint": ds_fp,
        },
    )

    # Configure a compact 2-model blend (lgbm 0.7 + ridge 0.3) per meter to test blending + reload.
    ew_payload = {
        "profile": "smoke",
        "by_meter": {
            str(m): {
                "selected_weights": {"lgbm": 0.7, "ridge": 0.3},
                "component_meta": {
                    "lgbm": {"model_type": "lgbm", "source_exp": "D01"},
                    "ridge": {"model_type": "ridge", "source_exp": "D03"},
                },
            }
            for m in (0, 1, 2, 3)
        },
    }
    utils.atomic_write_json(results_dir / "ensemble_weights_smoke.json", ew_payload)

    cfg: dict[str, Any] = {
        "profile": "smoke",
        "resources": {
            "seed": 42,
            "threads_default": 2,
            "threads_max_exclusive": 8,
            "threads_light": 2,
            "n_jobs": 2,
            "soft_rss_gib": 6.5,
            "hard_rss_gib": 9.5,
            "test_chunk_size": 1000,
            "cache_max_gib": 25.0,
            "require_heavy_lock": False,
        },
        "paths": {
            "raw_dir": str(raw_dir),
            "processed_dir": str(tmp_path / "processed"),
            "cache_dir": str(cache_dir),
            "artifacts_dir": str(artifacts_dir),
            "manifests_dir": str(manifests_dir),
            "models_dir": str(models_dir),
            "preprocessors_dir": str(preprocessors_dir),
            "results_dir": str(results_dir),
            "reports_dir": str(tmp_path / "reports"),
            "outputs_dir": str(outputs_dir),
            "submission_path": str(outputs_dir / "submission_smoke.csv"),
            "logs_dir": str(logs_dir),
            "lock_path": str(logs_dir / ".heavy_job.lock"),
        },
        "data": {
            "meters": [0, 1, 2, 3],
            "include_test_subset": False,
        },
        "cv": {
            "n_folds": 4,
            "scheme": "monthly_modulo_4",
            "use_eval_mask": True,
            "sig_tol": 0.0005,
        },
        "models": {
            "basic_n_estimators": 5,
            "lgbm": {
                "n_estimators": 5,
                "learning_rate": 0.1,
                "num_leaves": 7,
                "min_child_samples": 2,
            },
            "catboost": {
                "iterations": 5,
                "learning_rate": 0.1,
                "depth": 3,
            },
            "ridge": {
                "alpha": 1.0,
            },
        },
    }
    return cfg, test_csv, sample_csv


# ---------------------------------------------------------------------------
# 1. HeavyJobLock (strictly inside tmp_path)
# ---------------------------------------------------------------------------


def test_heavy_job_lock_exclusive_stale_recovery_and_token_release(tmp_path: Path) -> None:
    lock_file = tmp_path / "locks" / ".heavy_job.lock"
    lock1 = utils.HeavyJobLock(lock_file, owner="qa-test-1", task_id="T1")
    lock1.acquire()
    try:
        assert lock_file.is_file()
        info = json.loads(lock_file.read_text(encoding="utf-8"))
        assert info["owner"] == "qa-test-1"
        assert info["pid"] == os.getpid()
        assert info["task_id"] == "T1"
        assert isinstance(info["token"], str) and len(info["token"]) > 0

        # Concurrent acquisition while live PID holds lock MUST raise HeavyJobLockError.
        lock2 = utils.HeavyJobLock(lock_file, owner="qa-test-2", task_id="T2")
        with pytest.raises(utils.HeavyJobLockError):
            lock2.acquire()

        # Releasing with a forged/non-owning token must NOT remove lock1's file.
        impostor = utils.HeavyJobLock(lock_file, owner="impostor", task_id="T-bad")
        impostor._acquired = True
        impostor.release()
        assert lock_file.is_file(), "Non-owning token removed an active lock file!"
    finally:
        lock1.release()

    assert not lock_file.exists(), "Owning lock release left lock file behind!"

    # Stale dead-PID lock must be recovered automatically with RuntimeWarning.
    dead_pid = _find_dead_pid()
    lock_file.write_text(
        json.dumps(
            {
                "owner": "crashed-worker",
                "pid": dead_pid,
                "task_id": "OLD",
                "token": "deadtoken",
                "acquired_at_utc": "2026-01-01T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    with pytest.warns(RuntimeWarning, match="stale HEAVY job lock"):
        with utils.heavy_job_lock("qa-recovery", "T-rec", lock_path=lock_file) as acquired:
            assert acquired is not None and lock_file.is_file()
            cur = json.loads(lock_file.read_text(encoding="utf-8"))
            assert cur["pid"] == os.getpid() and cur["owner"] == "qa-recovery"
    assert not lock_file.exists()


# ---------------------------------------------------------------------------
# 2. Atomic Writes & Protected Paths
# ---------------------------------------------------------------------------


def test_atomic_writes_valid_output_and_no_tmp_leftovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    json_p = tmp_path / "doc.json"
    utils.atomic_write_json(json_p, {"ok": True, "val": 1.25, "missing": float("nan")})
    raw_txt = json_p.read_text(encoding="utf-8")
    assert "NaN" not in raw_txt
    assert json.loads(raw_txt) == {"ok": True, "val": 1.25, "missing": None}

    # Failing write (simulated os.replace OSError) must preserve existing target & clean temp file.
    def _fail_replace(src, dst):
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", _fail_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        utils.atomic_write_json(json_p, {"ok": False})
    monkeypatch.undo()
    assert json.loads(json_p.read_text(encoding="utf-8"))["ok"] is True

    df = pd.DataFrame({"a": [1, 2, 3], "b": [0.5, 1.5, 2.5]})
    csv_p = tmp_path / "tbl.csv"
    utils.atomic_write_csv(csv_p, df, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(csv_p), df)

    pq_p = tmp_path / "tbl.parquet"
    utils.atomic_write_parquet(pq_p, df, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(pq_p), df)

    leftovers = [p.name for p in tmp_path.iterdir() if ".tmp." in p.name]
    assert leftovers == [], f"Leftover atomic temp files: {leftovers}"

    # Protected read-only directories must reject writes.
    for rel in (
        "results/historical/ablation_A_historical.csv",
        "task_A/src/data.py",
        "task_B/src/cleaning.py",
        "ashrae-energy-prediction (2)/train.csv",
        "data/raw/train.csv",
    ):
        with pytest.raises(PermissionError):
            utils.assert_not_protected_path(utils.PROJECT_ROOT / rel)


# ---------------------------------------------------------------------------
# 3. Experiment Manifest Schema (Master Prompt §11, null-not-0)
# ---------------------------------------------------------------------------


def test_write_manifest_section11_fields_and_null_not_zero(tmp_path: Path) -> None:
    out_p = utils.write_manifest(
        exp_id="C99",
        phase="phase_02_features",
        description="Synthetic unrun manifest check",
        profile="smoke",
        status="NOT RUN",
        reference_id="C00",
        dataset_fp="abc123",
        code_version="def456",
        cfg_hash="7890ab",
        seed=42,
        threads=2,
        folds=[0, 1, 2, 3],
        meters=[0, 1, 2, 3],
        rmsle_masked=None,
        rmsle_all_rows=float("nan"),  # must sanitize to JSON null, NEVER 0 or NaN!
        rmsle_by_meter={"0": None, "1": None, "2": None, "3": float("inf")},
        rmsle_by_fold={"0": None, "1": None, "2": None, "3": None},
        pooled_oof_rmsle=None,
        delta_vs_ref=None,
        runtime_sec=None,
        peak_ram_gib=None,
        manifest_dir=tmp_path,
    )
    assert out_p.is_file()
    raw_text = out_p.read_text(encoding="utf-8")
    assert "NaN" not in raw_text and "Infinity" not in raw_text
    doc = json.loads(raw_text)

    required_keys = {
        "exp_id",
        "phase",
        "description",
        "reference_id",
        "dataset_fingerprint",
        "code_version",
        "config_hash",
        "feature_schema",
        "package_versions",
        "os_arch",
        "seed",
        "threads",
        "folds",
        "meters",
        "rows",
        "profile",
        "status",
        "rmsle_masked",
        "rmsle_all_rows",
        "rmsle_by_meter",
        "rmsle_by_fold",
        "pooled_oof_rmsle",
        "delta_vs_ref",
        "runtime_sec",
        "peak_ram_gib",
        "params",
        "decision",
        "artifact_paths",
        "protocol_tag",
    }
    missing = required_keys - set(doc.keys())
    assert not missing, f"Manifest missing Master Prompt §11 fields: {sorted(missing)}"

    # Missing/unrun metrics MUST be JSON null (Python None), NEVER 0 / 0.0!
    for metric_key in (
        "rmsle_masked",
        "rmsle_all_rows",
        "pooled_oof_rmsle",
        "delta_vs_ref",
        "runtime_sec",
        "peak_ram_gib",
    ):
        assert doc[metric_key] is None, f"Expected None (null) for {metric_key}, got {doc[metric_key]!r}"
    for m in ("0", "1", "2", "3"):
        assert doc["rmsle_by_meter"][m] is None
        assert doc["rmsle_by_fold"][m] is None


# ---------------------------------------------------------------------------
# 4. compute_cv_metrics Parity & Pooled OOF vs Naive Fold Mean
# ---------------------------------------------------------------------------


def test_compute_cv_metrics_exact_parity_and_pooled_vs_naive_fold_mean() -> None:
    # Imbalanced fold counts across F0..F3: F0 (month 9, 8 rows, err=2.0) vs F1..F3 (80 rows each, err=0.2).
    rows: list[pd.DataFrame] = []
    # Include 4 excluded Site 0 M0 < 2016-05-21 rows with huge error (50.0).
    rows.append(
        pd.DataFrame(
            {
                "site_id": 0,
                "meter": 0,
                "timestamp": pd.date_range("2016-02-01", periods=4, freq="h"),
                "y": 0.0,
                "oof": 50.0,
            }
        )
    )
    fold_specs = [(9, 8, 2.0), (6, 80, 0.2), (7, 80, 0.2), (8, 80, 0.2)]
    for month, count, err in fold_specs:
        meters = np.arange(count) % 4
        rows.append(
            pd.DataFrame(
                {
                    "site_id": 1,
                    "meter": meters,
                    "timestamp": pd.date_range(f"2016-{month:02d}-01", periods=count, freq="h"),
                    "y": np.full(count, 3.0),
                    "oof": np.full(count, 3.0 + err),
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    y = df["y"].to_numpy(dtype=np.float64)
    oof = df["oof"].to_numpy(dtype=np.float64)

    res = evaluation.compute_cv_metrics(y, oof, df)
    keep = common.eval_mask(df)
    assert int((~keep).sum()) == 4

    expected_masked = float(np.sqrt(np.mean((y[keep] - oof[keep]) ** 2)))
    expected_all = float(np.sqrt(np.mean((y - oof) ** 2)))
    assert np.isclose(res["rmsle"], expected_masked, atol=1e-12)
    assert np.isclose(res["rmsle_masked"], expected_masked, atol=1e-12)
    assert np.isclose(res["pooled_oof_rmsle"], expected_masked, atol=1e-12)
    assert np.isclose(res["rmsle_all_rows"], expected_all, atol=1e-12)
    assert res["rmsle_all_rows"] > res["rmsle_masked"] + 2.0

    # Pooled OOF RMSLE MUST NOT equal naive mean of fold RMSLEs on imbalanced fold sizes!
    naive_fold_mean = float(np.mean([res["rmsle_by_fold"][str(k)] for k in range(4)]))
    assert abs(res["pooled_oof_rmsle"] - naive_fold_mean) > 0.15

    for m in range(4):
        sel_m = keep & (df["meter"].to_numpy() == m)
        exp_m = float(np.sqrt(np.mean((y[sel_m] - oof[sel_m]) ** 2)))
        assert np.isclose(res[f"rmsle_meter{m}"], exp_m, atol=1e-12)
        assert np.isclose(res["rmsle_by_meter"][str(m)], exp_m, atol=1e-12)

    # Non-finite OOF raises ValueError.
    oof_bad = oof.copy()
    oof_bad[0] = np.nan
    with pytest.raises(ValueError):
        evaluation.compute_cv_metrics(y, oof_bad, df)


# ---------------------------------------------------------------------------
# 5. evaluate_decision (Strict DEC-004) & 7-Column Contract Ablation CSV
# ---------------------------------------------------------------------------


def test_evaluate_decision_strict_dec004_and_ablation_upsert(tmp_path: Path) -> None:
    ref_m = {"0": 1.00, "1": 1.10, "2": 1.20, "3": 1.30}

    # delta < 0 and 4/4 meters <= 0 -> accept, significant_0005=True
    d1 = evaluation.evaluate_decision(0.990, 1.000, {"0": 0.99, "1": 1.09, "2": 1.19, "3": 1.29}, ref_m)
    assert d1["decision"].lower() == "accept" and d1["meters_not_worse"] == 4 and d1["significant_0005"] is True

    # delta < 0 and 3/4 meters <= 0 (incl. exact 0.0 tie!) -> accept, significant_0005=False (< 0.0005)
    d2 = evaluation.evaluate_decision(0.9998, 1.000, {"0": 0.999, "1": 1.10, "2": 1.199, "3": 1.305}, ref_m)
    assert d2["decision"].lower() == "accept" and d2["meters_not_worse"] == 3 and d2["significant_0005"] is False

    # delta < 0 but only 2/4 meters <= 0 -> REJECT!
    d3 = evaluation.evaluate_decision(0.980, 1.000, {"0": 0.95, "1": 1.08, "2": 1.21, "3": 1.32}, ref_m)
    assert d3["decision"].lower() == "reject" and d3["meters_not_worse"] == 2

    # delta == 0.0 -> REJECT
    d4 = evaluation.evaluate_decision(1.000, 1.000, ref_m, ref_m)
    assert d4["decision"].lower() == "reject"

    # delta > 0 even with 3/4 meters <= 0 -> REJECT
    d5 = evaluation.evaluate_decision(1.002, 1.000, {"0": 0.99, "1": 1.09, "2": 1.19, "3": 1.45}, ref_m)
    assert d5["decision"].lower() == "reject"

    # Baseline & pending_ref helpers
    assert evaluation.evaluate_decision(1.0, None, ref_m, None, is_baseline=True)["decision"] == "baseline"
    assert evaluation.evaluate_decision(1.0, None, ref_m, None)["decision"] == "pending_ref"

    # upsert_ablation_row enforces exact 7-col PROJECT_CONTRACT.md schema & deduplicates exp_id.
    csv_p = tmp_path / "ablation_C.csv"
    row_base = {
        "exp_id": "C00",
        "description": "baseline",
        "rmsle": 0.95,
        "rmsle_all_rows": 1.16,
        "delta_vs_base": 0.0,
        "decision": "baseline",
        "runtime_min": 1.2,
    }
    evaluation.upsert_ablation_row(csv_p, row_base)
    evaluation.upsert_ablation_row(csv_p, {**row_base, "rmsle": 0.949})
    out_df = pd.read_csv(csv_p)
    assert list(out_df.columns) == [
        "exp_id",
        "description",
        "rmsle",
        "rmsle_all_rows",
        "delta_vs_base",
        "decision",
        "runtime_min",
    ]
    assert len(out_df) == 1 and np.isclose(out_df.loc[0, "rmsle"], 0.949)


# ---------------------------------------------------------------------------
# 6. run_cv_extended Parity, Checkpoint Resume & Fingerprint Invalidation
# ---------------------------------------------------------------------------


def test_run_cv_extended_parity_checkpoint_resume_and_invalidation(tmp_path: Path) -> None:
    bldg_raw = make_synthetic_building(sites=(0, 1, 8), buildings_per_site=6, seed=42)
    bldg = data_mod.prepare_building(bldg_raw)
    w_raw = make_synthetic_weather(
        sites=(0, 1, 8),
        start="2016-01-01 00:00:00",
        end="2016-12-31 23:00:00",
        drop_rows_per_site=0,
        seed=42,
    )
    w_prep = data_mod.prepare_weather(w_raw, build_grid=False, verbose=False)
    w_feat = feat_mod.add_weather_features(w_prep)
    tr = make_synthetic_train(
        bldg_raw, meters=(0, 1, 2, 3), months=tuple(range(1, 13)), hours_per_month=10, seed=42
    )
    base = common.build_base(tr, bldg, w_feat)

    fit_counter = {"count": 0}

    class _CountingProbeModel:
        def fit(self, X, y_log, cat_cols, X_val=None, y_val=None):
            fit_counter["count"] += 1
            self.bias = float(np.mean(y_log))
            self.w = float(np.nanmean(X["te_bldg_mean"].to_numpy(dtype=np.float64)))
            return self

        def predict(self, X) -> np.ndarray:
            v = X["te_bldg_mean"].to_numpy(dtype=np.float64)
            return self.bias + 0.05 * (v - self.w)

    scores_ref, oof_ref = common.run_cv(
        base,
        clean_fn=cleaning.make_clean_mask,
        features=feat_mod.FeatureBuilder,
        model=_CountingProbeModel,
    )

    ckpt_dir = tmp_path / "cv_ckpt"
    fit_counter["count"] = 0
    res1 = evaluation.run_cv_extended(
        base,
        clean_fn=cleaning.make_clean_mask,
        features_factory=feat_mod.FeatureBuilder,
        model_factory=_CountingProbeModel,
        checkpoint_dir=ckpt_dir,
        resume=False,
        fingerprint="fp_v1",
        verbose=False,
    )
    assert fit_counter["count"] == 16
    assert np.all(np.isfinite(res1["oof"]))
    assert float(np.max(np.abs(res1["oof"] - oof_ref))) <= 1e-12
    for key in ("rmsle", "rmsle_all_rows", "rmsle_meter0", "rmsle_meter1", "rmsle_meter2", "rmsle_meter3"):
        assert abs(res1["scores"][key] - scores_ref[key]) <= 1e-12

    # Resume with IDENTICAL fingerprint -> 0 fits, identical OOF!
    fit_counter["count"] = 0
    res2 = evaluation.run_cv_extended(
        base,
        clean_fn=cleaning.make_clean_mask,
        features_factory=feat_mod.FeatureBuilder,
        model_factory=_CountingProbeModel,
        checkpoint_dir=ckpt_dir,
        resume=True,
        fingerprint="fp_v1",
        verbose=False,
    )
    assert fit_counter["count"] == 0, "Expected resume to skip all 16 completed folds!"
    np.testing.assert_array_equal(res2["oof"], res1["oof"])

    # Resume with CHANGED fingerprint -> auto-invalidates stale checkpoints -> 16 fresh fits!
    fit_counter["count"] = 0
    res3 = evaluation.run_cv_extended(
        base,
        clean_fn=cleaning.make_clean_mask,
        features_factory=feat_mod.FeatureBuilder,
        model_factory=_CountingProbeModel,
        checkpoint_dir=ckpt_dir,
        resume=True,
        fingerprint="fp_v2_invalidated",
        verbose=False,
    )
    assert fit_counter["count"] == 16, "Changed fingerprint must invalidate stale checkpoints!"
    np.testing.assert_array_equal(res3["oof"], res1["oof"])

    # Non-finite model predictions MUST raise ValueError (never zero-filled).
    class _NanModel:
        def fit(self, X, y_log, cat_cols, X_val=None, y_val=None):
            return self

        def predict(self, X):
            arr = np.ones(len(X), dtype=np.float64)
            arr[0] = np.nan
            return arr

    with pytest.raises(ValueError):
        evaluation.run_cv_extended(base, model_factory=_NanModel, verbose=False)


# ---------------------------------------------------------------------------
# 7. run_temporal_eval (T1-9 -> T10-12 Disjoint Diagnostic Evaluation)
# ---------------------------------------------------------------------------


def test_run_temporal_eval_disjoint_t1_9_to_t10_12() -> None:
    bldg = make_synthetic_building(sites=(0, 1), buildings_per_site=6, seed=12)
    weather = make_synthetic_weather(
        sites=(0, 1),
        start="2016-01-01 00:00:00",
        end="2016-12-31 23:00:00",
        all_nan_site_cols=(),
        seed=12,
    )
    train = make_synthetic_train(
        bldg, meters=(0, 1, 2, 3), months=tuple(range(1, 13)), hours_per_month=6, seed=12
    )
    base = common.build_base(train, bldg, weather)
    seen_splits: list[tuple[set[int], set[int]]] = []

    class _SpyBasicFeatures(common.BasicFeatures):
        def fit(self, df):
            self._tr_months = set(df["timestamp"].dt.month.unique().tolist())
            return self

        def transform(self, df):
            ms = set(df["timestamp"].dt.month.unique().tolist())
            if ms != self._tr_months:
                seen_splits.append((self._tr_months, ms))
            return super().transform(df)

    class _MeanModel:
        def fit(self, X, y_log, cat_cols, X_val=None, y_val=None):
            self.m = float(np.mean(y_log))
            return self

        def predict(self, X):
            return np.full(len(X), self.m, dtype=np.float64)

    out = evaluation.run_temporal_eval(
        base,
        clean_fn=cleaning.make_clean_mask,
        features_factory=_SpyBasicFeatures,
        model_factory=_MeanModel,
        protocol_tag="diagnostic_temporal_holdout",
        verbose=False,
    )
    assert out["protocol_tag"] == "diagnostic_temporal_holdout"
    assert out["train_months"] == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert out["val_months"] == [10, 11, 12]
    assert np.isfinite(out["rmsle"]) and np.isfinite(out["rmsle_meter0"])
    assert set(out["rmsle_by_meter"].keys()) == {"0", "1", "2", "3"}
    assert all(np.isfinite(v) for v in out["rmsle_by_meter"].values())
    assert len(seen_splits) == 4
    for tr_m, va_m in seen_splits:
        assert tr_m == {1, 2, 3, 4, 5, 6, 7, 8, 9}
        assert va_m == {10, 11, 12}
        assert tr_m.isdisjoint(va_m)


# ---------------------------------------------------------------------------
# 8. E2E Synthetic train_full_all_meters + predict_chunked + Validator
# ---------------------------------------------------------------------------


def test_e2e_train_predict_chunked_vs_batch_parity_resume_and_frozen_fb(tmp_path: Path) -> None:
    cfg, test_csv, sample_csv = _build_tmp_pipeline_env(tmp_path)

    train_res = pipeline.train_full_all_meters(cfg, threads=2, verbose=False)
    assert train_res["status"] == "PASS"
    assert train_res["meters"] == [0, 1, 2, 3]
    assert train_res["total_removed"] > 0  # B05 removed Site 0 M0 < 2016-05-21 + outage

    # Every reloaded FeatureBuilder MUST be strictly frozen with zero inner OOF state.
    for m in (0, 1, 2, 3):
        fb_path = Path(cfg["paths"]["preprocessors_dir"]) / f"m{m}" / "feature_builder.joblib"
        assert fb_path.is_file()
        fb_rel = joblib.load(fb_path)
        assert fb_rel.is_frozen_ is True
        assert getattr(fb_rel, "_inner_oof_maps_", None) is None
        assert getattr(fb_rel, "_fit_key_digest_", None) is None

    # Train manifest uses null (None) for non-applicable CV metrics.
    train_manifest = json.loads(Path(train_res["manifest_path"]).read_text(encoding="utf-8"))
    assert train_manifest["status"] == "PASS"
    assert train_manifest["rmsle_masked"] is None

    # 1) Single-batch prediction
    sub_batch = tmp_path / "outputs" / "sub_batch.csv"
    res_batch = pipeline.predict_chunked(
        cfg, chunk_size=10_000, output_path=sub_batch, test_path=test_csv, force=True, verbose=False
    )
    assert res_batch["status"] == "PASS"

    # 2) Small chunk prediction (29 rows splits across site timestamp inversions & all meters!)
    sub_chunked = tmp_path / "outputs" / "sub_chunked.csv"
    res_chunk = pipeline.predict_chunked(
        cfg, chunk_size=29, output_path=sub_chunked, test_path=test_csv, force=True, verbose=False
    )
    assert res_chunk["status"] == "PASS"
    assert res_chunk["n_chunks"] >= 5

    df_b = pd.read_csv(sub_batch)
    df_c = pd.read_csv(sub_chunked)
    assert list(df_b.columns) == ["row_id", "meter_reading"]
    assert list(df_c.columns) == ["row_id", "meter_reading"]
    np.testing.assert_array_equal(df_b["row_id"].to_numpy(), df_c["row_id"].to_numpy())
    assert float(np.max(np.abs(df_b["meter_reading"].to_numpy() - df_c["meter_reading"].to_numpy()))) <= 1e-6
    assert (df_c["meter_reading"].to_numpy() >= 0.0).all()

    # 3) Resume from partial chunk checkpoints -> byte-identical submission!
    orig_sha = utils.file_sha256(sub_chunked)
    chunks_dir = Path(cfg["paths"]["cache_dir"]) / "pred_chunks"
    ck_csvs = sorted(chunks_dir.glob("chunk_*.csv"))
    assert len(ck_csvs) >= 3
    for p in ck_csvs[-2:]:
        p.unlink()
    sub_resumed = tmp_path / "outputs" / "sub_resumed.csv"
    res_resume = pipeline.predict_chunked(
        cfg, chunk_size=29, output_path=sub_resumed, test_path=test_csv, resume=True, force=False, verbose=False
    )
    assert res_resume["resumed_chunks"] == len(ck_csvs) - 2
    assert utils.file_sha256(sub_resumed) == orig_sha

    # 4) Streaming validator PASS on valid 4-meter submission.
    val_rep = pipeline.validate_submission_streaming(
        sub_chunked, test_csv, sample_sub_path=sample_csv, chunk_size=29
    )
    assert val_rep["valid"] is True and val_rep["status"] == "PASS"
    assert val_rep["header_ok"] is True
    assert val_rep["all_four_meters_present"] is True
    assert val_rep["row_id_strictly_increasing"] is True
    assert val_rep["sha256"] == orig_sha
    assert set(val_rep["per_meter_stats"].keys()) == {"0", "1", "2", "3"}


@pytest.mark.parametrize("bad_val", [np.nan, np.inf])
def test_predict_chunked_raises_on_non_finite_model_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_val: float,
) -> None:
    from src.models import LGBMModel

    cfg, test_csv, _ = _build_tmp_pipeline_env(tmp_path)
    pipeline.train_full_all_meters(cfg, threads=2, verbose=False)

    orig_predict = LGBMModel.predict

    def _corrupt_predict(self, X):
        out = orig_predict(self, X).copy()
        if len(out) > 0:
            out[0] = bad_val
        return out

    monkeypatch.setattr(LGBMModel, "predict", _corrupt_predict)
    with pytest.raises(ValueError):
        pipeline.predict_chunked(
            cfg,
            chunk_size=50,
            output_path=tmp_path / "outputs" / "should_fail.csv",
            test_path=test_csv,
            force=True,
            verbose=False,
        )


@pytest.mark.parametrize(
    "corruption",
    [
        "extra_index_col",
        "wrong_header",
        "missing_row",
        "extra_row",
        "swapped_row_id_order",
        "duplicate_row_id",
        "nan_value",
        "pos_inf_value",
        "neg_inf_value",
        "negative_value",
    ],
)
def test_validate_submission_streaming_rejects_all_corruptions(
    tmp_path: Path,
    corruption: str,
) -> None:
    n = 40
    test_df = pd.DataFrame(
        {
            "row_id": np.arange(n, dtype=np.int64),
            "building_id": np.arange(n) % 4,
            "meter": np.arange(n) % 4,
            "timestamp": pd.date_range("2017-01-01", periods=n, freq="h"),
        }
    )
    valid_sub = pd.DataFrame(
        {
            "row_id": np.arange(n, dtype=np.int64),
            "meter_reading": np.linspace(0.0, 100.0, n),
        }
    )
    test_csv = tmp_path / "test.csv"
    sample_csv = tmp_path / "sample_submission.csv"
    bad_csv = tmp_path / f"bad_{corruption}.csv"
    test_df.to_csv(test_csv, index=False)
    valid_sub.assign(meter_reading=0.0).to_csv(sample_csv, index=False)

    if corruption == "extra_index_col":
        valid_sub.to_csv(bad_csv, index=True)
    elif corruption == "wrong_header":
        valid_sub.rename(columns={"row_id": "id", "meter_reading": "prediction"}).to_csv(
            bad_csv, index=False
        )
    elif corruption == "missing_row":
        valid_sub.iloc[:-1].to_csv(bad_csv, index=False)
    elif corruption == "extra_row":
        extra = pd.concat(
            [valid_sub, pd.DataFrame({"row_id": [n], "meter_reading": [1.0]})], ignore_index=True
        )
        extra.to_csv(bad_csv, index=False)
    elif corruption == "swapped_row_id_order":
        df_s = valid_sub.copy()
        df_s.loc[2, "row_id"], df_s.loc[3, "row_id"] = 3, 2
        df_s.to_csv(bad_csv, index=False)
    elif corruption == "duplicate_row_id":
        df_d = valid_sub.copy()
        # Cross-chunk duplicate when chunk_size=15 (duplicates row_id=14 at position 15).
        df_d.loc[15, "row_id"] = 14
        df_d.to_csv(bad_csv, index=False)
    elif corruption == "nan_value":
        df_n = valid_sub.copy()
        df_n.loc[5, "meter_reading"] = np.nan
        df_n.to_csv(bad_csv, index=False)
    elif corruption == "pos_inf_value":
        lines = valid_sub.to_csv(index=False).splitlines()
        lines[6] = "5,inf"
        bad_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif corruption == "neg_inf_value":
        lines = valid_sub.to_csv(index=False).splitlines()
        lines[6] = "5,-inf"
        bad_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif corruption == "negative_value":
        df_neg = valid_sub.copy()
        df_neg.loc[7, "meter_reading"] = -0.001
        df_neg.to_csv(bad_csv, index=False)

    with pytest.raises(ValueError):
        pipeline.validate_submission_streaming(
            bad_csv, test_csv, sample_sub_path=sample_csv, chunk_size=15, raise_on_error=True
        )

    rep = pipeline.validate_submission_streaming(
        bad_csv, test_csv, sample_sub_path=sample_csv, chunk_size=15, raise_on_error=False
    )
    assert rep["valid"] is False and rep["status"] == "FAIL" and len(rep["errors"]) > 0


# ---------------------------------------------------------------------------
# 9. selected_features.json Interop (scripts/task_C.py -> src/pipeline.py)
# ---------------------------------------------------------------------------


def test_selected_features_json_interop_task_c_to_pipeline(tmp_path: Path) -> None:
    rdir = tmp_path / "results"
    rdir.mkdir()

    # Exact fallback to default FeatureBuilder() when file absent.
    def_kw = pipeline.resolve_selected_feature_kwargs("smoke", results_dir=rdir)
    assert feat_mod.FeatureBuilder(**def_kw).feature_names_ == feat_mod.FeatureBuilder().feature_names_

    # Build canonical Task C dynamic C07 payload matching scripts/task_C.py:867-893.
    partial_kwargs = {
        "use_expanded_meta": True,
        "use_calendar": True,
        "use_physical_weather": False,
        "use_rolling_weather": False,
        "use_operating_schedule": False,
        "use_target_stats": True,
        "smoothing_m": 15.0,
        "smoothing_m_hour": 25.0,
        "smoothing_m_dow": 20.0,
        "smoothing_m_how": 35.0,
        "smoothing_m_site": 12.0,
        "base_temp_c": 18.3,
    }
    proto = feat_mod.FeatureBuilder(**partial_kwargs)
    task_c_payload = {
        "selected_exp_id": "C07",
        "profile": "smoke",
        "reference_exp_id": "C00",
        "feature_builder_kwargs": partial_kwargs,
        "accepted_groups": ["C01", "C02", "C06"],
        "rejected_groups": ["C03", "C04", "C05"],
        "requires_weather_features": False,
        "feature_count": len(proto.feature_names_),
        "feature_names": list(proto.feature_names_),
        "categorical_cols": list(proto.categorical_cols),
        "rmsle_masked": 0.9123,
        "rmsle_all_rows": 1.1234,
        "rmsle_by_meter": {"0": 0.85, "1": 0.95, "2": 1.05, "3": 1.15},
        "generated_at_utc": "2026-12-09T00:00:00Z",
        "code_version": "abc",
        "dataset_fingerprint": "def",
    }
    utils.atomic_write_json(rdir / "selected_features_smoke.json", task_c_payload)

    resolved_kw, meta = pipeline.load_selected_features("smoke", results_dir=rdir)
    assert meta["source"] == "file" and meta["selected_exp_id"] == "C07"
    rebuilt = feat_mod.FeatureBuilder(**resolved_kw)
    assert rebuilt.feature_names_ == task_c_payload["feature_names"]
    assert rebuilt.categorical_cols == task_c_payload["categorical_cols"]
    assert resolved_kw["smoothing_m"] == 15.0
    assert resolved_kw["use_physical_weather"] is False

    # Profile="full" must NOT read selected_features_smoke.json.
    _, full_meta = pipeline.load_selected_features("full", results_dir=rdir)
    assert full_meta["source"] == "default_FeatureBuilder"

    # Unknown kwarg must raise ValueError cleanly.
    bad_payload = {**task_c_payload, "feature_builder_kwargs": {"nonexistent_flag": True}}
    utils.atomic_write_json(rdir / "selected_features.json", bad_payload)
    with pytest.raises(ValueError):
        pipeline.resolve_selected_feature_kwargs("full", results_dir=rdir)


# ---------------------------------------------------------------------------
# 10. scripts/run_all.py YAML Config Validation & --dry-run
# ---------------------------------------------------------------------------


def test_run_all_yaml_validation_and_dry_run() -> None:
    for profile in ("smoke", "standard", "full"):
        cfg = utils.load_config(profile)
        run_all_mod.validate_yaml_config(cfg, profile)

    smoke_cfg = utils.load_config("smoke")

    bad_missing = copy.deepcopy(smoke_cfg)
    del bad_missing["models"]
    with pytest.raises(ValueError):
        run_all_mod.validate_yaml_config(bad_missing, "smoke")

    with pytest.raises(ValueError):
        run_all_mod.validate_yaml_config(smoke_cfg, "full")

    bad_chunk = copy.deepcopy(smoke_cfg)
    bad_chunk["resources"]["test_chunk_size"] = 5_000_000
    with pytest.raises(ValueError):
        run_all_mod.validate_yaml_config(bad_chunk, "smoke")

    bad_cache = copy.deepcopy(smoke_cfg)
    bad_cache["resources"]["cache_max_gib"] = 30.0
    with pytest.raises(ValueError):
        run_all_mod.validate_yaml_config(bad_cache, "smoke")

    bad_sub = copy.deepcopy(smoke_cfg)
    bad_sub["paths"]["submission_path"] = "outputs/submission.csv"
    with pytest.raises(ValueError):
        run_all_mod.validate_yaml_config(bad_sub, "smoke")

    bad_prot = copy.deepcopy(smoke_cfg)
    bad_prot["paths"]["results_dir"] = "results/historical"
    with pytest.raises(PermissionError):
        run_all_mod.validate_yaml_config(bad_prot, "smoke")

    # Subprocess dry-run must exit 0 without modifying files or acquiring real heavy lock.
    env = {**os.environ, "OMP_NUM_THREADS": "2", "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [sys.executable, "-m", "scripts.run_all", "--profile", "smoke", "--skip-report", "--dry-run"],
        cwd=str(utils.PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"run_all --dry-run failed: {proc.stderr}\n{proc.stdout}"
    assert "DRY RUN OK" in proc.stdout


# ---------------------------------------------------------------------------
# 11. Targeted Regression Tests for DEF-PIPE-01, DEF-PIPE-04, DEF-PIPE-05
# ---------------------------------------------------------------------------


def test_zero_weight_override_and_code_fingerprint_regression(tmp_path: Path) -> None:
    """DEF-PIPE-01 & DEF-PIPE-04: non-empty 9-file fingerprint & explicit 0.0 weight override."""
    fp = pipeline.pipeline_code_fingerprint()
    assert len(fp["files"]) == 9
    assert "pipeline.py" in fp["files"] and "features.py" in fp["files"]
    assert len(fp["combined_sha256"]) == 64

    cfg, _, _ = _build_tmp_pipeline_env(tmp_path)
    pipeline.train_full_all_meters(cfg, meters=[0], threads=2, verbose=False)

    # Override trained (lgbm=0.7, ridge=0.3) -> (lgbm=1.0, ridge=0.0): must drop ridge cleanly.
    override = {"by_meter": {"0": {"selected_weights": {"lgbm": 1.0, "ridge": 0.0}}}}
    bundles, _ = pipeline._load_frozen_meter_bundles(
        cfg, meters=[0], ensemble_weights_override=override
    )
    loaded_names = [c["name"] for c in bundles[0]["components"]]
    loaded_weights = [c["weight"] for c in bundles[0]["components"]]
    assert loaded_names == ["lgbm"], f"Expected zeroed 'ridge' excluded, got {loaded_names}"
    np.testing.assert_allclose(loaded_weights, [1.0], atol=1e-12)


@pytest.mark.parametrize("bad_rid", ["0.0", "1e0"])
def test_validate_submission_streaming_float_row_id_regression(
    tmp_path: Path,
    bad_rid: str,
) -> None:
    """DEF-PIPE-05: float/sci-formatted row_id returns structured FAIL when raise_on_error=False."""
    n = 8
    test_df = pd.DataFrame(
        {
            "row_id": np.arange(n, dtype=np.int64),
            "building_id": np.arange(n) % 4,
            "meter": np.arange(n) % 4,
            "timestamp": pd.date_range("2017-01-01", periods=n, freq="h"),
        }
    )
    test_csv = tmp_path / "test.csv"
    bad_csv = tmp_path / f"bad_rid_{bad_rid}.csv"
    test_df.to_csv(test_csv, index=False)

    lines = ["row_id,meter_reading"] + [
        f"{bad_rid if i == 0 else i},{float(i):.2f}" for i in range(n)
    ]
    bad_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rep = pipeline.validate_submission_streaming(
        bad_csv, test_csv, chunk_size=4, raise_on_error=False
    )
    assert rep["valid"] is False and rep["status"] == "FAIL" and len(rep["errors"]) > 0

    with pytest.raises(ValueError):
        pipeline.validate_submission_streaming(
            bad_csv, test_csv, chunk_size=4, raise_on_error=True
        )


# ---------------------------------------------------------------------------
# 12. scripts/predict.py --validate-only Read-Only & Report Path Safety (REV-04)
# ---------------------------------------------------------------------------

_SENTINEL_MANIFEST_BYTES = (
    b'{\n  "prediction":   {"runtime_sec": 1471.172},\n'
    b'  "sentinel": "keep-exact-bytes"\n}\n'
)


def _loads_strict_json(path: Path) -> dict[str, Any]:
    def _reject_constant(token: str) -> Any:
        raise AssertionError(f"Non-strict JSON constant emitted: {token!r}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)


def _build_predict_cli_fixture(
    tmp_path: Path,
    *,
    profile: str = "smoke",
    create_manifest_dir: bool = True,
    sentinel_bytes: bytes | None = _SENTINEL_MANIFEST_BYTES,
    bad_kind: str | None = None,
) -> dict[str, Any]:
    raw_dir = tmp_path / "raw"
    cache_dir = tmp_path / "cache" / profile
    artifacts_dir = tmp_path / "artifacts"
    manifests_dir = artifacts_dir / "manifests"
    outputs_dir = tmp_path / "outputs"
    lock_path = tmp_path / "logs" / ".heavy_job.lock"
    for d in (raw_dir, cache_dir, outputs_dir):
        d.mkdir(parents=True, exist_ok=True)
    if create_manifest_dir:
        manifests_dir.mkdir(parents=True, exist_ok=True)

    n = 8
    test_df = pd.DataFrame(
        {
            "row_id": np.arange(n, dtype=np.int64),
            "building_id": np.arange(n, dtype=np.int16) % 4,
            "meter": np.arange(n, dtype=np.int8) % 4,
            "timestamp": pd.date_range("2017-01-01", periods=n, freq="h"),
        }
    )
    test_csv = raw_dir / "test.csv"
    sample_csv = raw_dir / "sample_submission.csv"
    test_df.to_csv(test_csv, index=False)
    pd.DataFrame({"row_id": np.arange(n, dtype=np.int64), "meter_reading": 0.0}).to_csv(
        sample_csv, index=False
    )

    sub_name = "submission.csv" if profile == "full" else f"submission_{profile}.csv"
    sub_csv = outputs_dir / sub_name
    if bad_kind is None:
        lines = ["row_id,meter_reading"] + [f"{i},{10.5 + i:.2f}" for i in range(n)]
        sub_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif bad_kind == "negative":
        lines = ["row_id,meter_reading"] + [
            f"{i},{-1.0 if i == 2 else 5.0 + i:.2f}" for i in range(n)
        ]
        sub_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif bad_kind == "nan":
        lines = ["row_id,meter_reading"] + [
            f"{i},{'nan' if i == 1 else f'{5.0 + i:.2f}'}" for i in range(n)
        ]
        sub_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif bad_kind == "row_count":
        lines = ["row_id,meter_reading"] + [f"{i},{5.0 + i:.2f}" for i in range(n - 1)]
        sub_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif bad_kind == "dup_row_id":
        lines = ["row_id,meter_reading"] + [
            f"{0 if i == 1 else i},{5.0 + i:.2f}" for i in range(n)
        ]
        sub_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif bad_kind == "missing":
        pass
    else:
        raise ValueError(f"Unsupported bad_kind={bad_kind!r}")

    manifest_path = manifests_dir / f"submission_{profile}.json"
    manifest_mtime_ns: int | None = None
    if create_manifest_dir and sentinel_bytes is not None:
        manifest_path.write_bytes(sentinel_bytes)
        os.utime(manifest_path, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
        manifest_mtime_ns = manifest_path.stat().st_mtime_ns

    cfg = copy.deepcopy(utils.load_config(profile))
    cfg["paths"] = {
        **cfg["paths"],
        "raw_dir": str(raw_dir),
        "cache_dir": str(cache_dir),
        "manifests_dir": str(manifests_dir),
        "models_dir": str(artifacts_dir / "models" / profile),
        "preprocessors_dir": str(artifacts_dir / "preprocessors" / profile),
        "results_dir": str(tmp_path / "results"),
        "outputs_dir": str(outputs_dir),
        "submission_path": str(sub_csv),
        "lock_path": str(lock_path),
    }
    return {
        "cfg": cfg,
        "test_csv": test_csv,
        "sample_csv": sample_csv,
        "sub_csv": sub_csv,
        "manifests_dir": manifests_dir,
        "manifest_path": manifest_path,
        "manifest_mtime_ns": manifest_mtime_ns,
        "lock_path": lock_path,
    }


def test_predict_validate_only_default_read_only_valid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = _build_predict_cli_fixture(tmp_path, profile="full")
    lock_calls: list[bool] = []
    real_lock = predict_mod.heavy_job_lock

    def _spy_lock(*args: Any, **kwargs: Any) -> Any:
        lock_calls.append(bool(kwargs.get("enabled", True)))
        return real_lock(*args, **kwargs)

    monkeypatch.setattr(predict_mod, "load_config", lambda _p: env["cfg"])
    monkeypatch.setattr(predict_mod, "heavy_job_lock", _spy_lock)

    rc = predict_mod.main(
        [
            "--profile",
            "full",
            "--validate-only",
            "--output",
            str(env["sub_csv"]),
            "--test-path",
            str(env["test_csv"]),
            "--sample-sub",
            str(env["sample_csv"]),
            "--chunk-size",
            "4",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "PASS" in out and "read_only=True" in out and "kaggle_status=NOT SUBMITTED" in out
    assert env["manifest_path"].read_bytes() == _SENTINEL_MANIFEST_BYTES
    assert env["manifest_path"].stat().st_mtime_ns == env["manifest_mtime_ns"]
    assert list(env["manifests_dir"].iterdir()) == [env["manifest_path"]]
    assert lock_calls == [False]
    assert not env["lock_path"].exists() and not env["lock_path"].parent.exists()

    # Empty pre-existing manifests_dir must also remain empty.
    env["manifest_path"].unlink()
    rc_empty = predict_mod.main(
        [
            "--profile",
            "full",
            "--validate-only",
            "--output",
            str(env["sub_csv"]),
            "--test-path",
            str(env["test_csv"]),
            "--chunk-size",
            "4",
        ]
    )
    assert rc_empty == 0
    assert list(env["manifests_dir"].iterdir()) == []

    # Explicit --lock requests acquiring the lock during --validate-only.
    rc_lock = predict_mod.main(
        [
            "--profile",
            "full",
            "--validate-only",
            "--lock",
            "--output",
            str(env["sub_csv"]),
            "--test-path",
            str(env["test_csv"]),
            "--chunk-size",
            "4",
        ]
    )
    assert rc_lock == 0
    assert lock_calls[-1] is True


@pytest.mark.parametrize("bad_kind", ["negative", "nan", "row_count", "dup_row_id", "missing"])
def test_predict_validate_only_default_read_only_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_kind: str,
) -> None:
    env = _build_predict_cli_fixture(tmp_path, profile="smoke", bad_kind=bad_kind)
    monkeypatch.setattr(predict_mod, "load_config", lambda _p: env["cfg"])

    rc = predict_mod.main(
        [
            "--profile",
            "smoke",
            "--validate-only",
            "--output",
            str(env["sub_csv"]),
            "--test-path",
            str(env["test_csv"]),
            "--sample-sub",
            str(env["sample_csv"]),
            "--chunk-size",
            "4",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 1
    assert err.strip() != ""
    assert env["manifest_path"].read_bytes() == _SENTINEL_MANIFEST_BYTES
    assert env["manifest_path"].stat().st_mtime_ns == env["manifest_mtime_ns"]
    assert not env["lock_path"].exists()


def test_predict_validate_only_without_manifest_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = _build_predict_cli_fixture(
        tmp_path, profile="smoke", create_manifest_dir=False, sentinel_bytes=None
    )
    monkeypatch.setattr(predict_mod, "load_config", lambda _p: env["cfg"])

    rc = predict_mod.main(
        [
            "--profile",
            "smoke",
            "--validate-only",
            "--output",
            str(env["sub_csv"]),
            "--test-path",
            str(env["test_csv"]),
            "--chunk-size",
            "4",
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "read_only=True" in out and "kaggle_status=NOT SUBMITTED" in out
    assert not env["manifests_dir"].exists()
    assert not env["manifests_dir"].parent.exists()
    assert not env["lock_path"].exists()


@pytest.mark.parametrize(("bad_kind", "expected_rc"), [(None, 0), ("negative", 1)])
def test_predict_validate_only_write_validation_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_kind: str | None,
    expected_rc: int,
) -> None:
    env = _build_predict_cli_fixture(tmp_path, profile="smoke", bad_kind=bad_kind)
    monkeypatch.setattr(predict_mod, "load_config", lambda _p: env["cfg"])
    report_path = tmp_path / "validation_reports" / "val_report.json"

    rc = predict_mod.main(
        [
            "--profile",
            "smoke",
            "--validate-only",
            "--write-validation-report",
            str(report_path),
            "--output",
            str(env["sub_csv"]),
            "--test-path",
            str(env["test_csv"]),
            "--sample-sub",
            str(env["sample_csv"]),
            "--chunk-size",
            "4",
        ]
    )
    captured = capsys.readouterr()
    assert rc == expected_rc
    assert report_path.is_file()
    doc = _loads_strict_json(report_path)
    expected_valid = bad_kind is None
    assert doc["report_type"] == "submission_validation_report"
    assert doc["read_only_manifest_preserved"] is True
    assert doc["profile"] == "smoke"
    assert doc["valid"] is expected_valid
    assert doc["status"] == ("PASS" if expected_valid else "FAIL")
    assert doc["kaggle_status"] == "NOT SUBMITTED"
    assert doc["validate_only"] is True
    assert doc["submission_path"] == str(env["sub_csv"])
    assert doc["test_source"] == str(env["test_csv"])
    assert doc["sample_submission_csv"] == str(env["sample_csv"])
    assert doc["rows_submission"] == 8
    assert isinstance(doc["size_bytes"], int) and doc["size_bytes"] > 0
    assert isinstance(doc["sha256"], str) and len(doc["sha256"]) == 64
    assert isinstance(doc["code_version"], dict) and len(doc["code_version"]["combined_sha256"]) == 64
    assert isinstance(doc["config_hash"], str) and len(doc["config_hash"]) == 64
    assert "dataset_fingerprint" in doc
    assert isinstance(doc["runtime_sec"], (int, float)) and doc["runtime_sec"] >= 0.0
    assert isinstance(doc["peak_ram_gib"], (int, float)) and doc["peak_ram_gib"] > 0.0
    assert doc["validation"]["valid"] is expected_valid
    assert doc["validation"]["sha256"] == doc["sha256"]
    if expected_valid:
        assert str(report_path) in captured.out
        assert "kaggle_status=NOT SUBMITTED" in captured.out
    else:
        assert "VALIDATION FAILED" in captured.err

    # Canonical sentinel manifest must remain byte-identical with preserved mtime.
    assert env["manifest_path"].read_bytes() == _SENTINEL_MANIFEST_BYTES
    assert env["manifest_path"].stat().st_mtime_ns == env["manifest_mtime_ns"]


def test_predict_validate_only_report_path_safety_rejections(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = _build_predict_cli_fixture(tmp_path, profile="smoke")
    manifests_dir: Path = env["manifests_dir"]
    manifest_smoke: Path = env["manifest_path"]
    manifest_full = manifests_dir / "submission_full.json"
    other_manifest = manifests_dir / "D06_full.json"
    existing_file = tmp_path / "existing_report.json"

    full_bytes = b'{"sentinel": "full-manifest-untouched"}\n'
    other_bytes = b'{"sentinel": "other-manifest-untouched"}\n'
    existing_bytes = b'{"sentinel": "existing-regular-file"}\n'
    manifest_full.write_bytes(full_bytes)
    other_manifest.write_bytes(other_bytes)
    existing_file.write_bytes(existing_bytes)
    sub_bytes = env["sub_csv"].read_bytes()

    sym_to_manifest = tmp_path / "sym_manifest.json"
    sym_to_manifest.symlink_to(manifest_smoke)
    sym_manifest_dir = tmp_path / "sym_manifests_dir"
    sym_manifest_dir.symlink_to(manifests_dir, target_is_directory=True)
    hardlink_manifest = tmp_path / "hardlink_manifest.json"
    os.link(manifest_smoke, hardlink_manifest)
    hardlink_other = tmp_path / "hardlink_other_manifest.json"
    os.link(other_manifest, hardlink_other)
    dangling_target = tmp_path / "dangling_dest.json"
    dangling_symlink = tmp_path / "dangling_link.json"
    dangling_symlink.symlink_to(dangling_target)
    existing_dir = tmp_path / "some_dir"
    existing_dir.mkdir()
    protected_target = utils.PROJECT_ROOT / "results" / "historical" / "val_report_forbidden.json"

    def _forbid_validation(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Validation must fail fast before scanning submission.")

    def _forbid_predict(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Inference must not execute when CLI flag combination is rejected.")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(predict_mod, "load_config", lambda _p: env["cfg"])
    monkeypatch.setattr(predict_mod, "validate_submission_streaming", _forbid_validation)
    monkeypatch.setattr(predict_mod, "predict_chunked", _forbid_predict)

    rejected_targets = [
        str(manifest_smoke),                                        # (a) direct canonical manifest
        "artifacts/manifests/../manifests/submission_smoke.json",   # (b) relative dotdot alias
        str(sym_to_manifest),                                       # (c1) symlink to manifest
        str(sym_manifest_dir / "submission_smoke.json"),            # (c2) symlinked parent -> canonical
        str(sym_manifest_dir / "submission_standard.json"),         # (c3) symlinked parent -> submission_*.json
        str(hardlink_manifest),                                     # (d1) hardlink to canonical manifest
        str(hardlink_other),                                        # (d2) hardlink to another manifest
        str(manifest_full),                                         # (e1) another submission_*.json (existing)
        str(manifests_dir / "submission_standard.json"),            # (e2) another submission_*.json (absent)
        str(existing_file),                                         # (f) existing regular file collision
        str(dangling_symlink),                                      # (g) dangling symlink
        str(env["sub_csv"]),                                        # (h1) submission CSV itself
        str(env["test_csv"]),                                       # (h2) test CSV itself
        str(env["sample_csv"]),                                     # (h3) sample_submission CSV itself
        str(existing_dir),                                          # existing directory
        str(tmp_path / "trailing_slash") + os.sep,                  # trailing path separator
        str(protected_target),                                      # PROTECTED_DIRS entry
        "   ",                                                      # blank path
    ]

    base_args = [
        "--profile",
        "smoke",
        "--validate-only",
        "--output",
        str(env["sub_csv"]),
        "--test-path",
        str(env["test_csv"]),
        "--sample-sub",
        str(env["sample_csv"]),
    ]
    for target in rejected_targets:
        rc = predict_mod.main([*base_args, "--write-validation-report", target])
        err = capsys.readouterr().err
        assert rc == 2, f"Expected exit 2 for unsafe target {target!r}, got {rc}"
        assert "ERROR" in err, f"Expected error message on stderr for {target!r}"

    # (i) Reject --write-validation-report without --validate-only.
    fresh_report = tmp_path / "should_not_exist.json"
    rc_no_flag = predict_mod.main(
        [
            "--profile",
            "smoke",
            "--write-validation-report",
            str(fresh_report),
            "--output",
            str(env["sub_csv"]),
            "--test-path",
            str(env["test_csv"]),
        ]
    )
    err_no_flag = capsys.readouterr().err
    assert rc_no_flag == 2
    assert "--validate-only" in err_no_flag
    assert not fresh_report.exists()

    # Verify zero mutations across all protected targets.
    assert manifest_smoke.read_bytes() == _SENTINEL_MANIFEST_BYTES
    assert manifest_smoke.stat().st_mtime_ns == env["manifest_mtime_ns"]
    assert manifest_full.read_bytes() == full_bytes
    assert other_manifest.read_bytes() == other_bytes
    assert existing_file.read_bytes() == existing_bytes
    assert env["sub_csv"].read_bytes() == sub_bytes
    assert not dangling_target.exists()
    assert not (manifests_dir / "submission_standard.json").exists()
    assert not protected_target.exists()


def test_predict_validate_only_toctou_collision_refuses_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    env = _build_predict_cli_fixture(tmp_path, profile="smoke")
    out_dir = tmp_path / "race_out"
    out_dir.mkdir()
    report_path = out_dir / "val_report.json"
    raced_bytes = b'{"raced": "must-not-clobber"}\n'
    real_validate = pipeline.validate_submission_streaming

    def _validate_with_race(*args: Any, **kwargs: Any) -> dict[str, Any]:
        result = real_validate(*args, **kwargs)
        report_path.write_bytes(raced_bytes)
        return result

    monkeypatch.setattr(predict_mod, "load_config", lambda _p: env["cfg"])
    monkeypatch.setattr(predict_mod, "validate_submission_streaming", _validate_with_race)

    rc = predict_mod.main(
        [
            "--profile",
            "smoke",
            "--validate-only",
            "--write-validation-report",
            str(report_path),
            "--output",
            str(env["sub_csv"]),
            "--test-path",
            str(env["test_csv"]),
            "--chunk-size",
            "4",
        ]
    )
    err = capsys.readouterr().err
    assert rc == 2 and "ERROR" in err
    assert report_path.read_bytes() == raced_bytes
    assert [p.name for p in out_dir.iterdir()] == ["val_report.json"]
    assert env["manifest_path"].read_bytes() == _SENTINEL_MANIFEST_BYTES


def test_predict_profile_flag_remains_required() -> None:
    with pytest.raises(SystemExit) as exc_parse:
        predict_mod.parse_args(["--validate-only"])
    assert exc_parse.value.code == 2

    with pytest.raises(SystemExit) as exc_main:
        predict_mod.main([])
    assert exc_main.value.code == 2
