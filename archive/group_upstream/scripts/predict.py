"""Task D: Huấn luyện mô hình cuối trên toàn bộ 2016 và sinh file submission.csv.

Chạy từ thư mục gốc project/:
    python -m scripts.predict
    python -m scripts.predict --smoke-rows 50000 --output submission_smoke.csv

Tuân thủ mục 5 hợp đồng:
- Tự động nhận các hàm/lớp của Task A, B, C nếu có, không thì dùng mặc định trong common.py.
- Kiểm tra config.METERS đủ cả 4 meter [0, 1, 2, 3]; nếu thiếu thì cảnh báo rõ ràng.
- Train trên toàn bộ 2016 (đã làm sạch bằng clean_fn) theo từng meter (không có X_val,
  nên số cây dùng đúng giá trị mặc định chốt từ best_iteration của CV).
- Dự đoán test.csv theo từng khối (tiết kiệm RAM), np.expm1, cắt âm >= 0, ghi submission.csv
  gồm `row_id,meter_reading`, và tự kiểm tra đủ số dòng, đúng row_id, 0 NaN, 0 giá trị âm.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.common import BasicFeatures, BasicModel, build_base, load_raw


def _load_pipeline_components():
    """Tải các thành phần A, B, C, D với fallback mặc định về common.py theo mục 5."""
    try:
        from src.data import prepare_building, prepare_weather
    except ImportError:
        prepare_building = lambda b: b
        prepare_weather = lambda w: w

    try:
        from src.cleaning import make_clean_mask
    except ImportError:
        make_clean_mask = None

    try:
        from src.features import FeatureBuilder, add_weather_features
    except ImportError:
        add_weather_features = lambda w: w
        FeatureBuilder = BasicFeatures

    try:
        from src.models import EnsembleModel
    except ImportError:
        EnsembleModel = BasicModel

    return prepare_building, prepare_weather, add_weather_features, make_clean_mask, FeatureBuilder, EnsembleModel


def _downcast_frame(df: pd.DataFrame) -> None:
    if "building_id" in df.columns:
        df["building_id"] = df["building_id"].astype("int16")
    if "meter" in df.columns:
        df["meter"] = df["meter"].astype("int8")
    if "site_id" in df.columns:
        df["site_id"] = df["site_id"].astype("int8")
    if "square_feet" in df.columns:
        df["square_feet"] = df["square_feet"].astype("int32")


def run_predict(
    output_path: Path = Path("submission.csv"),
    chunk_size: int = 1_500_000,
    smoke_rows: int | None = None,
) -> dict:
    t0 = time.perf_counter()
    if sorted(C.METERS) != [0, 1, 2, 3]:
        print(
            f"[WARNING] config.METERS={C.METERS} không đủ 4 meter [0,1,2,3] -> KHÔNG NỘP KAGGLE ĐƯỢC!",
            flush=True,
        )

    (
        prepare_building,
        prepare_weather,
        add_weather_features,
        clean_fn,
        feature_cls,
        model_cls,
    ) = _load_pipeline_components()

    print("[predict] Loading raw train, building, weather...", flush=True)
    df_tr, bldg_raw, w_raw = load_raw("train")
    if smoke_rows is not None:
        step = max(1, len(df_tr) // smoke_rows)
        df_tr = df_tr.iloc[::step].reset_index(drop=True)
        print(f"[predict] SMOKE MODE: train={len(df_tr):,} rows", flush=True)

    b_prep = prepare_building(bldg_raw)
    w_prep = prepare_weather(w_raw, verbose=False)
    w_feat = add_weather_features(w_prep)
    del bldg_raw, w_raw, w_prep
    gc.collect()

    _downcast_frame(df_tr)
    _downcast_frame(b_prep)
    _downcast_frame(w_feat)

    # Huấn luyện riêng từng meter trên toàn bộ 2016 đã làm sạch (tiết kiệm RAM)
    fitted_builders: dict[int, object] = {}
    fitted_models: dict[int, object] = {}

    for meter in sorted(C.METERS):
        tm = time.perf_counter()
        sub_tr = df_tr[df_tr["meter"] == meter].reset_index(drop=True)
        base_m = build_base(sub_tr, b_prep, w_feat)
        base_m["primary_use"] = base_m["primary_use"].astype("category")
        del sub_tr

        n_before = len(base_m)
        if clean_fn is not None:
            keep = clean_fn(base_m)
            base_m = base_m.loc[keep].reset_index(drop=True)
        n_after = len(base_m)
        rem_pct = 100.0 * (1.0 - n_after / max(n_before, 1))

        y_log = np.log1p(base_m["meter_reading"].to_numpy(dtype=np.float64))
        fb = feature_cls().fit(base_m)
        X_tr = fb.transform(base_m)
        del base_m
        gc.collect()

        # Train cuối KHÔNG có X_val -> dùng đúng số cây mặc định chốt từ CV
        m = model_cls().fit(X_tr, y_log, fb.categorical_cols, X_val=None, y_val=None)
        del X_tr, y_log
        gc.collect()

        fitted_builders[meter] = fb
        fitted_models[meter] = m
        print(
            f"[predict] Trained meter {meter}: {n_after:,}/{n_before:,} rows "
            f"(removed {rem_pct:.2f}%) in {(time.perf_counter() - tm) / 60.0:.2f}m",
            flush=True,
        )

    del df_tr
    gc.collect()

    # Dự đoán test.csv theo từng khối và ghi trực tiếp ra submission.csv
    test_path = C.DATA_DIR / "test.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    total_written = 0
    total_nan = 0
    total_neg = 0
    total_zero = 0
    total_sum = 0.0
    min_pred = float("inf")
    max_pred = float("-inf")
    per_meter_stats: dict[int, dict] = {
        m: {"count": 0, "sum": 0.0, "zero_count": 0, "min": float("inf"), "max": float("-inf")}
        for m in sorted(fitted_models.keys())
    }
    expected_next_row_id = 0
    row_id_contiguous = True

    reader = pd.read_csv(
        test_path,
        chunksize=chunk_size,
        nrows=smoke_rows,
        parse_dates=["timestamp"],
    )

    t_pred = time.perf_counter()
    for chunk_idx, chunk in enumerate(reader, start=1):
        row_ids = chunk["row_id"].to_numpy(dtype=np.int64)
        if row_ids[0] != expected_next_row_id or row_ids[-1] != expected_next_row_id + len(row_ids) - 1:
            row_id_contiguous = False
        expected_next_row_id += len(row_ids)

        _downcast_frame(chunk)
        base_te = build_base(chunk, b_prep, w_feat)
        base_te["primary_use"] = base_te["primary_use"].astype("category")

        preds = np.full(len(base_te), np.nan, dtype=np.float64)
        meters_arr = base_te["meter"].to_numpy()
        for meter in sorted(fitted_models.keys()):
            sel = np.flatnonzero(meters_arr == meter)
            if len(sel) == 0:
                continue
            X_te_m = fitted_builders[meter].transform(base_te.iloc[sel])
            pred_log = fitted_models[meter].predict(X_te_m)
            # Cắt log1p về >= 0 và giới hạn tránh overflow khi expm1 (log1p(1e9) ≈ 20.7)
            pred_log = np.clip(pred_log, 0.0, 20.0)
            p_m = np.clip(np.expm1(pred_log), 0.0, None)
            preds[sel] = p_m
            st = per_meter_stats[meter]
            st["count"] += int(len(p_m))
            st["sum"] += float(np.sum(p_m))
            st["zero_count"] += int(np.sum(p_m == 0.0))
            st["min"] = min(st["min"], float(np.min(p_m)))
            st["max"] = max(st["max"], float(np.max(p_m)))
            del X_te_m

        total_nan += int(np.isnan(preds).sum())
        total_neg += int((preds < 0).sum())
        total_zero += int((preds == 0.0).sum())
        total_sum += float(np.nansum(preds))
        if len(preds) > 0:
            min_pred = min(min_pred, float(np.nanmin(preds)))
            max_pred = max(max_pred, float(np.nanmax(preds)))

        out_chunk = pd.DataFrame({"row_id": row_ids, "meter_reading": np.round(preds, 4)})
        out_chunk.to_csv(output_path, mode="a", header=(chunk_idx == 1), index=False)
        total_written += len(out_chunk)
        del chunk, base_te, out_chunk, preds

        if chunk_idx % 5 == 0 or smoke_rows is not None:
            print(
                f"[predict] Chunk {chunk_idx}: wrote {total_written:,} rows "
                f"({(time.perf_counter() - t_pred) / 60.0:.2f}m)",
                flush=True,
            )

    # Kiểm tra lại số dòng test.csv khi chạy full
    expected_test_rows = smoke_rows
    if smoke_rows is None:
        with open(test_path, "rb") as f:
            expected_test_rows = sum(buf.count(b"\n") for buf in iter(lambda: f.read(1 << 22), b"")) - 1

    assert total_written == expected_test_rows, (
        f"Sai số dòng submission: {total_written:,} != {expected_test_rows:,}"
    )
    assert row_id_contiguous, "row_id không liên tục khớp test.csv!"
    assert total_nan == 0, f"Phát hiện {total_nan} giá trị NaN trong submission!"
    assert total_neg == 0, f"Phát hiện {total_neg} giá trị âm trong submission!"

    total_min = (time.perf_counter() - t0) / 60.0
    per_meter_out = {}
    for m, st in per_meter_stats.items():
        cnt = max(st["count"], 1)
        per_meter_out[f"meter{m}"] = {
            "count": st["count"],
            "mean": round(st["sum"] / cnt, 4),
            "zero_pct": round(100.0 * st["zero_count"] / cnt, 3),
            "min": round(st["min"], 4) if st["count"] > 0 else None,
            "max": round(st["max"], 4) if st["count"] > 0 else None,
        }

    summary = {
        "output_path": str(output_path),
        "rows_written": int(total_written),
        "expected_test_rows": int(expected_test_rows),
        "row_id_exact_match": bool(row_id_contiguous),
        "nan_count": int(total_nan),
        "neg_count": int(total_neg),
        "zero_pct": round(100.0 * total_zero / max(total_written, 1), 3),
        "mean_pred": round(total_sum / max(total_written, 1), 4),
        "min_pred": round(min_pred, 4),
        "max_pred": round(max_pred, 4),
        "per_meter": per_meter_out,
        "file_size_mb": round(output_path.stat().st_size / (1024**2), 2),
        "runtime_min": round(total_min, 2),
    }
    if smoke_rows is None:
        summary_path = Path("results/predict_summary.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[predict] VERIFIED OK: {summary}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Train final 2016 models and generate submission.csv")
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--chunk-size", type=int, default=1_500_000)
    parser.add_argument("--smoke-rows", type=int, default=None)
    args = parser.parse_args()
    run_predict(output_path=args.output, chunk_size=args.chunk_size, smoke_rows=args.smoke_rows)


if __name__ == "__main__":
    main()
