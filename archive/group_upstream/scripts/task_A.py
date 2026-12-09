"""Task A: Mốc A00 và chuỗi thí nghiệm ablation cho dữ liệu, múi giờ, thời tiết.

Chạy từ thư mục gốc project/:
    python -m scripts.task_A --exp A00
    python -m scripts.task_A --exp A01
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import BasicFeatures, BasicModel, build_base, load_raw, run_cv
from src.data import prepare_building, prepare_weather, validate_building, validate_weather

RESULTS_CSV = Path("results/ablation_A.csv")
CSV_COLUMNS = [
    "exp_id",
    "description",
    "rmsle",
    "rmsle_all_rows",
    "delta_vs_base",
    "decision",
    "runtime_min",
]

# Điểm chuẩn A00 đã chạy thật trên toàn bộ 20,216,100 dòng train (Bước 3)
A00_REF_SCORES = {
    "rmsle": 1.011991,
    "rmsle_all_rows": 1.058076,
    "rmsle_meter0": 0.738160,
    "rmsle_meter1": 1.222274,
    "rmsle_meter2": 1.364235,
    "rmsle_meter3": 1.454837,
}


def get_ram_info() -> str:
    """Trả chuỗi mô tả RAM trống / tổng RAM trên Windows (fallback nếu hệ khác)."""
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        m = MEMORYSTATUSEX()
        m.dwLength = ctypes.sizeof(m)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        avail = m.ullAvailPhys / (1024**3)
        total = m.ullTotalPhys / (1024**3)
        return f"Avail RAM: {avail:.2f} / {total:.2f} GB ({m.dwMemoryLoad}% used)"
    except Exception:
        return "RAM info unavailable"


class AFeatures(BasicFeatures):
    """Mở rộng BasicFeatures cho ablation Task A.

    Thêm year_built, floor_count, các cột thời tiết còn lại mà BasicFeatures bỏ qua,
    các cờ *_missing (nếu có) và nhóm *_group (nếu có).
    Không sửa src/common.py hay src/features.py.
    """

    EXTRA_BUILDING_COLS = ["year_built", "floor_count"]
    EXTRA_WEATHER_COLS = [
        "cloud_coverage",
        "precip_depth_1_hr",
        "sea_level_pressure",
        "wind_direction",
        "wind_speed",
    ]

    # Biến theo dõi tiến độ từng fold (chỉ in log, không ảnh hưởng dữ liệu hay mô hình)
    _progress_exp: str = ""
    _progress_t0: float = 0.0
    _progress_count: int = 0

    @classmethod
    def reset_progress(cls, exp_id: str) -> None:
        cls._progress_exp = exp_id
        cls._progress_t0 = time.perf_counter()
        cls._progress_count = 0

    def __init__(self):
        self.categorical_cols = list(BasicFeatures.categorical_cols)
        self._extra_cat_cols: list[str] = []

    def fit(self, df: pd.DataFrame):
        super().fit(df)
        self._extra_cat_cols = sorted(c for c in df.columns if c.endswith("_group"))
        self.categorical_cols = list(BasicFeatures.categorical_cols) + self._extra_cat_cols

        AFeatures._progress_count += 1
        if AFeatures._progress_exp:
            elapsed = (time.perf_counter() - AFeatures._progress_t0) / 60.0
            meter_val = int(df["meter"].iloc[0]) if "meter" in df.columns and len(df) > 0 else -1
            print(
                f"  [{AFeatures._progress_exp}] fit {AFeatures._progress_count:2d}/16 "
                f"(meter={meter_val}, n_tr={len(df):,}, elapsed={elapsed:.1f}m)",
                flush=True,
            )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = super().transform(df)

        # Ép kiểu nguyên gọn để giảm RAM đỉnh mà không đổi giá trị
        X["building_id"] = X["building_id"].astype("int16")
        X["square_feet"] = X["square_feet"].astype("int32")
        X["hour"] = X["hour"].astype("int8")
        X["dayofweek"] = X["dayofweek"].astype("int8")

        for col in self.EXTRA_BUILDING_COLS + self.EXTRA_WEATHER_COLS:
            if col in df.columns:
                X[col] = df[col].astype("float32")

        missing_cols = sorted(c for c in df.columns if c.endswith("_missing"))
        for col in missing_cols:
            X[col] = df[col].astype("int8")

        for col in self._extra_cat_cols:
            if col in df.columns:
                X[col] = df[col].astype("int16")

        return X


# Cấu hình từng thí nghiệm ablation (A01..A06 chỉ đổi đúng 1 thứ so với A00)
EXPERIMENTS: dict[str, dict] = {
    "A00": {
        "description": "Baseline: raw data + AFeatures + BasicModel",
        "weather_kwargs": None,  # dùng weather thô nguyên bản
        "building_kwargs": None,  # dùng building thô nguyên bản
    },
    "A01": {
        "description": "Weather: timezone alignment only (offset = 14 - peak_utc)",
        "weather_kwargs": dict(
            align_tz=True, build_grid=True, interpolate=False, add_missing_flags=False, verbose=False
        ),
        "building_kwargs": None,
    },
    "A02": {
        "description": "Weather: full hourly grid + per-site interpolation only (no tz align)",
        "weather_kwargs": dict(
            align_tz=False, build_grid=True, interpolate=True, add_missing_flags=False, verbose=False
        ),
        "building_kwargs": None,
    },
    "A03": {
        "description": "Weather: add *_missing flags (>=5% missing) only (no tz align, no interp)",
        "weather_kwargs": dict(
            align_tz=False, build_grid=True, interpolate=False, add_missing_flags=True, verbose=False
        ),
        "building_kwargs": None,
    },
    "A04": {
        "description": "Building: year_built/floor_count unknown_group categories only",
        "weather_kwargs": None,
        "building_kwargs": dict(strategy="unknown_group", add_missing_flags=False),
    },
    "A05": {
        "description": "Building: year_built/floor_count KNNImputer only",
        "weather_kwargs": None,
        "building_kwargs": dict(strategy="knn", add_missing_flags=False),
    },
    "A06": {
        "description": "Building: year_built/floor_count IterativeImputer (MICE) only",
        "weather_kwargs": None,
        "building_kwargs": dict(strategy="iterative", add_missing_flags=False),
    },
    "A07": {
        "description": "Combined: timezone align + hourly grid + interpolation (no missing flags)",
        "weather_kwargs": dict(
            align_tz=True, build_grid=True, interpolate=True, add_missing_flags=False, verbose=False
        ),
        "building_kwargs": dict(strategy="keep_nan", add_missing_flags=False),
    },
    "A08": {
        "description": "Combined: timezone align + hourly grid + interpolation + *_missing flags",
        "weather_kwargs": dict(
            align_tz=True, build_grid=True, interpolate=True, add_missing_flags=True, verbose=False
        ),
        "building_kwargs": dict(strategy="keep_nan", add_missing_flags=False),
    },
    "A09": {
        "description": "Final combo: A08 weather + building IterativeImputer (MICE)",
        "weather_kwargs": dict(
            align_tz=True, build_grid=True, interpolate=True, add_missing_flags=True, verbose=False
        ),
        "building_kwargs": dict(strategy="iterative", add_missing_flags=False),
    },
}


def downcast_for_ram(df: pd.DataFrame, building: pd.DataFrame, weather: pd.DataFrame) -> None:
    """Ép kiểu nguyên an toàn (không đổi giá trị) để giảm đỉnh RAM khi nối bảng."""
    df["building_id"] = df["building_id"].astype("int16")
    df["meter"] = df["meter"].astype("int8")
    building["building_id"] = building["building_id"].astype("int16")
    building["site_id"] = building["site_id"].astype("int8")
    building["square_feet"] = building["square_feet"].astype("int32")
    weather["site_id"] = weather["site_id"].astype("int8")


def save_ablation_row(row: dict, csv_path: Path = RESULTS_CSV) -> None:
    """Ghi hoặc cập nhật một dòng exp_id trong results/ablation_A.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        df_res = pd.read_csv(csv_path)
        df_res = df_res[df_res["exp_id"] != row["exp_id"]]
        df_res = pd.concat([df_res, pd.DataFrame([row])], ignore_index=True)
    else:
        df_res = pd.DataFrame([row])
    df_res = df_res[CSV_COLUMNS].sort_values("exp_id").reset_index(drop=True)
    df_res.to_csv(csv_path, index=False)


def save_details_json(exp_id: str, payload: dict, details_path: Path) -> None:
    """Lưu chi tiết điểm từng meter vào file JSON phụ trợ (không làm thay đổi CSV hợp đồng)."""
    details_path.parent.mkdir(parents=True, exist_ok=True)
    if details_path.exists():
        data = json.loads(details_path.read_text(encoding="utf-8"))
    else:
        data = {}
    data[exp_id] = payload
    details_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def decide(exp_id: str, scores: dict, base_scores: dict) -> tuple[float, str, int]:
    """Đánh giá theo quy tắc hợp đồng mục 4: nhận nếu rmsle giảm và đa số meter không xấu đi."""
    if exp_id == "A00":
        return 0.0, "baseline", 4
    delta = scores["rmsle"] - base_scores["rmsle"]
    meters_not_worse = sum(
        1
        for m in range(4)
        if scores.get(f"rmsle_meter{m}", np.inf) <= base_scores.get(f"rmsle_meter{m}", np.inf) + 1e-6
    )
    decision = "accept" if (delta < 0 and meters_not_worse >= 3) else "reject"
    return delta, decision, meters_not_worse


def run_experiment(
    exp_id: str,
    smoke_rows: int | None = None,
    details_path: Path | None = None,
) -> dict:
    """Chạy một thí nghiệm ablation và lưu kết quả vào results/ablation_A.csv."""
    cfg = EXPERIMENTS[exp_id]
    t0 = time.perf_counter()
    print(f"\n{'=' * 72}", flush=True)
    print(f"[{exp_id}] {cfg['description']}", flush=True)
    print(f"[{exp_id}] Start | {get_ram_info()}", flush=True)

    df, building, weather = load_raw("train")
    if smoke_rows is not None:
        step = max(1, len(df) // smoke_rows)
        df = df.iloc[::step].reset_index(drop=True)
        print(f"[{exp_id}] SMOKE MODE: {len(df):,} rows (will NOT save CSV)", flush=True)

    w_raw_ref = weather
    b_raw_ref = building
    if cfg["weather_kwargs"] is not None:
        w_kw = cfg["weather_kwargs"]
        weather = prepare_weather(weather, **w_kw)
        validate_weather(
            weather,
            w_raw_ref,
            expect_full_grid=w_kw.get("build_grid", True),
            expect_interpolated=w_kw.get("interpolate", True),
        )
    if cfg["building_kwargs"] is not None:
        building = prepare_building(building, **cfg["building_kwargs"])
        validate_building(building, b_raw_ref)

    downcast_for_ram(df, building, weather)
    base = build_base(df, building, weather)
    base["primary_use"] = base["primary_use"].astype("category")
    del df, building, weather, w_raw_ref, b_raw_ref
    gc.collect()

    print(
        f"[{exp_id}] Built base: shape={base.shape}, "
        f"mem={base.memory_usage(deep=True).sum() / (1024**3):.2f} GB | {get_ram_info()}",
        flush=True,
    )

    fb_preview = AFeatures().fit(base.iloc[:10])
    X_preview = fb_preview.transform(base.iloc[:10])
    print(f"[{exp_id}] Features ({len(X_preview.columns)}): {list(X_preview.columns)}", flush=True)
    print(f"[{exp_id}] Categorical cols: {fb_preview.categorical_cols}", flush=True)

    AFeatures.reset_progress(exp_id)
    scores, _ = run_cv(base, clean_fn=None, features=AFeatures, model=BasicModel)
    AFeatures.reset_progress("")
    elapsed_min = (time.perf_counter() - t0) / 60.0
    del base
    gc.collect()

    delta, decision, n_ok = decide(exp_id, scores, A00_REF_SCORES)
    print(f"\n[{exp_id}] CV SCORES:", flush=True)
    for k, v in scores.items():
        ref_v = A00_REF_SCORES.get(k)
        diff_str = f" (delta={v - ref_v:+.6f})" if (ref_v is not None and exp_id != "A00") else ""
        print(f"  {k}: {v:.6f}{diff_str}", flush=True)
    print(
        f"  delta_vs_base: {delta:+.6f} | meters_not_worse: {n_ok}/4 | "
        f"decision: {decision} | runtime_min: {elapsed_min:.2f}",
        flush=True,
    )
    print(f"[{exp_id}] End | {get_ram_info()}", flush=True)

    if smoke_rows is None:
        row = {
            "exp_id": exp_id,
            "description": cfg["description"],
            "rmsle": round(scores["rmsle"], 6),
            "rmsle_all_rows": round(scores["rmsle_all_rows"], 6),
            "delta_vs_base": round(delta, 6),
            "decision": decision,
            "runtime_min": round(elapsed_min, 2),
        }
        save_ablation_row(row)
        print(f"[{exp_id}] Saved row to {RESULTS_CSV}", flush=True)
        if details_path is not None:
            save_details_json(
                exp_id,
                {
                    "description": cfg["description"],
                    "scores": {k: round(float(v), 6) for k, v in scores.items()},
                    "delta_vs_base": round(float(delta), 6),
                    "meters_not_worse": n_ok,
                    "decision": decision,
                    "runtime_min": round(elapsed_min, 2),
                    "features": list(X_preview.columns),
                    "categorical_cols": list(fb_preview.categorical_cols),
                },
                details_path,
            )

    return scores


def main():
    parser = argparse.ArgumentParser(description="Task A ablation experiments")
    parser.add_argument(
        "--exp",
        nargs="+",
        default=["A00"],
        choices=sorted(EXPERIMENTS.keys()),
        help="Danh sách mã thí nghiệm cần chạy (vd: --exp A01 A02)",
    )
    parser.add_argument(
        "--smoke-rows", type=int, default=None, help="Chạy thử nhanh với N dòng (không ghi CSV)"
    )
    parser.add_argument(
        "--details-path",
        type=Path,
        default=None,
        help="Đường dẫn JSON lưu thêm điểm chi tiết từng meter",
    )
    args = parser.parse_args()

    for exp_id in args.exp:
        run_experiment(exp_id, smoke_rows=args.smoke_rows, details_path=args.details_path)


if __name__ == "__main__":
    main()
