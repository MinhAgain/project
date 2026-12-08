"""Task B: Mốc B00 và khung chạy ablation làm sạch dị thường.

Chạy từ thư mục gốc project/:
    python -m scripts.task_B --exp B00
    python -m scripts.task_B --exp B01 B02

Lưu kết quả vào:
- results/ablation_B.csv         (đúng 7 cột hợp đồng mục 4)
- results/ablation_B_details.csv (bổ sung điểm từng meter và tỷ lệ dòng bị loại)
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from src.common import BasicFeatures, BasicModel, build_base, load_raw, run_cv
from src.data import prepare_building, prepare_weather

RESULTS_CSV = Path("results/ablation_B.csv")
DETAILS_CSV = Path("results/ablation_B_details.csv")

CSV_COLUMNS = [
    "exp_id",
    "description",
    "rmsle",
    "rmsle_all_rows",
    "delta_vs_base",
    "decision",
    "runtime_min",
]

DETAILS_COLUMNS = [
    "exp_id",
    "description",
    "rmsle",
    "rmsle_all_rows",
    "rmsle_meter0",
    "rmsle_meter1",
    "rmsle_meter2",
    "rmsle_meter3",
    "delta_vs_base",
    "meters_not_worse",
    "removed_pct_all",
    "removed_pct_meter0",
    "removed_pct_meter1",
    "removed_pct_meter2",
    "removed_pct_meter3",
    "decision",
    "runtime_min",
]

# Ngưỡng tối thiểu để coi cải thiện có ý nghĩa theo yêu cầu Task B
MIN_SIGNIFICANT_DELTA = 0.0005


def get_ram_info() -> str:
    """Trả chuỗi RAM trống / tổng RAM trên Windows."""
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


def downcast_for_ram(df: pd.DataFrame, building: pd.DataFrame, weather: pd.DataFrame) -> None:
    """Ép kiểu nguyên gọn (không đổi giá trị) để giảm đỉnh RAM khi nối bảng."""
    df["building_id"] = df["building_id"].astype("int16")
    df["meter"] = df["meter"].astype("int8")
    building["building_id"] = building["building_id"].astype("int16")
    building["site_id"] = building["site_id"].astype("int8")
    building["square_feet"] = building["square_feet"].astype("int32")
    weather["site_id"] = weather["site_id"].astype("int8")


class CleanTracker:
    """Bọc clean_fn để đo tỷ lệ dòng bị loại trung bình qua các fold theo từng meter."""

    def __init__(self, exp_id: str, clean_fn: Callable[[pd.DataFrame], np.ndarray]):
        self.exp_id = exp_id
        self.clean_fn = clean_fn
        self.seen_by_meter: dict[int, int] = {m: 0 for m in range(4)}
        self.removed_by_meter: dict[int, int] = {m: 0 for m in range(4)}
        self.call_count = 0
        self.t0 = time.perf_counter()

    def __call__(self, train_df: pd.DataFrame) -> np.ndarray:
        self.call_count += 1
        t_call = time.perf_counter()
        mask = np.asarray(self.clean_fn(train_df), dtype=bool)
        if mask.shape != (len(train_df),):
            raise ValueError(f"clean_fn trả sai shape: {mask.shape} != ({len(train_df)},)")

        meter_val = int(train_df["meter"].iloc[0]) if len(train_df) > 0 else -1
        n_total = len(train_df)
        n_removed = int((~mask).sum())
        if meter_val in self.seen_by_meter:
            self.seen_by_meter[meter_val] += n_total
            self.removed_by_meter[meter_val] += n_removed

        dt_s = time.perf_counter() - t_call
        elapsed_m = (time.perf_counter() - self.t0) / 60.0
        pct = (100.0 * n_removed / n_total) if n_total > 0 else 0.0
        print(
            f"  [{self.exp_id}] fold {self.call_count:2d}/16 | meter={meter_val} | "
            f"removed={n_removed:,}/{n_total:,} ({pct:.2f}%) | clean={dt_s:.1f}s | elapsed={elapsed_m:.1f}m",
            flush=True,
        )
        return mask

    def summary_pct(self) -> dict[str, float]:
        tot_seen = sum(self.seen_by_meter.values())
        tot_rem = sum(self.removed_by_meter.values())
        out = {
            "removed_pct_all": round(100.0 * tot_rem / tot_seen, 4) if tot_seen > 0 else 0.0
        }
        for m in range(4):
            s = self.seen_by_meter[m]
            r = self.removed_by_meter[m]
            out[f"removed_pct_meter{m}"] = round(100.0 * r / s, 4) if s > 0 else 0.0
        return out


def get_experiment_config(exp_id: str) -> tuple[str, Callable[[pd.DataFrame], np.ndarray] | None]:
    """Trả về (mô tả, clean_fn) cho từng mã thí nghiệm Task B."""
    if exp_id == "B00":
        return "Baseline: Task A prepared data + BasicFeatures + BasicModel (no cleaning)", None

    # Các thí nghiệm B01+ sẽ nạp quy tắc từ src.cleaning (viết ở Bước 3–4)
    from src.cleaning import get_ablation_clean_fn

    return get_ablation_clean_fn(exp_id)


def load_b00_reference(details_path: Path = DETAILS_CSV) -> dict | None:
    """Đọc điểm chuẩn B00 đã chạy thật từ results/ablation_B_details.csv."""
    if not details_path.exists():
        return None
    df = pd.read_csv(details_path)
    b00 = df[df["exp_id"] == "B00"]
    if b00.empty:
        return None
    row = b00.iloc[0]
    return {
        "rmsle": float(row["rmsle"]),
        "rmsle_all_rows": float(row["rmsle_all_rows"]),
        "rmsle_meter0": float(row["rmsle_meter0"]),
        "rmsle_meter1": float(row["rmsle_meter1"]),
        "rmsle_meter2": float(row["rmsle_meter2"]),
        "rmsle_meter3": float(row["rmsle_meter3"]),
    }


def evaluate_decision(exp_id: str, scores: dict, ref: dict | None) -> tuple[float, str, int]:
    """Đánh giá theo mục 4 hợp đồng: nhận nếu rmsle giảm (và >= 0.0005) + đa số meter không xấu đi."""
    if exp_id == "B00":
        return 0.0, "baseline", 4
    if ref is None:
        return float("nan"), "pending_b00", 0

    delta = float(scores["rmsle"] - ref["rmsle"])
    meters_not_worse = sum(
        1
        for m in range(4)
        if scores.get(f"rmsle_meter{m}", np.inf) <= ref.get(f"rmsle_meter{m}", np.inf) + 1e-6
    )
    decision = "accept" if (delta <= -MIN_SIGNIFICANT_DELTA and meters_not_worse >= 3) else "reject"
    return delta, decision, meters_not_worse


def upsert_csv(row: dict, csv_path: Path, columns: list[str]) -> None:
    """Ghi hoặc cập nhật một dòng theo exp_id, giữ đúng thứ tự cột."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists():
        df_old = pd.read_csv(csv_path)
        df_old = df_old[df_old["exp_id"] != row["exp_id"]]
        df_new = pd.concat([df_old, pd.DataFrame([row])], ignore_index=True)
    else:
        df_new = pd.DataFrame([row])
    df_new = df_new[columns].sort_values("exp_id").reset_index(drop=True)
    df_new.to_csv(csv_path, index=False)


def build_prepared_base(smoke_rows: int | None = None) -> pd.DataFrame:
    """Tải train thô và ghép đúng công thức: build_base(df, prepare_building, prepare_weather)."""
    df, building, weather = load_raw("train")
    if smoke_rows is not None:
        step = max(1, len(df) // smoke_rows)
        df = df.iloc[::step].reset_index(drop=True)

    b_prep = prepare_building(building)
    w_prep = prepare_weather(weather, verbose=False)
    downcast_for_ram(df, b_prep, w_prep)

    base = build_base(df, b_prep, w_prep)
    base["primary_use"] = base["primary_use"].astype("category")
    del df, building, weather, b_prep, w_prep
    gc.collect()
    return base


def run_experiment(exp_id: str, smoke_rows: int | None = None) -> dict:
    """Chạy một thí nghiệm Task B với BasicFeatures + BasicModel."""
    desc, raw_clean_fn = get_experiment_config(exp_id)
    t0 = time.perf_counter()
    print(f"\n{'=' * 72}", flush=True)
    print(f"[{exp_id}] {desc}", flush=True)
    print(f"[{exp_id}] Start | {get_ram_info()}", flush=True)

    base = build_prepared_base(smoke_rows=smoke_rows)
    mode_tag = f" (SMOKE {len(base):,} rows, NO CSV WRITE)" if smoke_rows is not None else ""
    print(
        f"[{exp_id}] Built base: shape={base.shape}, "
        f"mem={base.memory_usage(deep=True).sum() / (1024**3):.2f} GB{mode_tag} | {get_ram_info()}",
        flush=True,
    )

    tracker = CleanTracker(exp_id, raw_clean_fn) if raw_clean_fn is not None else None
    scores, _ = run_cv(
        base,
        clean_fn=tracker,
        features=BasicFeatures,
        model=BasicModel,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0
    del base
    gc.collect()

    removed = (
        tracker.summary_pct()
        if tracker is not None
        else {
            "removed_pct_all": 0.0,
            "removed_pct_meter0": 0.0,
            "removed_pct_meter1": 0.0,
            "removed_pct_meter2": 0.0,
            "removed_pct_meter3": 0.0,
        }
    )

    ref = None if exp_id == "B00" else load_b00_reference()
    delta, decision, n_ok = evaluate_decision(exp_id, scores, ref)

    print(f"\n[{exp_id}] CV SCORES:", flush=True)
    for k in ("rmsle", "rmsle_all_rows", "rmsle_meter0", "rmsle_meter1", "rmsle_meter2", "rmsle_meter3"):
        val = scores[k]
        diff_str = f" (delta={val - ref[k]:+.6f})" if (ref is not None and k in ref) else ""
        print(f"  {k}: {val:.6f}{diff_str}", flush=True)
    print(
        f"  removed_pct: all={removed['removed_pct_all']:.2f}% "
        f"(m0={removed['removed_pct_meter0']:.2f}%, m1={removed['removed_pct_meter1']:.2f}%, "
        f"m2={removed['removed_pct_meter2']:.2f}%, m3={removed['removed_pct_meter3']:.2f}%)",
        flush=True,
    )
    delta_str = f"{delta:+.6f}" if np.isfinite(delta) else "NaN"
    print(
        f"  delta_vs_base: {delta_str} | meters_not_worse: {n_ok}/4 | "
        f"decision: {decision} | runtime_min: {elapsed_min:.2f}",
        flush=True,
    )
    print(f"[{exp_id}] End | {get_ram_info()}", flush=True)

    if smoke_rows is None:
        contract_row = {
            "exp_id": exp_id,
            "description": desc,
            "rmsle": round(float(scores["rmsle"]), 6),
            "rmsle_all_rows": round(float(scores["rmsle_all_rows"]), 6),
            "delta_vs_base": round(float(delta), 6) if np.isfinite(delta) else "",
            "decision": decision,
            "runtime_min": round(elapsed_min, 2),
        }
        detail_row = {
            "exp_id": exp_id,
            "description": desc,
            "rmsle": round(float(scores["rmsle"]), 6),
            "rmsle_all_rows": round(float(scores["rmsle_all_rows"]), 6),
            "rmsle_meter0": round(float(scores["rmsle_meter0"]), 6),
            "rmsle_meter1": round(float(scores["rmsle_meter1"]), 6),
            "rmsle_meter2": round(float(scores["rmsle_meter2"]), 6),
            "rmsle_meter3": round(float(scores["rmsle_meter3"]), 6),
            "delta_vs_base": round(float(delta), 6) if np.isfinite(delta) else "",
            "meters_not_worse": n_ok,
            **removed,
            "decision": decision,
            "runtime_min": round(elapsed_min, 2),
        }
        upsert_csv(contract_row, RESULTS_CSV, CSV_COLUMNS)
        upsert_csv(detail_row, DETAILS_CSV, DETAILS_COLUMNS)
        print(f"[{exp_id}] Saved to {RESULTS_CSV} and {DETAILS_CSV}", flush=True)

    return scores


def main():
    parser = argparse.ArgumentParser(description="Task B anomaly cleaning experiments")
    parser.add_argument(
        "--exp",
        nargs="+",
        default=["B00"],
        help="Danh sách mã thí nghiệm cần chạy (vd: --exp B00 hoặc --exp B01 B02)",
    )
    parser.add_argument(
        "--smoke-rows",
        type=int,
        default=None,
        help="Chạy thử nhanh trên N dòng lấy đều (không ghi CSV)",
    )
    args = parser.parse_args()

    for exp_id in args.exp:
        run_experiment(exp_id, smoke_rows=args.smoke_rows)


if __name__ == "__main__":
    main()
