"""Task C: Chạy chuỗi ablation đặc trưng (có checkpoint tự động bỏ qua phần đã xong).

Chạy từ thư mục gốc project/:
    python -m scripts.task_C --exp C00 C01 C02 C03a C03b C04 C05 C07 C08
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

from src.cleaning import make_clean_mask
from src.common import BasicFeatures, BasicModel, build_base, load_raw, run_cv
from src.data import prepare_building, prepare_weather
from src.features import add_weather_features, get_ablation_config

RESULTS_CSV = Path("results/ablation_C.csv")
DETAILS_JSON = Path("results/details_C.json")

CSV_COLUMNS = [
    "exp_id",
    "description",
    "rmsle",
    "rmsle_all_rows",
    "delta_vs_base",
    "decision",
    "runtime_min",
]
MIN_SIGNIFICANT_DELTA = 0.0005


def get_ram_info() -> str:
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
        return f"Avail RAM: {m.ullAvailPhys / 1024**3:.2f}/{m.ullTotalPhys / 1024**3:.2f} GB ({m.dwMemoryLoad}%)"
    except Exception:
        return "RAM N/A"


def downcast_for_ram(df: pd.DataFrame, building: pd.DataFrame, weather: pd.DataFrame) -> None:
    df["building_id"] = df["building_id"].astype("int16")
    df["meter"] = df["meter"].astype("int8")
    building["building_id"] = building["building_id"].astype("int16")
    building["site_id"] = building["site_id"].astype("int8")
    building["square_feet"] = building["square_feet"].astype("int32")
    weather["site_id"] = weather["site_id"].astype("int8")


def load_details() -> dict:
    if DETAILS_JSON.exists():
        return json.loads(DETAILS_JSON.read_text(encoding="utf-8"))
    return {}


def save_details(exp_id: str, payload: dict) -> None:
    DETAILS_JSON.parent.mkdir(parents=True, exist_ok=True)
    data = load_details()
    data[exp_id] = payload
    ordered = {k: data[k] for k in sorted(data.keys())}
    DETAILS_JSON.write_text(json.dumps(ordered, indent=2, ensure_ascii=False), encoding="utf-8")


def upsert_csv(row: dict) -> None:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    if RESULTS_CSV.exists():
        df_old = pd.read_csv(RESULTS_CSV)
        df_old = df_old[df_old["exp_id"] != row["exp_id"]]
        df_new = pd.concat([df_old, pd.DataFrame([row])], ignore_index=True)
    else:
        df_new = pd.DataFrame([row])
    df_new = df_new[CSV_COLUMNS].sort_values("exp_id").reset_index(drop=True)
    df_new.to_csv(RESULTS_CSV, index=False)


def evaluate_against(scores: dict, ref_scores: dict | None) -> tuple[float, int, str]:
    if ref_scores is None:
        return float("nan"), 0, "pending_ref"
    delta = float(scores["rmsle"] - ref_scores["rmsle"])
    meters_not_worse = sum(
        1
        for m in range(4)
        if scores.get(f"rmsle_meter{m}", np.inf) <= ref_scores.get(f"rmsle_meter{m}", np.inf) + 1e-6
    )
    decision = "accept" if (delta <= -MIN_SIGNIFICANT_DELTA and meters_not_worse >= 3) else "reject"
    return delta, meters_not_worse, decision


def get_exp_cfg(exp_id: str) -> dict:
    if exp_id == "C00":
        return {
            "description": "Baseline: BasicFeatures + BasicModel + make_clean_mask (no extra weather)",
            "use_add_weather": False,
            "weather_kwargs": {},
            "feature_cls": BasicFeatures,
            "compare_against": "C00",
        }
    return get_ablation_config(exp_id)


def run_experiment(exp_id: str, *, force: bool = False, smoke_rows: int | None = None) -> dict:
    # Checkpoint: bỏ qua nếu đã chạy thật xong trước đó
    if smoke_rows is None and not force:
        existing = load_details()
        if exp_id in existing and RESULTS_CSV.exists():
            df_c = pd.read_csv(RESULTS_CSV)
            if exp_id in set(df_c["exp_id"]):
                print(
                    f"[{exp_id}] CHECKPOINT HIT -> skip (rmsle={existing[exp_id]['scores']['rmsle']:.6f})",
                    flush=True,
                )
                return existing[exp_id]["scores"]

    cfg = get_exp_cfg(exp_id)
    t0 = time.perf_counter()
    print(f"\n{'=' * 72}", flush=True)
    print(f"[{exp_id}] {cfg['description']}", flush=True)
    print(f"[{exp_id}] Start | {get_ram_info()}", flush=True)

    df, building, weather = load_raw("train")
    if smoke_rows is not None:
        step = max(1, len(df) // smoke_rows)
        df = df.iloc[::step].reset_index(drop=True)

    b_prep = prepare_building(building)
    w_prep = prepare_weather(weather, verbose=False)
    w_feat = add_weather_features(w_prep, **cfg["weather_kwargs"]) if cfg["use_add_weather"] else w_prep
    del building, weather, w_prep
    gc.collect()

    downcast_for_ram(df, b_prep, w_feat)
    base = build_base(df, b_prep, w_feat)
    base["primary_use"] = base["primary_use"].astype("category")
    del df, b_prep, w_feat
    gc.collect()

    print(
        f"[{exp_id}] base={base.shape} ({base.memory_usage(deep=True).sum() / 1024**3:.2f} GB) | {get_ram_info()}",
        flush=True,
    )

    feature_cls = cfg["feature_cls"]
    fb_prev = feature_cls().fit(base.iloc[:200])
    X_prev = fb_prev.transform(base.iloc[:10])
    feat_cols = list(X_prev.columns)
    cat_cols = list(fb_prev.categorical_cols)
    print(f"[{exp_id}] n_features={len(feat_cols)} | cats={cat_cols}", flush=True)

    scores, _ = run_cv(
        base,
        clean_fn=make_clean_mask,
        features=feature_cls,
        model=BasicModel,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0
    del base
    gc.collect()

    details_all = load_details()
    c00_scores = details_all.get("C00", {}).get("scores")
    c01_scores = details_all.get("C01", {}).get("scores")

    if exp_id == "C00":
        delta_c00 = 0.0
        delta_cmp = 0.0
        n_ok = 4
        decision = "baseline"
    else:
        delta_c00 = float(scores["rmsle"] - c00_scores["rmsle"]) if c00_scores else float("nan")
        cmp_key = cfg.get("compare_against", "C01")
        ref_scores = c00_scores if cmp_key == "C00" else c01_scores
        delta_cmp, n_ok, decision = evaluate_against(scores, ref_scores)

    print(
        f"[{exp_id}] DONE in {elapsed_min:.2f}m | rmsle={scores['rmsle']:.6f} "
        f"(vs C00: {delta_c00:+.6f}, vs {cfg.get('compare_against', 'C00')}: {delta_cmp:+.6f}) | "
        f"m0={scores['rmsle_meter0']:.5f} m1={scores['rmsle_meter1']:.5f} "
        f"m2={scores['rmsle_meter2']:.5f} m3={scores['rmsle_meter3']:.5f} | "
        f"ok={n_ok}/4 -> {decision}",
        flush=True,
    )

    if smoke_rows is None:
        upsert_csv(
            {
                "exp_id": exp_id,
                "description": cfg["description"],
                "rmsle": round(float(scores["rmsle"]), 6),
                "rmsle_all_rows": round(float(scores["rmsle_all_rows"]), 6),
                "delta_vs_base": round(delta_c00, 6) if np.isfinite(delta_c00) else "",
                "decision": decision,
                "runtime_min": round(elapsed_min, 2),
            }
        )
        save_details(
            exp_id,
            {
                "description": cfg["description"],
                "compare_against": cfg.get("compare_against", "C00"),
                "scores": {k: round(float(v), 6) for k, v in scores.items()},
                "delta_vs_c00": round(delta_c00, 6) if np.isfinite(delta_c00) else None,
                "delta_vs_compare": round(delta_cmp, 6) if np.isfinite(delta_cmp) else None,
                "meters_not_worse": int(n_ok),
                "decision": decision,
                "runtime_min": round(elapsed_min, 2),
                "n_features": len(feat_cols),
                "features": feat_cols,
                "categorical_cols": cat_cols,
            },
        )
    return scores


def verify_and_package() -> None:
    """Kiểm tra toàn vẹn tiêu chí bàn giao Task C và nén task_C.zip."""
    import hashlib
    import re
    import zipfile

    contract = Path("PROJECT_CONTRACT.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", contract, flags=re.S)
    assert Path("src/config.py").read_text(encoding="utf-8") == blocks[0], "config.py modified!"
    assert Path("src/common.py").read_text(encoding="utf-8") == blocks[1], "common.py modified!"
    if Path("task_A.zip").exists():
        with zipfile.ZipFile("task_A.zip") as za:
            assert (
                hashlib.sha256(Path("src/data.py").read_bytes()).hexdigest()
                == hashlib.sha256(za.read("src/data.py")).hexdigest()
            ), "data.py modified!"
    if Path("task_B.zip").exists():
        with zipfile.ZipFile("task_B.zip") as zb:
            assert (
                hashlib.sha256(Path("src/cleaning.py").read_bytes()).hexdigest()
                == hashlib.sha256(zb.read("src/cleaning.py")).hexdigest()
            ), "cleaning.py modified!"

    df = pd.read_csv(RESULTS_CSV)
    assert list(df.columns) == CSV_COLUMNS, f"Bad CSV columns: {list(df.columns)}"
    rep = Path("reports/task_C.md").read_text(encoding="utf-8")
    for _, r in df.iterrows():
        assert r["exp_id"] in rep, f"Missing {r['exp_id']} in report"
        assert f"{r['rmsle']:.6f}" in rep, f"Missing rmsle for {r['exp_id']}"
        assert f"{r['rmsle_all_rows']:.6f}" in rep, f"Missing rmsle_all_rows for {r['exp_id']}"

    # Kiểm tra mặc định 1-arg add_weather_features & 0-arg FeatureBuilder == C06b trên cả train & test
    from src.features import FeatureBuilder

    bldg = prepare_building(pd.read_csv("data/raw/building_metadata.csv"))
    w = prepare_weather(
        pd.concat(
            [pd.read_csv(f"data/raw/weather_{s}.csv", parse_dates=["timestamp"]) for s in ("train", "test")],
            ignore_index=True,
        ),
        verbose=False,
    )
    w_def = add_weather_features(w)
    cfg = get_ablation_config("C06b")
    w_c6b = add_weather_features(w, **cfg["weather_kwargs"])
    pd.testing.assert_frame_equal(w_def, w_c6b)

    tr_s = pd.read_csv("data/raw/train.csv", nrows=2000, parse_dates=["timestamp"])
    te_s = pd.read_csv("data/raw/test.csv", nrows=2000, parse_dates=["timestamp"])
    base_tr = build_base(tr_s, bldg, w_def)
    base_te = build_base(te_s, bldg, w_def)
    fb_def = FeatureBuilder().fit(base_tr)
    fb_c6b = cfg["feature_cls"]().fit(base_tr)
    X_tr1, X_tr2 = fb_def.transform(base_tr), fb_c6b.transform(base_tr)
    X_te1 = fb_def.transform(base_te)
    pd.testing.assert_frame_equal(X_tr1, X_tr2)
    assert list(X_tr1.columns) == list(X_te1.columns) and len(X_tr1.columns) == 44
    for col in X_te1.columns:
        assert X_te1[col].dtype == np.float32 or np.issubdtype(X_te1[col].dtype, np.integer)
    for c in fb_def.categorical_cols:
        assert not X_te1[c].isna().any() and (X_te1[c] >= 0).all()

    deliverables = [
        Path("src/features.py"),
        Path("scripts/task_C.py"),
        Path("results/ablation_C.csv"),
        Path("results/details_C.json"),
        Path("reports/task_C.md"),
        Path("reports/figures/C_ablation_results.png"),
        Path("reports/figures/C_feature_insights.png"),
    ]
    zip_path = Path("task_C.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in deliverables:
            assert p.exists(), f"Missing {p}"
            zf.write(p, arcname=p.as_posix())
    with zipfile.ZipFile(zip_path) as zf:
        assert zf.testzip() is None
        print(
            f"[TASK C PACKAGE OK] {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB, "
            f"{len(zf.namelist())} files): {zf.namelist()}"
        )


def main():
    parser = argparse.ArgumentParser(description="Task C feature engineering ablation")
    parser.add_argument("--exp", nargs="+", default=[])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke-rows", type=int, default=None)
    parser.add_argument("--package", action="store_true")
    args = parser.parse_args()

    for eid in args.exp:
        run_experiment(eid, force=args.force, smoke_rows=args.smoke_rows)
    if args.package:
        verify_and_package()


if __name__ == "__main__":
    main()
