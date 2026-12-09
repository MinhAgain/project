"""Task D: Chạy baseline (D00–D03), Optuna tuning (mẫu con có giới hạn thời gian),
xác nhận full CV (D04–D05), và tối ưu trọng số Ensemble trên OOF (D06).

Mọi thí nghiệm đều có checkpoint (results/details_D.json + results/oof/<exp_id>.npy):
chạy lại sẽ tự động bỏ qua các bước đã hoàn thành.

Chạy từ thư mục gốc project/:
    python -m scripts.task_D --exp D00 D01 D02 D03
    python -m scripts.task_D --tune lgbm --timeout 900 --n-trials 20
    python -m scripts.task_D --tune catboost --timeout 900 --n-trials 15
    python -m scripts.task_D --exp D04 D05 D06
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
from scipy.optimize import minimize

from src import config as C
from src.cleaning import make_clean_mask
from src.common import BasicModel, build_base, eval_mask, load_raw, rmsle_from_log, run_cv
from src.data import prepare_building, prepare_weather
from src.features import FeatureBuilder, add_weather_features
from src.models import (
    CatBoostModel,
    DEFAULT_CATBOOST_PARAMS,
    DEFAULT_LGBM_PARAMS,
    DEFAULT_RIDGE_PARAMS,
    LGBMModel,
    RidgeModel,
)

RESULTS_CSV = Path("results/ablation_D.csv")
DETAILS_JSON = Path("results/details_D.json")
OOF_DIR = Path("results/oof")
OPTUNA_LGBM_JSON = Path("results/optuna_lgbm.json")
OPTUNA_CAT_JSON = Path("results/optuna_catboost.json")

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


def build_shared_base(subsample_step: int | None = None) -> pd.DataFrame:
    """Dựng bảng base dùng chung với pipeline A + B + C đã chốt (ép kiểu gọn tiết kiệm RAM)."""
    df, building, weather = load_raw("train")
    if subsample_step is not None and subsample_step > 1:
        df = df.iloc[::subsample_step].reset_index(drop=True)

    b_prep = prepare_building(building)
    w_prep = prepare_weather(weather, verbose=False)
    w_feat = add_weather_features(w_prep)
    del building, weather, w_prep
    gc.collect()

    df["building_id"] = df["building_id"].astype("int16")
    df["meter"] = df["meter"].astype("int8")
    b_prep["building_id"] = b_prep["building_id"].astype("int16")
    b_prep["site_id"] = b_prep["site_id"].astype("int8")
    b_prep["square_feet"] = b_prep["square_feet"].astype("int32")
    w_feat["site_id"] = w_feat["site_id"].astype("int8")

    base = build_base(df, b_prep, w_feat)
    base["primary_use"] = base["primary_use"].astype("category")
    del df, b_prep, w_feat
    gc.collect()
    return base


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


def evaluate_against_d00(exp_id: str, scores: dict) -> tuple[float, int, str]:
    if exp_id == "D00":
        return 0.0, 4, "baseline"
    d00 = load_details().get("D00", {}).get("scores")
    if d00 is None:
        return float("nan"), 0, "pending_d00"
    delta = float(scores["rmsle"] - d00["rmsle"])
    n_ok = sum(
        1
        for m in range(4)
        if scores.get(f"rmsle_meter{m}", np.inf) <= d00.get(f"rmsle_meter{m}", np.inf) + 1e-6
    )
    decision = "accept" if (delta <= -MIN_SIGNIFICANT_DELTA and n_ok >= 3) else "reject"
    return delta, n_ok, decision


def _make_model_factory(exp_id: str):
    if exp_id == "D00":
        return "Baseline: FeatureBuilder + BasicModel + make_clean_mask", BasicModel, {}
    if exp_id == "D01":
        return "RidgeModel (sparse OneHot + median impute + StandardScaler)", RidgeModel, DEFAULT_RIDGE_PARAMS
    if exp_id == "D02":
        return "LGBMModel (default params + early stopping 80)", LGBMModel, DEFAULT_LGBM_PARAMS
    if exp_id == "D03":
        return "CatBoostModel (default params, GPU + early stopping 80)", CatBoostModel, DEFAULT_CATBOOST_PARAMS
    if exp_id == "D04":
        assert OPTUNA_LGBM_JSON.exists(), "Chưa có kết quả tune LightGBM (results/optuna_lgbm.json)!"
        tuned = json.loads(OPTUNA_LGBM_JSON.read_text(encoding="utf-8"))["best_params"]
        full_params = {**DEFAULT_LGBM_PARAMS, **tuned, "n_estimators": 1600}

        def factory():
            return LGBMModel(early_stopping_rounds=80, **full_params)

        return "LGBMModel (Optuna-tuned params + early stopping 80, full CV)", factory, full_params
    if exp_id == "D05":
        assert OPTUNA_CAT_JSON.exists(), "Chưa có kết quả tune CatBoost (results/optuna_catboost.json)!"
        tuned = json.loads(OPTUNA_CAT_JSON.read_text(encoding="utf-8"))["best_params"]
        full_params = {**DEFAULT_CATBOOST_PARAMS, **tuned, "iterations": 1600}

        def factory():
            return CatBoostModel(early_stopping_rounds=80, **full_params)

        return "CatBoostModel (Optuna-tuned params, GPU + early stopping 80, full CV)", factory, full_params
    raise ValueError(f"exp_id={exp_id!r} không hợp lệ cho run_model_exp")


def run_model_exp(exp_id: str, *, force: bool = False) -> dict:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    oof_path = OOF_DIR / f"{exp_id}.npy"

    if not force:
        existing = load_details()
        if exp_id in existing and oof_path.exists() and RESULTS_CSV.exists():
            df_c = pd.read_csv(RESULTS_CSV)
            if exp_id in set(df_c["exp_id"]):
                print(
                    f"[{exp_id}] CHECKPOINT HIT -> skip (rmsle={existing[exp_id]['scores']['rmsle']:.6f})",
                    flush=True,
                )
                return existing[exp_id]["scores"]

    desc, model_factory, used_params = _make_model_factory(exp_id)
    t0 = time.perf_counter()
    print(f"\n{'=' * 72}", flush=True)
    print(f"[{exp_id}] {desc}", flush=True)
    print(f"[{exp_id}] Start | {get_ram_info()}", flush=True)

    base = build_shared_base()
    print(f"[{exp_id}] base={base.shape} | {get_ram_info()}", flush=True)

    LGBMModel.last_best_iterations = []
    CatBoostModel.last_best_iterations = []

    scores, oof = run_cv(
        base,
        clean_fn=make_clean_mask,
        features=FeatureBuilder,
        model=model_factory,
    )
    elapsed_min = (time.perf_counter() - t0) / 60.0

    np.save(oof_path, oof.astype(np.float32))
    del base, oof
    gc.collect()

    best_iters: list[int] = []
    if exp_id in ("D02", "D04"):
        best_iters = list(LGBMModel.last_best_iterations)
    elif exp_id in ("D03", "D05"):
        best_iters = list(CatBoostModel.last_best_iterations)

    delta, n_ok, decision = evaluate_against_d00(exp_id, scores)
    print(
        f"[{exp_id}] DONE in {elapsed_min:.2f}m | rmsle={scores['rmsle']:.6f} "
        f"(vs D00: {delta:+.6f}) | m0={scores['rmsle_meter0']:.5f} m1={scores['rmsle_meter1']:.5f} "
        f"m2={scores['rmsle_meter2']:.5f} m3={scores['rmsle_meter3']:.5f} | ok={n_ok}/4 -> {decision}",
        flush=True,
    )
    if best_iters:
        print(
            f"[{exp_id}] best_iterations ({len(best_iters)} folds): median={int(np.median(best_iters))}, "
            f"mean={np.mean(best_iters):.1f}, min={min(best_iters)}, max={max(best_iters)}",
            flush=True,
        )

    upsert_csv(
        {
            "exp_id": exp_id,
            "description": desc,
            "rmsle": round(float(scores["rmsle"]), 6),
            "rmsle_all_rows": round(float(scores["rmsle_all_rows"]), 6),
            "delta_vs_base": round(delta, 6) if np.isfinite(delta) else "",
            "decision": decision,
            "runtime_min": round(elapsed_min, 2),
        }
    )
    save_details(
        exp_id,
        {
            "description": desc,
            "scores": {k: round(float(v), 6) for k, v in scores.items()},
            "delta_vs_d00": round(delta, 6) if np.isfinite(delta) else None,
            "meters_not_worse": int(n_ok),
            "decision": decision,
            "runtime_min": round(elapsed_min, 2),
            "oof_path": str(oof_path.as_posix()),
            "best_iterations": best_iters,
            "best_iter_median": int(np.median(best_iters)) if best_iters else None,
            "params": used_params,
        },
    )
    return scores


def run_optuna_tune(
    model_kind: str,
    *,
    timeout_sec: int = 900,
    n_trials: int = 18,
    subsample_step: int = 10,
    force: bool = False,
) -> dict:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out_json = OPTUNA_LGBM_JSON if model_kind == "lgbm" else OPTUNA_CAT_JSON
    if not force and out_json.exists():
        saved = json.loads(out_json.read_text(encoding="utf-8"))
        print(f"[tune {model_kind}] CHECKPOINT HIT -> skip (best={saved['best_rmsle']:.6f})", flush=True)
        return saved

    t0 = time.perf_counter()
    print(
        f"\n[tune {model_kind}] Start Optuna on 1/{subsample_step} strided subsample "
        f"(timeout={timeout_sec}s, max_trials={n_trials}) | {get_ram_info()}",
        flush=True,
    )
    base_sub = build_shared_base(subsample_step=subsample_step)
    print(f"[tune {model_kind}] base_sub={base_sub.shape}", flush=True)

    trials_log: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        tt = time.perf_counter()
        if model_kind == "lgbm":
            params = {
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.10, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 63, 255),
                "min_child_samples": trial.suggest_int("min_child_samples", 20, 150),
                "subsample": trial.suggest_float("subsample", 0.65, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            }
            factory = lambda: LGBMModel(early_stopping_rounds=50, n_estimators=900, **params)
        else:
            params = {
                "learning_rate": trial.suggest_float("learning_rate", 0.06, 0.20, log=True),
                "depth": trial.suggest_int("depth", 7, 9),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 20.0, log=True),
                "random_strength": trial.suggest_float("random_strength", 0.2, 3.0),
                "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 1.5),
            }
            factory = lambda: CatBoostModel(early_stopping_rounds=50, iterations=1200, **params)

        scores, _ = run_cv(
            base_sub,
            clean_fn=make_clean_mask,
            features=FeatureBuilder,
            model=factory,
        )
        gc.collect()
        dur_s = time.perf_counter() - tt
        rec = {
            "trial": trial.number,
            "rmsle": round(float(scores["rmsle"]), 6),
            "duration_s": round(dur_s, 1),
            "params": params,
        }
        trials_log.append(rec)
        print(
            f"  [tune {model_kind}] trial {trial.number:2d}: rmsle={scores['rmsle']:.6f} ({dur_s:.1f}s)",
            flush=True,
        )
        return float(scores["rmsle"])

    sampler = optuna.samplers.TPESampler(seed=C.SEED)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, timeout=timeout_sec, gc_after_trial=True)

    del base_sub
    gc.collect()

    elapsed_min = (time.perf_counter() - t0) / 60.0
    result = {
        "model_kind": model_kind,
        "subsample_step": subsample_step,
        "n_completed_trials": len(study.trials),
        "best_rmsle": round(float(study.best_value), 6),
        "best_params": study.best_params,
        "runtime_min": round(elapsed_min, 2),
        "trials": trials_log,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[tune {model_kind}] DONE in {elapsed_min:.2f}m | {len(study.trials)} trials | "
        f"best_sub_rmsle={study.best_value:.6f} | best_params={study.best_params}",
        flush=True,
    )
    return result


def run_ensemble_oof(*, force: bool = False) -> dict:
    """Tìm trọng số tối ưu (1 bộ trọng số chung cho 4 meter) trên các mảng OOF đã lưu."""
    oof_out = OOF_DIR / "D06.npy"
    if not force:
        existing = load_details()
        if "D06" in existing and oof_out.exists() and RESULTS_CSV.exists():
            print(f"[D06] CHECKPOINT HIT -> skip (rmsle={existing['D06']['scores']['rmsle']:.6f})", flush=True)
            return existing["D06"]["scores"]

    t0 = time.perf_counter()
    details = load_details()

    # Chọn bản tốt nhất của mỗi họ mô hình: LightGBM (D04 vs D02), CatBoost (D05 vs D03), Ridge (D01)
    def pick_best(candidates: list[str]) -> str:
        avail = [c for c in candidates if c in details and (OOF_DIR / f"{c}.npy").exists()]
        assert avail, f"Không tìm thấy OOF cho {candidates}!"
        return min(avail, key=lambda c: details[c]["scores"]["rmsle"])

    best_lgb_id = pick_best(["D04", "D02"])
    best_cb_id = pick_best(["D05", "D03"])
    best_rdg_id = pick_best(["D01"])

    print(
        f"\n[D06] Optimizing ensemble weights over ({best_lgb_id}, {best_cb_id}, {best_rdg_id})...",
        flush=True,
    )
    p_lgb = np.load(OOF_DIR / f"{best_lgb_id}.npy").astype(np.float64)
    p_cb = np.load(OOF_DIR / f"{best_cb_id}.npy").astype(np.float64)
    p_rdg = np.load(OOF_DIR / f"{best_rdg_id}.npy").astype(np.float64)

    # Tải y, meter, eval_mask (chỉ cần đọc nhẹ train + building)
    df_tr = pd.read_csv(C.DATA_DIR / "train.csv", usecols=["building_id", "meter", "timestamp", "meter_reading"], parse_dates=["timestamp"])
    df_tr = df_tr[df_tr["meter"].isin(C.METERS)].reset_index(drop=True)
    bldg = pd.read_csv(C.DATA_DIR / "building_metadata.csv", usecols=["building_id", "site_id"])
    df_tr = df_tr.merge(bldg, on="building_id", how="left", validate="m:1")
    y = np.log1p(df_tr["meter_reading"].to_numpy(dtype=np.float64))
    keep = eval_mask(df_tr)
    meters_arr = df_tr["meter"].to_numpy(dtype=np.int8)
    del df_tr, bldg
    gc.collect()

    yk = y[keep]
    plk, pck, prk = p_lgb[keep], p_cb[keep], p_rdg[keep]

    def loss_fn(w: np.ndarray) -> float:
        pred = np.clip(w[0] * plk + w[1] * pck + w[2] * prk, 0.0, None)
        return rmsle_from_log(yk, pred)

    # Khởi tạo lưới đơn hình thô + tinh chỉnh SLSQP trên đơn hình w >= 0, sum(w) = 1
    best_w = np.array([0.5, 0.5, 0.0], dtype=np.float64)
    best_val = loss_fn(best_w)
    for w0 in np.linspace(0.0, 1.0, 21):
        for w1 in np.linspace(0.0, 1.0 - w0, 21):
            w2 = max(0.0, 1.0 - w0 - w1)
            w = np.array([w0, w1, w2])
            v = loss_fn(w)
            if v < best_val:
                best_val = v
                best_w = w

    res = minimize(
        loss_fn,
        best_w,
        method="SLSQP",
        bounds=[(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)],
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-8, "maxiter": 200},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    w_opt = w_opt / w_opt.sum()
    # Làm tròn sạch đến 3 chữ số thập phân (bỏ trọng số quá nhỏ < 0.005 cho gọn)
    w_opt[w_opt < 0.005] = 0.0
    w_opt = w_opt / w_opt.sum()
    w_tuple = (round(float(w_opt[0]), 4), round(float(w_opt[1]), 4), round(float(w_opt[2]), 4))
    w_arr = np.array(w_tuple, dtype=np.float64)
    w_arr = w_arr / w_arr.sum()

    oof_ens = np.clip(w_arr[0] * p_lgb + w_arr[1] * p_cb + w_arr[2] * p_rdg, 0.0, None)
    np.save(oof_out, oof_ens.astype(np.float32))

    scores = {
        "rmsle": rmsle_from_log(y[keep], oof_ens[keep]),
        "rmsle_all_rows": rmsle_from_log(y, oof_ens),
    }
    for m in sorted(C.METERS):
        sel = keep & (meters_arr == m)
        scores[f"rmsle_meter{m}"] = rmsle_from_log(y[sel], oof_ens[sel])

    elapsed_min = (time.perf_counter() - t0) / 60.0
    delta, n_ok, decision = evaluate_against_d00("D06", scores)
    best_single_rmsle = min(
        details[best_lgb_id]["scores"]["rmsle"],
        details[best_cb_id]["scores"]["rmsle"],
        details[best_rdg_id]["scores"]["rmsle"],
    )
    delta_vs_best_single = float(scores["rmsle"] - best_single_rmsle)

    desc = (
        f"Ensemble ({best_lgb_id}:{w_arr[0]:.3f} + {best_cb_id}:{w_arr[1]:.3f} + "
        f"{best_rdg_id}:{w_arr[2]:.3f}) shared across 4 meters"
    )
    print(
        f"[D06] DONE in {elapsed_min:.2f}m | weights={tuple(round(float(x), 4) for x in w_arr)} | "
        f"rmsle={scores['rmsle']:.6f} (vs D00: {delta:+.6f}, vs best single: {delta_vs_best_single:+.6f}) | "
        f"m0={scores['rmsle_meter0']:.5f} m1={scores['rmsle_meter1']:.5f} "
        f"m2={scores['rmsle_meter2']:.5f} m3={scores['rmsle_meter3']:.5f} | decision={decision}",
        flush=True,
    )

    upsert_csv(
        {
            "exp_id": "D06",
            "description": desc,
            "rmsle": round(float(scores["rmsle"]), 6),
            "rmsle_all_rows": round(float(scores["rmsle_all_rows"]), 6),
            "delta_vs_base": round(delta, 6) if np.isfinite(delta) else "",
            "decision": decision,
            "runtime_min": round(elapsed_min, 2),
        }
    )
    save_details(
        "D06",
        {
            "description": desc,
            "components": {"lgbm": best_lgb_id, "catboost": best_cb_id, "ridge": best_rdg_id},
            "weights": [round(float(x), 4) for x in w_arr],
            "scores": {k: round(float(v), 6) for k, v in scores.items()},
            "delta_vs_d00": round(delta, 6) if np.isfinite(delta) else None,
            "delta_vs_best_single": round(delta_vs_best_single, 6),
            "meters_not_worse": int(n_ok),
            "decision": decision,
            "runtime_min": round(elapsed_min, 2),
            "oof_path": str(oof_out.as_posix()),
        },
    )
    return scores


def generate_figures() -> None:
    """Tạo các hình báo cáo Task D vào reports/figures/D_*.png (ít RAM, dùng mmap)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "figure.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.28,
        }
    )

    fig_dir = Path("reports/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_ab = pd.read_csv(RESULTS_CSV).sort_values("exp_id").reset_index(drop=True)
    details = load_details()
    opt_lgb = json.loads(OPTUNA_LGBM_JSON.read_text(encoding="utf-8"))
    opt_cb = json.loads(OPTUNA_CAT_JSON.read_text(encoding="utf-8"))

    # --- HÌNH 1: So sánh tổng thể D00-D06 & RMSLE từng meter ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=160)

    short_labels = {
        "D00": "D00: BasicModel\n(mốc 300 cây)",
        "D01": "D01: Ridge\n(tuyến tính)",
        "D02": "D02: LGBM\n(mặc định)",
        "D03": "D03: CatBoost\n(mặc định d=7)",
        "D04": "D04: LGBM\n(Optuna tuned)",
        "D05": "D05: CatBoost\n(Optuna d=9)",
        "D06": "D06: Ensemble\n(0.738 LGB + 0.262 CB)",
    }
    colors_map = {
        "D00": "#64748b",
        "D01": "#dc2626",
        "D02": "#3b82f6",
        "D03": "#f97316",
        "D04": "#1d4ed8",
        "D05": "#ea580c",
        "D06": "#059669",
    }

    y_pos = np.arange(len(df_ab))
    vals = df_ab["rmsle"].to_numpy(dtype=float)
    deltas = df_ab["delta_vs_base"].to_numpy(dtype=float)
    eids = df_ab["exp_id"].tolist()
    bar_colors = [colors_map.get(e, "#475569") for e in eids]

    ax1.barh(y_pos, vals, color=bar_colors, height=0.62, edgecolor="#1e293b", linewidth=0.6)
    ax1.axvline(vals[0], color="#475569", linestyle="--", linewidth=1.1, label=f"Mốc D00 = {vals[0]:.4f}")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([short_labels.get(e, e) for e in eids], fontsize=9.2)
    ax1.invert_yaxis()
    ax1.set_xlim(0.78, 1.185)
    ax1.set_xlabel("CV RMSLE (4-fold theo tháng, thấp hơn là tốt hơn)")
    ax1.set_title("A. So sánh điểm CV toàn cục các mô hình (D00–D06)", fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=8.8)

    for i, (v, d, e) in enumerate(zip(vals, deltas, eids)):
        txt = f"{v:.4f}" if e == "D00" else f"{v:.4f} ({d:+.4f})"
        fw = "bold" if e in ("D04", "D06") else "normal"
        ax1.text(v + 0.005, i, txt, va="center", ha="left", fontsize=8.8, fontweight=fw, color="#0f172a")

    # Right panel: Per-meter grouped bars
    compare_ids = ["D01", "D00", "D05", "D04", "D06"]
    compare_names = ["D01 Ridge", "D00 BasicModel", "D05 CatBoost (tuned)", "D04 LGBM (tuned)", "D06 Ensemble"]
    compare_cols = ["#dc2626", "#64748b", "#ea580c", "#1d4ed8", "#059669"]
    meter_labels = ["Meter 0\n(Điện)", "Meter 1\n(Nước lạnh)", "Meter 2\n(Hơi nước)", "Meter 3\n(Nước nóng)"]

    x = np.arange(4)
    w = 0.155
    offsets = np.linspace(-2 * w, 2 * w, len(compare_ids))
    for off, cid, cname, col in zip(offsets, compare_ids, compare_names, compare_cols):
        mvals = [details[cid]["scores"][f"rmsle_meter{m}"] for m in range(4)]
        bars = ax2.bar(x + off, mvals, width=w * 0.94, label=cname, color=col, edgecolor="#1e293b", linewidth=0.4)
        for b, mv in zip(bars, mvals):
            if cid in ("D04", "D05", "D06"):
                ax2.text(
                    b.get_x() + b.get_width() / 2.0,
                    mv + 0.018,
                    f"{mv:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    rotation=90,
                    fontweight="bold" if cid == "D06" else "normal",
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels(meter_labels, fontsize=9.5)
    ax2.set_ylim(0.0, 1.85)
    ax2.set_ylabel("CV RMSLE theo từng meter")
    ax2.set_title("B. Hiệu năng từng meter (D06 thắng mọi mô hình đơn ở 4/4 meter)", fontweight="bold", pad=10)
    ax2.legend(loc="upper left", ncol=2, fontsize=8.4, frameon=True)

    fig.suptitle("Task D — So sánh mô hình, tuning và Ensemble trên toàn bộ 20,2 triệu dòng CV", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out1 = fig_dir / "D_model_comparison.png"
    fig.savefig(out1, dpi=160)
    plt.close(fig)

    # --- HÌNH 2: Optuna tuning, best_iteration 16 fold, đường cong Ensemble & tiến trình A->D ---
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6), dpi=160)
    ax_tl, ax_tr, ax_bl, ax_br = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Top-left: Optuna trial history
    lgb_t = [t["trial"] + 1 for t in opt_lgb["trials"]]
    lgb_r = [t["rmsle"] for t in opt_lgb["trials"]]
    cb_t = [t["trial"] + 1 for t in opt_cb["trials"]]
    cb_r = [t["rmsle"] for t in opt_cb["trials"]]

    ax_tl.plot(lgb_t, lgb_r, "o-", color="#1d4ed8", linewidth=1.8, markersize=6, label="LightGBM (mẫu 1/12, 7 trials)")
    ax_tl.plot(lgb_t, np.minimum.accumulate(lgb_r), "--", color="#1d4ed8", alpha=0.55, linewidth=1.2)
    ax_tl.plot(cb_t, cb_r, "s-", color="#ea580c", linewidth=1.8, markersize=6.5, label="CatBoost GPU (mẫu 1/12, 3 trials)")
    ax_tl.plot(cb_t, np.minimum.accumulate(cb_r), "--", color="#ea580c", alpha=0.55, linewidth=1.2)
    ax_tl.annotate(
        f"Best LGBM: {min(lgb_r):.4f}\n(leaves=246, lr=0.047)",
        xy=(lgb_t[int(np.argmin(lgb_r))], min(lgb_r)),
        xytext=(2.3, 0.854),
        arrowprops={"arrowstyle": "->", "color": "#1d4ed8", "lw": 1.0},
        fontsize=8.5,
        color="#1e3a8a",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#eff6ff", "ec": "#93c5fd"},
    )
    ax_tl.annotate(
        f"Best CatBoost: {min(cb_r):.4f}\n(depth=9, lr=0.094)",
        xy=(cb_t[int(np.argmin(cb_r))], min(cb_r)),
        xytext=(3.1, 0.888),
        arrowprops={"arrowstyle": "->", "color": "#ea580c", "lw": 1.0},
        fontsize=8.5,
        color="#9a3412",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fff7ed", "ec": "#fdba74"},
    )
    ax_tl.set_xticks(range(1, 8))
    ax_tl.set_ylim(0.848, 0.932)
    ax_tl.set_xlabel("Lần thử Optuna (Trial #)")
    ax_tl.set_ylabel("CV RMSLE trên mẫu con 1/12")
    ax_tl.set_title("A. Lịch sử dò siêu tham số Optuna (giới hạn 15 phút/mô hình)", fontweight="bold")
    ax_tl.legend(loc="upper right", fontsize=8.6)

    # Top-right: best_iteration across 16 folds (4 meters x 4 folds)
    bi_lgb = details["D04"]["best_iterations"]
    bi_cb = details["D05"]["best_iterations"]
    fold_labels = [f"M{m}-F{f}" for m in range(4) for f in range(4)]
    idx16 = np.arange(16)
    ax_tr.plot(idx16, bi_lgb, "o-", color="#1d4ed8", linewidth=1.6, markersize=5.5, label=f"D04 LGBM (trung vị = {details['D04']['best_iter_median']})")
    ax_tr.plot(idx16, bi_cb, "s-", color="#ea580c", linewidth=1.6, markersize=5.5, label=f"D05 CatBoost (trung vị = {details['D05']['best_iter_median']})")
    ax_tr.axhline(details["D04"]["best_iter_median"], color="#1d4ed8", linestyle=":", linewidth=1.2)
    ax_tr.axhline(details["D05"]["best_iter_median"], color="#ea580c", linestyle=":", linewidth=1.2)
    ax_tr.annotate(
        "Fold 0 dính chuỗi 0\nSite 0 ở validation\n-> dừng sớm (57 cây)",
        xy=(0, bi_lgb[0]),
        xytext=(1.8, 220),
        arrowprops={"arrowstyle": "->", "color": "#334155", "lw": 1.0},
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.25", "fc": "#f8fafc", "ec": "#94a3b8"},
    )
    ax_tr.set_xticks(idx16)
    ax_tr.set_xticklabels(fold_labels, rotation=45, ha="right", fontsize=8.0)
    ax_tr.set_ylim(0, 1920)
    ax_tr.set_ylabel("best_iteration (tối đa 1600 cây)")
    ax_tr.set_title("B. Phân phối best_iteration 16 fold (chọn trung vị cho train cuối)", fontweight="bold")
    ax_tr.legend(loc="upper center", ncol=2, fontsize=8.5, frameon=True)

    # Bottom-left: Ensemble 1D blend curve (exact trên toàn bộ 19,8M dòng hợp lệ)
    p_lgb_mm = np.load(OOF_DIR / "D04.npy", mmap_mode="r")
    p_cb_mm = np.load(OOF_DIR / "D05.npy", mmap_mode="r")
    df_tr = pd.read_csv(
        C.DATA_DIR / "train.csv",
        usecols=["building_id", "meter", "timestamp", "meter_reading"],
        parse_dates=["timestamp"],
    )
    df_tr = df_tr[df_tr["meter"].isin(C.METERS)].reset_index(drop=True)
    bldg = pd.read_csv(C.DATA_DIR / "building_metadata.csv", usecols=["building_id", "site_id"])
    df_tr = df_tr.merge(bldg, on="building_id", how="left", validate="m:1")
    keep = eval_mask(df_tr)
    y_k = np.log1p(df_tr["meter_reading"].to_numpy(dtype=np.float32)[keep])
    pl_k = np.asarray(p_lgb_mm[keep], dtype=np.float32)
    pc_k = np.asarray(p_cb_mm[keep], dtype=np.float32)
    del df_tr, bldg, keep
    gc.collect()

    ws = np.linspace(0.0, 1.0, 41)
    curve = []
    for w_ in ws:
        blend = np.clip(np.float32(w_) * pl_k + np.float32(1.0 - w_) * pc_k, 0.0, None)
        diff = y_k - blend
        curve.append(float(np.sqrt(np.mean(diff * diff, dtype=np.float64))))
    del y_k, pl_k, pc_k
    gc.collect()
    w_opt = float(details["D06"]["weights"][0])
    r_opt = float(details["D06"]["scores"]["rmsle"])

    ax_bl.plot(ws, curve, color="#059669", linewidth=2.2, label="Đường cong phối trộn OOF chính xác (LGBM vs CatBoost)")
    ax_bl.scatter([0.0, 1.0, w_opt], [details["D05"]["scores"]["rmsle"], details["D04"]["scores"]["rmsle"], r_opt],
                  color=["#ea580c", "#1d4ed8", "#059669"], s=65, zorder=5)
    ax_bl.axvline(w_opt, color="#059669", linestyle="--", linewidth=1.1)
    ax_bl.annotate(
        f"Tối ưu D06: w_LGBM = {w_opt:.4f}\nRMSLE = {r_opt:.6f}\n(-0.003875 so với D04)",
        xy=(w_opt, r_opt),
        xytext=(0.28, r_opt + 0.0115),
        arrowprops={"arrowstyle": "->", "color": "#059669", "lw": 1.1},
        fontsize=8.6,
        fontweight="bold",
        color="#065f46",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#ecfdf5", "ec": "#6ee7b7"},
    )
    ax_bl.set_xlabel("Trọng số LightGBM w_LGBM  (w_CatBoost = 1 − w_LGBM, w_Ridge = 0)")
    ax_bl.set_ylabel("CV RMSLE")
    ax_bl.set_title("C. Đường cong tối ưu trọng số Ensemble trên OOF (1 bộ chung 4 meter)", fontweight="bold")
    ax_bl.legend(loc="upper right", fontsize=8.3)

    # Bottom-right: Toàn bộ hành trình cải thiện Task A -> B -> C -> D
    milestones = [
        ("A00\nDữ liệu gốc", 1.011991, "#94a3b8"),
        ("A09\nCăn giờ+MICE", 1.006458, "#64748b"),
        ("B00\nMốc Task B", 1.017312, "#94a3b8"),
        ("B05\nLàm sạch", 0.947198, "#0284c7"),
        ("C06b\n44 đặc trưng", 0.864957, "#2563eb"),
        ("D04\nLGBM tuned", 0.838345, "#1d4ed8"),
        ("D06\nEnsemble chốt", 0.834470, "#059669"),
    ]
    mx = np.arange(len(milestones))
    m_vals = [x[1] for x in milestones]
    m_cols = [x[2] for x in milestones]
    bars_m = ax_br.bar(mx, m_vals, color=m_cols, width=0.58, edgecolor="#1e293b", linewidth=0.6)
    ax_br.plot(mx, m_vals, "o--", color="#0f172a", linewidth=1.2, markersize=4.5, zorder=4)
    for b, mv in zip(bars_m, m_vals):
        ax_br.text(
            b.get_x() + b.get_width() / 2.0,
            mv + 0.0085,
            f"{mv:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
            zorder=5,
            bbox={"boxstyle": "round,pad=0.14", "fc": "white", "ec": "none", "alpha": 0.85},
        )
    ax_br.set_xticks(mx)
    ax_br.set_xticklabels([x[0] for x in milestones], fontsize=8.4)
    ax_br.set_ylim(0.78, 1.065)
    ax_br.set_ylabel("CV RMSLE (4-fold theo tháng)")
    ax_br.set_title("D. Tiến trình giảm sai số tích lũy qua 4 Task (A → B → C → D)", fontweight="bold")

    fig.suptitle("Task D — Phân tích Optuna Tuning, Early Stopping, Ensemble OOF và Tiến trình toàn dự án", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    out2 = fig_dir / "D_optuna_and_ensemble.png"
    fig.savefig(out2, dpi=160)
    plt.close(fig)

    print(f"[plot] Saved {out1} and {out2}", flush=True)


def verify_and_package() -> None:
    """Kiểm tra tính toàn vẹn Task D và đóng gói task_D.zip (KHÔNG kèm submission.csv và oof)."""
    import zipfile

    # 1. Kiểm tra CSV đủ 7 cột hợp đồng
    df_ab = pd.read_csv(RESULTS_CSV)
    assert list(df_ab.columns) == CSV_COLUMNS, f"Sai cột ablation_D.csv: {list(df_ab.columns)}"
    assert len(df_ab) == 7, f"Thiếu thí nghiệm D00-D06: {len(df_ab)}"

    # 2. Kiểm tra khởi tạo 0 tham số 4 lớp mô hình trong src/models.py
    from src.models import CatBoostModel, EnsembleModel, LGBMModel, RidgeModel

    r, l, c, e = RidgeModel(), LGBMModel(), CatBoostModel(), EnsembleModel()
    assert l.params["n_estimators"] == 1557
    assert c.params["iterations"] == 1594
    assert abs(sum(e.weights) - 1.0) < 1e-6

    # 3. Kiểm tra đầy đủ tệp bàn giao & đóng gói task_D.zip (tuyệt đối KHÔNG kèm submission.csv)
    files_to_zip = [
        Path("src/models.py"),
        Path("scripts/predict.py"),
        Path("scripts/task_D.py"),
        Path("results/ablation_D.csv"),
        Path("results/details_D.json"),
        Path("reports/task_D.md"),
        Path("reports/figures/D_model_comparison.png"),
        Path("reports/figures/D_optuna_and_ensemble.png"),
    ]
    for fp in files_to_zip:
        assert fp.exists(), f"Thiếu file bàn giao Task D: {fp}"

    zip_path = Path("task_D.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in files_to_zip:
            zf.write(fp, arcname=fp.as_posix())

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert "submission.csv" not in names, "KHÔNG ĐƯỢC nén submission.csv vào task_D.zip!"
        assert not any("oof" in n for n in names), "KHÔNG ĐƯỢC nén results/oof vào task_D.zip!"
        print(f"[package] task_D.zip OK ({zip_path.stat().st_size / 1024:.1f} KB, {len(names)} files): {names}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Task D model training, tuning & ensemble")
    parser.add_argument("--exp", nargs="+", default=[], choices=["D00", "D01", "D02", "D03", "D04", "D05", "D06"])
    parser.add_argument("--tune", choices=["lgbm", "catboost"], default=None)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--n-trials", type=int, default=18)
    parser.add_argument("--subsample-step", type=int, default=10)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.tune is not None:
        run_optuna_tune(
            args.tune,
            timeout_sec=args.timeout,
            n_trials=args.n_trials,
            subsample_step=args.subsample_step,
            force=args.force,
        )

    for eid in args.exp:
        if eid == "D06":
            run_ensemble_oof(force=args.force)
        else:
            run_model_exp(eid, force=args.force)

    if args.plot:
        generate_figures()
    if args.package:
        verify_and_package()


if __name__ == "__main__":
    main()
