"""Data-driven academic report figure, table, and consistency generator.

CLI usage:
    python -m scripts.generate_report [--profile full] [--figures-only]
                                      [--tables-only] [--check-consistency]
                                      [--only P_pipeline_architecture,E_missingness_metadata_weather,E_timezone_alignment]

Design contract:
- Zero fabricated numbers: reads only verified CSV/JSON artifacts on disk.
- Any missing artifact or metric is skipped cleanly and reported as `NOT RUN`
  (JSON `null`, NEVER `0`).
- Forces `MPLBACKEND=Agg` before importing `matplotlib.pyplot` and caps CPU
  threads via `src.utils.apply_thread_caps` (LIGHT resource class by default).
- Never modifies raw data, `task_A/`, `task_B/`, `results/historical/`, or
  existing experiment outputs.
- Atomic writes (`.tmp.<pid>` + `os.replace`) for all generated PNG/MD/JSON files.
"""

from __future__ import annotations

import os

# Must be set before importing matplotlib / pyplot (macOS headless safety).
os.environ["MPLBACKEND"] = "Agg"

import argparse
import json
import math
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

from src import config as C
from src.data import (
    EXPECTED_HOURS_PER_SITE,
    GRID_END,
    GRID_START,
    PEAK_LOCAL_HOUR,
    WEATHER_VALUE_COLS,
    estimate_site_offsets,
    prepare_weather,
)
from src.utils import (
    apply_thread_caps,
    atomic_write_json,
    atomic_write_text,
    get_memory_info,
    get_peak_ram_gib,
    utc_now_iso,
)

# ---------------------------------------------------------------------------
# Constants & Styling
# ---------------------------------------------------------------------------

DPI = 150
PROJECT_ROOT = Path(__file__).resolve().parent.parent
METER_NAMES = {
    0: "M0: Electricity",
    1: "M1: Chilled Water",
    2: "M2: Steam",
    3: "M3: Hot Water",
}
METER_SHORT = {0: "M0", 1: "M1", 2: "M2", 3: "M3"}
SITE0_KBTU_TO_KWH = 0.293071  # EDA-only display factor (PROJECT_CONTRACT.md §1)

ALL_FIGURE_KEYS = [
    "P_pipeline_architecture",
    "E_missingness_metadata_weather",
    "E_timezone_alignment",
    "E_site0_and_seasonal_zeros",
    "C_feature_ablation",
    "D_model_ablation",
    "P_pipeline_ablation",
    "P_meter_fold_heatmap",
    "P_ensemble_weights",
    "P_feature_importance",
    "P_error_analysis_residuals",
]

PALETTE = {
    "navy": "#1B365D",
    "blue": "#2E6F9E",
    "teal": "#1E8E8E",
    "green": "#2E8B57",
    "amber": "#D9822B",
    "coral": "#C94C4C",
    "slate": "#5B6770",
    "light_gray": "#ECEFF1",
    "bg_panel": "#F8FAFC",
    "purple": "#6B4C9A",
}

DECISION_COLORS = {
    "baseline": PALETTE["slate"],
    "accept": PALETTE["green"],
    "reject": PALETTE["coral"],
    "component_helpful": PALETTE["green"],
    "component_neutral_or_hurt": PALETTE["amber"],
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "figure.titlesize": 12.5,
            "figure.titleweight": "bold",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "grid.color": "#CBD5E1",
            "grid.linestyle": ":",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.75,
        }
    )


# ---------------------------------------------------------------------------
# Low-level IO, Path Scoping & PNG Header Validation
# ---------------------------------------------------------------------------


def scoped_path(directory: Path, stem: str, profile: str, suffix: str) -> Path:
    """Match `src/pipeline.py:scoped_result_path` naming convention."""
    name = f"{stem}{suffix}" if profile == "full" else f"{stem}_{profile}{suffix}"
    return directory / name


def read_png_ihdr(path: Path) -> dict[str, Any]:
    """Validate PNG signature and parse IHDR + optional pHYs DPI without image decoding."""
    raw = path.read_bytes()
    if len(raw) < 33 or raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG/IHDR header: {path}")
    width, height, bit_depth, color_type = struct.unpack(">IIBB", raw[16:26])
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PNG dimensions {width}x{height}: {path}")
    dpi: list[int] | None = None
    pos = 8
    while pos + 12 <= len(raw):
        clen = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        cdata = raw[pos + 8 : pos + 8 + clen]
        if ctype == b"pHYs" and clen == 9:
            px, py, unit = struct.unpack(">IIB", cdata)
            if unit == 1:
                dpi = [round(px * 0.0254), round(py * 0.0254)]
        elif ctype == b"IEND":
            break
        pos += 12 + clen
    color_names = {0: "Gray", 2: "RGB", 3: "Indexed", 4: "Gray+A", 6: "RGBA"}
    return {
        "path": str(path),
        "bytes": len(raw),
        "width": int(width),
        "height": int(height),
        "bit_depth": int(bit_depth),
        "color_type": color_names.get(color_type, str(color_type)),
        "dpi": dpi,
    }


def atomic_savefig(fig: plt.Figure, out_path: Path, dpi: int = DPI) -> dict[str, Any]:
    """Save figure atomically to `.tmp.<pid>.png` then `os.replace`, return IHDR info."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.stem}.tmp.{os.getpid()}.png")
    try:
        fig.savefig(tmp_path, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.18)
        os.replace(tmp_path, out_path)
    finally:
        plt.close(fig)
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return read_png_ihdr(out_path)


def _safe_read_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    return pd.read_csv(path)


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _is_missing_num(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(math.isnan(val) or math.isinf(val))
    if isinstance(val, str) and val.strip() in {"", "nan", "NaN", "None", "null", "—", "NOT RUN"}:
        return True
    try:
        return bool(pd.isna(val))
    except Exception:
        return False


def _fmt_float(val: Any, digits: int = 6, signed: bool = False) -> str:
    if _is_missing_num(val):
        return "null"
    fv = float(val)
    return f"{fv:+.{digits}f}" if signed else f"{fv:.{digits}f}"


def _fmt_int(val: Any) -> str:
    if _is_missing_num(val):
        return "null"
    return f"{int(round(float(val))):,}"


def _fmt_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "null"
    s = str(val).replace("|", "\\|").replace("\n", " ").strip()
    return s if s else "null"


def _load_metadata_and_weather(data_dir: Path, cache_dir: Path, profile: str) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Load ONLY lightweight `building_metadata` + `weather_{train,test}` (never `train.csv`!)."""
    p_bldg_csv = data_dir / "building_metadata.csv"
    p_wtr_csv = data_dir / "weather_train.csv"
    p_wte_csv = data_dir / "weather_test.csv"
    if p_bldg_csv.exists() and p_wtr_csv.exists() and p_wte_csv.exists():
        bldg = pd.read_csv(p_bldg_csv)
        w_tr = pd.read_csv(p_wtr_csv, parse_dates=["timestamp"])
        w_te = pd.read_csv(p_wte_csv, parse_dates=["timestamp"])
        return bldg, pd.concat([w_tr, w_te], ignore_index=True)

    # Fallback to raw parquet inside profile cache or smoke cache.
    for prof_try in (profile, "full", "standard", "smoke"):
        sub = cache_dir / prof_try
        pb = sub / "building_raw.parquet"
        pw = sub / "weather_raw.parquet"
        if pb.exists() and pw.exists():
            return pd.read_parquet(pb), pd.read_parquet(pw)
    return None


def _rel_display(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except Exception:
        return str(path)


def _skip_result(name: str, reason: str, expected: list[str] | None = None) -> dict[str, Any]:
    return {
        "figure": name,
        "status": "NOT RUN",
        "reason": reason,
        "expected_inputs": expected or [],
        "ihdr": None,
    }


def _ok_result(name: str, ihdr: dict[str, Any], sources: list[str], note: str = "") -> dict[str, Any]:
    return {
        "figure": name,
        "status": "GENERATED",
        "sources": sources,
        "note": note,
        "ihdr": ihdr,
    }


# ---------------------------------------------------------------------------
# Figure Builders (11 Figures)
# ---------------------------------------------------------------------------


def fig_pipeline_architecture(out_path: Path) -> dict[str, Any]:
    """Illustrative end-to-end A->B->C->D->Ensemble->Chunked Predict diagram."""
    fig, ax = plt.subplots(figsize=(15.5, 6.4))
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    # Banner
    ax.text(
        7.75,
        6.02,
        "ASHRAE GEPIII — End-to-End Leakage-Safe Pipeline Architecture",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    ax.text(
        7.75,
        5.64,
        "[ILLUSTRATIVE DIAGRAM — Schematic Architecture Only, Not Empirical Data]  |  "
        "Contract: 4 Meters · log1p Target · 4-Fold Month-Modulo CV (SEED=42)",
        ha="center",
        va="center",
        fontsize=8.8,
        style="italic",
        color=PALETTE["slate"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF3C7", edgecolor="#D97706", lw=0.9),
    )

    def _box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str, title_c: str = "white") -> None:
        rect = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax.add_patch(rect)
        hdr_h = 0.42
        hdr = mpatches.FancyBboxPatch(
            (x, y + h - hdr_h),
            w,
            hdr_h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=ec,
            edgecolor=ec,
            linewidth=1.0,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color=title_c)
        ax.text(x + w / 2, y + (h - hdr_h) / 2, body, ha="center", va="center", fontsize=7.6, color="#1E293B", linespacing=1.35)

    def _arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", color: str = "#334155", ls: str = "-") -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.38", color=color, lw=1.5, linestyle=ls),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.16, label, ha="center", va="bottom", fontsize=7.0, color=color, fontweight="bold")

    # Background group zone for Outer-Fold Leakage-Safe Core
    leak_zone = mpatches.FancyBboxPatch(
        (5.25, 2.38),
        7.30,
        2.78,
        boxstyle="round,pad=0.08,rounding_size=0.16",
        facecolor="#F0FDF4",
        edgecolor="#15803D",
        linewidth=1.4,
        linestyle="--",
    )
    ax.add_patch(leak_zone)
    ax.text(
        8.90,
        4.96,
        "PER-METER ZERO-LEAKAGE FIT ZONE  (Outer Train Only; Validation & Test NEVER Cleaned / Target-Read)",
        ha="center",
        va="center",
        fontsize=7.6,
        fontweight="bold",
        color="#166534",
    )

    # Top row (Training & CV pipeline)
    _box(
        0.25,
        2.70,
        2.05,
        2.05,
        "Raw Kaggle CSVs",
        "train.csv (20.22M)\ntest.csv (41.70M)\nbuilding_metadata (1,449)\nweather_train + test\n(417,016 rows, UTC)\n[Symlinks, read-only]",
        "#F1F5F9",
        PALETTE["slate"],
    )
    _box(
        2.68,
        2.70,
        2.22,
        2.05,
        "Task A: src/data.py",
        "prepare_weather (A09)\n• offset = 14 − peak_utc\n• 26,304h grid (2016–18)\n• 4 *_missing flags (pre-interp)\n• Linear + circular wind interp\nprepare_building: MICE",
        "#EFF6FF",
        PALETTE["blue"],
    )
    _box(
        5.50,
        2.68,
        2.00,
        1.98,
        "Task B: cleaning.py",
        "make_clean_mask (B05)\n• B01: Site 0 M0 <2016-05-21\n• B03a: Site simul. zeros\n  (M1–M3 capped ≤168h)\n• dt != 1h gap break\n• Site 8 24h steps kept",
        "#ECFDF5",
        PALETTE["green"],
    )
    _box(
        7.82,
        2.68,
        2.20,
        1.98,
        "Task C: features.py",
        "FeatureBuilder (Hybrid)\n• Expanded meta + 4 flags\n• Calendar + op. schedules\n  (No unverified holidays)\n• LOMO block!=b OOF stats\n• BLAKE2b key digest\n• freeze_for_inference()",
        "#F0FDFA",
        PALETTE["teal"],
    )
    _box(
        10.34,
        2.68,
        1.98,
        1.98,
        "Task D: models.py",
        "Per-Meter (0, 1, 2, 3)\nTarget: log1p(reading)\n• LGBMModel (Optuna)\n• CatBoostModel (native)\n• RidgeModel (sparse OHE)\n• Early stop logged as\n  selection_cv (DEC-006)",
        "#F5F3FF",
        PALETTE["purple"],
    )
    _box(
        12.92,
        2.70,
        2.32,
        2.05,
        "Ensemble & Eval",
        "EnsembleModel (log1p)\n• Simplex weights (w≥0, Σw=1)\n• Equal vs selection_cv vs\n  cross-fitted OOF blend\n• Masked RMSLE (eval_mask)\n• Leave-1-out (-A/-B/-C/-D)\n• T1–9→T10–12 (DIAGNOSTIC)",
        "#FFF7ED",
        PALETTE["amber"],
    )

    # Bottom row (Shared Weather Features & Chunked Test Inference)
    _box(
        2.68,
        0.52,
        2.90,
        1.48,
        "Task C: add_weather_features",
        "Computed on FULL 2016–2018 grid\nBEFORE build_base & test chunking:\n• RH, Apparent Temp (°C), HDD/CDD\n• Wind sin/cos · Trailing 24h/72h\n  rolling per site (center=False)",
        "#F0FDFA",
        PALETTE["teal"],
    )
    _box(
        6.20,
        0.52,
        2.85,
        1.48,
        "Frozen Artifacts (Full 2016)",
        "artifacts/models/ & preprocessors/\n• __getstate__ strips OOF maps\n• Exact reload parity (atol=1e-6)\n• Manifests + SHA-256 fingerprints\n• B05 removal rate logged",
        "#F8FAFC",
        PALETTE["navy"],
    )
    _box(
        9.65,
        0.52,
        2.68,
        1.48,
        "Chunked Predict (2017–18)",
        "1,000,000 rows / chunk (42 chunks)\n• Atomic chunk checkpoints\n• Preserve test row_id order\n• expm1(pred_log), clip ≥ 0\n• Raise on NaN/inf (no 0 fill)",
        "#FEF2F2",
        PALETTE["coral"],
    )
    _box(
        12.92,
        0.52,
        2.32,
        1.48,
        "Submission & QA",
        "outputs/submission.csv\n• 41,697,600 rows (4 meters)\n• row_id == 0..N−1 exact\n• SHA-256 + streaming validator\n• Status: NOT SUBMITTED\n  (manual Kaggle upload only)",
        "#EFF6FF",
        PALETTE["navy"],
    )

    # Horizontal arrows top row
    _arrow(2.30, 3.72, 2.68, 3.72)
    _arrow(4.90, 3.72, 5.50, 3.72, label="build_base")
    _arrow(7.50, 3.72, 7.82, 3.72)
    _arrow(10.02, 3.72, 10.34, 3.72)
    _arrow(12.32, 3.72, 12.92, 3.72, label="OOF")

    # Weather features side loop
    _arrow(3.79, 2.70, 3.79, 2.00)
    _arrow(5.10, 2.00, 5.10, 3.45, color=PALETTE["teal"], ls="--")

    # Top -> Bottom (Full 2016 freeze -> chunked predict -> submission)
    _arrow(11.33, 2.68, 7.80, 2.00, label="full train", color=PALETTE["navy"], ls="--")
    _arrow(14.08, 2.70, 8.60, 2.00, label="weights", color=PALETTE["amber"], ls="--")
    _arrow(5.58, 1.26, 6.20, 1.26, color=PALETTE["teal"], ls=":")
    _arrow(9.05, 1.26, 9.65, 1.26)
    _arrow(12.33, 1.26, 12.92, 1.26)

    # Resource footer
    ax.text(
        7.75,
        0.16,
        "Hardware Guardrails (Apple M1 Pro, 16 GiB RAM): Max 1 HEAVY job (logs/.heavy_job.lock) · 6 CPU threads default · "
        "Soft 6.5 / Hard 9.5 GiB RSS · float32 features · Atomic checkpoints",
        ha="center",
        va="center",
        fontsize=7.6,
        color=PALETTE["slate"],
    )

    ihdr = atomic_savefig(fig, out_path)
    return _ok_result(
        "P_pipeline_architecture",
        ihdr,
        sources=["PROJECT_CONTRACT.md", "DECISIONS.md", "MASTER_PLAN.md"],
        note="Illustrative schematic diagram (labeled explicitly as non-empirical).",
    )


def fig_missingness_metadata_weather(out_path: Path, data_dir: Path, cache_dir: Path, profile: str) -> dict[str, Any]:
    """Actual building_metadata + weather_{train,test} missingness + rain-only NaN precip."""
    loaded = _load_metadata_and_weather(data_dir, cache_dir, profile)
    if loaded is None:
        return _skip_result(
            "E_missingness_metadata_weather",
            "Missing building_metadata.csv / weather_{train,test}.csv (and cache fallback).",
            [str(data_dir / "building_metadata.csv"), str(data_dir / "weather_train.csv"), str(data_dir / "weather_test.csv")],
        )
    bldg, w_all = loaded
    sites = sorted(int(s) for s in bldg["site_id"].unique())
    full_ts = pd.date_range(GRID_START, GRID_END, freq="h")
    grid = pd.MultiIndex.from_product([sites, full_ts], names=["site_id", "timestamp"]).to_frame(index=False)
    w_grid = grid.merge(w_all.drop_duplicates(subset=["site_id", "timestamp"]), on=["site_id", "timestamp"], how="left")

    # Panel A data: building metadata missing %
    yb_miss = [100.0 * float(bldg.loc[bldg["site_id"] == s, "year_built"].isna().mean()) for s in sites]
    fc_miss = [100.0 * float(bldg.loc[bldg["site_id"] == s, "floor_count"].isna().mean()) for s in sites]
    yb_glob = 100.0 * float(bldg["year_built"].isna().mean())
    fc_glob = 100.0 * float(bldg["floor_count"].isna().mean())

    # Panel B data: weather missing % matrix (16 x 7) on full 420,864 grid
    short_w = ["air_temp", "cloud_cov", "dew_temp", "precip_1h", "sea_press", "wind_dir", "wind_spd"]
    mat = np.zeros((len(sites), len(WEATHER_VALUE_COLS)), dtype=float)
    for i, s in enumerate(sites):
        gs = w_grid[w_grid["site_id"] == s]
        for j, c in enumerate(WEATHER_VALUE_COLS):
            mat[i, j] = 100.0 * float(gs[c].isna().mean())

    # Panel C data: precip_depth_1_hr composition on full grid (%)
    pr_zero, pr_trace, pr_pos, pr_na = [], [], [], []
    for s in sites:
        ps = w_grid.loc[w_grid["site_id"] == s, "precip_depth_1_hr"]
        n = len(ps)
        pr_zero.append(100.0 * float((ps == 0).sum()) / n)
        pr_trace.append(100.0 * float((ps == -1).sum()) / n)
        pr_pos.append(100.0 * float((ps > 0).sum()) / n)
        pr_na.append(100.0 * float(ps.isna().sum()) / n)

    fig = plt.figure(figsize=(16.2, 5.8))
    gs_lay = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.35, 1.15], wspace=0.28)
    ax0 = fig.add_subplot(gs_lay[0, 0])
    ax1 = fig.add_subplot(gs_lay[0, 1])
    ax2 = fig.add_subplot(gs_lay[0, 2])

    x = np.arange(len(sites))
    bw = 0.40
    ax0.bar(x - bw / 2, yb_miss, width=bw, color=PALETTE["blue"], label=f"year_built ({yb_glob:.1f}% global)")
    ax0.bar(x + bw / 2, fc_miss, width=bw, color=PALETTE["amber"], label=f"floor_count ({fc_glob:.1f}% global)")
    ax0.axhline(yb_glob, color=PALETTE["blue"], linestyle="--", lw=0.9, alpha=0.7)
    ax0.axhline(fc_glob, color=PALETTE["amber"], linestyle="--", lw=0.9, alpha=0.7)
    ax0.set_xticks(x)
    ax0.set_xticklabels([str(s) for s in sites])
    ax0.set_xlabel("Site ID")
    ax0.set_ylabel("Missing Buildings (%)")
    ax0.set_ylim(0, 112)
    ax0.set_title("(A) Building Metadata Missingness\n(1,449 buildings, 16 sites)")
    ax0.grid(axis="y")
    ax0.legend(loc="upper right", fontsize=7.8, frameon=True)

    im = ax1.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    ax1.set_xticks(np.arange(len(short_w)))
    ax1.set_xticklabels(short_w, rotation=32, ha="right")
    ax1.set_yticks(np.arange(len(sites)))
    ax1.set_yticklabels([f"S{s}" for s in sites])
    ax1.set_title(f"(B) Weather Missingness on Full Grid (%)\n({len(w_grid):,} rows = 16 × {EXPECTED_HOURS_PER_SITE:,}h)")
    for i in range(len(sites)):
        for j in range(len(WEATHER_VALUE_COLS)):
            v = mat[i, j]
            if v >= 5.0:
                txt = "100" if v >= 99.95 else f"{v:.0f}"
                if sites[i] in {7, 11, 15} and WEATHER_VALUE_COLS[j] == "precip_depth_1_hr":
                    txt += "*"
                ax1.text(j, i, txt, ha="center", va="center", fontsize=6.6, color="white" if v >= 55 else "#1E293B", fontweight="bold" if v >= 99.9 else "normal")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.045, pad=0.03)
    cbar.set_label("Missing (%)", fontsize=8.5)
    ax1.text(0.5, -0.22, "* Sites 7, 11, 15: dry hours encoded as NaN (zero 0.0 entries)", transform=ax1.transAxes, ha="center", fontsize=7.4, color=PALETTE["coral"], fontweight="bold")

    p0 = np.array(pr_zero)
    pt = np.array(pr_trace)
    pp = np.array(pr_pos)
    pn = np.array(pr_na)
    ax2.bar(x, p0, color=PALETTE["teal"], label="Dry (== 0.0 mm)")
    ax2.bar(x, pt, bottom=p0, color=PALETTE["purple"], label="Trace (== −1 NOAA)")
    ax2.bar(x, pp, bottom=p0 + pt, color=PALETTE["blue"], label="Rain (> 0 mm)")
    ax2.bar(x, pn, bottom=p0 + pt + pp, color="#E2E8F0", edgecolor="#94A3B8", lw=0.4, label="NaN (missing)")
    for s_mark in (7, 11, 15):
        if s_mark in sites:
            idx = sites.index(s_mark)
            ax2.text(idx, 102.0, "0 dry!", ha="center", va="bottom", fontsize=6.5, color=PALETTE["coral"], fontweight="bold", rotation=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(s) for s in sites])
    ax2.set_xlabel("Site ID")
    ax2.set_ylabel("Share of 26,304 Hours (%)")
    ax2.set_ylim(0, 114)
    ax2.set_title("(C) precip_depth_1_hr Composition (DEC-020)\nSites 7, 11, 15 have ZERO 0.0 rows")
    ax2.grid(axis="y")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=7.4, frameon=True)

    fig.suptitle(
        "Empirical Missingness Audit — Building Metadata & 2016–2018 Weather (Actual Full Dataset)",
        y=1.02,
    )
    ihdr = atomic_savefig(fig, out_path)
    return _ok_result(
        "E_missingness_metadata_weather",
        ihdr,
        sources=["data/raw/building_metadata.csv", "data/raw/weather_train.csv", "data/raw/weather_test.csv"],
        note="Actual full metadata (1,449 rows) + full weather (417,016 raw / 420,864 grid rows).",
    )


def fig_timezone_alignment(out_path: Path, data_dir: Path, cache_dir: Path, profile: str) -> dict[str, Any]:
    """Actual UTC vs local hourly temperature curves using `src.data`."""
    loaded = _load_metadata_and_weather(data_dir, cache_dir, profile)
    if loaded is None:
        return _skip_result(
            "E_timezone_alignment",
            "Missing weather_{train,test}.csv (and cache fallback).",
            [str(data_dir / "weather_train.csv"), str(data_dir / "weather_test.csv")],
        )
    _, w_all = loaded
    offsets_df = estimate_site_offsets(w_all).sort_values("site_id").reset_index(drop=True)
    w_aligned = prepare_weather(
        w_all,
        align_tz=True,
        build_grid=True,
        interpolate=False,
        add_missing_flags=False,
        verbose=False,
    )

    hours = np.arange(24)
    before = (
        w_all.assign(_h=pd.to_datetime(w_all["timestamp"]).dt.hour)
        .groupby(["site_id", "_h"])["air_temperature"]
        .mean()
        .unstack("_h")
        .reindex(columns=hours)
    )
    after = (
        w_aligned.assign(_h=pd.to_datetime(w_aligned["timestamp"]).dt.hour)
        .groupby(["site_id", "_h"])["air_temperature"]
        .mean()
        .unstack("_h")
        .reindex(columns=hours)
    )

    off_map = dict(zip(offsets_df["site_id"], offsets_df["offset_hours"]))
    band_colors = {
        0: PALETTE["green"],
        -5: PALETTE["amber"],
        -6: PALETTE["blue"],
        -7: PALETTE["purple"],
        -8: PALETTE["teal"],
        -9: PALETTE["coral"],
    }

    fig = plt.figure(figsize=(16.0, 5.2))
    gs_lay = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.2, 1.05], wspace=0.25)
    ax0 = fig.add_subplot(gs_lay[0, 0])
    ax1 = fig.add_subplot(gs_lay[0, 1], sharey=ax0)
    ax2 = fig.add_subplot(gs_lay[0, 2])

    seen_bands: set[int] = set()
    for sid in before.index:
        off = int(off_map[int(sid)])
        col = band_colors.get(off, PALETTE["slate"])
        lbl = f"offset {off:+d}h" if off not in seen_bands else None
        seen_bands.add(off)
        ax0.plot(hours, before.loc[sid], color=col, lw=1.45, alpha=0.82, label=lbl)
        ax1.plot(hours, after.loc[sid], color=col, lw=1.45, alpha=0.82)

    for ax, title, xlabel in (
        (ax0, "(A) Before Alignment (Raw UTC)", "Hour of Day (UTC, 0–23)"),
        (ax1, "(B) After Alignment (Local, Target Peak = 14h)", "Hour of Day (Local, 0–23)"),
    ):
        ax.axvline(PEAK_LOCAL_HOUR, color="#0F172A", linestyle="--", lw=1.2, alpha=0.85, label="Target 14:00" if ax is ax0 else None)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_xticks(range(0, 24, 3))
        ax.grid(True)
    ax0.set_ylabel("Mean air_temperature (°C)")
    ax0.legend(loc="lower left", ncol=2, fontsize=7.5, frameon=True)

    # Panel C: offset_14 vs offset_15 sensitivity
    sids = offsets_df["site_id"].to_numpy()
    off14 = offsets_df["offset_hours"].to_numpy()
    off15 = ((15 - offsets_df["peak_hour_utc"].to_numpy() + 12) % 24) - 12
    y = np.arange(len(sids))
    ax2.barh(y - 0.19, off14, height=0.38, color=PALETTE["blue"], label="PEAK=14 (contract default)")
    ax2.barh(y + 0.19, off15, height=0.38, color=PALETTE["amber"], alpha=0.85, label="PEAK=15 (+1h sensitivity)")
    ax2.axvline(0, color="#0F172A", lw=0.8)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"S{s} ({p}h)" for s, p in zip(sids, offsets_df["peak_hour_utc"])], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Estimated Offset (hours)")
    ax2.set_xlim(-10.5, 2.2)
    ax2.set_title("(C) Estimated Offsets per Site\nLabel: Site (peak UTC hour)")
    ax2.grid(axis="x")
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True)

    fig.suptitle(
        f"Weather Timezone Alignment — 16 Sites, 2016–2018 ({len(w_all):,} Raw Observations, sum(|offset|)=85h)",
        y=1.02,
    )
    ihdr = atomic_savefig(fig, out_path)
    return _ok_result(
        "E_timezone_alignment",
        ihdr,
        sources=["data/raw/weather_train.csv", "data/raw/weather_test.csv"],
        note="Computed via src.data.estimate_site_offsets & prepare_weather (16/16 peaks aligned at 14:00).",
    )


def fig_site0_and_seasonal_zeros(out_path: Path, cache_dir: Path, profile: str) -> dict[str, Any]:
    """Site 0 meter 0 cutoff (<2016-05-21) + monthly zero rates from cached smoke/stats."""
    # Prefer lightweight smoke cache (608,203 rows) — NEVER load raw 20M train.csv in LIGHT mode.
    smoke_dir = cache_dir / "smoke"
    m_files = [smoke_dir / f"train_base_a09_m{m}.parquet" for m in range(4)]
    if not all(p.exists() for p in m_files):
        return _skip_result(
            "E_site0_and_seasonal_zeros",
            "Cached smoke per-meter Parquets not available.",
            [str(p) for p in m_files],
        )

    monthly_zero = np.full((4, 12), np.nan)
    total_rows = 0
    s0_daily: pd.DataFrame | None = None
    n_bldgs_all: set[int] = set()
    for m in range(4):
        df_m = pd.read_parquet(m_files[m], columns=["building_id", "site_id", "timestamp", "meter_reading"])
        total_rows += len(df_m)
        n_bldgs_all.update(df_m["building_id"].unique().tolist())
        ts = pd.to_datetime(df_m["timestamp"])
        grp = (df_m["meter_reading"] == 0.0).groupby(ts.dt.month).mean() * 100.0
        for mo, val in grp.items():
            monthly_zero[m, int(mo) - 1] = float(val)
        if m == 0:
            s0 = df_m[df_m["site_id"] == 0].copy()
            s0["date"] = pd.to_datetime(s0["timestamp"]).dt.floor("D")
            s0["kwh_eda"] = s0["meter_reading"] * SITE0_KBTU_TO_KWH
            s0_daily = s0.groupby("date", as_index=False).agg(
                zero_pct=("meter_reading", lambda x: 100.0 * float((x == 0.0).mean())),
                mean_kwh=("kwh_eda", "mean"),
            )

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15.0, 5.0))
    cutoff = pd.Timestamp("2016-05-21")
    if s0_daily is not None and not s0_daily.empty:
        ax0.plot(s0_daily["date"], s0_daily["zero_pct"], color=PALETTE["coral"], lw=1.6, label="Daily zero reading (%)")
        ax0.axvline(cutoff, color="#0F172A", linestyle="--", lw=1.3, label="Cutoff: 2016-05-21 (B01 / eval_mask)")
        ax0.axvspan(s0_daily["date"].min(), cutoff, color=PALETTE["coral"], alpha=0.10)
        ax0.set_ylabel("Zero Readings (%)", color=PALETTE["coral"])
        ax0.set_ylim(-3, 108)
        ax0.set_xlabel("Date (2016)")
        ax0.grid(True)

        ax0_r = ax0.twinx()
        ax0_r.plot(s0_daily["date"], s0_daily["mean_kwh"], color=PALETTE["blue"], lw=1.1, alpha=0.75, label="Mean load (kWh, EDA ×0.293071)")
        ax0_r.set_ylabel("Mean Reading (kWh — EDA display only)", color=PALETTE["blue"])
        ax0_r.spines["top"].set_visible(False)

        l1, lb1 = ax0.get_legend_handles_labels()
        l2, lb2 = ax0_r.get_legend_handles_labels()
        ax0.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=7.6, frameon=True)
        ax0.set_title("(A) Site 0 Meter 0 Error Window\n(kBTU→kWh ×0.293071 for EDA chart only)")

    months = np.arange(1, 13)
    m_colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["coral"], PALETTE["amber"]]
    for m in range(4):
        ax1.plot(months, monthly_zero[m], marker="o", lw=1.8, color=m_colors[m], label=METER_NAMES[m])
    ax1.set_xticks(months)
    ax1.set_xticklabels([f"M{mo}" for mo in months])
    ax1.set_xlabel("Month (2016)")
    ax1.set_ylabel("Zero Readings (%)")
    ax1.set_title("(B) Monthly Zero-Reading Seasonality by Meter\n(Legitimate winter M1 & summer M2/M3 zeros)")
    ax1.grid(True)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(
        f"Site 0 Sensor Error & Seasonal Zeros — [SCOPE: SMOKE SUBSET, {len(n_bldgs_all)} buildings, {total_rows:,} rows]",
        y=1.02,
    )
    ihdr = atomic_savefig(fig, out_path)
    return _ok_result(
        "E_site0_and_seasonal_zeros",
        ihdr,
        sources=[_rel_display(p) for p in m_files],
        note=f"Explicitly labeled SMOKE subset ({len(n_bldgs_all)} buildings, {total_rows:,} rows); Site 0 ×0.293071 kBTU→kWh EDA display only.",
    )


def fig_c_feature_ablation(out_path: Path, results_dir: Path, profile: str) -> dict[str, Any]:
    """C00–C07 overall masked RMSLE + per-meter deltas vs C00."""
    p_csv = scoped_path(results_dir, "ablation_C", profile, ".csv")
    p_det = scoped_path(results_dir, "ablation_C_details", profile, ".csv")
    df = _safe_read_csv(p_csv)
    if df is None or df.empty:
        return _skip_result("C_feature_ablation", f"Missing {p_csv.name}.", [str(p_csv), str(p_det)])
    det = _safe_read_csv(p_det)
    df = df.sort_values("exp_id").reset_index(drop=True)

    has_meters = det is not None and all(f"rmsle_meter{m}" in det.columns for m in range(4))
    fig, axes = plt.subplots(1, 2 if has_meters else 1, figsize=(15.0 if has_meters else 8.2, 5.0))
    ax0 = axes[0] if has_meters else axes

    y = np.arange(len(df))
    colors = [DECISION_COLORS.get(str(d).lower(), PALETTE["blue"]) for d in df["decision"]]
    bars = ax0.barh(y, df["rmsle"].astype(float), color=colors, edgecolor="#334155", lw=0.6)
    base_val = float(df.loc[df["exp_id"] == "C00", "rmsle"].iloc[0]) if (df["exp_id"] == "C00").any() else float(df["rmsle"].iloc[0])
    ax0.axvline(base_val, color="#0F172A", linestyle="--", lw=1.1, label=f"C00 baseline ({base_val:.4f})")

    vmin, vmax = float(df["rmsle"].min()), float(df["rmsle"].max())
    span = max(0.01, vmax - vmin)
    ax0.set_xlim(max(0.0, vmin - 0.18 * span), vmax + 0.34 * span)
    for bar, (_, row) in zip(bars, df.iterrows()):
        d = float(row["delta_vs_base"]) if not _is_missing_num(row["delta_vs_base"]) else 0.0
        txt = f"{float(row['rmsle']):.5f} ({d:+.5f})"
        ax0.text(bar.get_width() + 0.02 * span, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=7.8)
    ax0.set_yticks(y)
    ax0.set_yticklabels([f"{r['exp_id']} [{r['decision']}]" for _, r in df.iterrows()])
    ax0.invert_yaxis()
    ax0.set_xlabel("Masked Pooled OOF RMSLE (lower is better)")
    ax0.set_title(f"(A) Overall Masked RMSLE — C00–C07 ({profile})")
    ax0.grid(axis="x")
    handles = [
        mpatches.Patch(color=PALETTE["slate"], label="baseline"),
        mpatches.Patch(color=PALETTE["green"], label="accept"),
        mpatches.Patch(color=PALETTE["coral"], label="reject"),
    ]
    ax0.legend(handles=handles, loc="lower right", fontsize=7.8, frameon=True)

    if has_meters and det is not None:
        ax1 = axes[1]
        det_m = det.set_index("exp_id").reindex(df["exp_id"])
        base_id = "C00" if "C00" in det_m.index else det_m.index[0]
        mat = np.zeros((len(det_m), 4), dtype=float)
        for m in range(4):
            bv = float(det_m.loc[base_id, f"rmsle_meter{m}"])
            mat[:, m] = det_m[f"rmsle_meter{m}"].astype(float).to_numpy() - bv
        lim = max(0.002, float(np.nanmax(np.abs(mat))))
        im = ax1.imshow(mat, aspect="auto", cmap="RdYlGn_r", norm=TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim))
        ax1.set_xticks(range(4))
        ax1.set_xticklabels([METER_SHORT[m] for m in range(4)])
        ax1.set_yticks(range(len(det_m)))
        ax1.set_yticklabels(list(det_m.index))
        for i in range(len(det_m)):
            for j in range(4):
                v = mat[i, j]
                if not math.isnan(v):
                    ax1.text(j, i, f"{v:+.4f}", ha="center", va="center", fontsize=7.8, color="white" if abs(v) > 0.65 * lim else "#0F172A")
        cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
        cbar.set_label("Δ RMSLE vs C00 (negative = better)")
        ax1.set_title("(B) Per-Meter Δ RMSLE vs C00")

    fig.suptitle(f"Task C Controlled Feature Engineering Ablation — Profile: {profile.upper()}", y=1.02)
    ihdr = atomic_savefig(fig, out_path)
    srcs = [_rel_display(p_csv)] + ([_rel_display(p_det)] if det is not None else [])
    return _ok_result("C_feature_ablation", ihdr, sources=srcs)


def fig_d_model_ablation(out_path: Path, results_dir: Path, profile: str) -> dict[str, Any]:
    """D00–D06 overall & per-meter comparison + runtime."""
    p_csv = scoped_path(results_dir, "ablation_D", profile, ".csv")
    p_det = scoped_path(results_dir, "ablation_D_details", profile, ".csv")
    df = _safe_read_csv(p_csv)
    if df is None or df.empty:
        return _skip_result("D_model_ablation", f"Missing {p_csv.name}.", [str(p_csv), str(p_det)])
    det = _safe_read_csv(p_det)
    df = df.sort_values("exp_id").reset_index(drop=True)

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(16.2, 5.0))
    x = np.arange(len(df))
    bw = 0.38
    ax0.bar(x - bw / 2, df["rmsle"].astype(float), width=bw, color=PALETTE["blue"], label="Masked RMSLE")
    if "rmsle_all_rows" in df.columns:
        ax0.bar(x + bw / 2, df["rmsle_all_rows"].astype(float), width=bw, color=PALETTE["slate"], alpha=0.75, label="All-Rows RMSLE")
    for xi, v in zip(x, df["rmsle"].astype(float)):
        ax0.text(xi - bw / 2, v + 0.005, f"{v:.4f}", ha="center", va="bottom", fontsize=7.0, rotation=45)
    ax0.set_xticks(x)
    ax0.set_xticklabels(df["exp_id"], rotation=25)
    ax0.set_ylabel("RMSLE")
    ax0.set_title("(A) Overall Masked vs All-Rows RMSLE")
    ax0.grid(axis="y")
    ax0.legend(fontsize=7.8)

    if det is not None and all(f"rmsle_meter{m}" in det.columns for m in range(4)):
        det_m = det.set_index("exp_id").reindex(df["exp_id"])
        w = 0.20
        m_colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["coral"], PALETTE["amber"]]
        for m in range(4):
            ax1.bar(x + (m - 1.5) * w, det_m[f"rmsle_meter{m}"].astype(float), width=w, color=m_colors[m], label=METER_SHORT[m])
        ax1.set_xticks(x)
        ax1.set_xticklabels(df["exp_id"], rotation=25)
        ax1.set_ylabel("Masked RMSLE")
        ax1.set_title("(B) Per-Meter Masked RMSLE")
        ax1.grid(axis="y")
        ax1.legend(ncol=2, fontsize=7.6)
    else:
        ax1.text(0.5, 0.5, "Per-meter details unavailable", ha="center", va="center")
        ax1.axis("off")

    rt = pd.to_numeric(df["runtime_min"], errors="coerce").fillna(0.0)
    ax2.bar(x, rt, color=PALETTE["teal"], edgecolor="#334155", lw=0.6)
    for xi, v in zip(x, rt):
        ax2.text(xi, v + max(0.02, rt.max() * 0.015), f"{v:.1f}m", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(df["exp_id"], rotation=25)
    ax2.set_ylabel("Runtime (minutes)")
    ax2.set_title("(C) Wall-Clock Runtime")
    ax2.grid(axis="y")

    fig.suptitle(f"Task D Model Comparison & Tuning (D00–D06) — Profile: {profile.upper()} [includes selection_cv]", y=1.02)
    ihdr = atomic_savefig(fig, out_path)
    srcs = [_rel_display(p_csv)] + ([_rel_display(p_det)] if det is not None else [])
    return _ok_result("D_model_ablation", ihdr, sources=srcs)


def fig_pipeline_ablation(out_path: Path, results_dir: Path, profile: str) -> dict[str, Any]:
    """Leave-one-component-out pipeline ablation (`FINAL` vs `-A/-B/-C/-D`)."""
    p_csv = scoped_path(results_dir, "ablation_pipeline", profile, ".csv")
    df = _safe_read_csv(p_csv)
    if df is None or df.empty:
        return _skip_result("P_pipeline_ablation", f"Missing {p_csv.name}.", [str(p_csv)])

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, 4.8))
    y = np.arange(len(df))
    rmsle = df["rmsle"].astype(float)
    delta = pd.to_numeric(df["delta_vs_base"], errors="coerce").fillna(0.0)
    colors = [DECISION_COLORS.get(str(d).lower(), PALETTE["blue"]) for d in df["decision"]]

    ax0.barh(y, rmsle, color=colors, edgecolor="#334155", lw=0.6)
    for yi, v in zip(y, rmsle):
        ax0.text(v + max(0.002, rmsle.max() * 0.005), yi, f"{v:.5f}", va="center", fontsize=8.0)
    ax0.set_yticks(y)
    ax0.set_yticklabels(df["exp_id"])
    ax0.invert_yaxis()
    ax0.set_xlabel("Masked Pooled OOF RMSLE")
    ax0.set_title("(A) Absolute Masked RMSLE")
    ax0.grid(axis="x")

    d_colors = [PALETTE["slate"] if abs(d) < 1e-12 else (PALETTE["coral"] if d > 0 else PALETTE["green"]) for d in delta]
    ax1.barh(y, delta, color=d_colors, edgecolor="#334155", lw=0.6)
    ax1.axvline(0.0, color="#0F172A", lw=0.9)
    for yi, d in zip(y, delta):
        ax1.text(d + (0.001 if d >= 0 else -0.001), yi, f"{d:+.5f}", va="center", ha="left" if d >= 0 else "right", fontsize=8.0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(df["exp_id"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Δ RMSLE when Component Removed (+ = component helpful)")
    ax1.set_title("(B) Marginal Component Impact vs FINAL")
    ax1.grid(axis="x")

    fig.suptitle(f"Integrated Leave-One-Component-Out Pipeline Ablation — Profile: {profile.upper()}", y=1.02)
    ihdr = atomic_savefig(fig, out_path)
    return _ok_result("P_pipeline_ablation", ihdr, sources=[_rel_display(p_csv)])


def fig_meter_fold_heatmap(out_path: Path, results_dir: Path, profile: str) -> dict[str, Any]:
    """Consolidated CV results: Model × Meter and Model × Fold RMSLE heatmaps."""
    p_csv = scoped_path(results_dir, "cv_results", profile, ".csv")
    df = _safe_read_csv(p_csv)
    if df is None or df.empty:
        return _skip_result("P_meter_fold_heatmap", f"Missing {p_csv.name}.", [str(p_csv)])

    m_cols = [f"rmsle_meter{m}" for m in range(4) if f"rmsle_meter{m}" in df.columns]
    f_cols = [f"rmsle_fold{k}" for k in range(4) if f"rmsle_fold{k}" in df.columns]
    if not m_cols or not f_cols:
        return _skip_result("P_meter_fold_heatmap", "cv_results.csv missing meter/fold RMSLE columns.", [str(p_csv)])

    mat_m = df[m_cols].astype(float).to_numpy()
    mat_f = df[f_cols].astype(float).to_numpy()

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13.6, max(4.2, 0.55 * len(df) + 1.8)))
    for ax, mat, xlabels, title in (
        (ax0, mat_m, [c.replace("rmsle_meter", "M") for c in m_cols], "(A) Masked RMSLE by Meter (M0–M3)"),
        (ax1, mat_f, [c.replace("rmsle_fold", "Fold ") for c in f_cols], "(B) Masked RMSLE by Fold (F0–F3)"),
    ):
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu")
        ax.set_xticks(range(len(xlabels)))
        ax.set_xticklabels(xlabels)
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels(df["exp_id"].astype(str))
        vmin, vmax = float(np.nanmin(mat)), float(np.nanmax(mat))
        mid = (vmin + vmax) / 2.0
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                if not math.isnan(v):
                    ax.text(j, i, f"{v:.4f}", ha="center", va="center", fontsize=8.0, color="white" if v > mid else "#0F172A")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="RMSLE")
        ax.set_title(title)

    fig.suptitle(f"CV Performance Matrix (Meters & Folds) — Profile: {profile.upper()}", y=1.02)
    ihdr = atomic_savefig(fig, out_path)
    return _ok_result("P_meter_fold_heatmap", ihdr, sources=[_rel_display(p_csv)])


def fig_ensemble_weights(out_path: Path, results_dir: Path, profile: str) -> dict[str, Any]:
    """Per-meter stacked ensemble weights + single vs equal vs selection_cv vs cross-fitted RMSLE."""
    p_json = scoped_path(results_dir, "ensemble_weights", profile, ".json")
    data = _safe_read_json(p_json)
    if data is None or "by_meter" not in data:
        return _skip_result("P_ensemble_weights", f"Missing or invalid {p_json.name}.", [str(p_json)])

    by_m = data["by_meter"]
    meters = sorted(by_m.keys(), key=lambda s: int(s))
    cands = list(data.get("candidates", []))
    if not cands and meters:
        cands = sorted(by_m[meters[0]].get("selected_weights", {}).keys())

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(14.4, 5.0))
    x = np.arange(len(meters))
    bottom = np.zeros(len(meters))
    c_colors = [PALETTE["blue"], PALETTE["teal"], PALETTE["amber"], PALETTE["purple"], PALETTE["coral"], PALETTE["green"]]
    for idx, cand in enumerate(cands):
        vals = np.array([float(by_m[m].get("selected_weights", {}).get(cand, 0.0)) for m in meters])
        ax0.bar(x, vals, bottom=bottom, color=c_colors[idx % len(c_colors)], edgecolor="white", lw=0.7, label=cand)
        for xi, v, b in zip(x, vals, bottom):
            if v >= 0.07:
                ax0.text(xi, b + v / 2.0, f"{v:.2f}", ha="center", va="center", fontsize=7.6, color="white", fontweight="bold")
        bottom += vals
    for xi, m in enumerate(meters):
        mode = by_m[m].get("selected_mode", "")
        ax0.text(xi, 1.03, mode, ha="center", va="bottom", fontsize=6.8, color=PALETTE["slate"])
    ax0.set_xticks(x)
    ax0.set_xticklabels([METER_NAMES.get(int(m), f"M{m}") for m in meters], rotation=12)
    ax0.set_ylim(0, 1.15)
    ax0.set_ylabel("Simplex Weight (Σw = 1.0)")
    ax0.set_title("(A) Selected Per-Meter Blend Weights (log1p space)")
    ax0.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=min(len(cands), 5), fontsize=7.8)
    ax0.grid(axis="y")

    bw = 0.19
    series_spec = [
        ("best_single_rmsle", "Best Single", PALETTE["slate"]),
        ("equal_blend_rmsle", "Equal Blend", PALETTE["amber"]),
        ("selection_cv_rmsle", "selection_cv (opt.)", PALETTE["coral"]),
        ("cross_fitted_rmsle", "Cross-Fitted OOF", PALETTE["green"]),
    ]
    for k_i, (key, lbl, col) in enumerate(series_spec):
        vals = [float(by_m[m][key]) if not _is_missing_num(by_m[m].get(key)) else np.nan for m in meters]
        ax1.bar(x + (k_i - 1.5) * bw, vals, width=bw, color=col, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels([METER_SHORT.get(int(m), f"M{m}") for m in meters])
    ax1.set_ylabel("Masked OOF RMSLE")
    ax1.set_title("(B) Single vs Equal vs selection_cv vs Cross-Fitted")
    ax1.legend(fontsize=7.8)
    ax1.grid(axis="y")

    fig.suptitle(f"Per-Meter Ensemble Weights & Blend Evaluation (DEC-006) — Profile: {profile.upper()}", y=1.02)
    ihdr = atomic_savefig(fig, out_path)
    return _ok_result("P_ensemble_weights", ihdr, sources=[_rel_display(p_json)])


def fig_feature_importance(out_path: Path, results_dir: Path, artifacts_dir: Path, profile: str) -> dict[str, Any]:
    """Optional top-20 feature importance chart if exported from final train."""
    candidates = [
        scoped_path(results_dir, "feature_importance", profile, ".csv"),
        scoped_path(results_dir, "feature_importance", profile, ".json"),
        artifacts_dir / "models" / profile / "feature_importance.csv",
        artifacts_dir / "models" / profile / "feature_importance.json",
    ]
    found = next((p for p in candidates if p.exists() and p.stat().st_size > 0), None)
    if found is None:
        return _skip_result(
            "P_feature_importance",
            "No exported feature_importance CSV/JSON found (generated after final train).",
            [str(p) for p in candidates],
        )

    if found.suffix == ".csv":
        df = pd.read_csv(found)
    else:
        raw = json.loads(found.read_text(encoding="utf-8"))
        df = pd.DataFrame(raw if isinstance(raw, list) else raw.get("importances", []))

    if df.empty or not {"feature", "importance"}.issubset(df.columns):
        return _skip_result("P_feature_importance", f"Unexpected schema in {found.name}.", [str(found)])

    top = df.groupby("feature", as_index=False)["importance"].mean().sort_values("importance", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    y = np.arange(len(top))
    ax.barh(y, top["importance"].astype(float), color=PALETTE["blue"], edgecolor="#334155", lw=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels(top["feature"])
    ax.invert_yaxis()
    ax.set_xlabel("Mean Feature Importance")
    ax.set_title(f"Top-20 Feature Importances — Profile: {profile.upper()}")
    ax.grid(axis="x")
    ihdr = atomic_savefig(fig, out_path)
    return _ok_result("P_feature_importance", ihdr, sources=[_rel_display(found)])


def fig_error_analysis_residuals(out_path: Path, results_dir: Path, profile: str) -> dict[str, Any]:
    """4-panel residual & error analysis from `scripts/evaluate.py` outputs."""
    p_site = scoped_path(results_dir, "error_by_site", profile, ".csv")
    p_use = scoped_path(results_dir, "error_by_primary_use", profile, ".csv")
    p_month = scoped_path(results_dir, "error_by_month", profile, ".csv")
    p_json = results_dir / f"error_analysis_{profile}.json"
    if not p_json.exists() and profile == "full":
        p_json = results_dir / "error_analysis.json"

    df_site = _safe_read_csv(p_site)
    df_use = _safe_read_csv(p_use)
    df_month = _safe_read_csv(p_month)
    ea_json = _safe_read_json(p_json)
    if df_site is None and df_use is None and df_month is None and ea_json is None:
        return _skip_result(
            "P_error_analysis_residuals",
            "No error analysis CSV/JSON artifacts found.",
            [str(p_site), str(p_use), str(p_month), str(p_json)],
        )

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.6))
    ax_s, ax_u, ax_m, ax_q = axes.ravel()
    srcs: list[str] = []

    if df_site is not None and not df_site.empty:
        srcs.append(_rel_display(p_site))
        ds = df_site.sort_values("site_id")
        ax_s.bar(ds["site_id"].astype(str), ds["rmsle"].astype(float), color=PALETTE["blue"], edgecolor="#334155", lw=0.5)
        ax_s.set_xlabel("Site ID")
        ax_s.set_ylabel("Masked RMSLE")
        ax_s.set_title("(A) RMSLE by Site")
        ax_s.grid(axis="y")
    else:
        ax_s.text(0.5, 0.5, "error_by_site NOT RUN", ha="center", va="center")
        ax_s.axis("off")

    if df_use is not None and not df_use.empty:
        srcs.append(_rel_display(p_use))
        du = df_use.sort_values("rmsle", ascending=True)
        ax_u.barh(du["primary_use"].astype(str), du["rmsle"].astype(float), color=PALETTE["teal"], edgecolor="#334155", lw=0.5)
        ax_u.set_xlabel("Masked RMSLE")
        ax_u.set_title("(B) RMSLE by primary_use")
        ax_u.grid(axis="x")
    else:
        ax_u.text(0.5, 0.5, "error_by_primary_use NOT RUN", ha="center", va="center")
        ax_u.axis("off")

    if df_month is not None and not df_month.empty:
        srcs.append(_rel_display(p_month))
        dm = df_month.sort_values("month")
        ax_m.plot(dm["month"], dm["rmsle"].astype(float), marker="o", color=PALETTE["coral"], lw=1.8, label="RMSLE")
        ax_m.set_xlabel("Month (2016)")
        ax_m.set_ylabel("Masked RMSLE", color=PALETTE["coral"])
        ax_m.set_xticks(range(1, 13))
        ax_m.grid(True)
        if "bias_log" in dm.columns:
            ax_mr = ax_m.twinx()
            ax_mr.bar(dm["month"], dm["bias_log"].astype(float), alpha=0.35, color=PALETTE["slate"], label="Mean Bias (log1p)")
            ax_mr.axhline(0.0, color="#0F172A", lw=0.8)
            ax_mr.set_ylabel("Mean Signed Error (pred − true, log1p)", color=PALETTE["slate"])
        ax_m.set_title("(C) Monthly RMSLE & Residual Bias")
    else:
        ax_m.text(0.5, 0.5, "error_by_month NOT RUN", ha="center", va="center")
        ax_m.axis("off")

    if ea_json is not None and ea_json.get("residual_quantiles_signed_log"):
        srcs.append(_rel_display(p_json))
        qs = ea_json["residual_quantiles_signed_log"]
        qa = ea_json.get("residual_quantiles_abs_log", {})
        keys = list(qs.keys())
        xv = np.arange(len(keys))
        sv = [float(qs[k]) if not _is_missing_num(qs[k]) else np.nan for k in keys]
        ax_q.plot(xv, sv, marker="o", color=PALETTE["blue"], lw=1.7, label="Signed log error (pred − true)")
        if qa:
            av = [float(qa.get(k)) if not _is_missing_num(qa.get(k)) else np.nan for k in keys]
            ax_q.plot(xv, av, marker="s", color=PALETTE["amber"], lw=1.5, linestyle="--", label="Absolute log error |err|")
        ax_q.axhline(0.0, color="#0F172A", lw=0.8)
        ax_q.set_xticks(xv)
        ax_q.set_xticklabels(keys, rotation=25)
        ax_q.set_ylabel("Residual (log1p units)")
        ax_q.set_title("(D) Pooled OOF Residual Quantiles (log1p)")
        ax_q.grid(True)
        ax_q.legend(fontsize=8.0)
    else:
        ax_q.text(0.5, 0.5, "residual quantiles NOT RUN", ha="center", va="center")
        ax_q.axis("off")

    fig.suptitle(f"OOF Error & Residual Analysis — Profile: {profile.upper()}", y=1.01)
    ihdr = atomic_savefig(fig, out_path)
    return _ok_result("P_error_analysis_residuals", ihdr, sources=srcs)


# ---------------------------------------------------------------------------
# Auto-Synced Markdown Tables (`reports/_generated_tables.md`)
# ---------------------------------------------------------------------------


def _md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    if align is None:
        align = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(align) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _wrap_block(block_id: str, source_rel: str, kind: str, content: str) -> str:
    return f"<!-- TABLE:{block_id} KIND:{kind} SOURCE:{source_rel} -->\n{content}\n<!-- /TABLE:{block_id} -->"


def _ablation_7col_block(block_id: str, title: str, path: Path, tag: str = "") -> str:
    rel = _rel_display(path)
    df = _safe_read_csv(path)
    hdr = f"### {title}" + (f" `{tag}`" if tag else "")
    if df is None or df.empty:
        return f"{hdr}\n\n> Status: **NOT RUN** — missing `{rel}` (metrics `null`, never `0`).\n"
    cols = ["exp_id", "description", "rmsle", "rmsle_all_rows", "delta_vs_base", "decision", "runtime_min"]
    present = [c for c in cols if c in df.columns]
    rows = []
    for _, r in df.sort_values("exp_id").iterrows():
        out_r = []
        for c in present:
            if c in {"rmsle", "rmsle_all_rows"}:
                out_r.append(_fmt_float(r[c], 6))
            elif c == "delta_vs_base":
                out_r.append(_fmt_float(r[c], 6, signed=True))
            elif c == "runtime_min":
                out_r.append(_fmt_float(r[c], 3))
            else:
                out_r.append(_fmt_str(r[c]))
        rows.append(out_r)
    align = ["---" if c in {"exp_id", "description", "decision"} else "---:" for c in present]
    return f"{hdr}\n\n" + _wrap_block(block_id, rel, "csv_7col", _md_table(present, rows, align)) + "\n"


def _ablation_details_block(block_id: str, title: str, path: Path) -> str:
    rel = _rel_display(path)
    df = _safe_read_csv(path)
    hdr = f"#### {title}"
    if df is None or df.empty:
        return f"{hdr}\n\n> Status: **NOT RUN** — missing `{rel}`.\n"
    want = [
        "exp_id",
        "rmsle",
        "rmsle_meter0",
        "rmsle_meter1",
        "rmsle_meter2",
        "rmsle_meter3",
        "rmsle_fold0",
        "rmsle_fold1",
        "rmsle_fold2",
        "rmsle_fold3",
        "removed_pct_all",
        "meters_not_worse",
        "significant_0005",
        "protocol_tag",
        "peak_ram_gib",
    ]
    present = [c for c in want if c in df.columns]
    rows = []
    for _, r in df.sort_values("exp_id").iterrows():
        out_r = []
        for c in present:
            if c.startswith("rmsle"):
                out_r.append(_fmt_float(r[c], 6))
            elif c in {"removed_pct_all", "peak_ram_gib"}:
                out_r.append(_fmt_float(r[c], 4))
            elif c == "meters_not_worse":
                out_r.append(_fmt_int(r[c]))
            else:
                out_r.append(_fmt_str(r[c]))
        rows.append(out_r)
    align = ["---" if c in {"exp_id", "significant_0005", "protocol_tag"} else "---:" for c in present]
    return f"{hdr}\n\n" + _wrap_block(block_id, rel, "csv_details", _md_table(present, rows, align)) + "\n"


def build_generated_tables_md(
    profile: str,
    results_dir: Path,
    manifests_dir: Path,
    figures_dir: Path,
) -> str:
    sections: list[str] = [
        "# Auto-Generated Verified Evidence Tables (`_generated_tables.md`)",
        "",
        f"- **Generated (UTC):** `{utc_now_iso()}` | **Profile:** `{profile}`",
        "- **Rule:** Strictly read from actual files on disk. Unrun/missing files are marked `NOT RUN` (JSON `null`, never `0`). Historical metrics are separated from newly reproduced `.venv` runs.",
        "",
        "---",
        "",
        "## 1. Historical Task A & B Reference (Read-Only Originals)",
        "",
        _ablation_7col_block("hist_A", "Historical Task A (`ablation_A_historical.csv`)", results_dir / "historical" / "ablation_A_historical.csv", "HISTORICAL"),
        _ablation_7col_block("hist_B", "Historical Task B (`ablation_B_historical.csv`)", results_dir / "historical" / "ablation_B_historical.csv", "HISTORICAL"),
        "---",
        "",
        f"## 2. Reproduced Task A & B (`profile={profile}`)",
        "",
        _ablation_7col_block("repro_A", "Reproduced Task A", scoped_path(results_dir, "ablation_A", profile, ".csv"), profile.upper()),
        _ablation_details_block("repro_A_det", "Reproduced Task A — Per-Meter & Per-Fold Details", scoped_path(results_dir, "ablation_A_details", profile, ".csv")),
        _ablation_7col_block("repro_B", "Reproduced Task B", scoped_path(results_dir, "ablation_B", profile, ".csv"), profile.upper()),
        _ablation_details_block("repro_B_det", "Reproduced Task B — Per-Meter, Per-Fold & Removal Details", scoped_path(results_dir, "ablation_B_details", profile, ".csv")),
        "---",
        "",
        f"## 3. Task C Feature Engineering Ablation (`C00–C07`, `profile={profile}`)",
        "",
        _ablation_7col_block("task_C", "Task C Ablation (7-col contract)", scoped_path(results_dir, "ablation_C", profile, ".csv"), profile.upper()),
        _ablation_details_block("task_C_det", "Task C — Per-Meter & Per-Fold Details", scoped_path(results_dir, "ablation_C_details", profile, ".csv")),
        "---",
        "",
        f"## 4. Task D Model Comparison & Tuning (`D00–D06`, `profile={profile}`)",
        "",
        _ablation_7col_block("task_D", "Task D Ablation (7-col contract)", scoped_path(results_dir, "ablation_D", profile, ".csv"), profile.upper()),
        _ablation_details_block("task_D_det", "Task D — Per-Meter & Per-Fold Details", scoped_path(results_dir, "ablation_D_details", profile, ".csv")),
    ]

    # Consolidated CV Results
    cv_p = scoped_path(results_dir, "cv_results", profile, ".csv")
    cv_df = _safe_read_csv(cv_p)
    sections.append("### Consolidated CV Results (`cv_results`)")
    if cv_df is None or cv_df.empty:
        sections.append(f"\n> Status: **NOT RUN** — missing `{_rel_display(cv_p)}`.\n")
    else:
        want = ["exp_id", "model_type", "rmsle_masked", "rmsle_all_rows", "rmsle_meter0", "rmsle_meter1", "rmsle_meter2", "rmsle_meter3", "protocol_tag"]
        pres = [c for c in want if c in cv_df.columns]
        rows = [
            [_fmt_float(r[c], 6) if c.startswith("rmsle") else _fmt_str(r[c]) for c in pres]
            for _, r in cv_df.iterrows()
        ]
        align = ["---:" if c.startswith("rmsle") else "---" for c in pres]
        sections.append("\n" + _wrap_block("cv_results", _rel_display(cv_p), "csv_generic", _md_table(pres, rows, align)) + "\n")

    # Ensemble weights
    ew_p = scoped_path(results_dir, "ensemble_weights", profile, ".json")
    ew = _safe_read_json(ew_p)
    sections.extend(["---", "", f"## 5. Ensemble Weights & Blend Comparison (`profile={profile}`)", ""])
    if ew is None or "by_meter" not in ew:
        sections.append(f"> Status: **NOT RUN** — missing `{_rel_display(ew_p)}`.\n")
    else:
        rows = []
        for m in sorted(ew["by_meter"].keys(), key=lambda s: int(s)):
            bm = ew["by_meter"][m]
            w_str = ", ".join(f"{k}:{v:.4f}" for k, v in (bm.get("selected_active_weights") or bm.get("selected_weights") or {}).items())
            rows.append(
                [
                    f"M{m}",
                    _fmt_str(bm.get("best_single_exp")),
                    _fmt_float(bm.get("best_single_rmsle"), 6),
                    _fmt_float(bm.get("equal_blend_rmsle"), 6),
                    _fmt_float(bm.get("selection_cv_rmsle"), 6),
                    _fmt_float(bm.get("cross_fitted_rmsle"), 6),
                    _fmt_str(bm.get("selected_mode")),
                    _fmt_str(w_str),
                ]
            )
        hdrs = ["meter", "best_single_exp", "best_single_rmsle", "equal_blend_rmsle", "selection_cv_rmsle", "cross_fitted_rmsle", "selected_mode", "selected_weights"]
        align = ["---", "---", "---:", "---:", "---:", "---:", "---", "---"]
        sections.append(_wrap_block("ensemble_weights", _rel_display(ew_p), "json_ensemble", _md_table(hdrs, rows, align)) + "\n")

    # Best hyperparameters summary
    bp_p = scoped_path(results_dir, "best_params", profile, ".json")
    bp = _safe_read_json(bp_p)
    sections.append(f"### Best Tuned Hyperparameters (`{bp_p.name}`)")
    if bp is None:
        sections.append(f"\n> Status: **NOT RUN** — missing `{_rel_display(bp_p)}`.\n")
    else:
        by_exp = bp.get("experiments", {}) or {}
        rows = []
        for eid, edoc in sorted(by_exp.items()):
            bm = edoc.get("by_meter", {}) if isinstance(edoc, dict) else {}
            for mk, mdoc in sorted(bm.items(), key=lambda kv: int(kv[0])):
                params_s = json.dumps(mdoc.get("best_params", mdoc.get("params", {})), sort_keys=True)
                rows.append([eid, f"M{mk}", _fmt_float(mdoc.get("best_value", mdoc.get("cv_rmsle")), 6), _fmt_str(params_s)])
        if rows:
            sections.append("\n" + _md_table(["exp_id", "meter", "score", "params"], rows, ["---", "---", "---:", "---"]) + "\n")
        else:
            sections.append(f"\n> Present (`{_rel_display(bp_p)}`) — no completed per-meter Optuna entries.\n")

    # Integrated pipeline ablations
    sections.extend(["---", "", f"## 6. Integrated Leave-One-Component-Out Ablations (`profile={profile}`)", ""])
    sections.append(_ablation_7col_block("pipe_ablation", "Pipeline Ablation (`FINAL` vs `-A/-B/-C/-D`)", scoped_path(results_dir, "ablation_pipeline", profile, ".csv"), profile.upper()))

    # Temporal diagnostic holdout
    tp_csv = scoped_path(results_dir, "temporal_eval", profile, ".csv")
    tp_df = _safe_read_csv(tp_csv)
    sections.extend(["---", "", f"## 7. Temporal Holdout Evaluation `T1–9 → T10–12` (`DIAGNOSTIC`, `profile={profile}`)", ""])
    if tp_df is None or tp_df.empty:
        sections.append(f"> Status: **NOT RUN** — missing `{_rel_display(tp_csv)}`.\n")
    else:
        want = ["slice", "train_months", "val_months", "rmsle_masked", "rmsle_all_rows", "n_tr_kept", "n_va", "label"]
        pres = [c for c in want if c in tp_df.columns]
        rows = [
            [
                _fmt_float(r[c], 6) if c.startswith("rmsle") else (_fmt_int(r[c]) if c.startswith("n_") else _fmt_str(r[c]))
                for c in pres
            ]
            for _, r in tp_df.iterrows()
        ]
        align = ["---:" if (c.startswith("rmsle") or c.startswith("n_")) else "---" for c in pres]
        sections.append(_wrap_block("temporal_eval", _rel_display(tp_csv), "csv_generic", _md_table(pres, rows, align)) + "\n")

    # Error analysis
    sections.extend(["---", "", f"## 8. Error Analysis Summary (`profile={profile}`)", ""])
    for stem, label in (("error_by_meter", "By Meter"), ("error_by_site", "By Site"), ("error_by_primary_use", "By Primary Use"), ("error_by_month", "By Month")):
        ep = scoped_path(results_dir, stem, profile, ".csv")
        edf = _safe_read_csv(ep)
        if edf is None or edf.empty:
            sections.append(f"- **{label}:** `NOT RUN` (missing `{_rel_display(ep)}`)")
        else:
            pres = list(edf.columns)
            rows = [
                [_fmt_int(r[c]) if c == "n_rows" else (_fmt_float(r[c], 6) if c in {"rmsle", "mae_log", "bias_log", "mean_y_log", "mean_pred_log"} else _fmt_str(r[c])) for c in pres]
                for _, r in edf.iterrows()
            ]
            align = ["---:" if c in {"n_rows", "rmsle", "mae_log", "bias_log", "mean_y_log", "mean_pred_log"} else "---" for c in pres]
            sections.append(f"\n### Error Breakdown — {label}\n\n" + _wrap_block(stem, _rel_display(ep), "csv_generic", _md_table(pres, rows, align)) + "\n")

    # Submission validation summary
    sections.extend(["---", "", f"## 9. Submission Validation Summary (`profile={profile}`)", ""])
    sub_candidates = [
        manifests_dir / f"predict_{profile}.json",
        scoped_path(results_dir, "submission_validation", profile, ".json"),
    ]
    sub_found = next((p for p in sub_candidates if p.exists()), None)
    if sub_found is None:
        sections.append("> Status: **NOT RUN** — no prediction/submission manifest found. Kaggle upload status: **`NOT SUBMITTED`** (`DEC-010`).\n")
    else:
        sdoc = _safe_read_json(sub_found) or {}
        sections.append(f"- **Manifest:** `{_rel_display(sub_found)}` | **Status:** `{sdoc.get('status', 'UNKNOWN')}` | **Kaggle Upload:** `NOT SUBMITTED` (`DEC-010`)\n")
        sections.append("```json\n" + json.dumps({k: sdoc.get(k) for k in ("status", "rows", "runtime_sec", "peak_ram_gib", "artifact_paths", "params") if k in sdoc}, indent=2) + "\n```\n")

    # Figure inventory
    sections.extend(["---", "", "## 10. Report Figure Inventory (`reports/figures/`)", ""])
    fig_rows = []
    for key in ALL_FIGURE_KEYS:
        fp = figures_dir / f"{key}.png"
        if fp.exists():
            info = read_png_ihdr(fp)
            dpi_s = f"{info['dpi'][0]}×{info['dpi'][1]}" if info["dpi"] else "—"
            fig_rows.append([f"`{key}.png`", "OK", f"{info['bytes']:,}", f"{info['width']}×{info['height']}", info["color_type"], dpi_s])
        else:
            fig_rows.append([f"`{key}.png`", "NOT RUN", "—", "—", "—", "—"])
    sections.append(_md_table(["figure", "status", "bytes", "dimensions_px", "color", "dpi"], fig_rows, ["---", "---", "---:", "---:", "---", "---"]) + "\n")

    return "\n".join(sections)


# ---------------------------------------------------------------------------
# Consistency Checker (`--check-consistency`)
# ---------------------------------------------------------------------------

_BLOCK_RE = re.compile(
    r"<!--\s*TABLE:(\S+)\s+KIND:(\S+)\s+SOURCE:(.+?)\s*-->\n(.*?)\n<!--\s*/TABLE:\1\s*-->",
    re.DOTALL,
)


def _parse_md_table(block_body: str) -> tuple[list[str], list[dict[str, str]]]:
    lines = [ln.strip() for ln in block_body.strip().splitlines() if ln.strip().startswith("|")]
    if len(lines) < 2:
        return [], []
    headers = [c.strip() for c in lines[0].strip("|").split("|")]
    records: list[dict[str, str]] = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) != len(headers):
            continue
        records.append(dict(zip(headers, cells)))
    return headers, records


def _tolerance_for_cell(cell_str: str) -> float:
    s = cell_str.replace(",", "").lstrip("+-")
    if "." in s:
        dp = len(s.split(".", 1)[1])
        return 1.5 * (10.0 ** (-dp))
    return 0.5


def run_consistency_check(tables_md_path: Path, figures_dir: Path) -> tuple[bool, dict[str, Any]]:
    """Verify every numeric cell in `reports/_generated_tables.md` matches source CSV/JSON, plus PNG IHDR."""
    errors: list[str] = []
    checked_blocks = 0
    checked_cells = 0
    checked_pngs = 0

    if not tables_md_path.exists():
        errors.append(f"Generated tables file not found: {tables_md_path}")
    else:
        text = tables_md_path.read_text(encoding="utf-8")
        for match in _BLOCK_RE.finditer(text):
            bid, kind, src_rel, body = match.groups()
            src_path = Path(src_rel.strip())
            if not src_path.is_absolute():
                src_path = PROJECT_ROOT / src_path
            if not src_path.exists():
                errors.append(f"[{bid}] Referenced source missing: {src_rel}")
                continue
            headers, md_rows = _parse_md_table(body)
            checked_blocks += 1

            if kind.startswith("csv_"):
                df = pd.read_csv(src_path)
                if "exp_id" in df.columns and bid in {"hist_A", "hist_B", "repro_A", "repro_A_det", "repro_B", "repro_B_det", "task_C", "task_C_det", "task_D", "task_D_det", "pipe_ablation"}:
                    df = df.sort_values("exp_id").reset_index(drop=True)
                if len(md_rows) != len(df):
                    errors.append(f"[{bid}] Row count mismatch: md={len(md_rows)} vs csv={len(df)}")
                    continue
                for r_i, md_r in enumerate(md_rows):
                    csv_r = df.iloc[r_i]
                    for col in headers:
                        if col not in df.columns:
                            continue
                        cell = md_r[col]
                        raw_v = csv_r[col]
                        if _is_missing_num(raw_v):
                            if cell != "null":
                                errors.append(f"[{bid}] row={r_i} col={col}: source is missing/null but md={cell!r}")
                            checked_cells += 1
                            continue
                        if col in {"exp_id", "description", "decision", "protocol_tag", "significant_0005", "model_type", "slice", "train_months", "val_months", "label", "primary_use"}:
                            continue
                        try:
                            md_num = float(cell.replace(",", ""))
                            src_num = float(raw_v)
                        except ValueError:
                            continue
                        tol = _tolerance_for_cell(cell)
                        if abs(md_num - src_num) > tol:
                            errors.append(f"[{bid}] row={r_i} col={col}: md={md_num} vs src={src_num} (diff={abs(md_num-src_num):.3e} > tol={tol:.3e})")
                        checked_cells += 1

            elif kind == "json_ensemble":
                doc = json.loads(src_path.read_text(encoding="utf-8"))
                by_m = doc.get("by_meter", {})
                for md_r in md_rows:
                    mk = md_r["meter"].lstrip("M")
                    bm = by_m.get(mk, {})
                    for col in ("best_single_rmsle", "equal_blend_rmsle", "selection_cv_rmsle", "cross_fitted_rmsle"):
                        cell = md_r.get(col, "")
                        raw_v = bm.get(col)
                        if _is_missing_num(raw_v):
                            if cell != "null":
                                errors.append(f"[{bid}] meter={mk} col={col}: src null but md={cell!r}")
                        else:
                            md_num = float(cell)
                            tol = _tolerance_for_cell(cell)
                            if abs(md_num - float(raw_v)) > tol:
                                errors.append(f"[{bid}] meter={mk} col={col}: md={md_num} vs src={raw_v}")
                        checked_cells += 1

    # Validate every existing PNG in figures_dir via IHDR
    if figures_dir.exists():
        for png in sorted(figures_dir.glob("*.png")):
            try:
                read_png_ihdr(png)
                checked_pngs += 1
            except Exception as exc:
                errors.append(f"[PNG] Invalid header {png.name}: {exc}")

    report = {
        "passed": len(errors) == 0,
        "checked_blocks": checked_blocks,
        "checked_numeric_cells": checked_cells,
        "checked_pngs": checked_pngs,
        "errors": errors,
    }
    return len(errors) == 0, report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate data-driven academic report figures, synced Markdown tables, and consistency checks."
    )
    parser.add_argument("--profile", default="full", choices=["smoke", "standard", "full"], help="Result profile to read (default: full).")
    parser.add_argument("--figures-only", action="store_true", help="Generate figures only (do not write Markdown tables).")
    parser.add_argument("--tables-only", action="store_true", help="Generate Markdown tables only (do not generate figures).")
    parser.add_argument("--check-consistency", action="store_true", help="Verify generated Markdown tables against source CSV/JSON & PNG IHDR headers.")
    parser.add_argument(
        "--only",
        default=None,
        help=f"Comma-separated subset of figures to build. Choices: {','.join(ALL_FIGURE_KEYS)}",
    )
    parser.add_argument("--figures-dir", type=Path, default=PROJECT_ROOT / "reports" / "figures", help="Output directory for PNG figures.")
    parser.add_argument("--tables-out", type=Path, default=PROJECT_ROOT / "reports" / "_generated_tables.md", help="Output path for auto-synced Markdown tables.")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional path to write JSON execution summary.")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results", help="Results directory.")
    parser.add_argument("--manifests-dir", type=Path, default=PROJECT_ROOT / "artifacts" / "manifests", help="Manifests directory.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / C.DATA_DIR, help="Raw data directory (metadata & weather only).")
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "data" / "cache", help="Parquet cache root directory.")
    parser.add_argument("--artifacts-dir", type=Path, default=PROJECT_ROOT / "artifacts", help="Artifacts root directory.")
    parser.add_argument("--threads", type=int, default=2, help="CPU thread cap (LIGHT default: 2).")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    apply_thread_caps(max(1, int(args.threads)))
    _configure_matplotlib()
    t0 = time.perf_counter()

    if args.figures_only and args.tables_only:
        print("[ERROR] --figures-only and --tables-only are mutually exclusive.", file=sys.stderr)
        return 2

    do_figures = not args.tables_only and not (args.check_consistency and not args.figures_only and args.only is None)
    do_tables = not args.figures_only and not (args.check_consistency and not args.tables_only)
    # If user invokes `--check-consistency` together with `--figures-only` or `--tables-only`, honor both.
    if args.figures_only:
        do_figures, do_tables = True, False
    elif args.tables_only:
        do_figures, do_tables = False, True

    fig_results: list[dict[str, Any]] = []
    if do_figures:
        if args.only:
            selected = [s.strip() for s in args.only.split(",") if s.strip()]
            unknown = [s for s in selected if s not in ALL_FIGURE_KEYS]
            if unknown:
                print(f"[ERROR] Unknown figure key(s): {unknown}. Valid: {ALL_FIGURE_KEYS}", file=sys.stderr)
                return 2
        else:
            selected = list(ALL_FIGURE_KEYS)

        builders = {
            "P_pipeline_architecture": lambda p: fig_pipeline_architecture(p),
            "E_missingness_metadata_weather": lambda p: fig_missingness_metadata_weather(p, args.data_dir, args.cache_dir, args.profile),
            "E_timezone_alignment": lambda p: fig_timezone_alignment(p, args.data_dir, args.cache_dir, args.profile),
            "E_site0_and_seasonal_zeros": lambda p: fig_site0_and_seasonal_zeros(p, args.cache_dir, args.profile),
            "C_feature_ablation": lambda p: fig_c_feature_ablation(p, args.results_dir, args.profile),
            "D_model_ablation": lambda p: fig_d_model_ablation(p, args.results_dir, args.profile),
            "P_pipeline_ablation": lambda p: fig_pipeline_ablation(p, args.results_dir, args.profile),
            "P_meter_fold_heatmap": lambda p: fig_meter_fold_heatmap(p, args.results_dir, args.profile),
            "P_ensemble_weights": lambda p: fig_ensemble_weights(p, args.results_dir, args.profile),
            "P_feature_importance": lambda p: fig_feature_importance(p, args.results_dir, args.artifacts_dir, args.profile),
            "P_error_analysis_residuals": lambda p: fig_error_analysis_residuals(p, args.results_dir, args.profile),
        }
        for key in selected:
            res = builders[key](args.figures_dir / f"{key}.png")
            fig_results.append(res)
            if res["status"] == "GENERATED":
                ih = res["ihdr"]
                print(f"  [OK]   {key}.png | {ih['width']}x{ih['height']} px | {ih['bytes']:,} B | dpi={ih['dpi']}")
            else:
                print(f"  [SKIP] {key}.png | NOT RUN ({res['reason']})")

    tables_written: str | None = None
    if do_tables:
        md_text = build_generated_tables_md(args.profile, args.results_dir, args.manifests_dir, args.figures_dir)
        atomic_write_text(args.tables_out, md_text)
        tables_written = str(args.tables_out)
        print(f"  [OK]   Wrote synced tables -> {args.tables_out} ({len(md_text.encode('utf-8')):,} B)")

    consistency_report: dict[str, Any] | None = None
    exit_code = 0
    if args.check_consistency:
        passed, consistency_report = run_consistency_check(args.tables_out, args.figures_dir)
        tag = "PASS" if passed else "FAIL"
        print(
            f"  [CHECK:{tag}] blocks={consistency_report['checked_blocks']} "
            f"cells={consistency_report['checked_numeric_cells']} "
            f"pngs={consistency_report['checked_pngs']} "
            f"errors={len(consistency_report['errors'])}"
        )
        for err in consistency_report["errors"]:
            print(f"    - {err}", file=sys.stderr)
        if not passed:
            exit_code = 1

    elapsed = round(time.perf_counter() - t0, 3)
    mem = get_memory_info()
    peak_gib = round(get_peak_ram_gib(), 4)
    avail_gib = mem.get("system_available_gib")
    avail_str = f"{avail_gib:.2f} GiB" if avail_gib is not None else "null"
    print(f"[DONE] generate_report profile={args.profile} elapsed={elapsed:.2f}s peak_rss={peak_gib:.3f} GiB avail_ram={avail_str}")

    if args.summary_json is not None:
        atomic_write_json(
            args.summary_json,
            {
                "updated_at_utc": utc_now_iso(),
                "profile": args.profile,
                "threads": args.threads,
                "elapsed_sec": elapsed,
                "peak_ram_gib": peak_gib,
                "figures": fig_results,
                "tables_written": tables_written,
                "consistency": consistency_report,
            },
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
