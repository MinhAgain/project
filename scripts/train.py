"""Full-2016 per-meter model training & frozen preprocessor artifact builder.

Usage:
    python -m scripts.train --profile smoke
    python -m scripts.train --profile full --resume
    python -m scripts.train --profile full --meters 0,1,2,3 --iter-scale 1.15 --resume

Wraps `src.pipeline.train_full_all_meters` with `HeavyJobLock`, thread caps,
locked B05 cleaning (zero Hampel, DEC-013), frozen `FeatureBuilder` checks
(`is_frozen_ is True`, DEC-007), fixed full-2016 tree counts (DEC-009, zero
validation/test label usage), and deterministic 256-row reload parity
verification (`max_abs_diff <= 1e-6`).
"""

from __future__ import annotations

import argparse
import sys

from src.pipeline import (
    DEFAULT_FULL_ITER_SCALE,
    parse_meters_arg,
    resolve_path,
    resolve_threads,
    train_full_all_meters,
)
from src.utils import (
    apply_thread_caps,
    format_memory_info,
    heavy_job_lock,
    load_config,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train full-2016 per-meter models and freeze inference artifacts."
    )
    parser.add_argument(
        "--profile",
        required=True,
        choices=["smoke", "standard", "full"],
        help="Execution profile (selects configs/<profile>.yaml).",
    )
    parser.add_argument(
        "--meters",
        default=None,
        help="Comma-separated meter IDs subset of 0,1,2,3 (default: profile config).",
    )
    parser.add_argument(
        "--iter-scale",
        type=float,
        default=DEFAULT_FULL_ITER_SCALE,
        help=(
            f"Multiplier applied to mean CV fold best_iteration for full-2016 fixed training "
            f"(DEC-009; default: {DEFAULT_FULL_ITER_SCALE:.2f})."
        ),
    )
    parser.add_argument(
        "--best-params",
        default=None,
        help="Optional override path to best_params JSON.",
    )
    parser.add_argument(
        "--ensemble-weights",
        default=None,
        help="Optional override path to ensemble_weights JSON.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Skip meters whose saved artifacts match the current fingerprint.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Retrain all requested meters ignoring existing artifacts.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="CPU thread cap (clamped to profile threads_max_exclusive).",
    )
    parser.add_argument(
        "--lock",
        action="store_true",
        default=False,
        help="Force acquiring logs/.heavy_job.lock even on smoke profile.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.profile)
    prof = str(cfg["profile"])
    n_threads = resolve_threads(cfg, args.threads)
    apply_thread_caps(n_threads)

    meters = parse_meters_arg(args.meters, cfg)
    use_lock = bool(cfg.get("resources", {}).get("require_heavy_lock", True)) or bool(args.lock)
    lock_path = resolve_path(cfg["paths"].get("lock_path", "logs/.heavy_job.lock"))

    with heavy_job_lock(
        owner="ml-eng",
        task_id=f"train:{prof}",
        lock_path=lock_path,
        enabled=use_lock,
    ):
        print(
            f"[scripts.train] Starting full-2016 train | profile={prof} | meters={meters} | "
            f"threads={n_threads} | {format_memory_info()}",
            flush=True,
        )
        res = train_full_all_meters(
            cfg,
            meters=meters,
            threads=n_threads,
            iter_scale=args.iter_scale,
            resume=args.resume,
            force=args.force,
            best_params_path=args.best_params,
            ensemble_weights_path=args.ensemble_weights,
            verbose=True,
        )

    print(
        f"[scripts.train] DONE | profile={prof} | kept={res['total_kept']:,}/{res['total_raw']:,} "
        f"(removed {res['removed_pct']:.2f}%) | runtime={res['runtime_sec']:.1f}s | "
        f"peak_ram={res['peak_ram_gib']:.2f} GiB | manifest={res['manifest_path']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
