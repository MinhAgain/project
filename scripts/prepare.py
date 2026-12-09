"""Prepare and cache deterministic profile datasets as compressed Parquet files.

Usage:
    python -m scripts.prepare --profile smoke [--force]
    python -m scripts.prepare --profile standard [--force]
    python -m scripts.prepare --profile full [--force]

Streams `train.csv` (and `test.csv` when `include_test_subset: true`) in chunks
to keep peak RSS well under the 6.5 GiB budget on 16 GiB RAM machines.
Never performs random row sampling — preserves full contiguous hourly grids per
selected building so Task B outage rules (`dt == 1h`) and time-block CV remain valid.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config as C
from src.common import build_base
from src.data import (
    _canonicalize_timestamp_ns,
    estimate_site_offsets,
    prepare_building,
    prepare_weather,
    validate_building,
    validate_weather,
)
from src.utils import (
    PROJECT_ROOT,
    apply_thread_caps,
    assert_not_protected_path,
    atomic_write_json,
    atomic_write_parquet,
    check_memory_budget,
    code_fingerprint,
    config_hash,
    dataset_fingerprint,
    format_memory_info,
    get_peak_ram_gib,
    heavy_job_lock,
    load_config,
    release_memory,
    utc_now_iso,
)


def _compute_prepare_fingerprint(
    cfg: dict[str, Any],
    data_fp: dict[str, Any],
    code_fp: dict[str, Any],
) -> str:
    payload = {
        "profile": cfg["profile"],
        "data_section": cfg["data"],
        "seed": cfg["resources"]["seed"],
        "dataset_sha256": data_fp["combined_sha256"],
        "code_sha256": code_fp["combined_sha256"],
        "config_sha256": config_hash(cfg),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _scan_train_building_meters(
    train_csv: Path,
    chunk_size: int,
) -> dict[int, set[int]]:
    """Stream (building_id, meter) pair membership from train.csv (<200 MiB RAM)."""
    bldg_meters: dict[int, set[int]] = defaultdict(set)
    for chunk in pd.read_csv(
        train_csv,
        usecols=["building_id", "meter"],
        dtype={"building_id": "int16", "meter": "int8"},
        chunksize=chunk_size,
        engine="c",
    ):
        codes = np.unique(
            chunk["building_id"].to_numpy(dtype=np.int32) * 8
            + chunk["meter"].to_numpy(dtype=np.int32)
        )
        for code in codes:
            ci = int(code)
            bldg_meters[ci >> 3].add(ci & 7)
    return bldg_meters


def select_buildings(
    building_df: pd.DataFrame,
    cfg_data: dict[str, Any],
    bldg_meters: dict[int, set[int]] | None = None,
) -> list[int]:
    """Deterministically select intact buildings per profile (zero random row sampling)."""
    strategy = cfg_data["strategy"]
    if strategy == "all":
        return sorted(int(b) for b in building_df["building_id"].tolist())

    if bldg_meters is None:
        raise ValueError(f"strategy={strategy!r} requires bldg_meters membership map.")

    prioritize = bool(cfg_data.get("prioritize_multi_meter", True))

    def _sort_key(bid: int) -> tuple[int, ...]:
        ms = bldg_meters.get(bid, set())
        if prioritize:
            # Prefer buildings with most meters and rarer meters (M3, M2, M1) first
            return (
                -len(ms),
                -(1 if 3 in ms else 0),
                -(1 if 2 in ms else 0),
                -(1 if 1 in ms else 0),
                -(1 if 0 in ms else 0),
                bid,
            )
        return (bid,)

    selected: list[int] = []
    if strategy == "deterministic_sites":
        sites = [int(s) for s in cfg_data["sites"]]
        per_site = int(cfg_data["buildings_per_site"])
        for sid in sites:
            cand = [
                int(b)
                for b in building_df.loc[building_df["site_id"] == sid, "building_id"].tolist()
            ]
            cand.sort(key=_sort_key)
            selected.extend(cand[:per_site])
    elif strategy == "stratified_by_site":
        frac = float(cfg_data.get("building_fraction", 0.20))
        min_b = int(cfg_data.get("min_buildings_per_site", 6))
        for sid in sorted(int(s) for s in building_df["site_id"].unique()):
            cand = [
                int(b)
                for b in building_df.loc[building_df["site_id"] == sid, "building_id"].tolist()
            ]
            cand.sort(key=_sort_key)
            n_pick = min(len(cand), max(min_b, int(round(len(cand) * frac))))
            selected.extend(cand[:n_pick])
    else:
        raise ValueError(f"Unsupported data.strategy: {strategy!r}")

    return sorted(set(selected))


def _is_cache_valid(
    cache_dir: Path,
    expected_fp: str,
    expected_files: list[str],
) -> tuple[bool, dict[str, Any] | None]:
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.exists():
        return False, None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False, None
    if manifest.get("status") != "PASS":
        return False, manifest
    if manifest.get("fingerprint") != expected_fp:
        return False, manifest
    file_meta = manifest.get("files", {})
    for rel_name in expected_files:
        fp = cache_dir / rel_name
        if not fp.exists():
            return False, manifest
        exp_sz = file_meta.get(rel_name, {}).get("size_bytes")
        if exp_sz is not None and fp.stat().st_size != int(exp_sz):
            return False, manifest
    return True, manifest


def _downcast_chunk_ints(df: pd.DataFrame) -> pd.DataFrame:
    if "building_id" in df.columns:
        df["building_id"] = df["building_id"].astype("int16")
    if "meter" in df.columns:
        df["meter"] = df["meter"].astype("int8")
    if "site_id" in df.columns:
        df["site_id"] = df["site_id"].astype("int8")
    if "square_feet" in df.columns:
        df["square_feet"] = df["square_feet"].astype("int32")
    if "row_id" in df.columns:
        df["row_id"] = df["row_id"].astype("int32")
    return df


def _dir_size_gib(path: Path) -> float:
    total = 0
    if not path.exists():
        return 0.0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total / (1024.0**3)


def prepare_profile(
    profile_or_path: str | Path,
    *,
    force: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run deterministic preparation & Parquet caching for a profile."""
    t0 = time.perf_counter()
    cfg = load_config(profile_or_path)
    profile = str(cfg["profile"])
    res_cfg = cfg["resources"]
    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]

    apply_thread_caps(int(res_cfg.get("threads_light", 2)))

    raw_dir = (PROJECT_ROOT / paths_cfg["raw_dir"]).resolve()
    cache_dir = (PROJECT_ROOT / paths_cfg["cache_dir"]).resolve()
    assert_not_protected_path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    meters = [int(m) for m in data_cfg.get("meters", C.METERS)]
    compression = str(data_cfg.get("parquet_compression", "snappy"))
    train_chunk = int(res_cfg.get("train_chunk_size", 1_000_000))
    test_chunk = int(res_cfg.get("test_chunk_size", 1_000_000))
    soft_gib = float(res_cfg.get("soft_rss_gib", 6.5))
    hard_gib = float(res_cfg.get("hard_rss_gib", 9.5))
    include_test = bool(data_cfg.get("include_test_subset", False))

    data_fp = dataset_fingerprint(raw_dir)
    code_fp = code_fingerprint(
        only_files=["config.py", "common.py", "data.py", "utils.py"],
        extra_files=[PROJECT_ROOT / "scripts" / "prepare.py"],
    )
    prep_fp = _compute_prepare_fingerprint(cfg, data_fp, code_fp)

    expected_files = [
        "weather_raw.parquet",
        "building_raw.parquet",
        "weather_prepared.parquet",
        "building_prepared.parquet",
        "selected_buildings.json",
    ] + [f"train_base_a09_m{m}.parquet" for m in meters]
    if include_test:
        expected_files.append("test_subset.parquet")

    if not force and not bool(data_cfg.get("force_rebuild", False)):
        valid, existing = _is_cache_valid(cache_dir, prep_fp, expected_files)
        if valid and existing is not None:
            if verbose:
                print(
                    f"[prepare:{profile}] Cache HIT (fingerprint={prep_fp[:12]}). "
                    f"Skipping rebuild ({cache_dir}). Use --force to overwrite."
                )
            return existing

    lock_enabled = profile == "full"
    lock_path = PROJECT_ROOT / paths_cfg.get("lock_path", "logs/.heavy_job.lock")
    with heavy_job_lock(
        owner="scripts.prepare",
        task_id=f"prepare_{profile}",
        lock_path=lock_path,
        enabled=lock_enabled,
    ):
        if verbose:
            print(
                f"[prepare:{profile}] Building cache in {cache_dir} "
                f"(fingerprint={prep_fp[:12]}, compression={compression}) | {format_memory_info()}",
                flush=True,
            )

        # 1. Load & prepare full weather (2016–2018) and building metadata
        building_raw = pd.read_csv(raw_dir / "building_metadata.csv")
        weather_raw = pd.concat(
            [
                pd.read_csv(raw_dir / f"weather_{split}.csv", parse_dates=["timestamp"])
                for split in ("train", "test")
            ],
            ignore_index=True,
        )
        weather_raw["timestamp"] = _canonicalize_timestamp_ns(weather_raw["timestamp"])
        weather_raw["site_id"] = weather_raw["site_id"].astype("int8")
        building_raw["building_id"] = building_raw["building_id"].astype("int16")
        building_raw["site_id"] = building_raw["site_id"].astype("int8")
        building_raw["square_feet"] = building_raw["square_feet"].astype("int32")

        offsets_df = estimate_site_offsets(weather_raw)
        weather_prep = prepare_weather(weather_raw, verbose=False)
        weather_prep["site_id"] = weather_prep["site_id"].astype("int8")
        w_info = validate_weather(
            weather_prep, weather_raw, expect_full_grid=True, expect_interpolated=True
        )

        building_prep = prepare_building(building_raw)
        building_prep["building_id"] = building_prep["building_id"].astype("int16")
        building_prep["site_id"] = building_prep["site_id"].astype("int8")
        building_prep["square_feet"] = building_prep["square_feet"].astype("int32")
        b_info = validate_building(building_prep, building_raw)

        atomic_write_parquet(cache_dir / "weather_raw.parquet", weather_raw, compression=compression)
        atomic_write_parquet(cache_dir / "building_raw.parquet", building_raw, compression=compression)
        atomic_write_parquet(cache_dir / "weather_prepared.parquet", weather_prep, compression=compression)
        atomic_write_parquet(cache_dir / "building_prepared.parquet", building_prep, compression=compression)

        # 2. Deterministic building selection
        train_csv = raw_dir / "train.csv"
        bldg_meters = None
        if data_cfg["strategy"] != "all":
            if verbose:
                print(f"[prepare:{profile}] Scanning unique (building_id, meter) pairs from train.csv...", flush=True)
            bldg_meters = _scan_train_building_meters(train_csv, chunk_size=train_chunk)

        selected_bldgs = select_buildings(building_raw, data_cfg, bldg_meters=bldg_meters)
        selected_arr = np.asarray(selected_bldgs, dtype=np.int16)
        select_all = data_cfg["strategy"] == "all"

        b2s = dict(
            zip(
                building_raw["building_id"].astype(int).tolist(),
                building_raw["site_id"].astype(int).tolist(),
            )
        )
        atomic_write_json(
            cache_dir / "selected_buildings.json",
            {
                "profile": profile,
                "strategy": data_cfg["strategy"],
                "count": len(selected_bldgs),
                "building_ids": selected_bldgs,
            },
        )

        # Restrict weather_prep to 2016 range while streaming train.csv (smaller hash table)
        weather_2016 = weather_prep[
            weather_prep["timestamp"] <= pd.Timestamp("2016-12-31 23:00:00")
        ].copy()
        del weather_raw, weather_prep
        release_memory()

        # 3. Stream train.csv -> per-meter A09 base Parquets (atomic temp files + os.replace)
        writers: dict[int, pq.ParquetWriter] = {}
        tmp_paths: dict[int, Path] = {}
        final_paths: dict[int, Path] = {}
        train_rows_by_meter: dict[int, int] = {m: 0 for m in meters}
        site_meter_bldgs: dict[tuple[int, int], set[int]] = defaultdict(set)

        for m in meters:
            fp = cache_dir / f"train_base_a09_m{m}.parquet"
            tp = cache_dir / f".train_base_a09_m{m}.parquet.tmp.{os.getpid()}"
            final_paths[m] = fp
            tmp_paths[m] = tp

        try:
            chunk_idx = 0
            for chunk in pd.read_csv(
                train_csv,
                dtype={
                    "building_id": "int16",
                    "meter": "int8",
                    "meter_reading": "float64",
                },
                parse_dates=["timestamp"],
                chunksize=train_chunk,
                engine="c",
            ):
                chunk_idx += 1
                chunk = chunk[chunk["meter"].isin(meters)]
                if not select_all:
                    chunk = chunk[chunk["building_id"].isin(selected_arr)]
                if len(chunk) == 0:
                    continue

                chunk = chunk.reset_index(drop=True)
                chunk["timestamp"] = _canonicalize_timestamp_ns(chunk["timestamp"])
                base_chunk = build_base(chunk, building_prep, weather_2016)
                base_chunk = _downcast_chunk_ints(base_chunk)

                for m in meters:
                    sub = base_chunk[base_chunk["meter"] == m]
                    if len(sub) == 0:
                        continue
                    train_rows_by_meter[m] += len(sub)
                    for b in np.unique(sub["building_id"].to_numpy()):
                        bi = int(b)
                        site_meter_bldgs[(b2s[bi], m)].add(bi)

                    tbl = pa.Table.from_pandas(sub, preserve_index=False)
                    if m not in writers:
                        writers[m] = pq.ParquetWriter(
                            tmp_paths[m], tbl.schema, compression=compression
                        )
                    writers[m].write_table(tbl)
                    del tbl, sub

                del chunk, base_chunk
                if chunk_idx % 5 == 0:
                    release_memory()
                    check_memory_budget(soft_gib, hard_gib, context=f"prepare_train_ch{chunk_idx}")

            for m in meters:
                if m in writers:
                    writers[m].close()
                    del writers[m]
                    os.replace(tmp_paths[m], final_paths[m])
                else:
                    raise RuntimeError(
                        f"Profile {profile!r} produced 0 train rows for meter={m}; "
                        "check building selection config!"
                    )
        except BaseException:
            for w in writers.values():
                w.close()
            for tp in tmp_paths.values():
                tp.unlink(missing_ok=True)
            raise

        del weather_2016
        release_memory()

        if verbose:
            tot_tr = sum(train_rows_by_meter.values())
            print(
                f"[prepare:{profile}] Wrote train_base_a09_m{{0..3}}.parquet: "
                f"total={tot_tr:,} rows {train_rows_by_meter} | {format_memory_info()}",
                flush=True,
            )

        # 4. Optional deterministic contiguous test subset (smoke profile)
        test_rows_total: int | None = None
        test_rows_by_meter: dict[str, int] | None = None
        if include_test:
            test_start_str = str(data_cfg.get("test_start", "2017-01-01 00:00:00"))
            test_end_str = str(data_cfg.get("test_end", "2017-02-28 23:00:00"))
            test_csv = raw_dir / "test.csv"
            t_final = cache_dir / "test_subset.parquet"
            t_tmp = cache_dir / f".test_subset.parquet.tmp.{os.getpid()}"
            t_writer: pq.ParquetWriter | None = None
            t_counts: dict[int, int] = {m: 0 for m in meters}
            try:
                for ch in pd.read_csv(
                    test_csv,
                    dtype={
                        "row_id": "int32",
                        "building_id": "int16",
                        "meter": "int8",
                        "timestamp": "object",
                    },
                    chunksize=test_chunk,
                    engine="c",
                ):
                    mask = ch["meter"].isin(meters).to_numpy()
                    if not select_all:
                        mask &= ch["building_id"].isin(selected_arr).to_numpy()
                    if not mask.any():
                        continue
                    sub = ch.loc[mask].copy()
                    ts_s = sub["timestamp"].astype(str)
                    ts_mask = (ts_s >= test_start_str) & (ts_s <= test_end_str)
                    sub = sub.loc[ts_mask].reset_index(drop=True)
                    if len(sub) == 0:
                        continue
                    sub["timestamp"] = _canonicalize_timestamp_ns(sub["timestamp"])
                    for mv, cnt in sub["meter"].value_counts().items():
                        t_counts[int(mv)] += int(cnt)
                    tbl = pa.Table.from_pandas(sub, preserve_index=False)
                    if t_writer is None:
                        t_writer = pq.ParquetWriter(t_tmp, tbl.schema, compression=compression)
                    t_writer.write_table(tbl)
                    del sub, tbl
                if t_writer is not None:
                    t_writer.close()
                    t_writer = None
                    os.replace(t_tmp, t_final)
                else:
                    raise RuntimeError(f"Profile {profile!r} produced 0 rows for test_subset.parquet!")
            except BaseException:
                if t_writer is not None:
                    t_writer.close()
                t_tmp.unlink(missing_ok=True)
                raise

            test_rows_total = sum(t_counts.values())
            test_rows_by_meter = {str(m): t_counts[m] for m in meters}
            if verbose:
                print(
                    f"[prepare:{profile}] Wrote test_subset.parquet: "
                    f"total={test_rows_total:,} rows ({test_start_str} -> {test_end_str}) "
                    f"{t_counts} | {format_memory_info()}",
                    flush=True,
                )

        # 5. Lightweight B05 diagnostic check on smoke so we prove B01 + B03a both activate
        b05_diag: dict[str, Any] | None = None
        if profile == "smoke":
            from src.cleaning import make_clean_mask, rule_site0_error, rule_site_zero_outage, SITE_ZERO_STRICT

            b05_diag = {}
            for m in meters:
                mdf = pd.read_parquet(
                    final_paths[m],
                    columns=["building_id", "site_id", "meter", "timestamp", "meter_reading"],
                )
                m_b01 = rule_site0_error(mdf)
                m_b03a = rule_site_zero_outage(mdf, **SITE_ZERO_STRICT)
                m_b05 = make_clean_mask(mdf)
                b05_diag[str(m)] = {
                    "rows": int(len(mdf)),
                    "b01_dropped": int((~m_b01).sum()),
                    "b03a_dropped": int((~m_b03a).sum()),
                    "b05_dropped": int((~m_b05).sum()),
                    "b05_dropped_pct": round(100.0 * float((~m_b05).sum()) / max(1, len(mdf)), 4),
                }
                del mdf
            release_memory()

        # Collect output file metadata
        files_meta: dict[str, dict[str, Any]] = {}
        for fn in expected_files:
            fp = cache_dir / fn
            entry: dict[str, Any] = {"size_bytes": int(fp.stat().st_size)}
            if fn.endswith(".parquet"):
                entry["rows"] = int(pq.read_metadata(fp).num_rows)
            files_meta[fn] = entry

        site_meter_counts: dict[str, dict[str, int]] = {}
        for (sid, m), bset in sorted(site_meter_bldgs.items()):
            site_meter_counts.setdefault(str(sid), {})[str(m)] = len(bset)

        cache_total_gib = round(_dir_size_gib(cache_dir), 4)
        cache_budget = float(res_cfg.get("cache_max_gib", 25.0))
        if cache_total_gib > cache_budget and verbose:
            print(
                f"[WARN] Cache size {cache_total_gib:.2f} GiB exceeds budget {cache_budget:.2f} GiB.",
                flush=True,
            )

        runtime_sec = round(time.perf_counter() - t0, 3)
        peak_ram = round(get_peak_ram_gib(), 4)
        manifest = {
            "schema_version": "1.0",
            "profile": profile,
            "status": "PASS",
            "fingerprint": prep_fp,
            "config_hash": config_hash(cfg),
            "dataset_fingerprint": data_fp["combined_sha256"],
            "code_fingerprint": code_fp,
            "strategy": data_cfg["strategy"],
            "meters": meters,
            "n_selected_buildings": len(selected_bldgs),
            "selected_sites": sorted(set(b2s[b] for b in selected_bldgs)),
            "train_rows_total": int(sum(train_rows_by_meter.values())),
            "train_rows_by_meter": {str(m): int(train_rows_by_meter[m]) for m in meters},
            "train_buildings_by_site_meter": site_meter_counts,
            "test_subset_rows_total": test_rows_total,
            "test_subset_rows_by_meter": test_rows_by_meter,
            "weather_validation": w_info,
            "building_validation": b_info,
            "site_offsets": offsets_df.to_dict(orient="records"),
            "b05_diagnostic": b05_diag,
            "cache_size_gib": cache_total_gib,
            "files": files_meta,
            "runtime_sec": runtime_sec,
            "peak_ram_gib": peak_ram,
            "created_at_utc": utc_now_iso(),
        }
        atomic_write_json(cache_dir / "manifest.json", manifest)

        if verbose:
            print(
                f"[prepare:{profile}] DONE in {runtime_sec:.2f}s | "
                f"cache={cache_total_gib:.4f} GiB | peak_rss={peak_ram:.4f} GiB",
                flush=True,
            )
        return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and cache ASHRAE profile Parquets.")
    parser.add_argument(
        "--profile",
        required=True,
        help="Profile name (smoke, standard, full) or path to YAML config.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force rebuild even if cached manifest fingerprint matches.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce stdout logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prepare_profile(args.profile, force=args.force, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
