"""Chạy ablation C theo từng meter/fold để giới hạn bộ nhớ và tiếp tục khi gián đoạn."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import csv
import gc
import json
import os
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd

from src import config as C
from src.cleaning import make_clean_mask
from src.common import BasicFeatures, BasicModel, build_base, eval_mask, fold_id
from src.data import prepare_building, prepare_weather


if hasattr(pd.errors, 'Pandas4Warning'):
    warnings.filterwarnings('ignore', category=pd.errors.Pandas4Warning)


RESULTS = Path('results')
CACHE = Path('data/task_c_cache')
CHUNK_ROWS = 250_000
SIGNIFICANCE = 0.0005
EXPERIMENTS = {
    'C00': ('BasicFeatures + BasicModel + Task A/B', ()),
    'C01': ('V1: building, raw prepared weather, calendar', ()),
    'C02': ('C01 + relative humidity, apparent temperature, degree hours', ('thermal',)),
    'C03': ('C01 + past 24h/72h weather means', ('rolling',)),
    'C04': ('C01 + public holidays', ('holidays',)),
    'C05': ('C01 + fold-safe log1p usage profiles', ('profiles',)),
}
RAW_DTYPE = np.dtype([
    ('timestamp', 'datetime64[us]'), ('building_id', 'int16'), ('meter_reading', 'float64'),
    ('fold', 'uint8'),
])
CSV_FIELDS = ('exp_id', 'description', 'rmsle', 'rmsle_all_rows', 'delta_vs_base', 'decision', 'runtime_min')


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def cache_raw_train() -> dict[int, int]:
    """Tách file train theo meter, giữ nguyên thứ tự trong từng meter."""
    CACHE.mkdir(parents=True, exist_ok=True)
    source = C.DATA_DIR / 'train.csv'
    stat = source.stat()
    fingerprint = [stat.st_size, stat.st_mtime_ns, list(C.METERS), C.N_FOLDS]
    manifest = CACHE / 'raw_manifest.json'
    if manifest.exists():
        metadata = json.loads(manifest.read_text(encoding='utf-8'))
        counts = {int(meter): n for meter, n in metadata['counts'].items()}
        if metadata['source'] == fingerprint and all(
            (CACHE / f'meter{meter}.bin').is_file()
            and (CACHE / f'meter{meter}.bin').stat().st_size == n * RAW_DTYPE.itemsize
            for meter, n in counts.items()
        ):
            return counts
        if metadata['source'] != fingerprint and (CACHE / 'cv_checkpoint.json').exists():
            raise RuntimeError('Train hoặc cấu hình fold đã đổi. Hãy dùng cache mới để chạy lại CV.')

    counts = dict.fromkeys(C.METERS, 0)
    with ExitStack() as stack:
        handles = {meter: stack.enter_context((CACHE / f'meter{meter}.bin').open('wb')) for meter in C.METERS}
        for chunk in pd.read_csv(source, chunksize=CHUNK_ROWS, parse_dates=['timestamp'],
                                 dtype={'building_id': 'int16', 'meter': 'int8'}):
            for meter, rows in chunk.groupby('meter', sort=False):
                if meter in handles:
                    records = np.empty(len(rows), dtype=RAW_DTYPE)
                    for column in ('timestamp', 'building_id', 'meter_reading'):
                        records[column] = rows[column].to_numpy()
                    records['fold'] = fold_id(rows['timestamp'])
                    records.tofile(handles[meter])
                    counts[meter] += len(records)
    write_json(manifest, {'source': fingerprint, 'counts': counts})
    print(f'Cache train theo meter: {counts}', flush=True)
    return counts


def raw_frame(rows: np.ndarray, meter: int) -> pd.DataFrame:
    return pd.DataFrame({
        'building_id': rows['building_id'],
        'meter': np.full(len(rows), meter, dtype=np.int8),
        'timestamp': rows['timestamp'],
        'meter_reading': rows['meter_reading'],
    })


def prepare_tables(groups: tuple[str, ...]):
    building = prepare_building(pd.read_csv(C.DATA_DIR / 'building_metadata.csv'))
    weather_raw = pd.concat([
        pd.read_csv(C.DATA_DIR / f'weather_{split}.csv', parse_dates=['timestamp'])
        for split in ('train', 'test')
    ], ignore_index=True)
    weather = prepare_weather(weather_raw, verbose=False)
    if groups:
        from src.features import add_weather_features

        observations = prepare_weather(weather_raw, interpolate=False, add_missing_flags=False, verbose=False) if 'rolling' in groups else None
        weather = add_weather_features(weather, groups=groups, rolling_observations=observations)
    for column, dtype in [('building_id', 'int16'), ('site_id', 'int8'), ('square_feet', 'int32')]:
        building[column] = building[column].astype(dtype)
    weather['site_id'] = weather['site_id'].astype('int8')
    return building, weather


def clean_indices(raw, meter, fold, building):
    positions = np.flatnonzero(raw['fold'] != fold).astype('int32')
    clean_input = raw_frame(raw[positions], meter)
    clean_input['site_id'] = clean_input['building_id'].map(building.set_index('building_id')['site_id'])
    return positions[make_clean_mask(clean_input)]


def fit_and_score(exp_id, groups, raw, meter, fold, building, weather):
    started = perf_counter()
    train_positions = clean_indices(raw, meter, fold, building)
    sample = build_base(raw_frame(raw[train_positions[:1]], meter), building, weather)
    if exp_id == 'C00':
        features = BasicFeatures().fit(sample)
    else:
        from src.features import FeatureBuilder

        features = FeatureBuilder(groups=groups)
        if 'profiles' in groups:
            profile_fold = raw_frame(raw[train_positions], meter)
            features.fit(sample, profile_train=profile_fold)
            del profile_fold
        else:
            features.fit(sample)

    columns = features.transform(sample).columns
    matrix_path = CACHE / f'fit_matrix_{os.getpid()}.f32'
    train_matrix = np.memmap(matrix_path, mode='w+', dtype='float32', shape=(len(train_positions), len(columns)))
    targets = np.empty(len(train_positions), dtype='float64')
    for start in range(0, len(train_positions), CHUNK_ROWS):
        positions = train_positions[start:start + CHUNK_ROWS]
        batch = build_base(raw_frame(raw[positions], meter), building, weather)
        train_matrix[start:start + len(batch)] = features.transform(batch).to_numpy(dtype='float32')
        targets[start:start + len(batch)] = np.log1p(batch['meter_reading'].to_numpy())
    del batch, train_positions
    train_matrix.flush()
    model = BasicModel().fit(pd.DataFrame(train_matrix, columns=columns, copy=False), targets, features.categorical_cols)
    del train_matrix, targets
    gc.collect()
    matrix_path.unlink(missing_ok=True)

    validation_positions = np.flatnonzero(raw['fold'] == fold).astype('int32')
    sse = sse_all = 0.0
    n = 0
    for start in range(0, len(validation_positions), CHUNK_ROWS):
        positions = validation_positions[start:start + CHUNK_ROWS]
        batch = build_base(raw_frame(raw[positions], meter), building, weather)
        validation_matrix = features.transform(batch)
        predicted = np.clip(model.predict(validation_matrix.astype('float32', copy=False)), 0, None)
        squared_error = np.square(np.log1p(batch['meter_reading'].to_numpy()) - predicted)
        keep = eval_mask(batch)
        sse += float(squared_error[keep].sum())
        sse_all += float(squared_error.sum())
        n += int(keep.sum())
    return {'sse': sse, 'sse_all': sse_all, 'n': n, 'n_all': len(validation_positions),
            'runtime_min': (perf_counter() - started) / 60}


def combined_configuration(details):
    groups = tuple(group for exp_id in ('C02', 'C03', 'C04', 'C05')
                   if details.get(exp_id, {}).get('decision') == 'accept'
                   for group in EXPERIMENTS[exp_id][1])
    return 'C01 + combined accepted groups: ' + ', '.join(groups), groups


def summarize(checkpoint, counts):
    details = {}
    for exp_id, records in checkpoint.items():
        if len(records) != len(counts) * C.N_FOLDS:
            continue
        if len({(record['meter'], record['fold']) for record in records}) != len(records):
            raise ValueError(f'Trùng checkpoint của {exp_id}')
        sse = sum(record['sse'] for record in records)
        sse_all = sum(record['sse_all'] for record in records)
        n = sum(record['n'] for record in records)
        n_all = sum(record['n_all'] for record in records)
        if n_all != sum(counts.values()):
            raise ValueError(f'{exp_id}: validation có {n_all} dòng, kỳ vọng {sum(counts.values())}')
        scores = {'rmsle': float(np.sqrt(sse / n)), 'rmsle_all_rows': float(np.sqrt(sse_all / n_all))}
        for meter in counts:
            meter_records = [record for record in records if record['meter'] == meter]
            scores[f'rmsle_meter{meter}'] = float(np.sqrt(sum(r['sse'] for r in meter_records)
                                                            / sum(r['n'] for r in meter_records)))
        details[exp_id] = {'scores': scores, 'validation_rows': n_all, 'scored_rows': n,
                           'runtime_min': sum(record['runtime_min'] for record in records),
                           'folds': records}

    rows = []
    for exp_id in (*EXPERIMENTS, 'C06'):
        if exp_id not in details:
            continue
        description, _ = combined_configuration(details) if exp_id == 'C06' else EXPERIMENTS[exp_id]
        info = details[exp_id]
        scores = info['scores']
        reference = 'C00' if exp_id in {'C00', 'C01'} else 'C01'
        compare = details.get(reference)
        if compare is None:
            continue
        delta = scores['rmsle'] - compare['scores']['rmsle']
        worsen = sum(scores[f'rmsle_meter{m}'] - compare['scores'][f'rmsle_meter{m}'] >= SIGNIFICANCE for m in counts)
        decision = 'baseline' if exp_id == 'C00' else (
            'accept' if delta <= -SIGNIFICANCE and len(counts) - worsen > len(counts) / 2 else 'reject'
        )
        info.update({'compare_to': reference, 'delta_vs_reference': delta, 'worsened_meters': worsen,
                     'decision': decision})
        baseline_delta = scores['rmsle'] - details['C00']['scores']['rmsle']
        rows.append(dict(exp_id=exp_id, description=description, rmsle=f"{scores['rmsle']:.8f}",
                         rmsle_all_rows=f"{scores['rmsle_all_rows']:.8f}", delta_vs_base=f"{baseline_delta:.8f}",
                         decision=decision, runtime_min=f"{info['runtime_min']:.3f}"))
    target = RESULTS / 'ablation_C.csv'
    temporary = target.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)
    write_json(RESULTS / 'details_C.json', details)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiments', nargs='*', help='Mặc định C00–C05, tiếp tục từ checkpoint.')
    parser.add_argument('--threads', type=int, default=8, help='Giới hạn luồng chạy LightGBM.')
    options = parser.parse_args()
    for exp_id in options.experiments:
        if exp_id not in EXPERIMENTS and exp_id != 'C06':
            parser.error(f'Mã thí nghiệm không hợp lệ: {exp_id}')
    if options.threads < 1:
        parser.error('--threads phải là số dương')
    os.environ['LOKY_MAX_CPU_COUNT'] = str(options.threads)
    os.environ['OMP_NUM_THREADS'] = str(options.threads)
    RESULTS.mkdir(exist_ok=True)
    checkpoint_file = CACHE / 'cv_checkpoint.json'
    checkpoint = json.loads(checkpoint_file.read_text(encoding='utf-8')) if checkpoint_file.exists() else {}
    counts = {meter: n for meter, n in cache_raw_train().items() if n}
    details = summarize(checkpoint, counts)
    plan = options.experiments or [*EXPERIMENTS, 'C06']
    for exp_id in plan:
        if exp_id == 'C06':
            if not set(EXPERIMENTS).issubset(details):
                parser.error('Cần chạy hoàn tất C00–C05 trước C06.')
            _, groups = combined_configuration(details)
            if len(groups) < 2:
                continue
        else:
            _, groups = EXPERIMENTS[exp_id]
        records = checkpoint.setdefault(exp_id, [])
        if len(records) == len(counts) * C.N_FOLDS:
            continue
        building, weather = prepare_tables(groups)
        for meter, count in counts.items():
            raw = np.memmap(CACHE / f'meter{meter}.bin', mode='r', dtype=RAW_DTYPE, shape=(count,))
            for fold in range(C.N_FOLDS):
                if any(record['meter'] == meter and record['fold'] == fold for record in records):
                    continue
                print(f'{exp_id} meter={meter} fold={fold} ...', flush=True)
                record = fit_and_score(exp_id, groups, raw, meter, fold, building, weather)
                records.append({'meter': meter, 'fold': fold, **record})
                write_json(checkpoint_file, checkpoint)
                print(f'{exp_id} meter={meter} fold={fold} OK ({record["runtime_min"]:.2f} phút)', flush=True)
            del raw
        details = summarize(checkpoint, counts)


if __name__ == '__main__':
    main()
