"""voraus-AD 100 Hz: per-sample machine signal statistics, official anomaly protocol and failure diagnosis.

The file has one Parquet row group, so columns are read one at a time to limit memory use.
Run:  python -m additional_datasets.voraus_ad
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from additional_datasets.evaluation import PROCESSED, ROOT, SEED, run_anomaly, run_classification, save_audit

DATASET_ID = 'additional_dataset_02'
RAW_FILE = ROOT / 'data' / 'raw' / DATASET_ID / 'original' / 'voraus-ad-dataset-100hz.parquet'
META = ('time', 'sample', 'anomaly', 'category', 'setting', 'action', 'active')
OFFICIAL_TRAIN_SETTING = 72
CATEGORY_NAMES = {0: 'axis_friction', 1: 'axis_weight', 2: 'collision_foam', 3: 'collision_cable', 4: 'collision_carton', 5: 'miss_can', 6: 'lose_can', 7: 'can_weight', 8: 'entangled',
                  9: 'invalid_position', 10: 'motor_commutation', 11: 'wobbling_station', 12: 'normal_operation'}
STATS = ('mean', 'std', 'min', 'max', 'rms')


class SchemaError(ValueError):
    """Raised when the Parquet file differs from the published signal list."""


def signal_columns(path=RAW_FILE) -> list[str]:
    names = pq.ParquetFile(path).schema_arrow.names
    missing = set(META) - set(names)
    signals = [n for n in names if n not in META]
    if missing or len(signals) != 130:
        raise SchemaError(f'Expected 7 metadata and 130 signal columns, missing {sorted(missing)}, found {len(signals)} signals.')
    return signals


def per_sample_statistics(values: np.ndarray, samples: np.ndarray, name: str) -> pd.DataFrame:
    """Summarise one signal per sample."""
    grouped = pd.Series(values).groupby(samples)
    rms = (pd.Series(values ** 2).groupby(samples).mean()) ** .5
    return pd.DataFrame({f'{name}_mean': grouped.mean(), f'{name}_std': grouped.std(ddof=0), f'{name}_min': grouped.min(), f'{name}_max': grouped.max(), f'{name}_rms': rms})


def build(path=RAW_FILE) -> tuple[pd.DataFrame, list[str], dict]:
    file = pq.ParquetFile(path)
    signals = signal_columns(path)
    meta = file.read(columns=['sample', 'anomaly', 'category', 'setting']).to_pandas()
    samples = meta['sample'].to_numpy()
    info = meta.groupby('sample').first()
    if (meta.groupby('sample')[['anomaly', 'category', 'setting']].nunique() != 1).any().any():
        raise SchemaError('A sample has more than one label.')
    blocks, missing = [], 0
    for signal in signals:
        values = file.read(columns=[signal]).column(0).to_numpy()
        missing += int(np.isnan(values).sum())
        blocks.append(per_sample_statistics(values, samples, signal).astype(np.float32))
    table = pd.concat(blocks, axis=1).rename_axis('sample')
    names = list(table.columns)
    table = pd.concat([table, info], axis=1).reset_index().copy()
    table['category_name'] = table.category.map(CATEGORY_NAMES); table['is_anomaly'] = table.anomaly.astype(bool); table['group'] = table['sample'].astype(str)
    audit = {'raw_rows': int(file.metadata.num_rows), 'samples': len(table), 'missing_signal_values': missing, 'duplicate_feature_rows': int(table[names].duplicated().sum()), 'rows_per_sample_median': float(meta.groupby('sample').size().median())}
    return table, names, audit


def anomaly_partitions(table: pd.DataFrame) -> pd.Series:
    """Official protocol: setting 72 trains. Its last 20% of samples set the threshold, and all others are test."""
    official = table.loc[table.setting == OFFICIAL_TRAIN_SETTING, 'sample'].sort_values().to_numpy()
    cut = int(len(official) * .8)
    lookup = {**{s: 'train' for s in official[:cut]}, **{s: 'val' for s in official[cut:]}}
    return table['sample'].map(lookup).fillna('test')


def diagnosis_partitions(table: pd.DataFrame) -> pd.DataFrame:
    """Stratified 60/20/20 sample split of the samples outside the official training setting."""
    pool = table[table.setting != OFFICIAL_TRAIN_SETTING].copy()
    train, rest = train_test_split(pool['sample'], test_size=.4, stratify=pool.category, random_state=SEED)
    strat = pool.set_index('sample').loc[rest, 'category']
    val, test = train_test_split(rest, test_size=.5, stratify=strat, random_state=SEED)
    pool['partition'] = pool['sample'].map({**{s: 'train' for s in train}, **{s: 'val' for s in val}, **{s: 'test' for s in test}})
    return pool


def held_out_setting_partitions(table: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Hold out whole recording settings per class. Classes recorded under fewer than three settings cannot be tested this way."""
    pool = table[table.setting != OFFICIAL_TRAIN_SETTING].copy()
    settings = pool.groupby('category_name').setting.unique()
    unsupported = sorted(c for c, s in settings.items() if len(s) < 3)
    pool = pool[~pool.category_name.isin(unsupported)].copy()
    lookup = {}
    for category, values in settings.items():
        if category in unsupported:
            continue
        ordered = sorted(values)
        count = max(1, int(round(len(ordered) * .2)))
        lookup.update({s: 'test' for s in ordered[-count:]}); lookup.update({s: 'val' for s in ordered[-2 * count:-count]}); lookup.update({s: 'train' for s in ordered[:-2 * count]})
    pool['partition'] = pool.setting.map(lookup); pool['group'] = pool.setting.astype(str)
    return pool, unsupported


def main() -> None:
    table, names, audit = build()
    table['partition'] = anomaly_partitions(table)
    out = PROCESSED / DATASET_ID; out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out / 'features.parquet', index=False)
    save_audit(DATASET_ID, audit)
    print(audit); print(table.groupby(['partition', 'is_anomaly']).size().to_dict())
    note = 'Official voraus-AD split: normal setting 72 trains (last 20% sets the threshold), all other samples test'
    for r in run_anomaly(DATASET_ID, 'anomaly_detection', table, names, validation_note=note, type_column='category_name'):
        print(r['detector'], {k: round(r[k], 3) for k in ('precision', 'recall', 'f1', 'false_positive_rate', 'roc_auc', 'mean_auroc_across_anomaly_types')})
    strict, unsupported = held_out_setting_partitions(table)
    print('classes not supported by held-out settings:', unsupported)
    r = run_classification(DATASET_ID, 'failure_diagnosis_unseen_settings', strict, names, label='category_name', validation_note='Whole recording settings held out per class; selection on validation; one test evaluation')
    print('unseen settings', r['selected_algorithm'], round(r['val_macro_f1'], 3), round(r['test_macro_f1'], 3), round(r['test_accuracy'], 3), r['test_roc_auc'], 'baseline', round(r['baseline_majority_macro_f1'], 3))
    pool = diagnosis_partitions(table)
    r = run_classification(DATASET_ID, 'failure_diagnosis_known_settings', pool, names, label='category_name', validation_note='OPTIMISTIC: stratified sample-level split in which the same recording settings appear in train and test')
    print('known settings', r['selected_algorithm'], round(r['val_macro_f1'], 3), round(r['test_macro_f1'], 3), round(r['test_accuracy'], 3), r['test_roc_auc'], 'baseline', round(r['baseline_majority_macro_f1'], 3))


if __name__ == '__main__':
    main()
