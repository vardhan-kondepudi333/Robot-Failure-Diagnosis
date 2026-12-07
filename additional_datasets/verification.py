"""Independent verification of the Phase 8A results, plus timing, leakage checks and explanations.

Nothing here retrains a reported model or changes a saved result. Saved models are reloaded and
re-scored, features are rebuilt from raw files and compared, and explanations use validation data only.
Run:  python -m additional_datasets.verification
"""
from __future__ import annotations

import json
import re
import time
import tracemalloc

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from additional_datasets import aursad, kuka_collisions as kuka, me_ad, ur3_cobotops as ur3, voraus_ad as voraus
from additional_datasets.dataset_profiles import signal_group
from additional_datasets.evaluation import ARTIFACTS, PROCESSED, ROOT, SEED, _limit, classification_scores

SAVED = {'additional_dataset_01': PROCESSED / 'additional_dataset_01' / 'features.csv', **{d: PROCESSED / d / 'features.parquet' for d in ('additional_dataset_02', 'additional_dataset_03', 'additional_dataset_04', 'additional_dataset_05')}}


def load_saved(dataset_id: str) -> pd.DataFrame:
    path = SAVED[dataset_id]
    return pd.read_csv(path) if path.suffix == '.csv' else pd.read_parquet(path)


def classification_frames(tables: dict) -> dict:
    t02 = tables['additional_dataset_02'].drop(columns='partition')
    return {('additional_dataset_01', 'grip_lost'): (tables['additional_dataset_01'], 'grip_lost'), ('additional_dataset_01', 'protective_stop'): (tables['additional_dataset_01'], 'protective_stop'),
            ('additional_dataset_02', 'failure_diagnosis_unseen_settings'): (voraus.held_out_setting_partitions(t02)[0], 'category_name'), ('additional_dataset_02', 'failure_diagnosis_known_settings'): (voraus.diagnosis_partitions(t02), 'category_name'),
            ('additional_dataset_03', 'contact_classification'): (tables['additional_dataset_03'], 'label'), ('additional_dataset_04', 'screw_failure_diagnosis'): (tables['additional_dataset_04'], 'label')}


def anomaly_frames(tables: dict) -> dict:
    t05 = tables['additional_dataset_05']
    return {('additional_dataset_01', 'abnormal_state'): tables['additional_dataset_01'], ('additional_dataset_02', 'anomaly_detection'): tables['additional_dataset_02'], ('additional_dataset_04', 'anomaly_detection'): tables['additional_dataset_04'],
            **{('additional_dataset_05', f'official_task_{k}'): t05[t05.task == f'official_task_{k}'] for k in me_ad.TASKS}}


def timed(function, *args):
    tracemalloc.start(); start = time.perf_counter()
    result = function(*args)
    seconds = time.perf_counter() - start; peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    return result, seconds, peak / 1e6


def rebuild_features(tables: dict) -> list[dict]:
    """Rebuild each dataset's features from its raw files and compare them with the saved table."""
    rows = []
    def compare(dataset_id, rebuilt, names, key):
        saved = tables[dataset_id].sort_values(key).reset_index(drop=True); fresh = rebuilt.sort_values(key).reset_index(drop=True)
        same = len(saved) == len(fresh) and np.allclose(saved[names].to_numpy(dtype=float), fresh[names].to_numpy(dtype=float), rtol=1e-6, atol=1e-6)
        return {'rows_saved': len(saved), 'rows_rebuilt': len(fresh), 'features': len(names), 'features_reproduced': bool(same)}
    (t, names, _), s, m = timed(ur3.build); rows.append({'dataset_id': 'additional_dataset_01', 'stage': 'load, clean and extract features', 'seconds': s, 'peak_python_memory_mb': m, **compare('additional_dataset_01', t, names, 'Num')})
    (t, names, _), s, m = timed(voraus.build); rows.append({'dataset_id': 'additional_dataset_02', 'stage': 'load and extract features', 'seconds': s, 'peak_python_memory_mb': m, **compare('additional_dataset_02', t, names, 'sample')})
    (t, names, _), s, m = timed(kuka.build); rows.append({'dataset_id': 'additional_dataset_03', 'stage': 'load, deduplicate and extract features', 'seconds': s, 'peak_python_memory_mb': m, **compare('additional_dataset_03', t.assign(k=t.label + t.window.astype(str)), names, 'content_hash')})
    (t, names, _, _), s, m = timed(aursad.build); rows.append({'dataset_id': 'additional_dataset_04', 'stage': 'load, deduplicate and extract features', 'seconds': s, 'peak_python_memory_mb': m, **compare('additional_dataset_04', t, names, 'sample')})
    store = me_ad.RecordingStore()
    t, s, m = timed(me_ad.task_table, store, 1)
    saved = tables['additional_dataset_05']; saved = saved[saved.task == 'official_task_1'].reset_index(drop=True)
    same = np.allclose(saved[me_ad.feature_names()].to_numpy(dtype=float), t[me_ad.feature_names()].to_numpy(dtype=float), rtol=1e-6, atol=1e-6)
    rows.append({'dataset_id': 'additional_dataset_05', 'stage': f'parse, clean and extract Task 1 ({len(store.audit)} recordings)', 'seconds': s, 'peak_python_memory_mb': m, 'rows_saved': len(saved), 'rows_rebuilt': len(t), 'features': len(me_ad.feature_names()), 'features_reproduced': bool(same)})
    return rows


def rescore_models(tables: dict, results: pd.DataFrame, anomalies: pd.DataFrame) -> tuple[list[dict], list[dict]]:
    """Reload every saved model, recompute its test result, refit it to time training, and time inference."""
    repro, compute = [], []
    for (dataset_id, task), (frame, label) in classification_frames(tables).items():
        row = results[(results.dataset_id == dataset_id) & (results.task == task)].iloc[0]
        bundle = joblib.load(ROOT / row.model_path); features = bundle['features']
        test, train = frame[frame.partition == 'test'], frame[frame.partition == 'train']
        x = test[features].to_numpy(dtype=np.float32)
        start = time.perf_counter(); pred = bundle['pipeline'].predict(x); per = (time.perf_counter() - start) / len(x)
        score = classification_scores(test[label].to_numpy(), pred, classes=bundle['classes'])['macro_f1']
        start = time.perf_counter(); refit = clone(bundle['pipeline']).fit(*_limit(train[features].to_numpy(dtype=np.float32), train[label].to_numpy(), bundle['algorithm'])); fit_seconds = time.perf_counter() - start
        repro.append({'dataset_id': dataset_id, 'task': task, 'kind': 'classification', 'reported_macro_f1': row.test_macro_f1, 'recomputed_macro_f1': score, 'reproduced': bool(np.isclose(score, row.test_macro_f1)), 'refit_predictions_identical': bool((refit.predict(x) == pred).all())})
        compute.append({'dataset_id': dataset_id, 'task': task, 'algorithm': bundle['algorithm'], 'training_seconds': fit_seconds, 'inference_ms_per_observation': per * 1000, 'model_mb': (ROOT / row.model_path).stat().st_size / 1e6, 'train_rows': len(train)})
    pr = []
    for (dataset_id, task), frame in anomaly_frames(tables).items():
        row = anomalies[(anomalies.dataset_id == dataset_id) & (anomalies.task == task) & anomalies.saved_primary_model].iloc[0]
        bundle = joblib.load(ROOT / row.model_path); features = bundle['features']
        test, train = frame[frame.partition == 'test'], frame[(frame.partition == 'train') & (~frame.is_anomaly.astype(bool))]
        x = test[features].to_numpy(dtype=np.float32)
        start = time.perf_counter(); score = -bundle['detector'].score_samples(bundle['preprocessor'].transform(x)); per = (time.perf_counter() - start) / len(x)
        truth = test.is_anomaly.astype(bool).to_numpy(); flagged = score > bundle['threshold']
        auc = roc_auc_score(truth, score)
        start = time.perf_counter(); clone(bundle['detector']).fit(bundle['preprocessor'].transform(train[features].to_numpy(dtype=np.float32))); fit_seconds = time.perf_counter() - start
        repro.append({'dataset_id': dataset_id, 'task': task, 'kind': 'anomaly_detection', 'reported_roc_auc': row.roc_auc, 'recomputed_roc_auc': auc, 'reproduced': bool(np.isclose(auc, row.roc_auc) and int(flagged.sum()) == int(row.tp + row.fp))})
        compute.append({'dataset_id': dataset_id, 'task': task, 'algorithm': bundle['algorithm'], 'training_seconds': fit_seconds, 'inference_ms_per_observation': per * 1000, 'model_mb': (ROOT / row.model_path).stat().st_size / 1e6, 'train_rows': len(train)})
        pr.append({'dataset_id': dataset_id, 'task': task, 'detector': bundle['algorithm'], 'specificity': float((~flagged & ~truth).sum() / (~truth).sum()), 'pr_auc': float(average_precision_score(truth, score)), 'anomaly_prevalence': float(truth.mean())})
    return repro, compute, pr


def kuka_overlap(sample_stride: int = 1, gram: int = 32) -> dict:
    """Look for time-shifted overlap between consecutive windows, using exact 32-sample sequences on joint 1."""
    found, crossing, pairs = 0, 0, 0
    for prefix in kuka.CLASSES:
        with (kuka.RAW_DIR / f'{prefix}-joint-1.csv').open(encoding='utf-8') as handle:
            previous, blocks = None, kuka.assign_blocks(kuka.EXPECTED_WINDOWS[prefix], prefix)
            for index, line in enumerate(handle):
                window = kuka.parse_line(line)
                grams = {window[i:i + gram].tobytes() for i in range(0, len(window) - gram + 1, 4)}
                if previous is not None:
                    pairs += 1
                    if grams & previous:
                        found += 1; crossing += int(blocks.partition[index] != blocks.partition[index - 1])
                previous = {window[i:i + gram].tobytes() for i in range(len(window) - gram + 1)}
    return {'consecutive_pairs_checked': pairs, 'pairs_sharing_an_exact_32_sample_sequence': found, 'overlapping_pairs_crossing_partitions': crossing}


def cross_partition_duplicates(tables: dict) -> dict:
    """Count test rows whose order-invariant statistics exactly match a training row."""
    out = {}
    order_invariant = {'additional_dataset_02': [c for c in tables['additional_dataset_02'].columns if re.search(r'_(mean|std|min|max|rms)$', c)], 'additional_dataset_03': [c for c in kuka.feature_names() if not c.endswith(('diff_std', 'diff_peak'))],
                       'additional_dataset_04': aursad.feature_names(), 'additional_dataset_05': me_ad.feature_names()}
    for dataset_id, columns in order_invariant.items():
        frame = tables[dataset_id] if dataset_id != 'additional_dataset_05' else tables[dataset_id][tables[dataset_id].task == 'official_task_1']
        keys = pd.util.hash_pandas_object(frame[columns].round(6), index=False)
        out[dataset_id] = int(keys[(frame.partition == 'test').to_numpy()].isin(set(keys[(frame.partition == 'train').to_numpy()])).sum())
    return out


def scaler_fit_on_training_only(tables: dict, results: pd.DataFrame) -> dict:
    """Confirm that each pipeline's imputer medians equal the training-partition medians."""
    out = {}
    for (dataset_id, task), (frame, _) in classification_frames(tables).items():
        bundle = joblib.load(ROOT / results[(results.dataset_id == dataset_id) & (results.task == task)].iloc[0].model_path)
        train = frame[frame.partition == 'train'][bundle['features']].to_numpy(dtype=np.float32)
        out[f'{dataset_id}/{task}'] = bool(np.allclose(bundle['pipeline'][0].statistics_, np.median(train, axis=0), rtol=1e-5, atol=1e-5))
    return out


def explain(tables: dict, results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Grouped permutation importance and per-class F1 drop on validation rows, plus impurity and SHAP where supported."""
    groups, classes, trees = [], [], []
    rng = np.random.default_rng(SEED)
    for (dataset_id, task), (frame, label) in classification_frames(tables).items():
        if task.endswith('known_settings'):
            continue
        bundle = joblib.load(ROOT / results[(results.dataset_id == dataset_id) & (results.task == task)].iloc[0].model_path)
        features, model = bundle['features'], bundle['pipeline']
        val = frame[frame.partition == 'val']
        if len(val) > 3000:
            val = val.iloc[np.sort(rng.choice(len(val), 3000, replace=False))]
        x, y = val[features].to_numpy(dtype=np.float32), val[label].to_numpy()
        base_pred = model.predict(x)
        base, base_class = f1_score(y, base_pred, average='macro', labels=bundle['classes'], zero_division=0), f1_score(y, base_pred, average=None, labels=bundle['classes'], zero_division=0)
        mapping = pd.Series([signal_group(dataset_id, f) for f in features])
        for group, members in mapping.groupby(mapping).groups.items():
            drops, class_drops = [], []
            for _ in range(5):
                shuffled = x.copy(); shuffled[:, list(members)] = x[rng.permutation(len(x))][:, list(members)]
                pred = model.predict(shuffled)
                drops.append(base - f1_score(y, pred, average='macro', labels=bundle['classes'], zero_division=0)); class_drops.append(base_class - f1_score(y, pred, average=None, labels=bundle['classes'], zero_division=0))
            groups.append({'dataset_id': dataset_id, 'task': task, 'signal': group, 'macro_f1_drop': float(np.mean(drops)), 'sd': float(np.std(drops))})
            classes += [{'dataset_id': dataset_id, 'task': task, 'signal': group, 'class': str(c), 'f1_drop': float(v)} for c, v in zip(bundle['classes'], np.mean(class_drops, axis=0))]
        estimator = model[-1]
        if hasattr(estimator, 'feature_importances_'):
            top = np.argsort(estimator.feature_importances_)[::-1][:10]
            trees += [{'dataset_id': dataset_id, 'task': task, 'method': 'impurity importance', 'feature': features[i], 'value': float(estimator.feature_importances_[i])} for i in top]
        if bundle['algorithm'] == 'Random_Forest':
            try:
                import shap
                transformed = model[:-1].transform(x[:200])
                values = shap.TreeExplainer(estimator).shap_values(transformed, check_additivity=False)
                magnitude = np.abs(np.asarray(values)).mean(axis=tuple(i for i in range(np.asarray(values).ndim) if np.asarray(values).shape[i] != len(features)))
                top = np.argsort(magnitude)[::-1][:10]
                trees += [{'dataset_id': dataset_id, 'task': task, 'method': 'mean absolute TreeSHAP (200 validation rows)', 'feature': features[i], 'value': float(magnitude[i])} for i in top]
            except Exception as exc:
                trees.append({'dataset_id': dataset_id, 'task': task, 'method': 'TreeSHAP not computed', 'feature': type(exc).__name__, 'value': float('nan')})
    return pd.DataFrame(groups).sort_values(['dataset_id', 'task', 'macro_f1_drop'], ascending=[True, True, False]), pd.DataFrame(classes), pd.DataFrame(trees)


def main() -> None:
    tables = {d: load_saved(d) for d in SAVED}
    results, anomalies = pd.read_csv(ARTIFACTS / 'model_results.csv'), pd.read_csv(ARTIFACTS / 'anomaly_results.csv')
    rebuilt = rebuild_features(tables); pd.DataFrame(rebuilt).to_csv(ARTIFACTS / 'verification_feature_rebuild.csv', index=False); print(pd.DataFrame(rebuilt).round(2).to_string(), flush=True)
    repro, compute, pr = rescore_models(tables, results, anomalies)
    pd.DataFrame(repro).to_csv(ARTIFACTS / 'verification_result_reproduction.csv', index=False); pd.DataFrame(compute).to_csv(ARTIFACTS / 'computational_audit.csv', index=False); pd.DataFrame(pr).to_csv(ARTIFACTS / 'anomaly_extra_metrics.csv', index=False)
    print(pd.DataFrame(repro).round(3).to_string(), flush=True)
    leakage = {'kuka_window_overlap': kuka_overlap(), 'test_rows_matching_a_training_row': cross_partition_duplicates(tables), 'imputer_fitted_on_training_rows_only': scaler_fit_on_training_only(tables, results)}
    (ARTIFACTS / 'leakage_checks.json').write_text(json.dumps(leakage, indent=2)); print(json.dumps(leakage, indent=2), flush=True)
    group, by_class, trees = explain(tables, results)
    group.to_csv(ARTIFACTS / 'explain_signal_importance.csv', index=False); by_class.to_csv(ARTIFACTS / 'explain_class_importance.csv', index=False); trees.to_csv(ARTIFACTS / 'explain_model_importance.csv', index=False)
    print(group.groupby(['dataset_id', 'task']).head(3).round(3).to_string())


if __name__ == '__main__':
    main()
