"""Fit and persist the final pipeline for each LP task.

The configuration is chosen by repeated group-aware CV on all records of the task, using
the same rule as the inner loop of the nested evaluation. That selection score is
optimistic. The performance estimate to quote is the nested CV result.

Run:  python -m models.final_model_selection
"""
from __future__ import annotations

import hashlib
import json
import os
import warnings

os.environ.setdefault('OMP_NUM_THREADS', '1')

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler

from anomaly_detection.validated_anomaly import make_detector, oof_normal_threshold
from evaluation.nested_cross_validation import best_candidate, grouped_splits, inner_score
from feature_engineering.corrected_features import extract_features, feature_names
from models.model_selection import REPRESENTATIONS, Candidate, build_pipeline, candidate_grid, fit_pipeline
from preprocessing.phase5_dataset import NORMAL_LABEL, ROOT, TASKS, load_task
from severity_estimation.severity_index import ExperimentalAbnormalitySeverityIndex

FINAL_DIR = ROOT / 'models' / 'saved' / 'phase5'
ARTIFACTS = ROOT / 'reports' / 'phase5_artifacts'
SELECTION_REPEATS, SELECTION_SPLITS, SEED = 3, 5, 42


def _score_candidate(candidate, X, y, split_sets, classes):
    warnings.filterwarnings('ignore')
    scores = [inner_score(candidate, X, y, splits, classes, SEED) for splits in split_sets]
    return candidate, tuple(np.mean(scores, axis=0))


def select_configuration(data, features) -> tuple[Candidate, pd.DataFrame]:
    groups = data.overlap_groups
    split_sets = [grouped_splits(data.labels, groups, SELECTION_SPLITS, SEED + r) for r in range(SELECTION_REPEATS)]
    results = dict(Parallel(n_jobs=14)(delayed(_score_candidate)(c, features[c.representation], data.labels, split_sets, data.classes)
                                       for c in candidate_grid()))
    chosen = best_candidate(results)
    table = pd.DataFrame([{'task': data.task, 'config_id': c.config_id, 'representation': c.representation, 'algorithm': c.algorithm,
                           'select_k': c.select_k, 'params': json.dumps(dict(c.params)), 'selection_cv_f1_macro': s[0],
                           'selection_cv_balanced_accuracy': s[1], 'selected': c == chosen} for c, s in results.items()])
    return chosen, table


def fit_confidence_model(candidate: Candidate, X, data):
    """Group-aware Platt scaling for classifiers that do not expose probabilities."""
    pipeline = build_pipeline(candidate, SEED)
    if hasattr(pipeline.named_steps['clf'], 'predict_proba'):
        return None, 'classifier probability (not calibrated)'
    splits = grouped_splits(data.labels, data.overlap_groups, 3, SEED)
    model = CalibratedClassifierCV(pipeline, method='sigmoid', cv=splits, ensemble=True)
    return model.fit(X, data.labels), 'group-cross-fitted Platt probability'


def fit_anomaly_bundle(data) -> dict:
    """Pre-specified deployment detector: Isolation Forest on the 122 corrected features."""
    X = extract_features(data.matrices, 'combined_122')
    normal = data.labels == NORMAL_LABEL[data.task]
    scaler = StandardScaler().fit(X[normal])
    detector = make_detector('Isolation_Forest', SEED).fit(scaler.transform(X[normal]))
    threshold = oof_normal_threshold('Isolation_Forest', X[normal], data.overlap_groups[normal], SEED)
    return {'scaler': scaler, 'detector': detector, 'threshold': threshold, 'representation': 'combined_122',
            'method': 'Isolation_Forest', 'threshold_policy': 'oof_normal_q95', 'normal_training_records': int(normal.sum())}


def main() -> None:
    FINAL_DIR.mkdir(parents=True, exist_ok=True)
    tables, summary = [], []
    severity = ExperimentalAbnormalitySeverityIndex()
    for task in TASKS:
        data = load_task(task)
        features = {r: extract_features(data.matrices, r) for r in REPRESENTATIONS}
        chosen, table = select_configuration(data, features)
        tables.append(table)
        X = features[chosen.representation]
        pipeline = fit_pipeline(build_pipeline(chosen, SEED), X, data.labels)
        confidence_model, confidence_type = fit_confidence_model(chosen, X, data)
        normal = data.labels == NORMAL_LABEL[task]
        row = table[table.selected].iloc[0]
        fingerprint = hashlib.sha256(''.join(sorted(data.hashes.tolist())).encode()).hexdigest()[:12]
        model_id = f'{task}-{chosen.algorithm}-{chosen.representation}-{fingerprint}'
        bundle = {
            'model_id': model_id, 'task': task, 'candidate': chosen, 'pipeline': pipeline, 'confidence_model': confidence_model,
            'confidence_type': confidence_type, 'classes': data.classes, 'normal_label': NORMAL_LABEL[task],
            'representation': chosen.representation, 'feature_names': feature_names(chosen.representation),
            'normal_feature_median': np.median(X[normal], axis=0), 'anomaly': fit_anomaly_bundle(data),
            'severity_normal_reference': severity.score(data.matrices[normal]),
            'sensor_range': (data.matrices.min(axis=(0, 1)), data.matrices.max(axis=(0, 1))),
            'training_records': len(data.labels), 'training_groups': len(set(data.overlap_groups)),
            'selection_cv_f1_macro_optimistic': float(row.selection_cv_f1_macro), 'sklearn_version': sklearn.__version__, 'seed': SEED,
        }
        path = FINAL_DIR / f'{task.lower()}_final_bundle.joblib'
        joblib.dump(bundle, path)
        summary.append({'task': task, 'model_id': model_id, 'algorithm': chosen.algorithm, 'representation': chosen.representation,
                        'select_k': chosen.select_k, 'params': json.dumps(dict(chosen.params)),
                        'selection_cv_f1_macro_optimistic': row.selection_cv_f1_macro,
                        'selection_cv_balanced_accuracy_optimistic': row.selection_cv_balanced_accuracy,
                        'confidence_type': confidence_type, 'training_records': len(data.labels), 'training_groups': len(set(data.overlap_groups)),
                        'bundle': path.relative_to(ROOT).as_posix()})
        print(f'{task}: {chosen.config_id} selection macro F1={row.selection_cv_f1_macro:.4f}', flush=True)
    pd.concat(tables).to_csv(ARTIFACTS / 'final_selection_all_candidates.csv', index=False)
    pd.DataFrame(summary).to_csv(ARTIFACTS / 'final_selected_models.csv', index=False)


if __name__ == '__main__':
    main()
