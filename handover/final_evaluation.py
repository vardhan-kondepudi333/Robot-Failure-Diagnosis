"""Evaluate the frozen Handover models once on the test partition.

Predictions are written before any metric is calculated. If the prediction file already exists,
it is reused and the test sensor data are not read again.

Run:  python -m handover.final_evaluation --rehearse   (checks the code on validation data)
      python -m handover.final_evaluation              (one-time test evaluation)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from handover.feature_store import FROZEN_MANIFEST, extract_partition
from handover.label_parser import ROBOTS
from handover.model_pipeline import SEED, bootstrap_intervals, classification_metrics, confusion_table, per_class_table
from handover.model_training import ARTIFACTS, BUNDLE, FEATURES_DIR, ROOT, TEST_PREDICTIONS

MAIN = 'main_all_robots'
SHORT = {'Toyota HSR': 'HSR', 'Kinova Gen3': 'Kinova'}


def load_frozen_bundle() -> tuple[dict, dict]:
    manifest = json.loads((ROOT / FROZEN_MANIFEST).read_text())
    if hashlib.sha256(BUNDLE.read_bytes()).hexdigest() != manifest['bundle_sha256']:
        raise RuntimeError('The saved model bundle does not match the frozen manifest.')
    return joblib.load(BUNDLE), manifest


def build_predictions(frame: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Apply every frozen model to its pre-specified trials."""
    rows = []

    def add(experiment, part, predicted):
        rows.append(pd.DataFrame({'experiment': experiment, 'key': part.key.to_numpy(), 'robot': part.robot.to_numpy(), 'task': part.task.to_numpy(),
                                  'y_true': part.outcome.to_numpy(dtype=int), 'y_pred': np.asarray(predicted, dtype=int)}))

    add(MAIN, frame, bundle['main'].predict(frame))
    for kind, model in bundle['baselines'].items():
        add(f'baseline_{kind}', frame, model.predict(frame))
    for source in ROBOTS:
        target = next(r for r in ROBOTS if r != source)
        model = bundle['source_models'][source]
        own, other = frame[frame.robot == source], frame[frame.robot == target]
        add(f'within_{SHORT[source]}', own, model.predict(own))
        add(f'cross_{SHORT[source]}_to_{SHORT[target]}_no_adaptation', other, model.predict(other))
        add(f'cross_{SHORT[source]}_to_{SHORT[target]}_target_normalised', other, model.predict(other, bundle['unlabelled_training_stats'][target]))
    return pd.concat(rows, ignore_index=True)


def paired_difference(y_true, cross_pred, within_pred, repeats: int) -> dict:
    """Bootstrap the macro F1 difference between two models scored on the same trials."""
    y_true, cross_pred, within_pred = (np.asarray(a, dtype=int) for a in (y_true, cross_pred, within_pred))
    rng = np.random.default_rng(SEED)
    observed = classification_metrics(y_true, cross_pred)['macro_f1'] - classification_metrics(y_true, within_pred)['macro_f1']
    draws = []
    for _ in range(repeats):
        i = rng.integers(0, y_true.size, y_true.size)
        draws.append(classification_metrics(y_true[i], cross_pred[i])['macro_f1'] - classification_metrics(y_true[i], within_pred[i])['macro_f1'])
    return {'macro_f1_difference': observed, 'ci95_low': float(np.quantile(draws, .025)), 'ci95_high': float(np.quantile(draws, .975))}


def score_row(label: str, part: pd.DataFrame, repeats: int) -> dict:
    scores = classification_metrics(part.y_true, part.y_pred)
    intervals = bootstrap_intervals(part.y_true, part.y_pred, repeats)
    return {'evaluation': label, **scores, 'macro_f1_ci95_low': intervals['macro_f1_ci95'][0], 'macro_f1_ci95_high': intervals['macro_f1_ci95'][1],
            'accuracy_ci95_low': intervals['accuracy_ci95'][0], 'accuracy_ci95_high': intervals['accuracy_ci95'][1]}


def summarise(predictions: pd.DataFrame, labelled_trials: int, out: Path, repeats: int) -> pd.DataFrame:
    metrics = pd.DataFrame([score_row(name, part, repeats) for name, part in predictions.groupby('experiment', sort=False)])
    metrics.to_csv(out / 'test_metrics.csv', index=False)
    main = predictions[predictions.experiment == MAIN]
    groups = [score_row(f'robot: {k}', p, repeats) for k, p in main.groupby('robot')] + [score_row(f'task: {k}', p, repeats) for k, p in main.groupby('task')]
    pd.DataFrame(groups).to_csv(out / 'test_subgroups.csv', index=False)
    per_class_table(main.y_true, main.y_pred).to_csv(out / 'test_per_class.csv', index=False)
    confusion_table(main.y_true, main.y_pred).to_csv(out / 'test_confusion_matrix.csv')
    differences = []
    for source in ROBOTS:
        target = next(r for r in ROBOTS if r != source)
        within = predictions[predictions.experiment == f'within_{SHORT[target]}'].set_index('key')
        for mode in ('no_adaptation', 'target_normalised'):
            name = f'cross_{SHORT[source]}_to_{SHORT[target]}_{mode}'
            cross = predictions[predictions.experiment == name].set_index('key').loc[within.index]
            differences.append({'experiment': name, 'compared_with': f'within_{SHORT[target]}', **paired_difference(within.y_true, cross.y_pred, within.y_pred, repeats)})
    pd.DataFrame(differences).to_csv(out / 'cross_robot_differences.csv', index=False)
    correct = int((main.y_true == main.y_pred).sum())
    coverage = {'labelled_trials': labelled_trials, 'scored_trials': len(main), 'excluded_trials': labelled_trials - len(main), 'correct': correct,
                'accuracy_on_scored_trials': correct / len(main), 'accuracy_counting_excluded_as_wrong': correct / labelled_trials}
    (out / 'test_coverage.json').write_text(json.dumps(coverage, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--rehearse', action='store_true', help='Run the same code on validation data without touching the test partition.')
    args = parser.parse_args()
    bundle, manifest = load_frozen_bundle()
    if args.rehearse:
        out = ARTIFACTS / 'rehearsal_on_validation'; out.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(FEATURES_DIR / 'val_features.csv')
        metrics = summarise(build_predictions(frame, bundle), 101, out, 20)
        print('Rehearsal finished on validation data:', len(metrics), 'experiments.')
        return
    if TEST_PREDICTIONS.exists():
        predictions = pd.read_csv(TEST_PREDICTIONS)
        labelled = len(pd.read_csv(FEATURES_DIR / 'test_features.csv')) + len(pd.read_csv(FEATURES_DIR / 'test_excluded.csv'))
    else:
        frame, excluded = extract_partition(ROOT, 'test', 'frozen_model_evaluation')
        frame.to_csv(FEATURES_DIR / 'test_features.csv', index=False); excluded.to_csv(FEATURES_DIR / 'test_excluded.csv', index=False)
        predictions = build_predictions(frame, bundle)
        predictions.to_csv(TEST_PREDICTIONS, index=False)
        labelled = len(frame) + len(excluded)
    metrics = summarise(predictions, labelled, ARTIFACTS, 2000)
    print(manifest['model_id'])
    print(metrics.round(3).to_string())


if __name__ == '__main__':
    main()
