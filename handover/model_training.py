"""Train on the training split, select on validation, then freeze every model before test access.

Run:  python -m handover.model_training
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from handover.dataset_loader import require_training_data
from handover.feature_store import FROZEN_MANIFEST, extract_partition
from handover.label_parser import ROBOTS
from handover.model_pipeline import (CLASSES, MODEL_FEATURES, SEED, SIGNAL_GROUPS, BaselineModel, Candidate, HandoverOutcomeModel, WrenchPreprocessor,
                                     candidate_grid, classification_metrics)
from handover.feature_extraction import feature_names

ROOT = Path(__file__).resolve().parents[1]
FEATURES_DIR = ROOT / 'data' / 'processed' / 'handover'
MODEL_DIR = ROOT / 'models' / 'saved' / 'phase7'
ARTIFACTS = ROOT / 'reports' / 'phase7_artifacts'
BUNDLE = MODEL_DIR / 'handover_models.joblib'
TEST_PREDICTIONS = ARTIFACTS / 'test_predictions.csv'


def load_features(partition: str, purpose: str) -> pd.DataFrame:
    path = FEATURES_DIR / f'{partition}_features.csv'
    if path.exists():
        return pd.read_csv(path)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    frame, excluded = extract_partition(ROOT, partition, purpose)
    frame.to_csv(path, index=False)
    excluded.to_csv(FEATURES_DIR / f'{partition}_excluded.csv', index=False)
    return frame


def select_candidate(train: pd.DataFrame, val: pd.DataFrame, candidates: list[Candidate], use_robot_indicator: bool = True) -> tuple[pd.DataFrame, Candidate]:
    """Fit each candidate on training rows and rank it on validation rows."""
    rows = []
    for order, candidate in enumerate(candidates):
        model = HandoverOutcomeModel(candidate, use_robot_indicator=use_robot_indicator).fit(train)
        scores = classification_metrics(val.outcome, model.predict(val))
        rows.append({'order': order, 'candidate': candidate.name, 'algorithm': candidate.algorithm, 'scaling': candidate.scaling, **scores})
    board = pd.DataFrame(rows).sort_values(['macro_f1', 'balanced_accuracy', 'order'], ascending=[False, False, True]).reset_index(drop=True)
    return board, candidates[int(board.order.iloc[0])]


def signal_importance(model: HandoverOutcomeModel, val: pd.DataFrame, repeats: int = 30) -> pd.DataFrame:
    """Permutation importance on validation rows, shuffling all features of one signal together."""
    rng = np.random.default_rng(SEED)
    y = val.outcome.to_numpy(dtype=int)
    base = f1_score(y, model.predict(val), labels=CLASSES, average='macro', zero_division=0)
    rows = []
    for signal in SIGNAL_GROUPS:
        columns = [f for f in model.features if f.startswith(f'{signal}_')]
        drops = []
        for _ in range(repeats):
            shuffled = val.copy()
            shuffled[columns] = val[columns].to_numpy()[rng.permutation(len(val))]
            drops.append(base - f1_score(y, model.predict(shuffled), labels=CLASSES, average='macro', zero_division=0))
        rows.append({'signal': signal, 'macro_f1_drop_mean': float(np.mean(drops)), 'macro_f1_drop_sd': float(np.std(drops))})
    return pd.DataFrame(rows).sort_values('macro_f1_drop_mean', ascending=False).reset_index(drop=True)


def main() -> None:
    if TEST_PREDICTIONS.exists():
        raise RuntimeError('Test predictions already exist, so the models must not be selected again.')
    ARTIFACTS.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    gate = require_training_data(ROOT)
    train, val = load_features('training', 'model_training'), load_features('val', 'model_selection')
    if set(train.key) & set(val.key) or set(train.partition) != {'training'} or set(val.partition) != {'val'}:
        raise ValueError('Training and validation rows are not separated.')

    board, chosen = select_candidate(train, val, candidate_grid())
    board.to_csv(ARTIFACTS / 'validation_leaderboard.csv', index=False)
    main_model = HandoverOutcomeModel(chosen).fit(train)

    baselines = {kind: BaselineModel(kind).fit(train) for kind in ('majority', 'metadata', 'duration')}
    reference = [{'model': f'baseline_{k}', **classification_metrics(val.outcome, m.predict(val))} for k, m in baselines.items()]
    reference.append({'model': 'selected_model', **classification_metrics(val.outcome, main_model.predict(val))})
    all_features = HandoverOutcomeModel(chosen, features=tuple(feature_names())).fit(train)
    reference.append({'model': 'sensitivity_selected_with_all_138_features', **classification_metrics(val.outcome, all_features.predict(val))})
    pd.DataFrame(reference).to_csv(ARTIFACTS / 'validation_reference_models.csv', index=False)
    signal_importance(main_model, val).to_csv(ARTIFACTS / 'validation_signal_importance.csv', index=False)

    source_models, source_rows, target_stats = {}, [], {}
    for robot in ROBOTS:
        source_train, source_val = train[train.robot == robot], val[val.robot == robot]
        source_board, source_choice = select_candidate(source_train, source_val, candidate_grid(('global',)), use_robot_indicator=False)
        source_board.insert(0, 'source_robot', robot); source_rows.append(source_board)
        source_models[robot] = HandoverOutcomeModel(source_choice, use_robot_indicator=False).fit(source_train)
        target_stats[robot] = WrenchPreprocessor._stats(source_train, MODEL_FEATURES)
    pd.concat(source_rows).to_csv(ARTIFACTS / 'validation_source_robot_leaderboards.csv', index=False)

    joblib.dump({'main': main_model, 'baselines': baselines, 'source_models': source_models, 'unlabelled_training_stats': target_stats}, BUNDLE)
    manifest = {'bundle': BUNDLE.name, 'bundle_sha256': hashlib.sha256(BUNDLE.read_bytes()).hexdigest(), 'model_id': f'HANDOVER-{chosen.algorithm}-{hashlib.sha256(chosen.name.encode()).hexdigest()[:12]}',
                'selected_candidate': chosen.to_dict(), 'source_candidates': {r: m.candidate.to_dict() for r, m in source_models.items()}, 'candidates_compared': len(board),
                'feature_count': len(MODEL_FEATURES), 'training_trials': len(train), 'validation_trials': len(val), 'training_gate_status': gate['status'],
                'excluded_training_trials': gate['excluded_flat_trials'], 'selection_metric': 'validation macro F1, then balanced accuracy, then grid order',
                'fitted_on': 'training partition only'}
    (ROOT / FROZEN_MANIFEST).write_text(json.dumps(manifest, indent=2))
    print(board.head(8)[['candidate', 'macro_f1', 'balanced_accuracy', 'accuracy']].to_string())
    print(pd.DataFrame(reference).round(3).to_string())
    print(json.dumps({k: manifest[k] for k in ('model_id', 'selected_candidate', 'source_candidates', 'training_gate_status')}, indent=2))


if __name__ == '__main__':
    main()
