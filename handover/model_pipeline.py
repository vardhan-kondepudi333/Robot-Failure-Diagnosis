"""Models, preprocessing and metrics for Handover outcome classification."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.svm import SVC

from handover.feature_extraction import CHANNELS, MAGNITUDES, feature_names
from handover.label_parser import ROBOTS, TASKS

SEED = 42
CLASSES = (0, 1, 2, 3)
CLASS_NAMES = ('success', 'no approach', 'no grasp or release', 'drop')
# Squared-signal integrals grow with recording length, so they act as a proxy for trial duration.
MODEL_FEATURES = tuple(f for f in feature_names() if not f.endswith('_integrated_square'))
SIGNAL_GROUPS = tuple(CHANNELS) + tuple(MAGNITUDES)


@dataclass(frozen=True)
class Candidate:
    algorithm: str
    params: tuple
    scaling: str

    @property
    def name(self) -> str:
        return f'{self.algorithm}|{self.scaling}|' + ','.join(f'{k}={v}' for k, v in self.params)

    def to_dict(self) -> dict:
        return {**asdict(self), 'params': dict(self.params), 'name': self.name}


ALGORITHM_GRID = {
    'Logistic_Regression': [{'C': c} for c in (0.1, 1.0, 10.0)],
    'SVM_RBF': [{'C': c, 'gamma': g} for c in (1.0, 10.0) for g in ('scale', 0.003)],
    'Random_Forest': [{'min_samples_leaf': m} for m in (1, 3, 5)],
    'Extra_Trees': [{'min_samples_leaf': m} for m in (1, 3, 5)],
    'Hist_Gradient_Boosting': [{'learning_rate': l, 'max_depth': d} for l in (0.03, 0.1) for d in (2, 3)],
}


def candidate_grid(scalings=('global', 'per_robot')) -> list[Candidate]:
    return [Candidate(a, tuple(sorted(p.items())), s) for s in scalings for a, grid in ALGORITHM_GRID.items() for p in grid]


def make_classifier(candidate: Candidate):
    p = dict(candidate.params)
    if candidate.algorithm == 'Logistic_Regression':
        return LogisticRegression(max_iter=5000, class_weight='balanced', random_state=SEED, **p)
    if candidate.algorithm == 'SVM_RBF':
        return SVC(kernel='rbf', class_weight='balanced', probability=True, random_state=SEED, **p)
    if candidate.algorithm == 'Random_Forest':
        return RandomForestClassifier(n_estimators=500, class_weight='balanced_subsample', random_state=SEED, n_jobs=-1, **p)
    if candidate.algorithm == 'Extra_Trees':
        return ExtraTreesClassifier(n_estimators=500, class_weight='balanced', random_state=SEED, n_jobs=-1, **p)
    if candidate.algorithm == 'Hist_Gradient_Boosting':
        return HistGradientBoostingClassifier(max_iter=200, class_weight='balanced', random_state=SEED, **p)
    raise ValueError(f'Unknown algorithm {candidate.algorithm!r}.')


class WrenchPreprocessor:
    """Standardise wrench features using statistics learned from training rows only."""

    def __init__(self, scaling: str, features=MODEL_FEATURES, use_robot_indicator: bool = True):
        if scaling not in ('global', 'per_robot'):
            raise ValueError(f'Unknown scaling {scaling!r}.')
        self.scaling, self.features, self.use_robot_indicator = scaling, tuple(features), use_robot_indicator

    @staticmethod
    def _stats(frame: pd.DataFrame, features) -> tuple[np.ndarray, np.ndarray]:
        values = frame[list(features)].to_numpy(dtype=float)
        std = values.std(axis=0)
        return values.mean(axis=0), np.where(std > 0, std, 1.0)

    def fit(self, frame: pd.DataFrame) -> 'WrenchPreprocessor':
        self.global_stats_ = self._stats(frame, self.features)
        self.robot_stats_ = {r: self._stats(part, self.features) for r, part in frame.groupby('robot')} if self.scaling == 'per_robot' else {}
        return self

    def transform(self, frame: pd.DataFrame, override_stats: tuple | None = None) -> np.ndarray:
        values = frame[list(self.features)].to_numpy(dtype=float)
        scaled = np.zeros_like(values)
        if override_stats is not None:
            scaled = (values - override_stats[0]) / override_stats[1]
        elif self.scaling == 'global':
            scaled = (values - self.global_stats_[0]) / self.global_stats_[1]
        else:
            robots = frame['robot'].to_numpy()
            unknown = sorted(set(robots) - set(self.robot_stats_))
            if unknown:
                raise ValueError(f'No training statistics for robot(s) {unknown}.')
            for robot, (mean, std) in self.robot_stats_.items():
                mask = robots == robot
                scaled[mask] = (values[mask] - mean) / std
        columns = [scaled, (frame['task'].to_numpy() == TASKS[0]).astype(float)[:, None]]
        if self.use_robot_indicator:
            columns.append((frame['robot'].to_numpy() == ROBOTS[0]).astype(float)[:, None])
        return np.hstack(columns)


class HandoverOutcomeModel:
    """A fitted preprocessor and classifier that work directly on feature tables."""

    def __init__(self, candidate: Candidate, features=MODEL_FEATURES, use_robot_indicator: bool = True):
        self.candidate, self.features, self.use_robot_indicator = candidate, tuple(features), use_robot_indicator

    def fit(self, frame: pd.DataFrame) -> 'HandoverOutcomeModel':
        forbidden = set(frame.partition.unique()) - {'training'}
        if forbidden:
            raise ValueError(f'Models may only be fitted on training rows, got {sorted(forbidden)}.')
        self.preprocessor_ = WrenchPreprocessor(self.candidate.scaling, self.features, self.use_robot_indicator).fit(frame)
        self.classifier_ = make_classifier(self.candidate).fit(self.preprocessor_.transform(frame), frame.outcome.to_numpy(dtype=int))
        self.reference_medians_ = frame[list(self.features)].median()
        self.classes_ = tuple(int(c) for c in self.classifier_.classes_)
        return self

    def predict_proba(self, frame: pd.DataFrame, override_stats: tuple | None = None) -> np.ndarray:
        return self.classifier_.predict_proba(self.preprocessor_.transform(frame, override_stats))

    def predict(self, frame: pd.DataFrame, override_stats: tuple | None = None) -> np.ndarray:
        return np.asarray(self.classes_)[self.predict_proba(frame, override_stats).argmax(axis=1)]

    def explain_signals(self, frame: pd.DataFrame, top: int = 5) -> list[dict]:
        """Measure how much the predicted class probability falls when one signal is set to its training median."""
        if len(frame) != 1:
            raise ValueError('Explanations are produced for one recording at a time.')
        proba = self.predict_proba(frame)[0]
        chosen = int(proba.argmax())
        effects = []
        for signal in SIGNAL_GROUPS:
            columns = [f for f in self.features if f.startswith(f'{signal}_')]
            changed = frame.copy()
            changed[columns] = self.reference_medians_[columns].to_numpy()[None, :]
            effects.append({'signal': signal, 'effect': float(proba[chosen] - self.predict_proba(changed)[0][chosen])})
        return sorted(effects, key=lambda e: abs(e['effect']), reverse=True)[:top]


class BaselineModel:
    """Reference models: most frequent class, task and robot only, or duration with task and robot."""

    def __init__(self, kind: str):
        if kind not in ('majority', 'metadata', 'duration'):
            raise ValueError(f'Unknown baseline {kind!r}.')
        self.kind = kind

    def _design(self, frame: pd.DataFrame) -> np.ndarray:
        columns = [(frame['task'].to_numpy() == TASKS[0]).astype(float), (frame['robot'].to_numpy() == ROBOTS[0]).astype(float)]
        if self.kind == 'duration':
            columns.append((np.log(frame['duration_s'].to_numpy(dtype=float)) - self.log_mean_) / self.log_std_)
        return np.column_stack(columns)

    def fit(self, frame: pd.DataFrame) -> 'BaselineModel':
        y = frame.outcome.to_numpy(dtype=int)
        self.majority_ = int(np.bincount(y, minlength=4).argmax())
        if self.kind == 'duration':
            log_duration = np.log(frame['duration_s'].to_numpy(dtype=float))
            self.log_mean_, self.log_std_ = float(log_duration.mean()), float(log_duration.std())
        if self.kind != 'majority':
            self.classifier_ = LogisticRegression(max_iter=5000, class_weight='balanced', random_state=SEED).fit(self._design(frame), y)
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.kind == 'majority':
            return np.full(len(frame), self.majority_, dtype=int)
        return self.classifier_.predict(self._design(frame)).astype(int)


def classification_metrics(y_true, y_pred) -> dict:
    """Four-class metrics plus failure detection, where any non-success outcome counts as failure."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    failure_true, failure_pred = y_true != 0, y_pred != 0
    return {'n': int(y_true.size), 'accuracy': float(accuracy_score(y_true, y_pred)),
            'macro_f1': float(f1_score(y_true, y_pred, labels=CLASSES, average='macro', zero_division=0)),
            'balanced_accuracy': float(np.mean([np.mean(y_pred[y_true == c] == c) for c in CLASSES if (y_true == c).any()])),
            'failure_detection_f1': float(f1_score(failure_true, failure_pred, zero_division=0)),
            'failure_detection_balanced_accuracy': float(balanced_accuracy_score(failure_true, failure_pred)) if len(set(failure_true)) == 2 else float('nan')}


def bootstrap_intervals(y_true, y_pred, repeats: int = 2000, seed: int = SEED) -> dict:
    """Percentile 95% intervals from resampling trials. Participant IDs are unavailable."""
    y_true, y_pred = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(repeats):
        index = rng.integers(0, y_true.size, y_true.size)
        draws.append(classification_metrics(y_true[index], y_pred[index]))
    table = pd.DataFrame(draws).drop(columns='n')
    return {f'{c}_ci95': (float(table[c].quantile(.025)), float(table[c].quantile(.975))) for c in table}


def per_class_table(y_true, y_pred) -> pd.DataFrame:
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=CLASSES, zero_division=0)
    return pd.DataFrame({'outcome': CLASS_NAMES, 'precision': precision, 'recall': recall, 'f1': f1, 'support': support})


def confusion_table(y_true, y_pred) -> pd.DataFrame:
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=CLASSES), index=[f'true: {c}' for c in CLASS_NAMES], columns=[f'predicted: {c}' for c in CLASS_NAMES])
