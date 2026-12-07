"""Candidate pipelines and hyperparameter grids for the Phase 5 evaluation.

Every preprocessing step that learns from data lives inside the sklearn Pipeline, so it
is refitted on the training portion of each fold.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

REPRESENTATIONS = ('raw_90', 'statistical_90', 'physics_13', 'combined_122')
SELECT_K_OPTIONS = ('all', 30)

ALGORITHM_GRIDS = {
    'Logistic_Regression': [{'C': c} for c in (0.1, 1.0, 10.0)],
    'Support_Vector_Machine': [{'C': c, 'gamma': g} for c, g in itertools.product((1.0, 10.0), ('scale', 0.01))],
    'Random_Forest': [{'n_estimators': 200, 'max_depth': d, 'min_samples_leaf': 1} for d in (None, 6)],
    'Extra_Trees': [{'n_estimators': 200, 'max_depth': d, 'min_samples_leaf': 1} for d in (None, 6)],
    'Gradient_Boosting': [{'n_estimators': 100, 'learning_rate': lr, 'max_depth': 2} for lr in (0.05, 0.1)],
    'Hist_Gradient_Boosting': [{'max_iter': 100, 'learning_rate': lr, 'max_depth': 3, 'min_samples_leaf': 5}
                               for lr in (0.05, 0.1)],
    'K_Nearest_Neighbors': [{'n_neighbors': k, 'weights': 'distance'} for k in (3, 5, 7)],
    'Decision_Tree': [{'max_depth': d, 'min_samples_leaf': l} for d, l in ((3, 1), (5, 1), (5, 3))],
}
ALGORITHMS = tuple(ALGORITHM_GRIDS)


@dataclass(frozen=True)
class Candidate:
    representation: str
    algorithm: str
    select_k: object
    params: tuple = field(default=())

    @property
    def config_id(self) -> str:
        p = ','.join(f'{k}={v}' for k, v in self.params)
        return f'{self.representation}|{self.algorithm}|k={self.select_k}|{p}'


def _classifier(algorithm: str, params: dict, seed: int):
    if algorithm == 'Logistic_Regression':
        return LogisticRegression(max_iter=5000, class_weight='balanced', random_state=seed, **params)
    if algorithm == 'Support_Vector_Machine':
        return SVC(kernel='rbf', class_weight='balanced', random_state=seed, **params)
    if algorithm == 'Random_Forest':
        return RandomForestClassifier(class_weight='balanced', random_state=seed, n_jobs=1, **params)
    if algorithm == 'Extra_Trees':
        return ExtraTreesClassifier(class_weight='balanced', random_state=seed, n_jobs=1, **params)
    if algorithm == 'Gradient_Boosting':
        return GradientBoostingClassifier(random_state=seed, **params)
    if algorithm == 'Hist_Gradient_Boosting':
        return HistGradientBoostingClassifier(class_weight='balanced', random_state=seed, early_stopping=False, **params)
    if algorithm == 'K_Nearest_Neighbors':
        return KNeighborsClassifier(**params)
    if algorithm == 'Decision_Tree':
        return DecisionTreeClassifier(class_weight='balanced', random_state=seed, **params)
    if algorithm == 'Dummy_Most_Frequent':
        return DummyClassifier(strategy='most_frequent')
    raise ValueError(f'Unknown algorithm {algorithm!r}')


def build_pipeline(candidate: Candidate, seed: int = 42) -> Pipeline:
    """Build an unfitted pipeline; all learned preprocessing is fold-local."""
    steps = [('variance', VarianceThreshold()), ('scaler', StandardScaler())]
    if candidate.select_k != 'all':
        steps.append(('select', SelectKBest(f_classif, k=candidate.select_k)))
    steps.append(('clf', _classifier(candidate.algorithm, dict(candidate.params), seed)))
    return Pipeline(steps)


def fit_pipeline(pipeline: Pipeline, X, y) -> Pipeline:
    """Fit a pipeline, applying balanced sample weights where class_weight is unavailable."""
    if isinstance(pipeline.named_steps['clf'], GradientBoostingClassifier):
        return pipeline.fit(X, y, clf__sample_weight=compute_sample_weight('balanced', y))
    return pipeline.fit(X, y)


def candidate_grid(representations=REPRESENTATIONS, algorithms=ALGORITHMS) -> list[Candidate]:
    """Enumerate candidates, simplest settings first so ties resolve deterministically."""
    grid = []
    for representation in representations:
        options = ('all',) if representation == 'physics_13' else SELECT_K_OPTIONS
        for algorithm in algorithms:
            for params in ALGORITHM_GRIDS[algorithm]:
                for k in options:
                    grid.append(Candidate(representation, algorithm, k, tuple(sorted(params.items(), key=lambda kv: kv[0]))))
    return grid
