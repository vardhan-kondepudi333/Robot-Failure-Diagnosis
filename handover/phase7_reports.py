"""Generate the Phase 7 reports from saved experiment files.

Run:  python -m handover.phase7_reports
"""
from __future__ import annotations

import json
import re

import pandas as pd

from handover.feature_store import FROZEN_MANIFEST
from handover.model_training import ARTIFACTS, FEATURES_DIR, ROOT

REPORTS = ROOT / 'reports'
NOTICE_MARK = '<!-- phase7-notice -->'
README_MARK = '<!-- phase7-status -->'
STALE_REPORTS = ('phase6_completion_summary.md', 'handover_model_results.md', 'cross_robot_generalisation.md', 'unified_health_monitoring_architecture.md',
                 'handover_training_archive_audit.md', 'handover_dataset_integrity.md')
LABELS = {'main_all_robots': 'Selected model (both robots)', 'baseline_majority': 'Baseline: most frequent class', 'baseline_metadata': 'Baseline: task and robot only',
          'baseline_duration': 'Baseline: duration, task and robot', 'within_HSR': 'Trained on HSR, tested on HSR', 'within_Kinova': 'Trained on Kinova, tested on Kinova',
          'cross_HSR_to_Kinova_no_adaptation': 'HSR to Kinova, no adaptation', 'cross_HSR_to_Kinova_target_normalised': 'HSR to Kinova, target-normalised',
          'cross_Kinova_to_HSR_no_adaptation': 'Kinova to HSR, no adaptation', 'cross_Kinova_to_HSR_target_normalised': 'Kinova to HSR, target-normalised'}


def f(value, digits=3) -> str:
    return f'{value:.{digits}f}'


def ci(row, name='macro_f1') -> str:
    return f'{f(row[f"{name}_ci95_low"])} to {f(row[f"{name}_ci95_high"])}'


def table(headers, rows) -> str:
    lines = ['| ' + ' | '.join(headers) + ' |', '|' + '---|' * len(headers)]
    return '\n'.join(lines + ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows])


def metric_rows(metrics, names):
    return [[LABELS[n], int(metrics.loc[n, 'n']), f(metrics.loc[n, 'accuracy']), f(metrics.loc[n, 'macro_f1']), ci(metrics.loc[n]), f(metrics.loc[n, 'balanced_accuracy'])] for n in names]


METRIC_HEADERS = ['Model', 'Trials', 'Accuracy', 'Macro F1', 'Macro F1 95% CI', 'Balanced accuracy']


def load() -> dict:
    a = ARTIFACTS
    return {'manifest': json.loads((ROOT / FROZEN_MANIFEST).read_text()), 'metrics': pd.read_csv(a / 'test_metrics.csv').set_index('evaluation'), 'groups': pd.read_csv(a / 'test_subgroups.csv'),
            'classes': pd.read_csv(a / 'test_per_class.csv'), 'confusion': pd.read_csv(a / 'test_confusion_matrix.csv', index_col=0), 'coverage': json.loads((a / 'test_coverage.json').read_text()),
            'differences': pd.read_csv(a / 'cross_robot_differences.csv'), 'reference': pd.read_csv(a / 'validation_reference_models.csv').set_index('model'), 'board': pd.read_csv(a / 'validation_leaderboard.csv'),
            'importance': pd.read_csv(a / 'validation_signal_importance.csv'), 'sources': pd.read_csv(a / 'validation_source_robot_leaderboards.csv'),
            'excluded': pd.concat(pd.read_csv(FEATURES_DIR / f'{p}_excluded.csv') for p in ('training', 'val', 'test')),
            'durations': {p: float(pd.read_csv(FEATURES_DIR / f'{p}_features.csv', usecols=['duration_s']).duration_s.median()) for p in ('training', 'val', 'test')}}


def model_results(d) -> str:
    m, main = d['metrics'], d['metrics'].loc['main_all_robots']
    best_baseline = m.loc[['baseline_majority', 'baseline_metadata', 'baseline_duration'], 'macro_f1_ci95_high'].max()
    verdict = ('The selected model scored above all three baselines, because its macro F1 interval lies entirely above theirs.' if main.macro_f1_ci95_low > best_baseline
               else 'The macro F1 interval of the selected model overlaps at least one baseline, so a clear improvement is not shown.')
    always = m.loc['baseline_majority']
    chosen = d['manifest']['selected_candidate']
    return f"""# Handover Model Results (Phase 7)

**Status: COMPLETED. The frozen model was evaluated once on the test partition.**

## Result

Macro F1 on the test partition is **{f(main.macro_f1)}** (95% CI {ci(main)}), and accuracy is **{f(main.accuracy)}** on {int(main.n)} trials. Random guessing across four balanced outcomes gives about 0.25. {verdict}

This is a moderate result. Use it as evidence that wrench signals carry outcome information, not as evidence of a deployable handover monitor.

{table(METRIC_HEADERS, metric_rows(m, ['main_all_robots', 'baseline_majority', 'baseline_metadata', 'baseline_duration']))}

Test coverage: {d['coverage']['scored_trials']} of {d['coverage']['labelled_trials']} labelled trials were scored. Counting the {d['coverage']['excluded_trials']} excluded recordings as wrong gives accuracy {f(d['coverage']['accuracy_counting_excluded_as_wrong'])}.

## Results by outcome

{table(['Outcome', 'Precision', 'Recall', 'F1', 'Trials'], [[r.outcome, f(r.precision), f(r.recall), f(r.f1), int(r.support)] for r in d['classes'].itertuples()])}

## Confusion matrix

{table(['True outcome'] + list(d['confusion'].columns), [[i] + [int(v) for v in row] for i, row in zip(d['confusion'].index, d['confusion'].to_numpy())])}

## Failure detection

Treating every non-success outcome as a failure gives F1 {f(main.failure_detection_f1)} and balanced accuracy {f(main.failure_detection_balanced_accuracy)}. Always predicting failure already gives F1 {f(always.failure_detection_f1)}, because most trials are failures. Balanced accuracy is therefore the meaningful figure, and it shows only weak separation of successful handovers.

## Results by robot and task

{table(['Group', 'Trials', 'Accuracy', 'Macro F1', 'Macro F1 95% CI'], [[r['evaluation'], int(r['n']), f(r['accuracy']), f(r['macro_f1']), ci(r)] for _, r in d['groups'].iterrows()])}

## How the model was chosen

- **Input:** {d['manifest']['feature_count']} wrench features, the handover task and the robot type.
- **Target:** four outcomes: success, no approach, no grasp or release, and drop.
- **Training:** {d['manifest']['training_trials']} trials from the training partition only.
- **Selection:** {d['manifest']['candidates_compared']} configurations ranked by macro F1 on {d['manifest']['validation_trials']} validation trials.
- **Selected:** {chosen['algorithm']} with {chosen['params']}, using {chosen['scaling']} scaling. Validation macro F1 was {f(d['reference'].loc['selected_model', 'macro_f1'])}, which is optimistic because validation data chose the model.
- **Model identifier:** `{d['manifest']['model_id']}`

Keeping all 138 features scored {f(d['reference'].loc['sensitivity_selected_with_all_138_features', 'macro_f1'])} on validation. The 8 `integrated_square` features were still excluded as decided beforehand, because they grow with recording length.

## Signals that mattered most

Measured on validation data by shuffling all features of one signal together.

{table(['Signal', 'Macro F1 drop', 'SD'], [[r.signal, f(r.macro_f1_drop_mean), f(r.macro_f1_drop_sd)] for r in d['importance'].itertuples()])}
"""


def cross_robot(d) -> str:
    m, diff = d['metrics'], d['differences']
    all_worse = bool((diff.ci95_high < 0).all())
    verdict = ('**Cross-robot generalisation was tested and was not demonstrated.** In all four cross-robot tests, macro F1 was significantly lower than a model trained on the target robot.' if all_worse
               else '**Cross-robot generalisation was tested. At least one experiment was not clearly worse than the same-robot reference, so review each row below.**')
    names = ['within_HSR', 'cross_Kinova_to_HSR_no_adaptation', 'cross_Kinova_to_HSR_target_normalised', 'within_Kinova', 'cross_HSR_to_Kinova_no_adaptation', 'cross_HSR_to_Kinova_target_normalised']
    return f"""# Cross-Robot Generalisation Results (Phase 7)

**Status: COMPLETED. The result is negative.**

{verdict}

## Design

- Each source model was trained only on one robot's training trials and selected only on that robot's validation trials.
- Each model was then tested on the other robot's test trials, with no target labels used.
- **No adaptation:** target signals were scaled with the source robot's statistics.
- **Target-normalised:** target signals were scaled with statistics from the target robot's unlabelled training trials.

## Results

{table(METRIC_HEADERS, metric_rows(m, names))}

## Difference from the same-robot reference

{table(['Experiment', 'Compared with', 'Macro F1 difference', '95% CI'], [[LABELS[r.experiment], LABELS[r.compared_with], f(r.macro_f1_difference), f'{f(r.ci95_low)} to {f(r.ci95_high)}'] for r in diff.itertuples()])}

## Interpretation limits

- Toyota HSR wrench values come from a wrist sensor, while Kinova Gen3 values are simulated from joint torques. Robot differences and sensing differences cannot be separated here.
- Only two robots were tested, and Kinova has few trials ({int(m.loc['within_Kinova', 'n'])} test trials).
"""


def summary(d, tests: str) -> str:
    main = d['metrics'].loc['main_all_robots']
    counts = d['excluded'].groupby('partition').size()
    return f"""# Phase 7 Completion Summary

| Work item | Status |
|---|---|
| Training archive download and checksum | COMPLETED |
| Flat-recording exclusion rule | COMPLETED |
| Handover failure classification | COMPLETED |
| One-time test evaluation | COMPLETED |
| Cross-robot generalisation | COMPLETED: not demonstrated |
| Handover explainability | COMPLETED, EXPERIMENTAL |
| Unified prediction interface | COMPLETED for UCI and Handover |
| Automated tests | COMPLETED: {tests} |

## Main result

The selected model reached macro F1 **{f(main.macro_f1)}** (95% CI {ci(main)}) and accuracy **{f(main.accuracy)}** on {int(main.n)} test trials.

## Data used

| Partition | Labelled | Used | Excluded as flat |
|---|---|---|---|
| Training | 337 | {d['manifest']['training_trials']} | {counts['training']} |
| Validation | 101 | {d['manifest']['validation_trials']} | {counts['val']} |
| Test | 151 | {d['coverage']['scored_trials']} | {counts['test']} |

All {len(d['excluded'])} excluded recordings are from Toyota HSR. The rule depends only on the wrench signal: a recording is excluded when all six channels are constant.

## Methodological decisions

1. Flat recordings were excluded from every partition using one rule fixed before training.
2. `human_activity.npy`, `robot_actions.npy` and trial duration were not model inputs. The 8 `integrated_square` features were removed because they grow with recording length.
3. Models were fitted only on training trials, and validation trials were used only for selection. Neither validation nor test trials were used to fit a final model.
4. The bundle and manifest were frozen before test features were extracted. The evaluation code was rehearsed on validation data, and test predictions were saved before metrics were calculated.
5. The older tests that expected the archive to be missing were updated for the new data state.

## Limitations

- The dataset has no participant identifiers, so the datasheet's subject-based split could not be verified, and confidence intervals resample trials rather than participants.
- Median recording length differs by partition: training {f(d['durations']['training'], 1)} s, validation {f(d['durations']['val'], 1)} s and test {f(d['durations']['test'], 1)} s.
- Only wrench signals were used. Video and joint streams were not evaluated.
- The model classifies completed recordings. It does not predict failure in advance or work in real time.
- Prediction confidence is not calibrated, and wrench units are undocumented.
- Performance is much weaker on Kinova Gen3 and on robot-to-human handovers.

## Reports

- `reports/phase7_handover_model_results.md`
- `reports/phase7_cross_robot_results.md`
- `reports/phase7_test_results.txt`
- `reports/phase7_artifacts/`
"""


def add_notices(d) -> None:
    notice = f'{NOTICE_MARK}\n> **Phase 7 update:** this Phase 6 report describes the project before the training archive was added. Current results are in `reports/phase7_completion_summary.md`.\n\n'
    for name in STALE_REPORTS:
        path = REPORTS / name
        text = path.read_text(encoding='utf-8')
        if NOTICE_MARK not in text:
            path.write_text(notice + text, encoding='utf-8')
    readme = ROOT / 'README.md'
    text = readme.read_text(encoding='utf-8')
    if README_MARK not in text:
        main = d['metrics'].loc['main_all_robots']
        section = f"""{README_MARK}
# Phase 7 Status

Handover failure classification is complete. On {int(main.n)} test trials, macro F1 is {f(main.macro_f1)} (95% CI {ci(main)}) and accuracy is {f(main.accuracy)}. Cross-robot generalisation was tested and was not demonstrated. See [the Phase 7 summary](reports/phase7_completion_summary.md).

---

"""
        readme.write_text(section + text, encoding='utf-8')


def main() -> None:
    d = load()
    output = (REPORTS / 'phase7_test_results.txt').read_text(encoding='utf-8')
    found = re.findall(r'(\d+ (?:failed|passed|skipped|warnings?))', output.splitlines()[-1])
    (REPORTS / 'phase7_handover_model_results.md').write_text(model_results(d), encoding='utf-8')
    (REPORTS / 'phase7_cross_robot_results.md').write_text(cross_robot(d), encoding='utf-8')
    (REPORTS / 'phase7_completion_summary.md').write_text(summary(d, ', '.join(found)), encoding='utf-8')
    add_notices(d)
    print('Reports written. Test summary:', ', '.join(found))


if __name__ == '__main__':
    main()
