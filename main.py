"""Command-line entry point for the robot health monitoring system.

Examples:
  python main.py demo --task LP1
  python main.py predict --task LP4 --input window.csv --json
  python main.py pipeline
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys

import numpy as np

from health_monitoring import RobotHealthEngine, format_report
from preprocessing.phase5_dataset import load_task

PIPELINE_STAGES = (
    ['evaluation.leakage_audit'], ['feature_engineering.feature_audit'],
    ['evaluation.nested_cross_validation', '--grouping', 'overlap', '--repeats', '5'],
    ['evaluation.nested_cross_validation', '--grouping', 'hash', '--repeats', '5'],
    ['evaluation.phase5_aggregate'], ['anomaly_detection.validated_anomaly'], ['severity_estimation.severity_reanalysis'],
    ['preprocessing.handover_audit'], ['models.final_model_selection'], ['explainable_ai.phase5_explainability'],
    ['evaluation.phase5_reports'],
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    demo = commands.add_parser('demo', help='Assess one stored record (it was used for training, so this only demonstrates the output).')
    demo.add_argument('--task', default='LP1'); demo.add_argument('--index', type=int, default=30)
    predict = commands.add_parser('predict', help='Assess a CSV holding 90 values or 15 rows of 6 values.')
    predict.add_argument('--task', required=True); predict.add_argument('--input', required=True); predict.add_argument('--json', action='store_true')
    commands.add_parser('pipeline', help='Re-run every audit, evaluation and report stage.')
    args = parser.parse_args()

    if args.command == 'pipeline':
        for stage in PIPELINE_STAGES:
            print(f'Running {" ".join(stage)}', flush=True)
            subprocess.run([sys.executable, '-m', *stage], check=True)
        return 0
    engine = RobotHealthEngine()
    if args.command == 'demo':
        data = load_task(args.task)
        report = engine.assess(args.task, data.matrices[args.index], {'source_record': str(data.record_ids[args.index])})
        print(format_report(report))
    else:
        values = np.genfromtxt(args.input, delimiter=',', dtype=float)
        report = engine.assess(args.task, values.tolist())
        print(json.dumps(report.to_dict(), indent=2) if args.json else format_report(report))
    return 0 if report.error is None else 2


if __name__ == '__main__':
    raise SystemExit(main())
