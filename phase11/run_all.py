"""Re-run every Phase 11/12 analysis in order and report what changed.

Run from the project root:   python -m phase11.run_all            (everything, about 45 min on 2 cores)
                             python -m phase11.run_all --quick    (skips the two slow experiments A and B)
Each step writes only to reports/phase11_artifacts, reports/phase12_artifacts, reports/figures/phase11,
models/saved/phase11 and docs/. Frozen models and Phase 5-10 results are read, never written.
After running, compare the new CSVs with the committed ones, for example with: git diff --stat reports/
"""
from __future__ import annotations

import argparse
import importlib
import time

STEPS = [('phase11.handover_adaptation', 'A cross-robot learning curve', True), ('phase11.uci_minirocket', 'B MiniRocket / MultiRocket (needs aeon)', True),
         ('phase11.calibration', 'C calibration and conformal sets', False), ('phase11.anomaly_reference', 'D anomaly-score percentile', False),
         ('phase11.ur3_replay', 'E event-level replay', False), ('phase11.few_shot_shift', 'F-G commissioning data', False),
         ('phase11.hypothesis_tests', 'Holm-corrected hypothesis tests', False), ('phase11.figures', 'Figures 15-19', False), ('phase11.model_cards', 'Model and dataset cards', False)]


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument('--quick', action='store_true'); args = ap.parse_args()
    for module, label, slow in STEPS:
        if slow and args.quick:
            print(f'SKIP  {label}'); continue
        start = time.time(); print(f'RUN   {label} ({module})', flush=True)
        importlib.import_module(module).main()
        print(f'DONE  {label} in {time.time() - start:.0f} s', flush=True)


if __name__ == '__main__':
    main()
