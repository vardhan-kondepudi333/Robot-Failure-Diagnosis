"""Re-run every Phase 13 analysis in order (about 60 min on 2 cores; H is the slow step).

Run from the project root:   python -m phase13.run_all          (everything)
                             python -m phase13.run_all --quick  (skips H, the feature-family experiment)
Writes only to reports/phase13_artifacts, reports/figures/phase13 and paper/figures. Frozen models are read, never written.
"""
from __future__ import annotations

import argparse
import importlib
import time

STEPS = [('phase13.feature_families', 'H new feature families on UCI', True), ('phase13.ensembles', 'I soft-voting ensembles', False),
         ('phase13.robustness', 'J robustness stress test', False), ('phase13.hypothesis_tests', 'Phase 13 Holm-corrected tests', False),
         ('phase13.figures', 'Figures 20-21', False)]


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
