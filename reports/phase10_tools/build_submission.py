"""Phase 10K: fill submission/Phase10_Final_Submission/ with copies from the project (read-only on the project).

Run from the project root:
    python reports/phase10_tools/build_submission.py

Copies source code, tests, the dashboard, frozen models, the registry, documents, results and figures.
It never deletes or modifies anything outside submission/Phase10_Final_Submission/. It skips caches,
virtual environments, raw and processed datasets, archives and scratch files. At the end it re-hashes
every copied file against its original and writes Validation/copy_manifest.csv.
"""
from __future__ import annotations

import csv
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'submission' / 'Phase10_Final_Submission'
SKIP_DIRS = {'__pycache__', '.pytest_cache', '.venv', 'venv', '.ipynb_checkpoints', 'expA_checkpoints'}
SKIP_SUFFIX = {'.pyc', '.tar', '.gz', '.zip', '.tmp', '.log'}

CODE_DIRS = ['phase11', 'phase13', 'paper', 'docs', 'preprocessing', 'feature_engineering', 'models', 'anomaly_detection', 'severity_estimation', 'explainable_ai',
             'evaluation', 'handover', 'additional_datasets', 'health_monitoring', 'tests', 'config']
CODE_FILES = ['main.py', 'requirements.txt', 'requirements-phase11.txt', 'README.md', 'CITATION.cff', '.gitignore', 'GITHUB_AND_ZENODO_RELEASE.md', 'class_names.json', 'wrench_stats.json', 'data/metadata/dataset_registry.json',
              'data/metadata/checksums.json', 'reports/phase10_tools/requirements_tested.txt']
DOCS = {'Documentation/Final_BTech_Report.md': 'reports/phase11_final_btech_report.md',
        'Documentation/Research_Extensions_Phase11.md': 'reports/phase11_research_extensions.md',
        'Documentation/Paper_Draft_Phase11.md': 'reports/phase11_paper_draft.md',
        'Documentation/Research_Paper_IEEE.pdf': 'paper/main.pdf',
        'Documentation/Research_Level_Upgrade_Phase12.md': 'reports/phase12_research_level_upgrade.md',
        'Documentation/Model_Cards.md': 'docs/MODEL_CARDS.md',
        'Documentation/Dataset_Cards.md': 'docs/DATASET_CARDS.md',
        'Results/Hypothesis_Tests.csv': 'reports/phase12_artifacts/hypothesis_tests.csv',
        'Results/Hypothesis_Tests_Phase13.csv': 'reports/phase13_artifacts/hypothesis_tests_phase13.csv',
        'Documentation/Strengthening_Phase13.md': 'reports/phase13_strengthening.md',
        'Documentation/Data_Acquisition_Guide.md': 'docs/DATA_ACQUISITION_GUIDE.md',
        'Validation/Phase13_Completion_Report.md': 'reports/PHASE13_COMPLETION_REPORT.md',
        'Presentation/Final_Project_Presentation_24_slides.pptx': 'presentation/phase11_final_project_presentation.pptx',
        'Presentation/Presentation_Notes_24_slides.md': 'presentation/phase11_presentation_notes.md',
        'Viva/Phase11_Viva_Addendum.md': 'reports/phase11_viva_addendum.md',
        'Validation/Phase11_Completion_Report.md': 'reports/PHASE11_COMPLETION_REPORT.md',
        'Documentation/Research_Paper.md': 'reports/phase9_research_paper.md',
        'Documentation/Methodology.md': 'reports/phase9_methodology.md',
        'Documentation/Limitations.md': 'reports/phase9_limitations_future_work.md',
        'Presentation/Final_Project_Presentation.pptx': 'presentation/phase10_final_project_presentation.pptx',
        'Presentation/Presentation_Notes.md': 'presentation/phase10_presentation_notes.md',
        'Viva/Final_Viva_Guide.md': 'reports/phase10_final_viva_guide.md',
        'Viva/Last_Minute_Revision.md': 'reports/phase10_last_minute_viva_revision.md',
        'Viva/Live_Demo_Script.md': 'reports/phase10_live_demo_script.md',
        'Results/Consolidated_Results.csv': 'reports/phase9_consolidated_results.csv',
        'Results/Figures/phase10_final_system_architecture.png': 'reports/figures/phase10_final_system_architecture.png',
        'Validation/Project_Audit.md': 'reports/phase10_project_audit.md',
        'Validation/Dashboard_Validation.md': 'reports/phase10_dashboard_validation.md',
        'Validation/Test_Validation.md': 'reports/phase10_test_validation.md',
        'Validation/Results_Verification.md': 'reports/phase10_final_results_verification.md',
        'Validation/Windows_Setup_Guide.md': 'reports/phase10_windows_setup_guide.md',
        'Validation/Completion_Report.md': 'reports/PHASE10_FINAL_COMPLETION_REPORT.md',
        'Requirements/requirements.txt': 'reports/phase10_tools/requirements_tested.txt',
        'Requirements/requirements_original_ranges.txt': 'requirements.txt'}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def wanted(p: Path) -> bool:
    return not any(part in SKIP_DIRS for part in p.parts) and p.suffix.lower() not in SKIP_SUFFIX


copied: list[tuple[Path, Path]] = []
missing: list[str] = []


def copy(src: Path, dst: Path) -> None:
    if not src.exists():
        missing.append(str(src.relative_to(ROOT))); return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst); copied.append((src, dst))


def copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        missing.append(str(src.relative_to(ROOT))); return
    for f in sorted(src.rglob('*')):
        if f.is_file() and wanted(f.relative_to(src)):
            copy(f, dst / f.relative_to(src))


def main() -> int:
    if OUT.exists() and any(p for p in OUT.rglob('*') if p.is_file() and p.name != 'README.md'):
        print(f'{OUT} already contains files; existing files with the same name will be overwritten (nothing is deleted).')
    for d in CODE_DIRS:
        copy_tree(ROOT / d, OUT / 'Source_Code' / d)
    for f in CODE_FILES:
        copy(ROOT / f, OUT / 'Source_Code' / f)
    copy_tree(ROOT / 'dashboard', OUT / 'Dashboard' / 'dashboard')
    copy_tree(ROOT / '.streamlit', OUT / 'Dashboard' / '.streamlit')
    for dst, src in DOCS.items():
        copy(ROOT / src, OUT / dst)
    copy_tree(ROOT / 'reports' / 'figures' / 'phase9', OUT / 'Results' / 'Figures' / 'phase9')
    copy_tree(ROOT / 'reports' / 'figures' / 'phase10' / 'validation', OUT / 'Results' / 'Figures' / 'phase10_validation')
    copy_tree(ROOT / 'reports' / 'figures' / 'phase11', OUT / 'Results' / 'Figures' / 'phase11')
    copy_tree(ROOT / 'reports' / 'phase11_artifacts', OUT / 'Results' / 'Phase11_Artifacts')
    copy_tree(ROOT / 'reports' / 'figures' / 'phase13', OUT / 'Results' / 'Figures' / 'phase13')
    copy_tree(ROOT / 'reports' / 'phase13_artifacts', OUT / 'Results' / 'Phase13_Artifacts')
    bad = []
    with (OUT / 'Validation' / 'copy_manifest.csv').open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['copy', 'original', 'bytes', 'sha256', 'matches_original'])
        for src, dst in copied:
            a, b = sha(src), sha(dst); ok = a == b
            if not ok: bad.append(str(dst))
            w.writerow([dst.relative_to(OUT).as_posix(), src.relative_to(ROOT).as_posix(), dst.stat().st_size, b, ok])
    size = sum(dst.stat().st_size for _, dst in copied)
    print(f'copied {len(copied)} files, {size / 2**20:.1f} MB; hash mismatches: {len(bad)}; missing sources: {len(missing)}')
    for m in missing: print('  MISSING', m)
    for b in bad: print('  MISMATCH', b)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
