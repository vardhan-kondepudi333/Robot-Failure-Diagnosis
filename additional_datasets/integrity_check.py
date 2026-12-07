"""Hash every raw dataset file, compare against published or recorded checksums, and test archives.

Run:  python -m additional_datasets.integrity_check
Writes data/metadata/checksums.json. Raw files are opened read-only.
"""
from __future__ import annotations

import hashlib
import json
import tarfile
import time
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / 'data' / 'metadata'
HANDOVER_MD5 = {'datasheet.pdf': 'da8d8c94d33534656c8ec7fe2762864e', 'sample_training_set.tar.gz': 'c6466839bc34310fcf8e5e828874dbc7', 'test_labels.tar.gz': '3fe3450ac8457c1d8686c2f1014d5a98',
                'class_names.json': '4d3c62f83c1f0de4e7705eeae3f7e306', 'test_set.tar.gz': '438190b8fdde75c3f866e6759015fa45', 'val_set.tar.gz': '88e1f855d0e82fd8cb7a216ecee36e59',
                'training_set.tar.gz': '14232fcd1b34030b77db48d8c771710d', 'training_labels.tar.gz': 'd121a36ccbc3dec189ddcf0153c391a8', 'val_labels.tar.gz': '127bc496afe500e3177edd9dd8532f2d', 'wrench_stats.json': '12473fd7485db80ea131073ff843b54e'}


def hashes(path: Path) -> tuple[str, str]:
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open('rb') as handle:
        while chunk := handle.read(16 * 1024 * 1024):
            sha.update(chunk); md5.update(chunk)
    return sha.hexdigest(), md5.hexdigest()


def reference_values() -> dict:
    refs = {}
    status = json.loads((ROOT / 'data' / 'raw' / 'phase8a_download_status.json').read_text(encoding='utf-8'))
    for dataset, records in status.items():
        for r in records:
            refs[f'data/raw/{dataset}/original/{r["file"]}'] = {'dataset': dataset, 'recorded_sha256': r['sha256'], 'published_md5': r['published_md5']}
    uci = pd.read_csv(ROOT / 'backups' / 'pre_phase5_20261118' / 'raw_data_sha256_manifest.csv', encoding='utf-8-sig')
    for r in uci.itertuples():
        refs[r.relative_path.replace('\\', '/')] = {'dataset': 'uci_robot_execution_failures', 'recorded_sha256': r.sha256.lower(), 'published_md5': None}
    for name, md5 in HANDOVER_MD5.items():
        refs[name] = {'dataset': 'handover_failure_detection', 'recorded_sha256': None, 'published_md5': md5}
    return refs


def test_archive(path: Path) -> str:
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
        return 'PASSED: every member CRC verified' if bad is None else f'FAILED at {bad}'
    if path.name.endswith('.tar.gz'):
        with tarfile.open(path, 'r|gz') as archive:
            count = sum(1 for _ in archive)
        return f'PASSED: {count} members read to the end'
    return 'NOT AN ARCHIVE'


def main() -> None:
    METADATA.mkdir(parents=True, exist_ok=True)
    rows, started = [], time.time()
    for relative, ref in reference_values().items():
        path = ROOT / relative
        if not path.exists():
            rows.append({'path': relative, **ref, 'status': 'MISSING'}); continue
        t0 = time.time(); sha, md5 = hashes(path)
        archive = test_archive(path) if path.suffix == '.zip' or (path.name.endswith('.tar.gz') and ref['dataset'] != 'handover_failure_detection') else ('Previously verified by the Phase 6 and Phase 7 streaming scans' if path.name.endswith('.tar.gz') else 'NOT AN ARCHIVE')
        checks = []
        if ref['recorded_sha256']:
            checks.append(sha == ref['recorded_sha256'])
        if ref['published_md5']:
            checks.append(md5 == ref['published_md5'])
        rows.append({'path': relative, **ref, 'bytes': path.stat().st_size, 'sha256': sha, 'md5': md5, 'status': 'VERIFIED' if checks and all(checks) else ('MISMATCH' if checks else 'NO REFERENCE'), 'archive_test': archive, 'seconds': round(time.time() - t0, 1)})
        print(relative, rows[-1]['status'], rows[-1]['archive_test'], rows[-1]['seconds'], flush=True)
    summary = {'checked_at': time.strftime('%Y-%m-%d %H:%M:%S'), 'files': len(rows), 'verified': sum(r['status'] == 'VERIFIED' for r in rows), 'mismatched': sum(r['status'] == 'MISMATCH' for r in rows), 'missing': sum(r['status'] == 'MISSING' for r in rows), 'seconds': round(time.time() - started, 1)}
    (METADATA / 'checksums.json').write_text(json.dumps({'summary': summary, 'files': rows}, indent=2), encoding='utf-8')
    print(summary)


if __name__ == '__main__':
    main()
