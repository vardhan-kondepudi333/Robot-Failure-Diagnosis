"""Download verified dataset files, resuming partial files and checking size and checksum.

Run:  python -m additional_datasets.download
Each file is stored as <name>.part until it has been verified.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

from additional_datasets.download_manifest import DOWNLOADS

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
STATUS = RAW / 'phase8a_download_status.json'


def file_hash(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open('rb') as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(item: dict, folder: Path) -> dict:
    final, part = folder / item['name'], folder / f"{item['name']}.part"
    record = {'file': item['name'], 'url': item['url'], 'expected_bytes': item['size'], 'published_md5': item['md5']}
    if not final.exists():
        command = ['curl.exe', '-L', '-sS', '-C', '-', '--retry', '20', '--retry-all-errors', '--retry-delay', '20', '--connect-timeout', '60',
                   '--speed-limit', '1024', '--speed-time', '180', '-o', str(part), item['url']]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0 or not part.exists():
            return {**record, 'status': 'FAILED', 'detail': result.stderr.strip()[-300:]}
        if item['size'] is not None and part.stat().st_size != item['size']:
            return {**record, 'status': 'FAILED', 'detail': f'size {part.stat().st_size} differs from expected {item["size"]}'}
        if item['md5'] is not None and file_hash(part, 'md5') != item['md5']:
            part.unlink()
            return {**record, 'status': 'FAILED', 'detail': 'published MD5 did not match; partial file removed'}
        part.replace(final)
    return {**record, 'status': 'DOWNLOADED', 'bytes': final.stat().st_size, 'sha256': file_hash(final, 'sha256'), 'md5_verified': item['md5'] is not None}


def save(status: dict) -> None:
    STATUS.write_text(json.dumps(status, indent=2), encoding='utf-8')


def main() -> None:
    status = json.loads(STATUS.read_text(encoding='utf-8')) if STATUS.exists() else {}
    for dataset, items in DOWNLOADS.items():
        folder = RAW / dataset / 'original'
        folder.mkdir(parents=True, exist_ok=True)
        records = {r['file']: r for r in status.get(dataset, [])}
        for item in items:
            if records.get(item['name'], {}).get('status') == 'DOWNLOADED':
                continue
            records[item['name']] = {**fetch(item, folder), 'finished': time.strftime('%Y-%m-%d %H:%M:%S')}
            status[dataset] = list(records.values())
            save(status)


if __name__ == '__main__':
    main()
