"""Verify raw dataset files against data/metadata/checksums.json (read-only).
Usage (project root):  python reports/phase10_tools/check_raw_checksums.py [--max-mb N]
Without --max-mb every file is hashed (about 35 GB; several minutes on a local SSD)."""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
limit = float(sys.argv[sys.argv.index('--max-mb') + 1]) * 1e6 if '--max-mb' in sys.argv else float('inf')
files = json.loads((ROOT / 'data/metadata/checksums.json').read_text())['files']
res = {'size_ok': 0, 'size_bad': [], 'missing': [], 'hash_ok': 0, 'hash_bad': [], 'hash_skipped': 0}
for f in files:
    p = ROOT / f['path']
    if not p.exists(): res['missing'].append(f['path']); continue
    if p.stat().st_size != f['bytes']: res['size_bad'].append(f['path']); continue
    res['size_ok'] += 1
    if p.stat().st_size > limit: res['hash_skipped'] += 1; continue
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b''): h.update(chunk)
    (res.__setitem__('hash_ok', res['hash_ok'] + 1) if h.hexdigest() == f['sha256'] else res['hash_bad'].append(f['path']))
print(json.dumps({'files': len(files), **res}, indent=1))
