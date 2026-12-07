"""Locate and validate Handover sensor archives without extracting anything to disk."""
from __future__ import annotations

import collections
import hashlib
import json
import tarfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from handover import TRAINING_ARCHIVE_NAME
from handover.sensor_parser import (FLAT_RECORDING_ERROR, REQUIRED_STREAMS, TRAINING_ONLY_STREAMS, VALUE_CHECKED, SensorFormatError,
                                    check_trial, parse_npy_bytes, read_npy_header)

STATUS_COMPLETE = 'COMPLETE'
STATUS_USABLE = 'COMPLETE_WITH_EXCLUSIONS'
STATUS_INCOMPLETE = 'INCOMPLETE'
STATUS_MISSING = 'MISSING'
STATUS_CORRUPT = 'CORRUPT'


@dataclass
class TrialScan:
    partition: str
    trial: str
    streams: set = field(default_factory=set)
    shapes: dict = field(default_factory=dict)
    values: dict = field(default_factory=dict)
    member_counts: collections.Counter = field(default_factory=collections.Counter)
    flow_images: int = 0
    task_info: dict | None = None
    wrench_sha256: str | None = None
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def valid(self) -> bool:
        return not self.errors


@dataclass
class ArchiveScan:
    path: str
    partition: str
    status: str
    trials: dict = field(default_factory=dict)
    error: str | None = None


def _trial_of(name: str) -> tuple[str | None, str | None, list[str]]:
    parts = [p for p in name.split('/') if p not in ('', '.')]
    for i, part in enumerate(parts):
        if part.startswith('trial') and part[5:].isdigit():
            rest = parts[i + 1:]
            return part, rest[0] if rest else None, rest
    return None, None, parts


def _finalise(scan: TrialScan, training: bool) -> None:
    required = list(REQUIRED_STREAMS) + (list(TRAINING_ONLY_STREAMS) if training else [])
    missing = sorted(set(required) - scan.streams)
    scan.errors += [f'missing stream {m}' for m in missing]
    duplicates = sorted(n for n, c in scan.member_counts.items() if c > 1)
    scan.errors += [f'duplicate member {d}' for d in duplicates]
    errors, warnings = check_trial(scan.shapes, scan.values)
    scan.errors += errors; scan.warnings += warnings
    frames = scan.shapes.get('head_cam_ts.npy')
    if frames and len(frames) == 1 and 'flow' in scan.streams and scan.flow_images != 2 * (frames[0] - 1):
        scan.warnings.append(f'flow: expected {2 * (frames[0] - 1)} images, found {scan.flow_images}.')
    extra = sorted(scan.streams - set(required) - set(TRAINING_ONLY_STREAMS) - {'flow'})
    scan.warnings += [f'undocumented stream {e}' for e in extra]
    scan.values = {}


def scan_sensor_archive(path, partition: str) -> ArchiveScan:
    """Stream an archive and check every trial. Array values are checked, then discarded."""
    path = Path(path)
    if not path.exists():
        return ArchiveScan(str(path), partition, STATUS_MISSING, error=f'Archive not found: {path.name}')
    trials: dict[str, TrialScan] = {}
    try:
        with tarfile.open(path, 'r|gz') as tar:
            for member in tar:
                if not member.isfile():
                    continue
                trial, stream, rest = _trial_of(member.name)
                if trial is None or stream is None:
                    continue
                scan = trials.setdefault(trial, TrialScan(partition, trial))
                scan.streams.add(stream)
                if stream == 'flow':
                    scan.flow_images += 1
                    continue
                scan.member_counts[stream] += 1
                if stream == 'task_info.json':
                    try:
                        scan.task_info = json.load(tar.extractfile(member))
                    except ValueError as exc:
                        scan.errors.append(f'task_info.json: invalid JSON ({exc}).')
                elif stream.endswith('.npy'):
                    handle = tar.extractfile(member)
                    try:
                        if stream in VALUE_CHECKED:
                            data = handle.read()
                            array = parse_npy_bytes(data)
                            scan.shapes[stream], scan.values[stream] = array.shape, array
                            if stream == 'wrench.npy':
                                scan.wrench_sha256 = hashlib.sha256(array.tobytes()).hexdigest()
                        else:
                            shape, dtype, header = read_npy_header(handle)
                            scan.shapes[stream] = shape
                            expected = header + int(np.prod(shape)) * dtype.itemsize
                            if member.size != expected:
                                scan.errors.append(f'{stream}: file size {member.size} does not match header size {expected}.')
                    except SensorFormatError as exc:
                        scan.errors.append(f'{stream}: {exc}')
                elif member.size == 0:
                    scan.errors.append(f'{stream}: empty file.')
    except (tarfile.TarError, EOFError, OSError, zlib.error) as exc:
        for scan in trials.values():
            _finalise(scan, partition == 'training')
        return ArchiveScan(str(path), partition, STATUS_CORRUPT, trials, f'{type(exc).__name__}: {exc}')
    for scan in trials.values():
        _finalise(scan, partition == 'training')
    return ArchiveScan(str(path), partition, STATUS_COMPLETE, trials)


def assess_training_archive(root, expected_trials) -> dict:
    """Decide whether the complete training archive is usable."""
    path = Path(root) / TRAINING_ARCHIVE_NAME
    expected = set(expected_trials)
    if not path.exists():
        return {'status': STATUS_MISSING, 'path': path.name, 'expected_trials': len(expected), 'valid_trials': 0,
                'missing_trials': sorted(expected), 'unexpected_trials': [], 'invalid_trials': [], 'excluded_flat_trials': [],
                'message': f'{TRAINING_ARCHIVE_NAME} was not found in the project directory.'}
    scan = scan_sensor_archive(path, 'training')
    found = set(scan.trials)
    invalid = sorted(t for t, s in scan.trials.items() if not s.valid)
    missing, unexpected = sorted(expected - found), sorted(found - expected)
    flat = sorted(t for t in invalid if set(scan.trials[t].errors) == {FLAT_RECORDING_ERROR})
    other_invalid = sorted(set(invalid) - set(flat))
    if scan.status == STATUS_CORRUPT:
        status, message = STATUS_CORRUPT, f'The archive could not be read completely: {scan.error}'
    elif missing or unexpected or other_invalid:
        status, message = STATUS_INCOMPLETE, f'{len(missing)} trials missing, {len(unexpected)} unexpected, {len(invalid)} invalid.'
    elif flat:
        status, message = STATUS_USABLE, f'All {len(expected)} labelled training trials are present. {len(flat)} flat recordings are excluded by the fixed flat-recording rule.'
    else:
        status, message = STATUS_COMPLETE, f'All {len(expected)} labelled training trials are present and valid.'
    return {'status': status, 'path': path.name, 'expected_trials': len(expected), 'valid_trials': len(found & expected) - len(set(invalid) & expected),
            'missing_trials': missing, 'unexpected_trials': unexpected, 'invalid_trials': invalid, 'excluded_flat_trials': flat, 'message': message}
