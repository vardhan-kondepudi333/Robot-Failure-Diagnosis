"""Parse Handover sensor arrays and check them against the datasheet's file description."""
from __future__ import annotations

import io

import numpy as np

REQUIRED_STREAMS = (
    'head_cam.mp4', 'head_cam_ts.npy', 'human_activity.npy', 'i3d_kinetics_flow.npy', 'i3d_kinetics_rgb.npy',
    'joint_efforts.npy', 'joint_names.npy', 'joint_pos_resampled.npy', 'joint_positions.npy', 'joint_state_ts.npy',
    'joint_velocities.npy', 'robot_actions.npy', 'task_info.json', 'wrench.npy', 'wrench_resampled.npy', 'wrench_ts.npy',
)
TRAINING_ONLY_STREAMS = ('i3d_kinetics_rgb_augmented.npy',)
# Arrays loaded in full so their values can be checked. Other arrays are checked from their headers.
VALUE_CHECKED = ('wrench.npy', 'wrench_ts.npy', 'wrench_resampled.npy', 'head_cam_ts.npy', 'joint_state_ts.npy',
                 'joint_efforts.npy', 'joint_positions.npy', 'joint_velocities.npy', 'human_activity.npy', 'robot_actions.npy')
MAX_TIMESTAMP_GAP_S = 0.5
MAX_ALIGNMENT_DIFFERENCE_S = 1.0
FLAT_RECORDING_ERROR = 'wrench.npy: all channels are constant, so the recording has no usable signal.'


def is_flat_recording(wrench) -> bool:
    """Return True when every wrench channel is constant. The rule never looks at outcome labels."""
    array = np.asarray(wrench, dtype=np.float64)
    return bool(array.ndim == 2 and array.size and (array.std(axis=0) == 0).all())


class SensorFormatError(ValueError):
    """Raised when a sensor file cannot be parsed."""


def read_npy_header(stream) -> tuple[tuple, np.dtype, int]:
    """Return (shape, dtype, header_bytes) from an open .npy stream without loading its data."""
    try:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise SensorFormatError(f'Unsupported .npy version {version}.')
    except SensorFormatError:
        raise
    except Exception as exc:
        raise SensorFormatError(f'Invalid .npy header: {exc}') from exc
    return tuple(shape), dtype, stream.tell()


def parse_npy_bytes(data: bytes) -> np.ndarray:
    """Load a .npy payload, refusing pickled objects."""
    try:
        return np.load(io.BytesIO(data), allow_pickle=False)
    except Exception as exc:
        raise SensorFormatError(f'Could not parse .npy data: {exc}') from exc


def timestamp_issues(name: str, ts: np.ndarray) -> tuple[list[str], list[str]]:
    """Check a 1D timestamp array. Returns (errors, warnings)."""
    errors, warnings = [], []
    if ts.ndim != 1 or ts.size < 2:
        return [f'{name}: expected a 1D array with at least 2 timestamps, got shape {ts.shape}.'], warnings
    if not np.isfinite(ts).all():
        return [f'{name}: contains non-finite timestamps.'], warnings
    gaps = np.diff(ts)
    if (gaps < 0).any():
        errors.append(f'{name}: {int((gaps < 0).sum())} timestamps go backwards.')
    if (gaps == 0).any():
        warnings.append(f'{name}: {int((gaps == 0).sum())} repeated timestamps.')
    if gaps.max() > MAX_TIMESTAMP_GAP_S:
        warnings.append(f'{name}: largest gap is {gaps.max():.3f} s.')
    return errors, warnings


def check_trial(shapes: dict[str, tuple], values: dict[str, np.ndarray]) -> tuple[list[str], list[str]]:
    """Check a trial's array dimensions and values. Returns (errors, warnings)."""
    errors, warnings = [], []

    def shape(name):
        return shapes.get(name)

    def expect(name, expected, level=errors):
        if shape(name) is not None and shape(name) != expected:
            level.append(f'{name}: expected shape {expected}, got {shape(name)}.')

    frames = shape('head_cam_ts.npy')
    wrench_ts, joint_ts, names = shape('wrench_ts.npy'), shape('joint_state_ts.npy'), shape('joint_names.npy')
    if frames and len(frames) == 1:
        m = frames[0]
        expect('human_activity.npy', (m,)); expect('robot_actions.npy', (m,)); expect('wrench_resampled.npy', (m, 6))
        expect('i3d_kinetics_rgb.npy', (m, 1024))
        if shape('i3d_kinetics_flow.npy') not in (None, (m, 1024), (m - 1, 1024)):
            errors.append(f'i3d_kinetics_flow.npy: unexpected shape {shape("i3d_kinetics_flow.npy")}.')
        if shape('i3d_kinetics_rgb_augmented.npy') is not None:
            expect('i3d_kinetics_rgb_augmented.npy', (m, 5, 1024))
        if wrench_ts and wrench_ts[0] <= m:
            warnings.append('wrench: datasheet expects more wrench samples than video frames.')
        if joint_ts and joint_ts[0] <= m:
            warnings.append('joint state: datasheet expects more joint samples than video frames.')
    if wrench_ts and len(wrench_ts) == 1:
        expect('wrench.npy', (wrench_ts[0], 6))
    if joint_ts and names and len(joint_ts) == 1 and len(names) == 1:
        n, k = joint_ts[0], names[0]
        for stream in ('joint_efforts.npy', 'joint_positions.npy', 'joint_velocities.npy'):
            expect(stream, (n, k))
        if frames:
            expect('joint_pos_resampled.npy', (frames[0], k))

    for name, array in values.items():
        if array.dtype.kind in 'fc' and not np.isfinite(array).all():
            errors.append(f'{name}: {int((~np.isfinite(array)).sum())} missing or non-finite values.')
    for name in ('wrench_ts.npy', 'joint_state_ts.npy', 'head_cam_ts.npy'):
        if name in values:
            e, w = timestamp_issues(name, values[name])
            errors += e; warnings += w
    wrench = values.get('wrench.npy')
    if wrench is not None and wrench.ndim == 2 and wrench.size and np.isfinite(wrench).all():
        flat = np.flatnonzero(wrench.std(axis=0) == 0)
        if flat.size == wrench.shape[1]:
            errors.append(FLAT_RECORDING_ERROR)
        elif flat.size:
            warnings.append(f'wrench.npy: constant channels {flat.tolist()}.')
    for name, limit in (('human_activity.npy', 6), ('robot_actions.npy', 4)):
        if name in values and values[name].size and not (0 <= values[name].min() and values[name].max() <= limit):
            errors.append(f'{name}: class IDs outside 0 to {limit}.')
    if 'wrench_ts.npy' in values and 'head_cam_ts.npy' in values and values['wrench_ts.npy'].size and values['head_cam_ts.npy'].size:
        difference = abs(float(values['wrench_ts.npy'][-1]) - float(values['head_cam_ts.npy'][-1]))
        if difference > MAX_ALIGNMENT_DIFFERENCE_S:
            warnings.append(f'wrench and video end times differ: {difference:.2f} s.')
    return errors, warnings
