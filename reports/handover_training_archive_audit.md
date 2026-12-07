<!-- phase7-notice -->
> **Phase 7 update:** this Phase 6 report describes the project before the training archive was added. Current results are in `reports/phase7_completion_summary.md`.

# Handover Training Archive Audit

**Status: BLOCKED — TRAINING SENSOR DATA MISSING**

## Search result

The search covered this project directory only, excluding backups and caches. No personal folders were searched.

| Search target | Found |
|---|---|
| `training_set.tar.gz` or another copy of it | 0 |
| Extracted training directories | 0 |
| Extracted trial folders | 0 |
| Loose wrench or joint sensor files | 0 |
| Other archive files | 1 (robot_health_intelligence_inspection.zip) |

The other archive listed is a project code package and holds no Handover sensor data. Validator result: **MISSING**. training_set.tar.gz was not found in the project directory.

## Expected source

The datasheet names the dataset's Zenodo record: https://zenodo.org/records/10708763. It is licensed under Creative Commons Attribution 4.0.

The filename below follows this project's records and the naming of the other archives. The datasheet does not list archive filenames, so confirm the name on the Zenodo page.

## Expected structure

Place the file in the project root. The internal layout is inferred from `val_set.tar.gz` and `test_set.tar.gz`.

```text
training_set.tar.gz
└── training_set/
    └── trialNNNN/
        ├── wrench.npy
        ├── wrench_ts.npy
        ├── wrench_resampled.npy
        ├── joint_efforts.npy, joint_positions.npy, joint_velocities.npy
        ├── joint_names.npy, joint_state_ts.npy, joint_pos_resampled.npy
        ├── head_cam.mp4, head_cam_ts.npy, flow/
        ├── i3d_kinetics_rgb.npy, i3d_kinetics_flow.npy, i3d_kinetics_rgb_augmented.npy
        ├── human_activity.npy, robot_actions.npy
        └── task_info.json
```

## Manual download checklist

1. Open https://zenodo.org/records/10708763 and confirm the dataset version and licence.
2. Download the training sensor archive and check its checksum against the value shown on the page.
3. Save it in the project root as `training_set.tar.gz`. Do not extract it.
4. Run `python -m handover.data_integrity`.
5. Confirm that all 337 labelled training trials are reported as valid.
6. Keep validation and test archives separate.

Training must stay blocked until the validator reports `COMPLETE`. The UCI system does not depend on this archive.
