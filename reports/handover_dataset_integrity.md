<!-- phase7-notice -->
> **Phase 7 update:** this Phase 6 report describes the project before the training archive was added. Current results are in `reports/phase7_completion_summary.md`.

# Handover Dataset Integrity

**Status: COMPLETED for available recordings. Training partition: BLOCKED.**

## Summary

| Partition | Sensor archive | Archive read | Labels | Sensor recordings | Valid sensor records | Labels without sensors | Sensors without labels | Records with errors | Records with warnings |
|---|---|---|---|---|---|---|---|---|---|
| training | sample_training_set.tar.gz | COMPLETE | 337 | 2 | 2 | 335 | 0 | 0 | 0 |
| val | val_set.tar.gz | COMPLETE | 101 | 101 | 100 | 0 | 0 | 1 | 1 |
| test | test_set.tar.gz | COMPLETE | 151 | 151 | 148 | 0 | 0 | 3 | 10 |

A valid sensor record has a matching label, all required streams, correct dimensions, finite measurements, a wrench signal that is not flatlined on all channels, ordered timestamps and metadata that agrees with its label.

Validation and test recordings were checked for format and corruption only. No features or signal statistics were produced from them.

## Records with errors

| Trial | Errors |
|---|---|
| val/trial0012 | wrench.npy: all channels are constant, so the recording has no usable signal. |
| test/trial0004 | wrench.npy: all channels are constant, so the recording has no usable signal. |
| test/trial0059 | wrench.npy: all channels are constant, so the recording has no usable signal. |
| test/trial0105 | wrench.npy: all channels are constant, so the recording has no usable signal. |

## Warnings

| Partition | Warning type | Trials |
|---|---|---|
| test | wrench and video end times differ | 10 |
| val | undocumented stream i3d_kinetics_flow_old.npy | 1 |

## Duplicates

No duplicate wrench recordings were found within or across partitions.

151 trial numbers are used in more than one partition. Each trial is therefore identified by a key such as `val/trial0042`.

## Agreement with the datasheet

Label counts by robot, task and outcome match datasheet Table I in 16 of 16 cells, covering 589 labelled trials.

## Documentation differences

- The datasheet gives `i3d_kinetics_flow.npy` a length of M, but the recordings can have M-1 entries, matching the number of optical-flow pairs. This is accepted.
- `config/sensor_mapping_schema.json` lists wrench units as N and Nm and a 100 Hz rate. The datasheet does not state these, so Phase 6 does not rely on them.
