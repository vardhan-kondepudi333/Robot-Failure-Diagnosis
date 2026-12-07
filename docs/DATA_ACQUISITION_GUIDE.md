# Adding more data: acquisition guide (Phase 13)

This guide records which additional public datasets could strengthen the project, why none were added
automatically in Phase 13, and what you would need to do to add one yourself. Nothing here is a result.

## Why no new dataset was added automatically

* The Phase 13 work ran in a cloud environment whose network only reaches GitHub and PyPI. Zenodo, UCI, Kaggle,
  figshare, Mendeley and Hugging Face downloads were refused there, so no new raw data could be fetched.
* Every dataset already on `D:\robot+execution+failures (2)\data\raw` is already integrated (UCI, Handover,
  UR3 CobotOps, voraus-AD, KUKA LWR4+, AURSAD, ME-AD).
* Phase 13 therefore strengthened the project with new features, ensembles, a robustness stress test and
  statistics on the existing data (Experiments H, I and J), not with new data.

## Candidates checked (not integrated)

| Candidate | What it contains | Status | What blocks it |
|---|---|---|---|
| TuLAUT cobot anomaly dataset (Grabaek et al., IEEE Access, 2023, doi:10.1109/ACCESS.2023.3289068) | 600 normal and 80 perturbed runs of a collaborative arm; joint, force-torque and program-node timing data | NOT INTEGRATED | Hosted on Zenodo (record 5849300), unreachable from the cloud session; the record page did not state a licence when checked. Confirm the licence before use. |
| Physical Human-Robot Contact Detection | contact events on a manipulator | NOT INTEGRATED | Manual download only (registry status BLOCKED). |
| RoAD (Robot Arm Dataset) | robotic arm anomaly recordings | NOT INTEGRATED | Manual download only (registry status BLOCKED). |

## Licence note to resolve (voraus-AD)

The project registry lists voraus-AD as **CC BY-NC-SA 4.0**. The arXiv listing of the voraus-AD paper shows
**CC BY-NC-ND 4.0**; that licence may apply to the paper rather than the data. This was found in Phase 13 and is
**unresolved**: check the licence file inside the dataset download (or the dataset's official page) and record the
answer in `docs/DATASET_CARDS.md`. Either way the use here is non-commercial academic research.

## How to add a new dataset yourself (keeps the existing protocol)

1. Download it manually on Windows into `data\raw\<dataset_name>\` and keep the original archive.
2. Record the source URL, version or DOI, download date and licence in `data\metadata\dataset_registry.json`
   with status `PENDING` until checks pass.
3. Write a loader under `additional_datasets\` that produces one row per window with a `group` column
   (run, cycle or episode) and a `partition` column. Split by whole groups (chronological or by setting),
   never by rows, so that no run appears in two partitions.
4. Select models on the validation partition only; score the test partition once; save the model with its SHA-256.
5. Add a dataset card and model card (`python -m phase11.model_cards`) and tests that check group separation.
6. Do not edit any existing frozen model or locked result to make room for the new dataset.
