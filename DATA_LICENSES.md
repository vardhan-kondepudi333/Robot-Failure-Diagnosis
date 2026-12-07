# Data in this repository and its licences

The MIT licence in `LICENSE` covers the project's own code and documents. It does **not** cover the datasets, which keep their original licences.

## Included
| Path | What it is | Source licence (as recorded in `data/metadata/dataset_registry.json`) |
|---|---|---|
| `robot+execution+failures/`, `data/raw/UCI_Robot_Failures/`, `data/processed/uci/` | UCI Robot Execution Failures data and features derived from it | Listed on the UCI repository page |
| `dashboard/demo_data/ur3`, `kuka`, `aursad`, `handover` | Small excerpts used by the dashboard demo | CC BY 4.0 (attribution to the original authors) |
| `dashboard/demo_data/me_ad` | Small excerpt used by the dashboard demo | CC BY-SA 4.0 per the Zenodo record (shared under the same licence) |

## Not included (download from the original sources)
* Raw recordings and processed features of Handover, UR3 CobotOps, voraus-AD, KUKA LWR4+, AURSAD and ME-AD (multi-GB files).
* `dashboard/demo_data/voraus`: left out because the voraus-AD licence is recorded as CC BY-NC-SA 4.0 in the registry but the arXiv listing of the paper shows CC BY-NC-ND 4.0; this is unresolved (see `docs/DATA_ACQUISITION_GUIDE.md`). The dashboard shows the voraus demo as unavailable until you add the data locally.

Download links, versions and checksums are in `data/metadata/download_manifest.json` and `data/metadata/checksums.json`.
