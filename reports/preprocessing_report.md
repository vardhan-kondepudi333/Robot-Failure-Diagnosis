# Data Preprocessing & Sanitization Report

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 2 — Preprocessing & Sanitization Architecture  

## 1. Processed Datasets Overview

| Dataset | Original Records | Clean Records | Quarantined Records | Features | Classes Count | Classes | Unique Sensor Groups | Status |
|---|---|---|---|---|---|---|---|---|
| LP1 | 88 | 88 | 0 | 90 | 4 | collision; fr_collision; normal; obstruction | 88 | Verified & Clean |
| LP2 | 47 | 47 | 0 | 90 | 5 | back_col; front_col; left_col; normal; right_col | 46 | Verified & Clean |
| LP3 | 47 | 47 | 0 | 90 | 4 | lost; moved; ok; slightly_moved | 46 | Verified & Clean |
| LP4 | 117 | 117 | 0 | 90 | 3 | collision; normal; obstruction | 116 | Verified & Clean |
| LP5 | 164 | 162 | 2 | 90 | 5 | bottom_collision; bottom_obstruction; collision_in_part; collision_in_tool; normal | 161 | Verified & Clean |


## 2. Sanitization & Quarantine Summary

- All 5 LP files were parsed into structured NumPy tensors `(N, 15, 6)` and flat matrices `(N, 90)`.
- **0 NaN and 0 Inf values** detected across all records.
- In LP5, row 44 and row 45 exhibited contradictory class labels (`collision_in_tool` vs `collision_in_part`) for identical sensor sequences. They were safely quarantined into `data/quarantine/quarantine_records.csv`, leaving 162 unambiguous records for LP5 modeling.
- Feature scaling modules (`preprocessing/normalization.py`) were created to fit exclusively on training folds.
