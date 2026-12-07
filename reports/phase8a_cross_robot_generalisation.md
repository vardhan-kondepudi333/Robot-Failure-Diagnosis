# Phase 8A Cross-Robot Generalisation

**Cross-robot generalisation is not demonstrated.**

## Platforms in each dataset

| Dataset | Robot platform |
|---|---|
| UCI Robot Execution Failures | Not named in documentation |
| Handover Failure Detection | Toyota HSR, Kinova Gen3 |
| UR3 CobotOps | Universal Robots UR3 |
| voraus-AD | Yu-Cobot 6-axis collaborative arm |
| KUKA LWR4+ Joint Torque Collisions | KUKA LWR4+ 7-axis arm |
| AURSAD | Universal Robots UR3e with OnRobot Screwdriver |
| ME-AD | Mitsubishi Electric RV-7FM-D1-S15 6-axis arm |

Only the Handover dataset contains more than one robot with the same failure labels. Every additional dataset contains one robot, so no new cross-robot experiment is valid.

## Handover result from Phase 7 (read only)

| Experiment | Compared with | Macro F1 difference | 95% CI |
|---|---|---|---|
| cross_HSR_to_Kinova_no_adaptation | within_Kinova | -0.395 | -0.526 to -0.259 |
| cross_HSR_to_Kinova_target_normalised | within_Kinova | -0.399 | -0.520 to -0.254 |
| cross_Kinova_to_HSR_no_adaptation | within_HSR | -0.241 | -0.348 to -0.131 |
| cross_Kinova_to_HSR_target_normalised | within_HSR | -0.147 | -0.263 to -0.030 |

All four cross-robot tests scored significantly lower than a model trained on the target robot. These Phase 7 values were read from frozen files and not recomputed.

## Why the additional datasets cannot be combined across robots

- Their failure definitions differ: grip loss, pick-and-place anomalies, collisions, screwdriving failures and lubricant loss.
- Their sensors differ: joint current, joint torque, tool force and torque, and controller signals, at rates from 1 Hz to 1 kHz.
- Even the closest pair, UR3 and UR3e joint current, separated with a domain ROC-AUC of 0.998 on normal data alone.

Matching feature names were not treated as matching physical meaning.
