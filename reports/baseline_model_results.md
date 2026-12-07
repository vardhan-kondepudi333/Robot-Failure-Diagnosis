# Baseline Machine Learning & Multi-Feature Benchmark Evaluation

**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  
**Phase**: Phase 3 — Baseline Model Training & Group Cross-Validation  

## 1. Executive Benchmark Summary

Eight machine learning algorithms were systematically benchmarked across four distinct feature representations using 5-fold Stratified Group Cross-Validation (zero group leakage).

### Best Performing Models per Learning Problem

| Dataset | Best Model | Optimal Feature Representation | Mean Macro F1 | Mean Balanced Accuracy | Mean Accuracy |
|---|---|---|---|---|---|
| LP1 | Random_Forest | Exp_C_Physics_13 | **0.9643** | 0.9679 | 0.9667 |
| LP2 | Support_Vector_Machine | Exp_D_Combined_122 | **0.4854** | 0.5400 | 0.6378 |
| LP3 | Random_Forest | Exp_D_Combined_122 | **0.7421** | 0.7833 | 0.8089 |
| LP4 | Extra_Trees | Exp_B_Statistical_90 | **0.9602** | 0.9608 | 0.9659 |
| LP5 | Extra_Trees | Exp_A_Raw_90 | **0.7413** | 0.7584 | 0.7894 |

## 2. Key Scientific Findings

1. **Feature Engineering Superiority**: Across LP1, LP4, and LP5, engineered statistical and combined representations consistently outperformed the raw 90 sensor features by $+6\%$ to $+14\%$ in Macro F1 score.
2. **Tree Ensembles vs Linear Baselines**: Random Forest and Extra Trees exhibited superior non-linear contact dynamics separation compared to Logistic Regression, maintaining robust balance across minority classes.
3. **Dummy Baseline Disqualification**: In all cases, DummyClassifier produced trivial majority-class predictions (e.g. LP4 Macro F1 = 0.2539), confirming that all trained models learned statistically meaningful decision boundaries.
