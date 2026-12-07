# Final Model Selection

## How models were selected

Each final configuration was chosen by repeated group-aware cross-validation on all records of that task, ranked by macro F1 and then balanced accuracy. Accuracy was not used for selection. The selection score is optimistic because the same data chose the model. **Quote the nested macro F1 as the performance estimate.**

| Task | Algorithm | Feature representation | Features kept | Hyperparameters | Selection CV macro F1 (optimistic) | Nested macro F1 (use this) | Nested balanced accuracy |
|---|---|---|---|---|---|---|---|
| LP1 | Extra_Trees | combined_122 | all | {"max_depth": null, "min_samples_leaf": 1, "n_estimators": 200} | 0.977 | 0.968 | 0.970 |
| LP2 | Gradient_Boosting | combined_122 | all | {"learning_rate": 0.05, "max_depth": 2, "n_estimators": 100} | 0.627 | 0.486 | 0.485 |
| LP3 | Gradient_Boosting | combined_122 | all | {"learning_rate": 0.1, "max_depth": 2, "n_estimators": 100} | 0.813 | 0.667 | 0.661 |
| LP4 | Extra_Trees | statistical_90 | all | {"max_depth": null, "min_samples_leaf": 1, "n_estimators": 200} | 0.960 | 0.948 | 0.945 |
| LP5 | Random_Forest | combined_122 | all | {"max_depth": null, "min_samples_leaf": 1, "n_estimators": 200} | 0.776 | 0.733 | 0.731 |

Final pipelines are saved in `models/saved/phase5/`. Each bundle includes preprocessing, the classifier, the anomaly detector and the normal reference data.

## Selection stability

| Task | Distinct configurations chosen across 25 outer folds | Most frequent choice | Share of outer folds |
|---|---|---|---|
| LP1 | 6 | Random_Forest / statistical_90 | 0.48 |
| LP2 | 13 | Logistic_Regression / combined_122 | 0.20 |
| LP3 | 12 | Extra_Trees / statistical_90 | 0.16 |
| LP4 | 7 | Extra_Trees / statistical_90 | 0.60 |
| LP5 | 8 | Extra_Trees / statistical_90 | 0.28 |

Selection varied across outer folds, especially for LP2 and LP3. These choices are the best available from this search and should not be read as evidence that one algorithm is definitively superior.

## Strongest fixed families

These rows are descriptive. Choosing the top row after seeing it would reintroduce selection bias, so the unbiased estimate remains the automatic-selection row in `reports/final_model_comparison.csv`.

| Task | Representation | Algorithm | Macro F1 | Balanced accuracy |
|---|---|---|---|---|
| LP1 | combined_122 | Extra_Trees | 0.972 | 0.971 |
| LP1 | combined_122 | Random_Forest | 0.968 | 0.971 |
| LP1 | statistical_90 | Random_Forest | 0.968 | 0.971 |
| LP2 | statistical_90 | Gradient_Boosting | 0.533 | 0.521 |
| LP2 | combined_122 | Gradient_Boosting | 0.531 | 0.530 |
| LP2 | statistical_90 | Logistic_Regression | 0.525 | 0.536 |
| LP3 | combined_122 | Gradient_Boosting | 0.800 | 0.778 |
| LP3 | statistical_90 | Hist_Gradient_Boosting | 0.733 | 0.768 |
| LP3 | statistical_90 | Extra_Trees | 0.728 | 0.709 |
| LP4 | statistical_90 | Extra_Trees | 0.957 | 0.956 |
| LP4 | combined_122 | Extra_Trees | 0.955 | 0.953 |
| LP4 | combined_122 | K_Nearest_Neighbors | 0.940 | 0.943 |
| LP5 | combined_122 | Random_Forest | 0.754 | 0.759 |
| LP5 | physics_13 | Random_Forest | 0.743 | 0.745 |
| LP5 | statistical_90 | Extra_Trees | 0.741 | 0.738 |
