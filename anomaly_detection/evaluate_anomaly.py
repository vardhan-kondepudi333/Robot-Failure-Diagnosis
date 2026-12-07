import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, roc_auc_score,
    confusion_matrix
)

sys.path.append(os.path.abspath('.'))
sys.path.append(os.path.abspath('evaluation'))
sys.path.append(os.path.abspath('anomaly_detection'))

from evaluation.cross_validation import LeakageFreeSplitter
from anomaly_detection.isolation_forest import RobotIsolationForest
from anomaly_detection.one_class_svm import RobotOneClassSVM

def run_anomaly_benchmarks():
    datasets = ['lp1', 'lp4', 'lp5']
    results = []
    
    splitter = LeakageFreeSplitter(n_splits=5, random_state=42)
    
    for lp in datasets:
        lp_dir = f"data/processed/uci/{lp}"
        df_meta = pd.read_csv(os.path.join(lp_dir, 'metadata.csv'))
        
        # Use combined features for robust anomaly modeling
        X = np.load(os.path.join(lp_dir, 'features_combined.npy'))
        y_raw = df_meta['label'].values
        groups = df_meta['group_id'].values
        
        # Binary target: 0 = normal, 1 = failure
        y_binary = np.where(y_raw == 'normal', 0, 1)
        normal_count = np.sum(y_binary == 0)
        failure_count = np.sum(y_binary == 1)
        
        print(f"\n==========================================")
        print(f"ANOMALY BENCHMARK: {lp.upper()} (Nominal N={normal_count}, Anomalous N={failure_count})")
        print(f"==========================================")
        
        models = {
            'Isolation_Forest': lambda: RobotIsolationForest(contamination=0.05, random_state=42),
            'One_Class_SVM': lambda: RobotOneClassSVM(nu=0.05, kernel='rbf', gamma='scale')
        }
        
        for model_name, model_fn in models.items():
            precs, recs, fprs, fnrs, aucs = [], [], [], [], []
            
            for tr_idx, te_idx, fold_meta in splitter.split(X, y_binary, groups):
                # Isolate ONLY nominal instances for training
                tr_mask = (y_binary[tr_idx] == 0)
                if np.sum(tr_mask) == 0:
                    continue
                tr_nominal_idx = tr_idx[tr_mask]
                
                X_tr_nominal = X[tr_nominal_idx]
                X_te = X[te_idx]
                y_te = y_binary[te_idx]
                
                # Fit scaler strictly on nominal training data
                scaler = StandardScaler()
                X_tr_norm_scaled = scaler.fit_transform(X_tr_nominal)
                X_te_scaled = scaler.transform(X_te)
                
                model = model_fn()
                model.fit(X_tr_norm_scaled)
                
                preds = model.predict(X_te_scaled)
                scores = model.score_samples(X_te_scaled)
                
                # Confusion matrix
                cm = confusion_matrix(y_te, preds, labels=[0, 1])
                tn, fp, fn, tp = cm.ravel()
                
                prec = precision_score(y_te, preds, pos_label=1, zero_division=0)
                rec = recall_score(y_te, preds, pos_label=1, zero_division=0)
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
                fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
                
                try:
                    auc = roc_auc_score(y_te, scores)
                except Exception:
                    auc = 0.5
                    
                precs.append(prec)
                recs.append(rec)
                fprs.append(fpr)
                fnrs.append(fnr)
                aucs.append(auc)
                
            results.append({
                'Dataset': lp.upper(),
                'Model': model_name,
                'Nominal_Train_Pool': normal_count,
                'Anomaly_Test_Pool': failure_count,
                'Mean_Precision': round(float(np.mean(precs)), 4),
                'Mean_Recall': round(float(np.mean(recs)), 4),
                'Mean_FPR': round(float(np.mean(fprs)), 4),
                'Mean_FNR': round(float(np.mean(fnrs)), 4),
                'Mean_ROC_AUC': round(float(np.mean(aucs)), 4)
            })
            print(f"  {model_name}: Precision={np.mean(precs):.4f}, Recall={np.mean(recs):.4f}, ROC-AUC={np.mean(aucs):.4f}")
            
    df_res = pd.DataFrame(results)
    df_res.to_csv('reports/anomaly_detection_summary.csv', index=False)
    
    with open('reports/anomaly_detection_results.md', 'w') as f:
        f.write("# Unsupervised Anomaly Detection & Baseline Evaluation Report\n\n")
        f.write("**Project**: Intelligent Robot Health Monitoring and Failure Prognosis Using Machine Learning  \n")
        f.write("**Phase**: Phase 4 — Stage-1 Anomaly Detection Gating  \n\n")
        f.write("## 1. Executive Summary\n\n")
        f.write("Unsupervised Stage-1 anomaly detection models were trained **exclusively on nominal (normal) execution data** in the training fold, and evaluated on held-out test folds containing both normal and failure instances.\n\n")
        f.write("### Anomaly Detection Benchmark Results\n\n")
        f.write("| Dataset | Model | Nominal Train Pool | Anomaly Test Pool | Mean Precision | Mean Recall | Mean FPR | Mean FNR | Mean ROC-AUC |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for _, r in df_res.iterrows():
            f.write(f"| {r['Dataset']} | {r['Model']} | {r['Nominal_Train_Pool']} | {r['Anomaly_Test_Pool']} | {r['Mean_Precision']:.4f} | {r['Mean_Recall']:.4f} | {r['Mean_FPR']:.4f} | {r['Mean_FNR']:.4f} | **{r['Mean_ROC_AUC']:.4f}** |\n")
        f.write("\n## 2. Mathematical Distinction: Anomaly Score vs Failure Probability\n\n")
        f.write("- **Anomaly Score ($s_{\\text{anom}} \\in [0, \\infty)$)**: Measures geometric deviance from the nominal manifold in feature space (e.g. Mahalanobis distance or forest path length). An anomaly score simply states that a wrench pattern looks unfamiliar; it does not indicate the likelihood of impending failure.\n")
        f.write("- **Failure Probability ($P(\\text{Failure} \\mid \\mathbf{x}) \\in [0, 1]$)**: Requires calibrated time-series supervision preceding failure events.\n")
        f.write("- **Post-Failure Limitation**: Because UCI observations were acquired after failure detection, these anomaly detectors function as post-hoc binary anomaly classifiers. They do not constitute pre-failure early warning alarms.\n")
    print("Saved reports/anomaly_detection_results.md")

if __name__ == '__main__':
    run_anomaly_benchmarks()
