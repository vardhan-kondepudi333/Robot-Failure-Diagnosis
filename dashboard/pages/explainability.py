"""Page 7 - Explainable AI, using only the explanation methods each project phase validated."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard import config as C
from dashboard.components import charts, metric_cards as mc, status_indicators as si, tables
from dashboard.services import registry_service as reg, results_service as rs

CAUSATION = 'Feature importance shows how much a model depends on, or is associated with, an input. It does not establish physical causation.'
UCI_CHANNELS = ('Fx', 'Fy', 'Fz', 'Tx', 'Ty', 'Tz')


def _channel(feature: str) -> str:
    head = feature.split('_')[0]
    return head if head in UCI_CHANNELS else 'derived multi-channel'


def _uci(task: str) -> None:
    status = rs.p5_explainability_status().set_index('task').loc[task]
    imp = rs.p5_feature_importance(task)
    st.caption(f"Model {status.algorithm} on {status.representation}. Permutation importance: {status.heldout_permutation_importance}. Tree importance: {status.tree_importance} SHAP: {status.shap}")
    top = imp.sort_values('heldout_permutation_drop_in_macro_f1_mean', ascending=False).head(5)
    st.markdown('**Top five influential features** (held-out permutation importance)')
    tables.show(st, top[['feature', 'heldout_permutation_drop_in_macro_f1_mean', 'heldout_permutation_drop_sd_across_folds', 'tree_impurity_importance', 'mean_abs_shap']], 4)
    t1, t2, t3, t4 = st.tabs(['Permutation importance', 'Tree-based importance', 'SHAP', 'Sensor channel contribution'])
    with t1:
        charts.show(st, charts.importance_bar(imp, 'feature', 'heldout_permutation_drop_in_macro_f1_mean', 'Held-out permutation importance (drop in macro F1)', 'heldout_permutation_drop_sd_across_folds', x_title='Macro F1 drop'), key='xa_perm')
    with t2:
        charts.show(st, charts.importance_bar(imp, 'feature', 'tree_impurity_importance', 'Impurity importance of the final fitted model', x_title='Importance'), key='xa_tree')
    with t3:
        if imp['mean_abs_shap'].notna().any() and str(status.shap).startswith('TreeSHAP'):
            charts.show(st, charts.importance_bar(imp, 'feature', 'mean_abs_shap', 'Mean |SHAP| on training records (descriptive)', x_title='Mean |SHAP|'), key='xa_shap')
        else:
            si.banner(st, 'SHAP', C.NOT_EVALUATED, str(status.shap))
    with t4:
        grouped = imp.assign(channel=imp.feature.map(_channel)).groupby('channel', as_index=False)['heldout_permutation_drop_in_macro_f1_mean'].sum()
        charts.show(st, charts.importance_bar(grouped, 'channel', 'heldout_permutation_drop_in_macro_f1_mean', 'Summed permutation importance by sensor channel', x_title='Summed macro F1 drop'), key='xa_ch')
        st.caption('Features computed from several channels (for example resultant or lateral force) are grouped as "derived multi-channel". Sums of correlated features overstate independent contribution.')
    st.markdown('**Failure-category feature comparison** (class mean, standardised difference from the normal class)')
    comp = rs.p5_class_comparison(task)
    feats = top.feature.tolist()
    sub = comp[comp.feature.isin(feats)]
    fig = px.bar(sub, x='feature', y='standardised_difference_from_normal', color='label', barmode='group', title='Top features: standardised difference from normal records')
    fig.update_layout(height=380, yaxis_title='Standardised difference')
    charts.show(st, fig, key='xa_cls')


def _handover() -> None:
    imp = rs.p7_signal_importance()
    st.caption('Phase 7: signal-level permutation importance on validation trials (all features of one signal shuffled together).')
    st.markdown('**Top five influential signals**')
    tables.show(st, imp.sort_values('macro_f1_drop_mean', ascending=False).head(5), 4)
    charts.show(st, charts.importance_bar(imp, 'signal', 'macro_f1_drop_mean', 'Validation permutation importance by wrench signal', 'macro_f1_drop_sd', x_title='Macro F1 drop'), key='xh_perm')
    c1, c2 = st.columns(2)
    with c1:
        si.banner(st, 'Tree-based / SHAP importance', C.NOT_EVALUATED, 'Not computed for the frozen Hist Gradient Boosting model in Phase 7.')
    with c2:
        si.banner(st, 'Failure-category feature comparison', C.NOT_EVALUATED, 'Per-class importance was not computed in Phase 7.')


def _phase8(dataset_id: str, task: str) -> None:
    sig = rs.p8_signal_importance()
    sig = sig[(sig.dataset_id == dataset_id) & (sig.task == task)]
    if sig.empty:
        si.banner(st, 'Global importance', C.NOT_EVALUATED, 'Phase 8A computed explanations for classification tasks only. Anomaly detectors have local occlusion explanations on the prediction pages.')
        return
    st.caption('Phase 8A: signal-level permutation importance on validation rows (all features of one signal shuffled together, 5 repeats). Never computed on test data.')
    st.markdown('**Top five influential signals**')
    tables.show(st, sig.sort_values('macro_f1_drop', ascending=False).head(5)[['signal', 'macro_f1_drop', 'sd']], 4)
    t1, t2, t3 = st.tabs(['Permutation importance (sensor channel contribution)', 'Model-specific importance', 'Failure-category comparison'])
    with t1:
        charts.show(st, charts.importance_bar(sig, 'signal', 'macro_f1_drop', 'Validation permutation importance by signal', 'sd', x_title='Macro F1 drop'), key='x8_perm')
    with t2:
        model = rs.p8_model_importance()
        model = model[(model.dataset_id == dataset_id) & (model.task == task)]
        if model.empty:
            si.banner(st, 'Model-specific importance', C.NOT_EVALUATED, 'Not computed for this model type (for example logistic regression or histogram gradient boosting).')
        for method, part in model.groupby('method'):
            charts.show(st, charts.importance_bar(part, 'feature', 'value', f'{method} (top 10 features)', top=10), key=f'x8_m_{method}')
    with t3:
        cls = rs.p8_class_importance()
        cls = cls[(cls.dataset_id == dataset_id) & (cls.task == task)]
        top = sig.sort_values('macro_f1_drop', ascending=False).signal.head(6)
        cls = cls[cls.signal.isin(top)].assign(**{'class': lambda f: f['class'].astype(str).map(lambda c: reg.display_class(dataset_id, task, c))})
        fig = px.bar(cls, x='signal', y='f1_drop', color='class', barmode='group', title='Per-class F1 drop when each top signal is shuffled')
        fig.update_layout(height=380, yaxis_title='F1 drop')
        charts.show(st, fig, key='x8_cls')


def render() -> None:
    mc.header(st, 'Explainable AI', 'Global, per-class and local explanations from the validated methods of each phase.')
    mc.scope(st, CAUSATION)
    datasets = reg.datasets()
    c1, c2 = st.columns([1, 1.6])
    dataset_id = c1.selectbox('Dataset', [d.dataset_id for d in datasets], format_func=lambda i: reg.dataset(i).name, key='xp_ds')
    dataset = reg.dataset(dataset_id)
    task_id = c2.selectbox('Task', [t.task for t in dataset.tasks], format_func=lambda t: reg.task(dataset_id, t).title, key=f'xp_task_{dataset_id}')
    task = reg.task(dataset_id, task_id)
    st.subheader('Global feature importance')
    try:
        if dataset_id == reg.UCI:
            _uci(task_id)
        elif dataset_id == reg.HANDOVER:
            _handover()
        else:
            _phase8(dataset_id, task_id)
    except FileNotFoundError as exc:
        st.error(str(exc))
    st.subheader('Local prediction explanation')
    history = [r for r in st.session_state.get('rhm_history', []) if r['dataset_id'] == dataset_id and r['task'] == task_id and r['important_features']]
    if not history:
        st.info('Run a prediction for this dataset and task (Failure Classification, Health Monitoring or Anomaly Detection) to see its local explanation here.')
        return
    record = history[-1]
    st.caption(f"Latest prediction {record['prediction_id']} at {record['timestamp']} on {record['input_label']}: "
               f"{reg.display_class(dataset_id, task_id, record['predicted_category']) if record['predicted_category'] is not None else record['anomaly_status']}.")
    charts.show(st, charts.effect_bar(record['important_features'][:10], 'Local explanation of the latest prediction'), key='xp_local')
    st.caption((record['explanation_method'] or '') + ' ' + CAUSATION)
    _ = task, pd
