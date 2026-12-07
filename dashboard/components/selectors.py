"""Dataset / platform / task selectors that share one selection across pages."""
from __future__ import annotations

from dashboard.services import model_service, registry_service as reg

KEY = 'rhm_selection'


def current(state) -> dict:
    if KEY not in state:
        first = reg.datasets()[0]
        state[KEY] = {'dataset_id': first.dataset_id, 'platform': first.platforms[0], 'task': first.tasks[0].task, 'detector_task': None}
    return state[KEY]


def remember(state, **values) -> None:
    current(state).update({k: v for k, v in values.items() if v is not None})


def choose(st, key: str, task_types=('classification', 'anomaly_detection'), include=None, show_model=True):
    """Render dataset, platform and task selectors. Returns (DatasetInfo, TaskInfo, platform) or (None, None, None)."""
    selection = current(st.session_state)
    options = [d for d in reg.datasets() if any(t.task_type in task_types for t in d.tasks) and (include is None or d.dataset_id in include)]
    if not options:
        st.warning('No integrated dataset supports this page.')
        return None, None, None
    ids = [d.dataset_id for d in options]
    names = {d.dataset_id: f'{d.name}  ·  {d.robot_platform}' for d in options}
    c1, c2, c3 = st.columns([1.3, 1, 1.6])
    default = ids.index(selection['dataset_id']) if selection['dataset_id'] in ids else 0
    dataset_id = c1.selectbox('Dataset', ids, index=default, format_func=names.get, key=f'{key}_ds')
    dataset = reg.dataset(dataset_id)
    platform_default = dataset.platforms.index(selection['platform']) if selection.get('platform') in dataset.platforms else 0
    platform = c2.selectbox('Robot platform', dataset.platforms, index=platform_default, key=f'{key}_pf_{dataset_id}')
    tasks = [t for t in dataset.tasks if t.task_type in task_types]
    task_ids = [t.task for t in tasks]
    task_default = task_ids.index(selection['task']) if selection.get('task') in task_ids else 0
    task_id = c3.selectbox('Monitoring task', task_ids, index=task_default, format_func=lambda t: reg.task(dataset_id, t).title, key=f'{key}_task_{dataset_id}')
    info = reg.task(dataset_id, task_id)
    remember(st.session_state, dataset_id=dataset_id, platform=platform, task=task_id)
    if show_model:
        status = model_service.model_status(dataset_id, task_id)
        st.caption(f'Model: `{info.model_id}` · {info.algorithm or "see model details"} · status **{status["status"]}** · validation: {info.validation_method}')
    return dataset, info, platform
