"""INTELLIGENT ROBOT HEALTH MONITORING SYSTEM - Phase 8B Streamlit application.

Launch from the project root:
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard import config as C, styles  # noqa: E402
from dashboard.navigation import build  # noqa: E402
from dashboard.services import history_service, registry_service as reg  # noqa: E402

st.set_page_config(page_title='Robot Health Monitoring', page_icon=':material/precision_manufacturing:', layout='wide', initial_sidebar_state='expanded')
styles.inject(st)

with st.sidebar:
    st.markdown(f"<div style='font-weight:800;letter-spacing:.06em;font-size:.95rem'>{C.APP_NAME}</div>"
                f"<div style='color:{C.COLORS['muted']};font-size:.76rem;margin:.2rem 0 .6rem 0'>{C.PHASE} · recorded-data monitoring</div>", unsafe_allow_html=True)

page = st.navigation(build(st))

with st.sidebar:
    st.divider()
    try:
        summary = reg.summary()
        st.caption(f"{summary['datasets']} integrated datasets · {summary['tasks']} registered tasks · {history_service.count(st.session_state)} predictions this session")
    except Exception as exc:  # noqa: BLE001
        st.error(f'Registry error: {exc}')
    st.caption('Runs locally. No robot connection, no internet access needed.')

page.run()
