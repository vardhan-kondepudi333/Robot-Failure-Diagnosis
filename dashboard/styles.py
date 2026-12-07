"""Shared visual style: CSS for Streamlit and a Plotly template."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

from dashboard.config import COLORS, SERIES

CSS = f"""
<style>
:root {{ --panel: {COLORS['panel']}; --border: {COLORS['border']}; --muted: {COLORS['muted']}; --accent: {COLORS['accent']}; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px; }}
h1, h2, h3 {{ letter-spacing: .02em; }}
.rhm-header {{ border-left: 4px solid var(--accent); padding: .2rem 0 .2rem .9rem; margin-bottom: 1.1rem; }}
.rhm-header .t {{ font-size: 1.55rem; font-weight: 700; color: {COLORS['text']}; }}
.rhm-header .s {{ font-size: .92rem; color: var(--muted); margin-top: .15rem; }}
.rhm-card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: .9rem 1rem; height: 100%; }}
.rhm-card .label {{ font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; color: var(--muted); }}
.rhm-card .value {{ font-size: 1.7rem; font-weight: 700; color: {COLORS['text']}; line-height: 1.25; margin-top: .2rem; }}
.rhm-card .note {{ font-size: .78rem; color: var(--muted); margin-top: .25rem; }}
.rhm-ds {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: .9rem 1rem; margin-bottom: .8rem; }}
.rhm-ds .name {{ font-weight: 700; font-size: 1.02rem; }}
.rhm-ds .meta {{ color: var(--muted); font-size: .82rem; margin: .15rem 0 .45rem 0; }}
.rhm-ds .row {{ font-size: .84rem; margin: .12rem 0; }}
.rhm-ds .row b {{ color: {COLORS['muted']}; font-weight: 600; }}
.rhm-badge {{ display: inline-block; padding: .14rem .55rem; border-radius: 999px; font-size: .74rem; font-weight: 700; letter-spacing: .05em; margin: .1rem .25rem .1rem 0; border: 1px solid; }}
.rhm-status {{ border-radius: 10px; padding: .8rem 1rem; border: 1px solid; margin-bottom: .6rem; }}
.rhm-status .k {{ font-size: .74rem; text-transform: uppercase; letter-spacing: .08em; opacity: .85; }}
.rhm-status .v {{ font-size: 1.35rem; font-weight: 800; letter-spacing: .04em; }}
.rhm-status .d {{ font-size: .82rem; opacity: .9; margin-top: .2rem; }}
.rhm-scope {{ background: {COLORS['panel_alt']}; border: 1px dashed var(--border); border-radius: 8px; padding: .55rem .8rem; font-size: .82rem; color: var(--muted); margin: .4rem 0 1rem 0; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid var(--border); }}
div[data-testid="stMetricValue"] {{ font-size: 1.5rem; }}
</style>
"""


def plotly_template() -> go.layout.Template:
    template = go.layout.Template()
    template.layout = go.Layout(
        paper_bgcolor=COLORS['panel'], plot_bgcolor=COLORS['panel'], font=dict(color=COLORS['text'], size=12),
        colorway=SERIES, margin=dict(l=50, r=20, t=50, b=45), title=dict(font=dict(size=14)),
        xaxis=dict(gridcolor=COLORS['border'], zerolinecolor=COLORS['border'], linecolor=COLORS['border']),
        yaxis=dict(gridcolor=COLORS['border'], zerolinecolor=COLORS['border'], linecolor=COLORS['border']),
        legend=dict(bgcolor='rgba(0,0,0,0)', bordercolor=COLORS['border']), hoverlabel=dict(bgcolor=COLORS['panel_alt']),
    )
    return template


pio.templates['rhm_dark'] = plotly_template()
pio.templates.default = 'rhm_dark'


def inject(st) -> None:
    st.markdown(CSS, unsafe_allow_html=True)
