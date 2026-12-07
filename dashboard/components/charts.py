"""Plotly figure builders. Every chart plots values passed in by the caller; nothing is invented."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard import styles  # noqa: F401 - registers the dark template
from dashboard.config import COLORS, SERIES


def importance_bar(frame: pd.DataFrame, name_col: str, value_col: str, title: str, error_col: str | None = None, top: int = 15, x_title: str = '') -> go.Figure:
    data = frame.dropna(subset=[value_col]).sort_values(value_col, ascending=False).head(top).iloc[::-1]
    fig = go.Figure(go.Bar(x=data[value_col], y=data[name_col].astype(str), orientation='h', marker_color=COLORS['accent_2'],
                           error_x=dict(type='data', array=data[error_col], color=COLORS['muted']) if error_col and error_col in data else None))
    fig.update_layout(title=title, height=max(260, 26 * len(data) + 90), xaxis_title=x_title, yaxis_title='', yaxis=dict(automargin=True))
    return fig


def effect_bar(items: list[dict], title: str) -> go.Figure:
    data = pd.DataFrame(items)
    if data.empty:
        return go.Figure().update_layout(title=f'{title} (no explanation available)', height=200)
    data = data.iloc[::-1]
    colors = [COLORS['ABNORMAL'] if v < 0 else COLORS['accent_2'] for v in data.effect]
    fig = go.Figure(go.Bar(x=data.effect, y=data.name, orientation='h', marker_color=colors, hovertext=data.get('detail')))
    fig.update_layout(title=title, height=max(220, 34 * len(data) + 90), xaxis_title='Effect on model output (positive = supports the result)', yaxis=dict(automargin=True))
    return fig


def confusion(matrix: pd.DataFrame, title: str) -> go.Figure:
    z = matrix.to_numpy(dtype=float)
    rows = [str(i).replace('true: ', '') for i in matrix.index]
    cols = [str(c).replace('predicted: ', '') for c in matrix.columns]
    norm = z / np.where(z.sum(axis=1, keepdims=True) == 0, 1, z.sum(axis=1, keepdims=True))
    text = [[f'{int(v) if float(v).is_integer() else round(v, 1)}' for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=norm, x=cols, y=rows, text=text, texttemplate='%{text}', colorscale=[[0, COLORS['panel_alt']], [1, COLORS['accent_2']]],
                               zmin=0, zmax=1, colorbar=dict(title='Row share'), hovertemplate='true %{y}<br>predicted %{x}<br>count %{text}<extra></extra>'))
    fig.update_layout(title=title, xaxis_title='Predicted', yaxis_title='True', height=max(320, 42 * len(rows) + 140), yaxis=dict(autorange='reversed', automargin=True))
    return fig


def metric_bars(frame: pd.DataFrame, label_col: str, metrics: list[str], title: str, ci: tuple | None = None) -> go.Figure:
    fig = go.Figure()
    for i, m in enumerate(metrics):
        if m not in frame:
            continue
        error = None
        if ci and m == ci[0] and ci[1] in frame and ci[2] in frame:
            error = dict(type='data', symmetric=False, array=frame[ci[2]] - frame[m], arrayminus=frame[m] - frame[ci[1]], color=COLORS['muted'])
        fig.add_bar(x=frame[label_col].astype(str), y=frame[m], name=m.replace('_', ' '), marker_color=SERIES[i % len(SERIES)], error_y=error)
    fig.update_layout(title=title, barmode='group', yaxis=dict(range=[0, 1.05], title='Score'), height=380)
    return fig


def gauge(score: float, threshold: float, title: str) -> go.Figure:
    high = max(score, threshold) * 1.35 if max(score, threshold) > 0 else 1.0
    low = min(0.0, score)
    fig = go.Figure(go.Indicator(mode='gauge+number', value=score, number=dict(valueformat='.4f'), title=dict(text=title),
                                 gauge=dict(axis=dict(range=[low, high]), bar=dict(color=COLORS['ABNORMAL'] if score > threshold else COLORS['NORMAL']),
                                            steps=[dict(range=[low, threshold], color=COLORS['panel_alt']), dict(range=[threshold, high], color='#3A1E22')],
                                            threshold=dict(line=dict(color=COLORS['accent'], width=3), value=threshold))))
    fig.update_layout(height=260, margin=dict(l=30, r=30, t=60, b=10))
    return fig


def time_series(frame: pd.DataFrame, time_col: str, channels: list[str], title: str, x_title: str, y_title: str = 'Value (source units)') -> go.Figure:
    fig = go.Figure()
    for i, c in enumerate(channels):
        fig.add_scatter(x=frame[time_col], y=frame[c], mode='lines', name=c, line=dict(width=1.4, color=SERIES[i % len(SERIES)]))
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title=y_title, height=420, hovermode='x unified')
    return fig


def compare_series(a: pd.DataFrame, b: pd.DataFrame, time_col: str, channel: str, label_a: str, label_b: str, x_title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=a[time_col], y=a[channel], mode='lines', name=label_a, line=dict(color=COLORS['NORMAL'], width=1.5))
    fig.add_scatter(x=b[time_col], y=b[channel], mode='lines', name=label_b, line=dict(color=COLORS['ABNORMAL'], width=1.5))
    fig.update_layout(title=f'{channel}: {label_a} vs {label_b}', xaxis_title=x_title, yaxis_title=f'{channel} (source units)', height=380, hovermode='x unified')
    return fig


def distribution_with_marker(values, marker: float, title: str, x_title: str) -> go.Figure:
    fig = go.Figure(go.Histogram(x=values, nbinsx=25, marker_color=COLORS['accent_2'], name='Normal reference'))
    fig.add_vline(x=marker, line_color=COLORS['accent'], line_width=3, annotation_text='this input', annotation_font_color=COLORS['accent'])
    fig.update_layout(title=title, xaxis_title=x_title, yaxis_title='Normal records', height=320, showlegend=False)
    return fig


def interval_bars(frame: pd.DataFrame, label_col: str, value_col: str, low_col: str, high_col: str, title: str, y_title: str) -> go.Figure:
    colors = [COLORS['ABNORMAL'] if v < 0 else COLORS['NORMAL'] for v in frame[value_col]]
    fig = go.Figure(go.Bar(x=frame[label_col], y=frame[value_col], marker_color=colors,
                           error_y=dict(type='data', symmetric=False, array=frame[high_col] - frame[value_col], arrayminus=frame[value_col] - frame[low_col], color=COLORS['text'])))
    fig.add_hline(y=0, line_color=COLORS['muted'])
    fig.update_layout(title=title, yaxis_title=y_title, height=380)
    return fig


def show(st, fig: go.Figure, key: str | None = None) -> None:
    """Render with the project template (theme=None keeps the dark industrial style)."""
    st.plotly_chart(fig, theme=None, key=key)
