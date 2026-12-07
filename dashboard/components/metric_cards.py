"""Metric cards and page headers."""
from __future__ import annotations

from html import escape

from dashboard import config as C


def header(st, title: str, subtitle: str = '') -> None:
    st.markdown(f'<div class="rhm-header"><div class="t">{escape(title)}</div><div class="s">{escape(subtitle)}</div></div>', unsafe_allow_html=True)


def scope(st, text: str = C.SCOPE_STATEMENT) -> None:
    st.markdown(f'<div class="rhm-scope">{escape(text)}</div>', unsafe_allow_html=True)


def card(label: str, value, note: str = '') -> str:
    return (f'<div class="rhm-card"><div class="label">{escape(str(label))}</div><div class="value">{escape(str(value))}</div>'
            f'<div class="note">{escape(note)}</div></div>')


def cards(st, items: list[tuple]) -> None:
    columns = st.columns(len(items))
    for column, item in zip(columns, items):
        column.markdown(card(*item), unsafe_allow_html=True)


def fmt(value, digits: int = 3) -> str:
    if value is None:
        return '-'
    try:
        if value != value:  # NaN
            return '-'
        return f'{float(value):.{digits}f}'
    except (TypeError, ValueError):
        return str(value)
