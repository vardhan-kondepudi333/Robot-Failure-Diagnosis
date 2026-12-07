"""Status badges and banners using the fixed status vocabulary."""
from __future__ import annotations

from html import escape

from dashboard.config import COLORS, NOT_AVAILABLE

DESCRIPTIONS = {
    'NORMAL': 'The supporting model found no abnormal pattern in this recorded input.',
    'ABNORMAL': 'The supporting model found an abnormal pattern in this recorded input.',
    'WARNING': 'Outputs disagree or need review before relying on them.',
    'UNSUPPORTED INPUT': 'The input failed validation, so no model was run.',
    'MODEL UNAVAILABLE': 'The registered model is missing, failed its integrity check or could not run.',
    'NOT EVALUATED': 'No validated model or calculation supports this output for the selected task.',
    NOT_AVAILABLE: 'This capability is not supported for the selected dataset.',
}


def color(status: str) -> str:
    return COLORS.get(status, COLORS['muted'])


def badge(status: str) -> str:
    c = color(status)
    return f'<span class="rhm-badge" style="color:{c};border-color:{c};background:{c}1A">{escape(status)}</span>'


def banner(st, title: str, status: str, detail: str | None = None, tone: str | None = None) -> None:
    c = color(tone or status)
    st.markdown(f'<div class="rhm-status" style="border-color:{c};background:{c}14"><div class="k">{escape(title)}</div>'
                f'<div class="v" style="color:{c}">{escape(status)}</div><div class="d">{escape(detail or DESCRIPTIONS.get(status, ""))}</div></div>', unsafe_allow_html=True)


def not_available(st, what: str, reason: str) -> None:
    banner(st, what, NOT_AVAILABLE, reason)
