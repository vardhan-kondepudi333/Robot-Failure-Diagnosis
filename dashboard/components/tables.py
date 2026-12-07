"""Small table helpers."""
from __future__ import annotations

import pandas as pd


def key_values(st, items: dict, title: str | None = None) -> None:
    if title:
        st.markdown(f'**{title}**')
    frame = pd.DataFrame([(k, '' if v is None else str(v)) for k, v in items.items()], columns=['Field', 'Value'])
    st.dataframe(frame, hide_index=True)


def rounded(frame: pd.DataFrame, digits: int = 3) -> pd.DataFrame:
    out = frame.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].round(digits)
    return out


def show(st, frame: pd.DataFrame, digits: int = 3, height: int | None = None) -> None:
    kwargs = {'hide_index': True}
    if height:
        kwargs['height'] = height
    st.dataframe(rounded(frame, digits), **kwargs)
