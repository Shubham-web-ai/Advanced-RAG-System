"""Analytics metric display helpers."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd
import streamlit as st


def render_metric_cards(metrics: List[Dict[str, Any]]) -> None:
    if not metrics:
        return
    cols = st.columns(len(metrics))
    for col, item in zip(cols, metrics):
        col.metric(item.get("label", ""), item.get("value", "N/A"), delta=item.get("delta"))


def render_dataframe(title: str, rows: List[Dict[str, Any]]) -> None:
    st.markdown(f"**{title}**")
    if not rows:
        st.caption("No data available.")
        return
    df = pd.DataFrame(rows)
    st.dataframe(df, width="stretch", hide_index=True)
