"""Custom CSS and Plotly styling for the dark 'security console' look."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

import settings

P = settings.PALETTE

CSS = f"""
<style>
.block-container {{ padding-top: 4.2rem; max-width: 1240px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
[data-testid="stMetric"] {{
    background: {P['panel']}; border: 1px solid {P['line']}; border-radius: 10px; padding: 14px 16px;
}}
[data-testid="stMetricLabel"] p {{ color: {P['muted']}; font-size: 0.82rem; text-transform: uppercase;
    letter-spacing: 0.06em; }}
.ps-hero {{ display:flex; align-items:center; justify-content:space-between; gap:16px; margin-bottom: 6px; }}
.ps-hero h1 {{ font-size: 1.85rem; margin: 0; }}
.ps-sub {{ color: {P['muted']}; margin: 2px 0 16px 0; }}
.ps-chip {{ display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem;
    font-weight: 600; border: 1px solid {P['line']}; color: {P['muted']}; margin-right: 6px; }}
.ps-verdict {{ border-radius: 12px; padding: 18px 20px; border: 1px solid; margin-bottom: 12px; }}
.ps-verdict .label {{ font-size: 0.78rem; letter-spacing: 0.08em; text-transform: uppercase; opacity: 0.85; }}
.ps-verdict .title {{ font-size: 1.6rem; font-weight: 700; margin: 2px 0 4px 0; }}
.ps-verdict .head {{ color: {P['text']}; }}
.ps-msg {{ background: {P['panel']}; border: 1px solid {P['line']}; border-radius: 10px; padding: 14px 16px;
    font-family: 'IBM Plex Mono', monospace; font-size: 0.86rem; line-height: 1.6; white-space: pre-wrap;
    word-break: break-word; }}
.ps-msg mark {{ border-radius: 4px; padding: 0 2px; color: {P['text']}; }}
.ps-msg mark.phishing {{ background: rgba(239,83,80,0.28); border-bottom: 2px solid #EF5350; }}
.ps-msg mark.spam {{ background: rgba(233,162,59,0.25); border-bottom: 2px solid #E9A23B; }}
.ps-msg mark.safe {{ background: rgba(43,182,115,0.22); border-bottom: 2px solid #2BB673; }}
.ps-ind {{ border-left: 3px solid; padding: 8px 12px; margin: 6px 0; background: {P['panel']};
    border-radius: 0 8px 8px 0; }}
.ps-ind .t {{ font-weight: 600; }}
.ps-ind .e {{ color: {P['muted']}; font-size: 0.86rem; }}
.ps-step {{ display:flex; gap: 12px; padding: 8px 0; border-bottom: 1px dashed {P['line']}; }}
.ps-step .n {{ min-width: 26px; height: 26px; border-radius: 50%; background: {P['panel_2']};
    border: 1px solid {P['accent']}; color: {P['accent']}; display:flex; align-items:center;
    justify-content:center; font-size: 0.78rem; font-weight: 700; }}
.ps-step .s {{ font-weight: 600; min-width: 74px; color: {P['accent_2']}; }}
.ps-legend span {{ margin-right: 14px; font-size: 0.8rem; color: {P['muted']}; }}
.ps-legend i {{ display:inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; }}
.ps-cycle {{ display:flex; flex-wrap: wrap; gap: 6px; align-items: center; }}
.ps-cycle div {{ background: {P['panel']}; border: 1px solid {P['line']}; padding: 8px 12px; border-radius: 8px;
    font-weight: 600; font-size: 0.88rem; }}
.ps-cycle b {{ color: {P['muted']}; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def chart_layout(fig: go.Figure, height: int = 320, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=36, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", color=P["text"], size=13),
        showlegend=legend, legend=dict(orientation="h", y=-0.15),
        title_font=dict(size=15),
    )
    fig.update_xaxes(gridcolor=P["line"], zerolinecolor=P["line"])
    fig.update_yaxes(gridcolor=P["line"], zerolinecolor=P["line"])
    return fig
