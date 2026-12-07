"""Reusable Streamlit building blocks."""
from __future__ import annotations

import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import settings
from core.models import Hit, ScanReport
from interface.style import P, chart_layout

SEVERITY_ICON = {"critical": "⛔", "warning": "⚠️", "info": "ℹ️"}
SUPPORT_COLOR = {"phishing": "#EF5350", "spam": "#E9A23B", "safe": "#2BB673"}


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f"<div class='ps-hero'><h1>{html.escape(title)}</h1></div>"
                f"<p class='ps-sub'>{html.escape(subtitle)}</p>", unsafe_allow_html=True)


def verdict_banner(report: ScanReport) -> None:
    v = settings.VERDICTS[report.verdict]
    color = v["color"]
    extra = ""
    if report.verdict == "review":
        extra = f" &middot; leaning <b>{report.leaning}</b>"
    st.markdown(
        f"<div class='ps-verdict' style='border-color:{color};background:linear-gradient(90deg,{color}22,transparent)'>"
        f"<div class='label' style='color:{color}'>Verdict{(' &middot; case #' + str(report.scan_id)) if report.scan_id else ''}</div>"
        f"<div class='title' style='color:{color}'>{html.escape(v['title'])}</div>"
        f"<div class='head'>{html.escape(report.headline)}{extra}</div></div>",
        unsafe_allow_html=True)


def risk_gauge(score: int, height: int = 210) -> go.Figure:
    color = "#2BB673" if score < 30 else "#E9A23B" if score < 60 else "#EF5350"
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"suffix": "/100", "font": {"size": 34}},
        title={"text": "Risk score", "font": {"size": 14, "color": P["muted"]}},
        gauge={"axis": {"range": [0, 100], "tickcolor": P["muted"]},
               "bar": {"color": color, "thickness": 0.32},
               "bgcolor": P["panel"], "borderwidth": 0,
               "steps": [{"range": [0, 30], "color": "rgba(43,182,115,0.12)"},
                         {"range": [30, 60], "color": "rgba(233,162,59,0.12)"},
                         {"range": [60, 100], "color": "rgba(239,83,80,0.14)"}]}))
    return chart_layout(fig, height=height, legend=False).update_layout(margin=dict(l=30, r=30, t=50, b=10))


def probability_bars(model: dict, fused: dict) -> go.Figure:
    labels = list(settings.LABELS)
    fig = go.Figure()
    fig.add_bar(name="Model only", y=labels, x=[model[l] for l in labels], orientation="h",
                marker_color="#5B6B88", text=[f"{model[l]:.0%}" for l in labels], textposition="outside")
    fig.add_bar(name="After fusion with indicators", y=labels, x=[fused[l] for l in labels], orientation="h",
                marker_color=[settings.CHART_COLORS[l] for l in labels],
                text=[f"{fused[l]:.0%}" for l in labels], textposition="outside")
    fig.update_layout(barmode="group", xaxis=dict(range=[0, 1.15], tickformat=".0%"),
                      title="Class probabilities", bargap=0.35)
    return chart_layout(fig, height=250)


def highlighted_message(report: ScanReport) -> str:
    obs = report.observation
    text = f"{obs.subject}\n{obs.body}" if obs.subject else obs.body
    priority = {"phishing": 3, "spam": 2, "safe": 1}
    marks: list[tuple[int, int, str, str]] = []
    for h in report.hits:
        for s, e in h.spans:
            marks.append((s, e, h.supports, h.title))
    marks.sort(key=lambda m: (m[0], -priority[m[2]]))
    merged: list[tuple[int, int, str, str]] = []
    for s, e, sup, title in marks:
        if merged and s < merged[-1][1]:
            ps, pe, psup, pt = merged[-1]
            if priority[sup] > priority[psup]:
                psup, pt = sup, title
            merged[-1] = (ps, max(pe, e), psup, pt)
        else:
            merged.append((s, e, sup, title))
    out, pos = [], 0
    for s, e, sup, title in merged:
        out.append(html.escape(text[pos:s]))
        out.append(f"<mark class='{sup}' title='{html.escape(title)}'>{html.escape(text[s:e])}</mark>")
        pos = e
    out.append(html.escape(text[pos:]))
    legend = ("<div class='ps-legend' style='margin-top:6px'>"
              "<span><i style='background:#EF5350'></i>phishing sign</span>"
              "<span><i style='background:#E9A23B'></i>spam sign</span>"
              "<span><i style='background:#2BB673'></i>reassuring sign</span></div>")
    return f"<div class='ps-msg'>{''.join(out)}</div>{legend}"


def indicator_cards(hits: list[Hit]) -> None:
    if not hits:
        st.info("No rule-based indicators fired for this message.")
        return
    for h in hits:
        color = SUPPORT_COLOR[h.supports]
        ev = f"<div class='e'>Evidence: {html.escape(h.evidence)}</div>" if h.evidence else ""
        st.markdown(
            f"<div class='ps-ind' style='border-color:{color}'>"
            f"<div class='t'>{SEVERITY_ICON[h.severity]} {html.escape(h.title)} "
            f"<span class='ps-chip'>{h.supports} +{h.weight:g}</span><span class='ps-chip'>{h.severity}</span>"
            f"<span class='ps-chip'>{h.source}</span></div>"
            f"<div class='e'>{html.escape(h.explain)}</div>{ev}</div>", unsafe_allow_html=True)


def word_impact_chart(words: list[tuple[str, float]], label: str) -> go.Figure | None:
    if not words:
        return None
    df = pd.DataFrame(words, columns=["word", "impact"]).iloc[::-1]
    fig = go.Figure(go.Bar(x=df.impact, y=df.word, orientation="h",
                           marker_color=settings.CHART_COLORS.get(label, P["accent"]),
                           text=[f"{v:.2f}" for v in df.impact], textposition="outside"))
    fig.update_layout(title=f"Words that pushed the model towards '{label}'",
                      xaxis=dict(title="Influence (drop in model score when the word is removed)"))
    return chart_layout(fig, height=60 + 32 * len(df), legend=False)


def trace_timeline(report: ScanReport) -> None:
    rows = []
    for i, step in enumerate(report.trace, start=1):
        rows.append(f"<div class='ps-step'><div class='n'>{i}</div><div class='s'>{html.escape(step.step)}</div>"
                    f"<div>{html.escape(step.summary)}</div></div>")
    st.markdown("".join(rows), unsafe_allow_html=True)
    with st.expander("Raw trace data (JSON)"):
        st.json([{"step": s.step, **s.detail} for s in report.trace], expanded=False)


def verdict_label(v: str) -> str:
    return settings.VERDICTS.get(v, {"title": v})["title"]
