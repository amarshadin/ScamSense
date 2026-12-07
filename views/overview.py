"""Overview dashboard: what the agent has seen so far."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import settings
from interface import session, widgets
from interface.style import chart_layout

agent = session.agent()
widgets.page_header("Overview", "A summary of every message scanned on this device.")

c_btn, c_info = st.columns([1, 3])
if c_btn.button("Scan demo messages", icon=":material/play_arrow:"):
    with st.spinner("Scanning 12 example messages…"):
        for _, sender, text in session.EXAMPLES:
            agent.scan(text, sender)
    st.toast("12 demo messages scanned")

df = agent.repo.scans()
if df.empty:
    c_info.caption("No scans yet. Scan a message or load the demo messages to populate the dashboard.")
    st.stop()

df["scanned_at"] = pd.to_datetime(df["scanned_at"])
counts = df.verdict.value_counts()
k = st.columns(5)
k[0].metric("Messages scanned", len(df))
k[1].metric("Phishing caught", int(counts.get("phishing", 0)))
k[2].metric("Spam", int(counts.get("spam", 0)))
k[3].metric("Needs verification", int(counts.get("review", 0) + counts.get("insufficient", 0)))
k[4].metric("Average risk", f"{df.risk_score.mean():.0f}/100")

c1, c2 = st.columns(2, gap="large")
with c1:
    vc = df.verdict.value_counts().reset_index()
    vc.columns = ["verdict", "count"]
    vc["name"] = vc.verdict.map(widgets.verdict_label)
    fig = go.Figure(go.Pie(labels=vc.name, values=vc["count"], hole=0.62, sort=False,
                           marker=dict(colors=[settings.CHART_COLORS[v] for v in vc.verdict]),
                           textinfo="value+percent"))
    fig.update_layout(title="Verdicts")
    st.plotly_chart(chart_layout(fig, 330), width="stretch", config={"displayModeBar": False})
with c2:
    daily = df.assign(day=df.scanned_at.dt.strftime("%d %b")).groupby(["day", "verdict"]).size().reset_index(name="n")
    fig = px.bar(daily, x="day", y="n", color="verdict", color_discrete_map=settings.CHART_COLORS,
                 labels={"n": "messages", "day": ""}, title="Scans per day")
    fig.update_xaxes(type="category")
    st.plotly_chart(chart_layout(fig, 330), width="stretch", config={"displayModeBar": False})

c3, c4 = st.columns(2, gap="large")
with c3:
    ind = agent.repo.indicator_counts()
    ind = ind[ind.supports != "safe"].head(8)
    if not ind.empty:
        from core.inspect import catalogue
        cat = catalogue()
        ind["title"] = [cat[i].title if i in cat else i.replace("_", " ") for i in ind.indicator_id]
        fig = px.bar(ind.iloc[::-1], x="n", y="title", orientation="h", color="supports",
                     color_discrete_map=settings.CHART_COLORS, labels={"n": "messages", "title": ""},
                     title="Most frequent warning signs")
        fig.update_yaxes(categoryorder="total ascending")
        st.plotly_chart(chart_layout(fig, 340, legend=False), width="stretch", config={"displayModeBar": False})
with c4:
    ch = df.groupby(["channel", "verdict"]).size().reset_index(name="n")
    fig = px.bar(ch, x="channel", y="n", color="verdict", color_discrete_map=settings.CHART_COLORS,
                 barmode="stack", labels={"n": "messages", "channel": ""}, title="Email vs SMS")
    st.plotly_chart(chart_layout(fig, 340), width="stretch", config={"displayModeBar": False})

st.markdown("#### Recent cases")
recent = df.head(8)[["id", "scanned_at", "sender", "message", "verdict", "risk_score"]].copy()
recent["verdict"] = recent.verdict.map(widgets.verdict_label)
recent["message"] = recent.message.str.replace("\n", " ").str.slice(0, 90)
st.dataframe(recent, hide_index=True, width="stretch",
             column_config={"id": "Case", "scanned_at": st.column_config.DatetimeColumn("Scanned", format="DD MMM, HH:mm"),
                            "sender": "Sender", "verdict": "Verdict",
                            "message": st.column_config.TextColumn("Message", width="medium"),
                            "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d", width="small")})
