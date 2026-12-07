"""Case Log: searchable history of every scan, with details, feedback status and export."""
from __future__ import annotations

import json

import pandas as pd

import streamlit as st

import settings
from interface import session, widgets

agent = session.agent()
widgets.page_header("Case Log", "Every message the agent has scanned, with its verdict, evidence and your feedback.")

f1, f2, f3, f4 = st.columns([3, 3, 1.4, 1.6])
search = f1.text_input("Search message, sender or subject", key="log_search")
verdicts = f2.multiselect("Verdict", list(settings.VERDICTS), format_func=widgets.verdict_label, key="log_verdicts")
channel = f3.selectbox("Channel", ["All", "email", "sms"], key="log_channel")
reviewed = f4.selectbox("Feedback", ["All", "Given", "Not given"], key="log_reviewed")

df = agent.repo.scans(search=search.strip(), verdicts=verdicts or None,
                      channel=None if channel == "All" else channel,
                      reviewed={"Given": "yes", "Not given": "no"}.get(reviewed))
total = agent.repo.count()
st.caption(f"{len(df)} case{'s' if len(df) != 1 else ''} shown of {total}")

if df.empty:
    st.info("No cases match. Scan a message on the Scan page to start the log.")
    st.stop()

view = df[["id", "scanned_at", "channel", "sender", "message", "verdict", "risk_score", "user_label"]].copy()
view["scanned_at"] = pd.to_datetime(view.scanned_at).dt.strftime("%d %b %H:%M")
view["verdict"] = view.verdict.map(widgets.verdict_label)
view["message"] = view.message.str.replace("\n", " ").str.slice(0, 110)
st.dataframe(view, hide_index=True, width="stretch", height=min(420, 38 + 35 * len(view)),
             column_config={
                 "id": st.column_config.NumberColumn("Case", width="small"), "scanned_at": "Scanned (UTC)",
                 "channel": "Channel", "sender": "Sender",
                 "message": st.column_config.TextColumn("Message", width="medium"), "verdict": "Verdict",
                 "risk_score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"),
                 "user_label": "Your label"})

st.download_button("Export shown cases (CSV)", df.to_csv(index=False).encode("utf-8"),
                   file_name="scamsense_cases.csv", mime="text/csv", icon=":material/download:")

st.divider()
st.markdown("#### Case details")
case_id = st.selectbox("Open case", df.id.tolist(), key="log_case",
                       format_func=lambda i: f"#{i} - " + df.loc[df.id == i, "message"].iloc[0].replace("\n", " ")[:70])
rec = agent.repo.get_scan(int(case_id))
if rec:
    data = json.loads(rec["report_json"])
    color = settings.VERDICTS[rec["verdict"]]["color"]
    st.markdown(f"<span class='ps-chip' style='color:{color};border-color:{color}'>"
                f"{widgets.verdict_label(rec['verdict'])}</span><span class='ps-chip'>risk {rec['risk_score']}/100</span>"
                f"<span class='ps-chip'>{rec['channel']}</span><span class='ps-chip'>{rec['scanned_at'][:16].replace('T', ' ')} UTC</span>"
                + (f"<span class='ps-chip'>your label: {rec['user_label']}</span>" if rec["user_label"] else ""),
                unsafe_allow_html=True)
    d1, d2 = st.columns([3, 2], gap="large")
    with d1:
        st.markdown(f"**Sender:** {rec['sender'] or 'not given'}")
        st.code(rec["message"], language=None, wrap_lines=True)
        st.markdown("**Reasons**")
        for r in data["reasons"]:
            st.markdown(f"- {r}")
    with d2:
        st.markdown("**Agent trace**")
        for i, step in enumerate(data["trace"], 1):
            st.markdown(f"{i}. **{step['step']}**: {step['summary']}")

st.divider()
with st.expander("Delete cases"):
    to_delete = st.multiselect("Select cases to delete", df.id.tolist(), key="log_delete")
    if st.button("Delete selected", disabled=not to_delete, icon=":material/delete:"):
        n = agent.repo.delete_scans([int(i) for i in to_delete])
        st.success(f"Deleted {n} case(s).")
        st.rerun()
    confirm = st.checkbox("I understand this removes every case permanently", key="log_confirm_clear")
    if st.button("Clear entire log", disabled=not confirm, type="primary", icon=":material/delete_forever:"):
        agent.repo.clear_scans()
        st.success("The case log was cleared.")
        st.rerun()
