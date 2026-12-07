"""Scan page: paste a message, run the agent, inspect and correct the verdict."""
from __future__ import annotations

import streamlit as st

import settings
from interface import session, widgets
from interface.style import chart_layout  # noqa: F401  (keeps style import order stable)

agent = session.agent()
widgets.page_header("Scan a message",
                    "Paste an email or SMS. ScamSense inspects the text, links and sender, combines a "
                    "machine-learning model with explicit warning-sign rules, and explains its verdict.")

EXAMPLE_LABELS = ["(choose an example)"] + [e[0] for e in session.EXAMPLES]


def _load_example() -> None:
    choice = st.session_state.get("example_choice")
    for label, sender, text in session.EXAMPLES:
        if label == choice:
            st.session_state["scan_text"] = text
            st.session_state["scan_sender"] = sender


left, right = st.columns([5, 2], gap="large")
with right:
    st.selectbox("Try an example", EXAMPLE_LABELS, key="example_choice", on_change=_load_example)
    st.caption("Examples fill in the form. You can edit them before scanning.")
    st.markdown("<span class='ps-chip'>Tip</span> Include the sender and any links: they carry a lot of "
                "the evidence.", unsafe_allow_html=True)

with left:
    with st.form("scan_form", border=True):
        c1, c2 = st.columns([2, 3])
        channel = c1.segmented_control("Channel", ["Auto", "Email", "SMS"], default="Auto", key="scan_channel")
        c2.text_input("Sender (email address, SMS header or phone number)", key="scan_sender",
                      placeholder="e.g. alerts@hdfcbank.com, VM-HDFCBK or +91 98xxxxxxxx")
        st.text_area("Message", key="scan_text", height=170,
                     placeholder="Paste the message here. For emails you can include the 'Subject:' line.")
        submitted = st.form_submit_button("Scan message", type="primary", icon=":material/radar:")

if submitted:
    text = st.session_state.get("scan_text", "").strip()
    if not text:
        st.warning("Paste a message first.")
    else:
        with st.spinner("Inspecting the message…"):
            ch = {"Email": "email", "SMS": "sms"}.get(channel or "Auto", "auto")
            st.session_state["report"] = agent.scan(text, st.session_state.get("scan_sender", ""), ch)

report = st.session_state.get("report")
if report is None:
    st.divider()
    st.markdown("<div class='ps-cycle'><div>Observe</div><b>→</b><div>Inspect</div><b>→</b><div>Recall</div>"
                "<b>→</b><div>Predict</div><b>→</b><div>Fuse</div><b>→</b><div>Decide</div><b>→</b>"
                "<div>Advise</div><b>→</b><div>Reflect</div><b>→</b><div>Record</div></div>",
                unsafe_allow_html=True)
    st.caption("Every scan runs the full nine-step agent cycle. Results and the reasoning trace appear here.")
    st.stop()

st.divider()
top_l, top_r = st.columns([3, 2], gap="large")
with top_l:
    widgets.verdict_banner(report)
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Confidence ({report.confidence_band})", f"{report.confidence:.0%}")
    m2.metric("Warning signs", sum(h.supports != "safe" for h in report.hits))
    m3.metric("Links found", len(report.observation.links))
with top_r:
    st.plotly_chart(widgets.risk_gauge(report.risk_score), width="stretch", config={"displayModeBar": False})

st.markdown("#### Message with highlighted evidence")
st.markdown(widgets.highlighted_message(report), unsafe_allow_html=True)

why, todo, details, trace = st.tabs(["Why this verdict", "What to do", "Links & sender", "Agent trace"])
with why:
    for r in report.reasons:
        st.markdown(f"- {r}")
    st.plotly_chart(widgets.probability_bars(report.model_probs, report.posterior), width="stretch",
                    config={"displayModeBar": False})
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.markdown("##### Indicators")
        widgets.indicator_cards(report.hits)
    with c2:
        fig = widgets.word_impact_chart(report.influential_words, max(report.model_probs, key=report.model_probs.get))
        if fig:
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        else:
            st.caption("No single word had a noticeable influence on the model.")
with todo:
    st.markdown(f"**{report.headline}**")
    for a in report.actions:
        st.markdown(f"- {a}")
    if report.tips:
        st.markdown("##### Specific to this message")
        for t in report.tips:
            st.markdown(f"- {t}")
with details:
    obs = report.observation
    st.markdown(f"**Channel:** {obs.channel.upper()} &nbsp; **Sender:** {obs.sender or 'not given'} "
                f"({obs.sender_kind.replace('_', ' ')})")
    if obs.subject:
        st.markdown(f"**Subject:** {obs.subject}")
    if obs.links:
        st.dataframe(
            [{"Link": l.raw, "Domain": l.domain, "HTTPS": l.https, "Official": l.is_official,
              "Imitates": l.imitates or "", "Shortener": l.is_shortener, "IP address": l.is_ip} for l in obs.links],
            hide_index=True, width="stretch")
    else:
        st.caption("No links found.")
    if obs.phones:
        st.markdown("**Phone numbers:** " + ", ".join(obs.phones))
    if obs.amounts:
        st.markdown("**Money amounts:** " + ", ".join(obs.amounts))
    st.markdown("**Text given to the model** (links, numbers and amounts replaced by tokens):")
    st.code(obs.model_text, language=None, wrap_lines=True)
with trace:
    widgets.trace_timeline(report)

# ------------------------------------------------------------------ feedback
st.divider()
st.markdown("#### Help ScamSense learn")
if report.ask_feedback:
    st.info(report.feedback_prompt, icon=":material/forum:")
if report.scan_id:
    fb1, fb2 = st.columns([3, 2], gap="large")
    with fb1:
        options = list(settings.LABELS)
        default = report.verdict if report.verdict in options else report.leaning
        with st.form(f"feedback_{report.scan_id}", border=False):
            label = st.radio("What was this message really?", options, index=options.index(default),
                             horizontal=True, key=f"fb_label_{report.scan_id}",
                             format_func=lambda o: {"safe": "Safe", "spam": "Spam", "phishing": "Phishing"}[o])
            note = st.text_input("Note (optional)", key=f"fb_note_{report.scan_id}")
            if st.form_submit_button("Save feedback", icon=":material/check_circle:"):
                agent.feedback(report.scan_id, label, note)
                st.success(f"Thanks. Case #{report.scan_id} is recorded as {label}. "
                           "The same message will be recognised next time.")
    with fb2:
        sender = report.observation.sender
        if sender:
            st.caption(f"Sender: {sender}")
            b1, b2 = st.columns(2)
            if b1.button("Block sender", icon=":material/block:", key="block_sender"):
                agent.repo.add_watch(sender, "blocked", f"from case #{report.scan_id}")
                st.toast(f"{sender} added to the blocked list")
            if b2.button("Trust sender", icon=":material/verified:", key="trust_sender"):
                agent.repo.add_watch(sender, "trusted", f"from case #{report.scan_id}")
                st.toast(f"{sender} added to the trusted list")
