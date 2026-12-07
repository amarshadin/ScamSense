"""About: what ScamSense is, how the agent works and its limits."""
from __future__ import annotations

import streamlit as st

import settings
from interface import session, widgets

widgets.page_header("About ScamSense", settings.APP_TAGLINE)
m = session.metrics()

st.markdown("""
ScamSense is an **intelligent agent** that helps people decide whether an email or SMS is safe, unsolicited
spam, or a phishing / fraud attempt. Instead of a bare yes/no, it shows the evidence it found, explains how
it weighed that evidence, tells you what to do, and learns from your corrections.
""")

st.markdown("#### The agent cycle")
st.markdown("<div class='ps-cycle'><div>1 Observe</div><b>→</b><div>2 Inspect</div><b>→</b><div>3 Recall</div>"
            "<b>→</b><div>4 Predict</div><b>→</b><div>5 Fuse</div><b>→</b><div>6 Decide</div><b>→</b>"
            "<div>7 Advise</div><b>→</b><div>8 Reflect</div><b>→</b><div>9 Record</div></div>",
            unsafe_allow_html=True)
st.markdown("""
| Step | What happens |
|---|---|
| **Observe** | Separates subject, sender and body; extracts links, phone numbers and amounts; normalises the text. |
| **Inspect** | Runs a catalogue of warning-sign rules (OTP requests, threats, advance fees, lookalike links, sender mismatch …). |
| **Recall** | Checks memory: your earlier corrections, the sender's history and your trusted / blocked watchlist. |
| **Predict** | A calibrated linear SVM over word and character n-grams gives safe / spam / phishing probabilities. |
| **Fuse** | Adds the log-weights of the indicators to the model's log-probabilities (evidence fusion). |
| **Decide** | Picks the action with the lowest expected cost; a missed phishing message costs far more than a false alarm. |
| **Advise** | Gives verdict-specific and evidence-specific advice, including where to report fraud in India. |
| **Reflect** | Rates its own confidence, checks if model and rules agree, and asks for feedback when unsure. |
| **Record** | Saves the case, the evidence and the full trace to a local SQLite database. |
""")

c1, c2 = st.columns(2, gap="large")
with c1:
    st.markdown("#### PEAS description")
    st.markdown("""
- **Performance:** phishing detection rate, false-alarm rate, decision cost, explanation quality
- **Environment:** emails and SMS pasted by the user, the user's feedback and watchlist
- **Actuators:** verdict, risk score, highlighted evidence, advice, feedback requests, case records
- **Sensors:** message text, subject, sender, links, phone numbers and money amounts
""")
with c2:
    st.markdown("#### Technology")
    st.markdown("""
Python · scikit-learn · Streamlit · Plotly · SQLite · pandas · TOML knowledge base.
Runs fully offline: no message ever leaves the computer.
""")
    if m:
        st.markdown(f"Model: **{m['selected_model']}**, trained on {m['corpus']['messages']} messages "
                    f"({m['features']:,} features).")

st.markdown("#### Limitations")
st.markdown("""
- The training corpus is **synthetic** (written for this project from common real-world patterns). Accuracy on
  real inboxes will be lower, especially for new scam styles.
- The agent reads text only. It does not open links, check email authentication headers (SPF/DKIM) or scan
  attachments.
- Rules and the list of official domains reflect Indian banks and services and need maintenance.
- Guidance is general awareness advice, not a guarantee. When in doubt, contact the organisation through its
  official app or website.
""")
st.caption("Report fraud in India: Sanchar Saathi (Chakshu) for suspicious messages · 1930 or cybercrime.gov.in "
           "for financial cyber fraud.")
