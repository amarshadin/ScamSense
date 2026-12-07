"""Watchlist: senders and domains the user trusts or blocks."""
from __future__ import annotations

import streamlit as st

from interface import session, widgets

agent = session.agent()
widgets.page_header("Watchlist", "Senders and domains you trust or block. The agent treats them as extra evidence "
                                 "in every future scan.")

with st.form("watch_add", clear_on_submit=True):
    c1, c2, c3 = st.columns([3, 1.4, 3])
    entry = c1.text_input("Sender, phone number, SMS header or domain", placeholder="e.g. +91 98xxxxxxxx or paytm-kyc.top")
    kind = c2.selectbox("List", ["blocked", "trusted"])
    note = c3.text_input("Note (optional)")
    if st.form_submit_button("Add to watchlist", icon=":material/add:"):
        if entry.strip():
            agent.repo.add_watch(entry.strip(), kind, note)
            st.success(f"Added {entry.strip()} to the {kind} list.")
        else:
            st.warning("Enter a sender or domain.")

st.caption("A blocked entry adds strong phishing evidence. A trusted entry adds reassuring evidence, but critical "
           "warning signs (for example a request for your OTP) still prevent a Safe verdict, because trusted "
           "accounts can be hacked.")
wl = agent.repo.watchlist()
if wl.empty:
    st.info("Your watchlist is empty.")
else:
    for kind in ("blocked", "trusted"):
        part = wl[wl.list_type == kind]
        st.markdown(f"#### {kind.title()} ({len(part)})")
        for row in part.itertuples():
            a, b, c = st.columns([4, 4, 1])
            a.markdown(f"`{row.entry}`")
            b.caption(row.note or "")
            if c.button("Remove", key=f"rm_{row.id}"):
                agent.repo.remove_watch(int(row.id))
                st.rerun()
