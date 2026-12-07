"""ScamSense - Streamlit entry point.

Start the app with:   streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

import settings
from interface import session, style

st.set_page_config(page_title=f"{settings.APP_NAME} - spam & phishing detection agent",
                   page_icon=str(settings.FAVICON_FILE), layout="wide")
style.inject()
st.logo(str(settings.LOGO_FILE), size="large")

session.agent()  # load (or train) the model once, before the first scan

navigation = st.navigation(
    [
        st.Page("views/scan.py", title="Scan", icon=":material/shield_lock:", default=True),
        st.Page("views/overview.py", title="Overview", icon=":material/insights:"),
        st.Page("views/case_log.py", title="Case Log", icon=":material/inventory_2:"),
        st.Page("views/insights.py", title="Model Insights", icon=":material/query_stats:"),
        st.Page("views/watchlist.py", title="Watchlist", icon=":material/rule:"),
        st.Page("views/about.py", title="About", icon=":material/menu_book:"),
    ],
    position="top",
)
navigation.run()
