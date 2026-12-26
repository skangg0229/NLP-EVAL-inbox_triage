"""Streamlit entry point.

Run with:
    uv run streamlit run src/inbox_triage/ui/app.py
"""

import streamlit as st

from inbox_triage.ui import dashboard, labeling

st.set_page_config(page_title="Inbox Triage", page_icon="📥", layout="wide")
navigation = st.navigation(
    [
        st.Page(dashboard.page, title="Dashboard", icon="📥", url_path="dashboard", default=True),
        st.Page(labeling.page, title="Labeling", icon="🏷️", url_path="labeling"),
    ]
)
navigation.run()
