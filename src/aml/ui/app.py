"""Streamlit entry point: streamlit run src/aml/ui/app.py"""
from pathlib import Path

import streamlit as st

here = Path(__file__).parent
st.set_page_config(page_title="AML case review", page_icon="🔎", layout="wide")
pg = st.navigation([st.Page(str(here / "analyst.py"), title="Alert queue and case review", icon="🔎", default=True),
                    st.Page(str(here / "labelling.py"), title="Rubric labelling", icon="📝")])
pg.run()
