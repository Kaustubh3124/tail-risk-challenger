"""streamlit run app.py

The page is docs/index.html, which `tailrisk report` builds from the saved results. Streamlit only
serves it, full screen, so this file needs nothing but streamlit.
"""
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent

st.set_page_config(page_title="Prove the bank’s model wrong", page_icon=str(ROOT / "web" / "icon.png"), layout="wide")
st.html("""<style>
[data-testid=stHeader] {display: none}
[data-testid=stIFrame] {position: fixed; inset: 0; z-index: 1; width: 100vw; height: 100vh; height: 100dvh; border: 0}
</style>""")
st.iframe(ROOT / "docs" / "index.html", height=800)
