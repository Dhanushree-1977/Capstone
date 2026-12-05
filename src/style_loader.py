"""
Shared CSS Stylesheet Loader for CARBONWISE Views & Reports.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def load_css_text(relative_path: str) -> str:
    """Reads a CSS file relative to the repository root."""
    css_path = BASE_DIR / relative_path
    if not css_path.exists():
        return ""
    return css_path.read_text(encoding="utf-8")


def inject_css_file(relative_path: str) -> None:
    """Injects an external .css file into the current Streamlit page."""
    import streamlit as st

    css = load_css_text(relative_path)
    if css:
        st.markdown(f"<style>\n{css}\n</style>", unsafe_allow_html=True)
