"""Theme CSS (Light Scientific Forest Green / Dark Eye-Care) and sticky panel styles."""

from __future__ import annotations

import streamlit as st

LIGHT_VARS = """
:root {
    --ppv-bg: #F6F8F6;
    --ppv-bg-secondary: #EBF1EC;
    --ppv-surface: #FFFFFF;
    --ppv-border: #D4E0D6;
    --ppv-text: #1B261E;
    --ppv-text-muted: #546658;
    --ppv-primary: #2E7D32;
    --ppv-primary-hover: #246628;
    --ppv-accent-soft: #E3F0E4;
}
"""

DARK_VARS = """
:root {
    --ppv-bg: #111613;
    --ppv-bg-secondary: #1A221D;
    --ppv-surface: #1F2923;
    --ppv-border: #2F3F35;
    --ppv-text: #E6EFE8;
    --ppv-text-muted: #9EB3A4;
    --ppv-primary: #4CAF50;
    --ppv-primary-hover: #3E9642;
    --ppv-accent-soft: #223526;
}
"""


def inject_theme_css(dark_mode: bool = False) -> None:
    """Inject clean scientific light/dark CSS and sticky right-panel behavior."""
    theme_vars = DARK_VARS if dark_mode else LIGHT_VARS

    dark_overrides = ""
    if dark_mode:
        dark_overrides = """
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        .stApp {
            background-color: var(--ppv-bg) !important;
            color: var(--ppv-text) !important;
        }
        [data-testid="stHeader"] {
            background-color: rgba(17, 22, 19, 0.88) !important;
            border-bottom: 1px solid var(--ppv-border);
        }
        [data-testid="stSidebar"] {
            background-color: var(--ppv-bg-secondary) !important;
            border-right: 1px solid var(--ppv-border);
        }
        [data-testid="stSidebar"] *,
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3,
        [data-testid="stMain"] h4,
        [data-testid="stMain"] p,
        [data-testid="stMain"] label,
        [data-testid="stMain"] span,
        [data-testid="stMetricValue"],
        [data-testid="stMetricLabel"] {
            color: var(--ppv-text) !important;
        }
        [data-testid="stCaptionContainer"] p {
            color: var(--ppv-text-muted) !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stForm"],
        [data-testid="stExpander"] {
            background-color: var(--ppv-surface) !important;
            border-color: var(--ppv-border) !important;
        }
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        input, textarea {
            background-color: var(--ppv-bg-secondary) !important;
            color: var(--ppv-text) !important;
            border-color: var(--ppv-border) !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: var(--ppv-bg-secondary) !important;
            border-color: var(--ppv-border) !important;
        }
        button[kind="secondary"] {
            background-color: var(--ppv-bg-secondary) !important;
            color: var(--ppv-text) !important;
            border-color: var(--ppv-border) !important;
        }
        [data-testid="stDialog"] [role="dialog"] {
            background-color: var(--ppv-surface) !important;
            color: var(--ppv-text) !important;
        }
        [data-testid="stTooltipIcon"] svg {
            color: var(--ppv-text-muted) !important;
            stroke: var(--ppv-text-muted) !important;
        }
        """

    css = f"""
    <style>
    {theme_vars}

    /* Typography & subtle scientific card polish */
    .stApp {{
        background-color: var(--ppv-bg);
        color: var(--ppv-text);
    }}
    [data-testid="stSidebar"] {{
        background-color: var(--ppv-bg-secondary);
        border-right: 1px solid var(--ppv-border);
    }}
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stForm"] {{
        border-radius: 10px !important;
        border-color: var(--ppv-border) !important;
        background-color: var(--ppv-surface);
    }}

    /* Primary action buttons in Forest Green */
    button[kind="primary"],
    [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"],
    [data-testid="stFormSubmitButton"] button {{
        background-color: var(--ppv-primary) !important;
        border-color: var(--ppv-primary) !important;
        color: #FFFFFF !important;
        font-weight: 600;
    }}
    button[kind="primary"]:hover,
    [data-testid="stFormSubmitButton"] button:hover {{
        background-color: var(--ppv-primary-hover) !important;
        border-color: var(--ppv-primary-hover) !important;
    }}

    /* Sticky right-hand control & summary column on wide desktop viewports */
    @media (min-width: 992px) {{
        [data-testid="stColumn"]:has(.ppv-sticky-marker) {{
            position: sticky;
            top: 3.4rem;
            align-self: flex-start;
            max-height: calc(100vh - 4.2rem);
            overflow-y: auto;
            padding-right: 4px;
        }}
    }}

    /* Compact sidebar nav button spacing */
    [data-testid="stSidebar"] .stButton button {{
        justify-content: flex-start;
        text-align: left;
        border-radius: 8px;
        padding: 0.45rem 0.75rem;
    }}

    {dark_overrides}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
