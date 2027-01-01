"""Streamlit web application: Fair Price Checker.

Editorial architectural real-estate valuation studio for Bengaluru homes,
with seamless Light and Dark themes, powered by the trained scikit-learn
Pipeline saved by train.py / fair_price_checker.ipynb.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "fair_price_model.joblib"
METADATA_PATH = PROJECT_DIR / "models" / "model_metadata.json"

THEMES = {
    "light": {
        "name": "light",
        "canvas": "#F5EFE6",
        "glow_a": "rgba(194, 81, 45, 0.055)",
        "glow_b": "rgba(28, 93, 71, 0.065)",
        "surface": "#FFFDF8",
        "surface_input": "#FBF8F1",
        "surface_soft": "#EFE7DA",
        "ink": "#16211D",
        "ink_muted": "#5C635D",
        "line": "#DBD0C0",
        "line_soft": "#EAE2D5",
        "terracotta": "#C2512D",
        "terracotta_soft": "#FBE9E2",
        "terracotta_ink": "#8E351A",
        "forest": "#1C5D47",
        "forest_end": "#2B7E62",
        "forest_soft": "#E3F0EB",
        "brass": "#9C7A3C",
        "brass_soft": "#F5EFE0",
        "brass_ink": "#6B501E",
        "bar_muted": "#9CA69F",
        "bp_bg": "#16211D",
        "bp_ink": "#FFFDF8",
        "bp_muted": "rgba(245, 239, 230, 0.62)",
        "bp_line": "rgba(245, 239, 230, 0.22)",
        "bp_border": "#16211D",
        "bp_good": "#8CE0BE",
        "bp_warn": "#F5C36A",
        "shadow": "rgba(22, 33, 29, 0.055)",
        "grid_line": "#E6DCCD",
        "btn_hover_bg": "#16211D",
        "btn_hover_ink": "#FFFDF8",
        "band_fill": "#F5EFE0",
    },
    "dark": {
        "name": "dark",
        "canvas": "#0E1513",
        "glow_a": "rgba(224, 109, 70, 0.09)",
        "glow_b": "rgba(76, 176, 140, 0.08)",
        "surface": "#16201C",
        "surface_input": "#111A17",
        "surface_soft": "#22302A",
        "ink": "#F3EDE3",
        "ink_muted": "#A3AEA7",
        "line": "#2B3D35",
        "line_soft": "#22312B",
        "terracotta": "#E06D46",
        "terracotta_soft": "rgba(224, 109, 70, 0.16)",
        "terracotta_ink": "#FFAB8E",
        "forest": "#4CB08C",
        "forest_end": "#66C7A3",
        "forest_soft": "rgba(76, 176, 140, 0.16)",
        "brass": "#D4AE5E",
        "brass_soft": "rgba(212, 174, 94, 0.15)",
        "brass_ink": "#F0D18A",
        "bar_muted": "#4C5C55",
        "bp_bg": "#0A100E",
        "bp_ink": "#F3EDE3",
        "bp_muted": "rgba(243, 237, 227, 0.58)",
        "bp_line": "rgba(212, 174, 94, 0.25)",
        "bp_border": "#2B3D35",
        "bp_good": "#74D6B0",
        "bp_warn": "#F2C46D",
        "shadow": "rgba(0, 0, 0, 0.32)",
        "grid_line": "#24342E",
        "btn_hover_bg": "#E06D46",
        "btn_hover_ink": "#0E1513",
        "band_fill": "#22302A",
    },
}


def build_theme_css(t: dict[str, str]) -> str:
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,700;0,9..144,800;1,9..144,500&family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {{
    --canvas: {t['canvas']};
    --surface: {t['surface']};
    --surface-soft: {t['surface_soft']};
    --ink: {t['ink']};
    --ink-muted: {t['ink_muted']};
    --line: {t['line']};
    --terracotta: {t['terracotta']};
    --terracotta-soft: {t['terracotta_soft']};
    --forest: {t['forest']};
    --forest-soft: {t['forest_soft']};
    --brass: {t['brass']};
    --brass-soft: {t['brass_soft']};
}}

.stApp {{
    background-color: {t['canvas']} !important;
    background-image:
        radial-gradient(circle at 12% 8%, {t['glow_a']}, transparent 36%),
        radial-gradient(circle at 88% 12%, {t['glow_b']}, transparent 34%);
    color: {t['ink']} !important;
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

#MainMenu, footer {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent !important; }}

.block-container {{
    padding-top: 0.9rem !important;
    padding-bottom: 3rem !important;
    max-width: 1220px !important;
}}

/* Global text readability across themes */
.stApp p, .stApp li, .stApp label, .stApp span,
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stWidgetLabel"] label {{
    color: {t['ink']} !important;
}}
.stApp [data-testid="stCaptionContainer"] p {{
    color: {t['ink_muted']} !important;
}}

/* Toggle styling */
div[data-testid="stToggle"] label p {{
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.76rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    color: {t['ink']} !important;
}}

/* Top utility bar */
.topbar-tag {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {t['ink_muted']};
    padding-top: 0.42rem;
}}
.masthead-dot {{
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: {t['terracotta']};
    margin-right: 0.45rem;
    vertical-align: middle;
}}

/* Masthead */
.masthead {{
    border-top: 2px solid {t['ink']};
    border-bottom: 1px solid {t['line']};
    padding: 1.05rem 0 1.2rem 0;
    margin-top: 0.25rem;
    margin-bottom: 1.3rem;
}}
.masthead-meta {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {t['ink_muted']};
    margin-bottom: 0.55rem;
}}
.masthead-row {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 1rem;
}}
.masthead-title {{
    font-family: 'Fraunces', Georgia, serif !important;
    font-size: clamp(2.15rem, 4.2vw, 3.25rem);
    font-weight: 800;
    letter-spacing: -0.025em;
    line-height: 0.98;
    color: {t['ink']} !important;
    margin: 0;
}}
.masthead-title em {{
    color: {t['terracotta']};
    font-style: italic;
    font-weight: 500;
}}
.masthead-sub {{
    font-size: 0.95rem;
    color: {t['ink_muted']} !important;
    max-width: 410px;
    line-height: 1.48;
    margin: 0;
    text-align: right;
}}
.disclaimer-strip {{
    margin-top: 0.9rem;
    background: {t['surface']};
    border: 1px solid {t['line']};
    border-left: 3.5px solid {t['brass']};
    border-radius: 6px;
    padding: 0.55rem 0.9rem;
    font-size: 0.81rem;
    color: {t['ink_muted']};
    line-height: 1.42;
}}
.disclaimer-strip strong {{ color: {t['ink']}; }}
.disclaimer-strip code {{
    background: {t['surface_soft']};
    color: {t['ink']};
    padding: 0.08rem 0.32rem;
    border-radius: 4px;
    font-size: 0.78rem;
}}

/* Section eyebrow */
.eyebrow {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: {t['ink_muted']};
    margin: 0 0 0.45rem 0;
}}

/* Buttons styled like architectural index chips */
div.stButton > button {{
    background: {t['surface']} !important;
    color: {t['ink']} !important;
    border: 1px solid {t['line']} !important;
    border-radius: 999px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.82rem !important;
    font-weight: 600 !important;
    padding: 0.5rem 0.95rem !important;
    transition: all 0.18s ease !important;
    box-shadow: none !important;
}}
div.stButton > button p {{
    color: {t['ink']} !important;
}}
div.stButton > button:hover {{
    border-color: {t['btn_hover_bg']} !important;
    background: {t['btn_hover_bg']} !important;
    color: {t['btn_hover_ink']} !important;
    transform: translateY(-1px);
}}
div.stButton > button:hover p {{
    color: {t['btn_hover_ink']} !important;
}}

/* Bordered studio card */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: {t['surface']} !important;
    border: 1px solid {t['line']} !important;
    border-radius: 16px !important;
    box-shadow: 0 10px 30px {t['shadow']} !important;
}}

/* Inputs & dropdowns */
div[data-baseweb="select"] > div,
div[data-testid="stNumberInput"] input,
div[data-testid="stNumberInput"] > div {{
    background: {t['surface_input']} !important;
    color: {t['ink']} !important;
    border-color: {t['line']} !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
}}
div[data-baseweb="select"] span,
div[data-baseweb="select"] input,
div[data-baseweb="select"] svg {{
    color: {t['ink']} !important;
    fill: {t['ink']} !important;
}}
div[data-testid="stNumberInput"] button {{
    background: {t['surface_soft']} !important;
    color: {t['ink']} !important;
    border-color: {t['line']} !important;
}}
div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] li,
ul[role="listbox"],
li[role="option"] {{
    background: {t['surface']} !important;
    color: {t['ink']} !important;
}}
li[role="option"]:hover {{
    background: {t['surface_soft']} !important;
}}

/* Certificate card */
.certificate {{
    background: {t['surface']};
    border: 1px solid {t['line']};
    border-radius: 18px;
    padding: 1.55rem 1.75rem 1.45rem 1.75rem;
    box-shadow: 0 14px 34px {t['shadow']};
    margin-bottom: 1rem;
}}
.certificate-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 1rem;
    flex-wrap: wrap;
    padding-bottom: 1.05rem;
    border-bottom: 1px dashed {t['line']};
}}
.cert-kicker {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: {t['ink_muted']};
    margin-bottom: 0.3rem;
}}
.cert-hero-price {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: clamp(2.35rem, 4.5vw, 3.25rem);
    font-weight: 800;
    color: {t['ink']};
    line-height: 1.0;
    letter-spacing: -0.02em;
    margin: 0;
}}
.cert-hero-unit {{
    font-size: 1.4rem;
    font-weight: 500;
    color: {t['ink_muted']};
}}
.cert-hero-sub {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: {t['ink_muted']};
    margin-top: 0.35rem;
}}

/* Stamp badges */
.stamp {{
    display: inline-flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    min-width: 124px;
    padding: 0.62rem 0.95rem;
    border-radius: 12px;
    border: 2px solid;
    transform: rotate(-2deg);
    text-align: center;
    font-family: 'JetBrains Mono', monospace;
}}
.stamp-low {{
    background: {t['forest_soft']};
    border-color: {t['forest']};
    color: {t['forest']};
}}
.stamp-fair {{
    background: {t['brass_soft']};
    border-color: {t['brass']};
    color: {t['brass_ink']};
}}
.stamp-high {{
    background: {t['terracotta_soft']};
    border-color: {t['terracotta']};
    color: {t['terracotta_ink']};
}}
.stamp-main {{
    font-size: 0.98rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    line-height: 1.1;
}}
.stamp-sub {{
    font-size: 0.7rem;
    font-weight: 600;
    margin-top: 0.2rem;
    opacity: 0.92;
}}

.cert-verdict-line {{
    margin: 1rem 0 0.85rem 0;
    font-size: 0.94rem;
    line-height: 1.5;
    color: {t['ink']};
}}
.cert-stats {{
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 0.95rem;
    padding-top: 0.95rem;
    border-top: 1px solid {t['line_soft']};
}}
.cert-stat-label {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: {t['ink_muted']};
    margin-bottom: 0.2rem;
}}
.cert-stat-val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.08rem;
    font-weight: 700;
    color: {t['ink']};
}}
.cert-stat-note {{
    font-size: 0.75rem;
    color: {t['ink_muted']};
    margin-top: 0.1rem;
}}

/* Blueprint Property Ticket */
.blueprint-card {{
    background: {t['bp_bg']};
    color: {t['bp_ink']};
    border: 1px solid {t['bp_border']};
    border-radius: 14px;
    padding: 1rem 1.15rem;
    margin-top: 0.9rem;
    font-family: 'JetBrains Mono', monospace;
}}
.bp-row {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    gap: 0.5rem;
}}
.bp-loc {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.18rem;
    font-weight: 700;
    color: {t['bp_ink']};
    margin-bottom: 0.55rem;
}}
.bp-crore {{
    font-size: 0.72rem;
    color: {t['bp_muted']};
}}
.bp-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.45rem;
    padding-top: 0.6rem;
    border-top: 1px dashed {t['bp_line']};
    font-size: 0.74rem;
}}
.bp-k {{ color: {t['bp_muted']}; font-size: 0.64rem; letter-spacing: 0.08em; }}
.bp-v {{ color: {t['bp_ink']}; font-weight: 600; font-size: 0.85rem; margin-top: 0.12rem; }}
.bp-warn {{ color: {t['bp_warn']}; }}
.bp-good {{ color: {t['bp_good']}; }}

/* Tabs */
div[data-baseweb="tab-list"] {{
    gap: 1.4rem !important;
    border-bottom: 1px solid {t['line']} !important;
    margin-bottom: 0.9rem !important;
}}
button[data-baseweb="tab"] {{
    background: transparent !important;
    color: {t['ink_muted']} !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    padding: 0.55rem 0.15rem !important;
    border: none !important;
}}
button[data-baseweb="tab"] p {{ color: {t['ink_muted']} !important; }}
button[data-baseweb="tab"][aria-selected="true"] {{
    color: {t['ink']} !important;
    border-bottom: 2.5px solid {t['terracotta']} !important;
}}
button[data-baseweb="tab"][aria-selected="true"] p {{ color: {t['ink']} !important; }}

/* Comparison bars */
.cmp-wrap {{
    background: {t['surface']};
    border: 1px solid {t['line']};
    border-radius: 16px;
    padding: 1.25rem 1.4rem;
    box-shadow: 0 8px 24px {t['shadow']};
}}
.cmp-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.75rem;
}}
.cmp-title {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.18rem;
    font-weight: 700;
    color: {t['ink']};
}}
.cmp-legend {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: {t['terracotta']};
    font-weight: 700;
}}
.cmp-row {{
    display: grid;
    grid-template-columns: 148px 1fr 82px;
    align-items: center;
    gap: 0.8rem;
    margin: 0.62rem 0;
}}
.cmp-label {{
    font-size: 0.86rem;
    font-weight: 600;
    color: {t['ink']};
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.cmp-track {{
    position: relative;
    height: 18px;
    background: {t['surface_soft']};
    border-radius: 999px;
    overflow: visible;
}}
.cmp-fill {{
    height: 100%;
    border-radius: 999px;
    background: {t['bar_muted']};
    transition: width 0.35s ease;
}}
.cmp-fill-active {{
    background: linear-gradient(90deg, {t['forest']} 0%, {t['forest_end']} 100%);
}}
.cmp-pin {{
    position: absolute;
    top: -4px;
    bottom: -4px;
    width: 2.5px;
    background: {t['terracotta']};
    border-radius: 2px;
}}
.cmp-val {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    font-weight: 700;
    color: {t['ink']};
    text-align: right;
}}
.cmp-foot {{
    font-size: 0.78rem;
    color: {t['ink_muted']};
    margin-top: 0.75rem;
}}

/* Negotiation cards */
.neg-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
}}
.neg-card {{
    background: {t['surface']};
    border: 1px solid {t['line']};
    border-radius: 14px;
    padding: 0.95rem 1rem;
    box-shadow: 0 6px 18px {t['shadow']};
}}
.neg-card-best {{
    background: {t['forest_soft']};
    border-color: {t['forest']};
}}
.neg-pct {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: {t['terracotta']};
    text-transform: uppercase;
}}
.neg-price {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.48rem;
    font-weight: 700;
    color: {t['ink']};
    margin: 0.25rem 0 0.1rem 0;
}}
.neg-meta {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.75rem;
    color: {t['ink_muted']};
}}

/* Model metric tiles */
.metric-row {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
}}
.metric-tile {{
    background: {t['surface']};
    border: 1px solid {t['line']};
    border-radius: 12px;
    padding: 0.9rem 1rem;
}}
.metric-k {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: {t['ink_muted']};
}}
.metric-v {{
    font-family: 'Fraunces', Georgia, serif;
    font-size: 1.55rem;
    font-weight: 700;
    color: {t['ink']};
    margin-top: 0.2rem;
}}
.metric-s {{
    font-size: 0.76rem;
    color: {t['ink_muted']};
    margin-top: 0.1rem;
}}

/* Markdown code chips inside app */
.stApp code {{
    background: {t['surface_soft']} !important;
    color: {t['ink']} !important;
    border-radius: 4px !important;
}}

@media (max-width: 760px) {{
    .masthead-sub {{ text-align: left; }}
    .cert-stats, .neg-grid, .metric-row {{ grid-template-columns: 1fr 1fr; }}
    .cmp-row {{ grid-template-columns: 112px 1fr 68px; }}
}}
</style>
"""


def render_html(markup: str) -> None:
    compact = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def format_crore_text(value_lakhs: float) -> str:
    if value_lakhs >= 100:
        return f"₹{value_lakhs / 100:,.2f} Crore"
    return f"₹{value_lakhs * 100_000:,.0f}"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


def predict_single(model, location: str, total_sqft: float, bhk: float, bath: float) -> float:
    df = pd.DataFrame(
        [{"location": location, "total_sqft": float(total_sqft), "bhk": float(bhk), "bath": float(bath)}]
    )
    return float(model.predict(df)[0])


def apply_preset(location: str, total_sqft: int, bhk: int, bath: int, asking_price: float) -> None:
    st.session_state["input_location"] = location
    st.session_state["input_sqft"] = int(total_sqft)
    st.session_state["input_bhk"] = int(bhk)
    st.session_state["input_bath"] = int(bath)
    st.session_state["input_asking"] = float(asking_price)


def build_svg_gauge(
    predicted: float,
    asking: float,
    low_bound: float,
    high_bound: float,
    theme: dict[str, str] | None = None,
) -> str:
    t = theme or THEMES["light"]
    span_base = max(high_bound - low_bound, 25.0)
    axis_min = max(0.0, min(low_bound, asking, predicted) - span_base * 0.45)
    axis_max = max(high_bound, asking, predicted) + span_base * 0.45
    total = max(axis_max - axis_min, 1.0)

    def x_pct(val: float) -> float:
        return max(3.0, min(97.0, ((val - axis_min) / total) * 100.0))

    W = 680.0
    p_low = x_pct(low_bound) * W / 100.0
    p_high = x_pct(high_bound) * W / 100.0
    p_pred = x_pct(predicted) * W / 100.0
    p_ask = x_pct(asking) * W / 100.0

    ask_lx = max(72.0, min(W - 72.0, p_ask))
    pred_lx = max(68.0, min(W - 68.0, p_pred))

    low_zone_fill = "#E3F0EB" if t["name"] == "light" else "#1A3A2F"
    high_zone_fill = "#FBE9E2" if t["name"] == "light" else "#40241B"
    fair_zone_fill = "#F5EFE0" if t["name"] == "light" else "#332B19"

    return (
        f'<svg viewBox="0 0 680 128" width="100%" xmlns="http://www.w3.org/2000/svg" '
        'style="display:block; margin-top:0.2rem;">'
        '<defs>'
        '<pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<line x1="0" y1="0" x2="0" y2="8" stroke="{t["brass"]}" stroke-width="1.2" stroke-opacity="0.32"/>'
        '</pattern>'
        '</defs>'
        f'<rect x="16" y="48" width="{max(0.0, p_low - 16):.1f}" height="24" rx="12" fill="{low_zone_fill}"/>'
        f'<rect x="{p_high:.1f}" y="48" width="{max(0.0, 664 - p_high):.1f}" height="24" rx="12" fill="{high_zone_fill}"/>'
        f'<rect x="{p_low:.1f}" y="48" width="{max(2.0, p_high - p_low):.1f}" height="24" fill="{fair_zone_fill}"/>'
        f'<rect x="{p_low:.1f}" y="48" width="{max(2.0, p_high - p_low):.1f}" height="24" fill="url(#hatch)" stroke="{t["brass"]}" stroke-width="1.4"/>'
        f'<text x="{(p_low + p_high) / 2:.1f}" y="64" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" font-weight="700" fill="{t["brass_ink"]}" letter-spacing="1">FAIR RANGE</text>'
        f'<line x1="{p_ask:.1f}" y1="31" x2="{p_ask:.1f}" y2="76" stroke="{t["terracotta"]}" stroke-width="2" stroke-dasharray="3,2"/>'
        f'<polygon points="{p_ask:.1f},44 {p_ask - 6:.1f},32 {p_ask + 6:.1f},32" fill="{t["terracotta"]}"/>'
        f'<text x="{ask_lx:.1f}" y="22" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="11.5" font-weight="700" fill="{t["terracotta"]}">ASKING ₹{asking:,.1f}L</text>'
        f'<line x1="{p_pred:.1f}" y1="42" x2="{p_pred:.1f}" y2="86" stroke="{t["ink"]}" stroke-width="3" stroke-linecap="round"/>'
        f'<circle cx="{p_pred:.1f}" cy="60" r="6" fill="{t["ink"]}" stroke="{t["surface"]}" stroke-width="2"/>'
        f'<text x="{pred_lx:.1f}" y="103" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="10.5" font-weight="700" fill="{t["ink"]}">EST. ₹{predicted:,.1f}L</text>'
        f'<text x="{max(28.0, p_low):.1f}" y="120" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="{t["ink_muted"]}">₹{low_bound:,.0f}L</text>'
        f'<text x="{min(652.0, p_high):.1f}" y="120" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="9.5" fill="{t["ink_muted"]}">₹{high_bound:,.0f}L</text>'
        f'<text x="20" y="92" text-anchor="start" font-family="JetBrains Mono, monospace" font-size="8.8" fill="{t["forest"]}" font-weight="700">LOW</text>'
        f'<text x="660" y="92" text-anchor="end" font-family="JetBrains Mono, monospace" font-size="8.8" fill="{t["terracotta"]}" font-weight="700">HIGH</text>'
        '</svg>'
    )


def build_area_curve_chart(
    model,
    location: str,
    bhk: int,
    bath: int,
    selected_sqft: float,
    selected_pred: float,
    asking_price: float,
    typical_error: float,
    theme: dict[str, str] | None = None,
) -> plt.Figure:
    t = theme or THEMES["light"]
    min_a = max(350, int(bhk * 300))
    max_a = min(10000, max(4000, int(selected_sqft * 1.35)))
    areas = np.linspace(min_a, max_a, 50)

    batch = pd.DataFrame(
        {
            "location": [location] * len(areas),
            "total_sqft": areas,
            "bhk": [float(bhk)] * len(areas),
            "bath": [float(bath)] * len(areas),
        }
    )
    preds = np.maximum(0.0, model.predict(batch))
    low = np.maximum(0.0, preds - typical_error)
    high = preds + typical_error

    fig, ax = plt.subplots(figsize=(8.2, 3.45))
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])

    ax.fill_between(areas, low, high, color=t["band_fill"], alpha=0.85, label=f"Fair band (± ₹{typical_error:,.1f} L)")
    ax.plot(areas, preds, color=t["forest"], linewidth=2.6, label=f"{location} · {bhk} BHK curve")
    ax.scatter([selected_sqft], [selected_pred], color=t["ink"], s=95, zorder=5, edgecolor=t["surface"], linewidth=1.8, label=f"Estimate (₹{selected_pred:,.1f} L)")
    ax.scatter([selected_sqft], [asking_price], color=t["terracotta"], s=110, marker="D", zorder=6, edgecolor=t["surface"], linewidth=1.5, label=f"Asking (₹{asking_price:,.1f} L)")

    ax.set_title(f"How Price Scales With Area in {location}", loc="left", fontsize=12, fontweight="bold", color=t["ink"], pad=12, family="serif")
    ax.set_xlabel("Total Area (sq ft)", fontsize=9, color=t["ink_muted"], labelpad=6)
    ax.set_ylabel("Price (Lakhs ₹)", fontsize=9, color=t["ink_muted"], labelpad=6)
    ax.grid(axis="y", color=t["grid_line"], linewidth=0.9, linestyle="--")
    ax.tick_params(colors=t["ink_muted"], labelsize=8.5)
    leg = ax.legend(frameon=True, facecolor=t["surface"], edgecolor=t["line"], fontsize=8.2, loc="upper left")
    for text in leg.get_texts():
        text.set_color(t["ink"])
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(t["line"])
    plt.tight_layout()
    return fig


def build_location_bars_html(
    model,
    selected_loc: str,
    known_locations: list[str],
    total_sqft: float,
    bhk: int,
    bath: int,
    asking_price: float,
) -> str:
    benchmarks = ["Electronic City", "Yelahanka", "Whitefield", "Koramangala", "Indira Nagar", "Malleshwaram"]
    chosen = [loc for loc in benchmarks if loc in known_locations]
    if selected_loc not in chosen:
        chosen.append(selected_loc)
    chosen = chosen[:7]

    batch = pd.DataFrame(
        {
            "location": chosen,
            "total_sqft": [float(total_sqft)] * len(chosen),
            "bhk": [float(bhk)] * len(chosen),
            "bath": [float(bath)] * len(chosen),
        }
    )
    preds = np.maximum(0.0, model.predict(batch))
    df_cmp = pd.DataFrame({"location": chosen, "pred": preds}).sort_values("pred", ascending=True)
    max_val = max(float(df_cmp["pred"].max()), float(asking_price), 1.0) * 1.08
    pin_pct = max(0.0, min(100.0, (asking_price / max_val) * 100.0))

    rows_html = []
    for _, row in df_cmp.iterrows():
        loc = str(row["location"])
        val = float(row["pred"])
        w_pct = max(2.0, min(100.0, (val / max_val) * 100.0))
        active = "cmp-fill-active" if loc == selected_loc else ""
        safe_loc = html.escape(loc)
        marker_label = f"{safe_loc} ★" if loc == selected_loc else safe_loc
        rows_html.append(
            f'<div class="cmp-row">'
            f'<div class="cmp-label">{marker_label}</div>'
            f'<div class="cmp-track">'
            f'<div class="cmp-fill {active}" style="width:{w_pct:.1f}%"></div>'
            f'<div class="cmp-pin" style="left:{pin_pct:.1f}%" title="Your asking price"></div>'
            f'</div>'
            f'<div class="cmp-val">₹{val:,.1f}L</div>'
            f'</div>'
        )

    return (
        '<div class="cmp-wrap">'
        '<div class="cmp-head">'
        f'<div class="cmp-title">Same {int(total_sqft):,} sq ft · {bhk} BHK Across Bengaluru</div>'
        f'<div class="cmp-legend">▏ VERTICAL LINE = ASKING (₹{asking_price:,.1f}L)</div>'
        '</div>'
        + "".join(rows_html)
        + '<div class="cmp-foot">Highlighted bar marks your selected neighborhood. Change location on the left to watch all comparisons update live.</div>'
        '</div>'
    )


def build_negotiation_html(asking_price: float, high_bound: float, total_sqft: float) -> str:
    scenarios = [
        ("ASKING (0%)", 0.0, False),
        ("−5% COUNTER", 0.05, False),
        ("−10% COUNTER", 0.10, False),
        ("FAIR CAP", None, True),
    ]
    cards = []
    for title, disc, is_cap in scenarios:
        if is_cap:
            price = high_bound
            saved = max(0.0, asking_price - price)
            note = f"Saves ₹{saved:,.1f}L to enter fair zone" if asking_price > high_bound else "Already inside fair zone"
            cls = "neg-card neg-card-best"
        else:
            price = asking_price * (1.0 - disc)
            saved = asking_price - price
            note = f"Saves ₹{saved:,.1f}L · ₹{(price * 100_000)/max(total_sqft,1):,.0f}/sf"
            cls = "neg-card"
        cards.append(
            f'<div class="{cls}">'
            f'<div class="neg-pct">{title}</div>'
            f'<div class="neg-price">₹{price:,.1f} L</div>'
            f'<div class="neg-meta">{note}</div>'
            f'</div>'
        )
    return '<div class="neg-grid">' + "".join(cards) + '</div>'


def main() -> None:
    st.set_page_config(page_title="Fair Price Checker · Bengaluru", page_icon="🏠", layout="wide")

    # Theme state (defaults to Light editorial; persists cleanly across reruns)
    st.session_state.setdefault("dark_mode", False)

    # Top bar: subtle desk coordinate label on left, Theme Toggle on right
    tb_left, tb_right = st.columns([4.2, 1.0])
    with tb_right:
        dark_mode = st.toggle("🌙 Dark Theme", key="dark_mode")
    active_theme = THEMES["dark"] if dark_mode else THEMES["light"]
    st.markdown(build_theme_css(active_theme), unsafe_allow_html=True)

    with tb_left:
        mode_label = "DARK STUDIO" if dark_mode else "LIGHT EDITORIAL"
        render_html(
            f'<div class="topbar-tag"><span class="masthead-dot"></span>BENGALURU VALUATION DESK &nbsp;·&nbsp; {mode_label}</div>'
        )

    # Editorial Architectural Masthead
    render_html(
        """
        <div class="masthead">
            <div class="masthead-meta">
                <span>12.9716° N · 77.5946° E</span>
                <span>LINEAR / RIDGE REGRESSION STUDIO</span>
            </div>
            <div class="masthead-row">
                <h1 class="masthead-title">Fair Price <em>Checker</em></h1>
                <p class="masthead-sub">
                    An honest, transparent estimate for Bengaluru homes — compare any asking price against historical listing trends and cross-validation error.
                </p>
            </div>
            <div class="disclaimer-strip">
                <strong>Historical Estimate Notice:</strong> Built from old Kaggle listing data (<code>Bengaluru_House_Data.csv</code>), not live sale deeds or bank appraisals. Unmodeled factors such as builder brand, age, floor, metro distance, and furnishing can move actual prices significantly.
            </div>
        </div>
        """
    )

    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error("Trained model not found (`models/fair_price_model.joblib`). Run `python train.py` first.")
        st.stop()

    model, metadata = load_artifacts()
    known_locations = list(metadata.get("known_locations", []))
    location_options = sorted(known_locations) + ["Other"]

    cv = metadata["cv_metrics"]
    test_m = metadata["test_metrics"]
    train_ranges = metadata.get("train_ranges", {})
    typical_error = float(cv["mae_mean"])

    default_loc = "Whitefield" if "Whitefield" in location_options else location_options[0]
    st.session_state.setdefault("input_location", default_loc)
    st.session_state.setdefault("input_sqft", 1200)
    st.session_state.setdefault("input_bhk", 2)
    st.session_state.setdefault("input_bath", 2)
    st.session_state.setdefault("input_asking", 68.0)
    if st.session_state["input_location"] not in location_options:
        st.session_state["input_location"] = default_loc

    # One-click sample chips
    render_html('<div class="eyebrow">Try a sample listing</div>')
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.button(
            "Whitefield · 2 BHK · ₹68L",
            on_click=apply_preset,
            args=("Whitefield" if "Whitefield" in location_options else default_loc, 1200, 2, 2, 68.0),
            width="stretch",
        )
    with c2:
        st.button(
            "Indira Nagar · 3 BHK · ₹215L",
            on_click=apply_preset,
            args=("Indira Nagar" if "Indira Nagar" in location_options else default_loc, 1900, 3, 3, 215.0),
            width="stretch",
        )
    with c3:
        st.button(
            "Electronic City · 2 BHK · ₹42L",
            on_click=apply_preset,
            args=("Electronic City" if "Electronic City" in location_options else default_loc, 1050, 2, 2, 42.0),
            width="stretch",
        )
    with c4:
        st.button(
            "Malleshwaram · 3 BHK · ₹310L",
            on_click=apply_preset,
            args=("Malleshwaram" if "Malleshwaram" in location_options else default_loc, 1800, 3, 3, 310.0),
            width="stretch",
        )

    st.write("")

    left_col, right_col = st.columns([0.96, 1.54], gap="large")

    with left_col:
        with st.container(border=True):
            render_html('<div class="eyebrow">01 · Property Profile</div>')
            location = st.selectbox(
                "Neighborhood",
                options=location_options,
                key="input_location",
                help="Areas with fewer than 10 training listings are grouped as 'Other'.",
            )
            total_sqft = st.number_input(
                "Built-up Area (sq ft)",
                min_value=200,
                max_value=20000,
                step=50,
                key="input_sqft",
            )
            b1, b2 = st.columns(2)
            with b1:
                bhk = st.number_input("BHK", min_value=1, max_value=12, step=1, key="input_bhk")
            with b2:
                bath = st.number_input("Bathrooms", min_value=1, max_value=12, step=1, key="input_bath")

            asking_price = st.number_input(
                "Asking Price (Lakhs of ₹)",
                min_value=5.0,
                max_value=5000.0,
                step=2.5,
                key="input_asking",
                help="1 Crore = 100 Lakhs.",
            )

            sqft_per_bhk = total_sqft / max(bhk, 1)
            bath_ratio = bath / max(bhk, 1)
            sp_cls = "bp-good" if 300 <= sqft_per_bhk <= 3000 else "bp-warn"
            br_cls = "bp-good" if bath <= bhk + 2 else "bp-warn"
            ask_pps = (asking_price * 100_000.0) / max(total_sqft, 1)

            render_html(
                f"""
                <div class="blueprint-card">
                    <div class="bp-row">
                        <div class="bp-loc">{html.escape(location)}</div>
                        <div class="bp-crore">{format_crore_text(asking_price)}</div>
                    </div>
                    <div class="bp-grid">
                        <div>
                            <div class="bp-k">AREA / BHK</div>
                            <div class="bp-v {sp_cls}">{sqft_per_bhk:,.0f} sf</div>
                        </div>
                        <div>
                            <div class="bp-k">BATH / BHK</div>
                            <div class="bp-v {br_cls}">{bath_ratio:.1f}x</div>
                        </div>
                        <div>
                            <div class="bp-k">ASK / SQ FT</div>
                            <div class="bp-v">₹{ask_pps:,.0f}</div>
                        </div>
                    </div>
                </div>
                """
            )

    predicted_raw = predict_single(model, location, float(total_sqft), float(bhk), float(bath))
    predicted_price = max(0.0, predicted_raw)
    low_bound = max(0.0, predicted_price - typical_error)
    high_bound = predicted_price + typical_error
    diff_lakhs = asking_price - predicted_price
    diff_pct = (diff_lakhs / predicted_price * 100.0) if predicted_price > 0 else 0.0
    est_pps = (predicted_price * 100_000.0) / max(total_sqft, 1)

    if asking_price < low_bound:
        stamp_cls, stamp_main, stamp_sub = "stamp-low", "LOOKS LOW", f"{diff_pct:+.1f}% vs est."
        verdict_line = (
            f"The seller is asking <strong>₹{abs(diff_lakhs):,.1f} lakhs below</strong> our estimated fair value. "
            "Could be a strong value — verify documents, building condition, and exact street before moving fast."
        )
    elif asking_price > high_bound:
        stamp_cls, stamp_main, stamp_sub = "stamp-high", "LOOKS HIGH", f"{diff_pct:+.1f}% vs est."
        verdict_line = (
            f"The seller is asking <strong>₹{abs(diff_lakhs):,.1f} lakhs above</strong> our estimated fair value. "
            f"Expect room to negotiate toward <strong>₹{low_bound:,.0f}–₹{high_bound:,.0f} L</strong> unless premium unmodeled upgrades apply."
        )
    else:
        stamp_cls, stamp_main, stamp_sub = "stamp-fair", "LOOKS FAIR", f"{diff_pct:+.1f}% vs est."
        verdict_line = (
            f"The asking price falls squarely inside the typical cross-validation band "
            f"(<strong>₹{low_bound:,.1f}–₹{high_bound:,.1f} L</strong>) around our central estimate."
        )

    with right_col:
        svg_gauge = build_svg_gauge(predicted_price, asking_price, low_bound, high_bound, theme=active_theme)
        render_html(
            f"""
            <div class="certificate">
                <div class="certificate-top">
                    <div>
                        <div class="cert-kicker">02 · Estimated Fair Value · {html.escape(location)}</div>
                        <div class="cert-hero-price">₹{predicted_price:,.1f} <span class="cert-hero-unit">Lakhs</span></div>
                        <div class="cert-hero-sub">{format_crore_text(predicted_price)} &nbsp;·&nbsp; ₹{est_pps:,.0f} / sq ft derived</div>
                    </div>
                    <div class="stamp {stamp_cls}">
                        <span class="stamp-main">{stamp_main}</span>
                        <span class="stamp-sub">{stamp_sub}</span>
                    </div>
                </div>
                <p class="cert-verdict-line">{verdict_line}</p>
                {svg_gauge}
                <div class="cert-stats">
                    <div>
                        <div class="cert-stat-label">Typical Fair Band</div>
                        <div class="cert-stat-val">₹{low_bound:,.0f}–₹{high_bound:,.0f}L</div>
                        <div class="cert-stat-note">± ₹{typical_error:,.1f}L (5-fold CV MAE)</div>
                    </div>
                    <div>
                        <div class="cert-stat-label">Asking − Estimate</div>
                        <div class="cert-stat-val">{diff_lakhs:+,.1f} L</div>
                        <div class="cert-stat-note">{diff_pct:+.1f}% difference</div>
                    </div>
                    <div>
                        <div class="cert-stat-label">Model Confidence</div>
                        <div class="cert-stat-val">R² {test_m['r2']:.2f}</div>
                        <div class="cert-stat-note">Untouched test set ({metadata['test_rows']:,} rows)</div>
                    </div>
                </div>
            </div>
            """
        )

        if predicted_raw < 0:
            st.info("Raw linear output was negative for this extreme combination and was floored at ₹0 L.")
        if sqft_per_bhk < 300 or sqft_per_bhk > 3000:
            st.warning(f"Area per BHK ({sqft_per_bhk:,.0f} sf) is outside the 300–3,000 sf/BHK residential training scope.")
        if total_sqft < 300 or total_sqft > 10_000:
            st.warning(f"Total area ({total_sqft:,.0f} sf) is outside the 300–10,000 sf training scope; linear extrapolation is risky.")
        if bath > bhk + 2:
            st.warning(f"Bathrooms ({bath}) exceed BHK + 2; such layouts were excluded from training.")
        sqft_range = train_ranges.get("total_sqft", {})
        if sqft_range and 300 <= total_sqft <= 10_000 and (
            total_sqft < sqft_range.get("p01", 0) or total_sqft > sqft_range.get("p99", 1e9)
        ):
            st.info(
                f"{total_sqft:,.0f} sq ft sits outside the typical 1st–99th percentile range "
                f"({sqft_range['p01']:,.0f}–{sqft_range['p99']:,.0f} sf)."
            )

    st.write("")

    tab_cmp, tab_curve, tab_neg, tab_model = st.tabs(
        ["Compare Locations", "Price vs. Area", "Negotiation Guide", "Model & Honesty"]
    )

    with tab_cmp:
        render_html(
            build_location_bars_html(model, location, known_locations, float(total_sqft), int(bhk), int(bath), float(asking_price))
        )

    with tab_curve:
        with st.container(border=True):
            fig_curve = build_area_curve_chart(
                model,
                location,
                int(bhk),
                int(bath),
                float(total_sqft),
                predicted_price,
                float(asking_price),
                typical_error,
                theme=active_theme,
            )
            st.pyplot(fig_curve)
            plt.close(fig_curve)

    with tab_neg:
        render_html('<div class="eyebrow">Counter-offer math based on your asking price</div>')
        render_html(build_negotiation_html(float(asking_price), high_bound, float(total_sqft)))
        st.caption("Illustrative arithmetic only — actual negotiation depends on demand, seller urgency, and property specifics not captured in this dataset.")

    with tab_model:
        short_model = html.escape(metadata["best_model_name"].split(" [")[0])
        render_html(
            f"""
            <div class="metric-row">
                <div class="metric-tile">
                    <div class="metric-k">Test MAE</div>
                    <div class="metric-v">₹{test_m['mae']:.1f}L</div>
                    <div class="metric-s">Avg error (untouched test)</div>
                </div>
                <div class="metric-tile">
                    <div class="metric-k">Test RMSE</div>
                    <div class="metric-v">₹{test_m['rmse']:.1f}L</div>
                    <div class="metric-s">Baseline: ₹{metadata.get('baseline_cv_rmse', 0):.1f}L</div>
                </div>
                <div class="metric-tile">
                    <div class="metric-k">Test R²</div>
                    <div class="metric-v">{test_m['r2']:.3f}</div>
                    <div class="metric-s">CV R²: {cv['r2_mean']:.3f} ± {cv['r2_std']:.3f}</div>
                </div>
                <div class="metric-tile">
                    <div class="metric-k">Model</div>
                    <div class="metric-v" style="font-size:1.05rem;padding-top:0.32rem;">{short_model}</div>
                    <div class="metric-s">{metadata['train_rows_after_filter']:,} train rows</div>
                </div>
            </div>
            """
        )
        st.markdown(
            f"""
            - **Exact winning pipeline:** `{metadata['best_model_name']}` (target transform: `{'log1p(price)' if metadata['use_log_target'] else 'Raw price in lakhs'}`)
            - **5-Fold Cross-Validation:** MAE `₹{cv['mae_mean']:.2f} ± {cv['mae_std']:.2f} L` · RMSE `₹{cv['rmse_mean']:.2f} ± {cv['rmse_std']:.2f} L` · R² `{cv['r2_mean']:.4f} ± {cv['r2_std']:.4f}`
            - **Leak-free design:** `price_per_sqft` is never used as a model input feature; imputation, rare-location grouping (`{len(known_locations)}` areas kept), `log1p_sqft` engineering, encoding, and scaling run strictly inside a scikit-learn `Pipeline`.
            - **Honest limitations:** With only 4 inputs, ~{(1 - test_m['r2']) * 100:.0f}% of price variance remains unexplained (missing building age, builder reputation, floor, metro proximity, parking, furnishing, and sale year).
            """
        )


if __name__ == "__main__":
    main()
