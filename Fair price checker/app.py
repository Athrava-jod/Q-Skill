"""Streamlit web application: Fair Price Checker.

A modern, easy-to-use Bengaluru house price estimator powered by the trained
scikit-learn Pipeline saved by train.py or fair_price_checker.ipynb.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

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

# Custom visual styling — clean fintech/real-estate aesthetic with safe contrast
CUSTOM_CSS = """
<style>
    /* Tighten overall padding slightly for a crisp dashboard feel */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }

    /* Hero banner */
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
        color: #f8fafc;
        padding: 1.65rem 2rem;
        border-radius: 18px;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 28px rgba(15, 23, 42, 0.16);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        color: #e0f2fe;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0;
        line-height: 1.15;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #dbeafe;
        margin: 0.45rem 0 0.85rem 0;
    }
    .hero-disclaimer {
        background: rgba(255, 255, 255, 0.12);
        border-left: 3px solid #fbbf24;
        padding: 0.55rem 0.85rem;
        border-radius: 8px;
        font-size: 0.84rem;
        color: #f1f5f9;
        line-height: 1.4;
    }

    /* Verdict cards */
    .verdict-card {
        border-radius: 16px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
        border: 1px solid transparent;
    }
    .verdict-low {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-color: #6ee7b7;
        color: #064e3b;
    }
    .verdict-fair {
        background: linear-gradient(135deg, #eff6ff 0%, #dbeafe 100%);
        border-color: #93c5fd;
        color: #1e3a8a;
    }
    .verdict-high {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-color: #fca5a5;
        color: #7f1d1d;
    }
    .verdict-tag {
        display: inline-block;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.72);
        margin-bottom: 0.45rem;
    }
    .verdict-heading {
        font-size: 1.45rem;
        font-weight: 800;
        margin: 0.1rem 0 0.25rem 0;
    }
    .verdict-body {
        font-size: 0.92rem;
        margin: 0;
        opacity: 0.92;
    }

    /* KPI metric cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 1rem;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.28rem;
    }
    .kpi-value {
        font-size: 1.38rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 0.2rem;
    }

    /* Inline status pills */
    .info-pill {
        display: inline-block;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.2rem 0.25rem 0.2rem 0;
        background: #f1f5f9;
        color: #334155;
        border: 1px solid #cbd5e1;
    }
    .pill-good {
        background: #ecfdf5;
        color: #065f46;
        border-color: #a7f3d0;
    }
    .pill-warn {
        background: #fffbeb;
        color: #92400e;
        border-color: #fcd34d;
    }
    .section-title {
        font-size: 1.08rem;
        font-weight: 700;
        margin: 0.2rem 0 0.6rem 0;
    }
    .subtle-note {
        font-size: 0.82rem;
        color: #64748b;
        margin-top: -0.3rem;
        margin-bottom: 0.6rem;
    }

    @media (max-width: 720px) {
        .kpi-grid {
            grid-template-columns: 1fr;
        }
        .hero-card {
            padding: 1.25rem 1.25rem;
        }
        .hero-title {
            font-size: 1.6rem;
        }
    }
</style>
"""


def format_lakhs_short(value_lakhs: float) -> str:
    """Compact rupee formatting in lakhs (or crores when >= 100 L)."""
    if value_lakhs >= 100:
        return f"₹{value_lakhs:,.1f} L"
    return f"₹{value_lakhs:,.1f} L"


def format_crore_sub(value_lakhs: float) -> str:
    """Secondary crore/INR label for intuitive reading."""
    if value_lakhs >= 100:
        return f"≈ ₹{value_lakhs / 100:,.2f} Crore"
    return f"≈ ₹{value_lakhs * 100_000:,.0f}"


@st.cache_resource
def load_artifacts():
    """Load trained pipeline and metadata once and cache across interactions."""
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


def predict_single(model, location: str, total_sqft: float, bhk: float, bath: float) -> float:
    """Run prediction through the saved scikit-learn Pipeline."""
    input_df = pd.DataFrame(
        [
            {
                "location": location,
                "total_sqft": float(total_sqft),
                "bhk": float(bhk),
                "bath": float(bath),
            }
        ]
    )
    return float(model.predict(input_df)[0])


def apply_preset(location: str, total_sqft: int, bhk: int, bath: int, asking_price: float) -> None:
    """Update form widget values cleanly inside an on_click callback."""
    st.session_state["input_location"] = location
    st.session_state["input_sqft"] = int(total_sqft)
    st.session_state["input_bhk"] = int(bhk)
    st.session_state["input_bath"] = int(bath)
    st.session_state["input_asking"] = float(asking_price)


def build_gauge_chart(
    predicted: float,
    asking: float,
    low_bound: float,
    high_bound: float,
) -> plt.Figure:
    """Draw a polished 3-zone (Low / Fair / High) horizontal price gauge."""
    axis_min = max(0.0, min(low_bound, asking, predicted) - max(25.0, (high_bound - low_bound) * 0.45))
    axis_max = max(high_bound, asking, predicted) + max(25.0, (high_bound - low_bound) * 0.45)

    fig, ax = plt.subplots(figsize=(8.0, 2.55))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    y_bar = 0.0
    h = 0.36

    # Three color-coded zones
    if low_bound > axis_min:
        ax.barh(y_bar, low_bound - axis_min, left=axis_min, height=h, color="#d1fae5", edgecolor="none")
    ax.barh(y_bar, high_bound - low_bound, left=low_bound, height=h, color="#bfdbfe", edgecolor="#2563eb", linewidth=1.3)
    if axis_max > high_bound:
        ax.barh(y_bar, axis_max - high_bound, left=high_bound, height=h, color="#fee2e2", edgecolor="none")

    # Zone labels centered subtly inside segments
    if low_bound - axis_min > (axis_max - axis_min) * 0.11:
        ax.text((axis_min + low_bound) / 2, y_bar, "LOW", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#065f46")
    ax.text((low_bound + high_bound) / 2, y_bar, "FAIR ZONE", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    if axis_max - high_bound > (axis_max - axis_min) * 0.11:
        ax.text((high_bound + axis_max) / 2, y_bar, "HIGH", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#991b1b")

    # Predicted marker (vertical line + diamond below)
    ax.plot([predicted, predicted], [y_bar - 0.25, y_bar + 0.25], color="#1d4ed8", linewidth=2.6, zorder=4)
    ax.text(
        predicted,
        y_bar - 0.34,
        f"Estimated Fair\n₹{predicted:,.1f} L",
        ha="center",
        va="top",
        fontsize=8.6,
        fontweight="bold",
        color="#1d4ed8",
    )

    # Asking price marker (circle pin above — offset slightly vertically if very close to predicted)
    ax.scatter([asking], [y_bar + 0.22], s=135, marker="v", color="#ea580c", edgecolor="#ffffff", linewidth=1.3, zorder=6)
    ax.plot([asking, asking], [y_bar - 0.18, y_bar + 0.18], color="#ea580c", linestyle=":", linewidth=1.6, zorder=5)
    ax.text(
        asking,
        y_bar + 0.34,
        f"Asking Price: ₹{asking:,.1f} L",
        ha="center",
        va="bottom",
        fontsize=8.8,
        fontweight="bold",
        color="#c2410c",
    )

    # Bound ticks
    ax.text(low_bound, y_bar - 0.22, f"₹{low_bound:,.0f}", ha="center", va="top", fontsize=7.6, color="#475569")
    ax.text(high_bound, y_bar - 0.22, f"₹{high_bound:,.0f}", ha="center", va="top", fontsize=7.6, color="#475569")

    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(-0.78, 0.72)
    ax.set_yticks([])
    ax.set_xlabel("Price (Lakhs of ₹)", fontsize=9, color="#475569", labelpad=6)
    ax.tick_params(axis="x", colors="#475569", labelsize=8.5)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#cbd5e1")
    plt.tight_layout(pad=0.6)
    return fig


def build_area_curve_chart(
    model,
    location: str,
    bhk: int,
    bath: int,
    selected_sqft: float,
    selected_pred: float,
    asking_price: float,
    typical_error: float,
) -> plt.Figure:
    """Plot how estimated price scales with square footage for the chosen location & BHK."""
    min_a = max(350, int(bhk * 300))
    max_a = max(4000, int(selected_sqft * 1.35))
    max_a = min(max_a, 10000)
    areas = np.linspace(min_a, max_a, 45)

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

    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    ax.fill_between(areas, low, high, color="#bfdbfe", alpha=0.45, label=f"Typical Range (± ₹{typical_error:,.1f} L)")
    ax.plot(areas, preds, color="#1d4ed8", linewidth=2.3, label=f"{location} ({bhk} BHK) estimate")
    ax.scatter([selected_sqft], [selected_pred], color="#1d4ed8", s=85, zorder=5, edgecolor="white", linewidth=1.4, label="Your estimate")
    ax.scatter([selected_sqft], [asking_price], color="#ea580c", s=95, marker="D", zorder=6, edgecolor="white", linewidth=1.2, label="Your asking price")

    ax.set_xlabel("Total Area (sq ft)", fontsize=9, color="#334155")
    ax.set_ylabel("Price (Lakhs of ₹)", fontsize=9, color="#334155")
    ax.set_title(f"Price vs. Area Curve — {location} ({bhk} BHK, {bath} Bath)", fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
    ax.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.2)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    return fig


def build_location_comparison_chart(
    model,
    selected_loc: str,
    known_locations: list[str],
    total_sqft: float,
    bhk: int,
    bath: int,
    asking_price: float,
) -> plt.Figure:
    """Compare predicted fair price for the exact same property across Bengaluru areas."""
    benchmarks = ["Electronic City", "Yelahanka", "Whitefield", "Koramangala", "Indira Nagar", "Malleshwaram"]
    chosen = [loc for loc in benchmarks if loc in known_locations]
    if selected_loc not in chosen:
        chosen.append(selected_loc)
    # Keep at most 7 clean bars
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

    colors = ["#1d4ed8" if loc == selected_loc else "#94a3b8" for loc in df_cmp["location"]]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    bars = ax.barh(df_cmp["location"], df_cmp["pred"], color=colors, height=0.58)
    ax.axvline(asking_price, color="#ea580c", linestyle="--", linewidth=1.8, label=f"Your asking: ₹{asking_price:,.1f} L")

    for bar, val in zip(bars, df_cmp["pred"]):
        ax.text(val + max(df_cmp["pred"].max() * 0.015, 1.5), bar.get_y() + bar.get_height() / 2, f"₹{val:,.1f} L", va="center", fontsize=8.4, color="#1e293b", fontweight="semibold")

    ax.set_xlim(0, max(df_cmp["pred"].max(), asking_price) * 1.18)
    ax.set_xlabel("Estimated Fair Price (Lakhs of ₹)", fontsize=9, color="#334155")
    ax.set_title(f"Same Property ({int(total_sqft):,} sq ft, {bhk} BHK, {bath} Bath) Across Locations", fontsize=10.2, fontweight="bold", color="#0f172a", pad=10)
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.3)
    ax.grid(axis="x", linestyle="--", alpha=0.4, color="#cbd5e1")
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="Fair Price Checker", page_icon="🏠", layout="wide")
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    # Polished hero header with clear disclaimer built in
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">Bengaluru Real Estate Estimator</div>
            <h1 class="hero-title">🏠 Fair Price Checker</h1>
            <p class="hero-subtitle">
                Enter any property's details and asking price to instantly see whether it looks
                <strong>Low</strong>, <strong>Fair</strong>, or <strong>High</strong> — complete with a cross-validation error band.
            </p>
            <div class="hero-disclaimer">
                <strong>Disclaimer:</strong> Estimates are based on <strong>old Kaggle listing data</strong>
                (<code>Bengaluru_House_Data.csv</code>), not live market sale prices or formal appraisals.
                Building age, floor, builder reputation, metro access, and furnishings are not included.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "Trained model files were not found (`models/fair_price_model.joblib` and "
            "`models/model_metadata.json`)."
        )
        st.markdown(
            """
            ### Setup Steps
            1. Place `Bengaluru_House_Data.csv` in the project root folder.
            2. Run `python train.py` (or run all cells in `fair_price_checker.ipynb`).
            3. Refresh this page.
            """
        )
        st.stop()

    model, metadata = load_artifacts()
    known_locations = list(metadata.get("known_locations", []))
    location_options = sorted(known_locations) + ["Other"]

    cv = metadata["cv_metrics"]
    test_m = metadata["test_metrics"]
    train_ranges = metadata.get("train_ranges", {})
    typical_error = float(cv["mae_mean"])

    # Initialize default widget state once
    default_loc = "Whitefield" if "Whitefield" in location_options else location_options[0]
    st.session_state.setdefault("input_location", default_loc)
    st.session_state.setdefault("input_sqft", 1200)
    st.session_state.setdefault("input_bhk", 2)
    st.session_state.setdefault("input_bath", 2)
    st.session_state.setdefault("input_asking", 75.0)

    # Guard against stale session value not in options
    if st.session_state["input_location"] not in location_options:
        st.session_state["input_location"] = default_loc

    # One-click quick presets row for effortless exploration
    st.markdown('<div class="section-title">Quick Examples</div>', unsafe_allow_html=True)
    p1, p2, p3 = st.columns(3)
    with p1:
        st.button(
            "🏢 2 BHK · Whitefield · ₹68 L",
            on_click=apply_preset,
            args=("Whitefield" if "Whitefield" in location_options else default_loc, 1200, 2, 2, 68.0),
            width="stretch",
        )
    with p2:
        st.button(
            "🏡 3 BHK · Indira Nagar · ₹210 L",
            on_click=apply_preset,
            args=("Indira Nagar" if "Indira Nagar" in location_options else default_loc, 1900, 3, 3, 210.0),
            width="stretch",
        )
    with p3:
        st.button(
            "✨ 2 BHK · Electronic City · ₹45 L",
            on_click=apply_preset,
            args=("Electronic City" if "Electronic City" in location_options else default_loc, 1050, 2, 2, 45.0),
            width="stretch",
        )

    st.write("")

    # Main 2-column dashboard: inputs left, instant live verdict right
    left_col, right_col = st.columns([1.0, 1.48], gap="large")

    with left_col:
        with st.container(border=True):
            st.markdown("### 📝 Property Details")
            st.markdown('<div class="subtle-note">Adjust any value — results update instantly.</div>', unsafe_allow_html=True)

            location = st.selectbox(
                "Neighborhood / Location",
                options=location_options,
                key="input_location",
                help="Locations with fewer than 10 training listings are grouped into 'Other'.",
            )

            total_sqft = st.number_input(
                "Total Area (sq ft)",
                min_value=200,
                max_value=20000,
                step=50,
                key="input_sqft",
            )

            c_bhk, c_bath = st.columns(2)
            with c_bhk:
                bhk = st.number_input(
                    "BHK (Bedrooms)",
                    min_value=1,
                    max_value=12,
                    step=1,
                    key="input_bhk",
                )
            with c_bath:
                bath = st.number_input(
                    "Bathrooms",
                    min_value=1,
                    max_value=12,
                    step=1,
                    key="input_bath",
                )

            sqft_per_bhk = total_sqft / max(bhk, 1)
            pill_cls = "pill-good" if 300 <= sqft_per_bhk <= 3000 else "pill-warn"
            bath_cls = "pill-good" if bath <= bhk + 2 else "pill-warn"
            st.markdown(
                f'<span class="info-pill {pill_cls}">📐 {sqft_per_bhk:,.0f} sq ft / BHK</span>'
                f'<span class="info-pill {bath_cls}">🚿 {bath / max(bhk, 1):.1f} bath / BHK</span>',
                unsafe_allow_html=True,
            )

            st.divider()

            asking_price = st.number_input(
                "Seller's Asking Price (Lakhs of ₹)",
                min_value=5.0,
                max_value=5000.0,
                step=2.5,
                key="input_asking",
                help="1 Crore = 100 Lakhs.",
            )
            st.caption(f"Asking price equals **{format_crore_sub(asking_price)}** · ₹{(asking_price * 100_000) / max(total_sqft, 1):,.0f} / sq ft")

    # Compute live prediction immediately
    predicted_raw = predict_single(model, location, float(total_sqft), float(bhk), float(bath))
    predicted_price = max(0.0, predicted_raw)
    low_bound = max(0.0, predicted_price - typical_error)
    high_bound = predicted_price + typical_error

    diff_lakhs = asking_price - predicted_price
    diff_pct = (diff_lakhs / predicted_price * 100.0) if predicted_price > 0 else 0.0
    est_pps = (predicted_price * 100_000.0) / max(total_sqft, 1)

    if asking_price < low_bound:
        verdict_cls = "verdict-low"
        verdict_tag = "🟢 Looks Low"
        verdict_title = f"Below Estimated Fair Range ({diff_pct:+.1f}%)"
        verdict_msg = (
            f"The asking price is <strong>₹{abs(diff_lakhs):,.1f} L lower</strong> than our estimate "
            f"(₹{predicted_price:,.1f} L). Check property condition, legal approvals, and exact micro-location."
        )
    elif asking_price > high_bound:
        verdict_cls = "verdict-high"
        verdict_tag = "🔴 Looks High"
        verdict_title = f"Above Estimated Fair Range ({diff_pct:+.1f}%)"
        verdict_msg = (
            f"The asking price is <strong>₹{abs(diff_lakhs):,.1f} L higher</strong> than our estimate "
            f"(₹{predicted_price:,.1f} L). Consider negotiating toward ₹{low_bound:,.0f}–₹{high_bound:,.0f} L, "
            "unless premium features justify it."
        )
    else:
        verdict_cls = "verdict-fair"
        verdict_tag = "🔵 Looks Fair"
        verdict_title = f"Within Typical Fair Range ({diff_pct:+.1f}%)"
        verdict_msg = (
            f"The asking price sits inside the model's typical error range "
            f"(<strong>₹{low_bound:,.1f}–₹{high_bound:,.1f} L</strong>, based on 5-fold CV MAE of ±₹{typical_error:,.1f} L)."
        )

    with right_col:
        # Big verdict banner
        st.markdown(
            f"""
            <div class="verdict-card {verdict_cls}">
                <div class="verdict-tag">{verdict_tag}</div>
                <div class="verdict-heading">{verdict_title}</div>
                <p class="verdict-body">{verdict_msg}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Three clean KPI cards
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Predicted Fair Price</div>
                    <div class="kpi-value">{format_lakhs_short(predicted_price)}</div>
                    <div class="kpi-sub">{format_crore_sub(predicted_price)}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Typical Error Range</div>
                    <div class="kpi-value">₹{low_bound:,.0f}–₹{high_bound:,.0f} L</div>
                    <div class="kpi-sub">± ₹{typical_error:,.1f} L (5-fold CV MAE)</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Est. Price / sq ft</div>
                    <div class="kpi-value">₹{est_pps:,.0f}</div>
                    <div class="kpi-sub">Derived from prediction</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Range gauge chart card
        with st.container(border=True):
            fig_gauge = build_gauge_chart(predicted_price, asking_price, low_bound, high_bound)
            st.pyplot(fig_gauge)
            plt.close(fig_gauge)

        # Contextual sanity warnings (shown cleanly only when relevant)
        if predicted_raw < 0:
            st.info(
                "The raw linear prediction was negative for this unusual input combination "
                "and was floored at ₹0 Lakhs for display."
            )
        if sqft_per_bhk < 300 or sqft_per_bhk > 3000:
            st.warning(
                f"Area per bedroom ({sqft_per_bhk:,.0f} sq ft/BHK) is outside the residential training scope "
                "(300–3,000 sq ft/BHK). Treat this estimate cautiously."
            )
        if total_sqft < 300 or total_sqft > 10_000:
            st.warning(
                f"Total area ({total_sqft:,.0f} sq ft) is outside the residential training scope "
                "(300–10,000 sq ft). Linear models extrapolate poorly at extremes."
            )
        if bath > bhk + 2:
            st.warning(
                f"Bathrooms ({bath}) are far above BHK ({bhk}). Such layouts were excluded from training."
            )
        sqft_range = train_ranges.get("total_sqft", {})
        if sqft_range and 300 <= total_sqft <= 10_000 and (
            total_sqft < sqft_range.get("p01", 0) or total_sqft > sqft_range.get("p99", 1e9)
        ):
            st.info(
                f"Heads up: {total_sqft:,.0f} sq ft is outside the typical 1st–99th percentile range "
                f"({sqft_range['p01']:,.0f}–{sqft_range['p99']:,.0f} sq ft) in the training data."
            )

    st.write("")

    # Interactive insights tabs below main workspace
    tab_curve, tab_compare, tab_model = st.tabs(
        ["📈 Price vs. Area Curve", "🗺️ Compare Locations", "🧠 Model & Accuracy"]
    )

    with tab_curve:
        fig_curve = build_area_curve_chart(
            model, location, int(bhk), int(bath), float(total_sqft), predicted_price, float(asking_price), typical_error
        )
        st.pyplot(fig_curve)
        plt.close(fig_curve)
        st.caption(
            f"Shows how the model's estimate changes with area in **{location}** for a **{bhk} BHK, {bath} bath** home. "
            "The shaded band marks ±1 typical cross-validation error (MAE)."
        )

    with tab_compare:
        fig_cmp = build_location_comparison_chart(
            model, location, known_locations, float(total_sqft), int(bhk), int(bath), float(asking_price)
        )
        st.pyplot(fig_cmp)
        plt.close(fig_cmp)
        st.caption(
            f"Compares the estimated fair price of the **exact same {total_sqft:,} sq ft, {bhk} BHK, {bath} bath** "
            "property across well-known Bengaluru neighborhoods (your selected area is highlighted in blue)."
        )

    with tab_model:
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric("Test MAE", f"₹{test_m['mae']:.2f} L", help="Average absolute error on untouched 20% test set.")
        mc2.metric("Test RMSE", f"₹{test_m['rmse']:.2f} L", help="Penalizes larger misses more heavily.")
        mc3.metric("Test R²", f"{test_m['r2']:.4f}", help="Share of variance explained vs. predicting mean.")
        mc4.metric("Baseline RMSE", f"₹{metadata.get('baseline_cv_rmse', 0):.2f} L", help="Always predicting the average training price.")

        st.markdown(
            f"""
            - **Selected Model:** `{metadata['best_model_name']}`
            - **Target Transform:** `{'log1p(price)' if metadata['use_log_target'] else 'Raw price (lakhs)'}`
            - **Training Rows:** `{metadata['train_rows_after_filter']:,}` | **Untouched Test Rows:** `{metadata['test_rows']:,}`
            - **5-Fold CV MAE:** `₹{cv['mae_mean']:.2f} ± {cv['mae_std']:.2f} lakhs`
            - **5-Fold CV RMSE:** `₹{cv['rmse_mean']:.2f} ± {cv['rmse_std']:.2f} lakhs`
            - **5-Fold CV R²:** `{cv['r2_mean']:.4f} ± {cv['r2_std']:.4f}`
            - **Leakage Guard:** `price_per_sqft` is never used as a model input feature; all preprocessing is fit strictly inside a scikit-learn `Pipeline`.
            """
        )


if __name__ == "__main__":
    main()
