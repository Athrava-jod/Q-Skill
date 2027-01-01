"""Streamlit web application: Fair Price Checker.

Predicts an estimated fair price (in lakhs of rupees) for a Bengaluru house using
the trained scikit-learn Pipeline saved by train.py or fair_price_checker.ipynb.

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


def format_inr_lakhs(value_lakhs: float) -> str:
    """Format a rupee amount given in lakhs for friendly display."""
    if value_lakhs >= 100:
        return f"₹{value_lakhs:,.1f} Lakhs (≈ ₹{value_lakhs / 100:,.2f} Cr)"
    return f"₹{value_lakhs:,.1f} Lakhs"


@st.cache_resource
def load_artifacts():
    """Load trained pipeline and metadata once and cache across UI interactions."""
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata


def build_comparison_chart(
    predicted: float,
    asking: float,
    low_bound: float,
    high_bound: float,
    error_label: str,
) -> plt.Figure:
    """Draw a horizontal range chart showing the fair band, prediction, and asking price."""
    fig, ax = plt.subplots(figsize=(7.5, 2.3))

    # Draw fair band
    ax.barh(0, high_bound - low_bound, left=low_bound, height=0.38, color="#d3f9d8", edgecolor="#2b8a3e", linewidth=1.5, label=f"Typical Fair Band ({error_label})")
    ax.axvline(predicted, color="#1971c2", linewidth=2.4, label=f"Predicted: ₹{predicted:,.1f} L")
    ax.scatter([asking], [0], color="#e8590c", s=160, zorder=5, edgecolor="white", linewidth=1.5, label=f"Asking: ₹{asking:,.1f} L")

    all_vals = [low_bound, high_bound, predicted, asking, 0]
    span = max(all_vals) - min(all_vals)
    pad = max(span * 0.12, 10.0)
    ax.set_xlim(max(0.0, min(low_bound, asking) - pad), max(high_bound, asking) + pad)
    ax.set_yticks([])
    ax.set_xlabel("Price (Lakhs of Rupees)")
    ax.set_title("Asking Price vs. Estimated Fair Range", fontsize=11, pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.35), ncol=3, frameon=False, fontsize=8.5)
    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    return fig


def main() -> None:
    st.set_page_config(page_title="Fair Price Checker", page_icon="🏠", layout="centered")

    st.title("🏠 Fair Price Checker")
    st.caption("Bengaluru House Price Estimator powered by Linear Regression")

    st.warning(
        "**Important Disclaimer:** This tool provides an **estimate based on old Kaggle "
        "listing data** (`Bengaluru_House_Data.csv`). It is **not** a current live market "
        "valuation, legal appraisal, or financial advice. Actual prices depend heavily on "
        "market timing, building age, builder reputation, floor, exact street, and amenities."
    )

    # Graceful check if model has not been trained yet
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        st.error(
            "Trained model files were not found (`models/fair_price_model.joblib` and "
            "`models/model_metadata.json`)."
        )
        st.markdown(
            """
            ### How to generate the model
            1. Download Kaggle **Bengaluru House Price Data** (`Bengaluru_House_Data.csv`).
            2. Place `Bengaluru_House_Data.csv` inside the project folder.
            3. Run:
               ```bash
               python train.py
               ```
               *(or run all cells in `fair_price_checker.ipynb`)*
            4. Refresh this page.
            """
        )
        st.stop()

    model, metadata = load_artifacts()
    locations = list(metadata.get("known_locations", []))
    location_options = sorted(locations) + ["Other"]

    cv = metadata["cv_metrics"]
    test_m = metadata["test_metrics"]
    train_ranges = metadata.get("train_ranges", {})

    # Choose MAE as the typical error margin (intuitive average absolute error in lakhs)
    typical_error = float(cv["mae_mean"])
    error_source_label = f"± CV MAE: ₹{typical_error:,.1f} L"

    st.subheader("Enter Property Details")

    with st.form("price_form"):
        col1, col2 = st.columns(2)
        with col1:
            location = st.selectbox(
                "Location",
                options=location_options,
                index=location_options.index("Whitefield") if "Whitefield" in location_options else 0,
                help="Rare locations (< 10 training listings) are grouped under 'Other'.",
            )
            bhk = st.number_input("BHK (Bedrooms)", min_value=1, max_value=15, value=2, step=1)
            asking_price = st.number_input(
                "Asking Price (in Lakhs of ₹)",
                min_value=1.0,
                max_value=10000.0,
                value=75.0,
                step=1.0,
                help="1 Crore = 100 Lakhs.",
            )
        with col2:
            total_sqft = st.number_input(
                "Total Area (sq ft)",
                min_value=200.0,
                max_value=50000.0,
                value=1200.0,
                step=50.0,
            )
            bath = st.number_input("Bathrooms", min_value=1, max_value=15, value=2, step=1)

        submitted = st.form_submit_button("Check Fair Price", type="primary")

    if submitted:
        # Sanity warnings for unusual user inputs
        warnings_list = []
        sqft_per_bhk = total_sqft / max(bhk, 1)
        if sqft_per_bhk < 300 or sqft_per_bhk > 3000:
            warnings_list.append(
                f"Area per bedroom ({sqft_per_bhk:.0f} sq ft/BHK) is outside the residential training scope "
                "(300–3,000 sq ft/BHK). Treat this estimate cautiously."
            )
        if total_sqft < 300 or total_sqft > 10_000:
            warnings_list.append(
                f"Total area ({total_sqft:,.0f} sq ft) is outside the residential training scope "
                "(300–10,000 sq ft). Linear models extrapolate poorly outside their training range."
            )
        if bath > bhk + 2:
            warnings_list.append(
                f"Bathrooms ({bath}) are much higher than BHK ({bhk}). "
                "Such layouts were excluded from training as likely outliers."
            )

        sqft_range = train_ranges.get("total_sqft", {})
        if sqft_range and (total_sqft < sqft_range.get("p01", 0) or total_sqft > sqft_range.get("p99", 1e9)):
            warnings_list.append(
                f"Area ({total_sqft:,.0f} sq ft) is outside the typical 1st–99th percentile training range "
                f"({sqft_range['p01']:,.0f}–{sqft_range['p99']:,.0f} sq ft). Linear models extrapolate poorly at extremes."
            )

        for msg in warnings_list:
            st.warning(msg)

        # Pass raw features directly into the saved scikit-learn Pipeline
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

        predicted_raw = float(model.predict(input_df)[0])
        predicted_price = max(0.0, predicted_raw)

        if predicted_raw < 0:
            st.info(
                "Note: The raw linear prediction was slightly negative for this input combination "
                "and was floored at ₹0 Lakhs for display. This usually indicates an unusual input "
                "combination outside normal training data."
            )

        low_bound = max(0.0, predicted_price - typical_error)
        high_bound = predicted_price + typical_error

        diff_lakhs = asking_price - predicted_price
        diff_pct = (diff_lakhs / predicted_price * 100.0) if predicted_price > 0 else 0.0

        if asking_price < low_bound:
            verdict = "LOW"
            verdict_desc = "Below the typical fair estimate range — verify property condition, documents, and exact micro-location."
            verdict_fn = st.success
        elif asking_price > high_bound:
            verdict = "HIGH"
            verdict_desc = "Above the typical fair estimate range — there may be room to negotiate, or the property may have premium unmodeled features."
            verdict_fn = st.error
        else:
            verdict = "FAIR"
            verdict_desc = "Within the model's typical cross-validation error range."
            verdict_fn = st.info

        st.divider()
        st.subheader("Estimate Summary")

        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Fair Price", f"₹{predicted_price:,.1f} L")
        m2.metric("Typical Error Range", f"₹{low_bound:,.1f}–{high_bound:,.1f} L")
        m3.metric(
            "Asking vs Predicted",
            f"₹{asking_price:,.1f} L",
            delta=f"{diff_lakhs:+,.1f} L ({diff_pct:+.1f}%)",
            delta_color="inverse",
        )

        verdict_fn(f"**Asking price looks {verdict}.** {verdict_desc}")
        st.write(f"**Predicted value:** {format_inr_lakhs(predicted_price)}")
        st.write(
            f"**Typical range (based on 5-fold CV MAE of ₹{typical_error:,.1f} L):** "
            f"{format_inr_lakhs(low_bound)} to {format_inr_lakhs(high_bound)}"
        )

        fig = build_comparison_chart(predicted_price, asking_price, low_bound, high_bound, error_source_label)
        st.pyplot(fig)
        plt.close(fig)

    # Model transparency footer
    with st.expander("About the Model & Actual Evaluation Metrics"):
        st.markdown(
            f"""
            - **Selected model:** `{metadata['best_model_name']}`
            - **Target transform:** `{'log1p(price)' if metadata['use_log_target'] else 'Raw price (lakhs)'}`
            - **Training data:** `{metadata['train_rows_after_filter']:,}` cleaned rows (from `{metadata['train_rows_before_filter']:,}` raw training rows)
            - **Held-out test data:** `{metadata['test_rows']:,}` untouched rows
            - **5-Fold CV MAE:** `₹{cv['mae_mean']:.2f} ± {cv['mae_std']:.2f} lakhs`
            - **5-Fold CV RMSE:** `₹{cv['rmse_mean']:.2f} ± {cv['rmse_std']:.2f} lakhs`
            - **5-Fold CV R²:** `{cv['r2_mean']:.4f} ± {cv['r2_std']:.4f}`
            - **Untouched Test MAE:** `₹{test_m['mae']:.2f} lakhs`
            - **Untouched Test RMSE:** `₹{test_m['rmse']:.2f} lakhs`
            - **Untouched Test R²:** `{test_m['r2']:.4f}`
            - **Data leakage guard:** `price_per_sqft` is used **only** to flag training-set outliers, never as a model input feature.
            """
        )


if __name__ == "__main__":
    main()
