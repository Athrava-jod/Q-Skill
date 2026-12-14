"""Dashboard blueprint scaffold for aggregated sentiment insights."""

from __future__ import annotations

from flask import Blueprint, render_template

dashboard_bp = Blueprint("dashboard", __name__, url_prefix="/dashboard")


@dashboard_bp.get("/")
def index():
    """Render the analytics dashboard feature scaffold page."""
    return render_template(
        "feature_preview.html",
        feature_title="Sentiment Dashboard",
        feature_badge="Planned v2.0 • Dashboard Blueprint",
        feature_summary="Track polarity trends, subjectivity distributions, and volume metrics across all analyses.",
        planned_items=[
            "KPI summary cards: total analyses, average polarity, and sentiment mix",
            "Time-series polarity and daily volume charts",
            "Date-range filtering (7d, 30d, 90d, all)",
        ],
    )
