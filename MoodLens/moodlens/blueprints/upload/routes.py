"""Upload blueprint scaffold for batch CSV sentiment analysis."""

from __future__ import annotations

from flask import Blueprint, render_template

upload_bp = Blueprint("upload", __name__, url_prefix="/upload")


@upload_bp.get("/")
def index():
    """Render the CSV batch upload feature scaffold page."""
    return render_template(
        "feature_preview.html",
        feature_title="Batch CSV Upload",
        feature_badge="Planned v2.0 • Upload Blueprint",
        feature_summary="Upload CSV files to score hundreds of rows at once using the shared TextBlob sentiment service.",
        planned_items=[
            "CSV file validation (extension, size limit, UTF-8 decoding)",
            "Target text column auto-detection and custom column selection",
            "Downloadable enriched CSV with label, polarity, and subjectivity columns",
        ],
    )
