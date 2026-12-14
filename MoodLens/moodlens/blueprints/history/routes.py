"""History blueprint scaffold for browsing and exporting past analyses."""

from __future__ import annotations

from flask import Blueprint, render_template

history_bp = Blueprint("history", __name__, url_prefix="/history")


@history_bp.get("/")
def index():
    """Render the analysis history feature scaffold page."""
    return render_template(
        "feature_preview.html",
        feature_title="Analysis History",
        feature_badge="Planned v2.0 • History Blueprint",
        feature_summary="Browse, search, filter, and export your past single-text and batch sentiment analyses.",
        planned_items=[
            "Paginated history log sorted newest-first",
            "Filters by sentiment label, source (manual vs. CSV), and date range",
            "One-click CSV/JSON export and per-item deletion",
        ],
    )
