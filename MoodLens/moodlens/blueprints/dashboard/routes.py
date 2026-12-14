"""Dashboard blueprint for user-scoped sentiment analytics and Chart.js views."""

from __future__ import annotations

from flask import Blueprint, jsonify, render_template
from flask_login import current_user, login_required

from moodlens.services.dashboard import get_dashboard_metrics

dashboard_bp = Blueprint("dashboard", __name__, url_prefix="/dashboard")


@dashboard_bp.get("/")
@login_required
def index():
    """Render the sentiment analytics dashboard for ``current_user``."""
    metrics = get_dashboard_metrics(current_user.id)
    return render_template("dashboard/index.html", metrics=metrics)


@dashboard_bp.get("/api/metrics")
@login_required
def api_metrics():
    """Return JSON dashboard metrics scoped to ``current_user``."""
    return jsonify(get_dashboard_metrics(current_user.id)), 200
