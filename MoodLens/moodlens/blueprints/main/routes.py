"""Main sentiment analysis blueprint (core web UI, API, and health check)."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template, request
from flask_login import current_user

from moodlens.extensions import csrf
from moodlens.models import SentimentRecord
from moodlens.services.records import analyze_and_save

main_bp = Blueprint("main", __name__)


@main_bp.route("/", methods=["GET", "POST"])
def index():
    """Render the sentiment analyzer page and persist single-text submissions."""
    text = ""
    result: SentimentRecord | None = None
    error: str | None = None

    if request.method == "POST":
        text = request.form.get("text", "")
        threshold = current_app.config.get("POLARITY_THRESHOLD", 0.05)
        user_id = current_user.id if current_user.is_authenticated else None
        try:
            result = analyze_and_save(text, threshold=threshold, user_id=user_id)
        except ValueError as exc:
            error = str(exc)

    return render_template("index.html", text=text, result=result, error=error)


@main_bp.post("/api/analyze")
@csrf.exempt  # Stateless JSON API endpoint; browser form routes enforce CSRFProtect.
def api_analyze():
    """Analyze sentiment for a JSON payload ``{"text": "..."}`` and save it."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "text" not in payload:
        return jsonify({"error": "JSON body with a 'text' field is required."}), 400

    threshold = current_app.config.get("POLARITY_THRESHOLD", 0.05)
    user_id = current_user.id if current_user.is_authenticated else None
    try:
        record = analyze_and_save(payload["text"], threshold=threshold, user_id=user_id)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(record.to_dict()), 200


@main_bp.get("/health")
def health():
    """Lightweight liveness probe endpoint."""
    return jsonify({"status": "ok"}), 200
