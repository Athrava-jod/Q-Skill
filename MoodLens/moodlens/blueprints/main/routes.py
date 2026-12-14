"""Main sentiment analysis blueprint (core web UI, API, and health check)."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, render_template, request

from moodlens.services.sentiment import SentimentResult, analyze_sentiment

main_bp = Blueprint("main", __name__)


@main_bp.route("/", methods=["GET", "POST"])
def index():
    """Render the sentiment analyzer page and process single-text submissions."""
    text = ""
    result: SentimentResult | None = None
    error: str | None = None

    if request.method == "POST":
        text = request.form.get("text", "")
        threshold = current_app.config.get("POLARITY_THRESHOLD", 0.05)
        try:
            result = analyze_sentiment(text, threshold=threshold)
        except ValueError as exc:
            error = str(exc)

    return render_template("index.html", text=text, result=result, error=error)


@main_bp.post("/api/analyze")
def api_analyze():
    """Analyze sentiment for a JSON payload ``{"text": "..."}``."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "text" not in payload:
        return jsonify({"error": "JSON body with a 'text' field is required."}), 400

    threshold = current_app.config.get("POLARITY_THRESHOLD", 0.05)
    try:
        result = analyze_sentiment(payload["text"], threshold=threshold)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    return jsonify(result.to_dict()), 200


@main_bp.get("/health")
def health():
    """Lightweight liveness probe endpoint."""
    return jsonify({"status": "ok"}), 200
