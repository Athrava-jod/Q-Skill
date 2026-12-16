"""MoodLens application factory package."""

from __future__ import annotations

import os
from typing import Any

from flask import Flask, jsonify, render_template, request

from moodlens.blueprints import register_blueprints
from moodlens.config import get_config, resolve_database_uri
from moodlens.extensions import db, init_extensions


def create_app(
    config_name: str | None = None,
    config_override: dict[str, Any] | None = None,
) -> Flask:
    """Create and configure a Flask application instance.

    Args:
        config_name: Optional environment key (``development``, ``testing``,
            ``production``). Defaults to ``FLASK_ENV`` or ``development``.
        config_override: Optional mapping of config keys to override after
            loading the base configuration class.
    """
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    resolved_name = (config_name or os.environ.get("FLASK_ENV") or "development").lower()
    app.config.from_object(get_config(resolved_name))

    if resolved_name != "testing":
        app.config["SQLALCHEMY_DATABASE_URI"] = resolve_database_uri()

    if config_override:
        app.config.update(config_override)

    os.makedirs(app.instance_path, exist_ok=True)
    init_extensions(app)

    # Import ORM models before creating schema metadata.
    import moodlens.models  # noqa: F401

    with app.app_context():
        db.create_all()

    register_blueprints(app)

    @app.errorhandler(404)
    def handle_not_found(_error):
        """Render custom 404 page for web routes or JSON for API paths."""
        if request.path.startswith("/api/") or "/api/" in request.path:
            return jsonify({"error": "Resource not found."}), 404
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def handle_internal_error(_error):
        """Render custom 500 page for web routes or JSON for API paths."""
        if request.path.startswith("/api/") or "/api/" in request.path:
            return jsonify({"error": "Internal server error."}), 500
        return render_template("errors/500.html"), 500

    @app.errorhandler(413)
    def handle_request_entity_too_large(_error):
        """Render a friendly error when an upload exceeds ``MAX_CONTENT_LENGTH``."""
        if request.path.startswith("/upload"):
            return (
                render_template(
                    "upload/index.html",
                    error="CSV file exceeds the 1 MB maximum size limit.",
                    max_rows=app.config.get("MAX_CSV_ROWS", 500),
                ),
                413,
            )
        return "Request payload exceeds size limit.", 413

    return app
