"""MoodLens application factory package."""

from __future__ import annotations

import os
import tempfile
from typing import Any

from flask import Flask, jsonify, render_template, request
from sqlalchemy import inspect, text

from moodlens.blueprints import register_blueprints
from moodlens.config import get_config, resolve_database_uri, resolve_secret_key
from moodlens.extensions import db, init_extensions


def _configure_runtime_paths() -> str | None:
    """Return a writable instance path for serverless runtimes (e.g., Vercel)."""
    if os.environ.get("VERCEL"):
        tmp_root = tempfile.gettempdir()
        os.environ.setdefault("NLTK_DATA", os.path.join(tmp_root, "nltk_data"))
        os.makedirs(os.environ["NLTK_DATA"], exist_ok=True)
        return os.environ.get("FLASK_INSTANCE_PATH") or os.path.join(
            tmp_root, "moodlens-instance"
        )
    return os.environ.get("FLASK_INSTANCE_PATH")


def _ensure_schema_migrations() -> None:
    """Apply lightweight additive column migrations for existing databases."""
    inspector = inspect(db.engine)
    if "sentiment_records" not in inspector.get_table_names():
        return

    columns = {col["name"] for col in inspector.get_columns("sentiment_records")}
    if "user_id" not in columns:
        with db.engine.begin() as conn:
            conn.execute(
                text(
                    "ALTER TABLE sentiment_records "
                    "ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_sentiment_records_user_id "
                    "ON sentiment_records (user_id)"
                )
            )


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
    instance_path = _configure_runtime_paths()
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
        instance_path=instance_path,
    )
    resolved_name = (config_name or os.environ.get("FLASK_ENV") or "development").lower()
    app.config.from_object(get_config(resolved_name))

    if resolved_name != "testing":
        app.config["SECRET_KEY"] = resolve_secret_key()
        app.config["SQLALCHEMY_DATABASE_URI"] = resolve_database_uri()

    if config_override:
        app.config.update(config_override)

    os.makedirs(app.instance_path, exist_ok=True)
    init_extensions(app)

    # Import ORM models before creating schema metadata.
    import moodlens.models  # noqa: F401

    with app.app_context():
        db.create_all()
        _ensure_schema_migrations()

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
