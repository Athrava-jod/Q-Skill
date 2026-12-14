"""MoodLens application factory package."""

from __future__ import annotations

import os
from typing import Any

from flask import Flask, render_template, request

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

    return app
