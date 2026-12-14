"""MoodLens application factory package."""

from __future__ import annotations

from typing import Any

from flask import Flask

from moodlens.blueprints import register_blueprints
from moodlens.config import get_config
from moodlens.extensions import init_extensions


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
    app.config.from_object(get_config(config_name))
    if config_override:
        app.config.update(config_override)

    init_extensions(app)
    register_blueprints(app)

    return app
