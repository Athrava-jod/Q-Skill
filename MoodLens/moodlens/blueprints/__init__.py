"""Blueprint registration for the MoodLens application."""

from __future__ import annotations

from flask import Blueprint, Flask

from moodlens.blueprints.auth import auth_bp
from moodlens.blueprints.dashboard import dashboard_bp
from moodlens.blueprints.history import history_bp
from moodlens.blueprints.main import main_bp
from moodlens.blueprints.upload import upload_bp

BLUEPRINTS: tuple[Blueprint, ...] = (
    main_bp,
    auth_bp,
    history_bp,
    dashboard_bp,
    upload_bp,
)


def register_blueprints(app: Flask) -> None:
    """Register all application blueprints onto ``app``."""
    for bp in BLUEPRINTS:
        app.register_blueprint(bp)
