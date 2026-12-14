"""Centralized Flask extension registry for MoodLens."""

from __future__ import annotations

from flask import Flask
from flask_login import LoginManager
from flask_sqlalchemy import SQLAlchemy
from flask_wtf.csrf import CSRFProtect

db = SQLAlchemy()
login_manager = LoginManager()
csrf = CSRFProtect()

login_manager.login_view = "auth.login"
login_manager.login_message = "Please sign in to access this page."
login_manager.login_message_category = "error"


@login_manager.user_loader
def load_user(user_id: str):
    """Load the authenticated ``User`` instance from the session user ID."""
    from moodlens.models import User

    try:
        parsed_id = int(user_id)
    except (TypeError, ValueError):
        return None
    return db.session.get(User, parsed_id)


def init_extensions(app: Flask) -> None:
    """Initialize registered Flask extensions for the given app instance."""
    db.init_app(app)
    login_manager.init_app(app)
    csrf.init_app(app)
