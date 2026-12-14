"""Centralized Flask extension registry for MoodLens.

Future extensions (e.g., SQLAlchemy, Flask-Login, CSRFProtect) should be
instantiated here and bound to the application in ``init_extensions``.
"""

from __future__ import annotations

from flask import Flask


def init_extensions(app: Flask) -> None:
    """Initialize registered Flask extensions for the given app instance."""
    _ = app
