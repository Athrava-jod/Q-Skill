"""Centralized Flask extension registry for MoodLens."""

from __future__ import annotations

from flask import Flask
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


def init_extensions(app: Flask) -> None:
    """Initialize registered Flask extensions for the given app instance."""
    db.init_app(app)
