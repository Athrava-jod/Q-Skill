"""Application configuration classes for MoodLens."""

from __future__ import annotations

import os
from typing import Any, Type

DEFAULT_SQLITE_URI = "sqlite:///moodlens.db"
DEFAULT_DEV_SECRET_KEY = "dev-moodlens-secret-key"


def normalize_database_url(database_url: str | None, default: str = DEFAULT_SQLITE_URI) -> str:
    """Resolve and normalize a SQLAlchemy database URI from ``DATABASE_URL``.

    Converts legacy ``postgres://`` scheme prefixes into ``postgresql://`` so
    SQLAlchemy 2.x can connect to PostgreSQL without manual rewriting.
    """
    if not database_url or not database_url.strip():
        return default

    cleaned = database_url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql://" + cleaned[len("postgres://") :]
    return cleaned


def resolve_database_uri() -> str:
    """Read ``DATABASE_URL`` from the environment or fall back to local SQLite."""
    return normalize_database_url(os.environ.get("DATABASE_URL"))


def resolve_secret_key() -> str:
    """Read ``SECRET_KEY`` from the environment or fall back to a local dev key."""
    secret = os.environ.get("SECRET_KEY")
    if secret and secret.strip():
        return secret.strip()
    return DEFAULT_DEV_SECRET_KEY


class Config:
    """Base configuration shared across all environments."""

    SECRET_KEY: str = resolve_secret_key()
    WTF_CSRF_ENABLED: bool = True
    SESSION_COOKIE_HTTPONLY: bool = True
    SESSION_COOKIE_SAMESITE: str = "Lax"
    POLARITY_THRESHOLD: float = 0.05
    MAX_CONTENT_LENGTH: int = 1 * 1024 * 1024  # 1 MB limit for CSV uploads
    MAX_CSV_UPLOAD_BYTES: int = 1 * 1024 * 1024
    MAX_CSV_ROWS: int = 500
    UPLOAD_EXTENSIONS: frozenset[str] = frozenset({".csv"})
    SQLALCHEMY_DATABASE_URI: str = resolve_database_uri()
    SQLALCHEMY_TRACK_MODIFICATIONS: bool = False
    SQLALCHEMY_ENGINE_OPTIONS: dict[str, Any] = {"pool_pre_ping": True}
    HISTORY_PER_PAGE: int = 10
    TESTING: bool = False
    DEBUG: bool = False


class DevelopmentConfig(Config):
    """Local development configuration."""

    DEBUG: bool = True


class TestingConfig(Config):
    """Automated test suite configuration."""

    TESTING: bool = True
    SQLALCHEMY_DATABASE_URI: str = "sqlite:///:memory:"


class ProductionConfig(Config):
    """Production deployment configuration."""

    DEBUG: bool = False
    SESSION_COOKIE_SECURE: bool = True


CONFIG_MAP: dict[str, Type[Config]] = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(config_name: str | None = None) -> Type[Config]:
    """Return the configuration class matching ``config_name`` or ``FLASK_ENV``."""
    resolved = (config_name or os.environ.get("FLASK_ENV") or "development").lower()
    return CONFIG_MAP.get(resolved, DevelopmentConfig)
