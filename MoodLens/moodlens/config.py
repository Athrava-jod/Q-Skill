"""Application configuration classes for MoodLens."""

from __future__ import annotations

import os
from typing import Type


class Config:
    """Base configuration shared across all environments."""

    SECRET_KEY: str = os.environ.get("SECRET_KEY", "dev-moodlens-secret-key")
    POLARITY_THRESHOLD: float = 0.05
    MAX_CONTENT_LENGTH: int = 5 * 1024 * 1024  # 5 MB limit for future CSV uploads
    UPLOAD_EXTENSIONS: frozenset[str] = frozenset({".csv"})
    TESTING: bool = False
    DEBUG: bool = False


class DevelopmentConfig(Config):
    """Local development configuration."""

    DEBUG: bool = True


class TestingConfig(Config):
    """Automated test suite configuration."""

    TESTING: bool = True


class ProductionConfig(Config):
    """Production deployment configuration."""

    DEBUG: bool = False


CONFIG_MAP: dict[str, Type[Config]] = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


def get_config(config_name: str | None = None) -> Type[Config]:
    """Return the configuration class matching ``config_name`` or ``FLASK_ENV``."""
    resolved = (config_name or os.environ.get("FLASK_ENV") or "development").lower()
    return CONFIG_MAP.get(resolved, DevelopmentConfig)
