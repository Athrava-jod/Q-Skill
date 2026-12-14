"""WSGI and CLI entrypoint for MoodLens."""

from __future__ import annotations

import os

from moodlens import create_app

app = create_app(os.environ.get("FLASK_ENV"))

if __name__ == "__main__":
    app.run(debug=app.config.get("DEBUG", False))
