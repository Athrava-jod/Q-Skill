"""Upload blueprint for batch CSV sentiment analysis and sanitized CSV export."""

from __future__ import annotations

from pathlib import Path
import re

from flask import Blueprint, Response, abort, current_app, render_template, request
from flask_login import current_user

from moodlens.services.csv_upload import (
    CsvValidationError,
    get_upload_batch,
    process_csv_upload,
)

upload_bp = Blueprint("upload", __name__, url_prefix="/upload")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_-]+")


@upload_bp.route("/", methods=["GET", "POST"])
def index():
    """Render the CSV upload page and process uploaded CSV files."""
    max_bytes = current_app.config.get("MAX_CSV_UPLOAD_BYTES", 1 * 1024 * 1024)
    max_rows = current_app.config.get("MAX_CSV_ROWS", 500)
    threshold = current_app.config.get("POLARITY_THRESHOLD", 0.05)

    if request.method == "POST":
        user_id = current_user.id if current_user.is_authenticated else None
        try:
            outcome = process_csv_upload(
                request.files.get("file"),
                max_bytes=max_bytes,
                max_rows=max_rows,
                threshold=threshold,
                user_id=user_id,
            )
        except CsvValidationError as exc:
            return (
                render_template(
                    "upload/index.html",
                    error=str(exc),
                    max_rows=max_rows,
                ),
                exc.status_code,
            )

        return render_template(
            "upload/index.html",
            batch_id=outcome["batch_id"],
            filename=outcome["filename"],
            summary=outcome["summary"],
            rows=outcome["rows"],
            max_rows=max_rows,
        )

    return render_template("upload/index.html", max_rows=max_rows)


@upload_bp.get("/<batch_id>/download")
def download(batch_id: str):
    """Download the formula-injection-protected CSV results for a processed batch."""
    user_id = current_user.id if current_user.is_authenticated else None
    batch = get_upload_batch(batch_id, user_id=user_id)
    if batch is None:
        abort(404)

    raw_stem = Path(batch.filename).stem
    safe_stem = _SAFE_STEM_RE.sub("-", raw_stem).strip("-_") or "results"
    download_name = f"{safe_stem}-sentiment.csv"

    return Response(
        batch.csv_content,
        mimetype="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{download_name}"',
        },
    )
