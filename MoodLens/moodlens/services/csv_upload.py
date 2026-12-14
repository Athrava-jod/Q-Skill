"""CSV batch sentiment analysis, validation, and formula-injection protection."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any
import uuid

from sqlalchemy import select
from werkzeug.datastructures import FileStorage

from moodlens.extensions import db
from moodlens.models import UploadBatch
from moodlens.services.records import VALID_LABELS
from moodlens.services.sentiment import analyze_sentiment

ALLOWED_CSV_MIMETYPES: frozenset[str] = frozenset(
    {
        "",
        "text/csv",
        "application/csv",
        "application/vnd.ms-excel",
        "text/plain",
        "application/octet-stream",
    }
)
FORMULA_PREFIXES: tuple[str, ...] = ("=", "+", "-", "@", "\t", "\r")


class CsvValidationError(ValueError):
    """Raised when an uploaded CSV file fails type, size, or schema checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize potential spreadsheet formula injection in exported CSV cells.

    Any string starting with ``=``, ``+``, ``-``, ``@``, tab, or carriage return
    (including after leading whitespace) is prefixed with a single quote ``'``.
    """
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return str(value)

    text = str(value)
    if text.startswith(FORMULA_PREFIXES) or text.lstrip(" \t\r\n").startswith(
        ("=", "+", "-", "@")
    ):
        return f"'{text}"
    return text


def _read_and_validate_csv_bytes(
    file_storage: FileStorage | None,
    *,
    max_bytes: int,
) -> tuple[str, str]:
    """Validate uploaded file presence, extension, MIME type, size, and UTF-8 decoding."""
    if file_storage is None or not file_storage.filename:
        raise CsvValidationError("Please select a CSV file to upload.", status_code=400)

    safe_name = Path(file_storage.filename).name
    if Path(safe_name).suffix.lower() != ".csv":
        raise CsvValidationError("Only .csv files are supported.", status_code=400)

    mimetype = (file_storage.mimetype or "").split(";", 1)[0].strip().lower()
    if mimetype not in ALLOWED_CSV_MIMETYPES:
        raise CsvValidationError("Invalid file type; expected a CSV file.", status_code=400)

    raw_bytes = file_storage.read(max_bytes + 1)
    if len(raw_bytes) == 0:
        raise CsvValidationError("Uploaded CSV file is empty.", status_code=400)
    if len(raw_bytes) > max_bytes:
        raise CsvValidationError("CSV file exceeds the 1 MB maximum size limit.", status_code=413)
    if b"\x00" in raw_bytes:
        raise CsvValidationError("Invalid binary content detected in CSV file.", status_code=400)

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CsvValidationError("CSV file must be valid UTF-8 text.", status_code=400) from exc

    return safe_name, decoded


def process_csv_upload(
    file_storage: FileStorage | None,
    *,
    max_bytes: int = 1 * 1024 * 1024,
    max_rows: int = 500,
    threshold: float = 0.05,
    user_id: int | None = None,
) -> dict[str, Any]:
    """Validate and analyze an uploaded CSV containing a ``text`` column.

    Returns a dictionary containing ``batch_id``, ``filename``, ``summary``,
    and ``rows``.
    """
    filename, decoded_text = _read_and_validate_csv_bytes(file_storage, max_bytes=max_bytes)

    reader = csv.DictReader(io.StringIO(decoded_text, newline=""))
    if not reader.fieldnames:
        raise CsvValidationError("CSV file must include a header row.", status_code=400)

    normalized_headers = {
        header.strip(): header for header in reader.fieldnames if isinstance(header, str)
    }
    if "text" not in normalized_headers:
        raise CsvValidationError('CSV file must contain a "text" column.', status_code=400)
    text_column_key = normalized_headers["text"]

    counts: dict[str, int] = {label: 0 for label in VALID_LABELS}
    rows: list[dict[str, Any]] = []
    polarity_sum = 0.0
    subjectivity_sum = 0.0
    analyzed_rows = 0
    skipped_rows = 0

    for idx, raw_row in enumerate(reader, start=1):
        if idx > max_rows:
            raise CsvValidationError(
                f"CSV file exceeds the maximum limit of {max_rows} rows.",
                status_code=400,
            )

        raw_text = raw_row.get(text_column_key)
        text_value = raw_text.strip() if isinstance(raw_text, str) else ""

        if not text_value:
            skipped_rows += 1
            rows.append(
                {
                    "row_number": idx,
                    "text": "",
                    "label": "Skipped",
                    "polarity": None,
                    "subjectivity": None,
                }
            )
            continue

        result = analyze_sentiment(text_value, threshold=threshold)
        analyzed_rows += 1
        counts[result.label] += 1
        polarity_sum += result.polarity
        subjectivity_sum += result.subjectivity

        rows.append(
            {
                "row_number": idx,
                "text": result.text,
                "label": result.label,
                "polarity": result.polarity,
                "subjectivity": result.subjectivity,
            }
        )

    total_rows = len(rows)
    if total_rows == 0:
        raise CsvValidationError("CSV file contains no data rows.", status_code=400)
    if analyzed_rows == 0:
        raise CsvValidationError('CSV file contains no non-empty values in the "text" column.', status_code=400)

    summary = {
        "total_rows": total_rows,
        "analyzed_rows": analyzed_rows,
        "skipped_rows": skipped_rows,
        "counts": counts,
        "avg_polarity": round(polarity_sum / analyzed_rows, 4),
        "avg_subjectivity": round(subjectivity_sum / analyzed_rows, 4),
    }

    csv_content = build_results_csv(rows)
    batch = UploadBatch(
        id=uuid.uuid4().hex,
        user_id=user_id,
        filename=filename,
        csv_content=csv_content,
    )
    db.session.add(batch)
    db.session.commit()

    return {
        "batch_id": batch.id,
        "filename": filename,
        "summary": summary,
        "rows": rows,
    }


def build_results_csv(rows: list[dict[str, Any]]) -> str:
    """Serialize batch sentiment results into a formula-injection-safe CSV string."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["row_number", "text", "label", "polarity", "subjectivity"])

    for row in rows:
        polarity_cell = f"{row['polarity']:.4f}" if row["polarity"] is not None else ""
        subjectivity_cell = (
            f"{row['subjectivity']:.4f}" if row["subjectivity"] is not None else ""
        )
        writer.writerow(
            [
                row["row_number"],
                sanitize_csv_cell(row["text"]),
                sanitize_csv_cell(row["label"]),
                polarity_cell,
                subjectivity_cell,
            ]
        )

    return output.getvalue()


def get_upload_batch(batch_id: str, *, user_id: int | None) -> UploadBatch | None:
    """Return an ``UploadBatch`` if it exists and is accessible to ``user_id``."""
    batch = db.session.scalar(select(UploadBatch).where(UploadBatch.id == batch_id))
    if batch is None:
        return None
    if batch.user_id is not None and batch.user_id != user_id:
        return None
    return batch
