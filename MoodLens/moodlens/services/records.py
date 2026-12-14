"""Database persistence and query helpers for SentimentRecord."""

from __future__ import annotations

from flask import abort
from flask_sqlalchemy.pagination import Pagination
from sqlalchemy import select

from moodlens.extensions import db
from moodlens.models import SentimentRecord
from moodlens.services.sentiment import SentimentResult, analyze_sentiment

VALID_LABELS: tuple[str, ...] = ("Positive", "Neutral", "Negative")
_LABEL_LOOKUP: dict[str, str] = {label.lower(): label for label in VALID_LABELS}


def normalize_label_filter(label: str | None) -> str | None:
    """Normalize a label query parameter to a canonical sentiment label or None."""
    if not label:
        return None
    return _LABEL_LOOKUP.get(label.strip().lower())


def save_sentiment_record(
    result: SentimentResult,
    user_id: int | None = None,
) -> SentimentRecord:
    """Persist a ``SentimentResult`` into the database and return the saved record."""
    record = SentimentRecord(
        user_id=user_id,
        text=result.text,
        label=result.label,
        polarity=result.polarity,
        subjectivity=result.subjectivity,
    )
    db.session.add(record)
    db.session.commit()
    return record


def analyze_and_save(
    text: str,
    threshold: float = 0.05,
    user_id: int | None = None,
) -> SentimentRecord:
    """Run sentiment analysis on ``text`` and persist the resulting record."""
    result = analyze_sentiment(text, threshold=threshold)
    return save_sentiment_record(result, user_id=user_id)


def query_sentiment_records(
    *,
    user_id: int,
    label: str | None = None,
    search: str | None = None,
    page: int = 1,
    per_page: int = 10,
) -> tuple[Pagination, str | None, str]:
    """Return paginated ``SentimentRecord`` results owned by ``user_id``."""
    active_label = normalize_label_filter(label)
    cleaned_search = (search or "").strip()

    stmt = select(SentimentRecord).where(SentimentRecord.user_id == user_id)
    if active_label:
        stmt = stmt.where(SentimentRecord.label == active_label)
    if cleaned_search:
        stmt = stmt.where(SentimentRecord.text.ilike(f"%{cleaned_search}%"))

    stmt = stmt.order_by(SentimentRecord.created_at.desc(), SentimentRecord.id.desc())
    pagination = db.paginate(stmt, page=max(page, 1), per_page=max(per_page, 1), error_out=False)
    return pagination, active_label, cleaned_search


def delete_sentiment_record(record_id: int, *, user_id: int) -> SentimentRecord:
    """Delete a ``SentimentRecord`` owned by ``user_id`` or abort with 404."""
    record = db.session.scalar(
        select(SentimentRecord).where(
            SentimentRecord.id == record_id,
            SentimentRecord.user_id == user_id,
        )
    )
    if record is None:
        abort(404)

    db.session.delete(record)
    db.session.commit()
    return record
