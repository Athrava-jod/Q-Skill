"""SQLAlchemy ORM models for MoodLens."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from moodlens.extensions import db


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class SentimentRecord(db.Model):
    """Persisted sentiment analysis result."""

    __tablename__ = "sentiment_records"

    id: Mapped[int] = mapped_column(primary_key=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    label: Mapped[str] = mapped_column(String(20), nullable=False, index=True)
    polarity: Mapped[float] = mapped_column(Float, nullable=False)
    subjectivity: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        index=True,
    )

    def to_dict(self) -> dict[str, int | str | float]:
        """Serialize this record into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "text": self.text,
            "label": self.label,
            "polarity": self.polarity,
            "subjectivity": self.subjectivity,
            "created_at": self.created_at.isoformat(),
        }
