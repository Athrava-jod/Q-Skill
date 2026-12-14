"""Dashboard metrics aggregation service scoped per user."""

from __future__ import annotations

from collections import defaultdict
from datetime import timezone
from typing import Any

from sqlalchemy import select

from moodlens.extensions import db
from moodlens.models import SentimentRecord
from moodlens.services.records import VALID_LABELS


def get_dashboard_metrics(user_id: int) -> dict[str, Any]:
    """Compute sentiment summary metrics and daily polarity trend for ``user_id``."""
    rows = db.session.execute(
        select(
            SentimentRecord.label,
            SentimentRecord.polarity,
            SentimentRecord.subjectivity,
            SentimentRecord.created_at,
        )
        .where(SentimentRecord.user_id == user_id)
        .order_by(SentimentRecord.created_at.asc(), SentimentRecord.id.asc())
    ).all()

    counts: dict[str, int] = {label: 0 for label in VALID_LABELS}
    total = len(rows)

    if total == 0:
        return {
            "total_analyses": 0,
            "counts": counts,
            "avg_polarity": 0.0,
            "avg_subjectivity": 0.0,
            "trend": {
                "labels": [],
                "values": [],
                "volumes": [],
            },
        }

    polarity_sum = 0.0
    subjectivity_sum = 0.0
    daily_polarities: dict[str, list[float]] = defaultdict(list)

    for label, polarity, subjectivity, created_at in rows:
        if label in counts:
            counts[label] += 1
        polarity_val = float(polarity)
        subjectivity_val = float(subjectivity)
        polarity_sum += polarity_val
        subjectivity_sum += subjectivity_val

        dt = created_at
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
        day_key = dt.date().isoformat()
        daily_polarities[day_key].append(polarity_val)

    trend_labels = list(daily_polarities.keys())
    trend_values = [
        round(sum(vals) / len(vals), 4) for vals in daily_polarities.values()
    ]
    trend_volumes = [len(vals) for vals in daily_polarities.values()]

    return {
        "total_analyses": total,
        "counts": counts,
        "avg_polarity": round(polarity_sum / total, 4),
        "avg_subjectivity": round(subjectivity_sum / total, 4),
        "trend": {
            "labels": trend_labels,
            "values": trend_values,
            "volumes": trend_volumes,
        },
    }
