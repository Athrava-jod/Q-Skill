"""Sentiment analysis domain service powered by TextBlob."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from textblob import TextBlob


@dataclass(frozen=True)
class SentimentResult:
    """Structured outcome of a TextBlob sentiment evaluation."""

    text: str
    label: str
    polarity: float
    subjectivity: float

    def to_dict(self) -> dict[str, str | float]:
        """Serialize the sentiment result into a JSON-compatible dictionary."""
        return asdict(self)


def classify_polarity(polarity: float, threshold: float = 0.05) -> str:
    """Map a numeric polarity score in [-1.0, 1.0] to a sentiment label."""
    if polarity > threshold:
        return "Positive"
    if polarity < -threshold:
        return "Negative"
    return "Neutral"


def analyze_sentiment(text: str, threshold: float = 0.05) -> SentimentResult:
    """Analyze sentiment of ``text`` and return polarity, subjectivity, and label.

    Raises:
        ValueError: If ``text`` is not a non-empty string after stripping whitespace.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter some text to analyze.")

    cleaned_text = text.strip()
    sentiment = TextBlob(cleaned_text).sentiment
    polarity = round(float(sentiment.polarity), 4)
    subjectivity = round(float(sentiment.subjectivity), 4)
    label = classify_polarity(polarity, threshold=threshold)

    return SentimentResult(
        text=cleaned_text,
        label=label,
        polarity=polarity,
        subjectivity=subjectivity,
    )
