"""News briefing service using public RSS feeds."""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from urllib.parse import quote_plus

import feedparser
import requests


class NewsError(RuntimeError):
    """Raised when news headlines cannot be retrieved."""


_CATEGORY_FEEDS: dict[str, str] = {
    "general": "https://feeds.bbci.co.uk/news/rss.xml",
    "top": "https://feeds.bbci.co.uk/news/rss.xml",
    "world": "https://feeds.bbci.co.uk/news/world/rss.xml",
    "technology": "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "tech": "https://feeds.bbci.co.uk/news/technology/rss.xml",
    "business": "https://feeds.bbci.co.uk/news/business/rss.xml",
    "science": "https://feeds.bbci.co.uk/news/science_and_environment/rss.xml",
    "health": "https://feeds.bbci.co.uk/news/health/rss.xml",
    "sports": "https://feeds.bbci.co.uk/sport/rss.xml",
    "sport": "https://feeds.bbci.co.uk/sport/rss.xml",
}

_GOOGLE_TOPIC_SEARCH_URL = (
    "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
)

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(raw: str | None) -> str:
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    stripped = _HTML_TAG_RE.sub(" ", unescaped)
    return _WHITESPACE_RE.sub(" ", stripped).strip()


@dataclass
class NewsArticle:
    """Represents a single news headline item."""

    title: str
    summary: str = ""
    source: str = ""
    link: str = ""

    def to_speech(self, index: int) -> str:
        if self.summary and self.summary.lower() != self.title.lower():
            return f"Headline {index}: {self.title}. {self.summary}"
        return f"Headline {index}: {self.title}."


class NewsService:
    """Fetches and formats news headlines from public RSS feeds."""

    def __init__(
        self,
        default_category: str = "general",
        default_count: int = 3,
        timeout: float = 10.0,
        session: requests.Session | None = None,
    ) -> None:
        self.default_category = default_category.lower()
        self.default_count = max(1, default_count)
        self.timeout = timeout
        self.session = session or requests.Session()

    def get_headlines(
        self,
        category: str | None = None,
        topic: str | None = None,
        limit: int | None = None,
    ) -> tuple[str, list[NewsArticle]]:
        """Fetch top headlines for a category or search topic."""
        count = max(1, min(10, limit or self.default_count))

        if topic and topic.strip():
            clean_topic = topic.strip()
            url = _GOOGLE_TOPIC_SEARCH_URL.format(query=quote_plus(clean_topic))
            label = f"news about {clean_topic}"
        else:
            cat = (category or self.default_category).lower().strip()
            url = _CATEGORY_FEEDS.get(cat)
            if url is None:
                url = _GOOGLE_TOPIC_SEARCH_URL.format(query=quote_plus(cat))
                label = f"{cat} news"
            else:
                label = "top news" if cat in {"general", "top"} else f"{cat} news"

        try:
            resp = self.session.get(
                url,
                headers={"User-Agent": "VoicePersonalAssistant/1.0"},
                timeout=self.timeout,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise NewsError(f"Failed to fetch news feed: {exc}") from exc

        parsed = feedparser.parse(resp.content)
        entries = getattr(parsed, "entries", []) or []
        if not entries:
            raise NewsError(f"No articles were found for {label}.")

        feed_title = _clean_text(getattr(parsed.feed, "title", ""))
        articles: list[NewsArticle] = []
        for entry in entries[:count]:
            title = _clean_text(entry.get("title", ""))
            if not title:
                continue
            summary = _clean_text(entry.get("summary") or entry.get("description") or "")
            # Google News RSS summaries often repeat the title + publisher; avoid duplication.
            if title in summary and len(summary) < len(title) + 45:
                summary = ""
            source_obj = entry.get("source")
            source_name = (
                _clean_text(source_obj.get("title"))
                if isinstance(source_obj, dict)
                else feed_title
            )
            articles.append(
                NewsArticle(
                    title=title,
                    summary=summary,
                    source=source_name,
                    link=str(entry.get("link", "")),
                )
            )

        if not articles:
            raise NewsError(f"No readable articles were returned for {label}.")
        return label, articles

    @staticmethod
    def format_briefing(label: str, articles: list[NewsArticle]) -> str:
        """Create a spoken news briefing from a list of articles."""
        intro = f"Here are the latest {label} headlines."
        body = " ".join(article.to_speech(idx) for idx, article in enumerate(articles, start=1))
        return f"{intro} {body}"
