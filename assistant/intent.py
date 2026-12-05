"""Natural-language intent parsing and entity extraction for voice commands."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class IntentType(str, Enum):
    SET_REMINDER = "set_reminder"
    LIST_REMINDERS = "list_reminders"
    DELETE_REMINDER = "delete_reminder"
    CLEAR_REMINDERS = "clear_reminders"
    WEATHER = "weather"
    NEWS = "news"
    TIME = "time"
    DATE = "date"
    HELP = "help"
    GREETING = "greeting"
    THANKS = "thanks"
    EXIT = "exit"
    UNKNOWN = "unknown"


@dataclass
class ParsedIntent:
    """Structured result of intent recognition."""

    intent: IntentType
    raw_text: str
    entities: dict[str, str | int] = field(default_factory=dict)


_TIME_ANCHOR_RE = re.compile(
    r"\b(?:"
    r"in\s+(?:\d+(?:\.\d+)?|a|an|half\s+an?)\s+(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)(?:\s+from\s+now)?"
    r"|(?:\d+(?:\.\d+)?|a|an)\s+(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)\s+from\s+now"
    r"|(?:tomorrow|today|tonight)(?:\s+(?:morning|afternoon|evening|night))?(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?)?"
    r"|next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month)(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?)?"
    r"|on\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|\w+\s+\d{1,2})(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?)?"
    r"|at\s+\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?"
    r")\b",
    re.IGNORECASE,
)

_NEWS_CATEGORIES = (
    "general",
    "top",
    "world",
    "technology",
    "tech",
    "business",
    "science",
    "health",
    "sports",
    "sport",
)


class IntentParser:
    """Rule-based NLU parser tuned for spoken personal-assistant commands."""

    def parse(self, text: str) -> ParsedIntent:
        raw = text.strip()
        lower = re.sub(r"[?!.]+$", "", raw.lower()).strip()

        if not lower:
            return ParsedIntent(IntentType.UNKNOWN, raw)

        # 1. Exit / Stop
        if re.fullmatch(
            r"(?:exit|quit|goodbye|bye|bye bye|stop|stop listening|shut down|go to sleep|sleep)",
            lower,
        ):
            return ParsedIntent(IntentType.EXIT, raw)

        # 2. Clear all reminders
        if re.search(r"\b(?:clear|delete|remove)\s+(?:all\s+)?(?:my\s+)?reminders\b", lower):
            return ParsedIntent(IntentType.CLEAR_REMINDERS, raw)

        # 3. List reminders
        if re.search(
            r"\b(?:list|show|check|read|what\s+are|do\s+i\s+have\s+any)\b.*\breminders?\b",
            lower,
        ) or lower in {"reminders", "my reminders"}:
            return ParsedIntent(IntentType.LIST_REMINDERS, raw)

        # 4. Delete specific reminder
        del_match = re.match(
            r"^(?:cancel|delete|remove)\s+(?:my\s+)?(?:(?P<pos>last|latest|first)\s+)?reminder\s*(?P<target>.*)$",
            lower,
        )
        if del_match:
            pos = (del_match.group("pos") or "").strip()
            target = (del_match.group("target") or "").strip()
            target = re.sub(r"^(?:number|no\.?|#)\s*", "", target)
            identifier = target or pos
            return ParsedIntent(
                IntentType.DELETE_REMINDER,
                raw,
                entities={"identifier": identifier} if identifier else {},
            )

        # 5. Set reminder
        if self._is_set_reminder(lower):
            task, time_expr = self._extract_reminder_parts(raw)
            entities: dict[str, str | int] = {}
            if task:
                entities["task"] = task
            if time_expr:
                entities["time_expr"] = time_expr
            return ParsedIntent(IntentType.SET_REMINDER, raw, entities=entities)

        # 6. Weather
        if any(
            kw in lower
            for kw in ("weather", "forecast", "temperature", "raining", "rain today", "snowing")
        ):
            city = self._extract_weather_city(raw)
            entities = {"city": city} if city else {}
            return ParsedIntent(IntentType.WEATHER, raw, entities=entities)

        # 7. News
        if any(kw in lower for kw in ("news", "headlines", "briefing", "current events")):
            return ParsedIntent(
                IntentType.NEWS,
                raw,
                entities=self._extract_news_entities(raw),
            )

        # 8. Time & Date
        if re.search(r"\b(?:what\s+time|current\s+time|tell\s+me\s+the\s+time)\b", lower) or lower == "time":
            return ParsedIntent(IntentType.TIME, raw)

        if re.search(
            r"\b(?:what(?:'s|\s+is)\s+(?:the|today'?s)\s+date|what\s+day\s+is\s+it|today'?s\s+date)\b",
            lower,
        ) or lower == "date":
            return ParsedIntent(IntentType.DATE, raw)

        # 9. Help / Greeting / Thanks
        if re.search(r"\b(?:help|what\s+can\s+you\s+do|capabilities|commands)\b", lower):
            return ParsedIntent(IntentType.HELP, raw)

        if re.fullmatch(
            r"(?:hi|hello|hey|good\s+morning|good\s+afternoon|good\s+evening|how\s+are\s+you)",
            lower,
        ):
            return ParsedIntent(IntentType.GREETING, raw)

        if re.fullmatch(r"(?:thanks|thank\s+you|thank\s+you\s+so\s+much|cheers)", lower):
            return ParsedIntent(IntentType.THANKS, raw)

        return ParsedIntent(IntentType.UNKNOWN, raw)

    @staticmethod
    def _is_set_reminder(lower: str) -> bool:
        return bool(
            re.match(r"^(?:please\s+)?remind\s+me\b", lower)
            or re.match(r"^(?:please\s+)?(?:set|create|add|schedule)\s+(?:a\s+)?reminder\b", lower)
        )

    @staticmethod
    def _extract_reminder_parts(raw: str) -> tuple[str, str]:
        cleaned = re.sub(
            r"^(?:please\s+)?(?:remind\s+me|(?:set|create|add|schedule)\s+(?:a\s+)?reminder)\b\s*",
            "",
            raw.strip(),
            flags=re.IGNORECASE,
        ).strip()
        cleaned = re.sub(r"[?!.]+$", "", cleaned).strip()

        # Find all time anchors in the remaining phrase; use the match that best splits task/time.
        matches = list(_TIME_ANCHOR_RE.finditer(cleaned))
        if not matches:
            task = re.sub(r"^(?:to|about|for)\s+", "", cleaned, flags=re.IGNORECASE).strip()
            return task, ""

        # Prefer the first time anchor if it's at the start ("in 10 minutes to call mom"),
        # otherwise take the last time anchor ("call mom tomorrow at 9 am").
        if matches[0].start() <= 4:
            time_match = matches[0]
            time_expr = time_match.group(0).strip()
            task = (cleaned[: time_match.start()] + " " + cleaned[time_match.end() :]).strip()
        else:
            time_match = matches[-1]
            time_expr = time_match.group(0).strip()
            task = (cleaned[: time_match.start()] + " " + cleaned[time_match.end() :]).strip()

        task = re.sub(r"^(?:for|to|about)\s+", "", task, flags=re.IGNORECASE)
        task = re.sub(r"\s+(?:for|at|on)$", "", task, flags=re.IGNORECASE).strip(" ,.-")
        task = re.sub(r"^to\s+", "", task, flags=re.IGNORECASE).strip()
        return task, time_expr

    @staticmethod
    def _extract_weather_city(raw: str) -> str:
        cleaned = re.sub(r"[?!.]+$", "", raw.strip())
        match = re.search(
            r"\b(?:in|for|at)\s+(?P<city>[A-Za-z][A-Za-z\s,.'-]{1,50})$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if not match:
            return ""
        city = match.group("city").strip()
        city = re.sub(
            r"\s+(?:today|tonight|tomorrow|right\s+now|now|please)$",
            "",
            city,
            flags=re.IGNORECASE,
        ).strip(" ,.")
        return city

    @staticmethod
    def _extract_news_entities(raw: str) -> dict[str, str | int]:
        entities: dict[str, str | int] = {}
        lower = re.sub(r"[?!.]+$", "", raw.lower()).strip()

        count_match = re.search(r"\b(\d{1,2})\s+(?:\w+\s+)?(?:news|headlines?|articles?|stories)\b", lower)
        if count_match:
            entities["count"] = max(1, min(10, int(count_match.group(1))))

        topic_match = re.search(
            r"\b(?:news|headlines?|articles?|stories)\s+(?:about|on|regarding|for)\s+(?P<topic>.+)$",
            lower,
        )
        if topic_match:
            topic = topic_match.group("topic").strip()
            if topic:
                entities["topic"] = topic
                return entities

        for cat in _NEWS_CATEGORIES:
            if re.search(rf"\b{re.escape(cat)}\b", lower):
                entities["category"] = cat
                break

        return entities
