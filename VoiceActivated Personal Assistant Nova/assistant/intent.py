"""Natural-language intent parsing, compound command splitting, and entity extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class IntentType(str, Enum):
    SET_REMINDER = "set_reminder"
    LIST_REMINDERS = "list_reminders"
    DELETE_REMINDER = "delete_reminder"
    CLEAR_REMINDERS = "clear_reminders"
    SNOOZE_REMINDER = "snooze_reminder"
    SET_TIMER = "set_timer"
    LIST_TIMERS = "list_timers"
    CANCEL_TIMER = "cancel_timer"
    ADD_NOTE = "add_note"
    LIST_NOTES = "list_notes"
    DELETE_NOTE = "delete_note"
    CLEAR_NOTES = "clear_notes"
    ADD_LIST_ITEM = "add_list_item"
    VIEW_LIST = "view_list"
    REMOVE_LIST_ITEM = "remove_list_item"
    CLEAR_LIST = "clear_list"
    WEATHER = "weather"
    NEWS = "news"
    CALCULATE = "calculate"
    CONVERT = "convert"
    WIKIPEDIA = "wikipedia"
    OPEN_APP = "open_app"
    WEB_SEARCH = "web_search"
    MEDIA_CONTROL = "media_control"
    SYSTEM_STATUS = "system_status"
    STOP_SPEAKING = "stop_speaking"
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
    entities: dict[str, str | int | float | bool] = field(default_factory=dict)


_TIME_ANCHOR_RE = re.compile(
    r"\b(?:"
    r"in\s+(?:\d+(?:\.\d+)?|a|an|half\s+an?)\s+(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)(?:\s+from\s+now)?"
    r"|(?:\d+(?:\.\d+)?|a|an)\s+(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)\s+from\s+now"
    r"|(?:every\s+(?:day|weekday|week|hour)|daily|weekly|hourly)(?:\s+at\s+\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?)?)?"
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

_COMPOUND_SPLIT_RE = re.compile(
    r"\s+(?:and\s+then|then|and)\s+(?="
    r"(?:remind|set|check|read|tell|what(?:'s|\s+is)|how(?:'s|\s+is)|open|launch|"
    r"search|play|pause|mute|turn|calculate|convert|add|show|list|cancel|delete|snooze)\b)",
    re.IGNORECASE,
)


def split_compound_commands(text: str) -> list[str]:
    """Split compound utterances into sequential commands while keeping item lists intact."""
    clean = text.strip()
    if not clean:
        return []
    parts = [p.strip(" ,.") for p in _COMPOUND_SPLIT_RE.split(clean) if p.strip(" ,.")]
    return parts or [clean]


class IntentParser:
    """Rule-based NLU parser tuned for spoken personal-assistant commands."""

    def parse(self, text: str) -> ParsedIntent:
        raw = text.strip()
        lower = re.sub(r"[?!.]+$", "", raw.lower()).strip()

        if not lower:
            return ParsedIntent(IntentType.UNKNOWN, raw)

        # 1. Stop speaking / Exit
        if re.fullmatch(
            r"(?:stop\s+(?:talking|speaking|reading)|be\s+quiet|quiet|silence)",
            lower,
        ):
            return ParsedIntent(IntentType.STOP_SPEAKING, raw)

        if re.fullmatch(
            r"(?:exit|quit|goodbye|bye|bye\s+bye|stop|stop\s+listening|shut\s+down|go\s+to\s+sleep|sleep)",
            lower,
        ):
            return ParsedIntent(IntentType.EXIT, raw)

        # 2. Timers
        if re.search(r"\b(?:list|show|check|how\s+much\s+time(?:\s+is)?\s+left)\b.*\btimers?\b", lower) or lower in {
            "timers",
            "my timers",
            "timer status",
        }:
            return ParsedIntent(IntentType.LIST_TIMERS, raw)

        cancel_timer_match = re.match(
            r"^(?:cancel|stop|delete|clear|remove)\s+(?:my\s+|the\s+)?(?:(?P<pos>last|latest|first|all)\s+)?timers?\s*(?P<target>.*)$",
            lower,
        )
        if cancel_timer_match:
            target = (cancel_timer_match.group("target") or "").strip()
            pos = (cancel_timer_match.group("pos") or "").strip()
            return ParsedIntent(
                IntentType.CANCEL_TIMER,
                raw,
                entities={"identifier": target or pos or "1"},
            )

        if re.search(r"\b(?:set|start|create|add)\s+(?:a\s+)?(?:[\w\s]{0,25}\s+)?timer\b", lower) or re.match(
            r"^timer\s+for\b", lower
        ):
            return self._parse_set_timer(raw)

        # 3. Snooze & Reminders
        snooze_match = re.match(
            r"^snooze(?:\s+(?:that|the\s+reminder|reminder))?(?:\s+for\s+(?P<dur>.+))?$",
            lower,
        )
        if snooze_match:
            dur = (snooze_match.group("dur") or "10 minutes").strip()
            return ParsedIntent(IntentType.SNOOZE_REMINDER, raw, entities={"duration": dur})

        if re.search(r"\b(?:clear|delete|remove)\s+(?:all\s+)?(?:my\s+)?reminders\b", lower):
            return ParsedIntent(IntentType.CLEAR_REMINDERS, raw)

        if re.search(
            r"\b(?:list|show|check|read|what\s+are|do\s+i\s+have\s+any)\b.*\breminders?\b",
            lower,
        ) or lower in {"reminders", "my reminders"}:
            return ParsedIntent(IntentType.LIST_REMINDERS, raw)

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

        if self._is_set_reminder(lower):
            task, time_expr, recurrence = self._extract_reminder_parts(raw)
            entities: dict[str, str | int | float | bool] = {}
            if task:
                entities["task"] = task
            if time_expr:
                entities["time_expr"] = time_expr
            if recurrence:
                entities["recurrence"] = recurrence
            return ParsedIntent(IntentType.SET_REMINDER, raw, entities=entities)

        # 4. Notes & Named Lists
        if re.search(r"\b(?:clear|delete|remove)\s+(?:all\s+)?(?:my\s+)?notes\b", lower):
            return ParsedIntent(IntentType.CLEAR_NOTES, raw)

        if re.search(r"\b(?:read|list|show|what\s+are)\b.*\bnotes\b", lower) or lower in {"notes", "my notes"}:
            return ParsedIntent(IntentType.LIST_NOTES, raw)

        del_note_match = re.match(
            r"^(?:delete|remove)\s+(?:my\s+)?(?:(?P<pos>last|latest)\s+)?note\s*(?P<target>.*)$",
            lower,
        )
        if del_note_match:
            target = (del_note_match.group("target") or "").strip()
            pos = (del_note_match.group("pos") or "").strip()
            target = re.sub(r"^(?:number|no\.?|#)\s*", "", target)
            return ParsedIntent(
                IntentType.DELETE_NOTE,
                raw,
                entities={"identifier": target or pos},
            )

        add_note_match = re.match(
            r"^(?:take|save|create|add|write)\s+(?:a\s+)?(?:quick\s+)?note(?:\s*[:\-]|\s+that|\s+saying)?\s+(?P<note>.+)$",
            raw.strip(),
            flags=re.IGNORECASE,
        )
        if add_note_match:
            return ParsedIntent(
                IntentType.ADD_NOTE,
                raw,
                entities={"text": add_note_match.group("note").strip()},
            )

        add_list_match = re.match(
            r"^add\s+(?P<items>.+?)\s+to\s+(?:my\s+|the\s+)?(?P<list_name>[\w\s]+?)\s+list$",
            raw.strip(),
            flags=re.IGNORECASE,
        )
        if add_list_match:
            return ParsedIntent(
                IntentType.ADD_LIST_ITEM,
                raw,
                entities={
                    "items": add_list_match.group("items").strip(),
                    "list_name": add_list_match.group("list_name").strip().lower(),
                },
            )

        rem_list_match = re.match(
            r"^(?:remove|delete)\s+(?P<item>.+?)\s+from\s+(?:my\s+|the\s+)?(?P<list_name>[\w\s]+?)\s+list$",
            raw.strip(),
            flags=re.IGNORECASE,
        )
        if rem_list_match:
            return ParsedIntent(
                IntentType.REMOVE_LIST_ITEM,
                raw,
                entities={
                    "item": rem_list_match.group("item").strip(),
                    "list_name": rem_list_match.group("list_name").strip().lower(),
                },
            )

        clear_list_match = re.match(
            r"^clear\s+(?:my\s+|the\s+)?(?P<list_name>[\w\s]+?)\s+list$",
            lower,
        )
        if clear_list_match:
            return ParsedIntent(
                IntentType.CLEAR_LIST,
                raw,
                entities={"list_name": clear_list_match.group("list_name").strip().lower()},
            )

        view_list_match = re.search(
            r"(?:what(?:'s|\s+is|\s+are)\s+on|read|show|list|check)\s+(?:my\s+|the\s+)?(?P<list_name>[\w\s]+?)\s+list$",
            lower,
        )
        if view_list_match:
            return ParsedIntent(
                IntentType.VIEW_LIST,
                raw,
                entities={"list_name": view_list_match.group("list_name").strip().lower()},
            )

        # 5. System & Media Controls & Web Search
        if re.search(r"\b(?:system\s+status|battery|cpu\s+usage|memory\s+usage|ram\s+usage)\b", lower):
            return ParsedIntent(IntentType.SYSTEM_STATUS, raw)

        media_intent = self._parse_media_control(lower)
        if media_intent is not None:
            return ParsedIntent(IntentType.MEDIA_CONTROL, raw, entities={"action": media_intent})

        search_match = re.match(
            r"^(?:search\s+(?P<engine>google|youtube)\s+for|google|youtube\s+search|search\s+for)\s+(?P<query>.+)$",
            raw.strip(),
            flags=re.IGNORECASE,
        )
        if search_match:
            engine = (search_match.group("engine") or ("youtube" if lower.startswith("youtube") else "google")).lower()
            return ParsedIntent(
                IntentType.WEB_SEARCH,
                raw,
                entities={
                    "engine": engine,
                    "query": search_match.group("query").strip().rstrip("?!."),
                },
            )

        open_match = re.match(
            r"^(?:open|launch|start)\s+(?P<app>.+)$",
            lower,
        )
        if open_match:
            return ParsedIntent(
                IntentType.OPEN_APP,
                raw,
                entities={"app": open_match.group("app").strip()},
            )

        # 6. Weather (including tomorrow & forecast)
        if any(
            kw in lower
            for kw in ("weather", "forecast", "temperature", "raining", "rain today", "rain tomorrow", "snowing")
        ) or re.match(r"^(?:how\s+about\s+tomorrow|what\s+about\s+tomorrow|and\s+in\s+[a-z\s]+)$", lower):
            return ParsedIntent(
                IntentType.WEATHER,
                raw,
                entities=self._extract_weather_entities(raw),
            )

        # 7. News
        if any(kw in lower for kw in ("news", "headlines", "briefing", "current events")):
            return ParsedIntent(
                IntentType.NEWS,
                raw,
                entities=self._extract_news_entities(raw),
            )

        # 8. Unit & Currency Conversions
        conv_match = re.match(
            r"^(?:convert\s+)?(?P<amount>\d+(?:\.\d+)?)\s+(?P<from_unit>[a-zA-Z/]+)\s+(?:to|into|in)\s+(?P<to_unit>[a-zA-Z/]+)$",
            lower,
        )
        if conv_match:
            return ParsedIntent(
                IntentType.CONVERT,
                raw,
                entities={
                    "amount": float(conv_match.group("amount")),
                    "from_unit": conv_match.group("from_unit"),
                    "to_unit": conv_match.group("to_unit"),
                },
            )

        # 9. Math / Calculator
        if self._is_math_query(lower):
            return ParsedIntent(IntentType.CALCULATE, raw, entities={"expr": raw})

        # 10. Time & Date
        if re.search(r"\b(?:what\s+time|current\s+time|tell\s+me\s+the\s+time)\b", lower) or lower == "time":
            return ParsedIntent(IntentType.TIME, raw)

        if re.search(
            r"\b(?:what(?:'s|\s+is)\s+(?:the|today'?s)\s+date|what\s+day\s+is\s+it|today'?s\s+date)\b",
            lower,
        ) or lower == "date":
            return ParsedIntent(IntentType.DATE, raw)

        # 11. Help / Greeting / Thanks
        if re.search(r"\b(?:help|what\s+can\s+you\s+do|capabilities|commands)\b", lower):
            return ParsedIntent(IntentType.HELP, raw)

        if re.fullmatch(
            r"(?:hi|hello|hey|good\s+morning|good\s+afternoon|good\s+evening|how\s+are\s+you)",
            lower,
        ):
            return ParsedIntent(IntentType.GREETING, raw)

        if re.fullmatch(r"(?:thanks|thank\s+you|thank\s+you\s+so\s+much|cheers)", lower):
            return ParsedIntent(IntentType.THANKS, raw)

        # 12. Wikipedia / Knowledge queries ("who is ...", "what is ...", "tell me about ...")
        wiki_match = re.match(
            r"^(?:who\s+(?:is|was)|what\s+(?:is|are|was|were)|tell\s+me\s+about|look\s+up|define)\s+(?P<topic>.+)$",
            lower,
        )
        if wiki_match:
            topic = wiki_match.group("topic").strip()
            topic = re.sub(r"^(?:a|an|the)\s+", "", topic)
            if topic:
                return ParsedIntent(IntentType.WIKIPEDIA, raw, entities={"topic": topic})

        return ParsedIntent(IntentType.UNKNOWN, raw)

    @staticmethod
    def _parse_set_timer(raw: str) -> ParsedIntent:
        lower = raw.lower()
        dur_match = re.search(
            r"(?:\bfor\s+)?(?P<dur>(?:\d+(?:\.\d+)?|a|an|half\s+an?)\s*(?:hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)(?:\s+(?:and\s+)?(?:\d+(?:\.\d+)?)\s*(?:minutes?|mins?|seconds?|secs?))?)",
            lower,
        )
        label_match = re.search(
            r"\b(?:set|start|create|add)\s+(?:a\s+)?(?:\d+\s+\w+\s+)?(?P<label>[a-zA-Z\s]{2,25}?)\s+timer\b",
            lower,
        )
        named_for = re.search(r"\btimer\s+for\s+(?P<label>[a-zA-Z][a-zA-Z\s]{1,25})\s+for\b", lower)
        label = "Timer"
        if named_for:
            label = named_for.group("label").strip().title()
        elif label_match:
            cand = label_match.group("label").strip()
            if cand and cand not in {"a", "the", "new", "countdown", "for"}:
                label = cand.title()

        entities: dict[str, str | int | float | bool] = {"label": label}
        if dur_match:
            entities["duration"] = dur_match.group("dur").strip()
        return ParsedIntent(IntentType.SET_TIMER, raw, entities=entities)

    @staticmethod
    def _parse_media_control(lower: str) -> str | None:
        if re.search(r"\b(?:volume\s+up|turn\s+(?:up\s+the\s+volume|the\s+volume\s+up)|louder)\b", lower):
            return "volume_up"
        if re.search(r"\b(?:volume\s+down|turn\s+(?:down\s+the\s+volume|the\s+volume\s+down)|quieter|softer)\b", lower):
            return "volume_down"
        if lower in {"mute", "mute audio", "mute volume", "unmute", "unmute audio"}:
            return "mute"
        if lower in {"play", "pause", "play pause", "resume", "pause music", "play music"}:
            return "play_pause"
        if lower in {"next", "next song", "next track", "skip", "skip track"}:
            return "next"
        if lower in {"previous", "previous song", "previous track", "last track"}:
            return "previous"
        return None

    @staticmethod
    def _is_set_reminder(lower: str) -> bool:
        return bool(
            re.match(r"^(?:please\s+)?remind\s+me\b", lower)
            or re.match(r"^(?:please\s+)?(?:set|create|add|schedule)\s+(?:a\s+)?(?:recurring\s+|daily\s+|weekly\s+)?reminder\b", lower)
        )

    @staticmethod
    def _extract_reminder_parts(raw: str) -> tuple[str, str, str]:
        cleaned = re.sub(
            r"^(?:please\s+)?(?:remind\s+me|(?:set|create|add|schedule)\s+(?:a\s+)?(?:recurring\s+|daily\s+|weekly\s+)?reminder)\b\s*",
            "",
            raw.strip(),
            flags=re.IGNORECASE,
        ).strip()
        cleaned = re.sub(r"[?!.]+$", "", cleaned).strip()

        recurrence = ""
        low = raw.lower()
        if "every weekday" in low or "weekdays" in low:
            recurrence = "weekdays"
        elif "every day" in low or "daily" in low:
            recurrence = "daily"
        elif "every week" in low or "weekly" in low:
            recurrence = "weekly"
        elif "every hour" in low or "hourly" in low:
            recurrence = "hourly"

        matches = list(_TIME_ANCHOR_RE.finditer(cleaned))
        if not matches:
            task = re.sub(r"^(?:to|about|for)\s+", "", cleaned, flags=re.IGNORECASE).strip()
            return task, "", recurrence

        if matches[0].start() <= 4:
            time_match = matches[0]
        else:
            time_match = matches[-1]

        time_expr = time_match.group(0).strip()
        task = (cleaned[: time_match.start()] + " " + cleaned[time_match.end() :]).strip()
        task = re.sub(r"^(?:for|to|about)\s+", "", task, flags=re.IGNORECASE)
        task = re.sub(r"\s+(?:for|at|on)$", "", task, flags=re.IGNORECASE).strip(" ,.-")
        task = re.sub(r"^to\s+", "", task, flags=re.IGNORECASE).strip()
        return task, time_expr, recurrence

    @staticmethod
    def _extract_weather_entities(raw: str) -> dict[str, str | int | float | bool]:
        entities: dict[str, str | int | float | bool] = {}
        cleaned = re.sub(r"[?!.]+$", "", raw.strip())
        low = cleaned.lower()

        if "tomorrow" in low:
            entities["days_ahead"] = 1
        elif "forecast" in low or "week" in low or "5 day" in low or "five day" in low:
            entities["include_forecast"] = True

        match = re.search(
            r"\b(?:in|for|at)\s+(?P<city>[A-Za-z][A-Za-z\s,.'-]{1,50})$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            city = match.group("city").strip()
            city = re.sub(
                r"\s+(?:today|tonight|tomorrow|this\s+week|right\s+now|now|please)$",
                "",
                city,
                flags=re.IGNORECASE,
            ).strip(" ,.")
            if city:
                entities["city"] = city
        return entities

    @staticmethod
    def _extract_news_entities(raw: str) -> dict[str, str | int | float | bool]:
        entities: dict[str, str | int | float | bool] = {}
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

    @staticmethod
    def _is_math_query(lower: str) -> bool:
        if re.search(r"\b(?:calculate|compute|evaluate|solve)\b", lower):
            return True
        if re.search(r"\d+(?:\.\d+)?\s*(?:%|percent)\s+of\s+\d+", lower):
            return True
        if re.search(r"\d\s*(?:[+\-*/^]|plus|minus|times|multiplied\s+by|divided\s+by)\s*\d", lower):
            return True
        if "square root of" in lower:
            return True
        return False

