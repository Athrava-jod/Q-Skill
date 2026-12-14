"""Persistent reminders with natural-language scheduling, recurrence, snooze, and background notifications."""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

import dateparser

logger = logging.getLogger(__name__)

_RELATIVE_DURATION_RE = re.compile(
    r"^(?:in\s+)?(?P<amount>\d+(?:\.\d+)?|a|an|half\s+an?)\s+"
    r"(?P<unit>seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)"
    r"(?:\s+from\s+now)?$",
    re.IGNORECASE,
)

_UNIT_SECONDS = {
    "second": 1,
    "seconds": 1,
    "sec": 1,
    "secs": 1,
    "minute": 60,
    "minutes": 60,
    "min": 60,
    "mins": 60,
    "hour": 3600,
    "hours": 3600,
    "hr": 3600,
    "hrs": 3600,
    "day": 86400,
    "days": 86400,
}

VALID_RECURRENCES = {"hourly", "daily", "weekdays", "weekly"}


@dataclass
class Reminder:
    """Represents a single scheduled reminder."""

    id: str
    text: str
    remind_at: str  # ISO-8601 timestamp
    created_at: str  # ISO-8601 timestamp
    completed: bool = False
    notified: bool = False
    recurrence: str | None = None

    @property
    def remind_at_dt(self) -> datetime:
        return datetime.fromisoformat(self.remind_at)

    def format_time(self) -> str:
        dt = self.remind_at_dt.astimezone()
        base = dt.strftime("%I:%M %p on %b %d, %Y").lstrip("0")
        if self.recurrence:
            return f"{base} ({self.recurrence})"
        return base


def _next_occurrence(current_dt: datetime, recurrence: str) -> datetime | None:
    rec = recurrence.lower().strip()
    if rec == "hourly":
        return current_dt + timedelta(hours=1)
    if rec == "daily":
        return current_dt + timedelta(days=1)
    if rec == "weekly":
        return current_dt + timedelta(weeks=1)
    if rec == "weekdays":
        nxt = current_dt + timedelta(days=1)
        while nxt.weekday() >= 5:  # 5=Saturday, 6=Sunday
            nxt += timedelta(days=1)
        return nxt
    return None


def parse_reminder_time(
    time_expr: str,
    now: datetime | None = None,
) -> datetime | None:
    """Parse a natural-language date/time string into a timezone-aware datetime."""
    cleaned = re.sub(r"^(?:for|at|on|every\s+day\s+at|daily\s+at|every\s+weekday\s+at|weekdays\s+at|every\s+week\s+at|weekly\s+at)\s+", "", time_expr.strip(), flags=re.IGNORECASE)
    if not cleaned:
        return None

    ref_now = now or datetime.now().astimezone()
    if ref_now.tzinfo is None:
        ref_now = ref_now.astimezone()

    rel_match = _RELATIVE_DURATION_RE.match(cleaned)
    if rel_match:
        raw_amount = rel_match.group("amount").lower()
        if raw_amount in {"a", "an"}:
            amount = 1.0
        elif raw_amount.startswith("half"):
            amount = 0.5
        else:
            amount = float(raw_amount)
        unit = rel_match.group("unit").lower()
        seconds = amount * _UNIT_SECONDS[unit]
        return ref_now + timedelta(seconds=seconds)

    naive_ref = ref_now.replace(tzinfo=None)
    parsed = dateparser.parse(
        cleaned,
        settings={
            "PREFER_DATES_FROM": "future",
            "RELATIVE_BASE": naive_ref,
        },
    )
    if parsed is None:
        return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ref_now.tzinfo)
    else:
        parsed = parsed.astimezone(ref_now.tzinfo)

    if parsed <= ref_now and not any(
        kw in cleaned.lower() for kw in ("yesterday", "last ", "ago")
    ):
        if ref_now - parsed < timedelta(hours=24):
            parsed += timedelta(days=1)

    return parsed


class ReminderManager:
    """Thread-safe JSON-backed manager for creating, listing, snoozing, and firing reminders."""

    def __init__(self, storage_path: str | Path = "data/reminders.json") -> None:
        self.storage_path = Path(storage_path)
        self._lock = threading.RLock()
        self._reminders: list[Reminder] = []
        self.last_fired: Reminder | None = None
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.storage_path.exists():
                self._reminders = []
                return
            try:
                raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
                self._reminders = [Reminder(**item) for item in raw]
            except Exception as exc:
                logger.warning("Failed to load reminders from %s: %s", self.storage_path, exc)
                self._reminders = []

    def _save(self) -> None:
        with self._lock:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.storage_path.with_suffix(".tmp")
            payload = [asdict(r) for r in self._reminders]
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_path.replace(self.storage_path)

    def add_reminder(
        self,
        text: str,
        remind_at: datetime,
        now: datetime | None = None,
        recurrence: str | None = None,
    ) -> Reminder:
        """Create and persist a new reminder (optionally recurring)."""
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Reminder description cannot be empty.")

        clean_rec = recurrence.lower().strip() if recurrence else None
        if clean_rec and clean_rec not in VALID_RECURRENCES:
            raise ValueError(f"Unsupported recurrence '{recurrence}'.")

        ref_now = now or datetime.now().astimezone()
        if remind_at.tzinfo is None:
            remind_at = remind_at.replace(tzinfo=ref_now.tzinfo)

        reminder = Reminder(
            id=uuid.uuid4().hex[:8],
            text=clean_text,
            remind_at=remind_at.isoformat(),
            created_at=ref_now.isoformat(),
            recurrence=clean_rec,
        )
        with self._lock:
            self._reminders.append(reminder)
            self._save()
        return reminder

    def add_from_text(
        self,
        task_text: str,
        time_expr: str,
        now: datetime | None = None,
        recurrence: str | None = None,
    ) -> Reminder:
        """Parse a natural-language time expression and schedule a reminder."""
        remind_at = parse_reminder_time(time_expr, now=now)
        if remind_at is None:
            raise ValueError(f"Could not understand the reminder time: '{time_expr}'.")
        return self.add_reminder(task_text, remind_at, now=now, recurrence=recurrence)

    def list_reminders(self, include_completed: bool = False) -> list[Reminder]:
        """Return reminders sorted chronologically by scheduled time."""
        with self._lock:
            items = [
                r for r in self._reminders if include_completed or not r.completed
            ]
            return sorted(items, key=lambda r: r.remind_at_dt)

    def delete_reminder(self, identifier: str) -> Reminder | None:
        """Delete an active reminder by 1-based list index, ID prefix, or text match."""
        query = identifier.strip()
        if not query:
            return None

        with self._lock:
            active = self.list_reminders(include_completed=False)
            target: Reminder | None = None

            if query.isdigit():
                idx = int(query) - 1
                if 0 <= idx < len(active):
                    target = active[idx]
            elif query.lower() in {"last", "latest"} and active:
                target = active[-1]
            elif query.lower() == "first" and active:
                target = active[0]

            if target is None:
                lower_q = query.lower()
                for rem in active:
                    if rem.id.lower().startswith(lower_q) or lower_q in rem.text.lower():
                        target = rem
                        break

            if target is None:
                return None

            self._reminders = [r for r in self._reminders if r.id != target.id]
            self._save()
            return target

    def clear_reminders(self) -> int:
        """Remove all active reminders and return the number cleared."""
        with self._lock:
            active_ids = {r.id for r in self._reminders if not r.completed}
            self._reminders = [r for r in self._reminders if r.id not in active_ids]
            self._save()
            return len(active_ids)

    def snooze_last(self, minutes: float = 10.0, now: datetime | None = None) -> Reminder | None:
        """Reschedule the most recently fired reminder by `minutes`."""
        with self._lock:
            if self.last_fired is None:
                return None
            ref_now = now or datetime.now().astimezone()
            if ref_now.tzinfo is None:
                ref_now = ref_now.astimezone()
            snoozed = self.add_reminder(
                text=self.last_fired.text,
                remind_at=ref_now + timedelta(minutes=minutes),
                now=ref_now,
            )
            return snoozed

    def get_due_reminders(self, now: datetime | None = None) -> list[Reminder]:
        """Return and mark due reminders, rescheduling recurring ones automatically."""
        ref_now = now or datetime.now().astimezone()
        if ref_now.tzinfo is None:
            ref_now = ref_now.astimezone()

        due: list[Reminder] = []
        with self._lock:
            changed = False
            new_occurrences: list[Reminder] = []
            for rem in self._reminders:
                if not rem.completed and not rem.notified and rem.remind_at_dt <= ref_now:
                    rem.notified = True
                    rem.completed = True
                    due.append(rem)
                    self.last_fired = rem
                    changed = True
                    if rem.recurrence:
                        next_dt = _next_occurrence(rem.remind_at_dt, rem.recurrence)
                        if next_dt is not None:
                            while next_dt <= ref_now:
                                nxt = _next_occurrence(next_dt, rem.recurrence)
                                if nxt is None:
                                    break
                                next_dt = nxt
                            new_occurrences.append(
                                Reminder(
                                    id=uuid.uuid4().hex[:8],
                                    text=rem.text,
                                    remind_at=next_dt.isoformat(),
                                    created_at=ref_now.isoformat(),
                                    recurrence=rem.recurrence,
                                )
                            )
            if new_occurrences:
                self._reminders.extend(new_occurrences)
            if changed:
                self._save()
        return due


class ReminderScheduler:
    """Background daemon polling ReminderManager for due reminders."""

    def __init__(
        self,
        manager: ReminderManager,
        on_due: Callable[[Reminder], None],
        poll_interval: float = 0.5,
    ) -> None:
        self.manager = manager
        self.on_due = on_due
        self.poll_interval = max(0.2, poll_interval)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="reminder-scheduler",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.wait(self.poll_interval):
            try:
                for rem in self.manager.get_due_reminders():
                    self.on_due(rem)
            except Exception as exc:
                logger.exception("Error while checking due reminders: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
