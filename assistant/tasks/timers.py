"""Countdown timers with natural-language duration parsing and background alerts."""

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

logger = logging.getLogger(__name__)

_DURATION_PART_RE = re.compile(
    r"(?P<amount>\d+(?:\.\d+)?|a|an|half\s+an?)\s*"
    r"(?P<unit>hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b",
    re.IGNORECASE,
)

_UNIT_MULTIPLIER = {
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
}


def parse_duration_seconds(expr: str) -> float | None:
    """Parse durations like '5 minutes', '1 hour and 30 minutes', '45 seconds'."""
    matches = list(_DURATION_PART_RE.finditer(expr.strip()))
    if not matches:
        return None
    total = 0.0
    for match in matches:
        raw_amount = match.group("amount").lower()
        if raw_amount in {"a", "an"}:
            amount = 1.0
        elif raw_amount.startswith("half"):
            amount = 0.5
        else:
            amount = float(raw_amount)
        unit = match.group("unit").lower()
        total += amount * _UNIT_MULTIPLIER[unit]
    return total if total > 0 else None


def format_duration(seconds: float) -> str:
    """Format a duration in seconds into natural spoken words."""
    total_secs = max(0, int(round(seconds)))
    hours, rem = divmod(total_secs, 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} {'hour' if hours == 1 else 'hours'}")
    if minutes:
        parts.append(f"{minutes} {'minute' if minutes == 1 else 'minutes'}")
    if secs or not parts:
        parts.append(f"{secs} {'second' if secs == 1 else 'seconds'}")
    if len(parts) > 1:
        return ", ".join(parts[:-1]) + f" and {parts[-1]}"
    return parts[0]


@dataclass
class Timer:
    """Represents a countdown timer."""

    id: str
    label: str
    duration_seconds: float
    ends_at: str
    created_at: str
    completed: bool = False
    notified: bool = False

    @property
    def ends_at_dt(self) -> datetime:
        return datetime.fromisoformat(self.ends_at)

    def remaining_seconds(self, now: datetime | None = None) -> float:
        ref_now = now or datetime.now().astimezone()
        if ref_now.tzinfo is None:
            ref_now = ref_now.astimezone()
        return max(0.0, (self.ends_at_dt - ref_now).total_seconds())


class TimerManager:
    """Thread-safe JSON-backed countdown timer manager."""

    def __init__(self, storage_path: str | Path = "data/timers.json") -> None:
        self.storage_path = Path(storage_path)
        self._lock = threading.RLock()
        self._timers: list[Timer] = []
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.storage_path.exists():
                self._timers = []
                return
            try:
                raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
                self._timers = [Timer(**item) for item in raw]
            except Exception as exc:
                logger.warning("Failed to load timers from %s: %s", self.storage_path, exc)
                self._timers = []

    def _save(self) -> None:
        with self._lock:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.storage_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps([asdict(t) for t in self._timers], indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.storage_path)

    def add_timer(
        self,
        duration_seconds: float,
        label: str = "Timer",
        now: datetime | None = None,
    ) -> Timer:
        if duration_seconds <= 0:
            raise ValueError("Timer duration must be greater than zero.")
        ref_now = now or datetime.now().astimezone()
        if ref_now.tzinfo is None:
            ref_now = ref_now.astimezone()

        clean_label = label.strip() or "Timer"
        timer = Timer(
            id=uuid.uuid4().hex[:8],
            label=clean_label,
            duration_seconds=float(duration_seconds),
            ends_at=(ref_now + timedelta(seconds=duration_seconds)).isoformat(),
            created_at=ref_now.isoformat(),
        )
        with self._lock:
            self._timers.append(timer)
            self._save()
        return timer

    def list_timers(self, include_completed: bool = False) -> list[Timer]:
        with self._lock:
            items = [t for t in self._timers if include_completed or not t.completed]
            return sorted(items, key=lambda t: t.ends_at_dt)

    def cancel_timer(self, identifier: str = "1") -> Timer | None:
        query = identifier.strip() or "1"
        with self._lock:
            active = self.list_timers(include_completed=False)
            if not active:
                return None
            target: Timer | None = None
            if query.isdigit():
                idx = int(query) - 1
                if 0 <= idx < len(active):
                    target = active[idx]
            elif query.lower() in {"last", "latest"}:
                target = active[-1]
            elif query.lower() in {"all", "first"}:
                target = active[0]
            else:
                low = query.lower()
                for t in active:
                    if t.id.lower().startswith(low) or low in t.label.lower():
                        target = t
                        break
            if target is None:
                return None
            self._timers = [t for t in self._timers if t.id != target.id]
            self._save()
            return target

    def clear_timers(self) -> int:
        with self._lock:
            active_ids = {t.id for t in self._timers if not t.completed}
            self._timers = [t for t in self._timers if t.id not in active_ids]
            self._save()
            return len(active_ids)

    def get_due_timers(self, now: datetime | None = None) -> list[Timer]:
        ref_now = now or datetime.now().astimezone()
        if ref_now.tzinfo is None:
            ref_now = ref_now.astimezone()
        due: list[Timer] = []
        with self._lock:
            changed = False
            for t in self._timers:
                if not t.completed and not t.notified and t.ends_at_dt <= ref_now:
                    t.notified = True
                    t.completed = True
                    due.append(t)
                    changed = True
            if changed:
                self._save()
        return due


class TimerScheduler:
    """Background daemon polling TimerManager for finished timers."""

    def __init__(
        self,
        manager: TimerManager,
        on_due: Callable[[Timer], None],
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
            name="timer-scheduler",
            daemon=True,
        )
        self._thread.start()

    def _run(self) -> None:
        while not self._stop_event.wait(self.poll_interval):
            try:
                for timer in self.manager.get_due_timers():
                    self.on_due(timer)
            except Exception as exc:
                logger.exception("Error while polling timers: %s", exc)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
