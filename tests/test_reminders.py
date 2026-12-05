"""Unit tests for reminders (recurrence, snooze) and countdown timers."""

from datetime import datetime, timedelta, timezone
import threading

from assistant.tasks.reminders import ReminderManager, ReminderScheduler, parse_reminder_time
from assistant.tasks.timers import TimerManager, TimerScheduler, parse_duration_seconds


def test_parse_relative_durations():
    base = datetime(2026, 12, 5, 9, 0, 0, tzinfo=timezone.utc)
    assert parse_reminder_time("in 10 minutes", now=base) == base + timedelta(minutes=10)
    assert parse_reminder_time("in half an hour", now=base) == base + timedelta(minutes=30)
    assert parse_reminder_time("in 2 hours", now=base) == base + timedelta(hours=2)


def test_parse_absolute_and_future_rollover():
    base = datetime(2026, 12, 5, 18, 0, 0, tzinfo=timezone.utc)
    dt = parse_reminder_time("at 8 am", now=base)
    assert dt is not None and dt > base and dt.hour == 8


def test_reminder_manager_persistence_and_crud(tmp_path):
    store = tmp_path / "reminders.json"
    base = datetime(2026, 12, 5, 9, 0, 0, tzinfo=timezone.utc)

    mgr = ReminderManager(storage_path=store)
    r1 = mgr.add_from_text("Call mom", "in 30 minutes", now=base)
    r2 = mgr.add_from_text("Take vitamins", "in 10 minutes", now=base)

    mgr2 = ReminderManager(storage_path=store)
    assert [r.id for r in mgr2.list_reminders()] == [r2.id, r1.id]

    removed = mgr2.delete_reminder("1")
    assert removed is not None and removed.id == r2.id
    assert mgr2.clear_reminders() == 1


def test_recurring_reminder_and_snooze(tmp_path):
    store = tmp_path / "reminders.json"
    mgr = ReminderManager(storage_path=store)
    now = datetime(2026, 12, 5, 9, 0, 0, tzinfo=timezone.utc)

    rem = mgr.add_reminder(
        "Standup meeting",
        now - timedelta(seconds=1),
        now=now - timedelta(minutes=1),
        recurrence="daily",
    )
    due = mgr.get_due_reminders(now=now)
    assert len(due) == 1 and due[0].id == rem.id

    # Daily recurrence should schedule next occurrence for tomorrow
    upcoming = mgr.list_reminders()
    assert len(upcoming) == 1
    assert upcoming[0].remind_at_dt.date() == (now + timedelta(days=1)).date()

    # Snooze the last fired reminder
    snoozed = mgr.snooze_last(minutes=10, now=now)
    assert snoozed is not None
    assert snoozed.remind_at_dt == now + timedelta(minutes=10)


def test_due_reminders_and_scheduler(tmp_path):
    store = tmp_path / "reminders.json"
    mgr = ReminderManager(storage_path=store)
    now = datetime.now().astimezone()
    mgr.add_reminder("Drink water", now - timedelta(seconds=1), now=now - timedelta(seconds=5))

    triggered = []
    event = threading.Event()

    def on_due(rem):
        triggered.append(rem.text)
        event.set()

    scheduler = ReminderScheduler(mgr, on_due=on_due, poll_interval=0.2)
    scheduler.start()
    try:
        assert event.wait(timeout=2.0)
        assert triggered == ["Drink water"]
    finally:
        scheduler.stop()


def test_timers_and_scheduler(tmp_path):
    assert parse_duration_seconds("1 hour and 30 minutes") == 5400
    assert parse_duration_seconds("45 seconds") == 45

    mgr = TimerManager(storage_path=tmp_path / "timers.json")
    now = datetime.now().astimezone()
    mgr.add_timer(0.1, label="Tea", now=now)
    assert len(mgr.list_timers()) == 1

    fired = []
    event = threading.Event()
    scheduler = TimerScheduler(mgr, on_due=lambda t: (fired.append(t.label), event.set()), poll_interval=0.2)
    scheduler.start()
    try:
        assert event.wait(timeout=2.0)
        assert fired == ["Tea"]
        assert mgr.list_timers() == []
    finally:
        scheduler.stop()
