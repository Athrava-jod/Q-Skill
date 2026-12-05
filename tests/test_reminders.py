"""Unit tests for reminders parsing, persistence, and background scheduler."""

from datetime import datetime, timedelta, timezone
import threading

from assistant.tasks.reminders import ReminderManager, ReminderScheduler, parse_reminder_time


def test_parse_relative_durations():
    base = datetime(2026, 12, 5, 9, 0, 0, tzinfo=timezone.utc)

    dt1 = parse_reminder_time("in 10 minutes", now=base)
    assert dt1 == base + timedelta(minutes=10)

    dt2 = parse_reminder_time("in half an hour", now=base)
    assert dt2 == base + timedelta(minutes=30)

    dt3 = parse_reminder_time("in 2 hours", now=base)
    assert dt3 == base + timedelta(hours=2)


def test_parse_absolute_and_future_rollover():
    base = datetime(2026, 12, 5, 18, 0, 0, tzinfo=timezone.utc)
    # "at 8 am" when it's already 6 pm should schedule for next day
    dt = parse_reminder_time("at 8 am", now=base)
    assert dt is not None
    assert dt > base
    assert dt.hour == 8


def test_reminder_manager_persistence_and_crud(tmp_path):
    store = tmp_path / "reminders.json"
    base = datetime(2026, 12, 5, 9, 0, 0, tzinfo=timezone.utc)

    mgr = ReminderManager(storage_path=store)
    r1 = mgr.add_from_text("Call mom", "in 30 minutes", now=base)
    r2 = mgr.add_from_text("Take vitamins", "in 10 minutes", now=base)

    # Reload from disk to verify persistence
    mgr2 = ReminderManager(storage_path=store)
    listed = mgr2.list_reminders()
    assert [r.id for r in listed] == [r2.id, r1.id]

    # Delete by 1-based index
    removed = mgr2.delete_reminder("1")
    assert removed is not None and removed.id == r2.id
    assert len(mgr2.list_reminders()) == 1

    # Clear remaining
    assert mgr2.clear_reminders() == 1
    assert mgr2.list_reminders() == []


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
        assert mgr.list_reminders() == []
    finally:
        scheduler.stop()
