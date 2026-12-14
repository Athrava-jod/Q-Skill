"""Persistent voice notes and named lists (shopping, to-do, custom)."""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Note:
    """Represents a quick voice note."""

    id: str
    text: str
    created_at: str


def split_list_items(raw_items: str) -> list[str]:
    """Split phrases like 'milk, eggs and bread' into clean items."""
    parts = re.split(r"\s*,\s*|\s+and\s+", raw_items.strip(), flags=re.IGNORECASE)
    return [p.strip(" .") for p in parts if p.strip(" .")]


class NotesManager:
    """Thread-safe JSON store for quick notes and named lists."""

    def __init__(self, storage_path: str | Path = "data/notes.json") -> None:
        self.storage_path = Path(storage_path)
        self._lock = threading.RLock()
        self._notes: list[Note] = []
        self._lists: dict[str, list[str]] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            if not self.storage_path.exists():
                self._notes = []
                self._lists = {}
                return
            try:
                raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
                self._notes = [Note(**n) for n in raw.get("notes", [])]
                self._lists = {
                    str(k).lower(): [str(item) for item in v]
                    for k, v in raw.get("lists", {}).items()
                }
            except Exception as exc:
                logger.warning("Failed to load notes from %s: %s", self.storage_path, exc)
                self._notes = []
                self._lists = {}

    def _save(self) -> None:
        with self._lock:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.storage_path.with_suffix(".tmp")
            payload = {
                "notes": [asdict(n) for n in self._notes],
                "lists": self._lists,
            }
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.storage_path)

    # --- Notes ---

    def add_note(self, text: str) -> Note:
        clean = text.strip()
        if not clean:
            raise ValueError("Note text cannot be empty.")
        note = Note(
            id=uuid.uuid4().hex[:8],
            text=clean,
            created_at=datetime.now().astimezone().isoformat(),
        )
        with self._lock:
            self._notes.append(note)
            self._save()
        return note

    def list_notes(self) -> list[Note]:
        with self._lock:
            return list(self._notes)

    def delete_note(self, identifier: str) -> Note | None:
        query = identifier.strip()
        if not query:
            return None
        with self._lock:
            target: Note | None = None
            if query.isdigit():
                idx = int(query) - 1
                if 0 <= idx < len(self._notes):
                    target = self._notes[idx]
            elif query.lower() in {"last", "latest"} and self._notes:
                target = self._notes[-1]
            else:
                low = query.lower()
                for n in self._notes:
                    if n.id.lower().startswith(low) or low in n.text.lower():
                        target = n
                        break
            if target is None:
                return None
            self._notes = [n for n in self._notes if n.id != target.id]
            self._save()
            return target

    def clear_notes(self) -> int:
        with self._lock:
            count = len(self._notes)
            self._notes = []
            self._save()
            return count

    # --- Named Lists ---

    @staticmethod
    def _normalize_list_name(list_name: str | None) -> str:
        name = (list_name or "shopping").strip().lower()
        name = re.sub(r"\s+list$", "", name)
        return name or "shopping"

    def add_to_list(self, list_name: str | None, items: list[str] | str) -> tuple[str, list[str]]:
        key = self._normalize_list_name(list_name)
        new_items = split_list_items(items) if isinstance(items, str) else [i.strip() for i in items if i.strip()]
        if not new_items:
            raise ValueError("No items specified to add.")
        with self._lock:
            existing = self._lists.setdefault(key, [])
            added: list[str] = []
            lower_existing = {x.lower() for x in existing}
            for item in new_items:
                if item.lower() not in lower_existing:
                    existing.append(item)
                    lower_existing.add(item.lower())
                    added.append(item)
            self._save()
        return key, added or new_items

    def get_list(self, list_name: str | None = None) -> tuple[str, list[str]]:
        key = self._normalize_list_name(list_name)
        with self._lock:
            return key, list(self._lists.get(key, []))

    def get_all_lists(self) -> dict[str, list[str]]:
        with self._lock:
            return {k: list(v) for k, v in self._lists.items() if v}

    def remove_from_list(self, list_name: str | None, item_query: str) -> tuple[str, str | None]:
        key = self._normalize_list_name(list_name)
        query = item_query.strip().lower()
        with self._lock:
            items = self._lists.get(key, [])
            for idx, val in enumerate(items):
                if query == val.lower() or query in val.lower():
                    removed = items.pop(idx)
                    self._save()
                    return key, removed
        return key, None

    def clear_list(self, list_name: str | None) -> tuple[str, int]:
        key = self._normalize_list_name(list_name)
        with self._lock:
            count = len(self._lists.get(key, []))
            self._lists[key] = []
            self._save()
        return key, count
