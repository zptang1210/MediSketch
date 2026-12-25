from __future__ import annotations
import os
from rich.console import Console

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from threading import Lock
from typing import Any, Dict, List, Optional


REMOVE_DEBUG_INFO = os.getenv("REMOVE_DEBUG_INFO") == "1"

def dprint(*args, debug_recorder: Optional['DebugRecorder'] = None, **kwargs):
    if not REMOVE_DEBUG_INFO:
        console = Console(record=True)
        console.print(*args, **kwargs)
        output = console.export_text()
        if debug_recorder is not None:
            debug_recorder.log("INFO", output)


@dataclass(frozen=True)
class DebugEvent:
    ts: str
    label: str
    message: str
    meta: Dict[str, Any]


class DebugRecorder:
    """
    Records labeled debug events.

    - log(label, message, meta=...)
    - fetch(label=None): events since last fetch (per-label or global)
    - fetch_all(label=None): events since the beginning (does NOT affect cursors)

    All fetch methods return JSON-serializable data.
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._events: List[DebugEvent] = []
        self._cursor_all: int = 0
        self._cursor_by_label: Dict[str, int] = {}

    def log(self, label: str, message: str, *, meta: Optional[Dict[str, Any]] = None) -> None:
        if not isinstance(label, str) or not label.strip():
            raise ValueError("label must be a non-empty string")
        if not isinstance(message, str):
            raise TypeError("message must be a string")

        evt = DebugEvent(
            ts=datetime.now(timezone.utc).isoformat(),
            label=label.strip(),
            message=message,
            meta=dict(meta) if meta else {},
        )

        with self._lock:
            self._events.append(evt)

    def fetch(self, label: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Fetch events logged since the last call of this fetch mode.
        """
        with self._lock:
            if label is None:
                start = self._cursor_all
                end = len(self._events)
                batch = self._events[start:end]
                self._cursor_all = end
                for k in self._cursor_by_label:
                    self._cursor_by_label[k] = end
                return [asdict(e) for e in batch]

            label = label.strip()
            start = self._cursor_by_label.get(label, 0)
            end = len(self._events)
            batch = [e for e in self._events[start:end] if e.label == label]
            self._cursor_by_label[label] = end
            return [asdict(e) for e in batch]

    def fetch_all(self, label: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Fetch all events since the beginning.
        Does NOT modify any cursors.
        """
        with self._lock:
            if label is None:
                return [asdict(e) for e in self._events]

            label = label.strip()
            return [asdict(e) for e in self._events if e.label == label]

    def clear(self) -> None:
        """Remove all stored events and reset cursors."""
        with self._lock:
            self._events.clear()
            self._cursor_all = 0
            self._cursor_by_label.clear()


# --- Example usage ---
if __name__ == "__main__":
    import json

    r = DebugRecorder()
    r.log("INFO", "startup")
    r.log("DEBUG", "config loaded")
    r.log("ERROR", "connection failed")

    print("ALL EVER:")
    print(json.dumps(r.fetch_all(), indent=2))

    print("SINCE LAST FETCH:")
    print(json.dumps(r.fetch(), indent=2))

    r.log("ERROR", "retry failed")
    print("ERRORS EVER:")
    print(json.dumps(r.fetch(), indent=2))
