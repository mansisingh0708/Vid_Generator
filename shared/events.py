"""A per-job log of everything that happened, one JSON object per line.

Example lines in data/jobs/{job_id}/events.jsonl:

    {"time": "2026-11-28T10:00:00+00:00", "kind": "tool_call", "tool": "plan_storyboard"}
    {"time": "2026-11-28T10:00:04+00:00", "kind": "guardrail", "check": "plan", "ok": false}
"""

import json
import threading
from pathlib import Path
from typing import Any

from shared.schemas import utc_now

_WRITE_LOCK = threading.Lock()  # voice and scenes are made side by side and log to the same file


class EventLog:
    def __init__(self, path: Path):
        self.path = path

    def log(self, kind: str, **data: Any) -> None:
        event = {"time": utc_now().isoformat(), "kind": kind, **data}
        # default=str turns Paths, datetimes and enums into plain text.
        line = json.dumps(event, default=str) + "\n"
        with _WRITE_LOCK:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(line)

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                # A crash can leave a half-written last line; skip it.
                continue
        return events
