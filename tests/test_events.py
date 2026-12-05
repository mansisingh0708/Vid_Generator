from pathlib import Path

from shared.events import EventLog
from shared.schemas import JobStatus


def test_log_and_read(tmp_path):
    log = EventLog(tmp_path / "job" / "events.jsonl")  # folder doesn't exist yet
    log.log("tool_call", tool="plan_storyboard")
    log.log("status", status=JobStatus.PLANNING, file=Path("media/a.png"))

    events = log.read()
    assert [e["kind"] for e in events] == ["tool_call", "status"]
    assert events[0]["tool"] == "plan_storyboard"
    assert events[1]["status"] == "planning"
    assert events[1]["file"] in ("media/a.png", "media\\a.png")
    assert "time" in events[0]


def test_missing_log_reads_as_empty(tmp_path):
    assert EventLog(tmp_path / "nope.jsonl").read() == []


def test_half_written_line_is_skipped(tmp_path):
    path = tmp_path / "events.jsonl"
    log = EventLog(path)
    log.log("ok")
    with path.open("a", encoding="utf-8") as file:
        file.write('{"kind": "crash')  # what a crash mid-write leaves behind
    assert [e["kind"] for e in log.read()] == ["ok"]
