"""The 8 quality metrics, worked out from a finished job and its event log.

    numbers = job_metrics(job, events, video_file)
    failed = missed_targets(numbers, job)

Nothing here calls an AI, so measuring a job is always free. A metric is None
when the job has nothing to measure it by (for example no video yet).
"""

import json
from pathlib import Path

from moviepy import VideoFileClip

from core.planning.guardrails import word_range
from shared.config import DURATION_TOLERANCE_SECONDS, MAX_TEMPO_SPEEDUP
from shared.schemas import Job

DATASET = Path(__file__).parent / "datasets" / "prompts.json"

MIN_VOICE_FIT_SHARE = 0.8      # at most 1 line in 5 may need shortening
MAX_VIDEO_LENGTH_ERROR = 0.1   # seconds


def load_cases() -> list[dict]:
    """The test prompts: {"prompt", "duration_seconds", "expect": "plan" or "rejected"}."""
    return json.loads(DATASET.read_text(encoding="utf-8"))


def job_metrics(job: Job, events: list[dict], video_file: Path | None = None) -> dict:
    # Only the plan and script checks count attempts; the input check has no "attempt".
    checks = [e for e in events if e["kind"] == "guardrail" and "attempt" in e]
    voice = {e["line"]: e for e in events if e["kind"] == "voice_line"}  # the latest recording of each line

    return {
        # 1. Did the plan and the script both pass their checks first time?
        "first_try": all(e["ok"] for e in checks if e["attempt"] == 1) if checks else None,
        # 2. How many extra AI calls were needed (failed checks and re-voiced lines)?
        "retries": sum(not e["ok"] for e in checks) + sum(max(0, e["tts_calls"] - 1) for e in voice.values()),
        # 3. How far is the plan from the length the user asked for?
        "plan_length_error": abs(job.plan.total_duration - job.options.duration_seconds) if job.plan else None,
        # 4. Share of narration lines with a sensible number of words for their scene.
        "pacing_ok_share": _pacing_ok_share(job),
        # 5. Share of voice lines that fitted their scene without being shortened.
        "voice_fit_share": _share([not e["shortened"] for e in voice.values()]),
        # 6. The most any voice line had to be sped up (0.05 means 5%).
        "max_speedup": max((_speedup(e) for e in voice.values()), default=None),
        # 7. How far is the finished video from the planned length?
        "video_length_error": _video_length_error(job, video_file),
        # 8. What did the video cost?
        "credits_spent": job.credits_spent,
    }


def missed_targets(metrics: dict, job: Job) -> list[str]:
    """The names of the metrics that are not good enough. "first_try" and "retries"
    have no target: they are there to compare prompts and models."""
    highest_allowed = {
        "plan_length_error": DURATION_TOLERANCE_SECONDS,
        "max_speedup": MAX_TEMPO_SPEEDUP - 1 + 0.001,
        "video_length_error": MAX_VIDEO_LENGTH_ERROR,
        "credits_spent": job.options.budget_credits,
    }
    lowest_allowed = {
        "pacing_ok_share": 1.0,
        "voice_fit_share": MIN_VOICE_FIT_SHARE,
    }
    missed = []
    for name, highest in highest_allowed.items():
        if metrics[name] is not None and metrics[name] > highest:
            missed.append(name)
    for name, lowest in lowest_allowed.items():
        if metrics[name] is not None and metrics[name] < lowest:
            missed.append(name)
    return missed


def _pacing_ok_share(job: Job) -> float | None:
    if not (job.plan and job.script):
        return None
    results = []
    for line in job.script.lines:
        low, high = word_range(job.plan.segment(line.scene_index).duration)
        results.append(low <= len(line.text.split()) <= high)
    return _share(results)


def _speedup(event: dict) -> float:
    return event["ratio"] - 1 if event["action"] == "sped_up" else 0.0


def _video_length_error(job: Job, video_file: Path | None) -> float | None:
    if not (job.plan and video_file and video_file.is_file()):
        return None
    clip = VideoFileClip(str(video_file))
    try:
        return round(abs(clip.duration - job.plan.total_duration), 3)
    finally:
        clip.close()


def _share(results: list[bool]) -> float | None:
    return sum(results) / len(results) if results else None
