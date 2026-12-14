"""Timing eval: is every voice line where its scene is? Free (fake voice).

Run with:  uv run pytest evals/test_timing_evals.py
"""

import shutil

import numpy as np
import pytest

from core.media.audio_sync import read_wav, wav_duration
from core.media.fake_providers import FakePlanner, FakeVoice
from core.media.voice_synthesizer import synthesize_voice
from core.planning.prompt_planner import plan_storyboard
from core.planning.script_writer import write_script
from evals.metrics import job_metrics, load_cases, missed_targets
from shared.config import MAX_TEMPO_SPEEDUP
from shared.events import EventLog
from shared.paths import JobPaths
from shared.schemas import Job, JobOptions

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")

CASES = [case for case in load_cases() if case["expect"] == "plan"]


class SlowVoice:
    """Speaks every line 5% longer than its scene, so each one must be sped up."""

    def __init__(self, slots: list[float]):
        self.slots = list(slots)

    def speak(self, text: str, voice: str, style: str | None = None) -> tuple[bytes, int]:
        rate = 24000
        samples = round(self.slots.pop(0) * 1.05 * rate)
        return np.full(samples, 3000, dtype=np.int16).tobytes(), rate


def voice_a_job(tmp_path, case: dict, make_tts) -> tuple[Job, JobPaths, EventLog]:
    job = Job(prompt=case["prompt"], options=JobOptions(duration_seconds=case["duration_seconds"]))
    llm = FakePlanner(case["duration_seconds"])
    paths = JobPaths.for_job(tmp_path, job.id)
    log = EventLog(paths.events_file)
    job.plan = plan_storyboard(job.prompt, job.options, llm, log=log)
    job.script = write_script(job.plan, job.prompt, llm, log=log)
    synthesize_voice(job.script, job.options.voice, make_tts(job), llm, paths, log)
    return job, paths, log


def check_timing(job: Job, paths: JobPaths, log: EventLog) -> None:
    # The track is exactly as long as the video...
    assert wav_duration(paths.voice_file) == pytest.approx(job.plan.total_duration, abs=0.001)
    # ...and every line starts being heard right at the start of its scene.
    pcm, rate = read_wav(paths.voice_file)
    samples = np.frombuffer(pcm, dtype=np.int16)
    for line in job.script.lines:
        first_tenth = samples[round(line.start * rate) : round((line.start + 0.1) * rate)]
        assert np.abs(first_tenth).max() > 500, f"line {line.scene_index} is silent at {line.start:g} s"
    assert missed_targets(job_metrics(job, log.read()), job) == []


@pytest.mark.parametrize("case", CASES, ids=lambda case: f"{case['duration_seconds']}s")
def test_lines_start_with_their_scenes(tmp_path, case):
    check_timing(*voice_a_job(tmp_path, case, lambda job: FakeVoice()))


def test_a_slightly_slow_voice_is_sped_up_and_stays_in_sync(tmp_path):
    job, paths, log = voice_a_job(
        tmp_path, CASES[0], lambda job: SlowVoice([segment.duration for segment in job.plan.segments])
    )
    check_timing(job, paths, log)
    speedup = job_metrics(job, log.read())["max_speedup"]
    assert 0 < speedup <= MAX_TEMPO_SPEEDUP - 1
