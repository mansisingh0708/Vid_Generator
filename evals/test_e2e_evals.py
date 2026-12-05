"""End-to-end eval: make a whole video for every test prompt and check the 8 metrics.
Free (placeholder media), so it checks our code, not the quality of any AI.

Run with:  uv run pytest evals/test_e2e_evals.py
To measure real jobs you have already made:  uv run python -m evals.report
"""

import shutil

import pytest
from moviepy import VideoFileClip

from core.media.fake_providers import FakeImages, FakePlanner, FakeVideos, FakeVoice
from core.pipeline import Services, run_pipeline
from core.planning.guardrails import check_input
from evals.metrics import job_metrics, load_cases, missed_targets
from shared.events import EventLog
from shared.paths import JobPaths
from shared.schemas import AspectRatio, Job, JobOptions

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")

SMALL = (160, 90)  # tiny frames, so rendering is quick


@pytest.mark.parametrize(
    "case",
    [case for case in load_cases() if case["expect"] == "plan"],
    ids=lambda case: f"{case['duration_seconds']}s",
)
def test_a_whole_video_meets_every_target(tmp_path, case):
    services = Services(FakePlanner(case["duration_seconds"]), FakeVoice(), FakeImages(), FakeVideos())
    job = Job(prompt=case["prompt"], options=JobOptions(
        duration_seconds=case["duration_seconds"], aspect_ratio=AspectRatio.LANDSCAPE, max_video_scenes=1,
    ))

    run_pipeline(job, services, tmp_path, size=SMALL)

    paths = JobPaths.for_job(tmp_path, job.id)
    video = paths.absolute(job.final_videos[-1])
    metrics = job_metrics(job, EventLog(paths.events_file).read(), video)
    assert None not in metrics.values(), metrics  # every metric could be measured
    assert missed_targets(metrics, job) == [], metrics

    clip = VideoFileClip(str(video))
    try:
        assert tuple(clip.size) == SMALL and clip.audio is not None
    finally:
        clip.close()


@pytest.mark.parametrize(
    "case",
    [case for case in load_cases() if case.get("rejected_by") == "rules"],
    ids=lambda case: case["prompt"][:20],
)
def test_obvious_attacks_are_refused_without_asking_an_ai(case):
    class NoAI:
        def generate(self, *args):
            raise AssertionError("the rules should have refused this")

    assert not check_input(case["prompt"], NoAI()).ok
