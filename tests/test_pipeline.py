"""The whole pipeline with fake providers: what runs, what is paid for, what resumes."""

import shutil
import threading

import pytest

from core.media.fake_providers import FakeImages, FakePlanner, FakeVideos, FakeVoice
from core.media.providers import VideoTaskFailed
from core.media.safety_check import UnsafeMedia
from shared.events import EventLog
from core.pipeline import BudgetExceeded, NotApproved, Services, load_job, run_pipeline
from core.planning.guardrails import check_plan
from shared.schemas import Job, JobOptions, JobStatus

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
SIZE = (90, 160)


def make(seconds=15, clips=1, credits=16):
    job = Job(prompt="a space adventure",
              options=JobOptions(duration_seconds=seconds, max_video_scenes=clips, budget_credits=credits))
    services = Services(FakePlanner(seconds, clips), FakeVoice(), FakeImages(), FakeVideos())
    return job, services


@pytest.mark.parametrize("seconds,clips", [(15, 1), (20, 1), (30, 2)])
def test_fake_plans_pass_the_real_guardrail(seconds, clips):
    from core.planning.prompt_planner import PlanDraft, _to_plan

    plan = _to_plan(FakePlanner(seconds, clips).generate("", "", PlanDraft))
    assert check_plan(plan, JobOptions(duration_seconds=seconds, max_video_scenes=clips)).problems == []
    assert plan.total_duration == seconds
    assert all(s.duration == int(s.duration) for s in plan.segments)  # whole seconds, no rounding drift


def test_guardrail_enforces_the_clip_limit():
    from core.planning.prompt_planner import PlanDraft, _to_plan

    plan = _to_plan(FakePlanner(15, 2).generate("", "", PlanDraft))
    assert check_plan(plan, JobOptions(max_video_scenes=1)).problems


def test_full_run_then_rerender_buys_nothing_new(tmp_path):
    job, services = make()
    run_pipeline(job, services, tmp_path, size=SIZE)

    assert job.status == JobStatus.AWAITING_FINAL_REVIEW
    assert job.credits_spent == 16 and len(services.videos.submitted) == 1
    assert (tmp_path / job.id / "output" / "final_v1.mp4").is_file()
    images = services.images.calls

    again = load_job(tmp_path, job.id)
    run_pipeline(again, services, tmp_path, size=SIZE, approve=lambda *a: pytest.fail("asked again"))
    assert again.final_videos == ["output/final_v1.mp4", "output/final_v2.mp4"]
    assert services.images.calls == images and len(services.videos.submitted) == 1
    assert again.credits_spent == 16


def test_over_budget_stops_before_anything_is_generated(tmp_path):
    job, services = make(seconds=30, clips=2, credits=16)
    with pytest.raises(BudgetExceeded):
        run_pipeline(job, services, tmp_path, size=SIZE)
    assert services.images.calls == 0 and services.videos.submitted == []

    job = load_job(tmp_path, job.id)
    job.options.budget_credits = 32
    run_pipeline(job, services, tmp_path, size=SIZE)
    assert job.credits_spent == 32


def test_saying_no_generates_nothing(tmp_path):
    job, services = make()
    with pytest.raises(NotApproved):
        run_pipeline(job, services, tmp_path, approve=lambda *a: False)
    assert services.images.calls == 0 and services.videos.submitted == []


def test_interrupted_download_resumes_the_same_task(tmp_path):
    job, services = make()
    real_download = services.videos.download

    def timeout(task_id, target):
        raise TimeoutError("still generating")

    services.videos.download = timeout
    with pytest.raises(TimeoutError):
        run_pipeline(job, services, tmp_path, size=SIZE)

    saved = load_job(tmp_path, job.id)
    assert saved.credits_spent == 16
    services.videos.download = real_download
    run_pipeline(saved, services, tmp_path, size=SIZE)
    assert len(services.videos.submitted) == 1 and saved.credits_spent == 16


def test_failed_video_falls_back_to_its_image_without_resubmitting(tmp_path):
    job, services = make()

    def fail(task_id, target):
        raise VideoTaskFailed("model error")

    services.videos.download = fail
    run_pipeline(job, services, tmp_path, size=SIZE)

    scene = next(s for s in job.scenes if s.task_id)
    assert scene.is_fallback and scene.current_file == scene.keyframe
    assert len(services.videos.submitted) == 1
    assert job.final_videos


def test_a_model_that_needs_a_keyframe_always_gets_one(tmp_path):
    job, services = make()
    job.options.use_keyframes = False
    services.videos.needs_keyframe = True
    keyframes = []
    submit = services.videos.submit
    services.videos.submit = lambda prompt, keyframe, *rest: keyframes.append(keyframe) or submit(prompt, keyframe, *rest)

    run_pipeline(job, services, tmp_path, size=SIZE)

    assert len(keyframes) == 1 and keyframes[0].is_file()


def test_clips_are_awaited_together_but_bought_one_by_one(tmp_path):
    job, services = make(seconds=30, clips=2, credits=32)
    both_waiting = threading.Barrier(2, timeout=10)  # passes only if two downloads run at once
    submit, download = services.videos.submit, services.videos.download
    submitting = []

    def one_at_a_time(*args):
        submitting.append(threading.current_thread() is threading.main_thread())
        return submit(*args)

    def wait_together(task_id, target):
        both_waiting.wait()
        download(task_id, target)

    services.videos.submit, services.videos.download = one_at_a_time, wait_together
    run_pipeline(job, services, tmp_path, size=SIZE)

    assert submitting == [True, True]  # bought from the main thread, in turn
    assert job.credits_spent == 32 and len(job.final_videos) == 1


def test_voice_is_made_while_the_scenes_are(tmp_path):
    job, services = make()
    overlap = threading.Barrier(2, timeout=10)  # the first voice line and the first picture must meet
    first, lock = {"voice": True, "picture": True}, threading.Lock()
    speak, generate = services.tts.speak, services.images.generate

    def meet_once(who):
        with lock:
            is_first, first[who] = first[who], False
        if is_first:
            overlap.wait()

    def speak_and_meet(text, voice, style=None):
        meet_once("voice")
        return speak(text, voice, style)

    def draw_and_meet(prompt, aspect_ratio, target):
        meet_once("picture")
        return generate(prompt, aspect_ratio, target)

    services.tts.speak, services.images.generate = speak_and_meet, draw_and_meet
    run_pipeline(job, services, tmp_path, size=SIZE)
    assert first == {"voice": False, "picture": False} and job.voice_file


def test_a_voice_failure_keeps_the_finished_scenes(tmp_path):
    job, services = make()

    def broken(text, voice, style=None):
        raise RuntimeError("voice service down")

    services.tts.speak = broken
    with pytest.raises(RuntimeError, match="voice service down"):
        run_pipeline(job, services, tmp_path, size=SIZE)

    saved = load_job(tmp_path, job.id)
    assert all(scene.current_file for scene in saved.scenes)  # every picture and clip was kept
    assert saved.voice_file is None


class FakeSafety:
    """Flags files whose names start with a given prefix, a given number of times."""

    def __init__(self, **flag_times: int):
        self.left = {prefix.replace("__", "."): times for prefix, times in flag_times.items()}

    def _check(self, path):
        for prefix, times in self.left.items():
            if path.name.startswith(prefix) and times > 0:
                self.left[prefix] -= 1
                return ["violence"]
        return []

    check_image = check_video = _check


def test_a_flagged_picture_is_made_again(tmp_path):
    job, services = make()
    services.safety = FakeSafety(scene_1_v1__png=1)
    run_pipeline(job, services, tmp_path, size=SIZE)

    media = tmp_path / job.id / "media"
    assert (media / "scene_1_v1.unsafe1.png").is_file() and (media / "scene_1_v1.png").is_file()
    assert services.images.calls == len(job.scenes) + 1  # one extra picture
    assert [e["action"] for e in EventLog(tmp_path / job.id / "events.jsonl").read() if e["kind"] == "safety"] == ["regenerate"]


def test_no_clip_is_bought_from_a_keyframe_flagged_twice(tmp_path):
    job, services = make()
    services.safety = FakeSafety(scene_2_v1__png=2)  # scene 2 is the video scene
    with pytest.raises(UnsafeMedia, match="Scene 2"):
        run_pipeline(job, services, tmp_path, size=SIZE)
    assert services.videos.submitted == [] and load_job(tmp_path, job.id).credits_spent == 0


def test_a_flagged_clip_is_replaced_by_its_picture_not_bought_again(tmp_path):
    job, services = make()
    services.safety = FakeSafety(scene_2_v1__mp4=1)
    run_pipeline(job, services, tmp_path, size=SIZE)

    scene = job.scene(2)
    assert scene.is_fallback and scene.current_file == scene.keyframe
    assert len(services.videos.submitted) == 1
    assert (tmp_path / job.id / "media" / "scene_2_v1.unsafe.mp4").is_file()


@pytest.mark.parametrize("fails", [False, True])
def test_without_keyframes_an_image_is_made_only_if_the_video_fails(tmp_path, fails):
    job, services = make()
    job.options.use_keyframes = False
    keyframes = []
    submit = services.videos.submit
    services.videos.submit = lambda prompt, keyframe, *rest: keyframes.append(keyframe) or submit(prompt, keyframe, *rest)
    if fails:
        services.videos.download = lambda task_id, target: (_ for _ in ()).throw(VideoTaskFailed("x"))

    run_pipeline(job, services, tmp_path, size=SIZE)

    scene = next(s for s in job.scenes if s.task_id)
    assert keyframes == [None]
    assert (scene.keyframe is not None) == fails
    assert services.images.calls == len(job.scenes) - 1 + fails


def test_pictures_and_clips_make_their_own_folder(tmp_path):
    """Seen for real (2026-12-01): a real image provider does not make folders, and the web app's
    director never ran run_pipeline (which makes them), so the first real picture failed."""
    from core.pipeline import _draw, _fetch
    from shared.schemas import AspectRatio

    class PlainImages:  # like the real providers: just writes the file
        def generate(self, prompt, aspect_ratio, target):
            target.write_bytes(b"png")

    class PlainVideos:
        def download(self, task_id, target):
            target.write_bytes(b"mp4")

    picture = _draw(PlainImages(), "a fox", AspectRatio.LANDSCAPE, tmp_path / "job" / "media" / "scene_1_v1.png")
    clip = _fetch(PlainVideos(), "task-1", tmp_path / "other" / "media" / "scene_2_v1.mp4")
    assert picture.read_bytes() == b"png" and clip.read_bytes() == b"mp4"
