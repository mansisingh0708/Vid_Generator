"""A change from the final video whose new picture or clip cannot be made: the scene keeps everything
it had (picture or clip, description, narration), and the page says so. All free: placeholder media."""

import shutil

import pytest

from agent import reviews
from agent.director import run_round
from agent.tools import VideoTools
from core.media.fake_providers import FakeImages, FakePlanner, FakeVideos, FakeVoice
from core.media.providers import DailyLimitReached, ProviderError, VideoTaskFailed
from core.pipeline import Services, load_job, save_job
from core.planning.script_writer import SceneChange
from shared.paths import JobPaths
from shared.schemas import Job, JobOptions, JobStatus, SceneStatus

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")

PICTURE, CLIP, OTHER = 1, 2, 3  # in FakePlanner's 15 s plan: scene 2 is the moving clip


class NewStory(FakePlanner):
    """Every change to a scene changes what happens, so its description and narration are rewritten."""

    def generate(self, system, user, schema):
        if schema is SceneChange:
            return SceneChange(changes_action=True, new_description="A cat sleeps",
                               new_line="A cat sleeps in the warm sun")
        return super().generate(system, user, schema)


class UsedUpToday(FakeImages):
    def generate(self, prompt, aspect_ratio, target):
        raise DailyLimitReached("Today's free pictures are used up.")


class NoOrders(FakeVideos):
    def submit(self, prompt, keyframe, seconds, aspect_ratio):
        raise ProviderError("Kie.ai is down")


class FailingClips(FakeVideos):
    def download(self, task_id, target):
        raise VideoTaskFailed("generation failed")


class RememberingImages(FakeImages):
    def __init__(self):
        super().__init__()
        self.prompts = []

    def generate(self, prompt, aspect_ratio, target):
        self.prompts.append(prompt)
        super().generate(prompt, aspect_ratio, target)


@pytest.fixture
def made(tmp_path):
    """The tools and a finished video that waits for the user's changes."""
    services = Services(llm=NewStory(15, 1), tts=FakeVoice(), images=FakeImages(), videos=FakeVideos())
    tools = VideoTools(services, tmp_path, preview_size=(160, 90))
    job = Job(prompt="a fox in a forest", options=JobOptions(max_video_scenes=1, budget_credits=16, auto=True))
    save_job(job, tmp_path)
    return tools, job.id, tmp_path, run(tools, job.id, tmp_path)


def run(tools, job_id, jobs_dir) -> Job:
    run_round(tools, job_id)
    tools.wait_for_background_work(job_id)
    job = load_job(jobs_dir, job_id)
    assert job.status == JobStatus.AWAITING_FINAL_REVIEW, job.last_error
    return job


def change(made, **changes) -> Job:
    tools, job_id, jobs_dir, _ = made
    reviews.change_scenes(jobs_dir, job_id, tools.services.llm, **changes)
    return run(tools, job_id, jobs_dir)


def line(job: Job, scene: int) -> str:
    return next(line.text for line in job.script.lines if line.scene_index == scene)


def test_the_old_words_and_description_come_back_with_the_old_picture(made):
    tools, job_id, jobs_dir, old = made
    tools.services.images = UsedUpToday()
    job = change(made, changes={PICTURE: "a cat instead"})

    assert job.scene(PICTURE).current_file == old.scene(PICTURE).current_file
    assert line(job, PICTURE) == line(old, PICTURE)  # no cat in the narration over a picture of a fox
    assert job.plan.segment(PICTURE).prompt == old.plan.segment(PICTURE).prompt
    said = JobPaths.for_job(jobs_dir, job_id).voice_line_file(PICTURE).with_suffix(".txt").read_text(encoding="utf-8")
    assert said.endswith(line(old, PICTURE))  # and the voice says the old words too
    assert job.scene(PICTURE).before is None and len(job.final_videos) == 2


def test_a_change_that_works_keeps_the_new_words(made):
    job = change(made, changes={PICTURE: "a cat instead"})
    assert job.plan.segment(PICTURE).prompt == "A cat sleeps" and "cat" in line(job, PICTURE)
    assert job.scene(PICTURE).before is None and job.notice is None


def test_words_the_user_typed_stay_even_when_the_picture_fails(made):
    tools, _, _, old = made
    tools.services.images = UsedUpToday()
    typed = line(old, PICTURE).split()
    typed = " ".join(["Tonight", *typed[1:]])
    job = change(made, changes={PICTURE: "a cat instead"}, narration={PICTURE: typed})
    assert line(job, PICTURE) == typed


def test_every_scene_that_was_kept_is_named(made):
    made[0].services.images = UsedUpToday()
    job = change(made, changes={PICTURE: "a cat", OTHER: "a cat"})
    assert f"Scene {PICTURE} was not changed" in job.notice and f"Scene {OTHER} was not changed" in job.notice


def test_turning_a_clip_into_a_new_picture_keeps_the_clip_when_the_picture_fails(made):
    made[0].services.images = UsedUpToday()
    job = change(made, changes={CLIP: "warmer light"}, stills=[CLIP])
    assert job.scene(CLIP).current_file == made[3].scene(CLIP).current_file
    assert not job.scene(CLIP).is_fallback and f"Scene {CLIP} was not changed" in job.notice


def test_a_new_clip_that_fails_leaves_the_old_clip_and_costs_nothing(made):
    made[0].services.videos = FailingClips()
    job = change(made, changes={CLIP: "slower"})
    scene = job.scene(CLIP)
    assert scene.current_file == made[3].scene(CLIP).current_file and scene.current_file.endswith(".mp4")
    assert scene.status == SceneStatus.APPROVED and scene.keyframe == made[3].scene(CLIP).keyframe
    assert job.credits_spent == made[3].credits_spent and f"Scene {CLIP} was not changed" in job.notice


def test_the_next_change_never_reuses_the_picture_of_a_failed_one(made):
    tools = made[0]
    tools.services.videos = NoOrders()
    change(made, changes={CLIP: "a red jar"})  # its first picture is drawn, then the order fails

    tools.services.videos, tools.services.images = FakeVideos(), RememberingImages()
    job = change(made, changes={CLIP: "a blue jar"})
    assert len(tools.services.images.prompts) == 1 and "a blue jar" in tools.services.images.prompts[0]
    assert job.scene(CLIP).current_file == f"media/scene_{CLIP}_v2.mp4"


def test_a_long_video_of_short_pictures_is_finished_in_one_round(tmp_path, monkeypatch):
    """20 scenes are 26 steps: the old limit of 25 stopped such a video just before the end."""
    import agent.tools as tools_module
    from shared.schemas import Plan, Script, ScriptLine, Segment, StyleBible

    plan = Plan(style_bible=StyleBible(look="film"),
                segments=[Segment(index=n, type="image", duration=3, prompt="A fox") for n in range(1, 21)])
    script = Script(lines=[ScriptLine(scene_index=n, start=3.0 * (n - 1), end=3.0 * n, text="The fox runs home")
                           for n in range(1, 21)])
    monkeypatch.setattr(tools_module, "plan_storyboard", lambda *args, **more: plan)
    monkeypatch.setattr(tools_module, "write_script", lambda *args, **more: script)

    def quick_render(job, paths, size):
        output = paths.final_video_file(1)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"film")
        return output

    monkeypatch.setattr(tools_module, "render_job", quick_render)
    services = Services(llm=NewStory(15, 1), tts=FakeVoice(), images=FakeImages(), videos=FakeVideos())
    job = Job(prompt="a fox", options=JobOptions(duration_seconds=60, max_video_scenes=0, auto=True))
    save_job(job, tmp_path)
    assert len(run(VideoTools(services, tmp_path), job.id, tmp_path).scenes) == 20
