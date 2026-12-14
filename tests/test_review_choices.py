"""Adjust, redo, the review-round limit, the budget pause and file cleanup. All free."""

import shutil
from datetime import timedelta

import pytest

from agent import reviews
from agent.director import run_round
from agent.tools import VideoTools
from core.media.fake_providers import FakeImages, FakePlanner, FakeVideos, FakeVoice
from core.pipeline import Services, load_job, save_job, scene_prompt
from core.planning.script_writer import NewLine, SceneChange, change_line
from shared.job_store import tidy_old_jobs
from shared.paths import JobPaths
from shared.schemas import (Job, JobOptions, JobStatus, Plan, RenderSettings, SceneMedia, SceneStatus, SceneType,
                            Script, ScriptLine, Segment, StyleBible, utc_now)
from tests.fakes import FakeLLM

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")

VIDEO_SCENE = 2  # in FakePlanner's 15 s plan


@pytest.fixture
def setup(tmp_path):
    """The tools, a new job that can afford one clip, and the jobs folder."""
    services = Services(llm=FakePlanner(15, 1), tts=FakeVoice(), images=FakeImages(), videos=FakeVideos())
    tools = VideoTools(services, tmp_path, preview_size=(160, 90))
    job = Job(prompt="a fox in an autumn forest", options=JobOptions(max_video_scenes=1, budget_credits=16))
    save_job(job, tmp_path)
    return tools, job.id, tmp_path


def run(setup) -> Job:
    """One director round, then the job."""
    tools, job_id, jobs_dir = setup
    run_round(tools, job_id)
    tools.wait_for_background_work(job_id)
    return load_job(jobs_dir, job_id)


def to_media_review(setup) -> Job:
    _, job_id, jobs_dir = setup
    run(setup)
    reviews.approve_plan(jobs_dir, job_id)
    return run(setup)


def to_final_review(setup) -> Job:
    tools, job_id, jobs_dir = setup
    to_media_review(setup)
    reviews.review_scenes(jobs_dir, job_id, tools.services.llm)
    return run(setup)


def test_adjust_renders_again_with_the_new_settings(setup):
    _, job_id, jobs_dir = setup
    to_final_review(setup)

    reviews.adjust_video(jobs_dir, job_id, RenderSettings(font_size=60, subtitle_position="top"))
    job = run(setup)

    assert job.status == JobStatus.AWAITING_FINAL_REVIEW and job.render_settings.font_size == 60
    assert job.final_videos == ["output/final_v1.mp4", "output/final_v2.mp4"]
    assert job.credits_spent == 16  # nothing new was bought


def test_redo_pauses_before_going_over_budget_then_buys_if_the_user_agrees(setup):
    """Review 2. (From the final video a clip change raises the limit itself: the page says it costs 16.)"""
    tools, job_id, jobs_dir = setup
    to_media_review(setup)

    reviews.review_scenes(jobs_dir, job_id, tools.services.llm, {VIDEO_SCENE: "slower movement"})
    job = run(setup)
    assert job.status == JobStatus.NEEDS_INPUT and job.credits_needed == 16
    assert len(tools.services.videos.submitted) == 1

    reviews.answer_budget(jobs_dir, job_id, "buy")
    job = run(setup)
    assert job.status == JobStatus.AWAITING_MEDIA_REVIEW
    assert len(tools.services.videos.submitted) == 2 and job.credits_spent == 32

    reviews.review_scenes(jobs_dir, job_id, tools.services.llm)
    assert run(setup).final_videos[-1] == "output/final_v1.mp4"


def test_over_budget_user_can_take_a_still_picture_instead(setup):
    tools, job_id, jobs_dir = setup
    to_media_review(setup)
    reviews.review_scenes(jobs_dir, job_id, tools.services.llm, {VIDEO_SCENE: "slower movement"})
    run(setup)

    reviews.answer_budget(jobs_dir, job_id, "picture")
    job = run(setup)

    scene = job.scene(VIDEO_SCENE)
    assert job.status == JobStatus.AWAITING_MEDIA_REVIEW and job.credits_spent == 16
    assert scene.is_fallback and scene.versions[-1].endswith(".png")


def test_after_three_rounds_the_user_keeps_or_takes_a_still(setup):
    tools, job_id, jobs_dir = setup
    llm = tools.services.llm
    to_media_review(setup)
    with pytest.raises(ValueError, match="only after 3 rounds"):
        reviews.review_scenes(jobs_dir, job_id, llm, stills=[VIDEO_SCENE])
    for _ in range(3):
        reviews.review_scenes(jobs_dir, job_id, llm, {1: "warmer light"})
        run(setup)

    with pytest.raises(ValueError, match="already remade 3 times"):
        reviews.review_scenes(jobs_dir, job_id, llm, {1: "warmer still"})
    job = reviews.review_scenes(jobs_dir, job_id, llm, stills=[VIDEO_SCENE])

    assert job.all_scenes_approved and job.scene(VIDEO_SCENE).is_fallback
    assert run(setup).status == JobStatus.AWAITING_FINAL_REVIEW


def test_redo_that_changes_the_action_rewrites_and_revoices_that_line(setup):
    tools, job_id, jobs_dir = setup
    old = to_final_review(setup)
    planner = tools.services.llm

    class ChangesTheAction:
        def generate(self, system, user, schema):
            if schema is SceneChange:  # scene 1 is a 4 s image: 6 to 8 words
                return SceneChange(changes_action=True, new_description="The fox waves hello",
                                   new_line="Now the little fox waves hello")
            return planner.generate(system, user, schema)

    reviews.redo_scenes(jobs_dir, job_id, ChangesTheAction(), {1: "show the fox waving instead"})
    assert load_job(jobs_dir, job_id).voice_file is None
    job = run(setup)

    assert job.plan.segment(1).prompt == "The fox waves hello"
    assert job.script.lines[0].text == "Now the little fox waves hello"
    assert job.script.lines[1].text == old.script.lines[1].text
    assert job.status == JobStatus.AWAITING_MEDIA_REVIEW and job.voice_file


def test_adjust_in_plain_words(setup):
    tools, job_id, jobs_dir = setup
    to_final_review(setup)
    llm = tools.services.llm

    with pytest.raises(ValueError, match="you can change"):
        reviews.adjust_by_text(jobs_dir, job_id, llm, "make it funnier")
    job = reviews.adjust_by_text(jobs_dir, job_id, llm, "bigger subtitles at the top")

    assert job.render_settings.font_size == 64 and job.render_settings.subtitle_position == "top"
    assert run(setup).final_videos[-1] == "output/final_v2.mp4"


@pytest.mark.parametrize("keep", [False, True])
def test_files_of_an_expired_job_are_deleted_after_7_days_unless_kept(tmp_path, keep):
    job = Job(prompt="a fox", status=JobStatus.AWAITING_FINAL_REVIEW, updated_at=utc_now() - timedelta(days=2))
    save_job(job, tmp_path)
    paths = JobPaths.for_job(tmp_path, job.id)
    paths.create()
    paths.final_video_file(1).write_bytes(b"video")
    paths.events_file.write_text("{}\n", encoding="utf-8")
    if keep:
        (paths.root / "KEEP").touch()

    tidy_old_jobs(tmp_path)
    job = load_job(tmp_path, job.id)
    assert job.status == JobStatus.EXPIRED and paths.final_video_file(1).exists()

    job.updated_at = utc_now() - timedelta(days=8)
    save_job(job, tmp_path)
    tidy_old_jobs(tmp_path)

    assert paths.final_video_file(1).exists() == keep
    assert paths.events_file.exists()


def test_over_budget_user_can_keep_the_clip_they_have(setup):
    """Asked for by the user (2026-12-02): besides buying or a picture, keep the clip as it is."""
    tools, job_id, jobs_dir = setup
    to_media_review(setup)
    old_clip = load_job(jobs_dir, job_id).scene(VIDEO_SCENE).versions[-1]
    reviews.review_scenes(jobs_dir, job_id, tools.services.llm, {VIDEO_SCENE: "slower movement"})
    assert "spending limit is 16 credits and it has used 16" in run(setup).last_error

    reviews.answer_budget(jobs_dir, job_id, "keep")
    job = run(setup)
    scene = job.scene(VIDEO_SCENE)
    assert scene.versions[-1] == old_clip and scene.status == SceneStatus.APPROVED and not scene.feedback
    assert len(tools.services.videos.submitted) == 1 and job.credits_spent == 16  # nothing more bought


def test_keep_needs_something_already_made(setup):
    tools, job_id, jobs_dir = setup
    job = load_job(jobs_dir, job_id)
    job.status = JobStatus.NEEDS_INPUT
    job.over_budget_scene = 1
    job.scenes = [SceneMedia(scene_index=1)]
    save_job(job, jobs_dir)
    with pytest.raises(ValueError, match="nothing made yet"):
        reviews.answer_budget(jobs_dir, job_id, "keep")


# ── The user's own narration words ─────────────────────────────────────────

NEW_WORDS = "Steam rises from a fresh cup of coffee at dawn"  # 10 words: fits the 5 s scene 2


def count_spoken(tools) -> list[str]:
    """Record every line the fake voice says from now on."""
    spoken = []
    speak = tools.services.tts.speak

    def recording(text, voice, style=None):
        spoken.append(text)
        return speak(text, voice, style)

    tools.services.tts.speak = recording
    return spoken


def test_narration_typed_in_review_2_is_voiced_again_without_remaking_any_scene(setup):
    tools, job_id, jobs_dir = setup
    before = to_media_review(setup)
    pictures = [scene.versions[:] for scene in before.scenes]
    spoken = count_spoken(tools)

    reviews.review_scenes(jobs_dir, job_id, tools.services.llm, narration={VIDEO_SCENE: NEW_WORDS})
    job = run(setup)

    assert job.status == JobStatus.AWAITING_MEDIA_REVIEW  # back to review 2, to hear it
    assert job.script.lines[VIDEO_SCENE - 1].text == NEW_WORDS
    assert spoken == [NEW_WORDS]  # only the changed line was voiced again
    assert [scene.versions for scene in job.scenes] == pictures  # no picture or clip remade
    assert len(tools.services.videos.submitted) == 1


def test_the_narration_box_has_the_ai_rewrite_the_line_and_leaves_the_picture(setup):
    tools, job_id, jobs_dir = setup
    before = to_media_review(setup)
    pictures = [scene.versions[:] for scene in before.scenes]
    old_line = before.script.lines[VIDEO_SCENE - 1].text

    reviews.review_scenes(jobs_dir, job_id, tools.services.llm, narration_notes={VIDEO_SCENE: "calmer"})
    job = run(setup)

    new_line = job.script.lines[VIDEO_SCENE - 1].text
    assert new_line != old_line and new_line.startswith("Fresh words")  # FakePlanner's rewrite
    assert 8 <= len(new_line.split()) <= 11  # fits the 5 s scene
    assert [scene.versions for scene in job.scenes] == pictures  # no picture or clip remade
    assert job.media_review_round == 0  # a change of words is not a remake round


def test_a_rewritten_line_that_is_too_long_is_made_to_fit():
    plan = Plan(style_bible=StyleBible(look="watercolor"),
                segments=[Segment(index=1, type=SceneType.IMAGE, duration=2, prompt="a robot")])
    script = Script(lines=[ScriptLine(scene_index=1, start=0, end=2, text="A robot paints.")])
    llm = FakeLLM([NewLine(text="In the sunlit studio the tiny robot studies painting")] * 3)
    assert change_line(plan, script, 1, "it should say: in the sunlit studio...", llm) == "In the sunlit studio."


def test_a_picture_scene_can_become_a_moving_clip(setup):
    tools, job_id, jobs_dir = setup
    llm = tools.services.llm
    before = to_media_review(setup)
    picture, seconds = before.scene(1).versions[-1], before.plan.segment(1).duration  # scene 1: a 4 s picture

    reviews.review_scenes(jobs_dir, job_id, llm, clips=[1])
    job = run(setup)

    assert job.plan.segment(1).type == SceneType.VIDEO and job.scene(1).versions[-1].endswith(".mp4")
    assert job.scene(1).keyframe == picture  # the clip starts from the picture already made
    assert job.plan.segment(1).duration == seconds  # same length: the narration timing stays
    assert job.options.budget_credits == job.credits_spent == 32  # the limit rose by the clip's 16 credits
    assert job.media_review_round == 1
    reviews.review_scenes(jobs_dir, job_id, llm)
    assert run(setup).status == JobStatus.AWAITING_FINAL_REVIEW  # a 5 s clip plays in its 4 s scene


def test_only_pictures_can_become_clips_and_at_most_four(setup):
    tools, job_id, jobs_dir = setup
    to_media_review(setup)
    with pytest.raises(ValueError, match="already a moving clip"):
        reviews.review_scenes(jobs_dir, job_id, tools.services.llm, clips=[VIDEO_SCENE])
    four_clips = Job(prompt="x", plan=Plan(style_bible=StyleBible(look="x"), segments=[
        Segment(index=n, type=SceneType.VIDEO if n < 5 else SceneType.IMAGE, duration=5, prompt="x") for n in range(1, 6)]))
    with pytest.raises(ValueError, match="at most 4 moving clips"):
        reviews._check_clips(four_clips, [5])


def test_picture_prompts_ask_for_no_text(setup):
    job = to_media_review(setup)
    assert scene_prompt(job, job.plan.segments[0]).endswith("No text, letters, captions or subtitles anywhere in the picture.")


def test_narration_of_the_wrong_length_is_refused_with_the_word_range(setup):
    tools, job_id, jobs_dir = setup
    to_media_review(setup)
    with pytest.raises(ValueError, match="needs 8–11 words"):
        reviews.review_scenes(jobs_dir, job_id, tools.services.llm, narration={VIDEO_SCENE: "Too short"})
    assert load_job(jobs_dir, job_id).status == JobStatus.AWAITING_MEDIA_REVIEW  # nothing changed


def test_narration_changed_on_the_final_video_is_voiced_and_rendered_again(setup):
    tools, job_id, jobs_dir = setup
    to_final_review(setup)
    spoken = count_spoken(tools)

    reviews.edit_narration(jobs_dir, job_id, tools.services.llm, {VIDEO_SCENE: NEW_WORDS})
    job = run(setup)

    assert job.status == JobStatus.AWAITING_FINAL_REVIEW
    assert job.final_videos == ["output/final_v1.mp4", "output/final_v2.mp4"]
    assert spoken == [NEW_WORDS]
    assert job.credits_spent == 16  # nothing new was bought


def test_unchanged_narration_is_not_a_change(setup):
    tools, job_id, jobs_dir = setup
    job = to_final_review(setup)
    same = job.script.lines[0].text
    with pytest.raises(ValueError, match="same as before"):
        reviews.edit_narration(jobs_dir, job_id, tools.services.llm, {1: same})


# ── No video clips at all ──────────────────────────────────────────────────


def test_a_video_with_no_clips_is_made_of_still_pictures_only(tmp_path):
    services = Services(llm=FakePlanner(15, 0), tts=FakeVoice(), images=FakeImages(), videos=FakeVideos())
    tools = VideoTools(services, tmp_path, preview_size=(160, 90))
    job = Job(prompt="a fox", options=JobOptions(max_video_scenes=0, budget_credits=0))
    save_job(job, tmp_path)
    setup = (tools, job.id, tmp_path)

    to_final_review(setup)
    job = load_job(tmp_path, job.id)
    assert {s.type.value for s in job.plan.segments} == {"image"}
    assert job.final_videos and job.credits_spent == 0 and services.videos.submitted == []
