"""The director loop, with a scripted stand-in for the AI's choices."""

import shutil

import pytest

from agent import director as director_module
from agent import reviews
from agent.director import NextStep, SimpleDirector, build_round_graph, job_summary, run_round
from agent.tools import VideoTools
from core.llm import LLMBadOutput
from core.media.providers import ProviderError
from core.media.fake_providers import FakeImages, FakePlanner, FakeVideos, FakeVoice
from core.pipeline import Services, load_job, save_job
from shared.paths import JobPaths
from shared.schemas import Job, JobOptions, JobStatus

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")


class ScriptedDirector:
    """An ``LLM`` that returns the given steps in order (or raises one, if it is an error),
    and records what it was told."""

    def __init__(self, *steps: NextStep):
        self.steps = list(steps)
        self.summaries: list[str] = []

    def generate(self, system, user, schema):
        self.summaries.append(user)
        if not self.steps:
            raise AssertionError(f"The director ran out of steps. Last summary:\n{user}")
        next_step = self.steps.pop(0)
        if isinstance(next_step, Exception):
            raise next_step
        return next_step


def step(tool, scene=None, review=None):
    return NextStep(tool=tool, scene=scene, review=review, why="test")


@pytest.fixture
def setup(tmp_path):
    services = Services(llm=FakePlanner(15, 1), tts=FakeVoice(), images=FakeImages(), videos=FakeVideos())
    tools = VideoTools(services, tmp_path, preview_size=(90, 160))
    job = Job(prompt="a fox in an autumn forest", options=JobOptions(max_video_scenes=1, budget_credits=16))
    save_job(job, tmp_path)
    return tools, job.id, tmp_path


def test_the_director_stops_at_each_review_and_finishes_the_video(setup):
    tools, job_id, jobs_dir = setup

    # Round 1: plan, then ask the user.
    notes = run_round(tools, job_id, ScriptedDirector(step("plan_storyboard"), step("request_user_review", review="plan")))
    assert len(notes) == 2 and "reviewing the plan" in notes[-1]
    assert load_job(jobs_dir, job_id).status == JobStatus.AWAITING_PLAN_REVIEW

    # Round 2: the user approved, so script, voice, every scene, then ask again.
    reviews.approve_plan(jobs_dir, job_id)
    notes = run_round(tools, job_id, ScriptedDirector(
        step("write_script"), step("synthesize_voice"),
        step("generate_image", scene=1), step("generate_video", scene=2),
        step("generate_image", scene=3), step("generate_image", scene=4),
        step("request_user_review", review="media"),
    ))
    assert "reviewing all the scenes" in notes[-1]
    assert load_job(jobs_dir, job_id).credits_spent == 16

    # Round 3: every scene approved, so render and ask once more.
    reviews.review_scenes(jobs_dir, job_id, tools.services.llm)
    notes = run_round(tools, job_id, ScriptedDirector(step("render_final_video"), step("request_user_review", review="final_video")))
    assert "final_v1.mp4" in notes[0]
    assert reviews.finish(jobs_dir, job_id).status == JobStatus.DONE


def test_after_a_refused_choice_the_usual_order_decides(setup):
    tools, job_id, jobs_dir = setup
    director = ScriptedDirector(
        step("render_final_video"),                  # far too early: refused
        step("request_user_review", review="plan"),  # the AI's next turn, after the rules planned
    )
    notes = run_round(tools, job_id, director)

    assert "Render only after" in notes[0]
    assert notes[1].startswith("plan_storyboard ->")  # chosen by the usual order, not the AI
    assert load_job(jobs_dir, job_id).status == JobStatus.AWAITING_PLAN_REVIEW
    assert "Render only after" in director.summaries[-1]  # the mistake is shown back to the AI
    assert "Usual next step: request_user_review(plan)" in director.summaries[-1]


def test_an_ai_that_keeps_choosing_plan_storyboard_still_gets_the_video_made(setup):
    """Seen for real (2026-12-04): gpt-5-nano chose plan_storyboard 3 times for an approved plan."""
    tools, job_id, jobs_dir = setup
    run_round(tools, job_id, SimpleDirector(jobs_dir, job_id))
    reviews.approve_plan(jobs_dir, job_id)

    director = ScriptedDirector(*[step("plan_storyboard")] * 20)
    notes = run_round(tools, job_id, director)

    assert "Usual next step: write_script" in director.summaries[0]
    assert notes[1].startswith("write_script ->")  # the rules took over after the first refusal
    assert not any("did not work" in note for note in notes)
    job = load_job(jobs_dir, job_id)
    assert job.status == JobStatus.AWAITING_MEDIA_REVIEW and job.script is not None


def test_the_summary_shows_what_the_user_asked_for(setup):
    tools, job_id, jobs_dir = setup
    run_round(tools, job_id, ScriptedDirector(step("plan_storyboard"), step("request_user_review", review="plan")))
    reviews.change_plan(jobs_dir, job_id, "make it night time", tools.services.llm)

    summary = job_summary(load_job(jobs_dir, job_id))
    assert "make it night time" in summary
    assert "1. image 4s — pending" in summary and "awaiting_plan_review" in summary


def test_a_stuck_round_gives_up_instead_of_looping(setup, monkeypatch):
    tools, job_id, jobs_dir = setup
    monkeypatch.setattr(director_module, "usual_next_step", lambda job, started: step("render_final_video"))
    director = ScriptedDirector(*[step("render_final_video")] * 10)  # always wrong, and so are the rules
    notes = run_round(tools, job_id, director)
    assert len(notes) == 4 and "did not work" in notes[-1]  # 3 mistakes, then it stops


def test_the_free_simple_director_runs_a_whole_job(setup):
    tools, job_id, jobs_dir = setup
    director = SimpleDirector(jobs_dir, job_id)

    run_round(tools, job_id, director)
    reviews.approve_plan(jobs_dir, job_id)
    run_round(tools, job_id, director)   # script, voice and all 4 scenes, then the media review
    reviews.review_scenes(jobs_dir, job_id, tools.services.llm)
    run_round(tools, job_id, director)

    job = load_job(jobs_dir, job_id)
    assert job.status == JobStatus.AWAITING_FINAL_REVIEW and job.final_videos == ["output/final_v1.mp4"]


def test_the_free_director_tries_a_failed_scene_again(setup):
    tools, job_id, jobs_dir = setup
    run_round(tools, job_id, SimpleDirector(jobs_dir, job_id))
    reviews.approve_plan(jobs_dir, job_id)
    draw = tools.services.images.generate
    failed = []

    def scene_1_fails_once(prompt, aspect_ratio, target):
        if "scene_1_" in target.name and not failed:
            failed.append(target)
            raise RuntimeError("image service down")
        draw(prompt, aspect_ratio, target)

    tools.services.images.generate = scene_1_fails_once
    run_round(tools, job_id, SimpleDirector(jobs_dir, job_id))
    assert failed and load_job(jobs_dir, job_id).status == JobStatus.AWAITING_MEDIA_REVIEW


def test_a_scene_that_keeps_failing_stops_the_round_and_keeps_its_error(setup):
    """As with job a8f65cffc64c (2026-12-04): the picture service refused one scene every time.
    The round used to retry it until its 25 steps ran out, and the real error was overwritten."""
    tools, job_id, jobs_dir = setup
    run_round(tools, job_id, SimpleDirector(jobs_dir, job_id))
    reviews.approve_plan(jobs_dir, job_id)
    draw = tools.services.images.generate

    def scene_1_is_refused(prompt, aspect_ratio, target):
        if "scene_1_" in target.name:
            raise ProviderError("Cloudflare image request failed (400): Input prompt contains NSFW content")
        draw(prompt, aspect_ratio, target)

    tools.services.images.generate = scene_1_is_refused
    notes = run_round(tools, job_id, SimpleDirector(jobs_dir, job_id))
    assert "Scene 1 failed 3 times" in notes[-1] and "NSFW" in notes[-1]

    tools.wait_for_background_work(job_id)
    tools.pause_for_user(job_id, "The director stopped.")  # what the server does when a round ends like this
    job = load_job(jobs_dir, job_id)
    assert job.status == JobStatus.NEEDS_INPUT and "NSFW" in job.last_error
    assert "background_failed" in JobPaths.for_job(jobs_dir, job_id).events_file.read_text(encoding="utf-8")


def test_running_out_of_steps_says_so(setup, monkeypatch):
    tools, job_id, jobs_dir = setup
    monkeypatch.setattr(director_module, "MAX_STEPS", 1)
    notes = run_round(tools, job_id, ScriptedDirector(step("plan_storyboard")))
    assert notes[-1] == "Stopping: 1 steps without reaching a review."


def test_a_round_is_a_langgraph_graph_that_pauses_for_the_user(setup):
    tools, job_id, jobs_dir = setup
    graph = build_round_graph(tools, SimpleDirector(jobs_dir, job_id)).get_graph()
    assert set(graph.nodes) == {"__start__", "choose", "act", "wait_for_user", "__end__"}

    run_round(tools, job_id, SimpleDirector(jobs_dir, job_id))  # plans, then asks for the plan review
    events = (jobs_dir / job_id / "events.jsonl").read_text(encoding="utf-8")
    assert '"agent_paused"' in events


def test_the_round_ends_when_the_job_is_finished(setup):
    tools, job_id, jobs_dir = setup
    job = load_job(jobs_dir, job_id)
    job.move_to(JobStatus.CANCELLED)
    save_job(job, jobs_dir)
    assert run_round(tools, job_id, ScriptedDirector()) == []


def test_an_unreadable_answer_is_asked_again_instead_of_stopping(setup):
    """Seen for real (2026-12-01): one garbled answer from the AI stopped the whole round."""
    tools, job_id, jobs_dir = setup
    garbled = LLMBadOutput("Reply did not match NextStep")
    run_round(tools, job_id, ScriptedDirector(garbled, step("plan_storyboard"), garbled, garbled,
                                              step("request_user_review", review="plan")))
    assert load_job(jobs_dir, job_id).status == JobStatus.AWAITING_PLAN_REVIEW


def test_the_director_stops_after_three_unreadable_answers_in_a_row(setup):
    tools, job_id, _ = setup
    garbled = LLMBadOutput("Reply did not match NextStep")
    notes = run_round(tools, job_id, ScriptedDirector(garbled, garbled, garbled))
    assert "unusable" in notes[-1]
