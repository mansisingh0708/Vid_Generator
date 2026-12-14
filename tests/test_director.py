"""The director loop: it runs the tools in a fixed order, and no AI picks the next one."""

import shutil

import pytest

from agent import director as director_module
from agent import reviews
from agent.director import NextStep, build_round_graph, run_round
from agent.tools import VideoTools
from core.media.providers import ProviderError
from core.media.fake_providers import FakeImages, FakePlanner, FakeVideos, FakeVoice
from core.pipeline import Services, load_job, save_job
from shared.paths import JobPaths
from shared.schemas import Job, JobOptions, JobStatus

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")


@pytest.fixture
def setup(tmp_path):
    services = Services(llm=FakePlanner(15, 1), tts=FakeVoice(), images=FakeImages(), videos=FakeVideos())
    tools = VideoTools(services, tmp_path, preview_size=(90, 160))
    job = Job(prompt="a fox in an autumn forest", options=JobOptions(max_video_scenes=1, budget_credits=16))
    save_job(job, tmp_path)
    return tools, job.id, tmp_path


def tools_called(notes: list[str]) -> list[str]:
    return [note.split(" -> ")[0] for note in notes]


def test_the_director_stops_at_each_review_and_finishes_the_video(setup):
    tools, job_id, jobs_dir = setup

    # Round 1: plan, then ask the user.
    notes = run_round(tools, job_id)
    assert tools_called(notes) == ["plan_storyboard", "request_user_review(plan)"]
    assert load_job(jobs_dir, job_id).status == JobStatus.AWAITING_PLAN_REVIEW

    # Round 2: the user approved, so script, voice, every scene, then ask again.
    reviews.approve_plan(jobs_dir, job_id)
    notes = run_round(tools, job_id)
    assert tools_called(notes) == [
        "write_script", "synthesize_voice", "generate_image(1)", "generate_video(2)",
        "generate_image(3)", "generate_image(4)", "request_user_review(media)",
    ]
    assert "reviewing all the scenes" in notes[-1]
    assert load_job(jobs_dir, job_id).credits_spent == 16

    # Round 3: every scene approved, so render and ask once more.
    reviews.review_scenes(jobs_dir, job_id, tools.services.llm)
    notes = run_round(tools, job_id)
    assert tools_called(notes) == ["render_final_video", "request_user_review(final_video)"]
    assert load_job(jobs_dir, job_id).final_videos == ["output/final_v1.mp4"]
    assert reviews.finish(jobs_dir, job_id).status == JobStatus.DONE


def test_no_ai_is_asked_which_tool_comes_next(setup):
    """The AI writes the plan and the script, and nothing else."""
    tools, job_id, jobs_dir = setup
    generate, forms = tools.services.llm.generate, []

    def remember(system, user, schema):
        forms.append(schema.__name__)
        return generate(system, user, schema)

    tools.services.llm.generate = remember
    run_round(tools, job_id)
    reviews.approve_plan(jobs_dir, job_id)
    run_round(tools, job_id)
    assert "PlanDraft" in forms and "ScriptDraft" in forms and "NextStep" not in forms


def test_plan_changes_make_a_new_plan_and_ask_again(setup):
    tools, job_id, jobs_dir = setup
    run_round(tools, job_id)
    reviews.change_plan(jobs_dir, job_id, "make it night time", tools.services.llm)
    assert tools_called(run_round(tools, job_id)) == ["plan_storyboard", "request_user_review(plan)"]
    assert load_job(jobs_dir, job_id).feedback is None


def test_a_stuck_round_gives_up_instead_of_looping(setup, monkeypatch):
    tools, job_id, jobs_dir = setup
    monkeypatch.setattr(director_module, "usual_next_step", lambda job, started: NextStep(tool="render_final_video", why="test"))
    notes = run_round(tools, job_id)  # far too early: refused every time
    assert "Render only after" in notes[0]
    assert len(notes) == 4 and "did not work" in notes[-1]  # 3 mistakes, then it stops


def test_the_director_tries_a_failed_scene_again(setup):
    tools, job_id, jobs_dir = setup
    run_round(tools, job_id)
    reviews.approve_plan(jobs_dir, job_id)
    draw = tools.services.images.generate
    failed = []

    def scene_1_fails_once(prompt, aspect_ratio, target):
        if "scene_1_" in target.name and not failed:
            failed.append(target)
            raise RuntimeError("image service down")
        draw(prompt, aspect_ratio, target)

    tools.services.images.generate = scene_1_fails_once
    run_round(tools, job_id)
    assert failed and load_job(jobs_dir, job_id).status == JobStatus.AWAITING_MEDIA_REVIEW


def test_a_scene_that_keeps_failing_stops_the_round_and_keeps_its_error(setup):
    """As with job a8f65cffc64c (2026-12-04): the picture service refused one scene every time.
    The round used to retry it until its steps ran out, and the real error was overwritten."""
    tools, job_id, jobs_dir = setup
    run_round(tools, job_id)
    reviews.approve_plan(jobs_dir, job_id)
    draw = tools.services.images.generate

    def scene_1_is_refused(prompt, aspect_ratio, target):
        if "scene_1_" in target.name:
            raise ProviderError("Cloudflare image request failed (400): Input prompt contains NSFW content")
        draw(prompt, aspect_ratio, target)

    tools.services.images.generate = scene_1_is_refused
    notes = run_round(tools, job_id)
    # 3 starts, or 4 when the third failure lands just after the director looked (background work)
    assert "Scene 1 failed" in notes[-1] and "times in a row" in notes[-1] and "NSFW" in notes[-1]

    tools.wait_for_background_work(job_id)
    tools.pause_for_user(job_id, "The director stopped.")  # what the server does when a round ends like this
    job = load_job(jobs_dir, job_id)
    assert job.status == JobStatus.NEEDS_INPUT and "NSFW" in job.last_error
    assert "background_failed" in JobPaths.for_job(jobs_dir, job_id).events_file.read_text(encoding="utf-8")


def test_running_out_of_steps_says_so(setup, monkeypatch):
    tools, job_id, jobs_dir = setup
    monkeypatch.setattr(director_module, "MAX_STEPS", 1)
    notes = run_round(tools, job_id)
    assert notes[-1] == "Stopping: 1 steps without reaching a review."


def test_a_round_is_a_langgraph_graph_that_pauses_for_the_user(setup):
    tools, job_id, jobs_dir = setup
    graph = build_round_graph(tools).get_graph()
    assert set(graph.nodes) == {"__start__", "choose", "act", "wait_for_user", "__end__"}

    run_round(tools, job_id)  # plans, then asks for the plan review
    events = (jobs_dir / job_id / "events.jsonl").read_text(encoding="utf-8")
    assert '"agent_paused"' in events


def test_the_round_ends_when_the_job_is_finished(setup):
    tools, job_id, jobs_dir = setup
    job = load_job(jobs_dir, job_id)
    job.move_to(JobStatus.CANCELLED)
    save_job(job, jobs_dir)
    assert run_round(tools, job_id) == []
