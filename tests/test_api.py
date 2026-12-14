"""The web API in free mode: placeholder media and the rule-based director, no cost."""

import shutil

import pytest
from fastapi.testclient import TestClient

from agent import reviews
from api.app import create_app
from api.runner import JobRunner
from core.pipeline import load_job, save_job
from shared.schemas import JobStatus

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")


@pytest.fixture
def api(tmp_path):
    runner = JobRunner(tmp_path, preview=True)
    return TestClient(create_app(runner)), runner


def wait_for(api, job_id) -> dict:
    """Let the director's background round finish, then return the job."""
    client, runner = api
    runner.wait(job_id, timeout=120)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert not job["running"]
    return job


def new_job(api, **body) -> str:
    """A job that stops at all three reviews (most tests here check those). The web app's own
    jobs are "auto": see test_a_prompt_goes_straight_to_the_finished_video."""
    response = api[0].post("/api/jobs", json={"prompt": "a fox in an autumn forest", "auto": False, **body})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def test_a_prompt_goes_straight_to_the_finished_video(api):
    """No plan or scene review: the first stop is the final video, where everything can be changed."""
    client, _ = api
    job_id = new_job(api, auto=True)
    job = wait_for(api, job_id)
    assert job["status"] == "awaiting_final_review", job["last_error"]
    assert job["final_videos"] == ["output/final_v1.mp4"] and job["credits_spent"] == 16
    assert job["render_settings"]["fast_paced"]  # an advert starts fast-paced
    assert all(scene["status"] == "approved" for scene in job["scenes"])

    # From the final video: a new picture for scene 1, and zoom in only. (An advert has no pace slider.)
    settings = {**job["render_settings"], "motion": "zoom_in"}
    assert client.post(f"/api/jobs/{job_id}/change", json={"speeds": {"2": 1.2}}).status_code == 409
    response = client.post(f"/api/jobs/{job_id}/change", json={
        "changes": {"1": "brighter colours"}, "settings": settings})
    assert response.status_code == 200, response.text
    job = wait_for(api, job_id)
    assert job["status"] == "awaiting_final_review", job["last_error"]
    assert job["final_videos"] == ["output/final_v1.mp4", "output/final_v2.mp4"]
    assert len(job["scenes"][0]["versions"]) == 2 and job["script"]["lines"][1]["speed"] == 1.0
    assert job["render_settings"]["motion"] == "zoom_in"

    # Nothing changed: refused, and nothing is made.
    assert client.post(f"/api/jobs/{job_id}/change", json={}).status_code == 409
    assert client.post(f"/api/jobs/{job_id}/final").json()["status"] == "done"


def test_a_whole_video_through_the_three_reviews(api):
    client, _ = api
    job_id = new_job(api)
    assert wait_for(api, job_id)["status"] == "awaiting_plan_review"

    # Review 1: approve the plan. The director makes the script, voice and every scene.
    client.post(f"/api/jobs/{job_id}/plan", json={})
    job = wait_for(api, job_id)
    assert job["status"] == "awaiting_media_review" and job["credits_spent"] == 16
    first = job["scenes"][0]["versions"][-1]
    assert client.get(f"/api/jobs/{job_id}/files/{first}").content  # the page can show it

    # Review 2: redo scene 1 only.
    client.post(f"/api/jobs/{job_id}/scenes", json={"changes": {"1": "brighter colours"}})
    job = wait_for(api, job_id)
    assert job["status"] == "awaiting_media_review" and len(job["scenes"][0]["versions"]) == 2
    assert job["scenes"][1]["status"] == "approved"

    # Approve the rest: the director renders.
    client.post(f"/api/jobs/{job_id}/scenes", json={})
    job = wait_for(api, job_id)
    assert job["status"] == "awaiting_final_review" and job["final_videos"] == ["output/final_v1.mp4"]

    # Review 3: done.
    assert client.post(f"/api/jobs/{job_id}/final").json()["status"] == "done"
    assert [j["id"] for j in client.get("/api/jobs").json()] == [job_id]


def test_asking_for_plan_changes_makes_a_new_plan(api):
    client, runner = api
    job_id = new_job(api)
    wait_for(api, job_id)
    client.post(f"/api/jobs/{job_id}/plan", json={"changes": "make it night time"})
    job = wait_for(api, job_id)
    assert job["status"] == "awaiting_plan_review" and job["feedback"] is None  # re-planned with it
    assert "make it night time" in (runner.jobs_dir / job_id / "events.jsonl").read_text(encoding="utf-8")


def test_answering_the_wrong_review_is_refused(api):
    client, _ = api
    job_id = new_job(api)
    wait_for(api, job_id)
    response = client.post(f"/api/jobs/{job_id}/final")
    assert response.status_code == 409 and "awaiting plan review" in response.json()["detail"]


def test_cancel(api):
    client, _ = api
    job_id = new_job(api)
    wait_for(api, job_id)
    assert client.post(f"/api/jobs/{job_id}/cancel").json()["status"] == "cancelled"
    assert client.post(f"/api/jobs/{job_id}/cancel").status_code == 409  # already finished


def test_a_job_interrupted_by_a_restart_can_be_resumed(tmp_path):
    # Get a job to the middle of making its scenes, then "restart" the server.
    first = TestClient(create_app(JobRunner(tmp_path, preview=True)))
    job_id = first.post("/api/jobs", json={"prompt": "a fox", "auto": False}).json()["id"]
    first.app.state.runner.wait(job_id, timeout=60)
    reviews.approve_plan(tmp_path, job_id)
    first.app.state.runner.tools(load_job(tmp_path, job_id)).write_script(job_id)  # now 'generating'
    # ...and the server dies before any scene is made.

    runner = JobRunner(tmp_path, preview=True)
    client = TestClient(create_app(runner))
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "interrupted"

    client.post(f"/api/jobs/{job_id}/resume")
    runner.wait(job_id, timeout=120)
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "awaiting_media_review"


def test_a_stuck_director_leaves_the_job_waiting_for_the_user(api, monkeypatch):
    client, runner = api
    job_id = new_job(api)
    wait_for(api, job_id)
    client.post(f"/api/jobs/{job_id}/plan", json={})
    wait_for(api, job_id)
    # Pretend the voice service is down: the director can never ask for the media review.
    job = load_job(runner.jobs_dir, job_id)
    job.move_to(JobStatus.GENERATING)
    job.voice_file = None
    save_job(job, runner.jobs_dir)

    def broken_voice(*args):
        raise OSError("TTS is down")

    monkeypatch.setattr("agent.tools.synthesize_voice", broken_voice)
    runner.start_round(job_id)
    job = wait_for(api, job_id)
    assert job["status"] == "needs_input" and job["resume_status"] == "generating"
    assert job["last_error"]


def test_files_outside_the_media_folders_are_not_served(api):
    client, runner = api
    job_id = new_job(api)
    wait_for(api, job_id)
    for path in ("events.jsonl", "../jobs.db", "media/../../jobs.db", "media/nothing.png"):
        assert client.get(f"/api/jobs/{job_id}/files/{path}").status_code == 404, path
    assert client.get("/api/jobs/not-a-job").status_code == 404


def test_a_length_with_no_placeholder_plan_is_refused(api):
    response = api[0].post("/api/jobs", json={"prompt": "a fox", "seconds": 6})
    assert response.status_code == 400 and api[0].get("/api/jobs").json() == []


def test_an_answer_waits_until_the_director_has_really_stopped(api):
    """A round that just asked for a review still tidies up for a moment. An answer sent then
    would be undone by that tidying, so it is refused (409) and the page tries again."""
    client, runner = api
    job_id = new_job(api)
    assert wait_for(api, job_id)["status"] == "awaiting_plan_review"
    runner.is_running = lambda job_id: True  # as if the round were still finishing
    response = client.post(f"/api/jobs/{job_id}/plan", json={})
    assert response.status_code == 409
    assert load_job(runner.jobs_dir, job_id).status == JobStatus.AWAITING_PLAN_REVIEW
