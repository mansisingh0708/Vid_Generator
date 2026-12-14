"""Many users: logged-in access, limits, the Redis queue with workers, health and metrics. Free and
offline (fakeredis stands in for Redis; the jobs use SQLite in a temporary folder). Signing up and
logging in themselves are tested in test_auth.py."""

import shutil
import sqlite3

import fakeredis
import pytest
from fastapi.testclient import TestClient

from api import worker
from api.app import create_app
from api.job_queue import RUNNING, JobQueue
from api.limits import RateLimiter
from api.runner import JobRunner
from shared.accounts import create_account, make_token
from shared.database import DATABASE_FILE
from shared.job_store import interrupt_stopped_jobs, job_summaries, list_jobs, load_job, save_job
from shared.schemas import Job, JobStatus

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")


def fake_queue() -> JobQueue:
    return JobQueue(fakeredis.FakeRedis(decode_responses=True))


# ── Job store ──────────────────────────────────────────────────────────────


def test_jobs_are_listed_per_owner(tmp_path):
    for owner in ("sam", "sam", "kim", None):
        save_job(Job(prompt="a fox", owner=owner), tmp_path)
    assert len(list_jobs(tmp_path)) == 4
    assert len(list_jobs(tmp_path, owner="sam")) == 2
    assert len(list_jobs(tmp_path, limit=3)) == 3


def test_a_database_from_before_owners_still_opens(tmp_path):
    db = sqlite3.connect(tmp_path / DATABASE_FILE)
    db.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, status TEXT NOT NULL, prompt TEXT NOT NULL, "
               "updated_at TEXT NOT NULL, data TEXT NOT NULL)")
    old = Job(prompt="an old job")
    db.execute("INSERT INTO jobs VALUES (?, ?, ?, ?, ?)",
               (old.id, old.status.value, old.prompt, old.updated_at.isoformat(), old.model_dump_json()))
    db.commit()
    db.close()
    assert load_job(tmp_path, old.id).prompt == "an old job"
    save_job(Job(prompt="a new job", owner="sam"), tmp_path)
    assert [j.prompt for j in list_jobs(tmp_path, owner="sam")] == ["a new job"]


def test_a_job_a_worker_abandoned_becomes_interrupted(tmp_path):
    job = Job(prompt="a fox")
    job.move_to(JobStatus.PLANNING)
    save_job(job, tmp_path)
    assert interrupt_stopped_jobs(tmp_path, quiet_minutes=3) == []  # just changed: maybe just queued
    assert interrupt_stopped_jobs(tmp_path, is_running=lambda job_id: True) == []  # a worker is on it
    assert len(interrupt_stopped_jobs(tmp_path)) == 1
    job = load_job(tmp_path, job.id)
    assert job.status == JobStatus.INTERRUPTED and job.resume_status == JobStatus.PLANNING


# ── Limits and the queue ───────────────────────────────────────────────────


@pytest.mark.parametrize("client", [None, fakeredis.FakeRedis()])
def test_the_rate_limiter_counts_per_user(client):
    limiter = RateLimiter(client)
    assert [limiter.allow("sam", 2) for _ in range(3)] == [True, True, False]
    assert limiter.allow("kim", 2)


def test_a_job_is_queued_only_once_until_a_worker_finishes_it():
    queue = fake_queue()
    assert queue.push("abc123") and not queue.push("abc123")
    assert queue.is_running("abc123") and queue.length() == 1
    message = queue.pop(wait_seconds=1)
    assert message["job_id"] == "abc123" and "trace" in message
    assert queue.pop(wait_seconds=1) is None
    queue.heartbeat("abc123")
    assert queue.redis.ttl(RUNNING + "abc123") > 0  # it expires if the worker dies
    queue.finished("abc123")
    assert not queue.is_running("abc123") and queue.push("abc123")


# ── The web API with login ─────────────────────────────────────────────────


@pytest.fixture
def login_api(tmp_path):
    runner = JobRunner(tmp_path, preview=True, queue=fake_queue())  # rounds only queued: nothing runs
    create_account(tmp_path, "sam@example.com", "sams password", "Sam", requests_per_minute=50)
    create_account(tmp_path, "kim@example.com", "kims password", "Kim", requests_per_minute=3)
    keys = {"sam": make_token("sam@example.com"), "kim": make_token("kim@example.com")}
    return TestClient(create_app(runner, login=True)), keys, runner


def as_user(session: str) -> dict:
    return {"Authorization": f"Bearer {session}"}  # what scripts send; the page sends a cookie


def test_job_requests_need_a_login(login_api):
    client, keys, _ = login_api
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/jobs", headers=as_user("made-up")).status_code == 401
    assert client.get("/api/jobs", headers=as_user(keys["sam"])).json() == []
    assert client.get("/api/me", headers=as_user(keys["sam"])).json()["email"] == "sam@example.com"
    assert client.get("/health").json() == {"ok": True, "database": "ok", "queue": "ok"}  # no login needed


def test_users_only_see_their_own_jobs(login_api):
    client, keys, _ = login_api
    response = client.post("/api/jobs", json={"prompt": "a fox"}, headers=as_user(keys["sam"]))
    assert response.status_code == 201 and response.json()["owner"] == "sam@example.com"
    job_id = response.json()["id"]
    assert response.json()["running"]  # queued for a worker
    assert client.get(f"/api/jobs/{job_id}", headers=as_user(keys["sam"])).status_code == 200
    assert client.get(f"/api/jobs/{job_id}", headers=as_user(keys["kim"])).status_code == 404
    assert client.post(f"/api/jobs/{job_id}/cancel", headers=as_user(keys["kim"])).status_code == 404
    assert client.get("/api/jobs", headers=as_user(keys["kim"])).json() == []


def test_there_is_no_daily_limit_on_videos(login_api):
    """Credits are the only limit on how many videos someone makes (user's decision, 2026-12-04)."""
    client, keys, _ = login_api
    codes = [client.post("/api/jobs", json={"prompt": "a fox"}, headers=as_user(keys["sam"])).status_code
             for _ in range(8)]
    assert codes == [201] * 8


def test_the_requests_per_minute_limit(login_api):
    client, keys, _ = login_api
    codes = [client.get("/api/jobs", headers=as_user(keys["kim"])).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


def test_a_full_queue_refuses_new_jobs(login_api, monkeypatch):
    client, keys, runner = login_api
    monkeypatch.setattr(runner.queue, "length", lambda: 10_000)
    response = client.post("/api/jobs", json={"prompt": "a fox"}, headers=as_user(keys["sam"]))
    assert response.status_code == 503 and response.headers["Retry-After"] == "60"


def test_metrics_are_counted(login_api):
    client, keys, _ = login_api
    client.get("/api/jobs", headers=as_user(keys["sam"]))
    client.get("/api/jobs")
    text = client.get("/metrics").text
    assert 'cinemorph_http_requests_total{method="GET",route="/api/jobs",status="200"}' in text
    assert 'cinemorph_refused_total{reason="login"}' in text
    assert "cinemorph_queue_length" in text


# ── A worker runs what the web server queued ───────────────────────────────


@needs_ffmpeg
def test_a_worker_runs_the_rounds_the_web_server_queues(tmp_path):
    queue = fake_queue()
    client = TestClient(create_app(JobRunner(tmp_path, preview=True, queue=queue)))
    worker_runner = JobRunner(tmp_path, preview=True)  # the worker's own runner, without a queue

    def worker_takes_next():
        worker.work_on(worker_runner, queue, queue.pop(wait_seconds=1))

    job_id = client.post("/api/jobs", json={"prompt": "a fox in an autumn forest", "auto": False}).json()["id"]
    assert client.post(f"/api/jobs/{job_id}/resume").status_code == 409  # already queued
    worker_takes_next()
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "awaiting_plan_review" and not job["running"]

    client.post(f"/api/jobs/{job_id}/plan", json={})
    worker_takes_next()  # script, voice, every scene
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "awaiting_media_review"
    assert all(scene["status"] == "ready" for scene in job["scenes"])

    client.post(f"/api/jobs/{job_id}/scenes", json={})
    worker_takes_next()  # render
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "awaiting_final_review"
    assert queue.length() == 0


def test_the_job_list_reads_only_what_it_shows(tmp_path):
    save_job(Job(prompt="older", owner="sam"), tmp_path)
    newer = Job(prompt="newer", owner="sam")
    save_job(newer, tmp_path)
    rows = job_summaries(tmp_path, owner="sam", limit=1)
    assert rows == [{"id": newer.id, "title": None, "prompt": "newer", "status": "started",
                     "updated_at": newer.updated_at.isoformat()}]
    queue = fake_queue()
    queue.push(newer.id)
    assert queue.running_jobs([newer.id, "other"]) == {newer.id}
