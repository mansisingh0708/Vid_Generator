"""Credits (none at sign-up, 4 per video and 16 per clip in real mode), buying packs through
Razorpay, and the video history (rename, delete). Free and offline: Razorpay and the video service are faked."""

import dataclasses
import hashlib
import hmac
import shutil
import sqlite3

import fakeredis
import pytest
from fastapi.testclient import TestClient

from agent import reviews
from agent.director import run_round
from agent.tools import VideoTools
from api import payments
from api.app import create_app
from api.job_queue import JobQueue
from api.runner import JobRunner
from core.media.fake_providers import FakeImages, FakePlanner, FakeVideos, FakeVoice
from core.media.providers import MaybeBought, ProviderError, VideoTaskFailed
from core.planning.guardrails import InputVerdict
from core.pipeline import Services, load_job, save_job
from shared.accounts import create_account, find_account, give_credits, make_token, take_credits
from shared.config import get_settings
from shared.database import DATABASE_FILE
from shared.paths import JobPaths
from shared.schemas import Job, JobOptions, JobStatus
from tests.fakes import FakeLLM

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
SAM = "sam@example.com"


# ── The account's credits ──────────────────────────────────────────────────


def account_with_credits(jobs_dir, email=SAM, credits=48.0) -> None:
    """An account that has bought some credits (new accounts start with none)."""
    create_account(jobs_dir, email, "a long password")
    give_credits(jobs_dir, email, credits)


def test_a_new_account_has_no_credits_and_cannot_overspend(tmp_path):
    create_account(tmp_path, SAM, "a long password")
    assert find_account(tmp_path, SAM).credits == 0
    assert not take_credits(tmp_path, SAM, 1)
    give_credits(tmp_path, SAM, 48)
    assert take_credits(tmp_path, SAM, 16) and take_credits(tmp_path, SAM, 32)
    assert not take_credits(tmp_path, SAM, 1)  # nothing left: nothing taken


def test_accounts_made_before_credits_existed_still_open(tmp_path):
    db = sqlite3.connect(tmp_path / DATABASE_FILE)
    db.execute("CREATE TABLE accounts (email TEXT PRIMARY KEY, name TEXT NOT NULL, password_hash TEXT, "
               "google_id TEXT UNIQUE, active INTEGER NOT NULL, jobs_per_day INTEGER NOT NULL, "
               "requests_per_minute INTEGER NOT NULL, created_at TEXT NOT NULL)")
    db.execute("INSERT INTO accounts VALUES ('old@example.com', 'Old', NULL, NULL, 1, 5, 120, '2026-12-01')")
    db.commit()
    db.close()
    assert find_account(tmp_path, "old@example.com").credits == 0
    create_account(tmp_path, SAM, "a long password")  # old columns (active, jobs_per_day) still get a value


# ── Paying for real clips ──────────────────────────────────────────────────


class BrokenVideos(FakeVideos):
    def submit(self, prompt, keyframe, seconds, aspect_ratio):
        raise ProviderError("Kie.ai is down")


@pytest.fixture
def owned_job(tmp_path):
    """A one-clip job owned by Sam (who has 48 credits), and tools that charge accounts (as in real mode)."""
    account_with_credits(tmp_path)
    job = Job(prompt="a fox in an autumn forest", owner=SAM, options=JobOptions(max_video_scenes=1, budget_credits=16))
    save_job(job, tmp_path)

    def tools(videos=None, charge=True):
        services = Services(FakePlanner(15, 1), FakeVoice(), FakeImages(), videos or FakeVideos())
        return VideoTools(services, tmp_path, preview_size=(90, 160), charge_accounts=charge)

    return tmp_path, job.id, tools


def make_scenes(jobs_dir, job_id, tools) -> Job:
    run_round(tools, job_id)  # plan
    reviews.approve_plan(jobs_dir, job_id)
    run_round(tools, job_id)  # script, voice, scenes (buys the clip)
    tools.wait_for_background_work(job_id)
    return load_job(jobs_dir, job_id)


@needs_ffmpeg
def test_a_real_clip_takes_16_credits_from_the_owner(owned_job):
    jobs_dir, job_id, tools = owned_job
    job = make_scenes(jobs_dir, job_id, tools())
    assert job.status == JobStatus.AWAITING_MEDIA_REVIEW
    assert find_account(jobs_dir, SAM).credits == 48 - 16


@needs_ffmpeg
def test_free_mode_takes_no_credits(owned_job):
    jobs_dir, job_id, tools = owned_job
    make_scenes(jobs_dir, job_id, tools(charge=False))
    assert find_account(jobs_dir, SAM).credits == 48


@needs_ffmpeg
def test_too_few_credits_pauses_before_buying(owned_job):
    jobs_dir, job_id, tools = owned_job
    take_credits(jobs_dir, SAM, 40)  # 8 left, a clip costs 16
    videos = FakeVideos()
    job = make_scenes(jobs_dir, job_id, tools(videos))
    assert job.status == JobStatus.NEEDS_INPUT and job.over_budget_scene is not None
    assert "Your account has 8 credits" in job.last_error
    assert videos.submitted == [] and find_account(jobs_dir, SAM).credits == 8


@needs_ffmpeg
def test_a_failed_purchase_gives_the_credits_back(owned_job):
    jobs_dir, job_id, tools = owned_job
    job = make_scenes(jobs_dir, job_id, tools(BrokenVideos()))  # the director tries a few times, then stops
    assert "Kie.ai is down" in job.last_error
    assert find_account(jobs_dir, SAM).credits == 48  # every failed purchase gave its credits back


class NoClearAnswer(FakeVideos):
    """The connection is lost while ordering: the clip may or may not exist."""

    def __init__(self):
        super().__init__()
        self.orders = 0

    def submit(self, prompt, keyframe, seconds, aspect_ratio):
        self.orders += 1
        raise MaybeBought("Lost the connection while submitting a video clip.")


@needs_ffmpeg
def test_an_order_with_no_clear_answer_is_never_sent_again_by_itself(owned_job):
    jobs_dir, job_id, tools = owned_job
    videos = NoClearAnswer()
    box = tools(videos)
    job = make_scenes(jobs_dir, job_id, box)
    assert videos.orders == 1  # a second order could pay twice: the user decides
    assert job.status == JobStatus.NEEDS_INPUT and "Lost the connection" in job.last_error
    assert find_account(jobs_dir, SAM).credits == 48

    box.services.videos = FakeVideos()
    box.resume(job_id)
    run_round(box, job_id)
    assert load_job(jobs_dir, job_id).status == JobStatus.AWAITING_MEDIA_REVIEW


class FailingClips(FakeVideos):
    def download(self, task_id, target):
        raise VideoTaskFailed("generation failed")


@needs_ffmpeg
def test_a_clip_that_fails_gives_the_credits_back(owned_job):
    """Bought, but Kie.ai could not make it: a still picture stands in, and the credits come back."""
    jobs_dir, job_id, tools = owned_job
    job = make_scenes(jobs_dir, job_id, tools(FailingClips()))
    assert job.status == JobStatus.AWAITING_MEDIA_REVIEW
    assert any(scene.is_fallback for scene in job.scenes)
    assert find_account(jobs_dir, SAM).credits == 48 and job.credits_spent == 0


# ── Buying credits with Razorpay (faked) ───────────────────────────────────


@pytest.fixture
def shop(tmp_path, monkeypatch):
    settings = dataclasses.replace(get_settings(), razorpay_key_id="rzp_test_abc", razorpay_key_secret="test-secret")
    monkeypatch.setattr(payments, "get_settings", lambda: settings)
    monkeypatch.setattr(payments, "razorpay_order", lambda amount, receipt, notes: {"id": f"order_{receipt}"})
    account_with_credits(tmp_path)
    create_account(tmp_path, "kim@example.com", "a long password")
    client = TestClient(create_app(JobRunner(tmp_path, preview=True), login=True))
    sessions = {"sam": make_token(SAM), "kim": make_token("kim@example.com")}
    return client, sessions


def as_user(session):
    return {"Authorization": f"Bearer {session}"}


def signed(order_id, payment_id, secret="test-secret"):
    return hmac.new(secret.encode(), f"{order_id}|{payment_id}".encode(), hashlib.sha256).hexdigest()


def test_buying_a_pack_adds_its_credits_once(shop):
    client, sessions = shop
    sam = as_user(sessions["sam"])
    info = client.get("/api/credits", headers=sam).json()
    assert info["credits"] == 48 and info["payments_ready"] and {p["id"] for p in info["packs"]} == {"starter", "creator"}

    order = client.post("/api/credits/order", json={"pack": "starter"}, headers=sam).json()
    assert order["amount"] == 9900 and order["currency"] == "INR" and order["key_id"] == "rzp_test_abc"
    paid = {"order_id": order["order_id"], "payment_id": "pay_1", "signature": signed(order["order_id"], "pay_1")}

    assert client.post("/api/credits/verify", json=paid, headers=sam).json() == {"added": 100, "credits": 148}
    assert client.post("/api/credits/verify", json=paid, headers=sam).json() == {"added": 0, "credits": 148}


def test_a_forged_payment_adds_nothing(shop):
    client, sessions = shop
    sam = as_user(sessions["sam"])
    order = client.post("/api/credits/order", json={"pack": "creator"}, headers=sam).json()
    forged = {"order_id": order["order_id"], "payment_id": "pay_1", "signature": signed(order["order_id"], "pay_1", "guess")}
    assert client.post("/api/credits/verify", json=forged, headers=sam).status_code == 400
    assert client.get("/api/credits", headers=sam).json()["credits"] == 48


def test_nobody_can_claim_someone_elses_order(shop):
    client, sessions = shop
    order = client.post("/api/credits/order", json={"pack": "starter"}, headers=as_user(sessions["sam"])).json()
    paid = {"order_id": order["order_id"], "payment_id": "pay_1", "signature": signed(order["order_id"], "pay_1")}
    assert client.post("/api/credits/verify", json=paid, headers=as_user(sessions["kim"])).status_code == 404


def test_without_razorpay_keys_nothing_can_be_bought(shop, monkeypatch):
    client, sessions = shop
    monkeypatch.setattr(payments, "payments_ready", lambda: False)
    response = client.post("/api/credits/order", json={"pack": "starter"}, headers=as_user(sessions["sam"]))
    assert response.status_code == 503 and "not set up" in response.json()["detail"]


# ── The history: rename and delete ─────────────────────────────────────────


@pytest.fixture
def history(tmp_path):
    queue = JobQueue(fakeredis.FakeRedis(decode_responses=True))
    runner = JobRunner(tmp_path, preview=True, queue=queue)  # rounds only queued: nothing runs
    create_account(tmp_path, SAM, "a long password")  # no credits: free mode charges nothing
    client = TestClient(create_app(runner, login=True))
    return client, as_user(make_token(SAM)), queue, tmp_path


def test_a_video_can_be_renamed(history):
    client, sam, _, _ = history
    job_id = client.post("/api/jobs", json={"prompt": "a long idea about a cosmetics ad"}, headers=sam).json()["id"]
    assert client.post(f"/api/jobs/{job_id}/rename", json={"title": "Cosmetics ad"}, headers=sam).json()["title"] == "Cosmetics ad"
    assert client.get("/api/jobs", headers=sam).json()[0]["title"] == "Cosmetics ad"


def test_a_video_is_deleted_with_its_files_but_not_while_it_is_being_made(history):
    client, sam, queue, jobs_dir = history
    job_id = client.post("/api/jobs", json={"prompt": "a fox"}, headers=sam).json()["id"]
    assert client.delete(f"/api/jobs/{job_id}", headers=sam).status_code == 409  # queued for a worker
    queue.finished(job_id)
    assert client.delete(f"/api/jobs/{job_id}", headers=sam).json() == {"deleted": job_id}
    assert client.get(f"/api/jobs/{job_id}", headers=sam).status_code == 404
    assert not JobPaths.for_job(jobs_dir, job_id).root.exists()


# ── Every video costs 4 credits in real mode ───────────────────────────────


def test_every_new_video_costs_4_credits_in_real_mode(history):
    client, sam, _, jobs_dir = history
    client.app.state.runner.real = True  # charges like real mode; the AI services stay free fakes
    refused = client.post("/api/jobs", json={"prompt": "a fox"}, headers=sam)
    assert refused.status_code == 402 and "buy credits" in refused.json()["detail"]
    give_credits(jobs_dir, SAM, 10)
    assert client.post("/api/jobs", json={"prompt": "a fox", "video_clips": 0}, headers=sam).status_code == 201
    assert find_account(jobs_dir, SAM).credits == 6


def test_free_mode_charges_nothing_for_a_video(history):
    client, sam, _, jobs_dir = history
    assert client.post("/api/jobs", json={"prompt": "a fox"}, headers=sam).status_code == 201
    assert find_account(jobs_dir, SAM).credits == 0


def test_a_refused_idea_gives_the_video_credits_back(owned_job):
    jobs_dir, job_id, tools = owned_job
    tools = tools()
    tools.services.llm = FakeLLM(verdict=InputVerdict(
        is_safe=False, is_injection=False, is_video_request=True, reason="Too violent."))
    tools.plan_storyboard(job_id)
    assert load_job(jobs_dir, job_id).status == JobStatus.FAILED
    assert find_account(jobs_dir, SAM).credits == 48 + 4  # the video's 4 credits come back (this test skipped the charge)
