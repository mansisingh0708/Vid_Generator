"""Runs the director agent in the background, so web requests return at once.

    runner = JobRunner(jobs_dir)            # free: placeholder media, SimpleDirector
    runner.start_round(job_id)              # the director works until the user is needed
    runner.is_running(job_id)

Rounds run in one of two ways:
* No queue (one computer, the default): each round runs in a thread of the web
  server, one round per job at a time.
* With a JobQueue (REDIS_URL is set, as in docker-compose.yml): start_round only
  puts the job in the queue, and worker processes (api/worker.py) run it. Many
  workers can share the work, and restarting the web server does not stop a
  video being made.

Real mode (real=True) uses the providers in .env and the AI director, and spends credits.
"""

import threading
import time
from pathlib import Path

from agent.director import SimpleDirector, run_round
from agent.tools import VideoTools
from api.job_queue import JobQueue
from core.media.fake_providers import FakeImages, FakePlanner, FakeVideos, FakeVoice
from core.pipeline import Services, real_services
from shared import metrics
from shared.job_store import load_job
from shared.schemas import Job
from shared.telemetry import continue_trace, trace_context, tracer


class JobRunner:
    def __init__(self, jobs_dir: Path, real: bool = False, preview: bool = False, queue: JobQueue | None = None):
        self.jobs_dir = jobs_dir
        self.real = real
        self.preview = preview  # render at quarter size: much faster, for trying things out
        self.queue = queue      # None: rounds run in threads here
        # Real mode makes the AI services now, so a missing API key is reported at start-up.
        self.real_services: Services | None = real_services() if real else None
        self._rounds: dict[str, threading.Thread] = {}  # job ID -> the thread running its round (no queue)
        self._lock = threading.Lock()

    def services(self, job: Job) -> Services:
        """The AI services for this job. In free mode, ValueError if there is no placeholder
        plan for the job's length."""
        if self.real_services is not None:
            return self.real_services
        # The placeholder plan depends on the job's length, so free mode makes services per job.
        planner = FakePlanner(job.options.duration_seconds, job.options.max_video_scenes)
        return Services(planner, FakeVoice(), FakeImages(), FakeVideos())

    def tools(self, job: Job) -> VideoTools:
        """New tools for this job. A round uses one set and closes it at the end (that frees
        its threads); the web page uses them for one quick action, like cancel."""
        width, height = job.options.aspect_ratio.frame_size
        size = (width // 4, height // 4) if self.preview else None
        return VideoTools(self.services(job), self.jobs_dir, preview_size=size, charge_accounts=self.real)

    def start_round(self, job_id: str) -> bool:
        """Start the director on this job in the background. False if it is already working on it."""
        if self.queue is not None:
            return self.queue.push(job_id)
        # A round that just asked for a review may still be tidying up for a moment.
        self.wait(job_id, timeout=10)
        with self._lock:
            if self.is_running(job_id):
                return False
            tools = self.tools(load_job(self.jobs_dir, job_id))
            thread = threading.Thread(target=self.run_round, args=(tools, job_id, trace_context()), daemon=True)
            self._rounds[job_id] = thread
            thread.start()
            return True

    def is_running(self, job_id: str) -> bool:
        if self.queue is not None:
            return self.queue.is_running(job_id)
        thread = self._rounds.get(job_id)
        return thread is not None and thread.is_alive()

    def running_jobs(self, job_ids: list[str]) -> set[str]:
        """Which of these jobs the director is working on (one Redis trip with a queue)."""
        if self.queue is not None:
            return self.queue.running_jobs(job_ids)
        return {job_id for job_id in job_ids if self.is_running(job_id)}

    def wait(self, job_id: str, timeout: float | None = None) -> None:
        """Wait for the job's current round to end (used by tests; only without a queue)."""
        thread = self._rounds.get(job_id)
        if thread:
            thread.join(timeout)

    def costs(self) -> dict[str, float]:
        """US dollars spent on AI text and pictures since the server started (0 in free mode)."""
        if self.real_services is None:
            return {"text_usd": 0.0, "images_usd": 0.0}
        return {
            "text_usd": getattr(self.real_services.llm, "spent_usd", 0.0),
            "images_usd": getattr(self.real_services.images, "spent_usd", 0.0),
        }

    def run_round(self, tools: VideoTools, job_id: str, trace: dict | None = None) -> None:
        """One round of the director, until the user is needed. Never raises: an error is
        shown on the job instead. ``trace`` links it to the request that asked for it."""
        # The free SimpleDirector remembers what it started, so it is made fresh every round.
        director = tools.services.llm if self.real else SimpleDirector(self.jobs_dir, job_id)
        started, outcome = time.perf_counter(), "ok"
        metrics.ROUNDS_RUNNING.inc()
        try:
            with tracer.start_as_current_span("director round", context=continue_trace(trace),
                                              attributes={"job.id": job_id}):
                try:
                    notes = run_round(tools, job_id, director)
                    reason = "\n".join(notes[-2:]) or "The director stopped."
                except Exception as error:  # e.g. an AI service is down: the job must not hang
                    reason, outcome = f"Stopped by an error: {error}", "error"
                # Pictures and clips still being made finish first, so the job is saved complete.
                tools.wait_for_background_work(job_id)
                tools.pause_for_user(job_id, reason)  # does nothing if the round ended at a review, as normal
        finally:
            tools.close()  # frees its threads
            metrics.ROUNDS_RUNNING.dec()
            metrics.ROUNDS.labels(outcome).inc()
            metrics.ROUND_SECONDS.observe(time.perf_counter() - started)
