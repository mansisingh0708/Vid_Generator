"""Load test: many people using CineMorph at once, in FREE mode only.

Never point this at a server started with --real: every simulated user would buy clips.

1. Start the app in free mode (docker compose up -d, or api.app --preview).
2. Make accounts for the test with very high limits, and a login token for each:
       docker compose exec api python -m scripts.add_user loadtest1@example.com --password "loadtest-password" --requests-per-minute 1000000 --token
   (one account is enough; with several, each simulated person logs in as the next one)
3. Run it (here 20 people, 2 new each second, for 3 minutes):
       set LOADTEST_TOKENS=token1,token2,...   (PowerShell: $env:LOADTEST_TOKENS="token1,token2")
       uv run locust -f loadtest/locustfile.py --host http://127.0.0.1/api --headless -u 20 -r 2 -t 3m --csv data/loadtest/run
   (use 127.0.0.1, not localhost: on Windows "localhost" first tries IPv6 and adds 2 s to new connections.
   Without Docker, use --host http://127.0.0.1:8000/api)

Two kinds of simulated people:
* VideoMaker (most of them) makes a whole video: new job, approve the plan,
  approve the scenes, approve the final video. It checks on the job every 2
  seconds, like the page does.
* Browser opens the job list and a few jobs, like someone looking around. With
  several accounts it also tries to open another person's video, which must
  answer 404 (people only ever see their own videos).

Besides each request's answer time, the results have rows of type "job" with
how long a person waits for each step: "until plan ready", "until scenes
ready", "until video ready" and "whole video".
"""

import itertools
import os
import random
import time

import gevent
from locust import HttpUser, between, events, task

POLL_SECONDS = 2
STEP_TIMEOUT_SECONDS = 600
# Login tokens from scripts/add_user.py --token, comma-separated (LOADTEST_TOKEN: the older name, one token).
TOKENS = [t.strip() for t in os.environ.get("LOADTEST_TOKENS", os.environ.get("LOADTEST_TOKEN", "")).split(",")
          if t.strip()]
next_token = itertools.cycle(TOKENS or [""])
jobs_by_token: dict[str, list[str]] = {}  # whose videos are whose, for the "not yours: 404" check


class SignedIn(HttpUser):
    abstract = True

    def on_start(self):
        self.token = next(next_token)
        if self.token:
            self.client.headers["Authorization"] = f"Bearer {self.token}"


class VideoMaker(SignedIn):
    weight = 3
    wait_time = between(1, 3)  # a pause between one video and the next

    @task
    def make_a_video(self):
        started = time.perf_counter()
        response = self.client.post("/jobs", json={"prompt": "a fox in an autumn forest", "seconds": 15,
                                                   "auto": False},  # stop at all three reviews
                                    name="/jobs [new]")
        if response.status_code != 201:
            return
        job_id = response.json()["id"]
        jobs_by_token.setdefault(self.token, []).append(job_id)

        if not self.wait_until(job_id, "awaiting_plan_review", "until plan ready"):
            return
        self.client.post(f"/jobs/{job_id}/plan", json={}, name="/jobs/{id}/plan")
        if not self.wait_until(job_id, "awaiting_media_review", "until scenes ready"):
            return
        self.client.post(f"/jobs/{job_id}/scenes", json={}, name="/jobs/{id}/scenes")
        if not self.wait_until(job_id, "awaiting_final_review", "until video ready"):
            return
        self.client.post(f"/jobs/{job_id}/final", name="/jobs/{id}/final")
        report("whole video", started)

    def wait_until(self, job_id: str, status: str, step: str) -> bool:
        """Ask about the job every 2 seconds, like the page, until it reaches ``status``."""
        started = time.perf_counter()
        while time.perf_counter() - started < STEP_TIMEOUT_SECONDS:
            gevent.sleep(POLL_SECONDS)
            response = self.client.get(f"/jobs/{job_id}", name="/jobs/{id}")
            if not response.ok:
                continue
            job = response.json()
            if job["status"] == status and not job["running"]:
                report(step, started)
                return True
            if job["status"] in ("needs_input", "failed", "cancelled", "interrupted"):
                report(step, started, error=f"job stopped as {job['status']}: {job.get('last_error')}")
                return False
        report(step, started, error=f"not '{status}' after {STEP_TIMEOUT_SECONDS} s")
        return False


class Browser(SignedIn):
    weight = 1
    wait_time = between(2, 5)

    @task(3)
    def job_list(self):
        response = self.client.get("/jobs")
        if response.ok:
            for job in response.json()[:3]:
                self.client.get(f"/jobs/{job['id']}", name="/jobs/{id}")

    @task(1)
    def costs(self):
        self.client.get("/costs")

    @task(1)
    def someone_elses_video(self):
        """Another account's video must look as if it did not exist."""
        others = [job for token, jobs in jobs_by_token.items() if token != self.token for job in jobs]
        if not others:
            return
        with self.client.get(f"/jobs/{random.choice(others)}", name="/jobs/{id} [not yours]",
                             catch_response=True) as response:
            if response.status_code == 404:
                response.success()
            elif response.status_code == 0:  # no answer at all (e.g. cut off as the test stops)
                response.failure("no answer from the server")
            else:
                response.failure(f"another person's video answered {response.status_code}, not 404")


def report(step: str, started: float, error: str | None = None) -> None:
    """Add a "job" row to Locust's results, timed in milliseconds like the requests."""
    events.request.fire(request_type="job", name=step, response_time=(time.perf_counter() - started) * 1000,
                        response_length=0, exception=Exception(error) if error else None, context={})
