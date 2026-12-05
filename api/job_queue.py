"""A queue of director rounds in Redis, shared by the web server and the workers.

    queue = JobQueue.connect("redis://localhost:6379/0")
    queue.push(job_id)        # web server: "please run a round for this job"
    message = queue.pop()     # worker: the next round to run, or None after a few quiet seconds
    queue.heartbeat(job_id)   # worker, every 30 s: "still working on it"
    queue.finished(job_id)    # worker: done
    queue.is_running(job_id)  # anyone: waiting in the queue, or a worker is on it
    queue.running_jobs(ids)   # the same for many jobs, in one trip to Redis

Two things live in Redis:
* the list "cinemorph:rounds", one JSON message per waiting round;
* a key "cinemorph:running:<job id>" for every job that is queued or being worked
  on. It expires by itself, so a worker that crashes cannot block a job for
  ever: without heartbeats the key is gone after WORKING_SECONDS, and the web
  server then marks the job INTERRUPTED (the user can resume it).

Setting that key with nx=True ("only if it is not there") is what stops the
same job being queued twice when the user clicks two buttons quickly.
"""

import json

import redis

from shared.config import QUEUED_SECONDS, WORKING_SECONDS
from shared.telemetry import trace_context

QUEUE = "cinemorph:rounds"
RUNNING = "cinemorph:running:"


class JobQueue:
    def __init__(self, client):
        self.redis = client  # a redis.Redis (or, in the tests, a fakeredis.FakeRedis)

    @classmethod
    def connect(cls, url: str) -> "JobQueue":
        return cls(redis.Redis.from_url(url, decode_responses=True, socket_timeout=10, health_check_interval=30))

    def push(self, job_id: str) -> bool:
        """Queue a round for this job. False if it is already queued or being worked on."""
        if not self.redis.set(RUNNING + job_id, "queued", nx=True, ex=QUEUED_SECONDS):
            return False
        self.redis.lpush(QUEUE, json.dumps({"job_id": job_id, "trace": trace_context()}))
        return True

    def pop(self, wait_seconds: int = 5) -> dict | None:
        """The oldest waiting round, or None if nothing came within ``wait_seconds``."""
        item = self.redis.brpop([QUEUE], timeout=wait_seconds)
        return json.loads(item[1]) if item else None

    def heartbeat(self, job_id: str) -> None:
        self.redis.set(RUNNING + job_id, "working", ex=WORKING_SECONDS)

    def finished(self, job_id: str) -> None:
        self.redis.delete(RUNNING + job_id)

    def is_running(self, job_id: str) -> bool:
        return self.redis.exists(RUNNING + job_id) == 1

    def running_jobs(self, job_ids: list[str]) -> set[str]:
        if not job_ids:
            return set()
        values = self.redis.mget([RUNNING + job_id for job_id in job_ids])
        return {job_id for job_id, value in zip(job_ids, values) if value is not None}

    def length(self) -> int:
        return self.redis.llen(QUEUE)

    def ping(self) -> bool:
        return bool(self.redis.ping())
