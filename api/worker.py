"""A worker: takes director rounds from the Redis queue and runs them, one at a time.

    uv run python -m api.worker --preview     free: placeholder media, quarter-size renders
    uv run python -m api.worker --real        the providers in .env: spends credits

It needs REDIS_URL, and the same database and data/ folder as the web server
(docker-compose.yml gives every container the same ones). Start as many
workers as you like: each takes the next waiting round. Use the same free or
real mode as the web server.

While it works on a job it tells Redis "still working on it" every 30 seconds.
If the worker dies, that stops, and the web server marks the job INTERRUPTED a
few minutes later, so the user can resume it.

To stop it, press Ctrl+C (or `docker compose stop`): it finishes the round it is
on, then exits. Press Ctrl+C again to stop at once.

Its numbers for Prometheus are at http://127.0.0.1:9100/metrics.
"""

import argparse
import signal
import threading

import redis
from prometheus_client import start_http_server

from api.job_queue import JobQueue
from api.runner import JobRunner
from core.pipeline import load_job
from shared import metrics
from shared.config import HEARTBEAT_SECONDS, ConfigError, get_settings
from shared.telemetry import setup_tracing

REDIS_FAILURES_BEFORE_EXIT = 12  # about a minute without Redis: exit, and Docker starts a fresh worker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", action="store_true", help="real AI providers (paid)")
    parser.add_argument("--preview", action="store_true", help="render at quarter size")
    parser.add_argument("--metrics-port", type=int, default=metrics.WORKER_METRICS_PORT)
    args = parser.parse_args()

    settings = get_settings()
    if not settings.redis_url:
        raise SystemExit("REDIS_URL is not set. Without it, the web server runs the director itself.")
    setup_tracing("cinemorph-worker")
    try:
        runner = JobRunner(settings.jobs_dir, real=args.real, preview=args.preview)  # it runs rounds itself
    except ConfigError as error:
        raise SystemExit(f"Cannot start: {error}") from None
    queue = JobQueue.connect(settings.redis_url)
    start_http_server(args.metrics_port)
    metrics.AI_SPEND_USD.labels("text").set_function(lambda: runner.costs()["text_usd"])
    metrics.AI_SPEND_USD.labels("images").set_function(lambda: runner.costs()["images_usd"])

    stop = threading.Event()

    def ask_to_stop(signal_number, frame):
        if stop.is_set():
            raise KeyboardInterrupt  # asked twice: stop now
        print("Stopping after the current round (Ctrl+C again to stop now)...")
        stop.set()

    signal.signal(signal.SIGINT, ask_to_stop)
    signal.signal(signal.SIGTERM, ask_to_stop)

    print(f"Worker ready ({'REAL, spends credits' if args.real else 'free'}). Waiting for jobs...")
    failures = 0
    while not stop.is_set():
        try:
            message = queue.pop(wait_seconds=5)
            failures = 0
        except redis.RedisError as error:
            failures += 1
            print(f"Cannot reach Redis ({failures}/{REDIS_FAILURES_BEFORE_EXIT}): {error}")
            if failures >= REDIS_FAILURES_BEFORE_EXIT:
                raise SystemExit("Redis has been unreachable for a minute; exiting so the worker is restarted.")
            stop.wait(5)
            continue
        if message:
            work_on(runner, queue, message)
    print("Worker stopped.")


def work_on(runner: JobRunner, queue: JobQueue, message: dict) -> None:
    """Run one round for the job in ``message``, telling Redis we are on it until it ends."""
    job_id = message["job_id"]
    queue.heartbeat(job_id)
    done = threading.Event()
    threading.Thread(target=keep_saying_working, args=(queue, job_id, done), daemon=True).start()
    try:
        tools = runner.tools(load_job(runner.jobs_dir, job_id))
        print(f"{job_id}: round started")
        runner.run_round(tools, job_id, message.get("trace"))  # closes the tools at the end
        print(f"{job_id}: round finished")
    except Exception as error:  # e.g. the job was deleted: skip it, keep working
        print(f"{job_id}: could not run a round: {error}")
    finally:
        done.set()
        queue.finished(job_id)


def keep_saying_working(queue: JobQueue, job_id: str, done: threading.Event) -> None:
    while not done.wait(HEARTBEAT_SECONDS):
        try:
            queue.heartbeat(job_id)
        except redis.RedisError:
            pass  # try again at the next beat; the key lasts several beats


if __name__ == "__main__":
    main()
