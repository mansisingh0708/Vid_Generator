"""The CineMorph web server.

    uv run python -m api.app --preview    free: placeholder media, no AI, quarter-size renders
    uv run python -m api.app              free, full-size renders
    uv run python -m api.app --real       the providers in .env: every job spends credits
    uv run python -m api.app --login      people must sign up and log in (api/auth.py)

Then open http://127.0.0.1:8000 : the server also serves the web page (frontend/).
The API itself can be tried at http://127.0.0.1:8000/docs

With REDIS_URL set, the server only queues the director's work, and worker
processes do it (uv run python -m api.worker). With DATABASE_URL set, jobs are
kept in Postgres instead of SQLite. docker-compose.yml sets up both.
"""

import argparse
import threading
import time
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api import auth, payments
from api.job_queue import JobQueue
from api.limits import RateLimiter
from api.routes import public, router
from api.runner import JobRunner
from shared import metrics
from shared.accounts import jwt_secret
from shared.config import PROJECT_ROOT, STALLED_MINUTES, ConfigError, get_settings
from shared.job_store import interrupt_stopped_jobs, recover_jobs, tidy_old_jobs
from shared.telemetry import setup_tracing, tracing_enabled

PORT = 8000
TIDY_EVERY_SECONDS = 60 * 60
PAGE_FOLDER = PROJECT_ROOT / "frontend"  # index.html, style.css, app.js
CHECK_STALLED_EVERY_SECONDS = 60


def create_app(runner: JobRunner, login: bool = False, limiter: RateLimiter | None = None) -> FastAPI:
    # Jobs left half-done by the last run are marked INTERRUPTED (the user can resume
    # them) before any request comes in. Jobs a worker is still on are left alone.
    for note in recover_jobs(runner.jobs_dir, runner.is_running):
        print(f"After restart: {note}")
    app = FastAPI(title="CineMorph", description="AI text-to-video with three human reviews")
    app.state.runner = runner
    app.state.login = login
    app.state.limiter = limiter or RateLimiter(runner.queue.redis if runner.queue else None)
    app.include_router(auth.router)
    app.include_router(router)
    app.include_router(payments.router)
    app.include_router(public)
    # Last, so every /api route above wins: anything else is a file of the web page.
    app.mount("/", StaticFiles(directory=PAGE_FOLDER, html=True), name="page")

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception):
        """A bug or a broken service while answering: a plain reply instead of "Internal Server Error"."""
        print(f"Unexpected error on {request.method} {request.url.path}: {error!r}")
        return JSONResponse(status_code=500, content={"detail": "Something went wrong on our side, so nothing was "
                                                                "changed. Please try again in a moment."})

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        """Count and time every request for /metrics, by route (/jobs/{job_id}, not each ID)."""
        started = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        path = route.path if route else "unknown"
        if path != "/metrics":
            metrics.HTTP_REQUESTS.labels(request.method, path, response.status_code).inc()
            metrics.HTTP_SECONDS.labels(request.method, path).observe(time.perf_counter() - started)
        if not request.url.path.startswith("/api/"):
            # The page's own files: the browser must ask "changed?" each time (a quick "no" if not),
            # so people get the new look straight after an update instead of an old saved copy.
            response.headers["Cache-Control"] = "no-cache"
        return response

    if tracing_enabled():
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor.instrument_app(app, excluded_urls="health,metrics")
    metrics.AI_SPEND_USD.labels("text").set_function(lambda: runner.costs()["text_usd"])
    metrics.AI_SPEND_USD.labels("images").set_function(lambda: runner.costs()["images_usd"])
    return app


def tidy_every_hour(jobs_dir: Path) -> None:
    """Runs in a background thread: expire old reviews and delete expired jobs' files."""
    while True:
        time.sleep(TIDY_EVERY_SECONDS)
        try:
            for note in tidy_old_jobs(jobs_dir):
                print(f"Tidy up: {note}")
        except Exception as error:  # e.g. a file is open; try again next hour
            print(f"Tidy up failed: {error}")


def check_stalled_jobs(runner: JobRunner) -> None:
    """With workers: runs in a background thread. A worker that crashed or was stopped
    leaves its job marked as being worked on; this marks it INTERRUPTED so it can be resumed."""
    while True:
        time.sleep(CHECK_STALLED_EVERY_SECONDS)
        try:
            for note in interrupt_stopped_jobs(runner.jobs_dir, runner.is_running, STALLED_MINUTES):
                print(f"Stalled: {note}")
        except Exception as error:  # e.g. the database restarted; try again in a minute
            print(f"Checking for stalled jobs failed: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--real", action="store_true", help="real AI providers (paid)")
    parser.add_argument("--preview", action="store_true", help="render at quarter size")
    parser.add_argument("--login", action="store_true", help="people must sign up and log in (needs JWT_SECRET)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1: this computer only")
    args = parser.parse_args()

    settings = get_settings()
    login = args.login or settings.require_login
    if args.real:
        print("REAL mode: every job uses the providers in .env and spends credits.")
    else:
        print("Free mode: placeholder media and a rule-based director. Nothing is paid for.")
    print(f"Database: {'Postgres' if settings.database_url else 'SQLite'}. "
          f"Director rounds: {'Redis queue, run by workers' if settings.redis_url else 'threads in this server'}. "
          f"Login: {'required' if login else 'off'}.")
    setup_tracing("cinemorph-api")
    try:
        if login:
            jwt_secret()  # a missing JWT_SECRET is reported now, not at the first log-in
        queue = JobQueue.connect(settings.redis_url) if settings.redis_url else None
        runner = JobRunner(settings.jobs_dir, real=args.real, preview=args.preview, queue=queue)
    except ConfigError as error:  # e.g. an API key is missing from .env
        raise SystemExit(f"Cannot start: {error}") from None
    app = create_app(runner, login=login)
    threading.Thread(target=tidy_every_hour, args=(runner.jobs_dir,), daemon=True).start()
    if queue is not None:
        threading.Thread(target=check_stalled_jobs, args=(runner,), daemon=True).start()
    print(f"Open {settings.public_url} in your browser.")
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=20)


if __name__ == "__main__":
    main()
