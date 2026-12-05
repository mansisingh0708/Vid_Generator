"""The numbers Prometheus collects, and Grafana draws (monitoring/grafana/).

Each program shows its own numbers at /metrics: the web server on its own port
(http://127.0.0.1:8000/metrics) and each worker on WORKER_METRICS_PORT.
Prometheus reads them every 15 seconds.

    from shared import metrics
    metrics.JOBS_CREATED.inc()
    with metrics.ROUND_SECONDS.time(): ...

Names end in _total for counts and _seconds for times, as Prometheus expects.
Labels are kept to a few fixed values (never a job ID), so the number of
series stays small.
"""

from prometheus_client import Counter, Gauge, Histogram

WORKER_METRICS_PORT = 9100

# The web server
HTTP_REQUESTS = Counter("cinemorph_http_requests_total", "Web requests answered",
                        ["method", "route", "status"])
HTTP_SECONDS = Histogram("cinemorph_http_request_seconds", "Time to answer a web request",
                         ["method", "route"],
                         buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
JOBS_CREATED = Counter("cinemorph_jobs_created_total", "New jobs started")
REFUSED = Counter("cinemorph_refused_total", "Requests refused by a limit or a failed login",
                  ["reason"])  # login, per_minute, queue_full
QUEUE_LENGTH = Gauge("cinemorph_queue_length", "Director rounds waiting for a worker")

# The director (in a worker, or in the web server when there is no queue)
ROUNDS = Counter("cinemorph_rounds_total", "Director rounds finished", ["outcome"])  # ok, error
ROUND_SECONDS = Histogram("cinemorph_round_seconds", "Time for one director round",
                          buckets=(1, 5, 10, 30, 60, 120, 300, 600, 1200, 2400))
ROUNDS_RUNNING = Gauge("cinemorph_rounds_running", "Director rounds running now")
TOOL_SECONDS = Histogram("cinemorph_tool_seconds", "Time for one director tool call", ["tool", "outcome"],
                         buckets=(0.01, 0.05, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 1200))
BACKGROUND_SECONDS = Histogram("cinemorph_background_seconds", "Time to make one picture, clip or voice",
                               ["what", "outcome"],  # what: scene or voice
                               buckets=(0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1200))
CREDITS_SOLD = Counter("cinemorph_credits_sold_total", "Credits people paid for", ["pack"])
VIDEO_CREDITS = Counter("cinemorph_video_credits_total", "Credits spent on video clips",
                        ["provider"])  # the provider's class: FakeVideos in free mode costs nothing
# Counts that have not happened yet show as 0 on the dashboard, not as "No data".
for _reason in ("login", "per_minute", "queue_full"):
    REFUSED.labels(_reason)
for _outcome in ("ok", "error"):
    ROUNDS.labels(_outcome)

AI_SPEND_USD = Gauge("cinemorph_ai_spend_usd", "Dollars spent on AI text and pictures since start",
                     ["kind"])  # text, images
