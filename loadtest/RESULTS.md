# Load test results

Measured 2026-12-01 with `loadtest/locustfile.py`, **free mode** (placeholder media, rule-based
director, `--preview` quarter-size renders), through Caddy at `http://127.0.0.1/api`, against the
Docker stack (Postgres, Redis, login on, tracing on).

**Machine:** one Windows 11 laptop. Docker had 12 CPUs and 6 GB of memory, **shared with two other
Docker projects running at the same time** (the OpenTelemetry demo, ~25 containers with its own load
generator, and another app). So these are figures for a busy laptop, not a server; a dedicated
server should do better. The raw CSV files are in `data/loadtest/`.

Times are in milliseconds. p50 = half the answers were faster than this; p95 = all but 1 in 20.

## 1. The web server alone: 100 people browsing (2 minutes)

| Setup | Requests/s | p50 | p95 | p99 | Failed |
|---|---|---|---|---|---|
| Before the fix, 1 API container | 30 | 1500 | 5900 | 7200 | 0 of 3,611 |
| After the fix, 1 API container | 63 | 220 | 870 | 4600 | 0 of 7,564 |
| **After the fix, 2 API containers (the default)** | **81** | **24** | **350** | 2500 | **0 of 9,647** |

At 81 requests/s the 100 simulated people were sending about all they could (each waits 2–5 s
between clicks), so this is not yet the ceiling.

**The fix this test found:** `GET /jobs` read every one of the user's 100 newest jobs whole (plan,
script, scenes) and asked Redis about each one separately: ~0.2 s of the server's only CPU core per
call, and every other request waited behind it. It now reads only the four columns the list shows and
asks Redis once (`job_summaries`, `running_jobs`). Then, because one Python process uses one core,
the API runs as 2 containers (`API_REPLICAS`) and Caddy takes turns between them.

## 2. Whole videos: 20 people making videos (3 minutes)

15 people make videos start to finish (new job → approve plan → approve scenes → approve video,
checking every 2 s like the page), 5 browse. 2 API containers.

| Request | p50 | p95 | p99 |
|---|---|---|---|
| `GET /jobs/{id}` (the page's check, ~10 a second) | 22 | 110 | 460 |
| `POST /jobs` (new video) | 110 | 720 | 800 |
| `POST` a review answer | 77–110 | 190–870 | 210–2300 |
| **Failed** | 0 of 2,244 | | |

How long a person waits (seconds):

| Step | 4 people, no Docker* | 20 people, 2 workers | 20 people, 6 workers |
|---|---|---|---|
| until the plan is ready | 2 | 24 | 12 |
| until the scenes are ready | 3–4 | 28 | 32 |
| until the video is ready | 9 | 30 | 34 |
| **whole video** (including the person's own clicks) | **15** | **82** | **101** |

\* A first check before Docker was set up: the web server running rounds in its own threads, SQLite.

**What this shows:**
- With 20 people, the wait is the **queue**: 2 workers each run one round at a time, so rounds wait
  their turn. That is the design working: the web server stays quick (22 ms) however long the queue gets.
- **More workers made it slower on this laptop.** In free mode a worker's work is mostly FFmpeg
  rendering, which uses all the CPU it can get; 6 workers on an already busy machine just competed for
  it. During that run Docker's own network briefly stalled (Caddy logged `lookup api: i/o timeout`),
  which caused the only failures of the whole session: 3 of 1,330 requests got 502. Nothing crashed
  or restarted.
- In **real mode** a worker spends most of a round *waiting* for Seedance (minutes per clip), not
  using CPU, so there more workers do help. Rule of thumb: about one rendering worker per 2 free CPU
  cores, plus extra workers for waiting on video providers.

## How to run it again

See the top of `loadtest/locustfile.py`. Use a user with high limits (otherwise the limits refuse the
test, which is also worth seeing once), and only ever in free mode.

## Many accounts at once, after the review fixes (2026-12-04)

Free mode, run on the laptop without Docker for the app itself: 1 API process (`api.app --preview
--login`) and 2 workers, with their own throwaway Postgres and Redis containers (not the main
stack). **20 separate accounts**: each simulated person logs in as their own one
(`LOADTEST_TOKENS`), and the Browser people also try to open other people's videos.

| Run (20 people, 4 minutes) | Requests | Failed | Whole videos | p50 one video | "Not yours" checks |
|---|---|---|---|---|---|
| Before the review fixes | 2,507 | 0 | 62 | 54 s | 57 of 57 answered 404 |
| After | 2,737 | 1 (see below) | 59 | 56 s | 73 of 74 answered 404 |

The 1 failure was a request Locust cut off at the 4-minute mark (no answer at all, status 0), not
a wrong answer. After both runs: no job stuck in a working status, no errors in any log, and every
account still had its 48 credits (free mode never charges).

A separate race test (10 people at once, each double-clicking "approve" 3 times while renaming 5
times, then cancelling during the next round) found the second click of a double-click also
succeeding, and a rename at that moment could be undone. Now every change to a job goes through
`editing_job` (shared/job_store.py): exactly 1 approval of 3 succeeds (the others get 409), every
rename is kept, and every cancel stops the job.
