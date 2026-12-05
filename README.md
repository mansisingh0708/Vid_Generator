# 🎬 CineMorph v2

**AI text-to-video generation with a human in the loop.**

Type an idea like *"Make a 15-second video about a space adventure"* and CineMorph plans the scenes, generates images and video clips, writes and voices a narration, and edits it all into a finished MP4 (**1920×1080, 16:9** by default, the shape Seedance clips come in; 9:16 and 1:1 also work). You get to approve or correct the work at three checkpoints along the way.

> **Status:** all 10 build phases are written, plus the setup for many users (login, limits, queue and
> workers, Postgres, Redis, monitoring, load test, Docker deployment).

---

## How it works

```
Prompt + options ─► 🛑 Input guardrail ─► 📋 Plan storyboard + style bible ─► 🛑 Plan guardrail
                                                            │
                     🧑 Checkpoint 1: review the plan + cost estimate (approve / edit / redo)
                                                            │
                         📝 Write timed script ─► 🛑 Script guardrail
                                                            │
                         ┌──────────────────────────────────┴───────────────┐
             🎙️ Voice, line by line (Gemini TTS + FFmpeg fit)    🎨🎥 Generate ALL scenes (Kie.ai)
                         │                                                  │
                         │                     🧑 Checkpoint 2: batch-review every scene,
                         │                        regenerate only the rejected ones
                         └──────────────────────────────────┬───────────────┘
                                                            │
       ✂️ Render: normalize + resize ─► pan/zoom ─► concat + crossfades ─► subtitles ─► voice
                                                            │
                         🧑 Checkpoint 3: review final video (download / redo scene / adjust)
                                                            │
                                                     📊 Offline evals
```

1. **Job options**: you pick a style preset, a voice and an aspect ratio (9:16, 16:9 or 1:1) along with your prompt.
2. **Guardrails** check every piece of text you type, including feedback at the review screens. They reject unsafe content and prompt injection. They also check the AI's output: scene counts and durations, and script pacing (1.5–2.2 words/sec, no gaps or overlaps). If a check fails, that step is retried up to 3 times; a script whose lines are still too long then has just those lines shortened.
3. **Planning**: Gemini breaks the prompt into IMAGE scenes (2–5 s) and VIDEO scenes (5 s each, 1–4 of them). It also writes a **style bible** describing the look and the recurring characters. This text is added to every generation prompt so the scenes look like one video.
4. **Checkpoint 1** happens before any paid generation and shows the estimated credit cost. A wrong plan costs nothing.
5. **Media and voice are generated at the same time, as real background tasks.**
   - All scenes are sent together and polled together.
   - Images come from OpenAI GPT Image. Video clips come from Seedance 1.0 Pro Fast on Kie.ai, which animates a keyframe image of the scene (uploaded to Kie.ai's free file store first).
   - Every request has a time limit and waits progressively longer before retrying when rate-limited, and each result is downloaded as soon as it's ready.
   - If a video scene fails, an image with a zoom effect takes its place, marked in the gallery.
   - Generated media gets a free safety check (OpenAI moderation): every picture as soon as it's made (a flagged one is redrawn once, then the job stops), and 3 frames of every clip (a flagged clip is swapped for the scene's picture, never bought again).
6. **The voice is generated one line at a time.** Each narration line is placed in its own time slot. A line is spoken at the voice's natural speed and sped up by at most 10%, and any leftover time is filled with silence, so the voice and subtitles never drift apart.
7. **Checkpoint 2** shows all scenes in one gallery. You leave feedback per scene and only the rejected scenes are regenerated, for up to 3 rounds. After that you can keep a scene as it is, swap in an image with zoom, or cancel the job.
8. **Rendering** (MoviePy + FFmpeg):
   - Every clip is trimmed or padded to its exact planned length, set to 30 fps, and has its own audio removed.
   - Clips are resized to the job's frame.
   - Still images get Ken Burns motion.
   - Scenes are joined with crossfades.
   - Wrapped, animated subtitles are burned in.
   - The narration is added. Background music is optional and currently not used (it would be an MP3 you supply, not AI-made).
9. **Checkpoint 3**: you can download the video, redo one scene, or change render settings.
   - Redoing a scene also rewrites and re-voices its narration line if what happens in the scene changes.
   - "Adjust" requests are mapped to a fixed set of `RenderSettings` (font size, subtitle position, transitions).

A single **Director Agent**, built as a **LangGraph** graph (`choose → act → choose …`, with a `wait_for_user` node for the human-in-the-loop pause), runs the pipeline through the 7 tools below (plain Python methods of `VideoTools` in `agent/tools.py`).

| # | Tool | Wraps |
|---|----------|-------|
| 1 | `plan_storyboard` | `core/planning/prompt_planner.py` |
| 2 | `write_script` | `core/planning/script_writer.py` |
| 3 | `generate_image` | `core/media/cloudflare_images.py` (or `openai_images.py`) |
| 4 | `generate_video` | `core/media/kie_video.py` |
| 5 | `synthesize_voice` | `core/media/voice_synthesizer.py` |
| 6 | `render_final_video` | `core/render/*` |
| 7 | `request_user_review` | Pauses the agent; the frontend shows a review panel |

Tools 3–5 start background tasks and return a task ID straight away instead of blocking.

### Reliability

- **Jobs are stored in SQLite**, so a server restart loses nothing. Jobs that were waiting for review stay waiting, and jobs that were mid-generation can resume.
- **Every job has its own folder**, `data/jobs/{job_id}/`. Files are versioned (`scene_3_v2.mp4`) and never overwritten.
- **Every job has a credit budget**, and the job pauses before any call that would exceed it.
- **Every failure case has a defined outcome**: timeouts, rate limits, repeated guardrail failures, cancellation and expiry.
- **Every tool call, retry, cost and user action** is logged to `data/jobs/{job_id}/events.jsonl`.

---

## Tech stack

| Area | Technology |
|------|------------|
| Frontend | One hand-made web page (HTML, CSS, plain JavaScript) in warm beige, served by the API; polls every 2 s |
| Accounts | Email + password, or Google (OAuth); a signed JWT in an HttpOnly cookie keeps people logged in for 7 days |
| API / job state | FastAPI; SQLite on one computer, Postgres with Docker |
| Many users | Accounts with credits, a per-minute request limit, Redis queue + worker processes |
| Monitoring | Prometheus metrics, Grafana dashboard, OpenTelemetry traces in Jaeger |
| Load testing | Locust (`loadtest/`) |
| Agent | LangGraph director + the 7 tools |
| Planning & script | OpenAI `gpt-5-nano`, the cheapest (Responses API, strict JSON); set `OPENAI_TEXT_MODEL=gpt-6-luna` for the newer one; Gemini 3.5 Flash with `LLM_PROVIDER=gemini` |
| Voice | OpenAI `gpt-4o-mini-tts`, voice "marin" (shut down by OpenAI on 2027-01-06); Gemini TTS with `TTS_PROVIDER=gemini` |
| Images / keyframes | FLUX.2 klein 4B on Cloudflare Workers AI (free daily allowance, 1360×768 for 16:9); OpenAI GPT Image with `IMAGE_PROVIDER=openai` |
| Video | Kie.ai: Seedance 1.0 Pro Fast image-to-video, 5 s at 720p, 16 credits a clip |
| HTTP | httpx |
| Editing | MoviePy (exact version pinned), FFmpeg / FFprobe |
| Validation | Pydantic guardrails |
| Testing & evals | pytest |
| Packaging | Docker Compose, Caddy (HTTPS) in front |

Model IDs, prices and limits are kept in `shared/config.py` rather than in the code, so a retired preview model can be swapped with a one-line change.

---

## Project layout

```
shared/     data models, settings, job paths, event log, job store (SQLite or Postgres),
            users, metrics, tracing
prompts/    the instructions given to the AI
core/       the real work: planning/, media/, render/, pipeline.py
agent/      the 7 tools, the user's answers, the director
api/        FastAPI server, login and limits, the Redis job queue and its workers
frontend/   the web page (index.html, style.css, app.js): log in, then the three reviews
evals/      quality metrics, timing and end-to-end checks
scripts/    command-line tools
tests/      unit and integration tests
loadtest/   Locust load test and its results
deploy/     Caddyfile (the HTTPS front door)
monitoring/ Prometheus settings and the Grafana dashboard
assets/     your font1.ttf (optional)
data/       your jobs (jobs/jobs.db and one folder per job)
```

---

## How to launch the app

### 1. Install (once)

You need [uv](https://docs.astral.sh/uv/) (it installs Python for you) and [FFmpeg](https://ffmpeg.org/).
On Windows, in PowerShell:

```powershell
winget install --id astral-sh.uv
winget install --id Gyan.FFmpeg
```

Close and reopen the terminal, then in the project folder:

```bash
uv sync
```

### 2. Start it, free mode (no keys, nothing is paid for)

One terminal, in the project folder:

```bash
uv run python -m api.app --preview
```

Then open **http://127.0.0.1:8000**: the server also serves the web page. Describe a video on the
left and press **Generate video**. Free mode makes placeholder pictures and a humming voice, so you
can try every button. `--preview` renders small videos quickly; leave it out for full size.

Without Docker nobody needs to log in. Add `--login` to try the accounts (it needs `JWT_SECRET` in
`.env`, see "Login" below).

To stop: press `Ctrl+C`. Your jobs are saved and are still there next time.

### 3. Real mode (real AI, costs money)

1. Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY`, `KIE_API_KEY`,
   `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`.
2. Check the keys (free): `uv run python -m scripts.check_keys`
3. Start the server with `uv run python -m api.app --real` instead.

Each video clip costs 16 Kie.ai credits. A job pauses and asks you before it would go over its limit.

Add `--real` to either one for real AI. A stopped job carries on with `--resume JOB_ID`.

### With Docker: the full setup for many users

Start Docker Desktop first. This runs everything: 2 web servers (they also serve the page), 2 workers,
Postgres, Redis, Caddy, Prometheus, Grafana and Jaeger. It is free mode unless you set
`CINEMORPH_FLAGS=--real`.

```bash
docker compose up --build -d      # start (in the background)
```

Then open **http://localhost** and click **Create account**: you are logged in at once. For the
**Continue with Google** button: make an OAuth client (type "Web application") at console.cloud.google.com,
add `PUBLIC_URL` + `/api/auth/google/callback` as an authorised redirect URI, and put
`GOOGLE_CLIENT_ID` and `GOOGLE_CLIENT_SECRET` in `.env`.

**Login:** signing up or logging in gives the browser a JWT (a signed login token) in an HttpOnly
cookie, valid 7 days. It is signed with `JWT_SECRET`, which must be in `.env` while login is on (the
server refuses to start without it). Make one and add it once:

```bash
uv run python -c "import secrets; open('.env', 'a').write('\nJWT_SECRET=' + secrets.token_urlsafe(48) + '\n')"
```

Keep it secret: whoever has it can make a token for any account. Changing it logs everybody out.

| Open | What |
|---|---|
| http://localhost | the web page: sign up, log in, make videos |
| http://localhost/docs | the API (log in on the page first, or send `Authorization: Bearer <token>`) |
| http://127.0.0.1:9090 | Prometheus |
| http://127.0.0.1:3000 | Grafana, dashboard *CineMorph* (user `admin`, password `GRAFANA_PASSWORD`, default `admin`) |
| http://127.0.0.1:16686 | Jaeger: one trace per request, through the queue into the worker and out to the AI services |

Useful commands:

```bash
docker compose ps                                  # is everything up and healthy?
docker compose logs -f api worker                  # what the server and the workers are doing
docker compose up -d --scale worker=4              # more workers (or WORKERS=4 in .env)
docker compose up -d --scale api=4                 # more web servers (or API_REPLICAS=4)
docker compose exec api python -m scripts.add_user --list                           # every account
docker compose down                                # stop (jobs, accounts and dashboards are kept)
```

**On a server:** point a domain at it, then in `.env` set `SITE_ADDRESS=video.example.com`,
`PUBLIC_URL=https://video.example.com`, `LISTEN=0.0.0.0`, and new `POSTGRES_PASSWORD` and
`GRAFANA_PASSWORD`. Caddy gets the HTTPS certificate by itself. Grafana, Jaeger and Prometheus stay
reachable only from the server itself (use an SSH tunnel).

**Credits:** new accounts start with none and buy a pack (100 for ₹99, 500 for ₹449) through
Razorpay. In real mode every video costs 4 credits (given back if the idea is refused), and every
moving clip 16 more; free mode costs nothing. To give someone credits (yourself too):
`add_user EMAIL --give-credits 64`. Add `RAZORPAY_KEY_ID` and `RAZORPAY_KEY_SECRET` (test keys take no real money): get them at
dashboard.razorpay.com (Test Mode) → Account & Settings → API Keys.

**Limits:** how many videos someone makes is limited only by their credits. Against floods, each
account may send 120 requests a minute (change it with `add_user EMAIL --requests-per-minute 300`),
and new jobs are refused with "busy" while more than 50 rounds wait in the queue.

**Load test** (free mode only) — see the top of `loadtest/locustfile.py`, and the measured
figures in [loadtest/RESULTS.md](loadtest/RESULTS.md).

### Good to know

- When the server starts, a job nobody reviewed for 24 hours is marked *expired*, and 7 days later its
  pictures and videos are deleted. To keep a job's files, put an empty file named `KEEP` in its folder
  (`data/jobs/JOB_ID/`).
- Real mode with a missing key stops at once with a message saying which key to add.

### Test

```bash
uv run pytest                    # free: tests and free evals
uv run python -m evals.report    # free: quality metrics of the jobs you made
uv run pytest -m live evals -s   # real AI, costs money
```
