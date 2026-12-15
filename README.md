# 🎬 CineMorph v2

**AI text-to-video generation with a human in the loop.**

Type an idea like *"Make a 15-second advert for a cold-brew coffee"* and CineMorph plans the scenes, generates images and video clips, writes and voices a narration, adds music, and edits it all into a finished MP4 (**1920×1080, 16:9** by default, the shape Seedance clips come in; 9:16 and 1:1 also work). Videos are 5 to 60 seconds long.

In the web app the prompt goes straight to the finished video with no stops. Then you change anything you like on the final page: pictures, clips, words, voice pace, music, subtitles. An approved video can be opened again later with **Edit it again**. (Jobs made through the API with `"auto": false` still stop at all three checkpoints below.)

**Two kinds of video:**

| | Advert (the web app's default) | Story |
|---|---|---|
| Scenes | short pictures, 3–4 s each, fast cuts | pictures of 2–5 s |
| Narration | punchy lines, 1–3 stressed words per line, a "radio" sound | calm, plain narration |
| Music | one of five styles, chosen by the AI: pop, house, hip-hop, tropical, uplifting | calm chords, no drums |
| Voice pace | fixed (no slider) | a pace slider per line |

> **Status:** all 10 build phases are written, plus the setup for many users (login, credits, limits,
> queue and workers, Postgres, Redis, monitoring, load test, Docker deployment). Latest additions:
> adverts, a free voice (Kokoro), music made in code, a film look, plain-language problem cards and
> "Edit it again".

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
             🎙️ Voice, line by line (Kokoro + FFmpeg fit)        🎨🎥 Generate ALL scenes (FLUX + Seedance)
                         │                                                  │
                         │                     🧑 Checkpoint 2: batch-review every scene,
                         │                        regenerate only the rejected ones
                         └──────────────────────────────────┬───────────────┘
                                                            │
  ✂️ Render: normalize + resize ─► pan/zoom ─► concat + transitions ─► subtitles ─► voice + music ─► film look
                                                            │
                🧑 Checkpoint 3: the final page (download / change any scene / adjust / edit it again)
                                                            │
                                                     📊 Offline evals
```

1. **Job options**: along with your prompt you pick advert or story, a length (5–60 s), a style preset, a voice and an aspect ratio (9:16, 16:9 or 1:1).
2. **Guardrails** check every piece of text you type, including feedback at the review screens. They reject unsafe content and prompt injection. They also check the AI's output: scene counts and durations, and script pacing (1.5–2.2 words/sec, no gaps or overlaps). If a check fails, that step is retried up to 3 times; a script whose lines are still too long then has just those lines shortened.
3. **Planning**: the text AI (OpenAI by default) breaks the prompt into IMAGE scenes (2–5 s; 3–4 s in an advert) and VIDEO scenes (5 s each, 0–4 of them). It also writes a **style bible** describing the look and the recurring characters. This text is added to every generation prompt so the scenes look like one video.
4. **Checkpoint 1** happens before any paid generation and shows the estimated credit cost. A wrong plan costs nothing.
5. **Media and voice are generated at the same time, as real background tasks.**
   - All scenes are sent together and polled together.
   - Images come from Cloudflare FLUX.2 klein 9B (free daily allowance of about 7 pictures, then the 4B model for a few more; OpenAI GPT Image can be chosen instead). Video clips come from Seedance 1.0 Pro Fast on Kie.ai, which animates a keyframe image of the scene (uploaded to Kie.ai's free file store first).
   - To look less AI-made, the photo styles (Cinematic, Documentary, Vintage film) add `REALISM_PROMPT` to every picture prompt: real camera, natural light, real textures, small imperfections. The planner is told not to use "hyper-realistic", "8k", "glossy" or "perfect", the words that produce the smooth AI look.
   - Every request has a time limit and waits progressively longer before retrying when rate-limited, and each result is downloaded as soon as it's ready.
   - If a video scene fails, an image with a zoom effect takes its place, marked in the gallery. If a *change* to a finished scene fails, the scene keeps the picture or clip, description and narration it had, and the page says so.
   - A clip order that got no clear answer (a lost connection) is never sent again by itself: the job pauses and you decide, so a clip is not paid for twice.
   - Generated media gets a free safety check (OpenAI moderation): every picture as soon as it's made (a flagged one is redrawn once, then the job stops), and 3 frames of every clip (a flagged clip is swapped for the scene's picture, never bought again).
6. **The voice is generated one line at a time**, for free on your own computer (Kokoro 82M; OpenAI, Gemini or ElevenLabs can be chosen instead). Each narration line is placed in its own time slot. A line is spoken at the voice's natural speed and sped up by at most 10%, and any leftover time is filled with silence, so the voice and subtitles never drift apart.
   - A line too long for its scene never stops the video: the AI shortens it, then code cuts words, then it is sped up.
   - **Adverts** sound like a radio ad: the script AI marks 1–3 words per line to stress, Kokoro holds those words a little longer and says them louder, and FFmpeg adds EQ, a compressor and loudness levelling.
7. **Checkpoint 2** shows all scenes in one gallery. You leave feedback per scene and only the rejected scenes are regenerated, for up to 3 rounds. After that you can keep a scene as it is, swap in an image with zoom, or cancel the job.
8. **Rendering** (MoviePy + FFmpeg):
   - Every clip is trimmed or padded to its exact planned length, set to 30 fps, and has its own audio removed.
   - Clips are resized to the job's frame.
   - Still images get Ken Burns motion.
   - Scenes are joined with crossfades.
   - Wrapped, animated subtitles are burned in.
   - The narration and **background music** are added. The music is your own `assets/bgMusic.mp3` if you add one; otherwise it is made in code for each video (`core/render/music.py`, free, no files needed). For an advert the planner picks one of five styles (pop, house, hip-hop, tropical, uplifting); a story gets calm chords. The same video always gets the same tune. The music sits about 11 dB under the voice, is louder between lines, fades out at the end, and is turned down if the mix would clip.
   - A **film look** is added while FFmpeg encodes: slightly calmer colours, darker corners like a real lens and a light moving grain, so the AI pictures look less clean and more like a camera. It adds no noticeable render time.
9. **Checkpoint 3**: you can download the video, or change anything and press one button (`POST /change`, `agent/reviews.py` `change_scenes`):
   - Under each scene, the same boxes as Checkpoint 2: change the picture or clip, change the narration (say how, or type the words), a **pace slider** for the line (0.8× to 1.3×, stories only), and a checkbox to turn a picture into a moving clip (paid) or a clip into a still picture (free).
   - For the whole video: **fast-paced** (quick cuts, punchy zooms, captions a few words at a time, and for a story a 10% quicker voice; on by default for adverts), subtitle font (Poppins, Anton, Bebas Neue, Archivo Black or your own, with a ▶ preview), size and position, transitions (crossfade, white flash, none), how pictures move (mixed, zoom in, zoom out, pan, none), background music on/off, its **style** (with a ▶ Listen button that plays 12 s of it) and its volume, and the film look on/off.
   - If a changed scene's new picture or clip cannot be made (refused, service down, daily limit used up), the scene keeps what it had and the page says so; the other changes are still made.
   - After you approve the video, **Edit it again** brings it back to the final page. It is free unless you ask for a new moving clip. Left unchanged for a day, it goes back to approved; it does not expire.
   - Only what changed is made again. A new pace or fast-paced re-times the voice already made: no new voice calls.
   - Redoing a scene also rewrites and re-voices its narration line if what happens in the scene changes.
   - "Adjust" in plain words is mapped to the same fixed set of `RenderSettings`.

**No reviews until the end (`JobOptions.auto`, the web app's default):** `plan_storyboard` goes straight on to the script, and `request_user_review("media")` approves itself, so one round goes from the prompt to the finished video.

A single **director**, built as a **LangGraph** graph (`choose → act → choose …`, with a `wait_for_user` node for the human-in-the-loop pause), runs the 7 tools below in a fixed order. Plain code picks each next step from the saved job (`usual_next_step` in `agent/director.py`); no AI chooses the next tool, so there is no extra cost or waiting and no wrong pick. The AI is used only inside the tools, for the creative work. The tools are plain Python methods of `VideoTools` in `agent/tools.py`, and each one checks that it is allowed to run now.

The director does not stop for problems it can fix: a tool that fails is noted and tried again in the usual order. It stops only after 3 failed calls in a row, a step that keeps failing, or 60 steps (a loop guard; a 60 s advert needs about 26).

| # | Tool | Wraps |
|---|----------|-------|
| 1 | `plan_storyboard` | `core/planning/prompt_planner.py` |
| 2 | `write_script` | `core/planning/script_writer.py` |
| 3 | `generate_image` | `core/media/cloudflare_images.py` (or `openai_images.py`) |
| 4 | `generate_video` | `core/media/kie_video.py` |
| 5 | `synthesize_voice` | `core/media/voice_synthesizer.py` |
| 6 | `render_final_video` | `core/render/*` |
| 7 | `request_user_review` | Pauses the director; the frontend shows a review panel (an `auto` job pauses only for the final video) |

Tools 3–5 start background tasks and return a task ID straight away instead of blocking.

### Reliability

- **Jobs are stored in a database** (SQLite, or Postgres with Docker), so a server restart loses nothing. Jobs that were waiting for review stay waiting, and jobs that were mid-generation can resume.
- **Every job has its own folder**, `data/jobs/{job_id}/`. Files are versioned (`scene_3_v2.mp4`) and never overwritten.
- **Every job has a credit budget**, and the job pauses before any call that would exceed it.
- **Every failure case has a defined outcome**: timeouts, rate limits, repeated guardrail failures, cancellation and expiry.
- **Every tool call, retry, cost and user action** is logged to `data/jobs/{job_id}/events.jsonl`.
- **Problems are explained in plain words.** When a job stops, the page shows a problem card: what happened, a tip, and one button (Resume, Buy credits or New video), with the technical details folded away (`api/problems.py`).
- **Backups:** up to 9 Cloudflare accounts can share the picture work (`CLOUDFLARE_ACCOUNT_ID_2` … `_9`); a used-up account is skipped until 00:00 UTC. When the OpenAI or Gemini voice fails, ElevenLabs on Kie.ai takes over, and the whole script is voiced again so a video keeps one voice.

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
| Director | LangGraph graph that runs the 7 tools in a fixed order |
| Planning & script | OpenAI `gpt-6-luna`, for more creative scripts (Responses API, strict JSON); set `OPENAI_TEXT_MODEL=gpt-5-nano` for the cheapest; Gemini 3.5 Flash with `LLM_PROVIDER=gemini` |
| Voice | Kokoro 82M, free, on your own computer (the default). `TTS_PROVIDER=openai` (`gpt-4o-mini-tts`, shut down by OpenAI on 2027-01-06), `gemini` or `kie` (ElevenLabs, paid) choose another; ElevenLabs on Kie.ai is the backup for OpenAI and Gemini |
| Images / keyframes | FLUX.2 klein 9B on Cloudflare Workers AI (more realistic; the free daily allowance covers about 7 pictures, 1360×768 for 16:9). When that runs out, FLUX.2 klein 4B makes the picture from what is left (a few more), then Cloudflare refuses until 00:00 UTC. `CLOUDFLARE_IMAGE_MODEL=@cf/black-forest-labs/flux-2-klein-4b` makes 4B the only model (60–100 pictures a day, more AI-looking). OpenAI GPT Image with `IMAGE_PROVIDER=openai` |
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
frontend/   the web page (index.html, style.css, app.js): log in, make a video, change it at the end
evals/      quality metrics, timing and end-to-end checks
scripts/    command-line tools
tests/      unit and integration tests
loadtest/   Locust load test and its results
deploy/     Caddyfile (the HTTPS front door)
monitoring/ Prometheus settings and the Grafana dashboard
assets/     subtitle fonts (fonts/), your own bgMusic.mp3 and font1.ttf (both optional)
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
- The free Kokoro voice downloads its model files once (about 190 MB) into `data/models/kokoro/` the
  first time a real job speaks. No key or extra install is needed, also on Windows.

### Test

```bash
uv run pytest                    # free: tests and free evals
uv run python -m evals.report    # free: quality metrics of the jobs you made
uv run pytest -m live evals -s   # real AI, costs money
```
