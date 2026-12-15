"""The web API. The web page (frontend/) calls it; you can also try it by hand
at http://127.0.0.1:8000/docs while the server runs. Every job route starts
with /api (left out below to keep the list short):

    POST /jobs                    start a job: {"prompt": "...", "seconds": 15, "video_clips": 1,
                                  "video_type": "advert", "font": "Poppins"}. It goes straight to the
                                  finished video ({"auto": false}: stop for reviews 1 and 2 as well)
    GET  /jobs                    your jobs, newest first
    GET  /jobs/{id}               one job, and whether the director is working on it
    POST /jobs/{id}/plan          review 1: {} approves, {"changes": "..."} asks for a new plan
    POST /jobs/{id}/scenes        review 2: {"changes": {"3": "brighter"}}, every other scene approved
                                  ({"narration_notes": {"3": "calmer"}} has the AI rewrite a line,
                                   {"clips": [3]} makes picture scene 3 a moving clip, paid)
                                  (after 3 rounds: {"stills": [2]} shows scene 2 as a still picture)
    POST /jobs/{id}/final         review 3: the user is happy, the job is done
    POST /jobs/{id}/change        review 3: any changes at once, scene by scene and for the whole video:
                                  {"changes": {"2": "a red jar"}, "narration_notes": {"3": "more excited"},
                                   "speeds": {"3": 1.2}, "clips": [4], "stills": [2],
                                   "settings": {"fast_paced": true, "motion": "zoom_in", ...}}
    POST /jobs/{id}/adjust        review 3: render again, e.g. {"font_size": 60}
    POST /jobs/{id}/adjust-text   review 3: the same in words, {"request": "bigger subtitles"}
    POST /jobs/{id}/redo          review 3: {"changes": {"2": "looks odd"}} makes those scenes again
    POST /jobs/{id}/narration     review 3: {"narration": {"2": "new words"}} voiced and rendered again
    POST /jobs/{id}/budget        over the credit limit: {"choice": "buy"}, "picture" or "keep"
    POST /jobs/{id}/cancel
    POST /jobs/{id}/rename        {"title": "Cosmetics ad"}: the name shown in the history
    DELETE /jobs/{id}             delete the video and all its files (not while the director works on it)
    POST /jobs/{id}/resume        carry on after a restart, a stop or an error
    GET  /jobs/{id}/files/{path}  a picture, clip, voice or final video of the job
    GET  /costs                   dollars spent on AI since the server started
    GET  /me                      who you are logged in as, and your limits

    GET  /health                  is the server, its database and its queue working? (no login)
    GET  /metrics                 numbers for Prometheus (no login; keep it off the internet)

After every review answer the director is started again in the background,
and the page polls GET /jobs/{id} to see when it needs the user next.

Login (when the server runs with REQUIRE_LOGIN=yes): every job request needs a
login token (api/auth.py: email + password, or Google).
A person only sees their own jobs; someone else's job answers 404, as if it
did not exist. Each account has a limit of requests per minute (against floods, not usage):
how many videos someone makes is limited only by their credits.
"""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import text

from agent import reviews
from agent.tools import ToolError
from api.auth import current_account
from api.problems import explain, friendly_conflict
from api.runner import JobRunner
from core.llm import SERVICE_ERRORS, LLMBadOutput
from core.planning.guardrails import MAX_INPUT_CHARS, GuardrailFailed, InputRejected, word_range
from shared import metrics
from shared.config import CREDITS_PER_JOB, CREDITS_PER_VIDEO, MAX_QUEUE_LENGTH, get_settings
from shared.database import open_session
from shared.events import EventLog
from shared.job_store import delete_job, editing_job, job_summaries, load_job, save_job
from shared.paths import JobPaths
from core.render.renderer import FONT_FILES, music_preview
from shared.schemas import FONTS, MUSIC_STYLES, AspectRatio, Job, JobOptions, JobStatus, RenderSettings
from shared.accounts import Account, give_credits, take_credits

SERVED_FOLDERS = ("media", "audio", "output")  # never job records or logs
JOBS_LISTED = 300  # the history in the sidebar


def check_login(request: Request) -> None:
    """Runs before every job request: who is asking, and are they over their limit?"""
    request.state.user = None
    if not request.app.state.login:
        return  # one person on their own computer: no login
    user = current_account(request)
    if user is None:
        metrics.REFUSED.labels("login").inc()
        raise HTTPException(401, "Please log in.", headers={"WWW-Authenticate": "Bearer"})
    if not request.app.state.limiter.allow(user.email, user.requests_per_minute):
        metrics.REFUSED.labels("per_minute").inc()
        raise HTTPException(429, f"Too many requests: at most {user.requests_per_minute} a minute. "
                                 "Please wait a moment.", headers={"Retry-After": "60"})
    request.state.user = user


router = APIRouter(prefix="/api", dependencies=[Depends(check_login)])  # every job route needs the login check
public = APIRouter()                                      # /health and /metrics do not


class NewJob(BaseModel):
    prompt: str = Field(min_length=1, max_length=MAX_INPUT_CHARS)  # the same limit as the idea check
    seconds: int = Field(15, ge=5, le=60)
    video_clips: int = Field(1, ge=0, le=4)  # each one is a paid clip in real mode; 0: still pictures only
    style: str = Field("Cinematic", max_length=50)
    video_type: Literal["advert", "story"] = "advert"  # an advert: fast, energetic, sells the product
    font: Literal[FONTS] = "Poppins"  # the subtitle font (can be changed at review 3)
    auto: bool = True  # straight to the finished video; False: the user also checks the plan and the scenes


class PlanAnswer(BaseModel):
    changes: str | None = None  # empty: the plan is approved


class ScenesAnswer(BaseModel):
    changes: dict[int, str] = Field(default_factory=dict)  # scene number -> what to change
    stills: list[int] = Field(default_factory=list)        # video scenes to show as still pictures
    narration: dict[int, str] = Field(default_factory=dict)  # scene number -> the user's own words
    narration_notes: dict[int, str] = Field(default_factory=dict)  # scene number -> "calmer": the AI rewrites it
    clips: list[int] = Field(default_factory=list)  # picture scenes to make moving clips (each one is paid)


class FinalChanges(ScenesAnswer):
    """Review 3: the same boxes as review 2, plus a pace for each line and the whole video's settings."""

    speeds: dict[int, float] = Field(default_factory=dict)  # scene number -> 0.8 (slower) to 1.3 (faster)
    settings: RenderSettings | None = None  # font, subtitles, transitions, zoom, fast-paced


class NarrationEdit(BaseModel):
    narration: dict[int, str]  # scene number -> the words to say instead


class AdjustRequest(BaseModel):
    request: str = Field(min_length=1, max_length=500)


class Rename(BaseModel):
    title: str = Field(min_length=1, max_length=80)


class BudgetAnswer(BaseModel):
    choice: Literal["buy", "picture", "keep"]


@router.post("/jobs", status_code=201)
def create_job(body: NewJob, request: Request) -> dict:
    runner, user = _runner(request), _user(request)
    if runner.queue is not None and runner.queue.length() >= MAX_QUEUE_LENGTH:
        metrics.REFUSED.labels("queue_full").inc()
        raise HTTPException(503, "The server is very busy. Please try again in a minute.",
                            headers={"Retry-After": "60"})

    advert = body.video_type == "advert"
    job = Job(prompt=body.prompt.strip(), owner=user.email if user else None,
              render_settings=RenderSettings(font=body.font, fast_paced=advert),  # an advert is fast-paced
              options=JobOptions(
                  duration_seconds=body.seconds,
                  video_type=body.video_type,
                  style_preset=body.style,
                  aspect_ratio=AspectRatio.LANDSCAPE,  # Seedance always makes 16:9
                  max_video_scenes=body.video_clips,
                  budget_credits=body.video_clips * CREDITS_PER_VIDEO,
                  auto=body.auto,
              ))
    try:
        runner.services(job)  # in free mode, checks there is a placeholder plan for this length
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    # Real mode: every video costs CREDITS_PER_JOB, taken now (each clip costs more when it is bought).
    charged = user is not None and runner.real
    if charged and not take_credits(runner.jobs_dir, user.email, CREDITS_PER_JOB):
        raise HTTPException(402, f"A video costs {CREDITS_PER_JOB:g} credits (and {CREDITS_PER_VIDEO:g} more for "
                                 f"each moving clip). You have {user.credits:g}: please buy credits first.")
    try:
        save_job(job, runner.jobs_dir)
    except Exception:
        if charged:
            give_credits(runner.jobs_dir, user.email, CREDITS_PER_JOB)  # nothing was made
        raise
    metrics.JOBS_CREATED.inc()
    _log(runner, job.id, "new_job", prompt=job.prompt, owner=job.owner)
    runner.start_round(job.id)
    return _view(job, runner)


@router.get("/jobs")
def all_jobs(request: Request) -> list[dict]:
    runner, user = _runner(request), _user(request)
    jobs = job_summaries(runner.jobs_dir, owner=user.email if user else None, limit=JOBS_LISTED)
    running = runner.running_jobs([job["id"] for job in jobs])
    return [{**job, "running": job["id"] in running} for job in jobs]


@router.get("/jobs/{job_id}")
def one_job(job_id: str, request: Request) -> dict:
    return _view(_load(request, job_id), _runner(request))


@router.post("/jobs/{job_id}/plan")
def answer_plan(job_id: str, body: PlanAnswer, request: Request) -> dict:
    runner = _runner(request)
    llm = runner.services(_idle(request, job_id)).llm  # checks the user's text
    if body.changes and body.changes.strip():
        _answer(lambda: reviews.change_plan(runner.jobs_dir, job_id, body.changes, llm))
        _log(runner, job_id, "user_action", action="change_plan", changes=body.changes)
    else:
        _answer(lambda: reviews.approve_plan(runner.jobs_dir, job_id))
        _log(runner, job_id, "user_action", action="approve_plan")
    runner.start_round(job_id)
    return _view(load_job(runner.jobs_dir, job_id), runner)


@router.post("/jobs/{job_id}/scenes")
def answer_scenes(job_id: str, body: ScenesAnswer, request: Request) -> dict:
    runner = _runner(request)
    llm = runner.services(_idle(request, job_id)).llm
    changes = {scene: note for scene, note in body.changes.items() if note.strip()}
    notes = {scene: note for scene, note in body.narration_notes.items() if note.strip()}
    _check_clip_credits(request, body.clips)
    _answer(lambda: reviews.review_scenes(runner.jobs_dir, job_id, llm, changes, body.stills, body.narration, notes,
                                          clips=body.clips))
    _log(runner, job_id, "user_action", action="review_scenes", changes=changes, stills=body.stills,
         narration=body.narration, narration_notes=notes, clips=body.clips)
    runner.start_round(job_id)
    return _view(load_job(runner.jobs_dir, job_id), runner)


@router.post("/jobs/{job_id}/change")
def change_scenes(job_id: str, body: FinalChanges, request: Request) -> dict:
    """From the final video: every change at once. Only what changed is made again, then it is rendered."""
    runner = _runner(request)
    job = _idle(request, job_id)
    llm = runner.services(job).llm
    changes = {scene: note for scene, note in body.changes.items() if note.strip()}
    notes = {scene: note for scene, note in body.narration_notes.items() if note.strip()}
    _check_clip_credits(request, body.clips + _clips_remade(job, changes, body.stills))
    _answer(lambda: reviews.change_scenes(runner.jobs_dir, job_id, llm, changes, body.narration, notes, body.speeds,
                                          body.clips, body.stills, body.settings))
    _log(runner, job_id, "user_action", action="change_scenes", changes=changes, narration=body.narration,
         narration_notes=notes, speeds=body.speeds, clips=body.clips, stills=body.stills,
         settings=body.settings.model_dump() if body.settings else None)
    runner.start_round(job_id)
    return _view(load_job(runner.jobs_dir, job_id), runner)


@router.post("/jobs/{job_id}/narration")
def change_narration(job_id: str, body: NarrationEdit, request: Request) -> dict:
    """From the final video: new words for some scenes. Voiced again and rendered again; no new clips."""
    runner = _runner(request)
    llm = runner.services(_idle(request, job_id)).llm
    _answer(lambda: reviews.edit_narration(runner.jobs_dir, job_id, llm, body.narration))
    _log(runner, job_id, "user_action", action="edit_narration", narration=body.narration)
    runner.start_round(job_id)
    return _view(load_job(runner.jobs_dir, job_id), runner)


@router.post("/jobs/{job_id}/final")
def answer_final(job_id: str, request: Request) -> dict:
    runner = _runner(request)
    _idle(request, job_id)
    job = _answer(lambda: reviews.finish(runner.jobs_dir, job_id))
    _log(runner, job_id, "user_action", action="finish")
    return _view(job, runner)


@router.post("/jobs/{job_id}/reopen")
def reopen(job_id: str, request: Request) -> dict:
    """ "Edit it again": an approved video goes back to the final page. Free: nothing is made yet."""
    runner = _runner(request)
    _idle(request, job_id)
    job = _answer(lambda: reviews.reopen(runner.jobs_dir, job_id))
    _log(runner, job_id, "user_action", action="reopen")
    return _view(job, runner)


@router.post("/jobs/{job_id}/adjust")
def adjust(job_id: str, body: RenderSettings, request: Request) -> dict:
    runner = _runner(request)
    _idle(request, job_id)
    _answer(lambda: reviews.adjust_video(runner.jobs_dir, job_id, body))
    _log(runner, job_id, "user_action", action="adjust", settings=body.model_dump())
    runner.start_round(job_id)
    return _view(load_job(runner.jobs_dir, job_id), runner)


@router.post("/jobs/{job_id}/adjust-text")
def adjust_text(job_id: str, body: AdjustRequest, request: Request) -> dict:
    runner = _runner(request)
    llm = runner.services(_idle(request, job_id)).llm
    _answer(lambda: reviews.adjust_by_text(runner.jobs_dir, job_id, llm, body.request))
    _log(runner, job_id, "user_action", action="adjust_text", request=body.request)
    runner.start_round(job_id)
    return _view(load_job(runner.jobs_dir, job_id), runner)


@router.post("/jobs/{job_id}/redo")
def redo(job_id: str, body: ScenesAnswer, request: Request) -> dict:
    runner = _runner(request)
    llm = runner.services(_idle(request, job_id)).llm
    changes = {scene: note for scene, note in body.changes.items() if note.strip()}
    _answer(lambda: reviews.redo_scenes(runner.jobs_dir, job_id, llm, changes))
    _log(runner, job_id, "user_action", action="redo", changes=changes)
    runner.start_round(job_id)
    return _view(load_job(runner.jobs_dir, job_id), runner)


@router.post("/jobs/{job_id}/budget")
def budget(job_id: str, body: BudgetAnswer, request: Request) -> dict:
    runner = _runner(request)
    _idle(request, job_id)
    _answer(lambda: reviews.answer_budget(runner.jobs_dir, job_id, body.choice))
    _log(runner, job_id, "user_action", action="budget", choice=body.choice)
    runner.start_round(job_id)
    return _view(load_job(runner.jobs_dir, job_id), runner)


@router.post("/jobs/{job_id}/cancel")
def cancel(job_id: str, request: Request) -> dict:
    runner = _runner(request)
    tools = runner.tools(_load(request, job_id))
    _answer(lambda: tools.cancel(job_id))
    _log(runner, job_id, "user_action", action="cancel")
    return _view(load_job(runner.jobs_dir, job_id), runner)


@router.post("/jobs/{job_id}/rename")
def rename(job_id: str, body: Rename, request: Request) -> dict:
    runner = _runner(request)
    _load(request, job_id)
    with editing_job(runner.jobs_dir, job_id) as job:  # the director may be saving the job right now
        job.title = body.title.strip() or None
    return _view(job, runner)


@router.delete("/jobs/{job_id}")
def delete(job_id: str, request: Request) -> dict:
    runner = _runner(request)
    _load(request, job_id)  # it exists, and is this user's
    if runner.is_running(job_id):
        raise HTTPException(409, "The director is working on this video. Cancel it first, or wait until it stops.")
    delete_job(runner.jobs_dir, job_id)
    return {"deleted": job_id}


@router.post("/jobs/{job_id}/resume")
def resume(job_id: str, request: Request) -> dict:
    runner = _runner(request)
    job = _idle(request, job_id)
    if job.status != JobStatus.STARTED:  # a job whose planning never began just runs again
        _answer(lambda: runner.tools(job).resume(job_id))
    _log(runner, job_id, "user_action", action="resume")
    runner.start_round(job_id)
    return _view(load_job(runner.jobs_dir, job_id), runner)


@router.get("/fonts/{name}")
def font_file(name: str) -> FileResponse:
    """A subtitle font, so the page can show how the subtitles will look before rendering."""
    path = FONT_FILES.get(name)
    file = get_settings().assets_dir / path if path else None
    if file is None or not file.is_file():
        raise HTTPException(404, "No such font")  # e.g. "Classic" without assets/font1.ttf: the page uses its own
    return FileResponse(file, media_type="font/ttf", headers={"Cache-Control": "max-age=86400"})


@router.get("/jobs/{job_id}/music/{style}")
def music_sample(job_id: str, style: str, request: Request) -> FileResponse:
    """12 seconds of a music style, as this video would get it: the final page's ▶ Listen button. Free."""
    job = _load(request, job_id)
    if style not in MUSIC_STYLES or job.plan is None:
        raise HTTPException(404, "No such music style")
    folder = JobPaths.for_job(_runner(request).jobs_dir, job_id).root / "output" / "previews"
    folder.mkdir(parents=True, exist_ok=True)
    return FileResponse(music_preview(job.plan, style, get_settings().assets_dir, folder))


@router.get("/jobs/{job_id}/files/{path:path}")
def job_file(job_id: str, path: str, request: Request) -> FileResponse:
    runner = _runner(request)
    _load(request, job_id)  # the job exists, and is this user's
    root = JobPaths.for_job(runner.jobs_dir, job_id).root.resolve()
    file = (root / path).resolve()
    # The path comes from the URL, so make sure it is a file inside media/, audio/ or output/.
    if not file.is_file() or not file.is_relative_to(root):
        raise HTTPException(404, "No such file")
    if file.relative_to(root).parts[0] not in SERVED_FOLDERS:
        raise HTTPException(404, "No such file")
    return FileResponse(file)


@router.get("/costs")
def costs(request: Request) -> dict:
    runner = _runner(request)
    return {"real": runner.real, **runner.costs()}


@router.get("/me")
def me(request: Request) -> dict:
    user = _user(request)
    if user is None:
        return {"name": None, "email": None, "login": False}
    return {"name": user.name, "email": user.email, "login": True,
            "requests_per_minute": user.requests_per_minute, "credits": user.credits}


@public.get("/health")
def health(request: Request, response: Response) -> dict:
    """For Docker and load balancers: 200 if the database (and queue) answer, 503 if not."""
    runner = _runner(request)
    checks = {"database": "ok", "queue": "not used"}
    try:
        with open_session(runner.jobs_dir) as db:
            db.execute(text("SELECT 1"))  # the smallest question a database can answer
    except Exception as error:
        checks["database"] = f"failing: {error}"
    if runner.queue is not None:
        try:
            runner.queue.ping()
            checks["queue"] = "ok"
        except Exception as error:
            checks["queue"] = f"failing: {error}"
    healthy = all(value in ("ok", "not used") for value in checks.values())
    if not healthy:
        response.status_code = 503
    return {"ok": healthy, **checks}


@public.get("/metrics")
def prometheus_metrics(request: Request) -> Response:
    runner = _runner(request)
    if runner.queue is not None:
        try:
            metrics.QUEUE_LENGTH.set(runner.queue.length())
        except Exception:
            pass  # /health reports a broken queue; the other numbers are still worth reading
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# ── Helpers ────────────────────────────────────────────────────────────────


def _runner(request: Request) -> JobRunner:
    return request.app.state.runner


def _user(request: Request) -> Account | None:
    return request.state.user


def _load(request: Request, job_id: str) -> Job:
    """The job, if it exists and belongs to whoever is asking. 404 otherwise."""
    try:
        job = load_job(_runner(request).jobs_dir, job_id)
    except (ValueError, FileNotFoundError):
        raise HTTPException(404, f"There is no job {job_id!r}") from None
    user = _user(request)
    if user is not None and job.owner != user.email:
        raise HTTPException(404, f"There is no job {job_id!r}")  # not "forbidden": IDs stay secret
    return job


def _idle(request: Request, job_id: str) -> Job:
    """Like _load, but 409 while the director is working on the job. A review answer must wait
    until the round has really ended: the round's last step would otherwise undo the answer."""
    job = _load(request, job_id)
    if _runner(request).is_running(job_id):
        raise HTTPException(409, "The director is still finishing the last step. Your changes are still on the "
                                 "page: press the button again in a few seconds.")
    return job


def _check_clip_credits(request: Request, clips: list[int]) -> None:
    """Real mode: can the person pay for the moving clips they asked for? Said now, not after the wait."""
    runner, user = _runner(request), _user(request)
    cost = len(set(clips)) * CREDITS_PER_VIDEO
    if cost and runner.real and user is not None and user.credits < cost:
        raise HTTPException(402, f"{len(set(clips))} moving clip(s) cost {cost:g} credits. "
                                 f"You have {user.credits:g}: please buy credits first.")


def _clips_remade(job: Job, changes: dict[int, str], stills: list[int]) -> list[int]:
    """Clip scenes the user asked to change: each one buys a new clip (a still stays a still)."""
    clip_scenes = {s.index for s in job.plan.segments if s.type.value == "video"} if job.plan else set()
    return [n for n in changes if n in clip_scenes and n not in stills and not job.scene(n).is_fallback]


def _answer(action):
    """Run a review answer, turning its errors into replies the page can show."""
    try:
        return action()
    except (InputRejected, GuardrailFailed, LLMBadOutput) as error:  # the text, or the AI's answer to it
        raise HTTPException(400, str(error)) from error
    except (ToolError, ValueError) as error:  # wrong step, e.g. the plan was already approved
        raise HTTPException(409, friendly_conflict(str(error))) from error
    except SERVICE_ERRORS as error:  # the AI that checks the text is down or refused: say so, not a bare 500
        raise HTTPException(503, "The AI service is busy and did not answer, so nothing was changed. "
                                 "Your changes are still on the page: press the button again in a minute.") from error


def _view(job: Job, runner: JobRunner) -> dict:
    # "problem": what went wrong, in plain words, when the job stopped (api/problems.py)
    # "word_ranges": how many words each scene's narration may have (they depend on the voice)
    ranges = {s.index: word_range(s.duration, job.plan.advert) for s in job.plan.segments} if job.plan else {}
    return {**job.model_dump(mode="json"), "running": runner.is_running(job.id), "problem": explain(job),
            "word_ranges": ranges}


def _log(runner: JobRunner, job_id: str, kind: str, **data) -> None:
    EventLog(JobPaths.for_job(runner.jobs_dir, job_id).events_file).log(kind, **data)
