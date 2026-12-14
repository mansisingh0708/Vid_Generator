"""Run one job from prompt to finished video, without the agent or web app.

    job = run_pipeline(job, services, jobs_dir)

The job is saved (shared/job_store.py) after every step, and a step whose result
already exists is skipped. So running the same job again after a crash or a
timeout continues where it stopped, without paying for anything twice.

Spending rules:
* ``job.options.budget_credits`` is a hard limit on video credits.
* ``approve`` is asked before anything is generated.
* A paid task's ID is saved the moment it is submitted.
* A failed video is never resubmitted; an image of the scene (with zoom)
  stands in. That image is the keyframe when ``use_keyframes`` is on, or when
  the video model needs one (Seedance always does).

Safety (when ``services.safety`` is set): every picture is checked as soon as
it is made, so no clip is bought from an unsafe keyframe. A flagged picture is
made once more, then the job stops (``UnsafeMedia``). A flagged clip is treated
as a failed one.

Planning and script writing come first. Then the voice and the scenes are made
side by side: every picture at once, then the clips are submitted one by one
(each checked against the budget) and waited for together. Only this thread
changes the job and saves it; the worker threads just make files.
"""

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from core.llm import LLM, default_llm
from core.media.kie_video import default_videos
from core.media.providers import ImageProvider, VideoProvider, VideoTaskFailed, default_images
from core.media.safety_check import SafetyChecker, UnsafeMedia, default_safety
from core.media.voice_synthesizer import TTS, VoiceResult, default_tts, synthesize_voice
from core.planning.prompt_planner import plan_storyboard
from core.planning.script_writer import write_script
from core.render.renderer import render_video
from shared.config import ADVERT_VOICE_STYLE, FAST_PACED_VOICE_SPEED, PHOTO_STYLES, REALISM_PROMPT, VIDEO_SCENE_SECONDS
from shared.events import EventLog
from shared.job_store import load_job, save_job  # noqa: F401  (others import them from here)
from shared.paths import JobPaths
from shared.schemas import AspectRatio, Job, JobStatus, SceneMedia, SceneStatus, SceneType, Segment, allowed_moves

MAX_PARALLEL = 4  # pictures/clips worked on at once (plus the voice)


class BudgetExceeded(Exception):
    """The videos still to be bought cost more than the job's limit."""


class NotApproved(Exception):
    """The user said no before generation started."""


@dataclass
class Services:
    llm: LLM
    tts: TTS
    images: ImageProvider
    videos: VideoProvider
    safety: SafetyChecker | None = None  # None: generated media is not checked (fine for placeholders)


def real_services() -> Services:
    """The paid AI services chosen in .env (see shared/config.py). ConfigError if a key is missing."""
    return Services(llm=default_llm(), tts=default_tts(), images=default_images(),
                    videos=default_videos(), safety=default_safety())


def run_pipeline(
    job: Job,
    services: Services,
    jobs_dir: Path,
    *,
    approve: Callable[[Job, float], bool] = lambda job, credits: True,
    size: tuple[int, int] | None = None,
    say: Callable[[str], None] = lambda message: None,
) -> Job:
    paths = JobPaths.for_job(jobs_dir, job.id)
    paths.create()
    log = EventLog(paths.events_file)

    def save() -> None:
        save_job(job, jobs_dir)

    save()

    if job.plan is None:
        say("Planning...")
        _enter(job, JobStatus.PLANNING)
        job.plan = plan_storyboard(job.prompt, job.options, services.llm, log=log)
        job.scenes = [SceneMedia(scene_index=s.index) for s in job.plan.segments]
        _enter(job, JobStatus.AWAITING_PLAN_REVIEW)
        save()

    _check_spending(job, services.videos, paths, approve)

    if job.script is None:
        say("Writing the script...")
        _enter(job, JobStatus.SCRIPTING)
        job.script = write_script(job.plan, job.prompt, services.llm, log=log)
        save()

    needs_voice = job.voice_file is None or not paths.absolute(job.voice_file).is_file()
    missing = [s for s in job.plan.segments if not _has_file(job.scene(s.index), paths)]
    if needs_voice or missing:
        _enter(job, JobStatus.GENERATING)
        save()
        with ThreadPoolExecutor(max_workers=MAX_PARALLEL + 1) as pool:
            voice: Future[VoiceResult] | None = None
            if needs_voice:
                say("Voicing the script...")
                voice = pool.submit(
                    synthesize_voice, job.script, job.options.voice, services.tts, services.llm, paths, log,
                    style=ADVERT_VOICE_STYLE if job.plan.advert else None, speed=voice_speed(job),
                )
            try:
                _make_scenes(job, missing, services, paths, log, save, say, pool)
            finally:
                if voice is not None:
                    result = voice.result()  # waits for it; raises if voicing failed
                    job.script = result.script
                    job.voice_file = paths.relative(result.voice_file)
                    save()

    say("Rendering...")
    _enter(job, JobStatus.RENDERING)
    save()
    output = render_job(job, paths, size)
    job.final_videos.append(paths.relative(output))
    job.last_error = None
    _enter(job, JobStatus.AWAITING_FINAL_REVIEW)
    save()
    log.log("render", file=job.final_videos[-1], credits_spent=job.credits_spent)
    return job


def voice_speed(job: Job) -> float:
    """How much quicker than its natural pace the narrator speaks. An advert always speaks at the
    voice's own pace (the user chose Kokoro at 1.0, 2026-12-08: sped-up lines sounded rushed);
    a fast-paced story is 10% quicker."""
    if job.plan and job.plan.advert:
        return 1.0
    return FAST_PACED_VOICE_SPEED if job.render_settings.fast_paced else 1.0


def render_job(job: Job, paths: JobPaths, size: tuple[int, int] | None = None) -> Path:
    """Render the job's next final video (final_v1.mp4, final_v2.mp4, ...) and return its path."""
    version = len(job.final_videos) + 1
    while paths.final_video_file(version).exists():  # never overwrite a finished video
        version += 1
    output = paths.final_video_file(version)
    return render_video(
        job.plan,
        job.script,
        {s.scene_index: paths.absolute(s.current_file) for s in job.scenes},
        paths.absolute(job.voice_file),
        job.render_settings,
        job.options.aspect_ratio,
        output,
        size=size,
    )


def _make_scenes(
    job: Job,
    segments: list[Segment],
    services: Services,
    paths: JobPaths,
    log: EventLog,
    save: Callable[[], None],
    say: Callable[[str], None],
    pool: ThreadPoolExecutor,
) -> None:
    videos = [s for s in segments if s.type == SceneType.VIDEO]
    wants_keyframe = job.options.use_keyframes or services.videos.needs_keyframe

    # 1. Every picture at once: image scenes, and a keyframe for each clip not yet bought.
    pictures: dict[Future[Path], Segment] = {}
    for segment in segments:
        media = job.scene(segment.index)
        is_keyframe = segment.type == SceneType.VIDEO
        if is_keyframe:
            # A video scene needs a starting picture only if its clip is not bought yet
            # and it has no picture already.
            needs_picture = wants_keyframe and media.task_id is None and not _has_keyframe(media, paths)
            if not needs_picture:
                continue
        say(f"Scene {segment.index} ({'keyframe' if is_keyframe else 'image'})...")
        target = paths.scene_file(segment.index, media.next_version, "png")
        pictures[pool.submit(draw_scene_picture, job, segment, services, target, log)] = segment
    for done in as_completed(pictures):
        segment = pictures[done]
        media = job.scene(segment.index)
        if segment.type == SceneType.VIDEO:
            media.keyframe = paths.relative(done.result())
        else:
            media.versions.append(paths.relative(done.result()))
            media.status = SceneStatus.READY
        save()

    # 2. Buy the clips one by one, so the budget is checked before each and every task ID is saved.
    for segment in videos:
        media = job.scene(segment.index)
        if media.task_id is not None:
            continue
        cost = services.videos.credits_per_clip
        if not job.can_afford(cost):
            raise BudgetExceeded(f"Scene {segment.index} would go over the credit limit.")
        say(f"Scene {segment.index} (video)...")
        keyframe = paths.absolute(media.keyframe) if wants_keyframe else None
        media.task_id = services.videos.submit(
            scene_prompt(job, segment), keyframe, VIDEO_SCENE_SECONDS, job.options.aspect_ratio  # like tools.py
        )
        job.credits_spent += cost
        media.status = SceneStatus.GENERATING
        save()
        log.log("video_submitted", scene=segment.index, task_id=media.task_id, credits=cost)

    # 3. Wait for all the clips together.
    clips: dict[Future[Path], Segment] = {}
    for segment in videos:
        media = job.scene(segment.index)
        target = paths.scene_file(segment.index, media.next_version, "mp4")
        clips[pool.submit(download_scene_clip, segment, media.task_id, services, target, log)] = segment
    for done in as_completed(clips):
        segment = clips[done]
        media = job.scene(segment.index)
        try:
            media.versions.append(paths.relative(done.result()))
        except VideoTaskFailed as error:
            say(f"Scene {segment.index} video failed ({error}). Using an image with zoom instead.")
            log.log("video_failed", scene=segment.index, task_id=media.task_id, error=str(error))
            if not _has_keyframe(media, paths):
                target = paths.scene_file(segment.index, media.next_version, "png")
                media.keyframe = paths.relative(draw_scene_picture(job, segment, services, target, log))
            media.versions.append(media.keyframe)
            media.is_fallback = True
        media.status = SceneStatus.READY
        save()


def draw_scene_picture(job: Job, segment: Segment, services: Services, target: Path, log: EventLog) -> Path:
    """Make a scene's picture and check it; a flagged one is made once more, then the job stops."""
    prompt = scene_prompt(job, segment)
    for attempt in (1, 2):
        picture = _draw(services.images, prompt, job.options.aspect_ratio, target)
        flags = services.safety.check_image(picture) if services.safety else []
        if not flags:
            return picture
        # Set it aside, so a resumed job doesn't reuse it, but the user can still look at it.
        picture.replace(picture.with_name(f"{picture.stem}.unsafe{attempt}{picture.suffix}"))
        log.log("safety", scene=segment.index, media="image", flagged=flags,
                action="regenerate" if attempt == 1 else "stop")
    raise UnsafeMedia(
        f"Scene {segment.index}'s picture was flagged as unsafe twice ({', '.join(flags)}). "
        "Change that scene's description and try again."
    )


def download_scene_clip(segment: Segment, task_id: str, services: Services, target: Path, log: EventLog) -> Path:
    """Download a clip and check a few of its frames. A flagged clip counts as a failed one:
    it is not bought again, and the scene's checked picture stands in."""
    clip = _fetch(services.videos, task_id, target)
    flags = services.safety.check_video(clip) if services.safety else []
    if flags:
        clip.replace(clip.with_name(f"{clip.stem}.unsafe{clip.suffix}"))
        log.log("safety", scene=segment.index, media="video", flagged=flags, action="use_image")
        raise VideoTaskFailed(f"the clip was flagged as unsafe ({', '.join(flags)})")
    return clip


def _draw(images: ImageProvider, prompt: str, aspect_ratio: AspectRatio, target: Path) -> Path:
    """Make one picture (in a worker thread). A file kept from an interrupted run is reused, not paid for again."""
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)  # the job's media/ folder may not exist yet
        partial = target.with_name(f"{target.stem}.partial.png")
        images.generate(prompt, aspect_ratio, partial)
        partial.replace(target)
    return target


def _fetch(videos: VideoProvider, task_id: str, target: Path) -> Path:
    """Wait for one clip and download it (in a worker thread)."""
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(f"{target.stem}.partial.mp4")
        videos.download(task_id, partial)
        partial.replace(target)
    return target


def _has_file(media: SceneMedia, paths: JobPaths) -> bool:
    return bool(media.current_file) and paths.absolute(media.current_file).is_file()


def _has_keyframe(media: SceneMedia, paths: JobPaths) -> bool:
    return media.keyframe is not None and paths.absolute(media.keyframe).is_file()


def _enter(job: Job, status: JobStatus) -> None:
    if job.status == status:
        return
    # A job resumed after a crash may still say it was busy with an earlier step.
    if status not in allowed_moves(job.status) and JobStatus.INTERRUPTED in allowed_moves(job.status):
        job.move_to(JobStatus.INTERRUPTED)
    job.move_to(status)


def _check_spending(job: Job, videos: VideoProvider, paths: JobPaths, approve: Callable[[Job, float], bool]) -> None:
    """Stop before generating anything if the remaining videos are unaffordable or unwanted."""
    to_buy = [
        s for s in job.plan.segments
        if s.type == SceneType.VIDEO and job.scene(s.index).task_id is None and not job.scene(s.index).current_file
    ]
    cost = len(to_buy) * videos.credits_per_clip
    if not job.can_afford(cost):
        raise BudgetExceeded(
            f"{len(to_buy)} video clip(s) cost {cost:g} credits, but only {job.credits_left:g} of the "
            f"{job.options.budget_credits:g} credit limit is left. Nothing was generated."
        )
    nothing_made = not any(s.versions or s.keyframe or s.task_id for s in job.scenes)
    if (cost or nothing_made) and not approve(job, cost):
        raise NotApproved("Stopped before generating anything.")


def scene_prompt(job: Job, segment: Segment) -> str:
    """The style bible + the scene's description, + the user's change request if they rejected it.
    Photo styles also ask for a real-camera look (REALISM_PROMPT), so it looks less AI-made.
    Image models like to paint words they see in a prompt, so the prompt says not to."""
    prompt = f"{job.plan.style_bible.as_prompt_prefix()} {segment.prompt}"
    feedback = job.scene(segment.index).feedback
    if feedback:
        prompt += f" Change from the previous version: {feedback}"
    if job.options.style_preset in PHOTO_STYLES:
        prompt += f" {REALISM_PROMPT}"
    return prompt + " No text, letters, captions or subtitles anywhere in the picture."
