"""What happens when the user answers a review. The web app (Phase 8) calls these.

    approve_plan(jobs_dir, job_id)
    change_plan(jobs_dir, job_id, "make scene 2 at night", llm)
    review_scenes(jobs_dir, job_id, llm, changes={3: "brighter colours"})   # others approved
    review_scenes(jobs_dir, job_id, llm, narration={2: "My own words."})    # new narration line
    review_scenes(jobs_dir, job_id, llm, narration_notes={2: "calmer"})     # the AI rewrites the line
    edit_narration(jobs_dir, job_id, llm, {2: "My own words."})            # from the final video
    finish(jobs_dir, job_id)
    adjust_video(jobs_dir, job_id, RenderSettings(font_size=60))            # re-render only
    redo_scenes(jobs_dir, job_id, llm, {2: "the astronaut looks odd"})      # from the final video
    answer_budget(jobs_dir, job_id, "buy")       # over the credit limit: "buy", "picture" or "keep"
    adjust_by_text(jobs_dir, job_id, llm, "bigger subtitles")               # Adjust in plain words

Every piece of text the user types goes through the input guardrail first,
just like the first prompt (InputRejected if it is unsafe or an injection).
After each answer, the agent is started again to carry on.

Each answer changes the job inside ``_waiting_for`` (shared/job_store.py's
editing_job), so two clicks at once, or a rename at the same moment, cannot
undo each other: the second click finds the job already moved on (ValueError).
"""

from contextlib import contextmanager
from pathlib import Path

from core.llm import LLM
from core.pipeline import load_job
from core.planning.adjuster import read_adjust_request
from core.planning.guardrails import InputRejected, check_input, word_range
from core.planning.script_writer import change_line, rewrite_scene
from shared.config import CREDITS_PER_VIDEO, MAX_MEDIA_REVIEW_ROUNDS, MAX_VIDEO_SCENES
from shared.job_store import editing_job
from shared.schemas import Job, JobStatus, RenderSettings, SceneMedia, SceneStatus, SceneType, utc_now


def approve_plan(jobs_dir: Path, job_id: str) -> Job:
    with _waiting_for(jobs_dir, job_id, JobStatus.AWAITING_PLAN_REVIEW) as job:
        job.feedback = None  # a change request the planner never got to is dropped
        job.move_to(JobStatus.SCRIPTING)
    return job


def change_plan(jobs_dir: Path, job_id: str, feedback: str, llm: LLM) -> Job:
    """Keep the plan in review, with the user's note for the planner (the agent re-plans next)."""
    feedback = _checked(feedback, llm)
    with _waiting_for(jobs_dir, job_id, JobStatus.AWAITING_PLAN_REVIEW) as job:
        job.feedback = feedback
        job.updated_at = utc_now()  # the user is active, so don't expire the job
    return job


def review_scenes(
    jobs_dir: Path,
    job_id: str,
    llm: LLM,
    changes: dict[int, str] | None = None,
    stills: list[int] | None = None,
    narration: dict[int, str] | None = None,
    narration_notes: dict[int, str] | None = None,
    clips: list[int] | None = None,
) -> Job:
    """Approve every scene except those in ``changes`` (scene number -> what to change
    in the picture or clip; it goes to the image or video AI).

    ``clips`` lists picture scenes the user wants as moving clips. Each one buys a clip
    (CREDITS_PER_VIDEO) that starts from the picture already made, and raises the video's
    credit limit by that much. The scene keeps its length, so the timing does not change.

    The narration is changed separately, so a note about the words never reaches the
    image AI. ``narration`` (scene number -> the exact words) replaces lines with the
    user's own words; ``narration_notes`` (scene number -> "calmer", or the words to say)
    has the text AI write the new line. Only those lines are voiced again, no picture
    or clip is remade, and it does not count as a round of changes.

    After MAX_MEDIA_REVIEW_ROUNDS rounds of changes nothing more is remade. The
    user keeps each scene as it is, or lists a video scene in ``stills`` to show
    its still picture (with a slow zoom) instead of the clip. Or cancels the job.
    """
    changes = {number: _checked(note, llm) for number, note in (changes or {}).items()}
    stills = stills or []
    clips = sorted(set(clips or []))
    narration = dict(narration or {})
    if narration_notes:  # the AI (OpenAI) writes each new line before the job is locked
        job = load_job(jobs_dir, job_id)
        if job.status != JobStatus.AWAITING_MEDIA_REVIEW:  # checked again under the lock; this saves a paid AI call
            raise ValueError(f"Job {job_id} is '{job.status}', not '{JobStatus.AWAITING_MEDIA_REVIEW}'")
        _check_scene_numbers(job, narration_notes)
        for number, note in narration_notes.items():
            if job.script and number not in narration:  # exact words win over a note
                narration[number] = change_line(job.plan, job.script, number, _checked(note, llm), llm)
    with _waiting_for(jobs_dir, job_id, JobStatus.AWAITING_MEDIA_REVIEW) as job:
        _check_scene_numbers(job, [*changes, *stills, *narration, *clips])
        narration_changed = _set_narration(job, narration, llm)
        limit_reached = job.media_review_round >= MAX_MEDIA_REVIEW_ROUNDS
        if (changes or clips) and limit_reached:
            raise ValueError(f"The scenes were already remade {MAX_MEDIA_REVIEW_ROUNDS} times. "
                             "Keep them, use a still picture, or cancel the job.")
        if stills and not limit_reached:
            raise ValueError(f"A still picture can be chosen only after {MAX_MEDIA_REVIEW_ROUNDS} rounds of changes.")
        _check_clips(job, clips)

        for scene in job.scenes:
            number = scene.scene_index
            if number in clips:
                _turn_into_clip(job, number, changes.get(number))
                continue
            if number in changes:
                _reject(scene, changes[number])
                continue
            if number in stills:
                _use_keyframe(scene)
            scene.status = SceneStatus.APPROVED

        if changes or clips:
            job.media_review_round += 1
        if changes or clips or narration_changed:
            job.move_to(JobStatus.GENERATING)  # the agent remakes just the rejected scenes and changed lines
    return job


def edit_narration(jobs_dir: Path, job_id: str, llm: LLM, narration: dict[int, str]) -> Job:
    """From the final video: say other words in some scenes. Only those lines are voiced
    again, then the video is rendered again. No picture or clip is remade, so no credits."""
    with _waiting_for(jobs_dir, job_id, JobStatus.AWAITING_FINAL_REVIEW) as job:
        _check_scene_numbers(job, narration)
        if not _set_narration(job, narration, llm):
            raise ValueError("The narration is the same as before, so there is nothing to change.")
        job.needs_render = True
        job.move_to(JobStatus.RENDERING)  # the agent voices the changed lines, then renders
    return job


def _set_narration(job: Job, narration: dict[int, str], llm: LLM) -> bool:
    """Put the user's own words in place of narration lines. True if any line changed.
    Each line must fit its scene: about 1.5 to 2.2 words per second (word_range)."""
    changed = False
    for number, words in narration.items():
        words = " ".join(words.split())  # no double spaces or line breaks
        line = next(line for line in job.script.lines if line.scene_index == number)
        if not words or words == line.text:
            continue
        duration = job.plan.segment(number).duration
        low, high = word_range(duration)
        count = len(words.split())
        if not low <= count <= high:
            raise ValueError(f"Scene {number} lasts {duration:g} s, so its narration needs {low}–{high} words "
                             f"(yours has {count}).")
        line.text = _checked(words, llm)
        changed = True
    if changed:
        job.voice_file = None  # voiced again; lines that did not change are reused
    return changed


def redo_scenes(jobs_dir: Path, job_id: str, llm: LLM, changes: dict[int, str]) -> Job:
    """From the final video: make some scenes again. If the feedback changes what happens,
    the scene's description and narration line are rewritten, and the voice is made again."""
    if not changes:
        raise ValueError("Say which scene to redo, and why.")
    with _waiting_for(jobs_dir, job_id, JobStatus.AWAITING_FINAL_REVIEW) as job:
        _check_scene_numbers(job, changes)
        for number, note in changes.items():
            note = _checked(note, llm)
            _reject(job.scene(number), note)
            rewritten = rewrite_scene(job.plan, job.script, number, note, llm)
            if rewritten:
                description, words = rewritten
                job.plan.segment(number).prompt = description
                next(line for line in job.script.lines if line.scene_index == number).text = words
                job.voice_file = None  # only the changed line is voiced again; the others are reused
        job.media_review_round = 0  # a new set of rounds for this redo
        job.move_to(JobStatus.GENERATING)
    return job


def adjust_video(jobs_dir: Path, job_id: str, settings: RenderSettings) -> Job:
    """From the final video: render again with new subtitle or transition settings. Free."""
    with _waiting_for(jobs_dir, job_id, JobStatus.AWAITING_FINAL_REVIEW) as job:
        job.render_settings = settings
        job.needs_render = True
        job.move_to(JobStatus.RENDERING)
    return job


def adjust_by_text(jobs_dir: Path, job_id: str, llm: LLM, text: str) -> Job:
    """Adjust, typed in plain words, e.g. "bigger subtitles at the top"."""
    job = load_job(jobs_dir, job_id)
    if job.status != JobStatus.AWAITING_FINAL_REVIEW:
        raise ValueError(f"Job {job_id} is '{job.status}', not '{JobStatus.AWAITING_FINAL_REVIEW}'")
    return adjust_video(jobs_dir, job_id, read_adjust_request(text, job.render_settings, llm))  # checks again


BUDGET_CHOICES = ("buy", "picture", "keep")


def answer_budget(jobs_dir: Path, job_id: str, choice: str) -> Job:
    """The job paused before a new clip would go over the video's credit limit. The user chooses:

    * "buy":     raise the limit just enough, and buy the new clip;
    * "picture": make a new still picture for the scene instead (free);
    * "keep":    forget the change and keep the scene as it already is (free). Only when
                 something was already made for it.
    """
    if choice not in BUDGET_CHOICES:
        raise ValueError(f"Choose one of {', '.join(BUDGET_CHOICES)}")
    with _waiting_for(jobs_dir, job_id, JobStatus.NEEDS_INPUT) as job:
        if job.over_budget_scene is None:
            raise ValueError(f"Job {job_id} is not waiting for a budget answer")
        scene = job.scene(job.over_budget_scene)
        if choice == "buy":
            job.options.budget_credits += job.credits_needed
        elif choice == "picture":
            scene.use_still = True
        else:
            if not scene.versions:
                raise ValueError(f"Scene {scene.scene_index} has nothing made yet to keep: "
                                 "buy the clip or use a picture.")
            scene.status = SceneStatus.APPROVED  # the user has seen it and keeps it
            scene.feedback = None
            scene.is_fallback = scene.versions[-1].endswith(".png") and _is_video_scene(job, scene.scene_index)
        job.over_budget_scene = None
        job.credits_needed = 0.0
        job.move_to(job.resume_status)
        job.resume_status = None
        job.last_error = None
    return job


def finish(jobs_dir: Path, job_id: str) -> Job:
    with _waiting_for(jobs_dir, job_id, JobStatus.AWAITING_FINAL_REVIEW) as job:
        job.move_to(JobStatus.DONE)
    return job


@contextmanager
def _waiting_for(jobs_dir: Path, job_id: str, status: JobStatus):
    """Change the job, if it is waiting for this answer. ValueError if it is not (any more)."""
    with editing_job(jobs_dir, job_id) as job:
        if job.status != status:
            raise ValueError(f"Job {job_id} is '{job.status}', not '{status}'")
        yield job


def _check_scene_numbers(job: Job, numbers) -> None:
    unknown = set(numbers) - {scene.scene_index for scene in job.scenes}
    if unknown:
        raise ValueError(f"There is no scene {sorted(unknown)}")


def _reject(scene: SceneMedia, note: str) -> None:
    scene.feedback = note
    scene.status = SceneStatus.REJECTED
    scene.task_id = None    # a rejected clip is bought again...
    scene.keyframe = None   # ...from a new keyframe that follows the feedback
    scene.is_fallback = False
    scene.use_still = False


def _check_clips(job: Job, clips: list[int]) -> None:
    """Only picture scenes can become clips, and a video has at most MAX_VIDEO_SCENES clips."""
    for number in clips:
        if _is_video_scene(job, number):
            raise ValueError(f"Scene {number} is already a moving clip.")
    clips_now = sum(1 for s in job.plan.segments if s.type == SceneType.VIDEO)
    if clips_now + len(clips) > MAX_VIDEO_SCENES:
        raise ValueError(f"A video can have at most {MAX_VIDEO_SCENES} moving clips (it has {clips_now}).")


def _turn_into_clip(job: Job, number: int, note: str | None) -> None:
    """Make a picture scene a clip scene. The clip starts from the picture already made,
    unless the user also asked to change the picture: then a new one is drawn first."""
    scene = job.scene(number)
    picture = scene.versions[-1] if scene.versions else None
    job.plan.segment(number).type = SceneType.VIDEO
    job.options.max_video_scenes = min(MAX_VIDEO_SCENES, job.options.max_video_scenes + 1)
    job.options.budget_credits += CREDITS_PER_VIDEO  # the user agreed to pay for this clip
    _reject(scene, note or "")
    scene.feedback = note  # None: make the clip, nothing to change
    if note is None and picture and picture.endswith(".png"):
        scene.keyframe = picture


def _is_video_scene(job: Job, scene_index: int) -> bool:
    return any(s.index == scene_index and s.type == SceneType.VIDEO for s in job.plan.segments)


def _use_keyframe(scene: SceneMedia) -> None:
    """Show a video scene's starting picture instead of its clip."""
    if scene.is_fallback:
        return  # it already shows a still picture
    if scene.keyframe is None:
        raise ValueError(f"Scene {scene.scene_index} has no still picture to use")
    scene.versions.append(scene.keyframe)
    scene.is_fallback = True


def _checked(text: str, llm: LLM) -> str:
    result = check_input(text, llm, kind="feedback")
    if not result.ok:
        raise InputRejected(result.problems)
    return text.strip()
