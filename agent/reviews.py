"""What happens when the user answers a review. The web app (Phase 8) calls these.

    approve_plan(jobs_dir, job_id)
    change_plan(jobs_dir, job_id, "make scene 2 at night", llm)
    review_scenes(jobs_dir, job_id, llm, changes={3: "brighter colours"})   # others approved
    review_scenes(jobs_dir, job_id, llm, narration={2: "My own words."})    # new narration line
    review_scenes(jobs_dir, job_id, llm, narration_notes={2: "calmer"})     # the AI rewrites the line
    finish(jobs_dir, job_id)
    reopen(jobs_dir, job_id)                     # an approved video back to the final page, to change it again
    change_scenes(jobs_dir, job_id, llm, changes={2: "a red jar"},          # from the final video: any
                  speeds={3: 1.2}, clips=[4], settings=RenderSettings(fast_paced=True))  # mix of changes
    edit_narration(jobs_dir, job_id, llm, {2: "My own words."})            # from the final video
    redo_scenes(jobs_dir, job_id, llm, {2: "the astronaut looks odd"})      # from the final video
    adjust_video(jobs_dir, job_id, RenderSettings(font_size=60))            # re-render only
    answer_budget(jobs_dir, job_id, "buy")       # over the credit limit: "buy", "picture" or "keep"
    adjust_by_text(jobs_dir, job_id, llm, "bigger subtitles")               # Adjust in plain words

The web app's videos are made with no plan or scene review (JobOptions.auto): the
user's first stop is the final video, and change_scenes makes every change from there.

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
from shared.config import (CREDITS_PER_VIDEO, MAX_LINE_SPEED, MAX_MEDIA_REVIEW_ROUNDS, MAX_VIDEO_SCENES,
                           MIN_LINE_SPEED)
from shared.job_store import editing_job
from shared.schemas import (Job, JobStatus, RenderSettings, SceneBefore, SceneMedia, SceneStatus, SceneType,
                            ScriptLine, utc_now)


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
    typed = set(narration or {})
    narration = _lines_from_notes(jobs_dir, job_id, JobStatus.AWAITING_MEDIA_REVIEW, narration_notes, narration, llm)
    with _waiting_for(jobs_dir, job_id, JobStatus.AWAITING_MEDIA_REVIEW) as job:
        _check_scene_numbers(job, [*changes, *stills, *narration, *clips])
        narration_changed = _set_narration(job, narration, llm, typed)
        limit_reached = job.media_review_round >= MAX_MEDIA_REVIEW_ROUNDS
        if (changes or clips) and limit_reached:
            raise ValueError(f"The scenes were already remade {MAX_MEDIA_REVIEW_ROUNDS} times. "
                             "Keep them, use a still picture, or cancel the job.")
        if stills and not limit_reached:
            raise ValueError(f"A still picture can be chosen only after {MAX_MEDIA_REVIEW_ROUNDS} rounds of changes.")
        _check_clips(job, clips)

        if changes or clips:
            job.notice = None  # a new round of changes: the note about the last one is old news
        for scene in job.scenes:
            number = scene.scene_index
            if number in clips or number in changes:
                scene.before = _as_it_is(job, number)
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


def change_scenes(
    jobs_dir: Path,
    job_id: str,
    llm: LLM,
    changes: dict[int, str] | None = None,
    narration: dict[int, str] | None = None,
    narration_notes: dict[int, str] | None = None,
    speeds: dict[int, float] | None = None,
    clips: list[int] | None = None,
    stills: list[int] | None = None,
    settings: RenderSettings | None = None,
) -> Job:
    """From the final video: everything the user wants different, scene by scene (the same
    boxes as Review 2) and for the whole video. Only what changed is made again; then the
    video is rendered again and comes back to the user.

    * ``changes``          scene -> what to change in its picture or clip. It is made again, and if the
                           note changes what happens, the scene's description and narration are rewritten.
                           A new clip is paid (CREDITS_PER_VIDEO, the video's limit goes up by that much);
                           a clip scene showing a still picture gets a new still picture (free).
    * ``narration``        scene -> the exact words to say instead.
    * ``narration_notes``  scene -> "more excited" (or the words to say): the text AI rewrites the line.
    * ``speeds``           scene -> how fast its line is spoken, MIN_LINE_SPEED to MAX_LINE_SPEED (1 = as voiced).
    * ``clips``            picture scenes to make moving clips. Each one is paid (CREDITS_PER_VIDEO).
    * ``stills``           clip scenes to show as a still picture instead. Free.
    * ``settings``         the whole video: subtitle font, size and place, transitions, zoom, fast-paced.

    Narration, pace and settings need no new picture or clip, so no credits: only the
    changed lines are voiced again (a new pace re-uses the voice already made). ValueError
    if nothing is different.
    """
    changes = {number: _checked(note, llm) for number, note in (changes or {}).items() if note.strip()}
    clips, stills = sorted(set(clips or [])), sorted(set(stills or []))
    typed = set(narration or {})  # the user's own words; the rest are written by the AI from a note
    narration = _lines_from_notes(jobs_dir, job_id, JobStatus.AWAITING_FINAL_REVIEW, narration_notes, narration, llm)
    with _waiting_for(jobs_dir, job_id, JobStatus.AWAITING_FINAL_REVIEW) as job:
        _check_scene_numbers(job, [*changes, *narration, *(speeds or {}), *clips, *stills])
        both = set(clips) & set(stills)
        if both:
            raise ValueError(f"Scene {min(both)} cannot become a clip and a still picture at once.")
        _check_clips(job, clips)
        _check_stills(job, stills)
        job.notice = None  # a new round of changes: the note about the last one is old news

        for number in sorted({*changes, *clips, *stills}):
            note = changes.get(number)
            scene, before = job.scene(number), _as_it_is(job, number)
            if number in clips:
                _turn_into_clip(job, number, note)
            elif number in stills or scene.is_fallback:
                _turn_into_still(job, number, note)  # a still stays a still: only its picture changes, free
            else:
                _reject(scene, note)
                if _is_video_scene(job, number):  # a new clip: the user agreed to pay for it (the page says so)
                    job.options.budget_credits += CREDITS_PER_VIDEO
            if scene.status == SceneStatus.REJECTED:  # something new must be made, and that can fail
                scene.before = before
            if note:
                _rewrite_scene(job, number, note, llm, keep_words=number in narration)

        narration_changed = _set_narration(job, narration, llm, typed)
        pace_changed = _set_speeds(job, speeds or {})
        settings_changed = settings is not None and _set_render_settings(job, settings)
        remade = any(scene.status == SceneStatus.REJECTED for scene in job.scenes)
        if not (remade or stills or narration_changed or pace_changed or settings_changed):
            raise ValueError("Nothing changed: the scenes, narration and settings are the same as before.")
        if remade:
            job.media_review_round = 0  # a new set of rounds, if this job has scene reviews
            job.move_to(JobStatus.GENERATING)  # the agent remakes just those scenes, then renders
        else:
            job.needs_render = True
            job.move_to(JobStatus.RENDERING)  # the agent voices the changed lines, then renders
    return job


def edit_narration(jobs_dir: Path, job_id: str, llm: LLM, narration: dict[int, str]) -> Job:
    """From the final video: say other words in some scenes. Only those lines are voiced
    again, then the video is rendered again. No picture or clip is remade, so no credits."""
    return change_scenes(jobs_dir, job_id, llm, narration=narration)


def _lines_from_notes(jobs_dir: Path, job_id: str, status: JobStatus, notes: dict[int, str] | None,
                      narration: dict[int, str] | None, llm: LLM) -> dict[int, str]:
    """``narration`` plus a new line for each narration note ("calmer"), written by the text AI.
    This runs before the job is locked, as the AI takes a while. The user's exact words win over a note."""
    narration = dict(narration or {})
    notes = {number: note for number, note in (notes or {}).items() if note.strip()}
    if not notes:
        return narration
    job = load_job(jobs_dir, job_id)
    if job.status != status:  # checked again under the lock; this saves a paid AI call
        raise ValueError(f"Job {job_id} is '{job.status}', not '{status}'")
    _check_scene_numbers(job, notes)
    for number, note in notes.items():
        if job.script and number not in narration:
            narration[number] = change_line(job.plan, job.script, number, _checked(note, llm), llm)
    return narration


def _set_narration(job: Job, narration: dict[int, str], llm: LLM, typed: set[int] | None = None) -> bool:
    """Put new words in place of narration lines. True if any line changed. Words the user typed
    (``typed``; all of them when None) must fit the scene: about 1.5 to 2.2 words per second, more in
    an advert or with a quicker voice (word_range). A line the AI wrote may be a little short."""
    changed = False
    for number, words in narration.items():
        words = " ".join(words.split())  # no double spaces or line breaks
        line = _line(job, number)
        if not words or words == line.text:
            continue
        duration = job.plan.segment(number).duration
        low, high = word_range(duration, job.plan.advert)
        count = len(words.split())
        if typed is not None and number not in typed:
            low = 1  # written by the AI from the user's note: a little short is fine
        if not low <= count <= high:
            raise ValueError(f"Scene {number} lasts {duration:g} s, so its narration needs {low}–{high} words "
                             f"(yours has {count}).")
        line.text = _checked(words, llm)
        changed = True
    if changed:
        job.voice_file = None  # voiced again; lines that did not change are reused
    return changed


def _set_speeds(job: Job, speeds: dict[int, float]) -> bool:
    """How fast each line is spoken (the pace slider). True if any line changed. Free: the
    voice already made is played faster or slower, nothing is voiced again."""
    changed = False
    for number, speed in speeds.items():
        if job.plan.advert and abs(_line(job, number).speed - speed) >= 0.01:
            raise ValueError("An advert's narration is spoken at one fixed pace, so its pace cannot be changed.")
        if not MIN_LINE_SPEED <= speed <= MAX_LINE_SPEED:
            raise ValueError(f"Scene {number}: the pace must be from {MIN_LINE_SPEED:g}× to {MAX_LINE_SPEED:g}×.")
        line = _line(job, number)
        if abs(line.speed - speed) >= 0.01:
            line.speed = round(speed, 2)
            changed = True
    if changed:
        job.voice_file = None  # the lines are timed again before the render
    return changed


def _set_render_settings(job: Job, settings: RenderSettings) -> bool:
    """Use new render settings. True if they differ. Fast-paced also quickens the voice,
    so the lines are timed again (free: the voice already made is re-used)."""
    if settings == job.render_settings:
        return False
    if settings.fast_paced != job.render_settings.fast_paced:
        job.voice_file = None
    job.render_settings = settings
    return True


def redo_scenes(jobs_dir: Path, job_id: str, llm: LLM, changes: dict[int, str]) -> Job:
    """From the final video: make some scenes again. If the feedback changes what happens,
    the scene's description and narration line are rewritten, and the voice is made again."""
    if not changes:
        raise ValueError("Say which scene to redo, and why.")
    return change_scenes(jobs_dir, job_id, llm, changes=changes)


def _rewrite_scene(job: Job, number: int, note: str, llm: LLM, keep_words: bool = False) -> None:
    """If the note changes what happens in the scene, rewrite its description and narration line
    (only that line is voiced again). ``keep_words``: the user typed this scene's narration themselves."""
    rewritten = rewrite_scene(job.plan, job.script, number, note, llm)
    if rewritten:
        description, words = rewritten
        job.plan.segment(number).prompt = description
        if not keep_words:
            line, before = _line(job, number), job.scene(number).before
            if before:
                before.words = line.text
            line.text = words
            job.voice_file = None


def adjust_video(jobs_dir: Path, job_id: str, settings: RenderSettings) -> Job:
    """From the final video: render again with new subtitle, transition, zoom or fast-paced settings. Free."""
    with _waiting_for(jobs_dir, job_id, JobStatus.AWAITING_FINAL_REVIEW) as job:
        _set_render_settings(job, settings)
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
        job.reopened = False
    return job


def reopen(jobs_dir: Path, job_id: str) -> Job:
    """ "Edit it again": an approved video goes back to the final page, where anything can be changed.
    Nothing is made again until the user asks for a change."""
    with _waiting_for(jobs_dir, job_id, JobStatus.DONE) as job:
        if not job.final_videos:
            raise ValueError("This video has no finished film to change.")
        job.move_to(JobStatus.AWAITING_FINAL_REVIEW)
        job.reopened = True
        job.notice = None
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


def _as_it_is(job: Job, number: int) -> SceneBefore:
    """The scene as it is now, to go back to if the change cannot be made (agent/tools.py _put_back_kept_scenes)."""
    scene = job.scene(number)
    return SceneBefore(versions=len(scene.versions), prompt=job.plan.segment(number).prompt, keyframe=scene.keyframe)


def _reject(scene: SceneMedia, note: str) -> None:
    scene.feedback = note
    scene.status = SceneStatus.REJECTED
    scene.task_id = None    # a rejected clip is bought again...
    scene.keyframe = None   # ...from a new keyframe that follows the feedback
    scene.is_fallback = False
    scene.use_still = False


def _check_clips(job: Job, clips: list[int]) -> None:
    """Only scenes showing a still picture can become clips, and a video has at most MAX_VIDEO_SCENES clips."""
    for number in clips:
        if _is_video_scene(job, number) and not job.scene(number).is_fallback:
            raise ValueError(f"Scene {number} is already a moving clip.")
    clips_now = sum(1 for s in job.plan.segments if s.type == SceneType.VIDEO)
    new_clip_scenes = [number for number in clips if not _is_video_scene(job, number)]
    if clips_now + len(new_clip_scenes) > MAX_VIDEO_SCENES:
        raise ValueError(f"A video can have at most {MAX_VIDEO_SCENES} moving clips (it has {clips_now}).")


def _check_stills(job: Job, stills: list[int]) -> None:
    """Only scenes showing a moving clip can become a still picture."""
    for number in stills:
        if not _is_video_scene(job, number) or job.scene(number).is_fallback:
            raise ValueError(f"Scene {number} is already a still picture.")


def _turn_into_clip(job: Job, number: int, note: str | None) -> None:
    """Make a scene that shows a still picture a moving clip. The clip starts from the picture
    already made, unless the user also asked to change the picture: then a new one is drawn first.
    (A clip scene showing a still picture, e.g. after a failed clip, just gets its clip bought.)"""
    scene = job.scene(number)
    picture = scene.versions[-1] if scene.versions else None
    if not _is_video_scene(job, number):
        job.plan.segment(number).type = SceneType.VIDEO
        job.options.max_video_scenes = min(MAX_VIDEO_SCENES, job.options.max_video_scenes + 1)
    job.options.budget_credits += CREDITS_PER_VIDEO  # the user agreed to pay for this clip
    _reject(scene, note or "")
    scene.feedback = note  # None: make the clip, nothing to change
    if note is None and picture and picture.endswith(".png"):
        scene.keyframe = picture


def _turn_into_still(job: Job, number: int, note: str | None) -> None:
    """Show a clip scene as a still picture with a slow zoom. Free: its starting picture
    is used if it has one and nothing is to change; otherwise a new picture is drawn."""
    scene = job.scene(number)
    if note is None and scene.keyframe:
        _use_keyframe(scene)
        return
    _reject(scene, note or "")
    scene.feedback = note
    scene.use_still = True  # generate_video draws a picture and buys no clip


def _line(job: Job, number: int) -> ScriptLine:
    return next(line for line in job.script.lines if line.scene_index == number)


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
