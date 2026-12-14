"""The 7 tools the director uses to make a video.

    tools = VideoTools(services, jobs_dir)
    tools.plan_storyboard(job_id)
    tools.request_user_review(job_id, "plan")   # the director stops here until the user answers

Every tool:
1. takes a job ID, never raw prompts or file paths, so nothing can slip in
   unchecked text or another job's files;
2. checks the job is at the right step. If not, it raises ToolError with a
   message saying what must happen first (so a mistake in the order can never
   skip a review or buy something too early);
3. does the work, saves the job, and returns a short note for the director.

Pictures, clips and the voice are slow, so those three tools start the work in
the background and return a task ID at once. request_user_review("media") waits
until all of a job's background work is finished before the user sees it.

The order of a normal job:
    plan_storyboard -> request_user_review("plan")            -> user approves
    write_script -> synthesize_voice + generate_image / generate_video for every scene
                 -> request_user_review("media")              -> user approves every scene
    render_final_video -> request_user_review("final_video")  -> user is happy

An ``auto`` job (the web app's) has no plan review: plan_storyboard goes straight on to the
script. Its "media" review approves itself without stopping: the user first sees the finished
video, and changes anything from there (agent/reviews.py change_scenes).

The job's status says what is happening now: PLANNING while the plan is being made,
SCRIPTING while the script is being written, and so on.
"""

import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Literal

from opentelemetry import context as trace_context

from core.media.providers import DailyLimitReached, MaybeBought, VideoTaskFailed
from core.media.safety_check import UnsafeMedia
from core.media.voice_synthesizer import synthesize_voice
from core.pipeline import (Services, download_scene_clip, draw_scene_picture, load_job, render_job, scene_prompt,
                           voice_speed)
from core.planning.guardrails import GuardrailFailed, InputRejected
from core.planning.prompt_planner import plan_storyboard
from core.planning.script_writer import write_script
from shared import metrics
from shared.accounts import find_account, give_credits, take_credits
from shared.config import ADVERT_VOICE_STYLE, CREDITS_PER_JOB, VIDEO_SCENE_SECONDS
from shared.events import EventLog
from shared.job_store import editing_job
from shared.paths import JobPaths
from shared.schemas import WORKING_STATUSES, Job, JobStatus, SceneMedia, SceneStatus, SceneType, Segment
from shared.telemetry import tracer

WAIT_FOR_USER = "Stop now and end your turn: you will be started again with the user's answer."


def kept_scene_notice(scene: int, error: Exception) -> str:
    """What the final page says when a change to a scene could not be made."""
    reason = str(error).lower()
    if isinstance(error, DailyLimitReached):
        return (f"Scene {scene} was not changed: today's free pictures are used up, so it keeps the picture it "
                "had. They start again at 00:00 UTC; ask for that change again after then.")
    if isinstance(error, UnsafeMedia) or "flagged" in reason or "safety" in reason or "nsfw" in reason:
        return (f"Scene {scene} was not changed: the picture service refused the new picture, so the scene keeps "
                "what it had. Try describing the change in other words.")
    return (f"Scene {scene} was not changed: the picture or clip service had a problem, so the scene keeps what "
            "it had. No credits were taken for it. Ask for the change again in a minute.")


class ToolError(Exception):
    """The tool cannot run now. The message tells the agent why, and what to do instead."""


class VideoTools:
    def __init__(self, services: Services, jobs_dir: Path, preview_size: tuple[int, int] | None = None,
                 charge_accounts: bool = False):
        self.services = services
        self.jobs_dir = jobs_dir
        self.preview_size = preview_size  # render smaller (for tests); None means full size
        self.charge_accounts = charge_accounts  # real mode: a clip takes credits from the job owner's account
        self._workers = ThreadPoolExecutor(max_workers=4)
        self._tasks: dict[str, tuple[str, Future]] = {}  # task ID -> (job ID, the background work)

    # ── Tool 1 ─────────────────────────────────────────────────────────────

    def plan_storyboard(self, job_id: str) -> str:
        """Plan the job's scenes and style. Use it for a new job, or after the user asked for plan changes."""
        with self._editing(job_id) as job:
            new_job = job.plan is None and job.status in (JobStatus.STARTED, JobStatus.PLANNING)
            changing = job.feedback and job.status in (JobStatus.AWAITING_PLAN_REVIEW, JobStatus.PLANNING)
            if not new_job and not changing:
                raise ToolError(f"The job is '{job.status}'. Plan only a new job, or after the user asked for changes.")
            if job.status != JobStatus.PLANNING:  # already PLANNING: an earlier try stopped half-way
                job.move_to(JobStatus.PLANNING)
        feedback, previous_plan = job.feedback, job.plan  # both None for a new job

        try:
            plan = plan_storyboard(job.prompt, job.options, self.services.llm,
                                   feedback=feedback, previous_plan=previous_plan, log=self._log(job_id))
        except InputRejected as error:
            # The user's own idea was refused. Trying again cannot help, so the job ends here,
            # and the video's price comes back (nothing was made).
            with self._editing(job_id) as job:
                job.move_to(JobStatus.FAILED)
                job.last_error = f"Your idea was refused: {error} Please start a new video with a different idea."
            if self.charge_accounts and job.owner and feedback is None:
                give_credits(self.jobs_dir, job.owner, CREDITS_PER_JOB)
            return f"Planning stopped: {error} The job has ended. {WAIT_FOR_USER}"
        except GuardrailFailed as error:
            raise ToolError(f"Planning stopped: {error} Try plan_storyboard once more.") from error

        with self._editing(job_id) as job:
            job.plan = plan
            job.scenes = [SceneMedia(scene_index=s.index) for s in plan.segments]
            job.feedback = None
            if job.options.auto:  # no plan review: straight on to the script
                job.move_to(JobStatus.SCRIPTING)
        scenes = ", ".join(f"{s.index}: {s.type.value} {s.duration:g}s" for s in plan.segments)
        return f"Plan ready ({scenes}). Next: {'write_script' if job.options.auto else 'the plan review'}."

    # ── Tool 2 ─────────────────────────────────────────────────────────────

    def write_script(self, job_id: str) -> str:
        """Write the timed narration. Only after the user approved the plan."""
        job = self._load(job_id)
        if job.status != JobStatus.SCRIPTING:
            raise ToolError(f"The job is '{job.status}'. Write the script only after the user approved the plan.")
        try:
            script = write_script(job.plan, job.prompt, self.services.llm, log=self._log(job_id))
        except GuardrailFailed as error:
            raise ToolError(f"Script writing stopped: {error} Try write_script once more.") from error

        with self._editing(job_id) as job:
            job.script = script
            job.move_to(JobStatus.GENERATING)
        return ("Script ready. Next: synthesize_voice, and generate_image or generate_video for every scene "
                "(they run in the background), then request_user_review('media').")

    # ── Tool 3 ─────────────────────────────────────────────────────────────

    def generate_image(self, job_id: str, scene: int) -> str:
        """Start making the picture for an image scene. Returns a task ID; the work runs in the background."""
        job, segment = self._scene_to_make(job_id, scene, SceneType.IMAGE)
        paths, log = self._paths(job_id), self._log(job_id)
        target = paths.scene_file(scene, job.scene(scene).next_version, "png")
        has_one = bool(job.scene(scene).versions)  # a redo: the scene already has a picture

        def work():
            try:
                picture = self._draw_for_redo(job, segment, target, log) if has_one else \
                    draw_scene_picture(job, segment, self.services, target, log)
            except Exception as error:
                if not has_one:
                    raise  # a new scene: without a picture there is no video, so it is tried again
                self._keep_what_it_has(job_id, scene, error)  # a change that failed: keep the old picture
                return
            with self._editing(job_id) as latest:
                media = latest.scene(scene)
                media.versions.append(paths.relative(picture))
                media.status = SceneStatus.READY

        return self._start(job_id, scene, work)

    # ── Tool 4 ─────────────────────────────────────────────────────────────

    def generate_video(self, job_id: str, scene: int) -> str:
        """Buy the clip for a video scene (paid) and start waiting for it. Returns a task ID."""
        job, segment = self._scene_to_make(job_id, scene, SceneType.VIDEO)
        videos, paths, log = self.services.videos, self._paths(job_id), self._log(job_id)
        media = job.scene(scene)
        if media.use_still:  # the user chose not to pay for this clip
            return self._start(job_id, scene, self._still_instead(job, segment))
        keyframe = None
        if media.keyframe and paths.absolute(media.keyframe).is_file():
            keyframe = paths.absolute(media.keyframe)

        if media.task_id:
            # Already bought (before a restart, or its download timed out): wait for that same clip.
            task_id = media.task_id
            log.log("video_resumed", scene=scene, task_id=task_id)
        else:
            if not job.can_afford(videos.credits_per_clip):
                return self._pause_for_budget(job_id, scene, videos.credits_per_clip)
            if not self._account_can_pay(job, videos.credits_per_clip):
                return self._pause_for_budget(job_id, scene, videos.credits_per_clip, account_short=True)

            # 1. The keyframe is made and safety-checked now, so no clip is bought from an unsafe picture.
            if keyframe is None and (job.options.use_keyframes or videos.needs_keyframe):
                target = paths.scene_file(scene, media.next_version, "png")
                try:
                    keyframe = (self._draw_for_redo(job, segment, target, log) if media.versions
                                else draw_scene_picture(job, segment, self.services, target, log))
                except Exception as error:
                    if media.versions:  # a change that failed: nothing bought, the scene keeps its clip
                        self._keep_what_it_has(job_id, scene, error)
                        return f"Scene {scene} keeps what it had: {error}"
                    self._scene_failed(job_id, scene, error)
                    raise ToolError(f"Scene {scene}'s starting picture failed: {error} "
                                    "Try generate_video again.") from error

            # 2. Take the credits from the owner's account, buy the clip, and save its task ID at once
            #    so it is never bought twice. A purchase that fails gives the credits back.
            if self.charge_accounts and job.owner and not take_credits(self.jobs_dir, job.owner, videos.credits_per_clip):
                return self._pause_for_budget(job_id, scene, videos.credits_per_clip, account_short=True)
            try:
                # Every clip is VIDEO_SCENE_SECONDS long. A picture the user turned into a clip may be
                # shorter (e.g. 3 s): the film then shows the clip's first 3 s, so no timing changes.
                task_id = videos.submit(scene_prompt(job, segment), keyframe, VIDEO_SCENE_SECONDS,
                                        job.options.aspect_ratio)
            except Exception as error:  # e.g. the clip service is down
                if self.charge_accounts and job.owner:
                    give_credits(self.jobs_dir, job.owner, videos.credits_per_clip)
                if media.versions:  # a change: the scene keeps the clip or picture it has
                    self._keep_what_it_has(job_id, scene, error)
                    return f"Scene {scene} keeps what it had: {error}"
                if isinstance(error, MaybeBought):  # trying again by itself could pay twice: the user decides
                    return self._pause_after_unclear_purchase(job_id, scene, error)
                self._scene_failed(job_id, scene, error)
                raise ToolError(f"Buying the clip for scene {scene} failed: {error} "
                                "Try generate_video again.") from error
            with self._editing(job_id) as latest:
                bought = latest.scene(scene)
                bought.keyframe = paths.relative(keyframe) if keyframe else None
                bought.task_id = task_id
                latest.credits_spent += videos.credits_per_clip
            metrics.VIDEO_CREDITS.labels(type(videos).__name__).inc(videos.credits_per_clip)
            log.log("video_submitted", scene=scene, task_id=task_id, credits=videos.credits_per_clip)

        # 3. Wait for it in the background. If it fails or is unsafe, a new scene shows its picture instead and
        #    a changed scene keeps what it had. The person gets their credits back (they did not get the clip).
        target = paths.scene_file(scene, media.next_version, "mp4")

        def work():
            try:
                file = download_scene_clip(segment, task_id, self.services, target, log)
                fallback = False
            except VideoTaskFailed as error:
                log.log("video_failed", scene=scene, task_id=task_id, error=str(error))
                if media.versions:
                    self._keep_what_it_has(job_id, scene, error)
                    self._give_back_clip(job)
                    return
                file = keyframe or draw_scene_picture(job, segment, self.services,
                                                      paths.scene_file(scene, media.next_version, "png"), log)
                fallback = True
                self._give_back_clip(job)
            with self._editing(job_id) as latest:
                done = latest.scene(scene)
                done.versions.append(paths.relative(file))
                done.is_fallback = fallback
                done.status = SceneStatus.READY

        return self._start(job_id, scene, work)

    # ── Tool 5 ─────────────────────────────────────────────────────────────

    def synthesize_voice(self, job_id: str) -> str:
        """Start voicing the script, line by line. Returns a task ID; the work runs in the background."""
        job = self._load(job_id)
        if job.status not in (JobStatus.GENERATING, JobStatus.RENDERING):  # RENDERING: the user changed a line
            raise ToolError(f"The job is '{job.status}'. Voice the script right after write_script.")
        if job.voice_file or self._is_running(job_id, "voice"):
            raise ToolError("The voice is already made (or being made). Nothing to do.")
        paths, log = self._paths(job_id), self._log(job_id)

        def work():
            style = ADVERT_VOICE_STYLE if job.plan.advert else None  # an advert's narrator sounds energetic
            result = synthesize_voice(job.script, job.options.voice, self.services.tts, self.services.llm, paths, log,
                                      style=style, speed=voice_speed(job))
            with self._editing(job_id) as latest:
                latest.script = result.script  # a line may have been shortened to fit its scene
                latest.voice_file = paths.relative(result.voice_file)

        return self._start(job_id, "voice", work)

    # ── Tool 6 ─────────────────────────────────────────────────────────────

    def render_final_video(self, job_id: str) -> str:
        """Edit everything into the final video. Only when the user has approved every scene."""
        self.wait_for_background_work(job_id)  # e.g. a narration line being voiced again
        job = self._load(job_id)
        allowed = (JobStatus.AWAITING_MEDIA_REVIEW, JobStatus.RENDERING, JobStatus.AWAITING_FINAL_REVIEW)
        if job.status not in allowed:
            raise ToolError(f"The job is '{job.status}'. Render only after the user approved the scenes.")
        not_approved = [s.scene_index for s in job.scenes if s.status != SceneStatus.APPROVED]
        if not_approved:
            raise ToolError(f"Cannot render: scene(s) {not_approved} are not approved by the user yet.")
        if not job.voice_file:
            raise ToolError("Cannot render: the voice is not made yet. Call synthesize_voice.")

        with self._editing(job_id) as job:
            if job.status != JobStatus.RENDERING:
                job.move_to(JobStatus.RENDERING)
            job.needs_render = True
        output = render_job(job, self._paths(job_id), self.preview_size)
        with self._editing(job_id) as job:
            job.final_videos.append(self._paths(job_id).relative(output))
            job.needs_render = False
        self._log(job_id).log("render", file=job.final_videos[-1], credits_spent=job.credits_spent)
        return f"Rendered {output.name}. Next: request_user_review('final_video')."

    # ── Tool 7 ─────────────────────────────────────────────────────────────

    def request_user_review(self, job_id: str, what: Literal["plan", "media", "final_video"]) -> str:
        """Pause and show the user the plan, all the scenes, or the final video.
        An ``auto`` job (JobOptions.auto) has no plan review, and its scene review approves itself
        at once and the agent carries on, so the user's first stop is the finished video."""
        job = self._load(job_id)

        if what == "plan":
            if job.status != JobStatus.PLANNING or job.plan is None:
                raise ToolError(f"The job is '{job.status}'. Call plan_storyboard first.")
            with self._editing(job_id) as job:
                job.move_to(JobStatus.AWAITING_PLAN_REVIEW)
            return f"The user is reviewing the plan. {WAIT_FOR_USER}"

        if what == "media":
            if job.status != JobStatus.GENERATING:
                raise ToolError(f"The job is '{job.status}'. Make the scenes first.")
            self.wait_for_background_work(job_id)
            if self._put_back_kept_scenes(job_id):  # some old words are back: say those lines again
                self.synthesize_voice(job_id)
                self.wait_for_background_work(job_id)
            job = self._load(job_id)
            not_ready = [s.scene_index for s in job.scenes if s.status not in (SceneStatus.READY, SceneStatus.APPROVED)]
            if not_ready:
                raise ToolError(f"Scene(s) {not_ready} are not made (or failed: {job.last_error}). "
                                "Call generate_image / generate_video for them.")
            if not job.voice_file:
                raise ToolError(f"The voice is not made (or failed: {job.last_error}). Call synthesize_voice.")
            if job.options.auto:
                with self._editing(job_id) as job:
                    for scene in job.scenes:
                        scene.status = SceneStatus.APPROVED
                    job.needs_render = True  # a redo from the final video needs a new final video
                    job.move_to(JobStatus.RENDERING)
                self._log(job_id).log("auto_approved", review="media")
                return "This video has no scene review: every scene is approved. Next: render_final_video."
            with self._editing(job_id) as job:
                job.move_to(JobStatus.AWAITING_MEDIA_REVIEW)
            return f"The user is reviewing all the scenes. {WAIT_FOR_USER}"

        if what == "final_video":
            if job.status != JobStatus.RENDERING or job.needs_render or not job.final_videos:
                raise ToolError(f"The job is '{job.status}'. Call render_final_video first.")
            with self._editing(job_id) as job:
                job.move_to(JobStatus.AWAITING_FINAL_REVIEW)
            return f"The user is watching the final video. {WAIT_FOR_USER}"

        raise ToolError("'what' must be 'plan', 'media' or 'final_video'.")

    # ── For the web app, not the agent ─────────────────────────────────────

    def cancel(self, job_id: str) -> None:
        """The user's ✖ Cancel. Background work that has not started is dropped; work already
        running finishes (a bought clip cannot be un-bought), but nothing new starts. Files are kept."""
        for owner, future in list(self._tasks.values()):
            if owner == job_id:
                future.cancel()
        with self._editing(job_id) as job:
            job.move_to(JobStatus.CANCELLED)  # InvalidTransition if it is already finished

    def pause_for_user(self, job_id: str, reason: str) -> None:
        """Call when a round ends. If the agent stopped without asking the user (it got stuck, or an
        AI service failed), the job waits as NEEDS_INPUT with the reason, so it never hangs unseen."""
        with self._editing(job_id) as job:
            if job.last_error and job.last_error not in reason:
                reason = f"{reason}\nLast error: {job.last_error}"  # keep the real cause, e.g. a picture that failed
            if job.status in WORKING_STATUSES:
                job.resume_status = job.status
                job.move_to(JobStatus.NEEDS_INPUT)
                job.last_error = reason
            elif job.status == JobStatus.STARTED:  # planning never began; the user can resume or cancel
                job.last_error = reason

    def resume(self, job_id: str) -> None:
        """Put an INTERRUPTED or NEEDS_INPUT job back at the step it stopped at. Then run a round."""
        with self._editing(job_id) as job:
            if job.status not in (JobStatus.INTERRUPTED, JobStatus.NEEDS_INPUT) or job.resume_status is None:
                raise ToolError(f"The job is '{job.status}': there is nothing to resume.")
            job.move_to(job.resume_status)
            job.resume_status = None
            job.last_error = None
            job.over_budget_scene = None  # it is asked again if it is still too expensive
            job.credits_needed = 0.0

    def note_error(self, job_id: str, error: str) -> None:
        """A step broke in an unexpected way: logged, and kept on the job so the user is told the cause."""
        try:
            self._log(job_id).log("tool_failed", error=error)
            with self._editing(job_id) as job:
                job.last_error = error
        except Exception:  # e.g. the job was deleted meanwhile: nothing to note it on
            pass

    def log_event(self, job_id: str, kind: str, **details) -> None:
        """Add a line to the job's event log (used by the director)."""
        self._log(job_id).log(kind, **details)

    # ── Helpers ────────────────────────────────────────────────────────────

    def _scene_to_make(self, job_id: str, scene: int, kind: SceneType) -> tuple[Job, Segment]:
        """Check that this scene may be made now, and return the job and the scene's plan."""
        job = self._load(job_id)
        if job.status != JobStatus.GENERATING:
            raise ToolError(f"The job is '{job.status}'. Make scenes only after write_script (or after the "
                            "user asked for changes).")
        segment = next((s for s in job.plan.segments if s.index == scene), None)
        if segment is None:
            raise ToolError(f"There is no scene {scene}; the plan has scenes 1 to {len(job.plan.segments)}.")
        if segment.type != kind:
            raise ToolError(f"Scene {scene} is a {segment.type.value} scene: use generate_{segment.type.value}.")
        status = job.scene(scene).status
        if status == SceneStatus.APPROVED:
            raise ToolError(f"Scene {scene} is already approved by the user. Leave it as it is.")
        if status in (SceneStatus.GENERATING, SceneStatus.READY):
            raise ToolError(f"Scene {scene} is already {status.value}. Nothing to do.")
        return job, segment

    def _account_can_pay(self, job: Job, cost: float) -> bool:
        """In real mode, does the owner's account have the credits? (Always yes in free mode.)"""
        if not self.charge_accounts or not job.owner:
            return True
        account = find_account(self.jobs_dir, job.owner)
        return account is not None and account.credits >= cost

    def _pause_for_budget(self, job_id: str, scene: int, cost: float, account_short: bool = False) -> str:
        """Stop BEFORE buying a clip the job (or its owner's account) cannot afford, and let the user decide."""
        # Let the pictures and voice already started finish first, so nothing changes
        # the job while the user is deciding.
        self.wait_for_background_work(job_id)
        with self._editing(job_id) as job:
            job.over_budget_scene = scene
            job.credits_needed = max(0.0, cost - job.credits_left)  # to raise this video's own limit
            job.resume_status = job.status
            job.move_to(JobStatus.NEEDS_INPUT)
            if account_short:
                account = find_account(self.jobs_dir, job.owner)
                job.last_error = (f"Your account has {account.credits:g} credits, and a clip for scene {scene} "
                                  f"costs {cost:g}. Buy more credits, then choose Buy it.")
            else:
                job.last_error = (f"This video's spending limit is {job.options.budget_credits:g} credits and it "
                                  f"has used {job.credits_spent:g}. A new clip for scene {scene} costs {cost:g} more."
                                  f"{self._account_credits(job)}")
        self._log(job_id).log("budget_pause", scene=scene, cost=cost, credits_left=job.credits_left)
        return f"Paused: {job.last_error} Nothing was bought. {WAIT_FOR_USER}"

    def _pause_after_unclear_purchase(self, job_id: str, scene: int, error: MaybeBought) -> str:
        """The clip service never said whether it took the order. The user decides whether to order again (Resume)."""
        self.wait_for_background_work(job_id)
        self._scene_failed(job_id, scene, error)
        with self._editing(job_id) as job:
            job.resume_status = job.status
            job.move_to(JobStatus.NEEDS_INPUT)
        return f"Paused: scene {scene}: {error} {WAIT_FOR_USER}"

    def _give_back_clip(self, job: Job) -> None:
        """A bought clip was not delivered: its credits go back to the owner, and it does not count
        against this video's limit."""
        cost = self.services.videos.credits_per_clip
        if self.charge_accounts and job.owner:
            give_credits(self.jobs_dir, job.owner, cost)
        with self._editing(job.id) as latest:
            latest.credits_spent = max(0.0, latest.credits_spent - cost)

    def _account_credits(self, job: Job) -> str:
        """" Your account has 32 credits." With accounts that is the person's own balance; on a
        computer without accounts it is the Kie.ai balance (free to ask). "" when nobody can say."""
        if self.charge_accounts and job.owner:
            account = find_account(self.jobs_dir, job.owner)
            return f" Your account has {account.credits:g} credits." if account else ""
        try:
            return f" Your Kie.ai keys have {self.services.videos.credits_left():g} credits in all."
        except Exception:  # free mode's placeholder clips have no account, or Kie.ai did not answer
            return ""

    def _still_instead(self, job: Job, segment: Segment):
        """The background work for a video scene that gets a still picture instead of a clip."""
        paths, log = self._paths(job.id), self._log(job.id)
        target = paths.scene_file(segment.index, job.scene(segment.index).next_version, "png")
        has_one = bool(job.scene(segment.index).versions)

        def work():
            try:
                picture = self._draw_for_redo(job, segment, target, log) if has_one else \
                    draw_scene_picture(job, segment, self.services, target, log)
            except Exception as error:
                if not has_one:
                    raise
                self._keep_what_it_has(job.id, segment.index, error)  # as in generate_image
                return
            with self._editing(job.id) as latest:
                media = latest.scene(segment.index)
                media.keyframe = paths.relative(picture)
                media.versions.append(media.keyframe)
                media.is_fallback = True
                media.status = SceneStatus.READY

        return work

    def _draw_for_redo(self, job: Job, segment: Segment, target: Path, log: EventLog) -> Path:
        """A changed scene's new picture, tried twice (a flagged or failed picture often works the second
        time). Used up for today: not tried again, as that cannot help."""
        try:
            return draw_scene_picture(job, segment, self.services, target, log)
        except DailyLimitReached:
            raise
        except Exception as error:
            log.log("redo_retry", scene=segment.index, error=str(error))
            return draw_scene_picture(job, segment, self.services, target, log)

    def _keep_what_it_has(self, job_id: str, scene: int, error: Exception) -> None:
        """A scene the user asked to change could not get its new picture or clip (today's free pictures
        are used up, the picture was refused, or a service failed). It keeps the picture or clip it has,
        so the user's other changes are still made, and the page says why. Its old description and words
        come back in _put_back_kept_scenes."""
        self._log(job_id).log("kept_old_scene", scene=scene, reason=str(error))
        with self._editing(job_id) as job:
            media = job.scene(scene)
            media.status = SceneStatus.READY
            media.task_id = None  # nothing new was bought
            if media.versions:  # what it shows is what it had: a still or a clip
                segment = job.plan.segment(scene)
                media.is_fallback = segment.type == SceneType.VIDEO and media.versions[-1].endswith(".png")
            notice = kept_scene_notice(scene, error)
            job.notice = f"{job.notice} {notice}" if job.notice else notice  # more than one scene may be kept

    def _put_back_kept_scenes(self, job_id: str) -> bool:
        """Scenes whose change could not be made go back to their old description, starting picture and
        narration, to match what is on screen. Call it when no background work is running (the voice step
        saves the script too). True if narration was put back, so the voice must be made again."""
        paths, words_back = self._paths(job_id), False
        with self._editing(job_id) as job:
            for media in job.scenes:
                before = media.before
                if before is None or media.status not in (SceneStatus.READY, SceneStatus.APPROVED):
                    continue
                media.before = None
                if len(media.versions) > before.versions:
                    continue  # the change was made
                job.plan.segment(media.scene_index).prompt = before.prompt
                media.keyframe = before.keyframe
                if before.words is not None:
                    line = next(line for line in job.script.lines if line.scene_index == media.scene_index)
                    line.text = before.words
                    job.voice_file = None
                    words_back = True
                # A picture drawn for the failed change is set aside, or the next change would reuse it.
                unused = paths.scene_file(media.scene_index, media.next_version, "png")
                if unused.is_file():
                    unused.replace(unused.with_name(f"{unused.stem}.unused{unused.suffix}"))
        return words_back

    def _scene_failed(self, job_id: str, scene: int, error: Exception) -> None:
        """A new scene could not be made: noted on the job, so the agent tries again and the user sees why."""
        self._log(job_id).log("background_failed", what=f"Scene {scene}", error=str(error))
        with self._editing(job_id) as job:
            job.scene(scene).status = SceneStatus.FAILED
            job.last_error = f"Scene {scene}: {error}"

    def _start(self, job_id: str, what: int | str, work) -> str:
        """Run ``work`` in the background and return its task ID. ``what`` is a scene number or "voice"."""
        task_id = f"{job_id}-{what}-{len(self._tasks) + 1}"
        if what != "voice":
            with self._editing(job_id) as job:
                job.scene(what).status = SceneStatus.GENERATING

        trace = trace_context.get_current()  # so the work shows inside the round's trace

        def run():
            if self._load(job_id).status == JobStatus.CANCELLED:
                return  # the user cancelled while this was waiting: buy nothing
            token = trace_context.attach(trace)
            started, outcome = time.perf_counter(), "ok"
            try:
                with tracer.start_as_current_span(f"make {'voice' if what == 'voice' else f'scene {what}'}"):
                    work()
            except Exception as error:  # recorded on the job and in its log, so the agent and the user can see it
                outcome = "error"
                name = "Voice" if what == "voice" else f"Scene {what}"
                self._log(job_id).log("background_failed", what=name, error=str(error))
                with self._editing(job_id) as job:
                    job.last_error = f"{name}: {error}"
                    if what != "voice":
                        job.scene(what).status = SceneStatus.FAILED
            finally:
                trace_context.detach(token)
                metrics.BACKGROUND_SECONDS.labels("voice" if what == "voice" else "scene", outcome).observe(
                    time.perf_counter() - started)

        self._tasks[task_id] = (job_id, self._workers.submit(run))
        return f"Started (task {task_id}). It runs in the background."

    def _is_running(self, job_id: str, what: str) -> bool:
        return any(owner == job_id and f"-{what}-" in task_id and not future.done()
                   for task_id, (owner, future) in self._tasks.items())

    def close(self) -> None:
        """Wait for all background work, then free its threads. Call it when the round ends."""
        self._workers.shutdown(wait=True)

    def wait_for_background_work(self, job_id: str) -> None:
        """Wait until every picture, clip and voice this job started here is finished."""
        for owner, future in list(self._tasks.values()):
            if owner == job_id and not future.cancelled():
                future.result()  # errors are already recorded on the job by _start

    def _load(self, job_id: str) -> Job:
        try:
            return load_job(self.jobs_dir, job_id)
        except (FileNotFoundError, ValueError):
            raise ToolError(f"There is no job {job_id!r}.") from None

    def _editing(self, job_id: str):
        """Load the job, let the caller change it, then save it. One change at a time per job
        (shared/job_store.py), because background work, workers and the web page all change jobs."""
        self._load(job_id)  # a clear ToolError if there is no such job
        return editing_job(self.jobs_dir, job_id)

    def _paths(self, job_id: str) -> JobPaths:
        return JobPaths.for_job(self.jobs_dir, job_id)

    def _log(self, job_id: str) -> EventLog:
        return EventLog(self._paths(job_id).events_file)
