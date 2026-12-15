"""Data contracts shared by every layer of CineMorph.

Only *structural* rules live here: a field is present, a number is in range,
scenes are numbered 1, 2, 3... Content rules that should make the AI try
again (for example "every video scene is 5 seconds") live in the guardrails,
core/planning/guardrails.py, so they can return a helpful retry message.
"""

import uuid
from datetime import datetime, timezone
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_job_id() -> str:
    return uuid.uuid4().hex[:12]


# ── Enums ──────────────────────────────────────────────────────────────────


class SceneType(StrEnum):
    IMAGE = "image"
    VIDEO = "video"


class AspectRatio(StrEnum):
    PORTRAIT = "9:16"
    LANDSCAPE = "16:9"
    SQUARE = "1:1"

    @property
    def frame_size(self) -> tuple[int, int]:
        """Output (width, height) in pixels."""
        return {
            AspectRatio.PORTRAIT: (1080, 1920),
            AspectRatio.LANDSCAPE: (1920, 1080),
            AspectRatio.SQUARE: (1080, 1080),
        }[self]


class SceneStatus(StrEnum):
    PENDING = "pending"        # not generated yet
    GENERATING = "generating"  # a Kie.ai task is running
    READY = "ready"            # generated, waiting for the user's review
    APPROVED = "approved"
    REJECTED = "rejected"      # the user asked for a regeneration
    FAILED = "failed"          # timed out or errored; may get a fallback


class JobStatus(StrEnum):
    # Each one says what is happening NOW. When a step is finished, the job moves on to the next one.
    STARTED = "started"            # saved, the director has not begun yet
    PLANNING = "planning"          # the idea is checked and the plan is being made
    AWAITING_PLAN_REVIEW = "awaiting_plan_review"  # only when options.auto is False
    SCRIPTING = "scripting"        # the plan is ready; the script is being written
    GENERATING = "generating"      # the script is ready; voice, pictures and clips are being made
    AWAITING_MEDIA_REVIEW = "awaiting_media_review"  # only when options.auto is False
    RENDERING = "rendering"        # everything is made; the final video is being edited
    AWAITING_FINAL_REVIEW = "awaiting_final_review"  # the video is ready: the user's turn
    DONE = "done"
    NEEDS_INPUT = "needs_input"    # a guardrail or the budget needs the user
    INTERRUPTED = "interrupted"    # the server restarted mid-step
    CANCELLED = "cancelled"
    EXPIRED = "expired"            # nobody reviewed for too long
    FAILED = "failed"


WORKING_STATUSES = {JobStatus.PLANNING, JobStatus.SCRIPTING, JobStatus.GENERATING, JobStatus.RENDERING}
AWAITING_STATUSES = {JobStatus.AWAITING_PLAN_REVIEW, JobStatus.AWAITING_MEDIA_REVIEW, JobStatus.AWAITING_FINAL_REVIEW}
FINAL_STATUSES = {JobStatus.DONE, JobStatus.CANCELLED, JobStatus.EXPIRED, JobStatus.FAILED}

# The normal path through the pipeline, plus the loops for edits and redos.
# See "Agent Decides, Code Enforces" in architecture.txt.
_PIPELINE_MOVES: dict[JobStatus, set[JobStatus]] = {
    JobStatus.STARTED: {JobStatus.PLANNING},
    JobStatus.PLANNING: {JobStatus.AWAITING_PLAN_REVIEW, JobStatus.SCRIPTING},  # SCRIPTING: no plan review (auto)
    JobStatus.AWAITING_PLAN_REVIEW: {JobStatus.PLANNING, JobStatus.SCRIPTING},
    JobStatus.SCRIPTING: {JobStatus.GENERATING},
    JobStatus.GENERATING: {JobStatus.AWAITING_MEDIA_REVIEW, JobStatus.RENDERING},
    JobStatus.AWAITING_MEDIA_REVIEW: {JobStatus.GENERATING, JobStatus.RENDERING},
    JobStatus.RENDERING: {JobStatus.AWAITING_FINAL_REVIEW},
    JobStatus.AWAITING_FINAL_REVIEW: {JobStatus.GENERATING, JobStatus.RENDERING, JobStatus.DONE},
    JobStatus.NEEDS_INPUT: WORKING_STATUSES,
    JobStatus.INTERRUPTED: WORKING_STATUSES,
}


def allowed_moves(status: JobStatus) -> set[JobStatus]:
    """Every status a job in ``status`` may move to next."""
    if status == JobStatus.DONE:
        return {JobStatus.AWAITING_FINAL_REVIEW}  # "Edit it again": an approved video can always be changed
    if status in FINAL_STATUSES:
        return set()
    moves = set(_PIPELINE_MOVES.get(status, set())) | {JobStatus.CANCELLED, JobStatus.FAILED}
    if status in WORKING_STATUSES:
        moves |= {JobStatus.NEEDS_INPUT, JobStatus.INTERRUPTED}
    if status in AWAITING_STATUSES:
        moves.add(JobStatus.EXPIRED)
    return moves


class InvalidTransition(ValueError):
    """A job was asked to move to a status it may not reach from where it is."""


# ── Planning ───────────────────────────────────────────────────────────────


class StyleBible(BaseModel):
    """The shared look of the video, added to every image and video prompt."""

    look: str = Field(min_length=1)
    characters: str = ""
    world: str = ""

    def as_prompt_prefix(self) -> str:
        parts = [f"Style: {self.look}"]
        if self.characters:
            parts.append(f"Characters: {self.characters}")
        if self.world:
            parts.append(f"World: {self.world}")
        return ". ".join(parts) + "."


class Segment(BaseModel):
    """One scene of the storyboard."""

    index: int = Field(ge=1)
    type: SceneType
    duration: float = Field(gt=0)
    prompt: str = Field(min_length=1)


class Plan(BaseModel):
    style_bible: StyleBible
    segments: list[Segment] = Field(min_length=1)
    advert: bool = False  # a fast advert: punchy narration at a quicker pace (JobOptions.video_type)
    music_style: str | None = None  # the background music the planner chose (a MUSIC_STYLES name); None: picked by code

    @model_validator(mode="after")
    def _numbered_in_order(self) -> "Plan":
        found = [segment.index for segment in self.segments]
        expected = list(range(1, len(self.segments) + 1))
        if found != expected:
            raise ValueError(f"Scenes must be numbered {expected}, got {found}")
        return self

    @property
    def total_duration(self) -> float:
        return sum(segment.duration for segment in self.segments)

    def segment(self, index: int) -> Segment:
        return self.segments[index - 1]


class ScriptLine(BaseModel):
    """One narration line, spoken during one scene."""

    scene_index: int = Field(ge=1)
    start: float = Field(ge=0)
    end: float
    text: str = Field(min_length=1)
    speed: float = Field(1.0, ge=0.5, le=2.0)  # the user's pace for this line: 0.8 slower ... 1.3 faster
    spoken: float | None = None  # seconds the voice really takes (set when voiced), so subtitles keep up
    stress: list[str] = Field(default_factory=list)  # advert: words the narrator punches, e.g. ["Zero", "now"]

    @model_validator(mode="after")
    def _ends_after_start(self) -> "ScriptLine":
        if self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be after start ({self.start})")
        return self

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def words_per_second(self) -> float:
        return len(self.text.split()) / self.duration


class Script(BaseModel):
    lines: list[ScriptLine] = Field(min_length=1)

    @property
    def full_text(self) -> str:
        return " ".join(line.text for line in self.lines)


# ── Options chosen by the user ─────────────────────────────────────────────


class JobOptions(BaseModel):
    """Chosen at Step 0. Changing these means regenerating media or voice."""

    duration_seconds: int = Field(15, ge=5, le=60)
    # "advert": fast cuts, an energetic voice and narration that sells the product. "story": calm, narrated.
    video_type: Literal["advert", "story"] = "story"
    style_preset: str = "Cinematic"
    voice: str = "Kore"
    aspect_ratio: AspectRatio = AspectRatio.PORTRAIT
    use_keyframes: bool = True
    max_video_scenes: int = Field(1, ge=0, le=4)  # clips in the plan, exactly; each is paid. 0: still pictures only
    budget_credits: float = Field(200, ge=0)
    # True: no plan or scene review. The prompt goes straight to the finished video, and every
    # change is made from there (the web app's way). False: the user checks each step.
    auto: bool = False


# Subtitle fonts people can choose. "Classic" is assets/font1.ttf if you add one, else a system font.
FONTS = ("Poppins", "Anton", "Bebas Neue", "Archivo Black", "Classic")


MOTIONS = ("mixed", "zoom_in", "zoom_out", "pan", "none")  # how still pictures move (core/render/effects.py)
TRANSITIONS = ("crossfade", "flash", "none")              # between scenes (core/render/compositor.py)
# Background music made in code (core/render/music.py). "auto": your assets/bgMusic.mp3 if there is one,
# otherwise a style picked for the video (adverts take turns with the five upbeat ones, stories get calm).
MUSIC_STYLES = ("auto", "pop", "house", "hip_hop", "tropical", "uplifting", "calm")


class RenderSettings(BaseModel):
    """What "Adjust" at Checkpoint 3 may change. A re-render is needed (and with
    ``fast_paced``, the voice lines are timed again too: free, nothing is re-voiced)."""

    font_size: int = Field(48, ge=32, le=96)
    font: Literal[FONTS] = "Poppins"  # the subtitle font; its file is in assets/ (core/render/renderer.py)
    subtitle_position: Literal["bottom", "center", "top"] = "bottom"
    music: bool = True  # background music: assets/bgMusic.mp3, or music made in code (core/render/music.py)
    music_style: Literal[MUSIC_STYLES] = "auto"
    # Music made in code is about 2 dB quieter than the voice before mixing. 0.3 puts it ~13 dB under the voice,
    # where adverts keep it (0.12 was ~21 dB under: too quiet to hear, 2026-12-15).
    music_volume: float = Field(0.3, ge=0.0, le=0.6)        # while the voice speaks
    music_volume_gaps: float = Field(0.7, ge=0.0, le=1.0)   # between voice lines
    film_look: bool = True  # light grain, vignette and calmer colours, so it looks filmed, less AI-made
    transition: Literal[TRANSITIONS] = "crossfade"
    transition_duration: float = Field(0.3, ge=0.0, le=1.0)
    motion: Literal[MOTIONS] = "mixed"  # "mixed": each picture gets its own zoom or pan
    # Fast-paced: quick cuts, punchy zooms, captions a few words at a time, and a quicker voice.
    fast_paced: bool = False


# ── Generated media ────────────────────────────────────────────────────────


class SceneBefore(BaseModel):
    """What a scene was like before the user's change. If its new picture or clip cannot be made,
    the scene goes back to this, so the narrator never describes something that is not on screen."""

    versions: int                # how many files it had: no more than that at the end means nothing new was made
    prompt: str
    keyframe: str | None = None
    words: str | None = None     # the old narration line; None: the change did not rewrite it


class SceneMedia(BaseModel):
    """The generated file(s) for one scene and where its review stands."""

    scene_index: int = Field(ge=1)
    status: SceneStatus = SceneStatus.PENDING
    versions: list[str] = Field(default_factory=list)  # paths relative to the job folder, oldest first
    feedback: str | None = None                         # the user's latest note for this scene
    is_fallback: bool = False                           # an image + zoom standing in for a failed video
    keyframe: str | None = None                         # a video scene's starting image
    task_id: str | None = None                          # the paid video task, saved so it is never bought twice
    use_still: bool = False                             # the user chose a free still picture over a new clip
    before: SceneBefore | None = None                   # while a change is being made: what to go back to

    @property
    def current_file(self) -> str | None:
        return self.versions[-1] if self.versions else None

    @property
    def next_version(self) -> int:
        return len(self.versions) + 1


# ── The job ────────────────────────────────────────────────────────────────


class Job(BaseModel):
    """Everything known about one video request. Saved after every change."""

    id: str = Field(default_factory=new_job_id)
    prompt: str = Field(min_length=1)
    options: JobOptions = Field(default_factory=JobOptions)
    status: JobStatus = JobStatus.STARTED
    owner: str | None = None  # the user who made it; None when nobody needs to log in
    title: str | None = None  # a name the owner gave it in the history; None: the prompt is shown

    plan: Plan | None = None
    script: Script | None = None
    scenes: list[SceneMedia] = Field(default_factory=list)
    voice_file: str | None = None
    render_settings: RenderSettings = Field(default_factory=RenderSettings)
    final_videos: list[str] = Field(default_factory=list)

    feedback: str | None = None  # the user's latest note on the plan, waiting for the planner
    media_review_round: int = 0
    credits_spent: float = 0.0
    over_budget_scene: int | None = None  # paused: this scene's clip would go over the credit limit...
    credits_needed: float = 0.0           # ...by this many credits
    needs_render: bool = False            # the scenes or settings changed since the last final video
    last_error: str | None = None  # shown to the user when NEEDS_INPUT or FAILED
    notice: str | None = None      # shown with the final video: a change that could not be made (and why)
    reopened: bool = False         # an approved video opened again for changes: if left, it is done again, never expired
    resume_status: JobStatus | None = None  # the step an INTERRUPTED or NEEDS_INPUT job carries on from

    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    def move_to(self, new_status: JobStatus) -> None:
        """Change status, refusing any move the pipeline does not allow."""
        if new_status not in allowed_moves(self.status):
            raise InvalidTransition(f"Job {self.id} cannot go from '{self.status}' to '{new_status}'")
        self.status = new_status
        self.updated_at = utc_now()

    def scene(self, index: int) -> SceneMedia:
        for scene in self.scenes:
            if scene.scene_index == index:
                return scene
        raise KeyError(f"Job {self.id} has no scene {index}")

    @property
    def all_scenes_approved(self) -> bool:
        return bool(self.scenes) and all(s.status == SceneStatus.APPROVED for s in self.scenes)

    @property
    def credits_left(self) -> float:
        return self.options.budget_credits - self.credits_spent

    def can_afford(self, credits: float) -> bool:
        return credits <= self.credits_left
