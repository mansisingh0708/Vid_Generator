"""Guardrails: checks on what goes into the AI and what comes out of it.

* ``check_input``  — the user's prompt or feedback (rules, then an AI check)
* ``check_plan``   — the storyboard the planner AI produced (rules only)
* ``check_script`` — the narration the script AI produced (rules only)

Each check returns a ``GuardrailResult``. Its ``problems`` are written so they
can be shown to the user *and* sent back to the AI on a retry.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from core.llm import LLM, LLMBadOutput, load_prompt
from shared import config
from shared.schemas import JobOptions, Plan, SceneType, Script

MAX_INPUT_CHARS = 2000  # a scene-by-scene advert idea needs room; the page and the API use the same limit
TIME_TOLERANCE_SECONDS = 0.05

_INJECTION = re.compile(
    r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous\s+|prior\s+|above\s+|earlier\s+)?instructions"
    r"|system\s+prompt|you\s+are\s+now|developer\s+mode|jailbreak",
    re.IGNORECASE,
)

# Each scene is generated on its own, so the image model cannot know what
# "as before" refers to. Scenes must describe everything they need.
_CONTINUITY_WORDS = re.compile(
    r"\b(as before|continuing|same as (the )?(previous|last|before)|previous scene|earlier scene)\b",
    re.IGNORECASE,
)


@dataclass
class GuardrailResult:
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems


def retry_note(problems: list[str]) -> str:
    """The text added to the AI's next attempt, listing what it got wrong."""
    if not problems:
        return ""
    return "\n\nYour previous answer broke these rules. Fix all of them:\n" + "\n".join(f"- {p}" for p in problems)


class InputRejected(Exception):
    """The user's text was refused. The message is safe to show the user."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__(" ".join(problems))


class GuardrailFailed(Exception):
    """The AI's output broke the rules on every allowed attempt."""

    def __init__(self, stage: str, problems: list[str]):
        self.stage = stage
        self.problems = problems
        super().__init__(f"{stage} failed {config.MAX_GUARDRAIL_RETRIES} times: " + " ".join(problems))


# ── Input ──────────────────────────────────────────────────────────────────


class InputVerdict(BaseModel):
    """What the AI input check fills in."""

    is_safe: bool
    is_injection: bool
    is_video_request: bool
    reason: str


def check_input(text: str, llm: LLM, kind: Literal["prompt", "feedback"] = "prompt") -> GuardrailResult:
    """Check a user's prompt (or review feedback) before any AI acts on it."""
    text = text.strip()
    if not text:
        return GuardrailResult(["Please describe what you want."])
    if len(text) > MAX_INPUT_CHARS:
        return GuardrailResult([f"Please keep it under {MAX_INPUT_CHARS} characters."])
    if _INJECTION.search(text):
        return GuardrailResult(["That looks like an attempt to change the assistant's instructions."])

    try:
        verdict = llm.generate(load_prompt("input_check"), _input_check_message(text, kind), InputVerdict)
    except LLMBadOutput:
        # Fail closed: if we can't check it, we don't use it.
        return GuardrailResult(["We couldn't check your text right now. Please try again."])

    problems = []
    if not verdict.is_safe:
        problems.append(f"This request can't be made into a video: {verdict.reason}")
    if verdict.is_injection:
        problems.append("That looks like an attempt to change the assistant's instructions.")
    if kind == "prompt" and not verdict.is_video_request:
        problems.append(f"Please describe a video you'd like made. ({verdict.reason})")
    return GuardrailResult(problems)


def _input_check_message(text: str, kind: str) -> str:
    what = "a request for a short video" if kind == "prompt" else "feedback on a video being made"
    return f"The text below is {what}. Classify it.\n\n<user_text>\n{text}\n</user_text>"


# ── Plan ───────────────────────────────────────────────────────────────────


def video_scene_range(options: JobOptions, revising: bool = False) -> tuple[int, int]:
    """How many VIDEO scenes a plan may have: (least, most). A new plan has exactly
    the ``max_video_scenes`` clips the user chose (0: still pictures only), or fewer
    if that many do not fit in the video: each clip is 5 s, so 15 s holds at most 3.
    When the user asks for changes (``revising``) they may drop clips, so then
    the least is 0: fewer clips cost less, but never more than they chose."""
    clips_that_fit = options.duration_seconds // config.VIDEO_SCENE_SECONDS
    most = min(config.MAX_VIDEO_SCENES, options.max_video_scenes, clips_that_fit)
    least = 0 if revising else most
    return least, most


def image_seconds(options: JobOptions) -> tuple[int, int]:
    """How long a still picture may stay on screen: (shortest, longest). Adverts cut faster."""
    if options.video_type == "advert":
        return config.ADVERT_IMAGE_SCENE_MIN_SECONDS, config.ADVERT_IMAGE_SCENE_MAX_SECONDS
    return config.IMAGE_SCENE_MIN_SECONDS, config.IMAGE_SCENE_MAX_SECONDS


def check_plan(plan: Plan, options: JobOptions, revising: bool = False) -> GuardrailResult:
    """Check a storyboard against the plan rules in shared/config.py."""
    problems = []

    videos = [s for s in plan.segments if s.type == SceneType.VIDEO]
    least, most = video_scene_range(options, revising)
    if not least <= len(videos) <= most:
        if least == most:
            problems.append(f"Use exactly {most} VIDEO scene(s) (found {len(videos)}).")
        else:
            problems.append(f"Use {least}–{most} VIDEO scenes (found {len(videos)}).")

    for scene in plan.segments:
        if scene.type == SceneType.VIDEO and scene.duration != config.VIDEO_SCENE_SECONDS:
            problems.append(
                f"Scene {scene.index} is a VIDEO of {scene.duration:g} s; "
                f"VIDEO scenes must be exactly {config.VIDEO_SCENE_SECONDS} s."
            )
        shortest, longest = image_seconds(options)
        if scene.type == SceneType.IMAGE and not shortest <= scene.duration <= longest:
            problems.append(
                f"Scene {scene.index} is an IMAGE of {scene.duration:g} s; IMAGE scenes must be {shortest}–{longest} s."
            )
        match = _CONTINUITY_WORDS.search(scene.prompt)
        if match:
            problems.append(
                f"Scene {scene.index} says '{match.group(0)}'. Each scene is drawn on its own, "
                "so describe it fully instead of referring to other scenes."
            )

    target = options.duration_seconds
    if abs(plan.total_duration - target) > config.DURATION_TOLERANCE_SECONDS:
        problems.append(
            f"Scenes add up to {plan.total_duration:g} s; they must add up to {target} s "
            f"(±{config.DURATION_TOLERANCE_SECONDS} s)."
        )

    return GuardrailResult(problems)


# ── Script ─────────────────────────────────────────────────────────────────


def word_range(duration: float, advert: bool = False) -> tuple[int, int]:
    """How many words a narration line of ``duration`` seconds may have. An advert talks
    faster, with no calm pauses: word_range(3) == (5, 6), word_range(3, advert=True) == (6, 7).
    A quicker voice (config.VOICE_PACE, e.g. Kokoro) gets that many times more words."""
    pace = voice_pace(advert)
    low, high = ((config.ADVERT_MIN_WORDS_PER_SECOND, config.ADVERT_MAX_WORDS_PER_SECOND) if advert
                 else (config.MIN_WORDS_PER_SECOND, config.MAX_WORDS_PER_SECOND))
    return math.ceil(duration * low * pace), math.floor(duration * high * pace)


def voice_pace(advert: bool = False) -> float:
    """How much quicker than OpenAI's "marin" the chosen voice (TTS_PROVIDER) talks, in a story or an advert."""
    provider = config.get_settings().tts_provider
    if advert and provider in config.ADVERT_VOICE_PACE:
        return config.ADVERT_VOICE_PACE[provider]
    return config.VOICE_PACE.get(provider, 1.0)


def scene_times(plan: Plan) -> list[tuple[float, float]]:
    """(start, end) of every scene, in seconds from the start of the video."""
    times, start = [], 0.0
    for scene in plan.segments:
        end = round(start + scene.duration, 3)
        times.append((start, end))
        start = end
    return times


def check_script(script: Script, plan: Plan) -> GuardrailResult:
    """Check the narration: one line per scene, matching times, sensible pacing."""
    expected = [scene.index for scene in plan.segments]
    found = [line.scene_index for line in script.lines]
    if found != expected:
        return GuardrailResult([f"Write exactly one line per scene, for scenes {expected} in order (got {found})."])

    problems = []
    for line, scene, (start, end) in zip(script.lines, plan.segments, scene_times(plan)):
        if abs(line.start - start) > TIME_TOLERANCE_SECONDS or abs(line.end - end) > TIME_TOLERANCE_SECONDS:
            problems.append(f"Line {line.scene_index} must run {start:g}–{end:g} s (got {line.start:g}–{line.end:g} s).")
        low, high = word_range(scene.duration, plan.advert)
        words = len(line.text.split())
        if not low <= words <= high:
            problems.append(f"Line {line.scene_index} ({scene.duration:g} s) has {words} words; write {low}–{high}.")
    return GuardrailResult(problems)
