"""Turn a video request into a storyboard (a ``Plan`` with a style bible).

    plan = plan_storyboard("a space adventure", JobOptions(), llm)

The user's text is always checked first, and the AI's plan is checked by the
plan guardrail, with up to MAX_GUARDRAIL_RETRIES attempts. Mistakes that code
can put right on its own (too many VIDEO scenes, lengths that do not add up)
are fixed by ``fix_plan`` first, so the AI is only asked again for the rest.
If the AI keeps breaking the rules, ``GuardrailFailed`` is raised.
"""

import math
from typing import Literal

from pydantic import BaseModel, ValidationError

from core.llm import LLM, LLMBadOutput, load_prompt
from core.planning.guardrails import (GuardrailFailed, InputRejected, check_input, check_plan, image_seconds,
                                     retry_note, video_scene_range)
from shared import config
from shared.events import EventLog
from shared.schemas import JobOptions, Plan, SceneType, Segment, StyleBible


# What the AI fills in. Scenes have no numbers: code numbers them.
class StyleBibleDraft(BaseModel):
    look: str
    characters: str
    world: str


class SceneDraft(BaseModel):
    type: SceneType
    duration: float
    prompt: str


class PlanDraft(BaseModel):
    style_bible: StyleBibleDraft
    scenes: list[SceneDraft]
    # The background music that suits the product and mood (core/render/music.py). The user can change it.
    music: Literal["pop", "house", "hip_hop", "tropical", "uplifting", "calm"] = "pop"


def plan_storyboard(
    prompt: str,
    options: JobOptions,
    llm: LLM,
    *,
    feedback: str | None = None,
    previous_plan: Plan | None = None,
    log: EventLog | None = None,
) -> Plan:
    """Plan a new storyboard, or revise one.

    * New plan:  pass only ``prompt``.
    * Edit:      also pass ``previous_plan`` and ``feedback`` ("change scene 3 to...").
    * Redo:      also pass ``feedback`` but no ``previous_plan`` ("start over, underwater").
    """
    _check_user_text(prompt, "prompt", llm, log)
    if feedback:
        _check_user_text(feedback, "feedback", llm, log)

    advert = options.video_type == "advert"
    system = load_prompt("advert_planner" if advert else "planner")
    request = _request_message(prompt, options, feedback, previous_plan)
    problems: list[str] = []

    for attempt in range(1, config.MAX_GUARDRAIL_RETRIES + 1):
        message = request + retry_note(problems)
        fixes: list[str] = []
        try:
            plan = _to_plan(llm.generate(system, message, PlanDraft), advert)
            fixes = fix_plan(plan, options)
            problems = check_plan(plan, options, revising=bool(feedback)).problems
        except (LLMBadOutput, ValidationError) as error:
            problems = [f"Your answer was not a valid plan: {error}"]

        if log:
            log.log("guardrail", check="plan", attempt=attempt, ok=not problems, problems=problems, fixed=fixes)
        if not problems:
            return plan

    raise GuardrailFailed("Planning", problems)


def fix_plan(plan: Plan, options: JobOptions) -> list[str]:
    """Put right the plan mistakes that need no AI, and return a note for each fix.

    * More VIDEO scenes than allowed: the first ones stay VIDEO, the rest become
      IMAGE scenes (still pictures). VIDEO clips cost money, so this matters most.
    * A VIDEO scene that is not VIDEO_SCENE_SECONDS long gets that length.
    * Scene lengths that do not add up to the length asked for: the IMAGE scenes
      share the seconds left over, e.g. 10 s -> 4, 3 and 3 s.

    Anything it cannot fix (no VIDEO scene at all, too few or too many IMAGE
    scenes for the seconds left) is left for check_plan to report to the AI.
    """
    notes = []
    _, most_videos = video_scene_range(options)

    videos_kept = 0
    for scene in plan.segments:
        if scene.type != SceneType.VIDEO:
            continue
        if videos_kept == most_videos:
            scene.type = SceneType.IMAGE
            notes.append(f"Scene {scene.index} is now a still picture: only {most_videos} video clip(s) allowed.")
            continue
        videos_kept += 1
        if scene.duration != config.VIDEO_SCENE_SECONDS:
            notes.append(f"Scene {scene.index} is now {config.VIDEO_SCENE_SECONDS} s long, like every video clip.")
            scene.duration = float(config.VIDEO_SCENE_SECONDS)

    images = [scene for scene in plan.segments if scene.type == SceneType.IMAGE]
    target = options.duration_seconds
    shortest, longest = image_seconds(options)
    lengths_ok = all(shortest <= s.duration <= longest for s in images)
    total_ok = abs(plan.total_duration - target) <= config.DURATION_TOLERANCE_SECONDS
    if images and not (lengths_ok and total_ok):
        seconds_left = target - videos_kept * config.VIDEO_SCENE_SECONDS
        lengths = share_seconds(seconds_left, len(images))
        if all(shortest <= n <= longest for n in lengths):
            for scene, length in zip(images, lengths):
                scene.duration = float(length)
            notes.append(f"The still pictures now share {seconds_left} s, so the video lasts {target} s.")
    return notes


def share_seconds(seconds: int, parts: int) -> list[int]:
    """Split whole seconds as evenly as possible: share_seconds(10, 3) == [4, 3, 3]."""
    each, extra = divmod(seconds, parts)
    return [each + 1 if n < extra else each for n in range(parts)]


def _check_user_text(text: str, kind: str, llm: LLM, log: EventLog | None) -> None:
    result = check_input(text, llm, kind=kind)
    if log:
        log.log("guardrail", check=f"input_{kind}", ok=result.ok, problems=result.problems)
    if not result.ok:
        raise InputRejected(result.problems)


def _to_plan(draft: PlanDraft, advert: bool = False) -> Plan:
    return Plan(
        style_bible=StyleBible(**draft.style_bible.model_dump()),
        segments=[
            Segment(index=number, type=scene.type, duration=scene.duration, prompt=scene.prompt)
            for number, scene in enumerate(draft.scenes, start=1)
        ],
        advert=advert,
        music_style=draft.music,
    )


def _request_message(prompt: str, options: JobOptions, feedback: str | None, previous_plan: Plan | None) -> str:
    target = options.duration_seconds
    tolerance = config.DURATION_TOLERANCE_SECONDS
    _, most_videos = video_scene_range(options)
    shortest, longest = image_seconds(options)
    if most_videos == 0:
        video_rule = "- Use NO VIDEO scenes: this video is made of IMAGE scenes only."
    elif feedback:  # the user may ask for fewer clips, or none, but never more
        video_rule = (f"- Use at most {most_videos} VIDEO scene(s): each one is a paid clip. Keep the same number "
                      "unless the user asks for fewer or none; then turn those scenes into IMAGE scenes. "
                      f"Every VIDEO scene lasts exactly {config.VIDEO_SCENE_SECONDS} seconds.")
    else:  # the user chose how many clips: exactly that many
        video_rule = (f"- Use exactly {most_videos} VIDEO scene(s), no more and no fewer: the user chose "
                      f"{most_videos} paid clip(s). Every VIDEO scene lasts exactly {config.VIDEO_SCENE_SECONDS} seconds.")
    parts = [
        f'Video request: "{prompt}"',
        "",
        f"Target length: {target} seconds (scene durations must add up to {target - tolerance}–{target + tolerance} s).",
        f"Style preset: {options.style_preset}",
        f"Aspect ratio: {options.aspect_ratio.value}",
        "",
        "Rules:",
        video_rule,
        f"- Every IMAGE scene lasts {shortest}–{longest} seconds. IMAGE scenes fill the rest of the time.",
        f"- Add up the durations before you answer. {_example_layout(target, most_videos, shortest)}",
        "- Every scene prompt must stand on its own. Never write 'as before', 'continuing' "
        "or refer to other scenes.",
    ]
    if previous_plan and feedback:
        parts += [
            "",
            "Current plan:",
            previous_plan.model_dump_json(indent=2),
            "",
            f'Revise this plan as the user asks: "{feedback}"',
            "Keep everything the user did not ask to change.",
        ]
    elif feedback:
        parts += ["", f'The user rejected an earlier plan and said: "{feedback}"', "Start over, taking this into account."]
    return "\n".join(parts)


def _example_layout(target: int, videos: int, shortest_image: int = config.IMAGE_SCENE_MIN_SECONDS) -> str:
    """A worked example, e.g. for 15 s with 1 clip:
    "For example: 1 VIDEO scene(s) (5 s) + IMAGE scenes of 4 + 3 + 3 s = 15 s."
    ``videos`` always fits in ``target`` (video_scene_range makes sure of it). In an advert,
    pictures are at least 3 s: 5 s left gives 3 + 3 s, 1 s over, which the rules allow."""
    seconds_left = target - videos * config.VIDEO_SCENE_SECONDS
    parts = []
    total = videos * config.VIDEO_SCENE_SECONDS
    if videos:
        parts.append(f"{videos} VIDEO scene(s) ({total} s)")
    if seconds_left >= config.IMAGE_SCENE_MIN_SECONDS:
        # Pictures of about 4 s, none shorter than allowed.
        images = [max(n, shortest_image) for n in share_seconds(seconds_left, math.ceil(seconds_left / 4))]
        parts.append(f"IMAGE scenes of {' + '.join(str(n) for n in images)} s")
        total += sum(images)
    return f"For example: {' + '.join(parts)} = {total} s."
