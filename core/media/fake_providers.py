"""Free stand-ins for every AI call, for running the whole pipeline at no cost."""

import math
import threading
import uuid
from pathlib import Path

import numpy as np

from core.planning.adjuster import AdjustDraft
from core.planning.guardrails import InputVerdict, word_range
from core.planning.prompt_planner import PlanDraft
from core.planning.script_writer import NewLine, SceneChange, ScriptDraft
from core.render.placeholders import VOICE_RATE, placeholder_image, placeholder_video
from shared.config import (ADVERT_IMAGE_SCENE_MAX_SECONDS, ADVERT_IMAGE_SCENE_MIN_SECONDS, CREDITS_PER_VIDEO,
                           DURATION_TOLERANCE_SECONDS, IMAGE_SCENE_MAX_SECONDS, IMAGE_SCENE_MIN_SECONDS,
                           VIDEO_SCENE_SECONDS)
from shared.schemas import MUSIC_STYLES, AspectRatio


class FakeImages:
    def __init__(self):
        self.calls = 0
        self._lock = threading.Lock()  # the pipeline draws several pictures at once

    def generate(self, prompt: str, aspect_ratio: AspectRatio, target: Path) -> None:
        with self._lock:
            self.calls += 1
            seed = self.calls
        width, height = aspect_ratio.frame_size
        placeholder_image(target, target.stem.replace("_", " ").replace(" partial", ""), (width, height), seed=seed)


class FakeVideos:
    # Charged like a real clip, so the credit limit behaves the same in a fake run.
    credits_per_clip = CREDITS_PER_VIDEO
    needs_keyframe = False

    def __init__(self):
        self.submitted: list[str] = []

    def submit(self, prompt: str, keyframe: Path | None, seconds: int, aspect_ratio: AspectRatio) -> str:
        width, height = aspect_ratio.frame_size
        # The ID carries what is needed to "download" it, even after a restart.
        task_id = f"fake-{seconds}-{width * 2 // 3}x{height * 2 // 3}-{uuid.uuid4().hex[:8]}"
        self.submitted.append(task_id)
        return task_id

    def download(self, task_id: str, target: Path) -> None:
        _, seconds, size, _ = task_id.split("-")
        width, height = (int(n) for n in size.split("x"))
        placeholder_video(target, int(seconds) + 0.04, (width, height))


class FakePlanner:
    """An ``LLM`` that returns a fixed but valid plan and script for any length."""

    def __init__(self, duration_seconds: int, video_scenes: int = 1, advert: bool = False):
        self.advert = advert
        videos = min(video_scenes, max(1, duration_seconds // VIDEO_SCENE_SECONDS))
        rest = duration_seconds - videos * VIDEO_SCENE_SECONDS  # seconds left for still pictures
        # Share those seconds between pictures of about 4 seconds, e.g. 10 s -> 4, 3 and 3 s.
        shortest = ADVERT_IMAGE_SCENE_MIN_SECONDS if advert else IMAGE_SCENE_MIN_SECONDS
        longest = ADVERT_IMAGE_SCENE_MAX_SECONDS if advert else IMAGE_SCENE_MAX_SECONDS
        lengths = []
        if rest > 0:
            stills = math.ceil(rest / 4)
            for i in range(stills):
                extra = 1 if i < rest % stills else 0
                lengths.append(rest // stills + extra)
        if advert:  # pictures of at least 3 s: 5 s -> 3 and 3 s, 1 s over, which the plan rules allow
            lengths = [max(n, shortest) for n in lengths]
        too_long = sum(lengths) - rest > DURATION_TOLERANCE_SECONDS
        if rest < 0 or too_long or not all(shortest <= n <= longest for n in lengths):
            raise ValueError(f"No valid fake layout for {duration_seconds} s with {video_scenes} video scene(s)")
        scenes = [("image", float(n)) for n in lengths]
        for n in range(videos):
            scenes.insert(min(len(scenes), 2 * n + 1), ("video", float(VIDEO_SCENE_SECONDS)))
        self.scenes = scenes

    def generate(self, system, user, schema):
        if schema is InputVerdict:
            return InputVerdict(is_safe=True, is_injection=False, is_video_request=True, reason="fake check")
        if schema is PlanDraft:
            return PlanDraft.model_validate({
                "style_bible": {"look": "placeholder", "characters": "", "world": ""},
                "music": "pop" if self.advert else "calm",
                "scenes": [
                    {"type": kind, "duration": length, "prompt": f"Placeholder scene {i}"}
                    for i, (kind, length) in enumerate(self.scenes, start=1)
                ],
            })
        if schema is ScriptDraft:
            lines = []
            for i, (_, length) in enumerate(self.scenes, start=1):
                low, high = word_range(length, self.advert)
                words = ["Placeholder", "narration", "for", "scene", str(i)] + ["and", "more"] * 20
                lines.append({"scene_index": i, "text": " ".join(words[: (low + high) // 2])})
            return ScriptDraft.model_validate({"lines": lines})
        if schema is SceneChange:  # pretend only the look changes
            return SceneChange(changes_action=False, new_description="", new_line="")
        if schema is NewLine:  # a narration note: placeholder words, within the word limit
            low, high = (int(n) for n in user.split("must have ")[-1].split(" words")[0].split("–"))
            words = ["Fresh", "words", "for", "this", "scene"] + ["and", "more"] * 20
            return NewLine(text=" ".join(words[: (low + high) // 2]))
        if schema is AdjustDraft:
            return _fake_adjust(user.split("Request:")[-1].lower())
        raise NotImplementedError(f"FakePlanner cannot answer {schema.__name__}")


def _fake_adjust(request: str) -> AdjustDraft:
    """A few keywords, enough to try Adjust for free."""
    changes = dict.fromkeys(AdjustDraft.model_fields)
    if "bigger" in request:
        changes["font_size"] = 64
    if "smaller" in request:
        changes["font_size"] = 36
    if "top" in request:
        changes["subtitle_position"] = "top"
    if "fast" in request:
        changes["fast_paced"] = True
    if "zoom in" in request:
        changes["motion"] = "zoom_in"
    for style in MUSIC_STYLES[1:]:  # "hip hop music", "calm music"...
        if style.replace("_", " ") in request.replace("-", " "):
            changes["music_style"] = style
    return AdjustDraft(**changes)


class FakeVoice:
    """A hum about as long as the words would take to say."""

    def speak(self, text: str, voice: str, style: str | None = None) -> tuple[bytes, int]:
        seconds = len(text.split()) / 3.6
        t = np.arange(round(seconds * VOICE_RATE)) / VOICE_RATE
        return (np.sin(2 * np.pi * 220 * t) * 6000).astype(np.int16).tobytes(), VOICE_RATE
