"""Check generated pictures and clips for unsafe content before they go into a video.

    safety = default_safety()
    flags = safety.check_image(Path("scene_1_v1.png"))   # [] if fine, else e.g. ["violence/graphic"]
    flags = safety.check_video(Path("scene_2_v1.mp4"))   # looks at 3 frames

Uses OpenAI's moderation endpoint (omni-moderation-latest), which is free. For
pictures it covers sexual content, violence, graphic violence and self-harm.
"""

import base64
import io
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import httpx
from moviepy import VideoFileClip
from PIL import Image

from core.openai_api import OpenAIAPI
from shared.config import get_settings

MODEL = "omni-moderation-latest"
FRAME_POSITIONS = (0.2, 0.5, 0.8)  # where in a clip to look, as a share of its length
CHECK_SIZE = 1024  # pictures are shrunk to this longest side before sending: plenty to judge, quick to upload


class UnsafeMedia(Exception):
    """A scene's picture was still flagged after one regeneration. The message names the scene."""


class SafetyChecker(Protocol):
    def check_image(self, path: Path) -> list[str]:
        """The flagged categories for a picture; empty if it is fine."""
        ...

    def check_video(self, path: Path) -> list[str]:
        """The flagged categories for a clip, judged from a few frames; empty if it is fine."""
        ...


class OpenAIModeration:
    def __init__(
        self,
        api_key: str,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.api = OpenAIAPI(api_key, client=client, sleep=sleep)
        self.checks = 0

    def check_image(self, path: Path) -> list[str]:
        with Image.open(path) as picture:
            return self._check(picture)

    def check_video(self, path: Path) -> list[str]:
        flags: set[str] = set()
        with VideoFileClip(str(path), audio=False) as clip:
            for share in FRAME_POSITIONS:
                frame = Image.fromarray(clip.get_frame(clip.duration * share))
                flags.update(self._check(frame))
        return sorted(flags)

    def _check(self, picture: Image.Image) -> list[str]:
        picture = picture.convert("RGB")
        picture.thumbnail((CHECK_SIZE, CHECK_SIZE))
        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=85)
        url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()
        reply = self.api.post("/moderations", {
            "model": MODEL,
            "input": [{"type": "image_url", "image_url": {"url": url}}],
        }).json()
        self.checks += 1
        result = reply["results"][0]
        if not result.get("flagged"):
            return []
        return sorted(name for name, hit in (result.get("categories") or {}).items() if hit)


def default_safety() -> OpenAIModeration:
    return OpenAIModeration(get_settings().require_openai_key())
