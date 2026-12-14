"""What the pipeline needs from an image model and a video model.

Real providers (OpenAI images, Kie.ai video) and the free fakes both follow
these shapes, so switching between them changes nothing else.
"""

from pathlib import Path
from typing import Protocol

from shared.schemas import AspectRatio


class VideoTaskFailed(Exception):
    """The provider says the task is over and produced no video.

    Raise this only for a definite failure. For anything uncertain (a timeout, a
    network error) raise something else, so the task is checked again later
    instead of being given up or bought twice.
    """


class VideoStillRunning(Exception):
    """The task was paid for and is still being made. Its ID is saved; check again later."""


class ProviderError(Exception):
    """The provider refused a request (bad key, no credits, rejected prompt...).

    The message is safe to show the user and says what to do.
    """


class MaybeBought(ProviderError):
    """A paid request got no clear answer (the connection was lost, or a server error), so the clip may
    exist already. Never send it again without asking the user: that could pay twice."""


class DailyLimitReached(ProviderError):
    """The picture service's free daily allowance is used up. Trying again today cannot help."""


class ImageProvider(Protocol):
    def generate(self, prompt: str, aspect_ratio: AspectRatio, target: Path) -> None:
        """Create one image and save it to ``target`` (.png)."""
        ...


def default_images(provider: str | None = None) -> ImageProvider:
    """The image provider named by ``provider``, or by IMAGE_PROVIDER in .env."""
    from shared.config import get_settings  # imported here: the providers import this module

    name = provider or get_settings().image_provider
    if name == "cloudflare":
        from core.media.cloudflare_images import default_cloudflare_images
        return default_cloudflare_images()
    from core.media.openai_images import default_openai_images
    return default_openai_images()


class VideoProvider(Protocol):
    credits_per_clip: float
    needs_keyframe: bool  # True if the model can only animate a still, never start from text

    def submit(self, prompt: str, keyframe: Path | None, seconds: int, aspect_ratio: AspectRatio) -> str:
        """Start a paid task and return its ID. ``keyframe`` is the first frame, if there is one."""
        ...

    def download(self, task_id: str, target: Path) -> None:
        """Wait for the task to finish and save its video to ``target`` (.mp4)."""
        ...
