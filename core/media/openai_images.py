"""Scene images from OpenAI's GPT Image models.

    images = default_openai_images()
    images.generate("a red fox in snow", AspectRatio.PORTRAIT, Path("scene_1.png"))
    print(images.spent_usd)

Every image is paid for in US dollars (OpenAI bills by tokens). ``spent_usd``
adds up an estimate from the token counts OpenAI sends back with each image.
"""

import base64
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from core.media.providers import ProviderError
from core.openai_api import OpenAIAPI
from shared.config import IMAGE_OUTPUT_USD_PER_MILLION, IMAGE_TIMEOUT_SECONDS, TEXT_INPUT_USD_PER_MILLION, get_settings
from shared.schemas import AspectRatio

# Sizes every GPT Image model accepts. The renderer crops them to the exact
# frame (1024x1536 is 2:3, so a 9:16 frame loses a little at the sides).
SIZES = {
    AspectRatio.PORTRAIT: "1024x1536",
    AspectRatio.LANDSCAPE: "1536x1024",
    AspectRatio.SQUARE: "1024x1024",
}


class OpenAIImages:
    def __init__(
        self,
        api_key: str,
        model: str,
        quality: str = "medium",
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model
        self.quality = quality
        self.api = OpenAIAPI(api_key, timeout=IMAGE_TIMEOUT_SECONDS, client=client, sleep=sleep)
        self.images_made = 0
        self.spent_usd = 0.0

    def generate(self, prompt: str, aspect_ratio: AspectRatio, target: Path) -> None:
        reply = self.api.post("/images/generations", {
            "model": self.model,
            "prompt": prompt,
            "size": SIZES[aspect_ratio],
            "quality": self.quality,
            "n": 1,
            "output_format": "png",
        }).json()
        try:
            image = base64.b64decode(reply["data"][0]["b64_json"], validate=True)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise ProviderError(f"OpenAI sent back no image ({type(error).__name__})") from error
        target.write_bytes(image)
        self.images_made += 1
        self.spent_usd += estimate_usd(reply.get("usage") or {})

    def check_access(self) -> None:
        self.api.check_model(self.model)


def estimate_usd(usage: dict) -> float:
    """Dollar cost of one image from the ``usage`` block OpenAI returns."""
    return (
        usage.get("output_tokens", 0) * IMAGE_OUTPUT_USD_PER_MILLION
        + usage.get("input_tokens", 0) * TEXT_INPUT_USD_PER_MILLION
    ) / 1_000_000


def default_openai_images() -> OpenAIImages:
    settings = get_settings()
    return OpenAIImages(settings.require_openai_key(), settings.image_model, settings.image_quality)
