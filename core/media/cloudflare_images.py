"""Scene images from FLUX on Cloudflare Workers AI (free daily allowance).

    images = CloudflareImages(account_id, api_token)
    images.generate("a red fox in snow", AspectRatio.LANDSCAPE, Path("scene_1.png"))

The free plan gives 10,000 "neurons" a day (reset 00:00 UTC); a 1360x768
FLUX.2 klein 4B image uses roughly 100-160, so about 60-100 images a day.
After that Cloudflare refuses until the next day (nothing is charged).

FLUX.2 models take a form with the size; FLUX.1 schnell takes JSON and has no
size setting. Either way, an image that comes back in another shape is
centre-cropped to the requested one, so the rest of the pipeline can rely on it.
"""

import base64
import io
import time
from collections.abc import Callable
from pathlib import Path

import httpx
from PIL import Image

from core.media.providers import ProviderError
from shared.config import IMAGE_TIMEOUT_SECONDS, RATE_LIMIT_BACKOFF_SECONDS, get_settings
from shared.schemas import AspectRatio

API = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{model}"
DEFAULT_MODEL = "@cf/black-forest-labs/flux-2-klein-4b"

# Multiples of 16 as close to each shape as possible, about one megapixel to keep each image cheap.
SIZES = {
    AspectRatio.PORTRAIT: (768, 1360),
    AspectRatio.LANDSCAPE: (1360, 768),
    AspectRatio.SQUARE: (1024, 1024),
}


class CloudflareImages:
    def __init__(
        self,
        account_id: str,
        api_token: str,
        model: str = DEFAULT_MODEL,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.url = API.format(account=account_id, model=model)
        self.model = model
        self.client = client or httpx.Client(timeout=IMAGE_TIMEOUT_SECONDS)
        self._headers = {"Authorization": f"Bearer {api_token}"}
        self._sleep = sleep
        self.images_made = 0
        self.spent_usd = 0.0  # free within the daily allowance
        self.last_raw_size: tuple[int, int] | None = None  # what the model actually returned

    def generate(self, prompt: str, aspect_ratio: AspectRatio, target: Path) -> None:
        width, height = SIZES[aspect_ratio]
        if "flux-1-schnell" in self.model:
            request = {"json": {"prompt": prompt[:2048]}}
        else:
            form = {"prompt": prompt, "width": str(width), "height": str(height)}
            request = {"files": {key: (None, value) for key, value in form.items()}}  # multipart form

        picture = Image.open(io.BytesIO(self._run(request)))
        self.last_raw_size = picture.size
        frame_width, frame_height = aspect_ratio.frame_size
        _crop_to(picture.convert("RGB"), frame_width / frame_height).save(target, "PNG")
        self.images_made += 1

    def _run(self, request: dict) -> bytes:
        for wait in (*RATE_LIMIT_BACKOFF_SECONDS, None):
            response = self.client.post(self.url, headers=self._headers, **request)
            if response.status_code == 200:
                return _image_bytes(response)
            if response.status_code in (429, 500, 502, 503) and not _daily_limit(response) and wait is not None:
                self._sleep(wait)
                continue
            raise ProviderError(f"Cloudflare image request failed ({response.status_code}): {_message(response)}")
        raise AssertionError("unreachable")


def _image_bytes(response: httpx.Response) -> bytes:
    if response.headers.get("content-type", "").startswith("image/"):
        return response.content
    try:
        reply = response.json()
        encoded = (reply.get("result") or reply)["image"]
        return base64.b64decode(encoded)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ProviderError(f"Cloudflare sent back no image ({type(error).__name__})") from error


def _crop_to(picture: Image.Image, ratio: float) -> Image.Image:
    """The largest centred part of ``picture`` with width/height == ``ratio``."""
    width, height = picture.size
    if abs(width / height - ratio) < 0.01:
        return picture
    if width / height > ratio:
        new_width = round(height * ratio)
        left = (width - new_width) // 2
        return picture.crop((left, 0, left + new_width, height))
    new_height = round(width / ratio)
    top = (height - new_height) // 2
    return picture.crop((0, top, width, top + new_height))


def _errors(response: httpx.Response) -> list[dict]:
    try:
        return response.json().get("errors") or []
    except (ValueError, AttributeError):
        return []


def _daily_limit(response: httpx.Response) -> bool:
    return any("neuron" in str(error.get("message", "")).lower() for error in _errors(response))


def _message(response: httpx.Response) -> str:
    messages = [str(error.get("message")) for error in _errors(response) if error.get("message")]
    return "; ".join(messages) or response.text[:300] or "no details"


def default_cloudflare_images() -> CloudflareImages:
    settings = get_settings()
    return CloudflareImages(
        settings.require("cloudflare_account_id", "CLOUDFLARE_ACCOUNT_ID"),
        settings.require("cloudflare_api_token", "CLOUDFLARE_API_TOKEN"),
        settings.cloudflare_image_model,
    )
