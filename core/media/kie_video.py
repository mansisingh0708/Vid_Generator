"""Video clips from Seedance 1.0 Pro Fast on Kie.ai (image to video).

    videos = default_videos()
    task_id = videos.submit(prompt, keyframe, 5, AspectRatio.PORTRAIT)  # paid: 16 credits
    videos.download(task_id, Path("scene_2.mp4"))                        # free: waits, then saves

Seedance animates a still, so every clip needs a keyframe, and the clip takes
the keyframe's shape (the model has no aspect-ratio setting). The keyframe is
first uploaded to Kie.ai's file store, which is free and keeps it 24 hours.

Kie.ai answers HTTP 200 even for errors; the real status is the ``code`` in
the reply. Submitting is retried only on 429 (too many requests), because after
any other error or a lost connection the task might exist, and sending it again
could pay twice.

More than one Kie.ai account: put KIE_API_KEY_2, KIE_API_KEY_3... in .env.
When a key is refused (401) or its account is out of credits (402), nothing was
made or paid for, so the clip is sent with the next key. A task belongs to the
account that made it, so its ID remembers the key: "task_123@KIE_API_KEY_2".
"""

import io
import json
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import httpx
from PIL import Image

from core.media.providers import MaybeBought, ProviderError, VideoStillRunning, VideoTaskFailed
from shared.config import (
    CREDITS_PER_VIDEO,
    RATE_LIMIT_BACKOFF_SECONDS,
    VIDEO_POLL_INTERVAL_SECONDS,
    VIDEO_TIMEOUT_SECONDS,
    get_settings,
)
from shared.schemas import AspectRatio

API = "https://api.kie.ai/api/v1"
UPLOAD_URL = "https://kieai.redpandaai.co/api/file-stream-upload"
UPLOAD_FOLDER = "cinemorph/keyframes"
UPLOAD_LIMIT_BYTES = 10 * 1024 * 1024  # Seedance accepts keyframes up to 10 MB
MODEL = "bytedance/v1-pro-fast-image-to-video"
RESOLUTION = "720p"  # 16 credits for 5 s; 1080p costs more
DURATIONS = (5, 10)
STILL_WORKING = {"waiting", "queuing", "generating"}

MEANINGS = {
    401: "the API key was refused; check it in .env",
    402: "not enough Kie.ai credits",
    404: "not found",
    422: "the request was rejected",
    429: "too many requests",
    455: "Kie.ai is under maintenance; try again later",
    500: "Kie.ai server error",
    501: "generation failed",
    505: "this feature is turned off",
}

LOST_SUBMIT = (
    "Lost the connection while submitting a video clip. The clip may or may not have been created. "
    "Check https://kie.ai/logs before resuming, or it may be paid for twice."
)


class KeyCannotPay(ProviderError):
    """Kie.ai refused the key (401) or the account has too few credits (402). Nothing was paid."""


class KieVideos:
    credits_per_clip = CREDITS_PER_VIDEO
    needs_keyframe = True

    def __init__(
        self,
        api_key: str,
        *,
        backup_keys: tuple[tuple[str, str], ...] = (),  # (name, key), e.g. ("KIE_API_KEY_2", "...")
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        timeout: float = VIDEO_TIMEOUT_SECONDS,
        poll_every: float = VIDEO_POLL_INTERVAL_SECONDS,
    ):
        self.client = client or httpx.Client(timeout=60)
        self.keys = [("KIE_API_KEY", api_key), *backup_keys]  # tried in this order
        self._sleep = sleep
        self._clock = clock
        self.timeout = timeout
        self.poll_every = poll_every
        self.credits_used: list[float] = []  # what Kie.ai says each finished clip cost

    def credits_left(self) -> float:
        """All accounts' balances added up. Free; also a quick check that every key works."""
        return sum(self.balance(name) for name, _ in self.keys)

    def balance(self, key_name: str = "KIE_API_KEY") -> float:
        """One account's balance."""
        return float(self._call("GET", f"{API}/chat/credit", key=key_name))

    def submit(self, prompt: str, keyframe: Path | None, seconds: int, aspect_ratio: AspectRatio) -> str:
        if keyframe is None:
            raise ValueError("Seedance image-to-video needs a keyframe")
        if seconds not in DURATIONS:
            raise ValueError(f"Seedance clips are {' or '.join(map(str, DURATIONS))} s, not {seconds} s")
        return self.create_task(lambda key_name: {
            "model": MODEL,
            "input": {"prompt": prompt, "image_url": self.upload(keyframe, key_name),  # upload: free
                      "resolution": RESOLUTION, "duration": str(seconds)},
        })

    def create_task(self, body_for: Callable[[str], dict]) -> str:
        """Start a paid Kie.ai task with the first key that can pay, and return its ID.
        ``body_for(key_name)`` gives the request (it may upload a file with that key first).
        Also used for the voice (core/media/kie_tts.py)."""
        problems = []
        for name, _ in self.keys:
            try:
                data = self._call("POST", f"{API}/jobs/createTask", paid=True, key=name, json=body_for(name))
            except KeyCannotPay as error:
                problems.append(str(error))  # nothing was made, so the next key is safe to try
                continue
            try:
                task_id = data["taskId"]
            except (KeyError, TypeError):
                raise MaybeBought(f"Kie.ai accepted the task but sent no task ID. {LOST_SUBMIT}") from None
            # The main key keeps plain IDs, so clips bought before backup keys existed still work.
            return task_id if name == "KIE_API_KEY" else f"{task_id}@{name}"
        if len(problems) == 1:
            raise KeyCannotPay(problems[0])
        raise KeyCannotPay(f"None of your {len(problems)} Kie.ai keys could pay for this: " + " | ".join(problems))

    def upload(self, image: Path, key_name: str = "KIE_API_KEY") -> str:
        """Put a keyframe on Kie.ai's file store and return its URL."""
        content, suffix, mime = _upload_ready(image)
        data = self._call(
            "POST",
            UPLOAD_URL,
            key=key_name,
            files={"file": (f"keyframe{suffix}", content, mime)},
            # A unique name: the store overwrites files that share one.
            data={"uploadPath": UPLOAD_FOLDER, "fileName": f"{uuid.uuid4().hex}{suffix}"},
        )
        try:
            return data["downloadUrl"]
        except (KeyError, TypeError):
            raise ProviderError("Kie.ai's file upload sent back no URL") from None

    def download(self, task_id: str, target: Path) -> None:
        info = self.wait_for(task_id)
        if info.get("creditsConsumed") is not None:
            self.credits_used.append(float(info["creditsConsumed"]))
        self._save(first_result_url(info), target)

    def wait_for(self, task_id: str, timeout: float | None = None, poll_every: float | None = None) -> dict:
        """Wait until the task is done and return its details. VideoTaskFailed if Kie.ai says it failed."""
        # "task_123@KIE_API_KEY_2" was made on that account; a plain ID on the main one.
        task_id, _, key_name = task_id.partition("@")
        key_name = key_name or "KIE_API_KEY"
        timeout = self.timeout if timeout is None else timeout
        deadline = self._clock() + timeout
        while True:
            info = self._call("GET", f"{API}/jobs/recordInfo", key=key_name, params={"taskId": task_id}) or {}
            state = info.get("state")
            if state == "success":
                return info
            if state == "fail":
                reason = info.get("failMsg") or "no reason given"
                raise VideoTaskFailed(f"{reason} (Kie.ai code {info.get('failCode') or '?'})")
            if state not in STILL_WORKING and state is not None:
                raise ProviderError(f"Kie.ai reported an unknown task state {state!r} for {task_id}")
            if self._clock() >= deadline:
                raise VideoStillRunning(f"Task {task_id} is still being made after {timeout / 60:g} minutes.")
            self._sleep(self.poll_every if poll_every is None else poll_every)

    def _save(self, url: str, target: Path) -> None:
        # No API key here: the file is on Kie.ai's download host and needs none.
        with self.client.stream("GET", url, timeout=300, follow_redirects=True) as response:
            if response.status_code != 200:
                raise ProviderError(f"Could not download the finished clip ({response.status_code})")
            with target.open("wb") as file:
                for chunk in response.iter_bytes():
                    file.write(chunk)
        if target.stat().st_size == 0:
            raise ProviderError("The finished clip downloaded empty")

    def _call(self, method: str, url: str, *, key: str = "KIE_API_KEY", paid: bool = False, **request) -> object:
        """Send a request with the key called ``key``, retry where it is safe, and return the reply's ``data``."""
        keys = dict(self.keys)
        if key not in keys:
            raise ProviderError(f"This clip was made with {key}, which is no longer in .env. Add it back.")
        headers = {"Authorization": f"Bearer {keys[key]}"}
        for wait in (*RATE_LIMIT_BACKOFF_SECONDS, None):
            try:
                response = self.client.request(method, url, headers=headers, **request)
            except httpx.TransportError as error:
                if paid:
                    raise MaybeBought(LOST_SUBMIT) from error
                if wait is None:
                    raise
                self._sleep(wait)
                continue

            try:
                reply = response.json()
            except ValueError:
                reply = {}
            if not isinstance(reply, dict):
                reply = {}
            try:
                code = int(reply.get("code", response.status_code))
            except (TypeError, ValueError):
                code = response.status_code
            if code == 200:
                return reply.get("data")
            # 429 means Kie.ai refused it, so it is safe to send again; other errors only if nothing is paid.
            retry = code == 429 or (not paid and code >= 500 and code != 505)
            if retry and wait is not None:
                self._sleep(wait)
                continue
            meaning = MEANINGS.get(code, "unexpected error")
            details = reply.get("msg") or response.text[:200]
            error = ProviderError
            if code in (401, 402):
                error = KeyCannotPay
            elif paid and code >= 500 and code != 505:  # 505: the feature is off, so nothing was made
                error = MaybeBought
            raise error(f"Kie.ai error {code} with {key}: {meaning} ({details})")
        raise AssertionError("unreachable")


def first_result_url(info: dict) -> str:
    result = info.get("resultJson")
    try:
        urls = (json.loads(result) if isinstance(result, str) else result or {}).get("resultUrls") or []
    except (ValueError, AttributeError):
        urls = []
    if not urls:
        raise ProviderError(f"Kie.ai says clip {info.get('taskId')} is done but gave no file link")
    return urls[0]


def _upload_ready(image: Path) -> tuple[bytes, str, str]:
    """The keyframe's bytes, suffix and type, re-saved as JPEG if it is over the size limit."""
    content = image.read_bytes()
    suffix = image.suffix.lower()
    types = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
    if suffix in types and len(content) <= UPLOAD_LIMIT_BYTES:
        return content, suffix, types[suffix]
    buffer = io.BytesIO()
    with Image.open(image) as picture:
        picture.convert("RGB").save(buffer, "JPEG", quality=90)
    return buffer.getvalue(), ".jpg", "image/jpeg"


def default_videos() -> KieVideos:
    settings = get_settings()
    return KieVideos(settings.require_kie_key(), backup_keys=settings.kie_backup_keys)
