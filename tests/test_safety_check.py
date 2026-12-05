"""The safety check against fake OpenAI moderation replies: no network."""

import base64
import json
import shutil

import httpx
import pytest
from PIL import Image

from core.media.safety_check import OpenAIModeration
from core.render.placeholders import placeholder_video

SAFE = {"results": [{"flagged": False, "categories": {"violence": False, "sexual": False}}]}
GORY = {"results": [{"flagged": True, "categories": {"violence": True, "violence/graphic": True, "sexual": False}}]}


def moderation(*replies):
    sent, queue = [], list(replies)

    def server(request):
        sent.append(request)
        return httpx.Response(200, json=queue.pop(0))

    return OpenAIModeration("sk-test", client=httpx.Client(transport=httpx.MockTransport(server))), sent


@pytest.fixture
def picture(tmp_path):
    path = tmp_path / "scene_1_v1.png"
    Image.new("RGB", (1360, 768), "orange").save(path)
    return path


def test_a_safe_picture_has_no_flags_and_is_sent_small(picture):
    safety, sent = moderation(SAFE)
    assert safety.check_image(picture) == []

    body = json.loads(sent[0].content)
    assert sent[0].url == "https://api.openai.com/v1/moderations"
    assert body["model"] == "omni-moderation-latest"
    url = body["input"][0]["image_url"]["url"]
    assert body["input"][0]["type"] == "image_url" and url.startswith("data:image/jpeg;base64,")
    import io
    with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))) as sent_picture:
        assert max(sent_picture.size) == 1024  # shrunk before sending
    assert safety.checks == 1


def test_a_flagged_picture_lists_what_was_found(picture):
    safety, _ = moderation(GORY)
    assert safety.check_image(picture) == ["violence", "violence/graphic"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")
def test_a_clip_is_judged_from_three_frames(tmp_path):
    clip = tmp_path / "scene_2_v1.mp4"
    placeholder_video(clip, 2.0, (160, 90))
    safety, sent = moderation(SAFE, GORY, SAFE)
    assert safety.check_video(clip) == ["violence", "violence/graphic"]  # one bad frame is enough
    assert len(sent) == 3
