"""OpenAI images against fake OpenAI replies: no network, no cost."""

import base64
import json

import httpx
import pytest

from core.media.openai_images import OpenAIImages, estimate_usd
from core.media.providers import ProviderError
from shared.schemas import AspectRatio

PNG = b"\x89PNG\r\n\x1a\nfake image bytes"
OK = {
    "data": [{"b64_json": base64.b64encode(PNG).decode()}],
    "usage": {"input_tokens": 100, "output_tokens": 1000},
}


def images(*replies) -> tuple[OpenAIImages, list[httpx.Request], list[float]]:
    """An OpenAIImages whose server answers with ``replies`` in turn: (status, json body)."""
    sent, waits, queue = [], [], list(replies)

    def server(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        status, body = queue.pop(0)
        return httpx.Response(status, json=body)

    client = httpx.Client(transport=httpx.MockTransport(server))
    return OpenAIImages("sk-test-key", "gpt-image-2.6-flare", "low", client=client, sleep=waits.append), sent, waits


def test_generates_a_portrait_png_and_adds_up_the_cost(tmp_path):
    provider, sent, _ = images((200, OK))
    provider.generate("a red fox", AspectRatio.PORTRAIT, tmp_path / "a.png")

    assert (tmp_path / "a.png").read_bytes() == PNG
    body = json.loads(sent[0].content)
    assert body == {"model": "gpt-image-2.6-flare", "prompt": "a red fox", "size": "1024x1536",
                    "quality": "low", "n": 1, "output_format": "png"}
    assert sent[0].headers["Authorization"] == "Bearer sk-test-key"
    assert sent[0].url == "https://api.openai.com/v1/images/generations"
    assert provider.images_made == 1
    assert provider.spent_usd == pytest.approx(1000 * 30 / 1e6 + 100 * 5 / 1e6)


def test_rate_limit_is_retried(tmp_path):
    provider, sent, waits = images((429, {"error": {"code": "rate_limit_exceeded"}}), (200, OK))
    provider.generate("a fox", AspectRatio.SQUARE, tmp_path / "a.png")
    assert len(sent) == 2 and waits == [5]


def test_no_quota_left_is_not_retried(tmp_path):
    provider, sent, _ = images((429, {"error": {"code": "insufficient_quota", "message": "You exceeded your quota."}}))
    with pytest.raises(ProviderError, match="exceeded your quota"):
        provider.generate("a fox", AspectRatio.SQUARE, tmp_path / "a.png")
    assert len(sent) == 1


def test_rejected_prompt_stops_with_openais_reason(tmp_path):
    provider, sent, _ = images((400, {"error": {"code": "moderation_blocked", "message": "Blocked by safety system."}}))
    with pytest.raises(ProviderError, match="Blocked by safety system") as error:
        provider.generate("a fox", AspectRatio.SQUARE, tmp_path / "a.png")
    assert "sk-test-key" not in str(error.value)
    assert len(sent) == 1 and not (tmp_path / "a.png").exists()


def test_reply_without_an_image_is_an_error(tmp_path):
    provider, _, _ = images((200, {"data": []}))
    with pytest.raises(ProviderError, match="no image"):
        provider.generate("a fox", AspectRatio.SQUARE, tmp_path / "a.png")


def test_check_access_is_a_free_model_lookup():
    provider, sent, _ = images((200, {"id": "gpt-image-2.6-flare"}))
    provider.check_access()
    assert sent[0].method == "GET" and sent[0].url.path == "/v1/models/gpt-image-2.6-flare"

    provider, _, _ = images((401, {"error": {"message": "Incorrect API key provided"}}))
    with pytest.raises(ProviderError, match="Incorrect API key"):
        provider.check_access()


def test_estimate_without_usage_is_zero():
    assert estimate_usd({}) == 0
