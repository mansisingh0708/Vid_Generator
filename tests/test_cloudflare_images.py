"""Cloudflare FLUX images against fake Cloudflare replies: no network, no allowance used."""

import base64
import io

import httpx
import pytest
from PIL import Image

from core.media.cloudflare_images import CloudflareImages
from core.media.providers import ProviderError
from shared.schemas import AspectRatio


def png(size) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, "orange").save(buffer, "PNG")
    return buffer.getvalue()


def ok(size) -> tuple[int, dict]:
    return 200, {"result": {"image": base64.b64encode(png(size)).decode()}, "success": True, "errors": []}


USED_UP = {"success": False, "errors": [{"code": 4006, "message": "you have used up your daily free allocation of 10,000 neurons"}]}


def images(*replies, model="@cf/black-forest-labs/flux-2-klein-9b"):
    sent, waits, queue = [], [], list(replies)

    def server(request):
        request.read()
        sent.append(request)
        status, body = queue.pop(0)
        return httpx.Response(status, json=body)

    client = httpx.Client(transport=httpx.MockTransport(server))
    return CloudflareImages("acct123", "cf-token", model, client=client, sleep=waits.append), sent, waits


def test_flux_2_gets_a_form_with_a_16_9_size(tmp_path):
    provider, sent, _ = images(ok((1360, 768)))
    provider.generate("a red fox", AspectRatio.LANDSCAPE, tmp_path / "a.png")

    request = sent[0]
    assert str(request.url) == "https://api.cloudflare.com/client/v4/accounts/acct123/ai/run/@cf/black-forest-labs/flux-2-klein-9b"
    assert request.headers["Authorization"] == "Bearer cf-token"
    assert request.headers["content-type"].startswith("multipart/form-data")
    for field, value in (("prompt", b"a red fox"), ("width", b"1360"), ("height", b"768")):
        assert f'name="{field}"'.encode() in request.content and value in request.content
    assert Image.open(tmp_path / "a.png").size == (1360, 768)  # within 1% of 16:9: kept as is
    assert provider.images_made == 1 and provider.spent_usd == 0


def test_a_square_reply_is_cropped_to_the_asked_shape(tmp_path):
    provider, _, _ = images(ok((1024, 1024)), model="@cf/black-forest-labs/flux-1-schnell")
    provider.generate("a red fox", AspectRatio.LANDSCAPE, tmp_path / "a.png")
    assert provider.last_raw_size == (1024, 1024)
    width, height = Image.open(tmp_path / "a.png").size
    assert (width, height) == (1024, 576)


def test_flux_1_schnell_gets_json_without_a_size(tmp_path):
    provider, sent, _ = images(ok((1024, 1024)), model="@cf/black-forest-labs/flux-1-schnell")
    provider.generate("a fox", AspectRatio.SQUARE, tmp_path / "a.png")
    assert sent[0].headers["content-type"] == "application/json"
    assert sent[0].content == b'{"prompt":"a fox"}'


def test_busy_is_retried_but_the_daily_limit_is_not(tmp_path):
    provider, sent, waits = images((429, {"success": False, "errors": [{"message": "Too many requests"}]}), ok((1360, 768)))
    provider.generate("a fox", AspectRatio.LANDSCAPE, tmp_path / "a.png")
    assert len(sent) == 2 and waits == [5]

    provider, sent, _ = images((429, USED_UP), model="@cf/black-forest-labs/flux-2-klein-4b")
    with pytest.raises(ProviderError, match="10,000 neurons") as error:
        provider.generate("a fox", AspectRatio.LANDSCAPE, tmp_path / "b.png")
    assert len(sent) == 1 and "cf-token" not in str(error.value)
    assert "starts again at 00:00 UTC" in str(error.value)


def test_when_the_9b_allowance_runs_out_the_cheaper_4b_makes_the_picture(tmp_path):
    provider, sent, waits = images((429, USED_UP), ok((1360, 768)))
    provider.generate("a fox", AspectRatio.LANDSCAPE, tmp_path / "a.png")
    assert [str(r.url).rsplit("/", 1)[1] for r in sent] == ["flux-2-klein-9b", "flux-2-klein-4b"]
    assert b"a fox" in sent[1].content and b"1360" in sent[1].content and waits == []  # the same form, sent at once
    assert Image.open(tmp_path / "a.png").size == (1360, 768) and provider.images_made == 1

    provider, sent, _ = images((429, USED_UP), (429, USED_UP))  # nothing left even for the 4B
    with pytest.raises(ProviderError, match="starts again at 00:00 UTC"):
        provider.generate("a fox", AspectRatio.LANDSCAPE, tmp_path / "b.png")
    assert len(sent) == 2


def test_reply_without_an_image_is_an_error(tmp_path):
    provider, _, _ = images((200, {"result": {}, "success": True}))
    with pytest.raises(ProviderError, match="no image"):
        provider.generate("a fox", AspectRatio.LANDSCAPE, tmp_path / "a.png")
