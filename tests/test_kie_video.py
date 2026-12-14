"""Kie.ai Seedance against a fake Kie.ai server: no network, no credits."""

import json

import httpx
import pytest
from PIL import Image

import core.media.kie_video as kie
from core.media.kie_video import KieVideos
from core.media.providers import MaybeBought, ProviderError, VideoStillRunning, VideoTaskFailed
from shared.schemas import AspectRatio

CLIP_URL = "https://tempfile.example/clip.mp4"
FILE_URL = "https://tempfile.example/keyframe.png"


class FakeKie:
    """Answers like Kie.ai: HTTP 200 with a ``code`` in the body."""

    def __init__(self, create=None, states=("generating", "success"), upload_code=200):
        self.requests: list[httpx.Request] = []
        self.create = list(create or [200])  # one code per createTask call
        self.states = list(states)
        self.upload_code = upload_code

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        path = request.url.path
        if path == "/api/file-stream-upload":
            return self.reply(self.upload_code, {"downloadUrl": FILE_URL})
        if path == "/api/v1/jobs/createTask":
            return self.reply(self.create.pop(0), {"taskId": "task_123"})
        if path == "/api/v1/jobs/recordInfo":
            state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
            data = {"taskId": "task_123", "state": state, "creditsConsumed": 16}
            if state == "success":
                data["resultJson"] = json.dumps({"resultUrls": [CLIP_URL]})
            if state == "fail":
                data.update(failCode="500", failMsg="Content flagged")
            return self.reply(200, data)
        if path == "/api/v1/chat/credit":
            return self.reply(200, 64.0)
        if str(request.url) == CLIP_URL:
            return httpx.Response(200, content=b"mp4 bytes")
        raise AssertionError(f"unexpected request {request.url}")

    @staticmethod
    def reply(code, data):
        return httpx.Response(200, json={"code": code, "msg": "fake message", "data": data if code == 200 else None})

    def sent_to(self, path):
        return [r for r in self.requests if r.url.path == path]


class Clock:
    def __init__(self):
        self.now = 0.0
        self.waits: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


def make(server: FakeKie, timeout=600) -> tuple[KieVideos, Clock]:
    clock = Clock()
    client = httpx.Client(transport=httpx.MockTransport(server))
    return KieVideos("kie-test-key", client=client, sleep=clock.sleep, clock=clock, timeout=timeout), clock


@pytest.fixture
def keyframe(tmp_path):
    path = tmp_path / "scene_2_v1.png"
    Image.new("RGB", (64, 96), "orange").save(path)
    return path


def test_submit_uploads_the_keyframe_then_creates_one_task(keyframe):
    server = FakeKie()
    videos, _ = make(server)

    assert videos.submit("a fox runs", keyframe, 5, AspectRatio.PORTRAIT) == "task_123"

    upload = server.sent_to("/api/file-stream-upload")[0]
    assert upload.url.host == "kieai.redpandaai.co"
    assert b'name="uploadPath"' in upload.content and b"cinemorph/keyframes" in upload.content
    assert keyframe.read_bytes() in upload.content

    [create] = server.sent_to("/api/v1/jobs/createTask")
    assert create.headers["Authorization"] == "Bearer kie-test-key"
    assert json.loads(create.content) == {
        "model": "bytedance/v1-pro-fast-image-to-video",
        "input": {"prompt": "a fox runs", "image_url": FILE_URL, "resolution": "720p", "duration": "5"},
    }


def test_submit_needs_a_keyframe_and_a_valid_length(keyframe):
    server = FakeKie()
    videos, _ = make(server)
    with pytest.raises(ValueError, match="keyframe"):
        videos.submit("a fox", None, 5, AspectRatio.PORTRAIT)
    with pytest.raises(ValueError, match="5 or 10"):
        videos.submit("a fox", keyframe, 7, AspectRatio.PORTRAIT)
    assert server.requests == []


def test_a_failed_upload_stops_before_paying(keyframe):
    server = FakeKie(upload_code=401)
    videos, _ = make(server)
    with pytest.raises(ProviderError, match="KIE_API_KEY"):
        videos.submit("a fox", keyframe, 5, AspectRatio.PORTRAIT)
    assert server.sent_to("/api/v1/jobs/createTask") == []


def test_submit_is_retried_only_when_kie_says_slow_down(keyframe):
    server = FakeKie(create=[429, 200])
    videos, clock = make(server)
    assert videos.submit("a fox", keyframe, 5, AspectRatio.PORTRAIT) == "task_123"
    assert len(server.sent_to("/api/v1/jobs/createTask")) == 2 and clock.waits == [5]


@pytest.mark.parametrize("code,message", [(402, "not enough Kie.ai credits"), (422, "rejected"), (500, "server error")])
def test_other_submit_errors_are_never_resent(keyframe, code, message):
    server = FakeKie(create=[code, 200])
    videos, _ = make(server)
    with pytest.raises(ProviderError, match=message) as caught:
        videos.submit("a fox", keyframe, 5, AspectRatio.PORTRAIT)
    assert len(server.sent_to("/api/v1/jobs/createTask")) == 1
    assert isinstance(caught.value, MaybeBought) == (code == 500)  # a clear "no" (402, 422) bought nothing


def test_lost_connection_on_submit_warns_instead_of_resending(keyframe):
    server = FakeKie()

    def flaky(request):
        if request.url.path == "/api/v1/jobs/createTask":
            server.requests.append(request)
            raise httpx.ReadTimeout("no reply", request=request)
        return server(request)

    videos = KieVideos("kie-test-key", client=httpx.Client(transport=httpx.MockTransport(flaky)), sleep=lambda s: None)
    with pytest.raises(MaybeBought, match="kie.ai/logs"):
        videos.submit("a fox", keyframe, 5, AspectRatio.PORTRAIT)
    assert len(server.sent_to("/api/v1/jobs/createTask")) == 1


def test_download_waits_for_the_clip_then_saves_it(tmp_path):
    server = FakeKie(states=["waiting", "queuing", "generating", "success"])
    videos, clock = make(server)

    videos.download("task_123", tmp_path / "clip.mp4")

    assert (tmp_path / "clip.mp4").read_bytes() == b"mp4 bytes"
    assert clock.waits == [10, 10, 10]
    assert server.sent_to("/api/v1/jobs/recordInfo")[0].url.params["taskId"] == "task_123"
    clip_request = next(r for r in server.requests if str(r.url) == CLIP_URL)
    assert "Authorization" not in clip_request.headers  # the key never goes to the file host
    assert videos.credits_used == [16]


def test_a_failed_task_is_reported_as_failed(tmp_path):
    videos, _ = make(FakeKie(states=["generating", "fail"]))
    with pytest.raises(VideoTaskFailed, match="Content flagged"):
        videos.download("task_123", tmp_path / "clip.mp4")


def test_a_slow_task_is_left_running_not_given_up(tmp_path):
    videos, clock = make(FakeKie(states=["generating"]), timeout=60)
    with pytest.raises(VideoStillRunning):
        videos.download("task_123", tmp_path / "clip.mp4")
    assert clock.now >= 60
    assert not (tmp_path / "clip.mp4").exists()


def test_checking_a_task_is_retried_on_server_errors(tmp_path):
    server = FakeKie()
    answers = iter([httpx.Response(200, json={"code": 500, "msg": "busy"})])

    def busy_once(request):
        if request.url.path == "/api/v1/jobs/recordInfo":
            try:
                return next(answers)
            except StopIteration:
                pass
        return server(request)

    clock = Clock()
    client = httpx.Client(transport=httpx.MockTransport(busy_once))
    videos = KieVideos("kie-test-key", client=client, sleep=clock.sleep, clock=clock)
    videos.download("task_123", tmp_path / "clip.mp4")
    assert (tmp_path / "clip.mp4").is_file()


def test_credit_balance():
    videos, _ = make(FakeKie())
    assert videos.credits_left() == 64.0


class TwoAccounts(FakeKie):
    """Kie.ai with a main account that cannot pay and a backup account that can."""

    def __init__(self, main_code=402):
        super().__init__()
        self.main_code = main_code

    def __call__(self, request):
        empty = request.headers["Authorization"] == "Bearer main-key"
        if empty and request.url.path in ("/api/file-stream-upload", "/api/v1/jobs/createTask"):
            request.read()
            self.requests.append(request)
            if request.url.path == "/api/v1/jobs/createTask" or self.main_code == 401:
                return self.reply(self.main_code, None)
        return super().__call__(request)


def two_keys(server):
    client = httpx.Client(transport=httpx.MockTransport(server))
    return KieVideos("main-key", backup_keys=(("KIE_API_KEY_2", "second-key"),), client=client, sleep=lambda s: None)


@pytest.mark.parametrize("main_code", [402, 401])
def test_when_one_account_cannot_pay_the_next_key_buys_the_clip(keyframe, main_code):
    server = TwoAccounts(main_code)
    videos = two_keys(server)

    assert videos.submit("a fox", keyframe, 5, AspectRatio.PORTRAIT) == "task_123@KIE_API_KEY_2"

    bought = [r.headers["Authorization"] for r in server.sent_to("/api/v1/jobs/createTask")]
    assert bought[-1] == "Bearer second-key"


def test_a_clip_is_downloaded_with_the_key_that_bought_it(tmp_path):
    server = FakeKie()
    videos = two_keys(server)
    videos.download("task_123@KIE_API_KEY_2", tmp_path / "clip.mp4")

    check = server.sent_to("/api/v1/jobs/recordInfo")[0]
    assert check.url.params["taskId"] == "task_123"
    assert check.headers["Authorization"] == "Bearer second-key"


def test_when_no_account_can_pay_every_key_is_named(keyframe):
    videos = two_keys(FakeKie(create=[402, 402]))
    with pytest.raises(ProviderError, match="None of your 2 Kie.ai keys") as error:
        videos.submit("a fox", keyframe, 5, AspectRatio.PORTRAIT)
    assert "KIE_API_KEY_2" in str(error.value)


def test_other_errors_never_try_the_next_key(keyframe):
    server = FakeKie(create=[500, 200])
    videos = two_keys(server)
    with pytest.raises(ProviderError, match="server error"):
        videos.submit("a fox", keyframe, 5, AspectRatio.PORTRAIT)
    assert len(server.sent_to("/api/v1/jobs/createTask")) == 1  # it might exist, so never bought twice


def test_a_clip_from_a_removed_key_says_which_key(tmp_path):
    videos, _ = make(FakeKie())
    with pytest.raises(ProviderError, match="KIE_API_KEY_3"):
        videos.download("task_123@KIE_API_KEY_3", tmp_path / "clip.mp4")


def test_balance_adds_up_every_account():
    videos = two_keys(FakeKie())
    assert videos.credits_left() == 128.0 and videos.balance("KIE_API_KEY_2") == 64.0


def test_big_keyframes_are_sent_as_jpeg(keyframe, monkeypatch):
    monkeypatch.setattr(kie, "UPLOAD_LIMIT_BYTES", 10)
    content, suffix, mime = kie._upload_ready(keyframe)
    assert (suffix, mime) == (".jpg", "image/jpeg") and content[:2] == b"\xff\xd8"
