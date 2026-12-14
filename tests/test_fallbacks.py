"""Backups when a service cannot help: more Cloudflare accounts, and ElevenLabs on Kie.ai for the voice.
Fake servers only: no network, no allowance, no credits."""

import base64
import io
import json
import shutil
import subprocess

import httpx
import numpy as np
import pytest
from google.genai import errors
from PIL import Image

from core.media.cloudflare_images import CHEAP_MODEL, DEFAULT_MODEL, CloudflareImages
from core.media.kie_tts import VOICES, KieTTS
from core.media.kie_video import KieVideos
from core.media.providers import DailyLimitReached, ProviderError
from core.media.voice_synthesizer import FallbackTTS, synthesize_voice
from shared.config import ConfigError, load_settings
from shared.paths import JobPaths
from shared.schemas import AspectRatio, Script, ScriptLine

USED_UP = (429, {"success": False, "errors": [{"code": 4006, "message": "daily free allocation of 10,000 neurons"}]})
REFUSED = (401, {"success": False, "errors": [{"code": 10000, "message": "Authentication error"}]})
BACKUPS = (("CLOUDFLARE_ACCOUNT_ID_2", "acct2", "token2"), ("CLOUDFLARE_ACCOUNT_ID_3", "acct3", "token3"))


def ok():
    buffer = io.BytesIO()
    Image.new("RGB", (1360, 768), "orange").save(buffer, "PNG")
    return 200, {"result": {"image": base64.b64encode(buffer.getvalue()).decode()}, "success": True}


def cloudflare(*replies):
    sent, queue = [], list(replies)

    def server(request):
        request.read()
        sent.append(request)
        status, body = queue.pop(0)
        return httpx.Response(status, json=body)

    client = httpx.Client(transport=httpx.MockTransport(server))
    images = CloudflareImages("acct1", "token1", DEFAULT_MODEL, backup_accounts=BACKUPS, client=client,
                              sleep=lambda s: None)
    return images, sent


def where(request) -> tuple[str, str]:
    """(account, model) a request went to."""
    path = request.url.path
    return path.split("/accounts/")[1].split("/")[0], path.split("/ai/run/")[1]


# ── Cloudflare ──────────────────────────────────────────────────────────────


def test_the_better_model_is_tried_on_every_account_before_the_cheap_one(tmp_path):
    images, sent = cloudflare(USED_UP, REFUSED, ok())
    images.generate("a fox", AspectRatio.LANDSCAPE, tmp_path / "a.png")
    assert [where(r) for r in sent] == [("acct1", DEFAULT_MODEL), ("acct2", DEFAULT_MODEL),
                                        ("acct3", DEFAULT_MODEL)]
    assert sent[2].headers["Authorization"] == "Bearer token3"


def test_a_used_up_account_is_not_asked_again_today(tmp_path):
    images, sent = cloudflare(USED_UP, ok(), ok())
    images.generate("a fox", AspectRatio.LANDSCAPE, tmp_path / "a.png")
    images.generate("a cat", AspectRatio.LANDSCAPE, tmp_path / "b.png")
    assert [where(r)[0] for r in sent] == ["acct1", "acct2", "acct2"]


def test_when_every_9b_allowance_is_gone_the_4b_model_is_used(tmp_path):
    images, sent = cloudflare(USED_UP, USED_UP, USED_UP, ok())
    images.generate("a fox", AspectRatio.LANDSCAPE, tmp_path / "a.png")
    assert where(sent[-1]) == ("acct1", CHEAP_MODEL)


def test_all_accounts_used_up_says_when_it_starts_again(tmp_path):
    images, _ = cloudflare(*[USED_UP] * 6)
    with pytest.raises(DailyLimitReached, match="all 3 Cloudflare accounts; it starts again at 00:00 UTC"):
        images.generate("a fox", AspectRatio.LANDSCAPE, tmp_path / "a.png")


def test_a_refused_prompt_is_not_sent_to_the_other_accounts(tmp_path):
    images, sent = cloudflare((400, {"success": False, "errors": [{"message": "prompt rejected"}]}))
    with pytest.raises(ProviderError, match="prompt rejected"):
        images.generate("a fox", AspectRatio.LANDSCAPE, tmp_path / "a.png")
    assert len(sent) == 1


def test_backup_accounts_come_from_numbered_settings(tmp_path, monkeypatch):
    for number in range(2, 10):  # real backup accounts set in this shell must not leak into the test
        monkeypatch.delenv(f"CLOUDFLARE_ACCOUNT_ID_{number}", raising=False)
        monkeypatch.delenv(f"CLOUDFLARE_API_TOKEN_{number}", raising=False)
    env = tmp_path / ".env"
    env.write_text("CLOUDFLARE_ACCOUNT_ID_2=a2\nCLOUDFLARE_API_TOKEN_2=t2\nCLOUDFLARE_ACCOUNT_ID_3=a3\n"
                   "CLOUDFLARE_API_TOKEN_3=t3\n")
    assert load_settings(env).cloudflare_backup_accounts == (("CLOUDFLARE_ACCOUNT_ID_2", "a2", "t2"),
                                                             ("CLOUDFLARE_ACCOUNT_ID_3", "a3", "t3"))
    env.write_text("CLOUDFLARE_ACCOUNT_ID_2=a2\n")
    with pytest.raises(ConfigError, match="CLOUDFLARE_API_TOKEN_2"):
        load_settings(env)


# ── ElevenLabs on Kie.ai ────────────────────────────────────────────────────

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs FFmpeg")


def mp3(seconds=0.5) -> bytes:
    """A real MP3 of a tone, made by FFmpeg."""
    result = subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=frequency=300:duration={seconds}",
                             "-f", "mp3", "pipe:1"], capture_output=True, check=True)
    return result.stdout


def kie_voice(create_codes=(200,), **settings):
    sent, codes, audio = [], list(create_codes), mp3()

    def server(request):
        request.read()
        sent.append(request)
        if request.url.path == "/api/v1/jobs/createTask":
            code = codes.pop(0)
            return httpx.Response(200, json={"code": code, "msg": "m", "data": {"taskId": "t1"} if code == 200 else None})
        if request.url.path == "/api/v1/jobs/recordInfo":
            return httpx.Response(200, json={"code": 200, "data": {
                "state": "success", "resultJson": json.dumps({"resultUrls": ["https://files.example/a.mp3"]})}})
        return httpx.Response(200, content=audio)

    kie = KieVideos("key1", backup_keys=(("KIE_API_KEY_2", "key2"),),
                    client=httpx.Client(transport=httpx.MockTransport(server)), sleep=lambda s: None)
    return KieTTS(kie, **settings), sent


@needs_ffmpeg
def test_kie_voice_returns_24khz_pcm_in_the_chosen_elevenlabs_voice():
    tts, sent = kie_voice(voice="Sarah")
    pcm, rate = tts.speak("Meet SolaGlow.", "marin", style="Energetic")
    assert rate == 24000 and 0.3 < len(pcm) / 2 / rate <= 0.6
    body = json.loads(sent[0].content)
    assert body["model"] == "elevenlabs/text-to-speech-turbo-2-5"
    assert body["input"]["voice"] == VOICES["Sarah"] and body["input"]["text"] == "Meet SolaGlow."
    assert body["input"]["style"] > 0  # an advert sounds livelier


@needs_ffmpeg
def test_kie_voice_pays_with_the_next_key_when_one_is_out_of_credits():
    tts, sent = kie_voice(create_codes=(402, 200))
    tts.speak("Hello there.", "marin")
    creates = [r for r in sent if r.url.path == "/api/v1/jobs/createTask"]
    assert [r.headers["Authorization"] for r in creates] == ["Bearer key1", "Bearer key2"]
    assert "Bearer key2" == next(r for r in sent if r.url.path == "/api/v1/jobs/recordInfo").headers["Authorization"]


# ── Switching voices ────────────────────────────────────────────────────────


class Voice:
    """A fake TTS: 0.5 s of sound per line. ``fail_from``: the call number from which it fails."""

    def __init__(self, level, fail_from=None):
        self.level, self.fail_from, self.calls = level, fail_from, 0

    def speak(self, text, voice, style=None):
        self.calls += 1
        if self.fail_from and self.calls >= self.fail_from:
            raise ProviderError("gpt-4o-mini-tts has been shut down")
        return (self.level.to_bytes(2, "little", signed=True)) * 12000, 24000


class NoLLM:
    def generate(self, *args):
        raise AssertionError("no line should need shortening")


def script():
    return Script(lines=[ScriptLine(scene_index=n, start=n - 1.0, end=float(n), text=f"Line {n}.") for n in (1, 2, 3)])


def test_when_the_main_voice_fails_half_way_every_line_is_said_by_the_backup(tmp_path):
    main, backup = Voice(1000, fail_from=2), Voice(2000)
    paths = JobPaths.for_job(tmp_path, "abc123abc123")
    tts = FallbackTTS(main, backup, "kie:Jessica")
    synthesize_voice(script(), "marin", tts, NoLLM(), paths)
    assert main.calls == 2 and backup.calls == 3  # line 1 is voiced again, so one video has one voice
    for n in (1, 2, 3):
        assert paths.voice_line_file(n).with_suffix(".txt").read_text(encoding="utf-8") == f"kie:Jessica\nLine {n}."


def test_the_backup_also_takes_over_when_gemini_fails():
    class GeminiDown:
        def speak(self, text, voice, style=None):
            raise errors.APIError(429, {"error": {"message": "quota exhausted"}})

    backup = Voice(2000)
    FallbackTTS(GeminiDown(), backup, "kie:Jessica").speak("a", "Kore")
    assert backup.calls == 1


def test_after_a_failure_the_backup_is_used_for_a_while_then_the_main_voice_again():
    now = [0.0]
    main, backup = Voice(1000, fail_from=1), Voice(2000)
    tts = FallbackTTS(main, backup, "kie:Jessica", clock=lambda: now[0])
    tts.speak("a", "marin")
    tts.speak("b", "marin")
    assert (main.calls, backup.calls) == (1, 2) and tts.label("marin") == "kie:Jessica"
    now[0] = 31 * 60
    assert tts.label("marin") == "marin"


# ── Kokoro, the free voice ──────────────────────────────────────────────────


class FakeKokoro:
    """Answers like kokoro_onnx.Kokoro.create: float samples from -1 to 1, and their rate."""

    def __init__(self, rate=24000):
        self.rate, self.calls = rate, []

    def create(self, text, voice, speed, lang):
        self.calls.append((text, voice, speed, lang))
        return np.full(self.rate // 2, 0.5, dtype=np.float32), self.rate  # half a second


def test_kokoro_gives_24khz_16_bit_pcm_in_its_own_voice(tmp_path):
    from core.media.kokoro_tts import NATURAL_SPEED, KokoroTTS
    model = FakeKokoro()
    tts = KokoroTTS(tmp_path, "bf_emma", model=model)
    pcm, rate = tts.speak("Meet SolaGlow.", "marin")  # a story line (an advert: tests/test_advert_voice.py)
    assert rate == 24000 and len(pcm) == 2 * 12000
    assert int.from_bytes(pcm[:2], "little", signed=True) == 16383  # 0.5 of full scale
    assert model.calls == [("Meet SolaGlow.", "bf_emma", NATURAL_SPEED, "en-gb")]
    assert tts.label("marin") == "kokoro:bf_emma"  # lines from OpenAI's "marin" are never reused with these


def test_kokoro_output_at_another_rate_is_resampled(tmp_path):
    from core.media.kokoro_tts import KokoroTTS
    pcm, rate = KokoroTTS(tmp_path, model=FakeKokoro(rate=48000)).speak("Hi.", "marin")
    assert rate == 24000 and abs(len(pcm) / 2 - 12000) <= 1


def test_a_quicker_voice_gets_more_words_per_scene(monkeypatch):
    from core.planning import guardrails
    assert guardrails.word_range(4, advert=True) == (8, 10)       # OpenAI's pace
    monkeypatch.setattr(guardrails, "voice_pace", lambda advert=False: 1.1)    # Kokoro's
    assert guardrails.word_range(4, advert=True) == (9, 11)


class SameEveryTime:
    """Like Kokoro: always the same audio for the same words. Each word takes 0.4 s."""

    same_every_time = True

    def __init__(self):
        self.calls = 0

    def speak(self, text, voice, style=None):
        self.calls += 1
        return b"'" * int(24000 * 0.4 * len(text.split())), 24000


class ShortensBadly:
    def generate(self, system, user, schema):
        return schema(text="far too many words here for this tiny little slot")


def test_a_slower_pace_never_makes_a_line_too_long(tmp_path):
    paths = JobPaths.for_job(tmp_path, "abc123abc123")
    tts = SameEveryTime()
    line = ScriptLine(scene_index=1, start=0.0, end=4.0, text=" ".join(["word"] * 11))  # 4.4 s of speech
    synthesize_voice(Script(lines=[line]), "marin", tts, NoLLM(), paths, speed=1.1)  # fast-paced: fits
    slower = line.model_copy(update={"speed": 0.95})
    result = synthesize_voice(Script(lines=[slower]), "marin", tts, NoLLM(), paths, speed=1.1)
    assert tts.calls == 1 and result.script.lines[0].text == line.text  # reused, not voiced again or shortened


def test_a_line_the_ai_cannot_shorten_is_cut_to_fit(tmp_path):
    paths = JobPaths.for_job(tmp_path, "abc123abc123")
    tts = SameEveryTime()
    line = ScriptLine(scene_index=1, start=0.0, end=2.0, text="one two three four five six seven eight nine ten.")
    result = synthesize_voice(Script(lines=[line]), "marin", tts, ShortensBadly(), paths)
    assert tts.calls == 2  # no pointless re-voicing of the same words, then once after the cut
    assert len(result.script.lines[0].text.split()) <= 4
