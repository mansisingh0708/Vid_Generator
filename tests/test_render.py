"""Rendering tests with small placeholder media: no AI calls."""

import json
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from core.render import audio_mixer, subtitles
from core.render.compositor import Timeline
from core.render.effects import MOTIONS, StillScene
from core.render.normalize import cover
from core.render.placeholders import placeholder_image, placeholder_video, placeholder_voice
from core.render.renderer import RenderError, render_video
from shared.schemas import AspectRatio, Plan, RenderSettings, Script

SIZE = (180, 320)
needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg not installed")


class Solid:
    def __init__(self, value):
        self.value = value

    def frame(self, t):
        return np.full((4, 4, 3), self.value, dtype=np.uint8)


def test_cover_fills_the_frame_without_bars():
    wide = Image.new("RGB", (400, 100), "white")
    result = cover(wide, SIZE)
    assert result.size == SIZE
    assert np.asarray(result).min() == 255


@pytest.mark.parametrize("motion", MOTIONS)
def test_motion_stays_inside_the_picture(tmp_path, motion):
    path = placeholder_image(tmp_path / "a.png", "A", (300, 300), seed=1)
    scene = StillScene(path, SIZE, 3, seed=1, motion=motion)
    for t in (0, 1.5, 3, 99):
        left, top, right, bottom = scene.window(t)
        assert left >= -1e-6 and top >= -1e-6
        assert right <= scene.image.width + 1e-6 and bottom <= scene.image.height + 1e-6
        assert scene.frame(t).shape == (SIZE[1], SIZE[0], 3)
    assert scene.window(0) != scene.window(3)


def test_crossfade_keeps_the_total_length_and_blends():
    timeline = Timeline([Solid(0), Solid(200)], [2, 3], fade=0.4)
    assert timeline.duration == 5
    assert timeline.starts == [0, 2]
    assert timeline.frame(1.99)[0, 0, 0] == 0
    assert timeline.frame(2.2)[0, 0, 0] == pytest.approx(100, abs=1)
    assert timeline.frame(2.5)[0, 0, 0] == 200


def test_long_narration_is_split_into_two_line_parts():
    text = " ".join(["wonderful"] * 20)
    script = Script.model_validate({"lines": [{"scene_index": 1, "start": 0, "end": 4, "text": text}]})
    parts = subtitles.build_subtitles(script, (1080, 1920), 96, None)
    assert len(parts) > 1
    assert parts[0].start == 0 and parts[-1].end == pytest.approx(4)
    assert all(p.image.width <= 1080 * subtitles.MAX_WIDTH_SHARE for p in parts)


def test_text_is_the_same_size_in_portrait_and_landscape():
    script = Script.model_validate({"lines": [{"scene_index": 1, "start": 0, "end": 4, "text": "Hello"}]})
    tall = subtitles.build_subtitles(script, (1080, 1920), 48, None)[0].image
    wide = subtitles.build_subtitles(script, (1920, 1080), 48, None)[0].image
    assert tall.size == wide.size


def test_music_is_lowered_only_while_the_voice_is_heard():
    rate = audio_mixer.SAMPLE_RATE
    voice = np.zeros((rate * 3, 2))
    voice[rate : rate * 2] = 0.3
    gain = audio_mixer.music_gain(voice, under_voice=0.08, in_gaps=0.2)
    assert len(gain) == len(voice)
    assert gain[rate // 4] == pytest.approx(0.2)
    assert gain[int(rate * 1.5)] == pytest.approx(0.08)
    assert gain[int(rate * 2.8)] == pytest.approx(0.2)


def make_job(tmp_path):
    plan = Plan.model_validate({
        "style_bible": {"look": "test"},
        "segments": [
            {"index": 1, "type": "image", "duration": 2, "prompt": "p"},
            {"index": 2, "type": "video", "duration": 2, "prompt": "p"},
            {"index": 3, "type": "video", "duration": 2, "prompt": "p"},
        ],
    })
    script = Script.model_validate({"lines": [
        {"scene_index": i, "start": (i - 1) * 2, "end": i * 2, "text": "Hello there friend"} for i in (1, 2, 3)
    ]})
    files = {
        1: placeholder_image(tmp_path / "1.png", "1", (300, 300), seed=1),
        2: placeholder_video(tmp_path / "2.mp4", 2.37, (320, 240), fps=24),  # too long
        3: placeholder_video(tmp_path / "3.mp4", 1.2, (100, 200), fps=25),   # too short
    }
    voice = placeholder_voice(tmp_path / "voice.wav", [(0, 2), (2, 4), (4, 6)], 6)
    return plan, script, files, voice


def probe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    info = json.loads(out)
    return {s["codec_type"]: s for s in info["streams"]}, float(info["format"]["duration"])


@needs_ffmpeg
@pytest.mark.parametrize("transition", ["crossfade", "none"])
def test_render_has_exact_length_size_fps_and_audio(tmp_path, transition):
    plan, script, files, voice = make_job(tmp_path)
    output = render_video(
        plan, script, files, voice, RenderSettings(transition=transition), AspectRatio.PORTRAIT,
        tmp_path / "out" / "final_v1.mp4", assets_dir=tmp_path / "no_assets", size=SIZE,
    )
    streams, duration = probe(output)
    video = streams["video"]
    assert (video["width"], video["height"]) == SIZE
    assert video["r_frame_rate"] == "30/1"
    assert float(video["duration"]) == pytest.approx(6, abs=0.04)
    assert duration == pytest.approx(6, abs=0.1)
    assert streams["audio"]["codec_name"] == "aac"
    assert [p.name for p in output.parent.iterdir()] == ["final_v1.mp4"]  # no temp files left


@needs_ffmpeg
def test_music_is_used_when_present(tmp_path):
    plan, script, files, voice = make_job(tmp_path)
    assets = tmp_path / "assets"
    assets.mkdir()
    # A short "music" file, so it has to loop. FFmpeg reads it by content, not by name.
    shutil.copy(placeholder_voice(tmp_path / "m.wav", [(0, 1)], 1), assets / "bgMusic.mp3")
    soundtrack = audio_mixer.mix(6, voice, assets / "bgMusic.mp3", 0.08, 0.2)
    assert soundtrack.shape == (6 * audio_mixer.SAMPLE_RATE, 2)
    assert np.abs(soundtrack).max() <= 1


def test_render_refuses_to_overwrite_or_skip_scenes(tmp_path):
    plan = Plan.model_validate({
        "style_bible": {"look": "t"}, "segments": [{"index": 1, "type": "image", "duration": 2, "prompt": "p"}],
    })
    script = Script.model_validate({"lines": [{"scene_index": 1, "start": 0, "end": 2, "text": "Hi"}]})
    args = (plan, script)
    rest = (None, RenderSettings(), AspectRatio.PORTRAIT)

    with pytest.raises(RenderError, match="No file for scene"):
        render_video(*args, {}, *rest, tmp_path / "a.mp4", assets_dir=tmp_path)

    existing = tmp_path / "final_v1.mp4"
    existing.write_bytes(b"keep me")
    with pytest.raises(RenderError, match="already exists"):
        render_video(*args, {}, *rest, existing, assets_dir=tmp_path)
    assert existing.read_bytes() == b"keep me"
