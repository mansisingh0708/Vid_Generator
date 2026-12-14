"""Less AI-looking pictures (realism prompt, film look) and background music made in code. All free."""

import shutil
import subprocess
import wave

import numpy as np
import pytest
from PIL import Image

from core.pipeline import scene_prompt
from core.render.music import ADVERT_STYLES, RATE, make_music, pick_style, write_music
from core.render.renderer import background_music, render_video
from shared.config import REALISM_PROMPT
from shared.schemas import (AspectRatio, Job, JobOptions, Plan, RenderSettings, SceneMedia, SceneType, Script,
                            ScriptLine, Segment, StyleBible)

needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")


def job_in(style: str) -> Job:
    plan = Plan(style_bible=StyleBible(look="soft window light, 50mm lens"),
                segments=[Segment(index=1, type=SceneType.IMAGE, duration=4, prompt="A jar of Glow on a sink")])
    return Job(prompt="an advert for Glow", options=JobOptions(style_preset=style), plan=plan,
               scenes=[SceneMedia(scene_index=1)])


# ── Pictures that look real ────────────────────────────────────────────────


def test_photo_styles_ask_for_a_real_camera_look():
    for style in ("Cinematic", "Documentary", "Vintage film"):
        job = job_in(style)
        assert REALISM_PROMPT in scene_prompt(job, job.plan.segment(1)), style
    anime = job_in("Anime")
    assert REALISM_PROMPT not in scene_prompt(anime, anime.plan.segment(1))  # a drawing should stay a drawing


@needs_ffmpeg
def test_the_film_look_adds_grain_darker_corners_and_calmer_colours(tmp_path):
    """Render one flat red picture with and without the film look, and compare a frame of each."""
    plan = Plan(style_bible=StyleBible(look="t"), segments=[Segment(index=1, type=SceneType.IMAGE, duration=2,
                                                                     prompt="p")])
    script = Script(lines=[ScriptLine(scene_index=1, start=0, end=2, text="Hi")])
    picture = tmp_path / "flat.png"
    Image.new("RGB", (320, 180), (200, 70, 70)).save(picture)

    def frame_at_one_second(film_look: bool) -> np.ndarray:
        settings = RenderSettings(film_look=film_look, motion="none", music=False, subtitle_position="top")
        video = render_video(plan, script, {1: picture}, None, settings, AspectRatio.LANDSCAPE,
                             tmp_path / f"look_{film_look}" / "final_v1.mp4", assets_dir=tmp_path, size=(320, 180))
        still = video.with_suffix(".png")
        subprocess.run(["ffmpeg", "-v", "error", "-ss", "1", "-i", str(video), "-frames:v", "1", str(still)], check=True)
        return np.asarray(Image.open(still).convert("RGB")).astype(int)

    plain, filmed = frame_at_one_second(False), frame_at_one_second(True)
    middle, corner = (slice(80, 110), slice(140, 180)), (slice(0, 15), slice(0, 25))
    assert filmed[corner].mean() < plain[corner].mean() - 8  # darker corners, like a real lens

    def redness(frame):
        return (frame[middle][..., 0] - frame[middle][..., 1]).mean()

    assert redness(filmed) < redness(plain) - 10                 # calmer colours
    green = 1  # grain changes the brightness, so it shows in every colour; look at one
    assert plain[middle][..., green].std() < 0.1                 # without the look: one flat colour
    assert filmed[middle][..., green].std() > 0.3                # with it: a light grain


# ── Background music ───────────────────────────────────────────────────────


def test_music_is_made_for_the_whole_video_and_is_the_same_each_time():
    upbeat = make_music(6, seed=7, upbeat=True)
    assert upbeat.shape == (6 * RATE, 2)
    assert 0.05 < np.sqrt((upbeat**2).mean()) and np.abs(upbeat).max() <= 0.81  # clearly audible, never clipping
    assert np.array_equal(upbeat, make_music(6, seed=7, upbeat=True))       # the same video, the same tune
    assert not np.array_equal(upbeat[:RATE], make_music(6, seed=8, upbeat=True)[:RATE])  # another video, another


def test_an_advert_gets_drums_and_a_story_gets_calm_music():
    def beat_strength(track):  # how much louder the music is right on the beat than just before it
        level = np.abs(track[:, 0])
        on = [level[int(b * RATE): int(b * RATE) + 2000].mean() for b in np.arange(1, 5, 0.5)]
        before = [level[int(b * RATE) - 6000: int(b * RATE) - 4000].mean() for b in np.arange(1, 5, 0.5)]
        return np.mean(on) / np.mean(before)

    assert beat_strength(make_music(6, seed=3, upbeat=True, style="pop")) > 1.5  # 120 beats a minute: every 0.5 s
    assert beat_strength(make_music(6, seed=3, upbeat=False)) < 1.5


def test_adverts_take_turns_with_five_music_styles():
    assert {pick_style(seed) for seed in range(5)} == set(ADVERT_STYLES)  # each style comes up
    assert pick_style(4, upbeat=False) == "calm"                          # stories stay calm
    tracks = [make_music(4, seed=3, style=style) for style in ADVERT_STYLES]
    for number, track in enumerate(tracks):
        assert track.shape == (4 * RATE, 2) and np.abs(track).max() <= 0.81
        assert 0.05 < np.sqrt((track**2).mean())                          # each clearly audible
        assert all(not np.array_equal(track, other) for other in tracks[number + 1:])  # and each its own


def test_your_own_music_file_wins_and_music_can_be_switched_off(tmp_path):
    plan = job_in("Cinematic").plan
    assets, made = tmp_path / "assets", tmp_path / "output" / "final_v1.music.wav"
    assets.mkdir()

    assert background_music(plan, RenderSettings(), assets, made, 3) == made  # no file of yours: made in code
    with wave.open(str(made)) as file:
        assert file.getnchannels() == 2 and file.getnframes() == 3 * RATE

    write_music(assets / "bgMusic.mp3", 1, seed=1)  # stands in for your own track (only the name matters here)
    assert background_music(plan, RenderSettings(), assets, made, 3) == assets / "bgMusic.mp3"
    assert background_music(plan, RenderSettings(music=False), assets, made, 3) is None
