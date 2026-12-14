"""Render the final video from the plan, script, scene files and audio.

    render_video(plan, script, scene_files, voice_file, RenderSettings(),
                 AspectRatio.PORTRAIT, paths.final_video_file(1))

The five steps of the render pipeline (see architecture.txt) are applied to
each frame as it is produced, so the video is encoded only once.
"""

import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np
from moviepy import VideoClip
from moviepy.audio.AudioClip import AudioArrayClip

from core.render import audio_mixer, subtitles
from core.render.compositor import Timeline
from core.render.effects import StillScene
from core.render.music import write_music
from core.render.normalize import VideoScene, is_image
from shared.config import FPS, get_settings
from shared.schemas import AspectRatio, Plan, RenderSettings, Script

# RenderSettings.font -> its file in assets/. fonts/ holds free fonts (SIL Open Font License, see fonts/*-OFL.txt).
FONT_FILES = {
    "Poppins": "fonts/Poppins-ExtraBold.ttf",
    "Anton": "fonts/Anton-Regular.ttf",
    "Bebas Neue": "fonts/BebasNeue-Regular.ttf",
    "Archivo Black": "fonts/ArchivoBlack-Regular.ttf",
    "Classic": "font1.ttf",  # your own font, if you add one; otherwise a system font
}
MUSIC_FILE = "bgMusic.mp3"  # your own music; without it, music is made in code (core/render/music.py)
FADE_IN_SECONDS = 0.3   # the film fades in from black...
FADE_OUT_SECONDS = 0.6  # ...and out to black at the end, like an advert
FAST_TRANSITION_SECONDS = 0.15  # fast-paced: quick cuts between scenes
# The film look (RenderSettings.film_look). AI pictures and clips are too clean, too even and too
# colourful. While FFmpeg encodes the video, it fixes that the way a real camera and a colourist would:
#   eq        slightly calmer colours (saturation), and a little less contrast, like graded film;
#   vignette  the corners a little darker, as with a real lens (PI/9: corners ~78 %, sides ~83 %);
#   noise     a light grain that changes every frame (c0 = brightness only, t = moving, u = even).
#             Stronger grain looks like a filter and makes the file several times bigger.
# FFmpeg does this in fast C code, so it costs almost no time (numpy took ~0.2 s a frame).
FILM_LOOK_FILTERS = "format=yuv420p,eq=saturation=0.88:contrast=0.96:brightness=0.01,vignette=angle=PI/9,noise=c0s=7:c0f=t+u"


class RenderError(Exception):
    """The video could not be rendered."""


def render_video(
    plan: Plan,
    script: Script,
    scene_files: dict[int, Path],
    voice_file: Path | None,
    settings: RenderSettings,
    aspect_ratio: AspectRatio,
    output: Path,
    *,
    assets_dir: Path | None = None,
    size: tuple[int, int] | None = None,  # smaller than the real frame for quick previews
    fps: int = FPS,
) -> Path:
    """Write the finished MP4 to ``output`` (which must not exist yet)."""
    if output.exists():
        raise RenderError(f"{output.name} already exists; final videos are versioned, never overwritten")
    missing = [s.index for s in plan.segments if s.index not in scene_files or not Path(scene_files[s.index]).is_file()]
    if missing:
        raise RenderError(f"No file for scene(s) {missing}")
    if voice_file is not None and not Path(voice_file).is_file():
        raise RenderError(f"Voice file not found: {voice_file}")

    assets_dir = assets_dir or get_settings().assets_dir
    size = size or aspect_ratio.frame_size
    font = assets_dir / FONT_FILES[settings.font]  # a missing file falls back to a system font
    fast = settings.fast_paced  # quick cuts, punchy zooms, captions a few words at a time
    fade = settings.transition_duration if settings.transition != "none" else 0.0
    if fast:
        fade = min(fade, FAST_TRANSITION_SECONDS)

    scenes = []
    partial = output.with_name(f"{output.stem}.partial{output.suffix}")
    made_music = output.with_name(f"{output.stem}.music.wav")  # music made in code is only needed while rendering
    try:
        for segment in plan.segments:
            path = Path(scene_files[segment.index])
            # A video scene that failed is stood in for by an image, so go by the file type.
            if is_image(path):
                scenes.append(StillScene(path, size, segment.duration + fade, seed=segment.index,
                                         motion=settings.motion, punchy=fast))
            else:
                scenes.append(VideoScene(path, size))

        timeline = Timeline(scenes, [s.duration for s in plan.segments], fade, flash=settings.transition == "flash")
        captions = subtitles.build_subtitles(script, size, settings.font_size, font, fast=fast)

        def frame(t: float):
            picture = subtitles.overlay(timeline.frame(t), captions, t, settings.subtitle_position)
            return fade_at_ends(picture, t, timeline.duration)

        video = VideoClip(frame, duration=timeline.duration)
        soundtrack = audio_mixer.mix(
            timeline.duration,
            voice_file,
            background_music(plan, settings, assets_dir, made_music, timeline.duration),
            under_voice=settings.music_volume,
            in_gaps=settings.music_volume_gaps,
        )
        if soundtrack is not None:
            video = video.with_audio(AudioArrayClip(soundtrack, fps=audio_mixer.SAMPLE_RATE))

        output.parent.mkdir(parents=True, exist_ok=True)
        encoding = ["-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        if settings.film_look:
            encoding += ["-vf", FILM_LOOK_FILTERS]
        video.write_videofile(
            str(partial),
            fps=fps,
            codec="libx264",
            audio=soundtrack is not None,
            audio_codec="aac",
            preset="medium",
            ffmpeg_params=encoding,
            temp_audiofile_path=str(output.parent),
            logger=None,
        )
        partial.replace(output)  # a crash mid-render never leaves a broken "final" file
    finally:
        partial.unlink(missing_ok=True)
        made_music.unlink(missing_ok=True)
        for scene in scenes:
            scene.close()

    return output


def background_music(plan: Plan, settings: RenderSettings, assets_dir: Path, made: Path,
                     seconds: float) -> Path | None:
    """The music file to use. ``settings.music_style`` "auto": yours (assets/bgMusic.mp3) if there is one,
    otherwise music made in code and saved as ``made``: one of five upbeat styles for an advert, calm for a
    story. A style the user picked (e.g. "house") is always made in code. None when music is switched off."""
    if not settings.music:
        return None
    yours = assets_dir / MUSIC_FILE
    if settings.music_style == "auto" and yours.is_file():
        return yours
    seed = zlib.crc32(plan.style_bible.look.encode())  # the same video always gets the same tune
    # "auto": the style the planner chose for this product, or one picked from the seed (older plans)
    style = plan.music_style if settings.music_style == "auto" else settings.music_style
    return write_music(made, seconds, seed, upbeat=plan.advert, style=style)


def music_preview(plan: Plan, style: str, assets_dir: Path, folder: Path) -> Path:
    """A 12-second sample of the music this video would get in ``style`` (a MUSIC_STYLES name), so the
    person can listen before choosing. Same key and chords as the real video. Made once, then kept in
    ``folder`` as a small MP3. "auto" with your own assets/bgMusic.mp3: that file."""
    yours = assets_dir / MUSIC_FILE
    if style == "auto" and yours.is_file():
        return yours
    target = folder / f"music_{style}.mp3"
    if target.is_file():
        return target
    seed = zlib.crc32(plan.style_bible.look.encode())  # as in background_music
    wav = write_music(folder / f"music_{style}.wav", 12, seed, upbeat=plan.advert,
                      style=plan.music_style if style == "auto" else style)
    partial = folder / f"music_{style}.partial.mp3"  # a failed try never leaves a broken sample behind
    command = [shutil.which("ffmpeg") or "ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
               "-af", "afade=t=out:st=10.5:d=1.5", "-b:a", "128k", str(partial)]
    subprocess.run(command, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    partial.replace(target)
    wav.unlink(missing_ok=True)
    return target


def fade_at_ends(frame: np.ndarray, t: float, duration: float) -> np.ndarray:
    """Darken the first and last moments of the film, so it fades in from black and out to black."""
    level = min(1.0, t / FADE_IN_SECONDS, (duration - t) / FADE_OUT_SECONDS)
    if level >= 1:
        return frame
    return (frame * max(level, 0.0)).astype(np.uint8)
