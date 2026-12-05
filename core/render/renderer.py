"""Render the final video from the plan, script, scene files and audio.

    render_video(plan, script, scene_files, voice_file, RenderSettings(),
                 AspectRatio.PORTRAIT, paths.final_video_file(1))

The five steps of the render pipeline (see architecture.txt) are applied to
each frame as it is produced, so the video is encoded only once.
"""

from pathlib import Path

from moviepy import VideoClip
from moviepy.audio.AudioClip import AudioArrayClip

from core.render import audio_mixer, subtitles
from core.render.compositor import Timeline
from core.render.effects import StillScene
from core.render.normalize import VideoScene, is_image
from shared.config import FPS, get_settings
from shared.schemas import AspectRatio, Plan, RenderSettings, Script

FONT_FILE = "font1.ttf"
MUSIC_FILE = "bgMusic.mp3"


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
    font = assets_dir / FONT_FILE
    music = assets_dir / MUSIC_FILE
    fade = settings.transition_duration if settings.transition == "crossfade" else 0.0

    scenes = []
    partial = output.with_name(f"{output.stem}.partial{output.suffix}")
    try:
        for segment in plan.segments:
            path = Path(scene_files[segment.index])
            # A video scene that failed is stood in for by an image, so go by the file type.
            if is_image(path):
                scenes.append(StillScene(path, size, segment.duration + fade, seed=segment.index))
            else:
                scenes.append(VideoScene(path, size))

        timeline = Timeline(scenes, [s.duration for s in plan.segments], fade)
        captions = subtitles.build_subtitles(script, size, settings.font_size, font)

        def frame(t: float):
            return subtitles.overlay(timeline.frame(t), captions, t, settings.subtitle_position)

        video = VideoClip(frame, duration=timeline.duration)
        soundtrack = audio_mixer.mix(
            timeline.duration,
            voice_file,
            music if music.is_file() else None,
            under_voice=settings.music_volume,
            in_gaps=settings.music_volume_gaps,
        )
        if soundtrack is not None:
            video = video.with_audio(AudioArrayClip(soundtrack, fps=audio_mixer.SAMPLE_RATE))

        output.parent.mkdir(parents=True, exist_ok=True)
        video.write_videofile(
            str(partial),
            fps=fps,
            codec="libx264",
            audio=soundtrack is not None,
            audio_codec="aac",
            preset="medium",
            ffmpeg_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
            temp_audiofile_path=str(output.parent),
            logger=None,
        )
        partial.replace(output)  # a crash mid-render never leaves a broken "final" file
    finally:
        partial.unlink(missing_ok=True)
        for scene in scenes:
            scene.close()

    return output
