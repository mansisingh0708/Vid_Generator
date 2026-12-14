"""Burn the narration onto the picture.

Text is white with a black outline, at most two lines and 85% of the frame
wide. Each subtitle fades in and out and grows very slightly as it appears.
Long narration lines that don't fit in two lines are shown in parts.

Fast-paced (``fast=True``): a few words at a time (FAST_WORDS), popping in bigger,
like the captions of an advert or a reel. The parts of a line share the time
its voice really takes (``ScriptLine.spoken``), so the words keep up with the voice.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from shared.schemas import Script

MAX_WIDTH_SHARE = 0.85
MAX_LINES = 2
FADE_SECONDS = 0.1
POP_SECONDS = 0.15
POP_FROM = 0.92  # size at the first instant, as a share of full size
FAST_WORDS = 3        # fast-paced: at most this many words on screen at a time
FAST_POP_FROM = 0.7   # ...and each caption pops in from 70% of its size
# RenderSettings.font_size is meant for a frame whose shorter side is this long
# (1080x1920 and 1920x1080 both get the size as set).
REFERENCE_SHORT_SIDE = 1080
FALLBACK_FONTS = (Path("C:/Windows/Fonts/arialbd.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"))


@dataclass
class Subtitle:
    start: float
    end: float
    image: Image.Image  # RGBA, just big enough for the text
    pop_from: float = POP_FROM


def load_font(path: Path | None, size: int) -> ImageFont.FreeTypeFont:
    """The font from ``assets/`` if it exists, otherwise a system font."""
    for candidate in (path, *FALLBACK_FONTS):
        if candidate and candidate.is_file():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default(size)


def wrap(text: str, font: ImageFont.FreeTypeFont, max_width: float) -> list[str]:
    """Split ``text`` into lines no wider than ``max_width`` (a single huge word stays whole)."""
    lines: list[str] = []
    for word in text.split():
        candidate = f"{lines[-1]} {word}" if lines else word
        if lines and font.getlength(candidate) <= max_width:
            lines[-1] = candidate
        else:
            lines.append(word)
    return lines


def draw_text(lines: list[str], font: ImageFont.FreeTypeFont) -> Image.Image:
    text = "\n".join(lines)
    stroke = max(2, round(font.size / 12))
    options = {"font": font, "align": "center", "stroke_width": stroke, "spacing": round(font.size * 0.2)}
    left, top, right, bottom = ImageDraw.Draw(Image.new("RGBA", (1, 1))).multiline_textbbox((0, 0), text, **options)
    image = Image.new("RGBA", (int(right - left) + 2, int(bottom - top) + 2), (0, 0, 0, 0))
    ImageDraw.Draw(image).multiline_text(
        (1 - left, 1 - top), text, fill="white", stroke_fill="black", **options
    )
    return image


def build_subtitles(
    script: Script, frame_size: tuple[int, int], font_size: int, font_path: Path | None, fast: bool = False
) -> list[Subtitle]:
    frame_width, frame_height = frame_size
    font = load_font(font_path, max(8, round(font_size * min(frame_width, frame_height) / REFERENCE_SHORT_SIDE)))
    max_width = frame_width * MAX_WIDTH_SHARE
    subtitles = []

    for line in script.lines:
        words = line.text.split()
        if fast:  # a few words at a time
            parts = [wrap(" ".join(words[i : i + FAST_WORDS]), font, max_width) for i in range(0, len(words), FAST_WORDS)]
        else:
            wrapped = wrap(line.text, font, max_width)
            parts = [wrapped[i : i + MAX_LINES] for i in range(0, len(wrapped), MAX_LINES)]
        talking = line.spoken or line.duration  # how long the voice takes to say the line
        start = line.start
        for number, part in enumerate(parts, start=1):
            # Each part gets time in proportion to how many words it has. The last one stays up to the line's end.
            part_words = len(" ".join(part).split())
            end = line.end if number == len(parts) else start + talking * part_words / len(words)
            image = draw_text(part, font)
            if image.width > max_width:  # one very long word
                height = max(1, round(image.height * max_width / image.width))
                image = image.resize((int(max_width), height), Image.Resampling.LANCZOS)
            subtitles.append(Subtitle(start=start, end=end, image=image, pop_from=FAST_POP_FROM if fast else POP_FROM))
            start = end

    return subtitles


def overlay(frame: np.ndarray, subtitles: list[Subtitle], t: float, position: str) -> np.ndarray:
    """``frame`` with the subtitle for time ``t`` drawn on it."""
    active = next((s for s in subtitles if s.start <= t < s.end), None)
    if active is None:
        return frame

    since, left_over = t - active.start, active.end - t
    opacity = min(1.0, since / FADE_SECONDS, left_over / FADE_SECONDS)
    if opacity <= 0:
        return frame

    image = active.image
    if since < POP_SECONDS:
        scale = active.pop_from + (1 - active.pop_from) * since / POP_SECONDS
        image = image.resize(
            (max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.Resampling.BILINEAR
        )
    if opacity < 1:
        image = image.copy()
        image.putalpha(image.getchannel("A").point(lambda a: round(a * opacity)))

    height, width = frame.shape[:2]
    # Keep clear of the edges, where phone apps draw their buttons.
    centre = {"top": 0.15, "center": 0.5, "bottom": 0.80}[position] * height
    canvas = Image.fromarray(frame).copy()
    canvas.paste(image, ((width - image.width) // 2, round(centre - image.height / 2)), image)
    return np.asarray(canvas)
