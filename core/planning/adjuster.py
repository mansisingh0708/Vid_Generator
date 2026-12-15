"""Turn "bigger subtitles at the top" into render settings, for Review 3's Adjust.

    settings = read_adjust_request("bigger subtitles", job.render_settings, llm)

The AI may only fill in the fixed fields of RenderSettings. A request that fits
none of them ("make it funnier") raises ValueError saying what can be adjusted.
"""

from typing import Literal

from pydantic import BaseModel, ValidationError

from core.llm import LLM, load_prompt
from core.planning.guardrails import InputRejected, check_input
from shared.schemas import FONTS, MOTIONS, MUSIC_STYLES, TRANSITIONS, RenderSettings

CAN_ADJUST = ("At this stage you can change: subtitle size (32 to 96), subtitle font "
              f"({', '.join(FONTS)}), subtitle position (top, center, bottom), the transition between scenes "
              f"({', '.join(TRANSITIONS)}), how pictures move ({', '.join(MOTIONS)}), fast-paced on or off, "
              f"background music on or off, its style ({', '.join(MUSIC_STYLES)}) and its volume, and the film look "
              "(grain) on or off.")


GAPS_LOUDER = 2.3  # music between voice lines vs under the voice (as the page does it)


class AdjustDraft(BaseModel):
    """What the AI fills in. None means "the user did not ask to change this"."""

    font_size: int | None
    font: Literal[FONTS] | None
    subtitle_position: Literal["bottom", "center", "top"] | None
    transition: Literal[TRANSITIONS] | None
    transition_duration: float | None
    motion: Literal[MOTIONS] | None
    fast_paced: bool | None
    music: bool | None
    music_style: Literal[MUSIC_STYLES] | None = None  # newer than the others: older callers may leave it out
    music_volume: float | None
    film_look: bool | None


def read_adjust_request(text: str, current: RenderSettings, llm: LLM) -> RenderSettings:
    check = check_input(text, llm, kind="feedback")
    if not check.ok:
        raise InputRejected(check.problems)

    message = f'Current settings: {current.model_dump_json()}\nRequest: "{text.strip()}"'
    changes = llm.generate(load_prompt("adjust"), message, AdjustDraft).model_dump(exclude_none=True)
    if not changes:
        raise ValueError(f"I can't do that here. {CAN_ADJUST}")
    if "music_volume" in changes:  # between voice lines the music stays a little louder, as on the page
        changes["music_volume_gaps"] = min(1.0, changes["music_volume"] * GAPS_LOUDER)
    if "music_style" in changes:
        changes.setdefault("music", True)  # "hip-hop music" also means "music on"
    try:
        return RenderSettings.model_validate({**current.model_dump(), **changes})
    except ValidationError:
        raise ValueError(f"That value is out of range. {CAN_ADJUST}") from None
