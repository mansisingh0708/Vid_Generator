"""Write the timed narration for an approved plan.

    script = write_script(plan, "a space adventure", llm)

The AI writes only the *words* of each line. Code works out the start and end
times from the scene durations, so timing can never drift from the plan.
"""

from pydantic import BaseModel, ValidationError

from core.llm import LLM, LLMBadOutput, load_prompt
from core.planning.guardrails import GuardrailFailed, check_script, retry_note, scene_times, word_range
from shared import config
from shared.events import EventLog
from shared.schemas import Plan, Script, ScriptLine


# What the AI fills in: just the words, one line per scene.
class LineDraft(BaseModel):
    scene_index: int
    text: str
    stress: list[str] = []  # an advert: 1 to 3 words of the line the narrator punches (empty for a story)


class ScriptDraft(BaseModel):
    lines: list[LineDraft]


def write_script(plan: Plan, prompt: str, llm: LLM, *, log: EventLog | None = None) -> Script:
    system = load_prompt("advert_script" if plan.advert else "script_writer")
    request = _request_message(plan, prompt)
    problems: list[str] = []
    script = None

    for attempt in range(1, config.MAX_GUARDRAIL_RETRIES + 1):
        message = request + retry_note(problems)
        try:
            script = _to_script(llm.generate(system, message, ScriptDraft), plan)
            problems = check_script(script, plan).problems
        except (LLMBadOutput, ValidationError, ValueError) as error:
            script = None
            problems = [f"Your answer was not a valid script: {error}"]

        if log:
            log.log("guardrail", check="script", attempt=attempt, ok=not problems, problems=problems)
        if not problems:
            return script

    # Models often overshoot a word limit by a word or two, most of all in short
    # scenes (2 s: 3–4 words). Rather than fail the whole job, shorten just the
    # lines that are too long; the user can still rewrite any line at review 3.
    repaired = _shorten_long_lines(script, plan, llm) if script else None
    if repaired and check_script(repaired, plan).ok:
        if log:
            log.log("guardrail", check="script", attempt="repair", ok=True, problems=[])
        return repaired
    raise GuardrailFailed("Script writing", problems)


def _shorten_long_lines(script: Script, plan: Plan, llm: LLM) -> Script:
    lines = []
    for line, scene in zip(script.lines, plan.segments):
        least, most = word_range(scene.duration, plan.advert)
        if len(line.text.split()) > most:
            try:
                text = shorten_line(line.text, most, llm, min_words=least)
            except LLMBadOutput:
                text = cut_to_words(line.text, most, least)  # the AI missed the limit again: code makes it fit
            line = line.model_copy(update={"text": text})
        lines.append(line)
    return Script(lines=lines)


# Words a line should not end on: "the robot studies a." sounds broken.
_LOOSE_ENDS = {"a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "with", "for", "from",
               "by", "its", "his", "her", "their", "our", "my", "your", "as", "into", "onto", "that", "this"}


def cut_to_words(text: str, max_words: int, min_words: int = 1) -> str:
    """The last resort for a line that is too long: keep its first ``max_words`` words,
    then drop small words left hanging at the end (but keep at least ``min_words``).
    cut_to_words("A sunlit studio, a tiny robot studies a canvas", 7) == "A sunlit studio, a tiny robot studies." """
    words = text.split()[:max_words]
    while len(words) > max(1, min_words) and words[-1].lower().strip(",;:-–—") in _LOOSE_ENDS:
        words.pop()
    line = " ".join(words).rstrip(",;:-–— ")
    return line if line.endswith((".", "!", "?")) else line + "."


class SceneChange(BaseModel):
    """What the AI fills in when the user asks to redo a scene."""

    changes_action: bool  # True: something different happens. False: it only looks different
    new_description: str
    new_line: str


def rewrite_scene(plan: Plan, script: Script, scene_index: int, feedback: str, llm: LLM) -> tuple[str, str] | None:
    """If the feedback changes what HAPPENS in a scene, return (new description, new narration
    line), so the narrator never describes something that is gone. None if only the look changes."""
    segment = plan.segment(scene_index)
    old_line = next(line for line in script.lines if line.scene_index == scene_index)
    low, high = word_range(segment.duration, plan.advert)
    request = (f'Scene description: "{segment.prompt}"\n'
               f'Narration: "{old_line.text}"\n'
               f'Feedback: "{feedback}"\n'
               f"A new narration line must have {low}–{high} words.")
    problems: list[str] = []
    description, line = "", ""

    for _ in range(config.MAX_GUARDRAIL_RETRIES):
        change = llm.generate(load_prompt("scene_rewrite"), request + retry_note(problems), SceneChange)
        if not change.changes_action:
            return None
        description, line = change.new_description.strip(), " ".join(change.new_line.split())
        words = len(line.split())
        if description and low <= words <= high:
            return description, line
        problems = [f"Give a description, and a narration line of {low}–{high} words (you wrote {words})."]
    # The AI kept missing the word count. The user's change must still happen, so code makes it fit:
    # a long line is cut, a short one is kept (a little quiet at the end of a scene is fine).
    if not description:
        return None  # no new description: only the picture changes, the words stay
    if not line:
        line = old_line.text
    return description, cut_to_words(line, high, low) if len(line.split()) > high else line


class NewLine(BaseModel):
    text: str


def change_line(plan: Plan, script: Script, scene_index: int, note: str, llm: LLM) -> str:
    """The user's note on one narration line, e.g. "calmer" or the exact words to say,
    becomes a new line written by the AI that fits the scene's word limit."""
    segment = plan.segment(scene_index)
    old_line = next(line for line in script.lines if line.scene_index == scene_index)
    low, high = word_range(segment.duration, plan.advert)
    request = (f'Scene: "{segment.prompt}"\n'
               f'Narration now: "{old_line.text}"\n'
               f'The user\'s note: "{note}"\n'
               f"The new line must have {low}–{high} words.")
    problems: list[str] = []
    line = ""
    for _ in range(config.MAX_GUARDRAIL_RETRIES):
        line = " ".join(llm.generate(load_prompt("narration_change"), request + retry_note(problems), NewLine).text.split())
        words = len(line.split())
        if low <= words <= high:
            return line
        problems = [f"Your line has {words} words; write {low}–{high}."]
    if len(line.split()) > high:
        return cut_to_words(line, high, low)  # too long even now: code makes it fit
    if line:
        return line  # a little short: fine (the scene ends with a moment of music)
    raise GuardrailFailed(f"Changing the narration of scene {scene_index}", problems)


class ShortLine(BaseModel):
    text: str


SHORTEN_ATTEMPTS = 2  # models often miss an exact word limit by one on the first try


def shorten_line(text: str, max_words: int, llm: LLM, min_words: int = 1) -> str:
    """Rewrite a narration line with ``min_words``–``max_words`` words, keeping its meaning.

    Used when a line is too long for its scene: in the script, or after re-voicing.
    """
    limit = f"{min_words}–{max_words} words" if min_words > 1 else f"at most {max_words} words"
    message = f'Shorten this narration line to {limit}. Keep its meaning and tone.\n\nLine: "{text}"'
    for _ in range(SHORTEN_ATTEMPTS):
        shorter = llm.generate(load_prompt("script_writer"), message, ShortLine).text.strip()
        words = len(shorter.split())
        if max(1, min_words) <= words <= max_words:
            return shorter
        message += f'\n\nYour answer "{shorter}" has {words} words. Use {limit}.'
    raise LLMBadOutput(f"Shortened line has {words} words; it must have {limit}")


def _to_script(draft: ScriptDraft, plan: Plan) -> Script:
    times = scene_times(plan)
    lines = []
    for line in draft.lines:
        if not 1 <= line.scene_index <= len(times):
            raise ValueError(f"there is no scene {line.scene_index}")
        start, end = times[line.scene_index - 1]
        lines.append(ScriptLine(scene_index=line.scene_index, start=start, end=end, text=line.text.strip(),
                                stress=[word.strip() for word in line.stress if word.strip()][:3]))
    return Script(lines=lines)


def _request_message(plan: Plan, prompt: str) -> str:
    parts = [
        f'Video request: "{prompt}"',
        "",
        "Write exactly one narration line for each scene below, in order.",
        "The word limits are strict: the line must be spoken within the scene's duration.",
        "",
    ]
    for scene in plan.segments:
        low, high = word_range(scene.duration, plan.advert)
        parts.append(
            f"Scene {scene.index} ({scene.type.value.upper()}, {scene.duration:g} s, "
            f"write {low}–{high} words): {scene.prompt}"
        )
    return "\n".join(parts)
