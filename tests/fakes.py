"""Test doubles, so tests never call a real AI."""

from dataclasses import dataclass, field

from pydantic import BaseModel

from core.planning.guardrails import InputVerdict

SAFE = InputVerdict(is_safe=True, is_injection=False, is_video_request=True, reason="Looks fine.")


@dataclass
class Call:
    system: str
    user: str
    schema: type


@dataclass
class FakeLLM:
    """Returns ``replies`` one per call, in order. An Exception in the list is raised.

    Input checks (schema ``InputVerdict``) don't use the list: they always get
    ``verdict``, so tests only need to script the replies they care about.
    """

    replies: list[BaseModel | Exception] = field(default_factory=list)
    verdict: InputVerdict = field(default_factory=lambda: SAFE)
    calls: list[Call] = field(default_factory=list)

    def generate(self, system, user, schema):
        self.calls.append(Call(system, user, schema))
        if schema is InputVerdict:
            return self.verdict
        if not self.replies:
            raise AssertionError(f"FakeLLM ran out of replies (asked for {schema.__name__})")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def calls_for(self, schema: type) -> list[Call]:
        return [call for call in self.calls if call.schema is schema]


def silence(seconds: float, sample_rate: int = 24000) -> bytes:
    """``seconds`` of 16-bit mono silence."""
    return bytes(round(seconds * sample_rate) * 2)


@dataclass
class FakeTTS:
    """Returns silent audio of the given lengths (in seconds), one per call."""

    durations: list[float]
    spoken: list[str] = field(default_factory=list)  # the texts it was asked to say
    styles: list[str | None] = field(default_factory=list)  # how it was asked to sound

    def speak(self, text, voice, style=None):
        self.spoken.append(text)
        self.styles.append(style)
        if not self.durations:
            raise AssertionError("FakeTTS ran out of durations")
        return silence(self.durations.pop(0)), 24000
