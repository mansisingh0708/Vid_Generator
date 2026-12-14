"""The ``LLM`` interface, the Gemini version of it, and ``default_llm()``.

Everything else asks for an ``LLM`` (anything with a ``generate`` method), so
tests can pass in a fake and never need an API key. The OpenAI version is in
core/openai_llm.py; LLM_PROVIDER in .env picks which one ``default_llm()`` returns.
"""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, TypeVar

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from core.media.providers import ProviderError
from shared.config import PROJECT_ROOT, RATE_LIMIT_BACKOFF_SECONDS, get_settings
T = TypeVar("T", bound=BaseModel)

# What an AI service raises when it cannot answer at all: OpenAI refused the request (e.g. "flagged"),
# the network or a timeout failed, or Gemini sent an error. Busy services were already retried.
SERVICE_ERRORS = (ProviderError, httpx.HTTPError, errors.APIError)

PROMPTS_DIR = PROJECT_ROOT / "prompts"
TRANSIENT_RETRY_WAITS = RATE_LIMIT_BACKOFF_SECONDS  # 5, 10, 20, 40 s: Gemini's "high demand" 503s can last a minute

class LLMBadOutput(Exception):
    """The model replied, but not in the shape we asked for."""

class LLM(Protocol):
    def generate(self, system: str, user: str, schema: type[T]) -> T:
        """Ask the model and return its reply parsed into ``schema``."""
        ...

def call_with_retries(call: Callable[[], T], sleep: Callable[[float], None] = time.sleep) -> T:
    """Run ``call``, retrying on rate limits (429) and server errors (5xx)."""
    for wait in TRANSIENT_RETRY_WAITS:
        try:
            return call()
        except errors.APIError as error:
            if not _is_transient(error):
                raise
            sleep(wait)
    return call()  # last try: let any error reach the caller


def _is_transient(error: errors.APIError) -> bool:
    return error.code == 429 or error.code >= 500


class GeminiLLM:
    def __init__(self, api_key: str, model: str):
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def generate(self, system: str, user: str, schema: type[T]) -> T:
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_schema=schema,
        )
        response = call_with_retries(
            lambda: self.client.models.generate_content(model=self.model, contents=user, config=config)
        )
        try:
            return schema.model_validate_json(response.text or "")
        except ValidationError as error:
            raise LLMBadOutput(f"Reply did not match {schema.__name__}: {error}") from error


def default_llm() -> LLM:
    """The model chosen by LLM_PROVIDER in .env (see shared/config.py)."""
    settings = get_settings()
    if settings.llm_provider == "openai":
        from core.openai_llm import OpenAILLM  # imported here: it imports this module
        return OpenAILLM(settings.require_openai_key(), settings.openai_text_model)
    return GeminiLLM(api_key=settings.require_gemini_key(), model=settings.planner_model)


def load_prompt(name: str, prompts_dir: Path = PROMPTS_DIR) -> str:
    """Read a system prompt, e.g. ``load_prompt("planner")`` reads prompts/planner.md."""
    path = prompts_dir / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"No prompt named {name!r} (looked for {path})")
    return path.read_text(encoding="utf-8")
