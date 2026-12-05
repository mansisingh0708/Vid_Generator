"""An ``LLM`` backed by OpenAI's Responses API with strict JSON output.

    llm = OpenAILLM(api_key, "gpt-5-nano")
    plan = llm.generate(system_prompt, request, PlanDraft)

The reply is asked to match the Pydantic schema (strict mode), and the
guardrails still check what it says. Now and then the model adds stray words
after the JSON (seen 2026-12-01: the JSON, a new line, then "(Response Format)");
the JSON at the start is then used and the rest ignored.
"""

import copy
import json
import time
from collections.abc import Callable
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from core.llm import LLMBadOutput
from core.openai_api import OpenAIAPI
from shared.config import LOWEST_REASONING, TEXT_MODEL_PRICES

T = TypeVar("T", bound=BaseModel)

MAX_OUTPUT_TOKENS = 8000  # a 30 s plan is ~1,500 tokens; this only stops runaways


class OpenAILLM:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        reasoning: str | None = None,  # None: the least the model accepts (fastest and cheapest)
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.model = model
        self.reasoning = reasoning or LOWEST_REASONING.get(model, "none")
        # An unknown model is counted at gpt-6-luna's price: only the spend estimate depends on it.
        self.input_price, self.output_price = TEXT_MODEL_PRICES.get(model, TEXT_MODEL_PRICES["gpt-6-luna"])
        self.api = OpenAIAPI(api_key, client=client, sleep=sleep)
        self.spent_usd = 0.0

    def generate(self, system: str, user: str, schema: type[T]) -> T:
        reply = self.api.post("/responses", {
            "model": self.model,
            "instructions": system,
            "input": user,
            "reasoning": {"effort": self.reasoning},
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "text": {"format": {
                "type": "json_schema",
                "name": schema.__name__,
                "strict": True,
                "schema": strict_schema(schema),
            }},
        }).json()
        usage = reply.get("usage") or {}
        self.spent_usd += (
            usage.get("input_tokens", 0) * self.input_price
            + usage.get("output_tokens", 0) * self.output_price
        ) / 1_000_000

        if reply.get("status") == "incomplete":
            reason = (reply.get("incomplete_details") or {}).get("reason", "unknown")
            raise LLMBadOutput(f"The reply was cut off ({reason})")
        text = _output_text(reply)
        try:
            return schema.model_validate_json(text)
        except ValidationError as error:
            leading = _leading_json(text)  # the JSON was fine, but words followed it?
            if leading is not None:
                try:
                    return schema.model_validate(leading)
                except ValidationError:
                    pass
            raise LLMBadOutput(f"Reply did not match {schema.__name__}: {error}") from error


def _leading_json(text: str):
    """The JSON object at the start of ``text``, ignoring anything after it. None if there is none."""
    try:
        value, _ = json.JSONDecoder().raw_decode(text.lstrip())
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _output_text(reply: dict) -> str:
    for item in reply.get("output") or []:
        if item.get("type") != "message":
            continue
        for part in item.get("content") or []:
            if part.get("type") == "refusal":
                raise LLMBadOutput(f"The model refused: {part.get('refusal')}")
            if part.get("type") == "output_text":
                return part.get("text") or ""
    raise LLMBadOutput("The reply had no text")


def strict_schema(model: type[BaseModel]) -> dict:
    """The model's JSON Schema in the form OpenAI's strict mode requires.

    Every object lists all its properties as required and allows no others;
    titles and defaults are dropped.
    """
    schema = copy.deepcopy(model.model_json_schema())

    def fix(node: object) -> None:
        if isinstance(node, list):
            for item in node:
                fix(item)
            return
        if not isinstance(node, dict):
            return
        node.pop("title", None)
        node.pop("default", None)
        properties = node.get("properties")
        if isinstance(properties, dict):
            node["additionalProperties"] = False
            node["required"] = list(properties)
            for field in properties.values():  # the keys are field names: leave them alone
                fix(field)
        for key, value in node.items():
            if key != "properties":
                fix(value)

    fix(schema)
    return schema
