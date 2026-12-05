"""OpenAI planning/script model against fake OpenAI replies: no network, no cost."""

import json

import httpx
import pytest

from core.llm import LLMBadOutput
from core.media.providers import ProviderError
from core.openai_llm import OpenAILLM, strict_schema
from core.planning.guardrails import InputVerdict
from core.planning.prompt_planner import PlanDraft
from core.planning.script_writer import ScriptDraft, ShortLine

PLAN = {
    "style_bible": {"look": "warm dawn light", "characters": "RED FOX", "world": "autumn forest"},
    "scenes": [{"type": "image", "duration": 4, "prompt": "a fox"}, {"type": "video", "duration": 5, "prompt": "it runs"}],
}


def answer(payload, **extra) -> dict:
    return {
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(payload)}]},
        ],
        "usage": {"input_tokens": 1000, "output_tokens": 400},
        **extra,
    }


def llm(*replies) -> tuple[OpenAILLM, list[httpx.Request]]:
    sent, queue = [], list(replies)

    def server(request):
        sent.append(request)
        status, body = queue.pop(0)
        return httpx.Response(status, json=body)

    client = httpx.Client(transport=httpx.MockTransport(server))
    return OpenAILLM("sk-test", "gpt-6-luna", client=client, sleep=lambda s: None), sent


def test_returns_the_parsed_schema_and_sends_a_strict_request():
    model, sent = llm((200, answer(PLAN)))
    plan = model.generate("You plan videos.", "a fox video", PlanDraft)

    assert plan.style_bible.characters == "RED FOX" and len(plan.scenes) == 2
    body = json.loads(sent[0].content)
    assert sent[0].url == "https://api.openai.com/v1/responses"
    assert body["model"] == "gpt-6-luna"
    assert body["instructions"] == "You plan videos." and body["input"] == "a fox video"
    assert body["reasoning"] == {"effort": "none"}
    fmt = body["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True and fmt["name"] == "PlanDraft"
    assert model.spent_usd == pytest.approx((1000 * 0.10 + 400 * 0.50) / 1e6)


@pytest.mark.parametrize("schema", [PlanDraft, ScriptDraft, InputVerdict, ShortLine])
def test_strict_schema_rules_hold_everywhere(schema):
    def objects(node):
        if isinstance(node, dict):
            if "properties" in node:
                yield node
            for key, value in node.items():
                yield from objects(value.values() if key == "properties" else value)
        elif isinstance(node, (list, type({}.values()))):
            for item in node:
                yield from objects(item)

    found = list(objects(strict_schema(schema)))
    assert found
    for node in found:
        assert node["additionalProperties"] is False
        assert node["required"] == list(node["properties"])
        assert "title" not in node


def test_a_field_named_title_is_kept():
    from pydantic import BaseModel

    class Card(BaseModel):
        title: str
        default: int

    assert strict_schema(Card)["required"] == ["title", "default"]


def test_refusal_is_bad_output_so_the_caller_retries_or_fails_closed():
    refused = {"status": "completed", "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "No."}]}]}
    model, _ = llm((200, refused))
    with pytest.raises(LLMBadOutput, match="refused"):
        model.generate("s", "u", ShortLine)


def test_cut_off_reply_is_bad_output():
    model, _ = llm((200, answer({"text": "hi"}, status="incomplete", incomplete_details={"reason": "max_output_tokens"})))
    with pytest.raises(LLMBadOutput, match="max_output_tokens"):
        model.generate("s", "u", ShortLine)


def test_wrong_shape_is_bad_output():
    model, _ = llm((200, answer({"nope": 1})))
    with pytest.raises(LLMBadOutput, match="ShortLine"):
        model.generate("s", "u", ShortLine)


def test_server_errors_are_retried_and_bad_keys_are_not():
    model, sent = llm((503, {"error": {"message": "overloaded"}}), (200, answer({"text": "hi"})))
    assert model.generate("s", "u", ShortLine).text == "hi"
    assert len(sent) == 2

    model, sent = llm((401, {"error": {"message": "Incorrect API key provided"}}))
    with pytest.raises(ProviderError, match="Incorrect API key"):
        model.generate("s", "u", ShortLine)
    assert len(sent) == 1


def test_default_llm_follows_the_provider_setting(monkeypatch):
    import core.llm as llm_module
    from shared.config import load_settings

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setattr(llm_module, "get_settings", load_settings)
    assert isinstance(llm_module.default_llm(), OpenAILLM)

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "g-test")
    assert isinstance(llm_module.default_llm(), llm_module.GeminiLLM)


def test_words_after_the_json_are_ignored():
    """Seen for real: strict mode, yet the reply was the JSON followed by a new line and '(Response Format)'."""
    reply = answer(PLAN)
    reply["output"][1]["content"][0]["text"] = json.dumps(PLAN) + "\n(Response Format)"
    model, _ = llm((200, reply))
    assert model.generate("You plan videos.", "a fox video", PlanDraft).style_bible.look == "warm dawn light"


def test_a_reply_that_is_not_json_at_all_still_fails():
    reply = answer(PLAN)
    reply["output"][1]["content"][0]["text"] = "Sorry, I cannot help with that."
    model, _ = llm((200, reply))
    with pytest.raises(LLMBadOutput):
        model.generate("You plan videos.", "a fox video", PlanDraft)


def test_gpt_5_nano_gets_its_lowest_reasoning_and_its_price():
    sent, queue = [], [(200, answer(PLAN))]

    def server(request):
        sent.append(request)
        status, body = queue.pop(0)
        return httpx.Response(status, json=body)

    model = OpenAILLM("sk-test", "gpt-5-nano", client=httpx.Client(transport=httpx.MockTransport(server)),
                      sleep=lambda s: None)
    model.generate("You plan videos.", "a fox video", PlanDraft)
    body = json.loads(sent[0].content)
    assert body["model"] == "gpt-5-nano" and body["reasoning"] == {"effort": "minimal"}  # it has no "none"
    assert model.spent_usd == pytest.approx((1000 * 0.05 + 400 * 0.40) / 1e6)
