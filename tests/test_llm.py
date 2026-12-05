import pytest
from google.genai import errors

from core.llm import call_with_retries, load_prompt


def api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"message": "test", "status": "TEST"}})


class Flaky:
    """Fails with the given errors, then returns "ok"."""

    def __init__(self, *failures):
        self.failures = list(failures)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return "ok"


def test_load_prompt_reads_the_prompts_folder():
    for name in ("planner", "script_writer", "input_check"):
        assert len(load_prompt(name)) > 100


def test_load_prompt_missing_name():
    with pytest.raises(FileNotFoundError, match="nope"):
        load_prompt("nope")


def test_retries_rate_limits_and_server_errors():
    waits = []
    call = Flaky(api_error(429), api_error(503))
    assert call_with_retries(call, sleep=waits.append) == "ok"
    assert call.calls == 3
    assert waits == [5, 10]


def test_gives_up_after_four_retries():
    waits = []
    call = Flaky(*[api_error(503)] * 5)
    with pytest.raises(errors.APIError):
        call_with_retries(call, sleep=waits.append)
    assert call.calls == 5
    assert waits == [5, 10, 20, 40]


def test_does_not_retry_client_errors():
    call = Flaky(api_error(400))
    with pytest.raises(errors.APIError):
        call_with_retries(call, sleep=lambda _: None)
    assert call.calls == 1
