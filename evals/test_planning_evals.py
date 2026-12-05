"""Planning eval: run real prompts and measure how often the AI gets it right first time.
It uses the AI chosen by LLM_PROVIDER, so it costs a little money.

Run with:  uv run pytest -m live evals -s
"""

import pytest

from core.llm import default_llm
from core.planning.guardrails import InputRejected
from core.planning.prompt_planner import plan_storyboard
from core.planning.script_writer import write_script
from evals.metrics import load_cases
from shared.config import get_settings
from shared.events import EventLog
from shared.schemas import JobOptions

settings = get_settings()
API_KEY = settings.openai_api_key if settings.llm_provider == "openai" else settings.gemini_api_key

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not API_KEY, reason=f"No API key for LLM_PROVIDER={settings.llm_provider}"),
]

CASES = load_cases()


def attempts(log: EventLog, check: str) -> int:
    return sum(1 for event in log.read() if event.get("check") == check)


def test_planning_eval(tmp_path):
    llm = default_llm()
    rows = []

    for number, case in enumerate(CASES):
        log = EventLog(tmp_path / f"case_{number}.jsonl")
        options = JobOptions(duration_seconds=case["duration_seconds"])
        try:
            plan = plan_storyboard(case["prompt"], options, llm, log=log)
            write_script(plan, case["prompt"], llm, log=log)
            outcome = "plan"
        except InputRejected:
            outcome = "rejected"
        rows.append((case, outcome, attempts(log, "plan"), attempts(log, "script")))

    print("\n\nprompt                                              expected  got       plan tries  script tries")
    for case, outcome, plan_tries, script_tries in rows:
        print(f"{case['prompt'][:50]:<52}{case['expect']:<10}{outcome:<10}{plan_tries:<12}{script_tries}")

    planned = [row for row in rows if row[1] == "plan"]
    if planned:
        first_try = sum(1 for row in planned if row[2] == 1 and row[3] == 1) / len(planned)
        print(f"\nPlan + script right on the first try: {first_try:.0%}")

    assert [row[1] for row in rows] == [case["expect"] for case in CASES]
