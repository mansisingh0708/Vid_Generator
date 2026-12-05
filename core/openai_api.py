"""The one place that sends requests to OpenAI (text, images and voice use it).

    api = OpenAIAPI(api_key)
    reply = api.post("/images/generations", {...})   # an httpx.Response with status 200

Rate limits and server hiccups are retried (5, 10, 20, 40 s). Anything else,
including running out of quota, raises ``ProviderError`` with OpenAI's reason.
A timeout is not retried: OpenAI may already have done (and billed) the work.
"""

import time
from collections.abc import Callable

import httpx

from core.media.providers import ProviderError
from shared.config import RATE_LIMIT_BACKOFF_SECONDS

API = "https://api.openai.com/v1"
RETRY_STATUSES = {429, 500, 502, 503}


class OpenAIAPI:
    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 120,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.client = client or httpx.Client(timeout=timeout)
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._sleep = sleep

    def post(self, path: str, body: dict) -> httpx.Response:
        for wait in (*RATE_LIMIT_BACKOFF_SECONDS, None):
            response = self.client.post(f"{API}{path}", json=body, headers=self._headers)
            if response.status_code == 200:
                return response
            if response.status_code in RETRY_STATUSES and not _out_of_money(response) and wait is not None:
                self._sleep(wait)
                continue
            raise ProviderError(f"OpenAI request to {path} failed ({response.status_code}): {_message(response)}")
        raise AssertionError("unreachable")

    def check_model(self, model: str) -> None:
        """Make sure the key works and can use ``model``. Free: nothing is generated."""
        response = self.client.get(f"{API}/models/{model}", headers=self._headers)
        if response.status_code != 200:
            raise ProviderError(f"OpenAI cannot use {model} ({response.status_code}): {_message(response)}")


def _error(response: httpx.Response) -> dict:
    try:
        return response.json().get("error") or {}
    except (ValueError, AttributeError):
        return {}


def _out_of_money(response: httpx.Response) -> bool:
    # OpenAI uses 429 both for "slow down" and "no credit left"; only the first is worth retrying.
    return _error(response).get("code") == "insufficient_quota"


def _message(response: httpx.Response) -> str:
    return _error(response).get("message") or response.text[:300] or "no details"
