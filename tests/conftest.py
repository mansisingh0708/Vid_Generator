"""Shared test set-up: login tokens are signed with a test secret, whatever is in .env."""

import pytest

from core.planning import guardrails
from shared import accounts

TEST_JWT_SECRET = "test-secret-for-signing-login-tokens-only-in-tests"


@pytest.fixture(autouse=True)
def test_jwt_secret(monkeypatch):
    monkeypatch.setattr(accounts, "jwt_secret", lambda: TEST_JWT_SECRET)


@pytest.fixture(autouse=True)
def usual_voice_pace(monkeypatch):
    """Word counts as for OpenAI's voice, whatever TTS_PROVIDER .env chooses (tests/test_fallbacks.py tests the pace)."""
    monkeypatch.setattr(guardrails, "voice_pace", lambda advert=False: 1.0)
