"""Shared test set-up: login tokens are signed with a test secret, whatever is in .env."""

import pytest

from shared import accounts

TEST_JWT_SECRET = "test-secret-for-signing-login-tokens-only-in-tests"


@pytest.fixture(autouse=True)
def test_jwt_secret(monkeypatch):
    monkeypatch.setattr(accounts, "jwt_secret", lambda: TEST_JWT_SECRET)
