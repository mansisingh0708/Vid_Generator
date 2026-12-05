"""Signing up, logging in with a JWT, Google, and the page itself.
Free and offline: Google is faked, and tokens are signed with a test secret (tests/conftest.py)."""

import jwt
import pytest
from fastapi.testclient import TestClient

from api import auth
from api.app import create_app
from api.runner import JobRunner
from shared import accounts
from shared.accounts import (AccountError, account_for_token, check_password, create_account, find_account,
                             make_token, remove_account)
from shared.database import DATABASE_FILE
from tests.conftest import TEST_JWT_SECRET


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(JobRunner(tmp_path, preview=True), login=True))


def sign_up(client, email="sam@example.com", password="a long password"):
    return client.post("/api/auth/signup", json={"email": email, "password": password, "name": "Sam"})


# ── The whole way in ───────────────────────────────────────────────────────


def test_sign_up_logs_in_at_once_then_log_out(client):
    response = sign_up(client)
    assert response.status_code == 200 and response.json()["email"] == "sam@example.com"
    assert client.cookies.get(auth.SESSION_COOKIE)  # the browser is now logged in
    me = client.get("/api/me").json()
    assert (me["email"], me["name"], me["login"], me["credits"]) == ("sam@example.com", "Sam", True, 0)
    assert client.post("/api/jobs", json={"prompt": "a fox"}).status_code == 201  # free mode: no credits needed

    client.post("/api/auth/logout")
    assert client.get("/api/me").status_code == 401


def test_log_in_with_the_password(client):
    sign_up(client)
    client.cookies.clear()
    assert client.get("/api/me").status_code == 401
    response = client.post("/api/auth/login", json={"email": "SAM@example.com", "password": "a long password"})
    assert response.status_code == 200 and client.get("/api/me").json()["email"] == "sam@example.com"


def test_a_wrong_password_or_unknown_email_gets_the_same_answer(client):
    sign_up(client)
    client.cookies.clear()
    wrong = client.post("/api/auth/login", json={"email": "sam@example.com", "password": "not the password"})
    unknown = client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "a long password"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()  # nothing tells which emails have accounts


def test_signing_up_twice_with_one_email_is_refused(client):
    assert sign_up(client).status_code == 200
    again = sign_up(client, email="Sam@Example.com")  # emails ignore case
    assert again.status_code == 400 and "already" in again.json()["detail"]


def test_sign_up_checks_the_email_and_password(client):
    assert sign_up(client, email="not-an-email").status_code == 400
    assert sign_up(client, password="short").status_code == 400


def test_a_script_can_send_the_token_as_a_bearer_header(client, tmp_path):
    create_account(tmp_path, "sam@example.com", "a long password")
    headers = {"Authorization": f"Bearer {make_token('sam@example.com')}"}
    assert client.get("/api/me", headers=headers).json()["email"] == "sam@example.com"


def test_too_many_tries_from_one_address_are_slowed_down(client):
    codes = [client.post("/api/auth/login", json={"email": "x@example.com", "password": "whatever1"}).status_code
             for _ in range(22)]
    assert codes[0] == 401 and codes[-1] == 429


# ── The token (JWT) ────────────────────────────────────────────────────────


def test_the_token_is_a_jwt_signed_with_the_secret(tmp_path):
    token = make_token("Sam@Example.com")
    payload = jwt.decode(token, TEST_JWT_SECRET, algorithms=["HS256"])
    assert payload["sub"] == "sam@example.com" and payload["exp"] > payload["iat"]


def test_a_forged_expired_or_orphan_token_does_not_work(tmp_path):
    create_account(tmp_path, "sam@example.com", "a long password")
    good = make_token("sam@example.com")
    assert account_for_token(tmp_path, good).email == "sam@example.com"

    forged = jwt.encode({"sub": "sam@example.com", "exp": 9_999_999_999}, "someone else's secret, long enough for HS256 signing", algorithm="HS256")
    expired = make_token("sam@example.com", days=-1)
    header, payload, signature = good.split(".")
    tampered = f"{header}.{payload[:-2]}xx.{signature}"  # a changed payload no longer matches its signature
    for bad in (forged, expired, tampered, "not a token", ""):
        assert account_for_token(tmp_path, bad) is None

    remove_account(tmp_path, "sam@example.com")
    assert account_for_token(tmp_path, good) is None  # the account is gone, so its tokens stop working


def test_without_a_long_secret_no_token_is_made(monkeypatch):
    monkeypatch.undo()  # the real jwt_secret(), reading settings
    monkeypatch.setattr(accounts, "get_settings", lambda: type("S", (), {"jwt_secret": "short"})())
    with pytest.raises(Exception, match="JWT_SECRET"):
        make_token("sam@example.com")


# ── Google ─────────────────────────────────────────────────────────────────


def google_is_set_up(monkeypatch, person: dict) -> None:
    monkeypatch.setattr(auth, "google_ready", lambda: True)
    monkeypatch.setattr(auth, "google_user_from_code", lambda code: person)


def test_google_login_makes_an_account(client, tmp_path, monkeypatch):
    google_is_set_up(monkeypatch, {"sub": "g-123", "email": "Kim@Gmail.com", "email_verified": True, "name": "Kim"})
    client.cookies.set(auth.STATE_COOKIE, "the-state", path="/api/auth")
    response = client.get("/api/auth/google/callback?code=abc&state=the-state", follow_redirects=False)
    assert response.status_code == 303 and response.headers["location"].endswith("/")
    assert client.get("/api/me").json()["email"] == "kim@gmail.com"
    account = find_account(tmp_path, "kim@gmail.com")
    assert account.has_google and not account.has_password and account.credits == 0


def test_google_joins_an_email_account_with_the_same_address(client, tmp_path, monkeypatch):
    sign_up(client)
    client.cookies.clear()
    google_is_set_up(monkeypatch, {"sub": "g-9", "email": "sam@example.com", "email_verified": True, "name": "S"})
    client.cookies.set(auth.STATE_COOKIE, "s", path="/api/auth")
    client.get("/api/auth/google/callback?code=abc&state=s", follow_redirects=False)
    account = find_account(tmp_path, "sam@example.com")
    assert account.has_google and account.has_password


def test_google_login_with_the_wrong_state_or_an_unverified_email_is_refused(client, monkeypatch):
    google_is_set_up(monkeypatch, {"sub": "g-1", "email": "a@example.com", "email_verified": False})
    client.cookies.set(auth.STATE_COOKIE, "right", path="/api/auth")
    wrong_state = client.get("/api/auth/google/callback?code=abc&state=wrong", follow_redirects=False)
    unverified = client.get("/api/auth/google/callback?code=abc&state=right", follow_redirects=False)
    assert wrong_state.headers["location"].endswith("login_error=google")
    assert unverified.headers["location"].endswith("login_error=google_email")
    assert client.get("/api/me").status_code == 401


def test_google_button_only_when_it_is_set_up(client, monkeypatch):
    options = client.get("/api/auth/options").json()
    assert options == {"login": True, "google": False}
    assert client.get("/api/auth/google", follow_redirects=False).status_code == 404
    monkeypatch.setattr(auth, "google_ready", lambda: True)
    start = client.get("/api/auth/google", follow_redirects=False)
    assert start.headers["location"].startswith(auth.GOOGLE_LOGIN_PAGE)
    assert auth.STATE_COOKIE in start.headers["set-cookie"]


# ── Accounts ───────────────────────────────────────────────────────────────


def test_the_password_is_never_saved_as_itself(tmp_path):
    create_account(tmp_path, "sam@example.com", "my secret password")
    saved = (tmp_path / DATABASE_FILE).read_bytes()
    assert b"my secret password" not in saved
    assert check_password(tmp_path, "sam@example.com", "my secret password")
    assert check_password(tmp_path, "sam@example.com", "My secret password") is None


def test_new_accounts_start_with_no_credits(tmp_path):
    assert create_account(tmp_path, "sam@example.com", "a long password").credits == 0


def test_the_same_email_cannot_be_used_twice(tmp_path):
    create_account(tmp_path, "sam@example.com", "a long password")
    with pytest.raises(AccountError):
        accounts.create_account(tmp_path, "SAM@example.com", "another password")


# ── The page ───────────────────────────────────────────────────────────────


def test_the_server_serves_the_page(client):
    page = client.get("/")
    assert page.status_code == 200 and "CineMorph" in page.text
    assert client.get("/app.js").status_code == 200 and client.get("/style.css").status_code == 200
