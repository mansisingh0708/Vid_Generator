"""Signing up and logging in (used when login is on).

    GET  /api/auth/options          which ways to log in the page should show
    POST /api/auth/signup           {"email", "password", "name"}: makes the account and logs in
    POST /api/auth/login            {"email", "password"}: if right, logs in
    POST /api/auth/logout
    GET  /api/auth/google           sends the browser to Google's "choose an account" page...
    GET  /api/auth/google/callback  ...and Google sends it back here: logged in

How "logged in" works: the browser gets a cookie named cinemorph_session that
holds a JWT login token (shared/accounts.py, make_token). The browser sends it
with every request by itself. The cookie is HttpOnly (the page's JavaScript
cannot read it, so a bad script cannot steal it) and SameSite=Lax (other
websites cannot make your browser use it to post to this one).

Scripts and the load test send the same token as "Authorization: Bearer <token>"
(scripts/add_user.py --token prints one).

Google login, in short (it is the standard "OAuth" flow):
1. We send the browser to Google with our app's ID and a random "state" word,
   which we also put in a short-lived cookie.
2. The person picks their Google account. Google sends the browser back to
   /api/auth/google/callback with a one-time "code" and the same state word.
3. We check the state word matches the cookie (so nobody can slip someone else
   into our login), then swap the code for the person's email and name, asking
   Google directly from the server with our app's secret.
"""

import secrets
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from shared import metrics
from shared.accounts import (AccountError, account_for_token, check_password, create_account, google_account,
                             make_token)
from shared.config import AUTH_REQUESTS_PER_MINUTE, SESSION_DAYS, get_settings

SESSION_COOKIE = "cinemorph_session"
STATE_COOKIE = "cinemorph_google_state"
GOOGLE_LOGIN_PAGE = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN = "https://oauth2.googleapis.com/token"
GOOGLE_USER_INFO = "https://openidconnect.googleapis.com/v1/userinfo"

router = APIRouter(prefix="/api/auth")


class SignUp(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)
    name: str = Field("", max_length=60)


class LogIn(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(max_length=200)


@router.get("/options")
def options(request: Request) -> dict:
    """What the log-in screen should show."""
    return {"login": request.app.state.login, "google": google_ready()}


@router.post("/signup")
def signup(body: SignUp, request: Request, response: Response) -> dict:
    _slow_down(request)
    try:
        account = create_account(_jobs_dir(request), body.email, body.password, body.name)
    except AccountError as error:
        raise HTTPException(400, str(error)) from error
    _log_in(response, account.email)
    return {"name": account.name, "email": account.email}


@router.post("/login")
def login(body: LogIn, request: Request, response: Response) -> dict:
    _slow_down(request)
    account = check_password(_jobs_dir(request), body.email, body.password)
    if account is None:
        metrics.REFUSED.labels("login").inc()
        raise HTTPException(401, "Wrong email or password.")
    _log_in(response, account.email)
    return {"name": account.name, "email": account.email}


@router.post("/logout")
def logout(response: Response) -> dict:
    # The token itself stays valid until it expires; without the cookie the browser no longer has it.
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"message": "Logged out."}


@router.get("/google")
def google_start() -> RedirectResponse:
    settings = get_settings()
    if not google_ready():
        raise HTTPException(404, "Google login is not set up (GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET).")
    state = secrets.token_urlsafe(16)
    query = urlencode({"client_id": settings.google_client_id, "redirect_uri": google_return_address(),
                       "response_type": "code", "scope": "openid email profile", "state": state,
                       "prompt": "select_account"})
    response = RedirectResponse(f"{GOOGLE_LOGIN_PAGE}?{query}", status_code=303)
    response.set_cookie(STATE_COOKIE, state, max_age=600, httponly=True, samesite="lax",
                        secure=_secure(), path="/api/auth")
    return response


@router.get("/google/callback")
def google_callback(request: Request, code: str = "", state: str = "", error: str = "") -> RedirectResponse:
    home = get_settings().public_url
    expected = request.cookies.get(STATE_COOKIE, "")
    if error or not code or not expected or not secrets.compare_digest(state, expected):
        return RedirectResponse(f"{home}/?login_error=google", status_code=303)
    try:
        person = google_user_from_code(code)
    except httpx.HTTPError:
        return RedirectResponse(f"{home}/?login_error=google", status_code=303)
    if not person.get("email_verified") or not person.get("email"):
        return RedirectResponse(f"{home}/?login_error=google_email", status_code=303)

    account = google_account(_jobs_dir(request), person["sub"], person["email"], person.get("name", ""))
    response = RedirectResponse(f"{home}/", status_code=303)
    _log_in(response, account.email)
    response.delete_cookie(STATE_COOKIE, path="/api/auth")
    return response


# ── Used by api/routes.py too ──────────────────────────────────────────────


def session_token(request: Request) -> str:
    """The login token: from the cookie (the page), or the Authorization header (scripts)."""
    header = request.headers.get("authorization", "")
    if header.startswith("Bearer "):
        return header.removeprefix("Bearer ").strip()
    return request.cookies.get(SESSION_COOKIE, "")


def current_account(request: Request):
    return account_for_token(_jobs_dir(request), session_token(request))


def google_ready() -> bool:
    settings = get_settings()
    return bool(settings.google_client_id and settings.google_client_secret)


def google_return_address() -> str:
    """Where Google sends people back. Add exactly this in Google Cloud Console."""
    return f"{get_settings().public_url}/api/auth/google/callback"


def google_user_from_code(code: str) -> dict:
    """Swap Google's one-time code for the person's details: sub (their Google ID), email,
    email_verified and name. Both calls go straight from this server to Google."""
    settings = get_settings()
    tokens = httpx.post(GOOGLE_TOKEN, timeout=20, data={
        "code": code, "client_id": settings.google_client_id, "client_secret": settings.google_client_secret,
        "redirect_uri": google_return_address(), "grant_type": "authorization_code",
    })
    tokens.raise_for_status()
    person = httpx.get(GOOGLE_USER_INFO, timeout=20,
                       headers={"Authorization": f"Bearer {tokens.json()['access_token']}"})
    person.raise_for_status()
    return person.json()


# ── Helpers ────────────────────────────────────────────────────────────────


def _log_in(response: Response, email: str) -> None:
    """Give the browser a fresh login token in the session cookie."""
    response.set_cookie(SESSION_COOKIE, make_token(email), max_age=SESSION_DAYS * 24 * 3600, httponly=True,
                        samesite="lax", secure=_secure(), path="/")


def _secure() -> bool:
    """Cookies marked "secure" only travel over HTTPS, so only on a server with a domain."""
    return get_settings().public_url.startswith("https://")


def _slow_down(request: Request) -> None:
    """At most AUTH_REQUESTS_PER_MINUTE sign-ups and log-ins a minute from one address,
    so nobody can guess passwords quickly."""
    # Caddy says who the real visitor is. The LAST address is the one Caddy added: a visitor
    # can send their own X-Forwarded-For with made-up addresses, and those come first.
    forwarded = request.headers.get("x-forwarded-for", "")
    address = forwarded.split(",")[-1].strip() or (request.client.host if request.client else "unknown")
    if not request.app.state.limiter.allow(f"auth:{address}", AUTH_REQUESTS_PER_MINUTE):
        metrics.REFUSED.labels("per_minute").inc()
        raise HTTPException(429, "Too many tries. Please wait a minute.", headers={"Retry-After": "60"})


def _jobs_dir(request: Request):
    return request.app.state.runner.jobs_dir
