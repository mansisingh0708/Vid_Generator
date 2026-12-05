"""People's accounts, when login is on (REQUIRE_LOGIN=yes).

Two ways in:
* Email + password. Signing up makes the account and logs the person in at once.
* Google. Google has already checked the email.

Either way the person gets a login token: a JWT (JSON Web Token). It is a short
text with three parts, "header.payload.signature". The payload says who it is
for and until when ({"sub": "sam@example.com", "exp": ...}); the signature is
an HMAC-SHA256 of the first two parts made with JWT_SECRET, which only this
server knows. So the server can check a token by itself, without keeping a
list of logged-in people: if anyone changes the payload, the signature no
longer matches. The browser keeps the token in a cookie; scripts send it as
"Authorization: Bearer <token>".

    account = create_account(jobs_dir, "sam@example.com", "a long password", "Sam")
    account = check_password(jobs_dir, "sam@example.com", "a long password")   # None if wrong
    account = google_account(jobs_dir, google_id, email, name)   # finds or makes the account
    token = make_token("sam@example.com")                        # the JWT, valid SESSION_DAYS
    account = account_for_token(jobs_dir, token)                 # None if forged, expired or removed
    take_credits(jobs_dir, "sam@example.com", 16)                # True if there were enough
    give_credits(jobs_dir, "sam@example.com", 100)               # a pack was paid for

Credits: new accounts start with 0 and buy a pack (api/payments.py). In real
mode every video costs CREDITS_PER_JOB (4) and every video clip CREDITS_PER_VIDEO (16).

Passwords are never saved as themselves: they are saved with scrypt, which is
slow on purpose, so guessing millions of passwords takes far too long.

Logging out deletes the cookie. A JWT cannot be "switched off" before it
expires (nothing about it is stored), which is why it lasts only SESSION_DAYS.
Removing an account stops its tokens at once: every request looks the account up.
"""

import hashlib
import hmac
import re
import secrets
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import jwt
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError

from shared.config import MIN_PASSWORD_LENGTH, REQUESTS_PER_MINUTE, SESSION_DAYS, ConfigError, get_settings
from shared.database import AccountRow, open_session
from shared.schemas import utc_now

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
JWT_ALGORITHM = "HS256"  # HMAC with SHA-256: one secret both signs and checks


class AccountError(ValueError):
    """Something the person typed cannot be used. The message says what to fix."""


@dataclass(frozen=True)
class Account:
    email: str
    name: str
    requests_per_minute: int
    has_password: bool
    has_google: bool
    credits: float  # left to spend on videos and clips


# ── Making accounts and checking passwords ─────────────────────────────────


def create_account(jobs_dir: Path, email: str, password: str, name: str = "",
                   requests_per_minute: int = REQUESTS_PER_MINUTE) -> Account:
    """A new email + password account, ready to use."""
    email = clean_email(email)
    check_new_password(password)
    with open_session(jobs_dir) as db:
        if db.get(AccountRow, email):
            raise AccountError("There is already an account with this email. Please log in.")
        row = AccountRow(email=email, name=_name(name, email), password_hash=_hash_password(password),
                         requests_per_minute=requests_per_minute, created_at=utc_now().isoformat())
        db.add(row)
        try:
            db.commit()
        except IntegrityError:  # the same email signed up a moment ago (two clicks at once)
            raise AccountError("There is already an account with this email. Please log in.") from None
        return _account(row)


def check_password(jobs_dir: Path, email: str, password: str) -> Account | None:
    """The account, if the password is right. None for a wrong password or an unknown email."""
    with open_session(jobs_dir) as db:
        row = db.get(AccountRow, clean_email(email, check=False))
    if row is None or not row.password_hash or not _password_matches(password, row.password_hash):
        return None
    return _account(row)


def google_account(jobs_dir: Path, google_id: str, email: str, name: str) -> Account:
    """The account for this Google user. Made if it is new. An email + password account with
    the same (Google-checked) email is joined to it."""
    email = clean_email(email)
    with open_session(jobs_dir) as db:
        row = db.scalar(select(AccountRow).where(AccountRow.google_id == google_id))
        if row is None:
            row = db.get(AccountRow, email)
            if row:  # they signed up with a password before: join Google to that account
                row.google_id = google_id
            else:
                row = AccountRow(email=email, name=_name(name, email), google_id=google_id,
                                 requests_per_minute=REQUESTS_PER_MINUTE, created_at=utc_now().isoformat())
                db.add(row)
        db.commit()
        return _account(row)


# ── Login tokens (JWT) ─────────────────────────────────────────────────────


def make_token(email: str, days: float = SESSION_DAYS) -> str:
    """A signed login token for this email, valid for ``days``."""
    now = utc_now()
    payload = {"sub": clean_email(email, check=False), "iat": now, "exp": now + timedelta(days=days)}
    return jwt.encode(payload, jwt_secret(), algorithm=JWT_ALGORITHM)


def account_for_token(jobs_dir: Path, token: str) -> Account | None:
    """Who this token belongs to. None if it is forged, expired, or its account was removed."""
    if not token:
        return None
    try:
        # Checks the signature and the expiry ("exp"); raises if either is wrong.
        payload = jwt.decode(token, jwt_secret(), algorithms=[JWT_ALGORITHM])
    except jwt.InvalidTokenError:
        return None
    return find_account(jobs_dir, payload.get("sub", ""))


def jwt_secret() -> str:
    """The key that signs login tokens (JWT_SECRET in .env). Whoever has it can log in as anyone."""
    secret = get_settings().jwt_secret
    if len(secret) < 32:
        raise ConfigError("JWT_SECRET is missing or shorter than 32 characters. Make one with\n"
                          '    python -c "import secrets; print(secrets.token_urlsafe(48))"\n'
                          "and add it to .env as JWT_SECRET=...")
    return secret


# ── Looking accounts up, and changing them (scripts/add_user.py) ───────────


def find_account(jobs_dir: Path, email: str) -> Account | None:
    with open_session(jobs_dir) as db:
        row = db.get(AccountRow, clean_email(email, check=False))
    return _account(row) if row else None


def list_accounts(jobs_dir: Path) -> list[Account]:
    with open_session(jobs_dir) as db:
        rows = db.scalars(select(AccountRow).order_by(AccountRow.email)).all()
    return [_account(row) for row in rows]


def take_credits(jobs_dir: Path, email: str, amount: float) -> bool:
    """Spend ``amount`` credits. False (and nothing taken) if the account has fewer.
    One UPDATE checks and takes at once, so two clips bought at the same moment
    can never spend the same credits twice. (Reading the credits, then saving
    credits - amount, could: both would read the same number.)"""
    query = (update(AccountRow)
             .where(AccountRow.email == clean_email(email, check=False), AccountRow.credits >= amount)
             .values(credits=AccountRow.credits - amount))
    with open_session(jobs_dir) as db:
        changed = db.execute(query).rowcount
        db.commit()
    return changed == 1


def give_credits(jobs_dir: Path, email: str, amount: float) -> None:
    """Add credits: a pack was paid for, a purchase failed (refund), or you gave some (scripts/add_user.py)."""
    query = (update(AccountRow)
             .where(AccountRow.email == clean_email(email, check=False))
             .values(credits=AccountRow.credits + amount))  # added in one step, like take_credits
    with open_session(jobs_dir) as db:
        db.execute(query)
        db.commit()


def set_requests_per_minute(jobs_dir: Path, email: str, requests_per_minute: int) -> None:
    with open_session(jobs_dir) as db:
        row = db.get(AccountRow, clean_email(email, check=False))
        if row:
            row.requests_per_minute = requests_per_minute
            db.commit()


def remove_account(jobs_dir: Path, email: str) -> bool:
    """False if there was no such account. Their jobs are kept; their login tokens stop working."""
    email = clean_email(email, check=False)
    with open_session(jobs_dir) as db:
        removed = db.execute(delete(AccountRow).where(AccountRow.email == email)).rowcount
        db.commit()
    return removed == 1


# ── Checks ─────────────────────────────────────────────────────────────────


def clean_email(email: str, check: bool = True) -> str:
    """Emails are kept in lower case, without spaces. AccountError if it does not look like one."""
    email = email.strip().lower()
    if check and not EMAIL_PATTERN.match(email):
        raise AccountError("Please enter a valid email address.")
    return email


def check_new_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise AccountError(f"Please choose a password of at least {MIN_PASSWORD_LENGTH} characters.")


# ── Helpers ────────────────────────────────────────────────────────────────


def _account(row: AccountRow) -> Account:
    """The parts of an account row the rest of the app may see (never the password hash)."""
    return Account(email=row.email, name=row.name, requests_per_minute=row.requests_per_minute,
                   has_password=bool(row.password_hash), has_google=bool(row.google_id),
                   credits=float(row.credits))


def _name(name: str, email: str) -> str:
    return name.strip()[:60] or email.split("@")[0]


def _hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)  # random, so two people with the same password get different hashes
    digest = hashlib.scrypt(password.encode(), salt=salt, n=2**14, r=8, p=1)
    return f"scrypt${salt.hex()}${digest.hex()}"


def _password_matches(password: str, saved: str) -> bool:
    _, salt, digest = saved.split("$")
    attempt = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2**14, r=8, p=1)
    return hmac.compare_digest(attempt.hex(), digest)
