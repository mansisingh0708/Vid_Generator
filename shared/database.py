"""The database, written with SQLAlchemy (the way FastAPI's guide does it).

Each table is a Python class below, and each object of that class is one row:

    with open_session(jobs_dir) as db:
        account = db.get(AccountRow, "sam@example.com")   # find a row by its key
        account.name = "Sam"                               # change it
        db.add(PaymentRow(order_id="order_1", email="sam@example.com", ...))  # a new row
        db.commit()                                        # save everything above

Which database:
* Normally SQLite, in the file data/jobs/jobs.db. Nothing to install.
* Postgres when DATABASE_URL is set (docker-compose.yml does this). Many web
  servers and workers can then share it at once.
The same Python code works on both: SQLAlchemy writes the right SQL for each.

Dates are saved as text, like "2026-12-04T10:00:00+00:00". Text in this form
sorts in time order, so "newest first" and "older than" still work.
"""

import threading
from pathlib import Path

from sqlalchemy import Engine, Index, create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import NullPool

from shared.config import get_settings

DATABASE_FILE = "jobs.db"


class Base(DeclarativeBase):
    """Every table class below builds on this one."""


# ── The tables ─────────────────────────────────────────────────────────────


class JobRow(Base):
    """One video job. ``data`` holds the whole Job as JSON; the other columns are
    copies of a few of its fields, so lists of jobs are quick to read."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(primary_key=True)
    status: Mapped[str]
    prompt: Mapped[str]
    updated_at: Mapped[str]
    data: Mapped[str]                     # the whole Job as JSON
    owner: Mapped[str | None]             # the account's email; empty when nobody needs to log in
    created_at: Mapped[str | None]
    title: Mapped[str | None]             # a name the owner gave it; empty: the page shows the prompt

    __table_args__ = (
        Index("jobs_by_owner", "owner", "created_at"),
        Index("jobs_by_update", "updated_at"),
    )


class AccountRow(Base):
    """A person (shared/accounts.py). Passwords are only ever saved as hashes."""

    __tablename__ = "accounts"

    email: Mapped[str] = mapped_column(primary_key=True)  # always lower case
    name: Mapped[str]
    password_hash: Mapped[str | None]                     # empty for people who only use Google
    google_id: Mapped[str | None] = mapped_column(unique=True)  # empty until "Continue with Google"
    requests_per_minute: Mapped[int]
    created_at: Mapped[str]
    credits: Mapped[float] = mapped_column(default=0)     # what is left to spend; new accounts buy a pack first
    # No longer used, but kept so databases made by older versions still accept new rows:
    active: Mapped[int] = mapped_column(default=1)        # was 0 until an emailed activation link was clicked
    jobs_per_day: Mapped[int] = mapped_column(default=0)  # was a daily video limit


class PaymentRow(Base):
    """A pack of credits someone ordered (api/payments.py)."""

    __tablename__ = "payments"

    order_id: Mapped[str] = mapped_column(primary_key=True)  # Razorpay's order ID
    email: Mapped[str]
    pack: Mapped[str]
    credits: Mapped[float]
    amount: Mapped[int]                    # in paise (1/100 rupee), as Razorpay counts
    status: Mapped[str]                    # "created", then "paid" once the payment is checked
    payment_id: Mapped[str | None]
    created_at: Mapped[str]
    paid_at: Mapped[str | None]


# Columns added after a table was first made. A database made by an older
# version of the app gets them when the program starts.
NEW_COLUMNS = {
    "jobs": {"owner": "TEXT", "created_at": "TEXT", "title": "TEXT"},
    "accounts": {"credits": "REAL NOT NULL DEFAULT 0"},
}


# ── Opening the database ───────────────────────────────────────────────────


def open_session(jobs_dir: Path) -> Session:
    """Start talking to the database. Use it in a ``with`` block and call
    ``db.commit()`` to save changes; without it, nothing is saved."""
    return Session(get_engine(jobs_dir), expire_on_commit=False)


_engines: dict[str, Engine] = {}  # database address -> its engine, made once per program
_engines_lock = threading.Lock()


def get_engine(jobs_dir: Path) -> Engine:
    """The engine: SQLAlchemy's link to one database. It is made (and the tables
    with it) the first time it is needed, then reused."""
    url = database_url(jobs_dir)
    with _engines_lock:
        if url not in _engines:
            if url.startswith("sqlite"):
                jobs_dir.mkdir(parents=True, exist_ok=True)
                # NullPool: a fresh connection each time, so no file is left open.
                # timeout: wait up to 30 s while another thread is saving.
                engine = create_engine(url, poolclass=NullPool, connect_args={"timeout": 30})
            else:
                # pool_pre_ping: check a kept connection still works (Postgres may have restarted).
                engine = create_engine(url, pool_size=5, max_overflow=5, pool_pre_ping=True)
            make_tables(engine)
            _engines[url] = engine
        return _engines[url]


def database_url(jobs_dir: Path) -> str:
    """Postgres if DATABASE_URL is set, otherwise SQLite in ``jobs_dir``."""
    url = get_settings().database_url
    if url.startswith("postgresql://"):
        # Tell SQLAlchemy to use the psycopg (version 3) driver, the one this project installs.
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return url or f"sqlite:///{(jobs_dir / DATABASE_FILE).resolve()}"


def make_tables(engine: Engine) -> None:
    """Make the tables that are missing, and add new columns to old tables."""
    with engine.begin() as connection:  # begin(): saved at the end, or undone on an error
        if engine.dialect.name == "postgresql":
            # Two programs starting at the same moment take turns here.
            connection.execute(text("SELECT pg_advisory_xact_lock(4242)"))
        Base.metadata.create_all(connection)
        for table, columns in NEW_COLUMNS.items():
            have = {column["name"] for column in inspect(connection).get_columns(table)}
            for name, kind in columns.items():
                if name not in have:
                    connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {kind}"))
