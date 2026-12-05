"""Settings and fixed limits for CineMorph.

Two kinds of values live here:

* ``Settings``: values that differ per machine (API keys, folders, model IDs).
  They are read from environment variables or the ``.env`` file.
* Module constants: rules of the system that are the same everywhere
  (timeouts, retry counts, pacing rules). They match the "Reliability Rules"
  section of architecture.txt.
"""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import dotenv_values


class ConfigError(RuntimeError):
    """A required setting is missing or invalid."""


# ── Plan rules (checked by the plan guardrail) ─────────────────────────────
VIDEO_SCENE_SECONDS = 5
IMAGE_SCENE_MIN_SECONDS = 2
IMAGE_SCENE_MAX_SECONDS = 5
MIN_VIDEO_SCENES = 1
MAX_VIDEO_SCENES = 4
DURATION_TOLERANCE_SECONDS = 1  # how far the plan may be from the requested length

# ── Script rules (checked by the script guardrail) ─────────────────────────
# Measured: OpenAI "marin" speaks ~2.3 words/s at its natural speed, Gemini "Kore" ~3.3.
# Lines are written to fit at the natural pace; a short line just leaves a pause.
MIN_WORDS_PER_SECOND = 1.5
MAX_WORDS_PER_SECOND = 2.2

# ── Retries and review rounds ──────────────────────────────────────────────
MAX_GUARDRAIL_RETRIES = 3
MAX_MEDIA_REVIEW_ROUNDS = 3
MAX_VOICE_RETRIES = 2

# ── Kie.ai polling ─────────────────────────────────────────────────────────
IMAGE_POLL_INTERVAL_SECONDS = 5
VIDEO_POLL_INTERVAL_SECONDS = 10
IMAGE_TIMEOUT_SECONDS = 3 * 60
VIDEO_TIMEOUT_SECONDS = 20 * 60  # Kie.ai says some video tasks take over 10 minutes
RATE_LIMIT_BACKOFF_SECONDS = (5, 10, 20, 40)

# ── Voice fitting ──────────────────────────────────────────────────────────
MAX_TEMPO_SPEEDUP = 1.10  # never speed a voice line up by more than 10% (more sounds rushed)
TTS_SECONDS_BETWEEN_CALLS = 21  # Gemini free tier: 3 voice requests per minute

# ── Rendering ──────────────────────────────────────────────────────────────
FPS = 30

# ── Job lifetime ───────────────────────────────────────────────────────────
REVIEW_EXPIRY_HOURS = 24
FILE_RETENTION_DAYS = 7

# ── Many users (see api/ and docker-compose.yml) ───────────────────────────
REQUESTS_PER_MINUTE = 120  # a user's default; the page asks about a job every 2 s (30 a minute)
MAX_QUEUE_LENGTH = 50      # new jobs are refused while more director rounds than this are waiting
QUEUED_SECONDS = 60 * 60   # a round waiting in the queue counts as "running" for up to an hour
HEARTBEAT_SECONDS = 30     # a worker says "still working on it" this often...
WORKING_SECONDS = 120      # ...and a job counts as abandoned this long after the last time it did
STALLED_MINUTES = 3        # a working job nobody works on for this long becomes INTERRUPTED

# ── Credits and payments (api/payments.py) ─────────────────────────────────
# A credit is what one Kie.ai credit costs us; a 5 s video clip is CREDITS_PER_VIDEO (16).
# New accounts start with 0 credits: people buy a pack first (the user's choice, 2026-12-04).
CREDITS_PER_JOB = 4.0  # every new video, also one made only of still pictures (pays for text, voice, pictures)
CREDIT_PACKS = {   # what people can buy: pack name -> (credits, price in rupees)
    "starter": (100, 99),
    "creator": (500, 449),
}

# ── Accounts (shared/accounts.py, api/auth.py) ─────────────────────────────
MIN_PASSWORD_LENGTH = 8
SESSION_DAYS = 7           # a login token (JWT) works this long, then the person logs in again
AUTH_REQUESTS_PER_MINUTE = 20  # sign-ups and log-ins from one address (stops password guessing)

# ── Costs in Kie.ai credits (about $0.005 each; prices checked 2026-11-29) ──
CREDITS_PER_IMAGE = 4.0   # Nano Banana on Kie.ai; unused while images come from OpenAI
CREDITS_PER_VIDEO = 16.0  # Seedance 1.0 Pro Fast, one 5 s clip at 720p
CREDITS_PER_VOICE_LINE = 0.5

# ── OpenAI prices in US dollars per million tokens (checked 2026-11-30) ─────
IMAGE_OUTPUT_USD_PER_MILLION = 30.0
TEXT_INPUT_USD_PER_MILLION = 5.0        # the prompt part of an image request
# Text models (planning, script, checks, director): (input, output) dollars per million tokens.
# Checked 2026-12-02 on developers.openai.com/api/docs/pricing. gpt-5-nano is the cheapest.
TEXT_MODEL_PRICES = {
    "gpt-5-nano": (0.05, 0.40),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-5.6-luna": (0.20, 1.20),
}
# The least "thinking" each model accepts. The newest ones take "none"; older ones start at "minimal".
LOWEST_REASONING = {"gpt-5-nano": "minimal", "gpt-5-mini": "minimal", "gpt-5": "minimal"}

PROVIDERS = ("openai", "gemini")
IMAGE_PROVIDERS = ("openai", "cloudflare")


@dataclass(frozen=True)
class Settings:
    """Per-machine settings. Create with ``get_settings()``, not directly."""

    gemini_api_key: str
    kie_api_key: str
    openai_api_key: str
    cloudflare_api_token: str
    cloudflare_account_id: str
    data_dir: Path
    assets_dir: Path
    llm_provider: str        # "openai" or "gemini": planning, script and checks
    tts_provider: str        # "openai" or "gemini": the voice
    planner_model: str       # Gemini
    tts_model: str           # Gemini
    openai_text_model: str
    openai_tts_model: str
    openai_voice: str
    openai_tts_speed: float
    image_provider: str      # "openai" or "cloudflare"
    image_model: str         # OpenAI
    image_quality: str       # OpenAI
    cloudflare_image_model: str
    database_url: str = ""   # empty: SQLite in data/jobs/jobs.db. "postgresql://...": Postgres
    redis_url: str = ""      # empty: rounds run in threads of the web server. "redis://...": worker processes
    require_login: bool = False  # True: people must log in (email + password, or Google)
    public_url: str = "http://127.0.0.1:8000"  # where people open the app; Google sends people back here
    jwt_secret: str = ""     # signs login tokens; needed when login is on (shared/accounts.py, make_token)
    google_client_id: str = ""      # both empty: no "Continue with Google" button
    google_client_secret: str = ""
    razorpay_key_id: str = ""       # both empty: credits cannot be bought yet (api/payments.py)
    razorpay_key_secret: str = ""
    # More Kie.ai accounts, as (name, key): KIE_API_KEY_2, KIE_API_KEY_3... Used in order when one cannot pay.
    kie_backup_keys: tuple[tuple[str, str], ...] = ()

    @property
    def jobs_dir(self) -> Path:
        return self.data_dir / "jobs"

    @property
    def database_file(self) -> Path:
        return self.jobs_dir / "jobs.db"  # see shared/job_store.py

    def require_gemini_key(self) -> str:
        return _require(self.gemini_api_key, "GEMINI_API_KEY")

    def require_kie_key(self) -> str:
        return _require(self.kie_api_key, "KIE_API_KEY")

    def require_openai_key(self) -> str:
        return _require(self.openai_api_key, "OPENAI_API_KEY")

    def require(self, field: str, name: str) -> str:
        """Any setting that must be filled in, e.g. ``require("cloudflare_api_token", "CLOUDFLARE_API_TOKEN")``."""
        return _require(getattr(self, field), name)


def _require(value: str, name: str) -> str:
    """Return ``value`` or explain clearly which setting is missing."""
    if not value:
        raise ConfigError(f"{name} is not set. Add it to your .env file (see .env.example).")
    return value


def _number(value: str, name: str, low: float, high: float) -> float:
    try:
        number = float(value)
    except ValueError:
        number = float("nan")
    if not low <= number <= high:
        raise ConfigError(f"{name} must be a number from {low:g} to {high:g} (got {value!r})")
    return number


def _yes(value: str) -> bool:
    return value.lower() in ("1", "yes", "true", "on")


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_settings(env_file: Path = PROJECT_ROOT / ".env") -> Settings:
    """Read settings from ``env_file`` and the environment.

    Real environment variables win over the file, so a deployment can
    override anything without editing ``.env``.
    """
    values = {**dotenv_values(env_file), **os.environ}

    def get(name: str, default: str) -> str:
        return values.get(name) or default

    def provider(name: str, choices: tuple[str, ...] = PROVIDERS, default: str = "openai") -> str:
        value = get(name, default).lower()
        if value not in choices:
            raise ConfigError(f"{name} must be one of {', '.join(choices)} (got {value!r})")
        return value

    return Settings(
        gemini_api_key=get("GEMINI_API_KEY", ""),
        kie_api_key=get("KIE_API_KEY", ""),
        kie_backup_keys=tuple(
            (f"KIE_API_KEY_{n}", get(f"KIE_API_KEY_{n}", "")) for n in range(2, 10) if get(f"KIE_API_KEY_{n}", "")
        ),
        openai_api_key=get("OPENAI_API_KEY", ""),
        cloudflare_api_token=get("CLOUDFLARE_API_TOKEN", ""),
        cloudflare_account_id=get("CLOUDFLARE_ACCOUNT_ID", ""),
        data_dir=Path(get("CINEMORPH_DATA_DIR", str(PROJECT_ROOT / "data"))),
        assets_dir=Path(get("CINEMORPH_ASSETS_DIR", str(PROJECT_ROOT / "assets"))),
        llm_provider=provider("LLM_PROVIDER"),
        tts_provider=provider("TTS_PROVIDER"),
        planner_model=get("PLANNER_MODEL", "gemini-3.5-flash"),
        tts_model=get("TTS_MODEL", "gemini-3.8-flash-tts"),  # 2.5 preview TTS was retired
        openai_text_model=get("OPENAI_TEXT_MODEL", "gpt-5-nano"),  # the cheapest (user's choice, 2026-12-02)
        # All /audio/speech models shut down 2027-01-06; switch TTS_PROVIDER or the model before then.
        openai_tts_model=get("OPENAI_TTS_MODEL", "gpt-4o-mini-tts"),
        openai_voice=get("OPENAI_VOICE", "marin"),
        openai_tts_speed=_number(get("OPENAI_TTS_SPEED", "1.0"), "OPENAI_TTS_SPEED", 0.25, 4.0),
        image_provider=provider("IMAGE_PROVIDER", IMAGE_PROVIDERS, default="cloudflare"),
        image_model=get("IMAGE_MODEL", "gpt-image-2.6-flare"),  # gpt-image-1 was shut down 2026-10-23
        image_quality=get("IMAGE_QUALITY", "medium"),
        cloudflare_image_model=get("CLOUDFLARE_IMAGE_MODEL", "@cf/black-forest-labs/flux-2-klein-4b"),
        database_url=get("DATABASE_URL", ""),
        redis_url=get("REDIS_URL", ""),
        require_login=_yes(get("REQUIRE_LOGIN", "no")),
        public_url=get("PUBLIC_URL", "http://127.0.0.1:8000").rstrip("/"),
        jwt_secret=get("JWT_SECRET", ""),
        google_client_id=get("GOOGLE_CLIENT_ID", ""),
        google_client_secret=get("GOOGLE_CLIENT_SECRET", ""),
        razorpay_key_id=get("RAZORPAY_KEY_ID", ""),
        razorpay_key_secret=get("RAZORPAY_KEY_SECRET", ""),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """The settings for this process, loaded once."""
    return load_settings()
