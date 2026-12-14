from pathlib import Path

import pytest

from shared.config import PROJECT_ROOT, ConfigError, load_settings


@pytest.fixture
def no_env(monkeypatch, tmp_path) -> Path:
    """Clear CineMorph variables and return the path of a (not yet written) .env file."""
    for name in ("GEMINI_API_KEY", "KIE_API_KEY", "OPENAI_API_KEY", "CINEMORPH_DATA_DIR", "CINEMORPH_ASSETS_DIR",
                 "PLANNER_MODEL", "TTS_MODEL", "IMAGE_MODEL", "IMAGE_QUALITY", "LLM_PROVIDER", "TTS_PROVIDER",
                 "OPENAI_TEXT_MODEL", "OPENAI_TTS_MODEL", "OPENAI_VOICE", "OPENAI_TTS_SPEED", "IMAGE_PROVIDER",
                 "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_IMAGE_MODEL",
                 *(f"KIE_API_KEY_{n}" for n in range(2, 10))):
        monkeypatch.delenv(name, raising=False)
    return tmp_path / ".env"


def test_backup_kie_keys_are_read_in_order_and_empty_ones_skipped(no_env):
    no_env.write_text("KIE_API_KEY=a\nKIE_API_KEY_2=\nKIE_API_KEY_3=c\n")
    assert load_settings(no_env).kie_backup_keys == (("KIE_API_KEY_3", "c"),)
    no_env.write_text("KIE_API_KEY=a\n")
    assert load_settings(no_env).kie_backup_keys == ()


def test_defaults(no_env):
    settings = load_settings(no_env)
    assert settings.data_dir == PROJECT_ROOT / "data"
    assert settings.jobs_dir == PROJECT_ROOT / "data" / "jobs"
    assert settings.database_file == PROJECT_ROOT / "data" / "jobs" / "jobs.db"
    assert settings.planner_model == "gemini-3.5-flash"
    assert settings.image_model == "gpt-image-2.6-flare"
    assert settings.image_quality == "medium"
    assert (settings.llm_provider, settings.tts_provider) == ("openai", "kokoro")  # the free voice
    assert settings.openai_text_model == "gpt-6-luna"
    assert (settings.openai_tts_model, settings.openai_voice) == ("gpt-4o-mini-tts", "marin")
    assert settings.openai_tts_speed == 1.0
    assert settings.image_provider == "cloudflare"
    assert settings.cloudflare_image_model == "@cf/black-forest-labs/flux-2-klein-9b"
    with pytest.raises(ConfigError, match="CLOUDFLARE_API_TOKEN is not set"):
        settings.require("cloudflare_api_token", "CLOUDFLARE_API_TOKEN")


def test_image_provider_choices(no_env):
    no_env.write_text("IMAGE_PROVIDER=OpenAI\n")
    assert load_settings(no_env).image_provider == "openai"
    no_env.write_text("IMAGE_PROVIDER=gemini\n")
    with pytest.raises(ConfigError, match="IMAGE_PROVIDER must be one of openai, cloudflare"):
        load_settings(no_env)


@pytest.mark.parametrize("value", ["fast", "9", "0"])
def test_voice_speed_must_be_in_openais_range(no_env, value):
    no_env.write_text(f"OPENAI_TTS_SPEED={value}\n")
    with pytest.raises(ConfigError, match="OPENAI_TTS_SPEED must be a number from 0.25 to 4"):
        load_settings(no_env)


def test_provider_must_be_known(no_env):
    no_env.write_text("LLM_PROVIDER=Gemini\n")
    assert load_settings(no_env).llm_provider == "gemini"
    no_env.write_text("TTS_PROVIDER=elevenlabs\n")
    with pytest.raises(ConfigError, match="TTS_PROVIDER must be one of kokoro, openai, gemini, kie"):
        load_settings(no_env)


def test_reads_dot_env_file(no_env):
    no_env.write_text("GEMINI_API_KEY=from-file\nTTS_MODEL=file-tts\n")
    settings = load_settings(no_env)
    assert settings.require_gemini_key() == "from-file"
    assert settings.tts_model == "file-tts"


def test_environment_beats_the_file(no_env, monkeypatch):
    no_env.write_text("TTS_MODEL=file-tts\n")
    monkeypatch.setenv("TTS_MODEL", "env-tts")
    monkeypatch.setenv("CINEMORPH_DATA_DIR", "/tmp/cm")
    settings = load_settings(no_env)
    assert settings.tts_model == "env-tts"
    assert settings.data_dir == Path("/tmp/cm")


def test_empty_value_falls_back_to_default(no_env):
    no_env.write_text("PLANNER_MODEL=\n")
    assert load_settings(no_env).planner_model == "gemini-3.5-flash"


def test_missing_key_explains_what_to_do(no_env):
    settings = load_settings(no_env)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY is not set"):
        settings.require_gemini_key()
    with pytest.raises(ConfigError, match="KIE_API_KEY"):
        settings.require_kie_key()
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        settings.require_openai_key()
