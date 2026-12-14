"""Check that every API key and model works, without generating (or paying for) anything.

    uv run python -m scripts.check_keys

OpenAI: looks up the text, voice and image models.
Kie.ai: reads your credit balance (every key: KIE_API_KEY, KIE_API_KEY_2...). It also pays for the
        backup voice (ElevenLabs), used when the main voice fails.
Cloudflare: lists the Workers AI models with each account's token (CLOUDFLARE_ACCOUNT_ID, _2, _3...).
Gemini: looks up its models (only matters if LLM_PROVIDER or TTS_PROVIDER is gemini).
"""

import httpx
from google import genai

from core.media.kie_video import default_videos
from core.openai_api import OpenAIAPI
from shared.config import get_settings


def main() -> None:
    settings = get_settings()
    backup = f"ElevenLabs {settings.kie_tts_voice} on Kie.ai" if settings.tts_fallback == "kie" else "none"
    print(f"Planning and script: {settings.llm_provider}; voice: {settings.tts_provider} (backup voice: {backup})")

    def check(name, test):
        try:
            print(f"OK    {name}: {test()}")
        except Exception as error:  # report every service, even if one fails
            print(f"FAIL  {name}: {error}")

    def openai():
        api = OpenAIAPI(settings.require_openai_key())
        models = (settings.openai_text_model, settings.openai_tts_model, settings.image_model)
        for model in models:
            api.check_model(model)
        return f"{', '.join(models)} are available (voice {settings.openai_voice}, image quality {settings.image_quality})"

    def kie():
        videos = default_videos()
        return ", ".join(f"{name} {videos.balance(name):g} credits" for name, _ in videos.keys)

    def cloudflare():
        accounts = [("CLOUDFLARE_ACCOUNT_ID", settings.cloudflare_account_id, settings.cloudflare_api_token),
                    *settings.cloudflare_backup_accounts]
        results = []
        for name, account_id, token in accounts:
            if not account_id:
                continue
            response = httpx.get(f"https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/models/search",
                                 params={"per_page": 1}, headers={"Authorization": f"Bearer {token}"}, timeout=30)
            results.append(f"{name} {'works' if response.status_code == 200 else f'REFUSED ({response.status_code})'}")
        return ", ".join(results) or "no account in .env"

    def gemini():
        client = genai.Client(api_key=settings.require_gemini_key(), http_options={"api_version": "v1beta"})
        for model in (settings.planner_model, settings.tts_model):
            client.models.get(model=model)
        return f"{settings.planner_model} and {settings.tts_model} are available"

    check("OpenAI", openai)
    check("Kie.ai", kie)
    check("Cloudflare", cloudflare)
    check("Gemini", gemini)


if __name__ == "__main__":
    main()
