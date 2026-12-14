"""Turn what went wrong into words for people, for the page.

    explain(job)            -> {"title", "message", "tip", "action", "details"} or None
    friendly_conflict(text) -> a 409 reply in plain words

The director keeps the technical reason in ``job.last_error`` (for the logs and for you).
People see a short title, what happened, what to do next and one button ("action"):
"resume", "new" (start a new video) or "shop" (buy credits). The technical reason stays
available under "details", folded away on the page.
"""

import re
from datetime import datetime, timedelta, timezone

from shared.schemas import Job, JobStatus

# Words found in the technical reason -> (title, what happened, what to do, button).
# The first rule that matches wins, so the more particular ones come first.
RULES = [
    (("your idea was refused",),
     "This idea can't be made", "{reason}", "Start a new video with a different idea.", "new"),
    (("daily allowance", "daily free allocation", "used up"),
     "Today's free pictures are used up",
     "The free picture service makes a set number of pictures a day, shared by everyone.",
     "It starts again at 00:00 UTC ({until}). Press Resume after that.", "resume"),
    (("account has", "buy more credits", "not enough credits"),
     "Not enough credits", "A moving clip needs more credits than your account has. Nothing was bought.",
     "Buy credits, then press Resume.", "shop"),
    (("flagged", "nsfw", "unsafe", "safety", "content policy"),
     "The picture service refused a scene",
     "It thought one of the pictures might break its content rules, so it would not make it.",
     "Press Resume to try once more (a new picture is drawn). If it happens again, start a new video and "
     "describe that part a little differently.", "resume"),
    (("voice", "narration", "tts", "kokoro"),
     "The narration could not be recorded", "Something went wrong while the voice was being made.",
     "Press Resume to try again. Everything else made so far is kept.", "resume"),
    (("kie", "clip", "video task", "seedance"),
     "The video-clip service had a problem",
     "A moving clip could not be made. Credits for a clip that was not delivered are given back.",
     "Press Resume to try again.", "resume"),
    (("did not answer", "timed out", "timeout", "overloaded", "rate limit", "429", "500",
      "502", "503", "504", "connection", "unavailable", "service"),
     "An AI service is busy right now", "One of the AI services did not answer in time.",
     "Wait a minute, then press Resume. Nothing made so far is lost.", "resume"),
    (("render", "ffmpeg", "moviepy", "editing"),
     "Editing the final video failed", "Every scene and the voice are made, but putting them together failed.",
     "Press Resume to try the edit again.", "resume"),
    (("planning", "script writing", "plan_storyboard", "write_script"),
     "The AI's plan did not fit the rules",
     "The AI wrote a plan or narration that broke the video's rules (for example the length) several times.",
     "Press Resume to let it try again.", "resume"),
]


def explain(job: Job) -> dict | None:
    """What to show for a job that stopped, failed or was interrupted. None when nothing is wrong."""
    details = (job.last_error or "").strip()
    if job.status == JobStatus.INTERRUPTED:
        return _problem("The server restarted while this video was being made",
                        "Nothing made so far is lost.", "Press Resume to carry on from where it stopped.",
                        "resume", details)
    if job.status not in (JobStatus.NEEDS_INPUT, JobStatus.FAILED, JobStatus.STARTED) or not details:
        return None
    text = details.lower()
    for words, title, message, tip, action in RULES:
        if any(word in text for word in words):
            reason = details.split("refused:", 1)[-1].split("Please start", 1)[0].strip()
            return _problem(title, message.format(reason=reason), tip.format(until=_until_midnight_utc()),
                            action, details)
    return _problem("The director stopped before finishing", "Something unexpected went wrong.",
                    "Press Resume to try again. If it stops at the same place again, start a new video.",
                    "resume", details)


def friendly_conflict(text: str) -> str:
    """'Job 1a2b is 'rendering', not 'awaiting_final_review'' -> plain words. Other messages are kept."""
    match = re.search(r"is '(\w+)', not '(\w+)'", text)
    if not match:
        return text
    now = match.group(1).replace("_", " ")
    return (f"This video has moved on (it is now: {now}), so that button no longer applies. "
            "The page shows where it is now.")


def _problem(title: str, message: str, tip: str, action: str, details: str) -> dict:
    return {"title": title, "message": message, "tip": tip, "action": action, "details": details}


def _until_midnight_utc() -> str:
    now = datetime.now(timezone.utc)
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    hours, minutes = divmod(int((midnight - now).total_seconds() // 60), 60)
    return f"in about {hours} h {minutes} min"
