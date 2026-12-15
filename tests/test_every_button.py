"""Every button of the final page, pressed the way a person would, in free mode. Then the same
buttons while a service fails, to check the director never stops when credits and guardrails are fine,
and that when it must stop, the page gets a plain explanation (api/problems.py)."""

import shutil

import pytest
from fastapi.testclient import TestClient

from agent import tools as agent_tools
from api.app import create_app
from api.problems import explain
from api.runner import JobRunner
from core.media.fake_providers import FakeImages, FakeVideos, FakeVoice
from core.media.providers import ProviderError
from shared.schemas import Job, JobOptions, JobStatus

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg not installed")


@pytest.fixture
def api(tmp_path):
    runner = JobRunner(tmp_path, preview=True)
    return TestClient(create_app(runner)), runner


def finished(api, job_id) -> dict:
    client, runner = api
    runner.wait(job_id, timeout=180)
    job = client.get(f"/api/jobs/{job_id}").json()
    assert not job["running"]
    return job


def new_video(api) -> dict:
    response = api[0].post("/api/jobs", json={"prompt": "an advert for a crimson lipstick"})
    assert response.status_code == 201, response.text
    job = finished(api, response.json()["id"])
    assert job["status"] == "awaiting_final_review", job["last_error"]
    return job


def press(api, job, path, body) -> dict:
    """Press a button of the final page; the director makes the change; the video is ready again."""
    response = api[0].post(f"/api/jobs/{job['id']}{path}", json=body)
    assert response.status_code == 200, response.text
    job = finished(api, job["id"])
    assert job["status"] == "awaiting_final_review", (body, job["last_error"])
    assert job["problem"] is None
    return job


def test_an_approved_video_can_be_edited_again(api):
    client, _ = api
    job = new_video(api)
    assert client.post(f"/api/jobs/{job['id']}/final").json()["status"] == "done"

    reopened = client.post(f"/api/jobs/{job['id']}/reopen")
    assert reopened.status_code == 200 and reopened.json()["status"] == "awaiting_final_review"
    louder = {**job["render_settings"], "music_volume": 0.5, "music_volume_gaps": 1.0}
    job = press(api, job, "/change", {"settings": louder})
    assert job["render_settings"]["music_volume"] == 0.5 and len(job["final_videos"]) == 2
    assert client.post(f"/api/jobs/{job['id']}/final").json()["status"] == "done"
    assert client.post(f"/api/jobs/{job['id']}/reopen").status_code == 200  # as often as they like


def test_only_an_approved_video_can_be_opened_again(api):
    job = new_video(api)
    response = api[0].post(f"/api/jobs/{job['id']}/reopen")
    assert response.status_code == 409


def scenes_of(job, kind) -> list[int]:
    return [s["index"] for s in job["plan"]["segments"] if s["type"] == kind]


def test_every_final_page_button_in_a_row(api):
    job = new_video(api)
    clip, picture = scenes_of(job, "video")[0], scenes_of(job, "image")[0]
    line = next(l for l in job["script"]["lines"] if l["scene_index"] == picture)
    own_words = "Bold " + " ".join(line["text"].split()[1:])  # same length, so it fits the scene
    settings = job["render_settings"]

    presses = [
        ("/change", {"changes": {str(picture): "warmer light"}}),
        ("/change", {"narration_notes": {str(picture): "more excited"}}),
        ("/change", {"narration": {str(picture): own_words}}),
        ("/change", {"stills": [clip]}),
        ("/change", {"clips": [clip]}),       # the still back to a clip (bought again)
        ("/change", {"clips": [picture]}),    # a picture becomes a moving clip
        ("/change", {"settings": {**settings, "music_style": "hip_hop"}}),
        ("/change", {"settings": {**settings, "music_style": "calm", "font": "Anton", "transition": "flash"}}),
        ("/change", {"settings": {**settings, "music": False, "fast_paced": not settings["fast_paced"]}}),
        ("/change", {"changes": {str(clip): "at night"}, "narration_notes": {str(picture): "calmer"},
                     "settings": {**settings, "motion": "zoom_in"}}),  # many at once
        ("/adjust-text", {"request": "bigger subtitles at the top"}),
        ("/redo", {"changes": {str(picture): "a gold tube"}}),
        ("/narration", {"narration": {str(picture): own_words.replace("Bold", "Brave")}}),
    ]
    for number, (path, body) in enumerate(presses, start=2):
        job = press(api, job, path, body)
        assert len(job["final_videos"]) == number, (path, body)  # a new final video every time

    assert api[0].post(f"/api/jobs/{job['id']}/rename", json={"title": "Crimson"}).json()["title"] == "Crimson"
    assert api[0].post(f"/api/jobs/{job['id']}/final").json()["status"] == "done"
    assert api[0].delete(f"/api/jobs/{job['id']}").status_code == 200


def test_a_change_whose_new_picture_is_refused_keeps_the_old_one(api, monkeypatch):
    job = new_video(api)
    picture = scenes_of(job, "image")[0]
    draw = FakeImages.generate

    def refuse_new_versions(self, prompt, aspect_ratio, target):
        if "_v2" in target.name:
            raise ProviderError("Cloudflare image request failed (400): Your output has been flagged.")
        draw(self, prompt, aspect_ratio, target)

    monkeypatch.setattr(FakeImages, "generate", refuse_new_versions)
    job = press(api, job, "/change", {"changes": {str(picture): "warmer light"},
                                      "settings": {**job["render_settings"], "music_style": "house"}})
    assert "refused" in job["notice"] and f"Scene {picture}" in job["notice"]
    assert job["render_settings"]["music_style"] == "house"  # the other change was still made
    assert len(job["final_videos"]) == 2


def test_a_clip_that_cannot_be_bought_keeps_the_picture_and_costs_nothing(api, monkeypatch):
    job = new_video(api)
    picture, spent = scenes_of(job, "image")[0], job["credits_spent"]

    def service_down(*args, **kwargs):
        raise RuntimeError("Kie.ai answered 500")

    monkeypatch.setattr(FakeVideos, "submit", service_down)
    job = press(api, job, "/change", {"clips": [picture]})
    assert "had a problem" in job["notice"] and job["credits_spent"] == spent


def test_a_change_to_a_brand_new_clip_whose_service_is_down_explains_itself(api, monkeypatch):
    """A clip scene that never had anything: it cannot keep anything, so after a few tries the
    director stops and the page says what happened, in plain words, with Resume."""
    response = api[0].post("/api/jobs", json={"prompt": "an advert for a crimson lipstick"})
    monkeypatch.setattr(FakeVideos, "submit", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("Kie.ai 503")))
    job = finished(api, response.json()["id"])
    assert job["status"] == "needs_input"
    assert job["problem"]["action"] == "resume" and "clip" in job["problem"]["title"].lower()

    monkeypatch.undo()  # the service is back
    assert api[0].post(f"/api/jobs/{job['id']}/resume").status_code == 200
    assert finished(api, job["id"])["status"] == "awaiting_final_review"


def test_narration_far_too_long_for_its_scene_never_stops_the_video(api, monkeypatch):
    job = new_video(api)
    picture = scenes_of(job, "image")[0]
    monkeypatch.setattr(FakeVoice, "speak", lambda self, text, voice, style=None: _hum(len(text.split()) / 1.2))
    job = press(api, job, "/change", {"narration_notes": {str(picture): "much more excited"}})
    assert len(job["final_videos"]) == 2


def test_editing_that_fails_once_is_tried_again(api, monkeypatch):
    job = new_video(api)
    render, calls = agent_tools.render_job, []

    def fails_once(*args):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("FFmpeg exited with code 1")
        return render(*args)

    monkeypatch.setattr(agent_tools, "render_job", fails_once)
    job = press(api, job, "/change", {"settings": {**job["render_settings"], "font": "Anton"}})
    assert len(calls) == 2


def test_editing_that_keeps_failing_stops_with_a_plain_explanation_then_resumes(api, monkeypatch):
    job = new_video(api)
    render = agent_tools.render_job
    monkeypatch.setattr(agent_tools, "render_job", lambda *a: (_ for _ in ()).throw(RuntimeError("FFmpeg died")))
    api[0].post(f"/api/jobs/{job['id']}/change", json={"settings": {**job["render_settings"], "font": "Anton"}})
    job = finished(api, job["id"])
    assert job["status"] == "needs_input"
    assert job["problem"]["title"] == "Editing the final video failed" and "FFmpeg died" in job["problem"]["details"]

    monkeypatch.setattr(agent_tools, "render_job", render)
    api[0].post(f"/api/jobs/{job['id']}/resume")
    job = finished(api, job["id"])
    assert job["status"] == "awaiting_final_review" and job["render_settings"]["font"] == "Anton"


def test_buttons_pressed_at_the_wrong_moment_get_plain_answers(api):
    client, runner = api
    job = new_video(api)
    first = client.post(f"/api/jobs/{job['id']}/change", json={"changes": {"1": "warmer light"}})
    assert first.status_code == 200
    second = client.post(f"/api/jobs/{job['id']}/change", json={"changes": {"1": "even warmer"}})
    assert second.status_code == 409 and "still finishing" in second.json()["detail"]  # the page retries it
    finished(api, job["id"])

    assert client.post(f"/api/jobs/{job['id']}/final").status_code == 200
    late = client.post(f"/api/jobs/{job['id']}/change", json={"changes": {"1": "warmer"}})
    assert late.status_code == 409 and "moved on" in late.json()["detail"] and "'" not in late.json()["detail"]
    assert client.post(f"/api/jobs/{job['id']}/resume").status_code == 409


@pytest.mark.parametrize("error, title", [
    ("Scene 3: Cloudflare's free daily allowance for pictures is used up", "Today's free pictures are used up"),
    ("Scene 5: Cloudflare image request failed (400): Your output has been flagged", "The picture service refused a scene"),
    ("Stopping: 3 tool calls in a row did not work.\nLast error: Voice: Kokoro returned no audio",
     "The narration could not be recorded"),
    ("plan_storyboard failed: the AI did not answer: 503", "An AI service is busy right now"),
    ("something nobody expected", "The director stopped before finishing"),
])
def test_every_stop_reason_is_explained_in_plain_words(error, title):
    job = Job(id="abc", prompt="x", options=JobOptions(), status=JobStatus.NEEDS_INPUT, last_error=error)
    problem = explain(job)
    assert problem["title"] == title and problem["details"] == error and problem["tip"]


def _hum(seconds: float) -> tuple[bytes, int]:
    import numpy as np
    rate = 24000
    t = np.arange(round(seconds * rate)) / rate
    return (np.sin(2 * np.pi * 220 * t) * 6000).astype(np.int16).tobytes(), rate


def test_each_music_style_can_be_heard_before_choosing_and_each_font_seen(api):
    client, _ = api
    job = new_video(api)
    assert job["plan"]["music_style"] == "pop"  # the planner chose it (the free planner always picks pop)
    for style in ("auto", "house", "calm"):
        sample = client.get(f"/api/jobs/{job['id']}/music/{style}")
        assert sample.status_code == 200 and len(sample.content) > 20_000, style  # ~12 s of MP3
    assert client.get(f"/api/jobs/{job['id']}/music/disco").status_code == 404
    assert client.get("/api/fonts/Anton").content[:4] == b"\x00\x01\x00\x00"  # a TrueType font file
    assert client.get("/api/fonts/Nope").status_code == 404


def test_the_planners_music_choice_is_used_unless_the_person_picks_another(tmp_path):
    from core.render.renderer import background_music
    from shared.schemas import Plan, RenderSettings, SceneType, Segment, StyleBible

    plan = Plan(style_bible=StyleBible(look="soft light"), advert=True, music_style="tropical",
                segments=[Segment(index=1, type=SceneType.IMAGE, duration=3, prompt="a jar")])
    made = tmp_path / "music.wav"
    chosen = []
    import core.render.renderer as renderer
    original = renderer.write_music
    renderer.write_music = lambda path, seconds, seed, upbeat=True, style=None: chosen.append(style) or path
    try:
        background_music(plan, RenderSettings(), tmp_path, made, 3)
        background_music(plan, RenderSettings(music_style="hip_hop"), tmp_path, made, 3)
    finally:
        renderer.write_music = original
    assert chosen == ["tropical", "hip_hop"]
