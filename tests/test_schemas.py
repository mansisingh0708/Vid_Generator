import pytest
from pydantic import ValidationError

from shared.schemas import (
    AspectRatio,
    InvalidTransition,
    Job,
    JobOptions,
    JobStatus,
    Plan,
    SceneMedia,
    SceneStatus,
    SceneType,
    Script,
    ScriptLine,
    Segment,
    StyleBible,
    allowed_moves,
)


def make_plan() -> Plan:
    return Plan(
        style_bible=StyleBible(look="cinematic", characters="ASTRONAUT: woman in white suit"),
        segments=[
            Segment(index=1, type=SceneType.IMAGE, duration=3, prompt="Starry sky"),
            Segment(index=2, type=SceneType.VIDEO, duration=5, prompt="ASTRONAUT floating"),
            Segment(index=3, type=SceneType.VIDEO, duration=5, prompt="Ship in asteroids"),
            Segment(index=4, type=SceneType.IMAGE, duration=2, prompt="Earth from space"),
        ],
    )


# ── Plan ───────────────────────────────────────────────────────────────────


def test_plan_total_duration_and_lookup():
    plan = make_plan()
    assert plan.total_duration == 15
    assert plan.segment(2).prompt == "ASTRONAUT floating"


def test_plan_rejects_scenes_out_of_order():
    with pytest.raises(ValidationError, match="numbered"):
        Plan(
            style_bible=StyleBible(look="cinematic"),
            segments=[
                Segment(index=2, type=SceneType.IMAGE, duration=3, prompt="a"),
                Segment(index=1, type=SceneType.IMAGE, duration=3, prompt="b"),
            ],
        )


def test_plan_needs_at_least_one_scene():
    with pytest.raises(ValidationError):
        Plan(style_bible=StyleBible(look="cinematic"), segments=[])


def test_segment_rejects_empty_prompt_and_zero_duration():
    with pytest.raises(ValidationError):
        Segment(index=1, type=SceneType.IMAGE, duration=3, prompt="")
    with pytest.raises(ValidationError):
        Segment(index=1, type=SceneType.IMAGE, duration=0, prompt="a")


def test_style_bible_prefix_skips_empty_parts():
    assert StyleBible(look="anime").as_prompt_prefix() == "Style: anime."
    full = StyleBible(look="anime", characters="CAT: orange", world="Tokyo")
    assert full.as_prompt_prefix() == "Style: anime. Characters: CAT: orange. World: Tokyo."


# ── Script ─────────────────────────────────────────────────────────────────


def test_script_line_pacing():
    line = ScriptLine(scene_index=1, start=0, end=2, text="one two three four five")
    assert line.duration == 2
    assert line.words_per_second == 2.5


def test_script_line_must_end_after_start():
    with pytest.raises(ValidationError, match="after start"):
        ScriptLine(scene_index=1, start=3, end=3, text="hello")


def test_script_full_text():
    script = Script(
        lines=[
            ScriptLine(scene_index=1, start=0, end=3, text="Beyond our world."),
            ScriptLine(scene_index=2, start=3, end=8, text="One astronaut dares."),
        ]
    )
    assert script.full_text == "Beyond our world. One astronaut dares."


# ── Options ────────────────────────────────────────────────────────────────


def test_job_options_defaults_and_limits():
    options = JobOptions()
    assert options.duration_seconds == 15
    assert options.aspect_ratio.frame_size == (1080, 1920)
    with pytest.raises(ValidationError):
        JobOptions(duration_seconds=120)


def test_frame_sizes():
    assert AspectRatio("16:9").frame_size == (1920, 1080)
    assert AspectRatio("1:1").frame_size == (1080, 1080)


# ── Scene media ────────────────────────────────────────────────────────────


def test_scene_media_versions():
    scene = SceneMedia(scene_index=1)
    assert scene.current_file is None
    assert scene.next_version == 1
    scene.versions += ["media/scene_1_v1.png", "media/scene_1_v2.png"]
    assert scene.current_file == "media/scene_1_v2.png"
    assert scene.next_version == 3


# ── Job ────────────────────────────────────────────────────────────────────


def test_new_job_has_id_and_starts():
    job = Job(prompt="space adventure")
    assert len(job.id) == 12
    assert job.status == JobStatus.STARTED


def test_job_follows_the_happy_path():
    job = Job(prompt="space adventure")
    path = [
        JobStatus.PLANNING,
        JobStatus.AWAITING_PLAN_REVIEW,
        JobStatus.SCRIPTING,
        JobStatus.GENERATING,
        JobStatus.AWAITING_MEDIA_REVIEW,
        JobStatus.RENDERING,
        JobStatus.AWAITING_FINAL_REVIEW,
        JobStatus.DONE,
    ]
    for status in path:
        job.move_to(status)
    assert job.status == JobStatus.DONE


def test_a_job_with_no_plan_review_goes_on_to_the_script_but_skips_nothing_else():
    job = Job(prompt="space adventure", status=JobStatus.PLANNING)
    with pytest.raises(InvalidTransition, match="planning"):
        job.move_to(JobStatus.GENERATING)  # the script must be written first
    job.move_to(JobStatus.SCRIPTING)  # an "auto" job: no plan review (agent/tools.py plan_storyboard)
    assert job.status == JobStatus.SCRIPTING


def test_job_cannot_render_straight_after_planning():
    job = Job(prompt="space adventure", status=JobStatus.AWAITING_PLAN_REVIEW)
    with pytest.raises(InvalidTransition):
        job.move_to(JobStatus.RENDERING)


def test_edit_loops_are_allowed():
    job = Job(prompt="x", status=JobStatus.AWAITING_PLAN_REVIEW)
    job.move_to(JobStatus.PLANNING)  # user asked for an edit
    job = Job(prompt="x", status=JobStatus.AWAITING_MEDIA_REVIEW)
    job.move_to(JobStatus.GENERATING)  # user asked for regeneration


def test_final_statuses_are_dead_ends_except_editing_an_approved_video():
    for status in (JobStatus.CANCELLED, JobStatus.EXPIRED, JobStatus.FAILED):
        assert allowed_moves(status) == set()
    assert allowed_moves(JobStatus.DONE) == {JobStatus.AWAITING_FINAL_REVIEW}


def test_any_live_job_can_be_cancelled():
    for status in JobStatus:
        if status not in {JobStatus.DONE, JobStatus.CANCELLED, JobStatus.EXPIRED, JobStatus.FAILED}:
            assert JobStatus.CANCELLED in allowed_moves(status), status


def test_only_waiting_jobs_expire_and_only_working_jobs_are_interrupted():
    assert JobStatus.EXPIRED in allowed_moves(JobStatus.AWAITING_PLAN_REVIEW)
    assert JobStatus.EXPIRED not in allowed_moves(JobStatus.GENERATING)
    assert JobStatus.INTERRUPTED in allowed_moves(JobStatus.GENERATING)
    assert JobStatus.INTERRUPTED not in allowed_moves(JobStatus.AWAITING_PLAN_REVIEW)


def test_interrupted_job_can_resume_its_step():
    job = Job(prompt="x", status=JobStatus.INTERRUPTED)
    job.move_to(JobStatus.GENERATING)


def test_move_updates_timestamp():
    job = Job(prompt="x")
    before = job.updated_at
    job.move_to(JobStatus.PLANNING)
    assert job.updated_at >= before


def test_all_scenes_approved():
    job = Job(prompt="x")
    assert not job.all_scenes_approved  # no scenes yet
    job.scenes = [SceneMedia(scene_index=1, status=SceneStatus.APPROVED), SceneMedia(scene_index=2)]
    assert not job.all_scenes_approved
    job.scene(2).status = SceneStatus.APPROVED
    assert job.all_scenes_approved


def test_scene_lookup_fails_clearly():
    with pytest.raises(KeyError, match="no scene 9"):
        Job(prompt="x").scene(9)


def test_budget():
    job = Job(prompt="x", options=JobOptions(budget_credits=100), credits_spent=70)
    assert job.credits_left == 30
    assert job.can_afford(30)
    assert not job.can_afford(31)


def test_job_round_trips_through_json():
    job = Job(prompt="space", plan=make_plan(), scenes=[SceneMedia(scene_index=1)])
    restored = Job.model_validate_json(job.model_dump_json())
    assert restored == job
