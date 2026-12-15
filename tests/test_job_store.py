"""The SQLite job store and what happens after a server restart."""

import threading
from datetime import timedelta

import pytest

from shared.job_store import editing_job, list_jobs, load_job, recover_jobs, save_job
from shared.schemas import Job, JobStatus, Plan, SceneMedia, SceneStatus, utc_now

PLAN = Plan.model_validate({
    "style_bible": {"look": "watercolour"},
    "segments": [{"index": 1, "type": "image", "duration": 5, "prompt": "a fox"},
                 {"index": 2, "type": "video", "duration": 5, "prompt": "the fox runs"}],
})


def job_at(status: JobStatus, hours_ago: float = 0) -> Job:
    job = Job(prompt="a fox", plan=PLAN, scenes=[SceneMedia(scene_index=1), SceneMedia(scene_index=2)])
    job.status = status
    job.updated_at = utc_now() - timedelta(hours=hours_ago)
    return job


def test_a_saved_job_loads_back_the_same(tmp_path):
    job = job_at(JobStatus.GENERATING)
    save_job(job, tmp_path)
    assert load_job(tmp_path, job.id) == job
    assert (tmp_path / job.id).is_dir()  # the folder for its files is ready


def test_saving_again_replaces_the_job(tmp_path):
    job = job_at(JobStatus.GENERATING)
    save_job(job, tmp_path)
    job.credits_spent = 16
    save_job(job, tmp_path)
    assert load_job(tmp_path, job.id).credits_spent == 16
    assert len(list_jobs(tmp_path)) == 1


def test_jobs_are_listed_newest_first(tmp_path):
    old, new = job_at(JobStatus.DONE, hours_ago=5), job_at(JobStatus.DONE)
    save_job(new, tmp_path)
    save_job(old, tmp_path)
    assert [job.id for job in list_jobs(tmp_path)] == [new.id, old.id]


def test_unknown_and_malformed_ids(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_job(tmp_path, "0123456789ab")
    with pytest.raises(ValueError):
        load_job(tmp_path, "../../etc")


def test_an_old_job_json_is_copied_in(tmp_path):
    job = job_at(JobStatus.DONE)
    (tmp_path / job.id).mkdir()
    (tmp_path / job.id / "job.json").write_text(job.model_dump_json(), encoding="utf-8")

    recover_jobs(tmp_path)
    assert [found.id for found in list_jobs(tmp_path)] == [job.id]


def test_after_a_restart_working_jobs_are_interrupted_and_can_resume(tmp_path):
    job = job_at(JobStatus.GENERATING)
    job.scene(1).status = SceneStatus.READY
    job.scene(2).status = SceneStatus.GENERATING
    job.scene(2).task_id = "kie-123"  # a clip that was already bought
    save_job(job, tmp_path)

    notes = recover_jobs(tmp_path)

    job = load_job(tmp_path, job.id)
    assert job.status == JobStatus.INTERRUPTED and job.resume_status == JobStatus.GENERATING
    assert job.scene(1).status == SceneStatus.READY      # finished work is kept
    assert job.scene(2).status == SceneStatus.PENDING     # half-made work starts again...
    assert job.scene(2).task_id == "kie-123"              # ...waiting for the same clip
    assert len(notes) == 1 and "interrupted" in notes[0]


def test_a_half_made_rejected_scene_keeps_the_users_note(tmp_path):
    job = job_at(JobStatus.GENERATING)
    job.scene(1).status, job.scene(1).feedback = SceneStatus.GENERATING, "brighter"
    save_job(job, tmp_path)
    recover_jobs(tmp_path)
    assert load_job(tmp_path, job.id).scene(1).status == SceneStatus.REJECTED


def test_an_approved_video_opened_again_and_left_is_done_again_not_deleted(tmp_path):
    left = job_at(JobStatus.AWAITING_FINAL_REVIEW, hours_ago=30)
    left.reopened = True
    save_job(left, tmp_path)
    recover_jobs(tmp_path)
    job = load_job(tmp_path, left.id)
    assert job.status == JobStatus.DONE and not job.reopened


def test_reviews_nobody_answered_for_a_day_expire(tmp_path):
    stale = job_at(JobStatus.AWAITING_PLAN_REVIEW, hours_ago=30)
    fresh = job_at(JobStatus.AWAITING_PLAN_REVIEW, hours_ago=1)
    finished = job_at(JobStatus.DONE, hours_ago=100)
    for job in (stale, fresh, finished):
        save_job(job, tmp_path)

    recover_jobs(tmp_path)

    assert load_job(tmp_path, stale.id).status == JobStatus.EXPIRED
    assert load_job(tmp_path, fresh.id).status == JobStatus.AWAITING_PLAN_REVIEW
    assert load_job(tmp_path, finished.id).status == JobStatus.DONE


def test_changes_made_at_the_same_moment_are_all_kept(tmp_path):
    """Background work, a worker and the web page may all change a job at once. With a plain
    load + save, two of them read the same job and one change is lost; editing_job prevents that."""
    job = job_at(JobStatus.GENERATING)
    save_job(job, tmp_path)

    def add_one():
        with editing_job(tmp_path, job.id) as latest:
            latest.credits_spent += 1

    threads = [threading.Thread(target=add_one) for _ in range(20)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert load_job(tmp_path, job.id).credits_spent == 20


def test_a_change_that_fails_is_not_saved(tmp_path):
    job = job_at(JobStatus.GENERATING)
    save_job(job, tmp_path)
    with pytest.raises(RuntimeError):
        with editing_job(tmp_path, job.id) as latest:
            latest.title = "half done"
            raise RuntimeError("something went wrong")
    assert load_job(tmp_path, job.id).title is None
