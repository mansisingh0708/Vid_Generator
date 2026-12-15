"""Every job is saved in one database, so the web app can list the jobs and a
server restart loses nothing.

    save_job(job, jobs_dir)
    job = load_job(jobs_dir, job_id)
    with editing_job(jobs_dir, job_id) as job:  # load, change, save: nobody else changes it in between
        job.title = "Fox film"
    jobs = list_jobs(jobs_dir)                  # newest first; list_jobs(jobs_dir, owner="sam") for one user
    rows = job_summaries(jobs_dir, owner="sam") # the same, but only id, title, prompt, status, updated_at: quick
    delete_job(jobs_dir, job_id)                # the record and every file of the job
    notes = recover_jobs(jobs_dir)              # once, when the server starts
    notes = interrupt_stopped_jobs(jobs_dir, is_running, quiet_minutes=3)
    notes = tidy_old_jobs(jobs_dir)             # expire old reviews and delete expired files

The database itself (SQLite, or Postgres when DATABASE_URL is set) and its
tables are in shared/database.py. Each job is one JobRow: the whole Job as
JSON, plus its owner, status, prompt and dates so lists are quick to read.
Every call opens its own session, so the background threads that make
pictures and clips can save at the same time.

Jobs made before the database existed were saved as job.json in their own
folder. They are copied into the database the first time they are loaded.
"""

import shutil
import threading
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

from sqlalchemy import select

from shared.config import FILE_RETENTION_DAYS, REVIEW_EXPIRY_HOURS
from shared.database import JobRow, open_session
from shared.paths import JobPaths
from shared.schemas import AWAITING_STATUSES, WORKING_STATUSES, Job, JobStatus, SceneStatus, utc_now

OLD_JOB_FILE = "job.json"
KEEP_FILE = "KEEP"  # a file with this name in a job's folder stops its files being deleted

_job_locks: dict[str, threading.Lock] = {}  # job ID -> its lock (see editing_job)
_job_locks_lock = threading.Lock()


def save_job(job: Job, jobs_dir: Path) -> None:
    JobPaths.for_job(jobs_dir, job.id).root.mkdir(parents=True, exist_ok=True)
    with open_session(jobs_dir) as db:
        row = db.get(JobRow, job.id)
        if row is None:  # a new job
            row = JobRow(id=job.id)
            db.add(row)
        _fill_row(row, job)
        db.commit()


@contextmanager
def editing_job(jobs_dir: Path, job_id: str):
    """Load the job, let the caller change it, then save it. Use this whenever the job
    may be changed by someone else at the same moment (background work, a worker, the
    web page): with a plain load_job + save_job, one of two changes would be lost.

    Two locks make others wait their turn: a lock in this program (for its threads),
    and with Postgres a lock on the job's row (for other programs: SELECT ... FOR UPDATE).
    Keep the work inside the ``with`` block short. If it raises, nothing is saved."""
    load_job(jobs_dir, job_id)  # checks the ID, and copies an old job.json in
    with _job_lock(job_id), open_session(jobs_dir) as db:
        row = db.get(JobRow, job_id, with_for_update=True)  # SQLite has no row locks and skips this
        if row is None:
            raise FileNotFoundError(f"There is no job {job_id!r}")  # deleted a moment ago
        job = Job.model_validate_json(row.data)
        yield job
        _fill_row(row, job)
        db.commit()


def _job_lock(job_id: str) -> threading.Lock:
    with _job_locks_lock:
        if len(_job_locks) > 10_000:  # forget locks nobody holds, so the dict stays small
            for key in [key for key, lock in _job_locks.items() if not lock.locked()]:
                del _job_locks[key]
        return _job_locks.setdefault(job_id, threading.Lock())


def _fill_row(row: JobRow, job: Job) -> None:
    """Copy the job into its database row."""
    row.owner = job.owner
    row.title = job.title
    row.status = job.status.value
    row.prompt = job.prompt
    row.created_at = job.created_at.isoformat()
    row.updated_at = job.updated_at.isoformat()
    row.data = job.model_dump_json()


def load_job(jobs_dir: Path, job_id: str) -> Job:
    """The saved job. ValueError for a malformed ID, FileNotFoundError if there is no such job."""
    folder = JobPaths.for_job(jobs_dir, job_id).root  # rejects IDs like "../../etc"
    with open_session(jobs_dir) as db:
        row = db.get(JobRow, job_id)
    if row:
        return Job.model_validate_json(row.data)

    old_file = folder / OLD_JOB_FILE
    if old_file.is_file():
        job = Job.model_validate_json(old_file.read_text(encoding="utf-8"))
        save_job(job, jobs_dir)
        return job
    raise FileNotFoundError(f"There is no job {job_id!r}")


def list_jobs(jobs_dir: Path, owner: str | None = None, limit: int | None = None,
              statuses=None) -> list[Job]:
    """Every job, newest first. With ``owner``, only that user's jobs; with ``statuses``, only jobs in those."""
    query = _newest_first(select(JobRow.data), owner, limit)
    if statuses is not None:
        query = query.where(JobRow.status.in_([status.value for status in statuses]))
    with open_session(jobs_dir) as db:
        all_data = db.scalars(query).all()
    return [Job.model_validate_json(data) for data in all_data]


def job_summaries(jobs_dir: Path, owner: str | None = None, limit: int | None = None) -> list[dict]:
    """Like list_jobs, but only each job's id, title, prompt, status and updated_at. The load
    test showed why: reading 100 whole jobs for a list took ~0.2 s of the server's time."""
    query = _newest_first(select(JobRow.id, JobRow.title, JobRow.prompt, JobRow.status, JobRow.updated_at),
                          owner, limit)
    with open_session(jobs_dir) as db:
        rows = db.execute(query).all()
    return [{"id": row.id, "title": row.title, "prompt": row.prompt, "status": row.status,
             "updated_at": row.updated_at} for row in rows]


def delete_job(jobs_dir: Path, job_id: str) -> None:
    """Forget the job: its record and its folder (pictures, clips, voice, videos, event log)."""
    folder = JobPaths.for_job(jobs_dir, job_id).root  # rejects IDs like "../../etc"
    with open_session(jobs_dir) as db:
        row = db.get(JobRow, job_id)
        if row:
            db.delete(row)
            db.commit()
    shutil.rmtree(folder, ignore_errors=True)


def _newest_first(query, owner: str | None, limit: int | None):
    """Add "only this owner", "newest first" and "at most ``limit``" to a query."""
    if owner is not None:
        query = query.where(JobRow.owner == owner)
    query = query.order_by(JobRow.updated_at.desc())
    if limit is not None:
        query = query.limit(limit)
    return query


def recover_jobs(jobs_dir: Path, is_running=lambda job_id: False) -> list[str]:
    """Tidy up after a restart. Call it once when the server starts.

    * Old job.json jobs are copied into the database.
    * A job that was being worked on becomes INTERRUPTED (see interrupt_stopped_jobs),
      unless ``is_running(job_id)`` says a worker process is still on it.
    * Old jobs are expired and cleaned up (see tidy_old_jobs).

    Returns one line for each job that changed.
    """
    for old_file in jobs_dir.glob(f"*/{OLD_JOB_FILE}"):
        try:
            load_job(jobs_dir, old_file.parent.name)  # copies it in if it is not there yet
        except ValueError:
            continue  # not a job folder, or an unreadable file
    return interrupt_stopped_jobs(jobs_dir, is_running) + tidy_old_jobs(jobs_dir)


def interrupt_stopped_jobs(jobs_dir: Path, is_running=lambda job_id: False, quiet_minutes: float = 0) -> list[str]:
    """A job marked as being worked on, that nothing is working on any more (the
    server restarted, or a worker crashed), becomes INTERRUPTED. It remembers the
    step it was at, so the user can resume it. Its half-made scenes start again; a
    scene whose clip was already bought keeps the task ID, so resuming waits for
    that same clip instead of buying a new one.

    Only jobs unchanged for ``quiet_minutes`` are touched, so a job that was just
    handed to a worker is left alone. Returns one line for each job that changed.
    """
    limit = utc_now() - timedelta(minutes=quiet_minutes)
    notes = []
    for found in list_jobs(jobs_dir, statuses=WORKING_STATUSES | {JobStatus.NEEDS_INPUT}):
        half_made = any(scene.status == SceneStatus.GENERATING for scene in found.scenes)
        if found.status == JobStatus.NEEDS_INPUT and not half_made:
            continue  # waiting for the user, with nothing half-made: nothing to change
        if found.updated_at > limit or is_running(found.id):
            continue
        try:
            with editing_job(jobs_dir, found.id) as job:
                if job.updated_at != found.updated_at:
                    continue  # someone changed it a moment ago: leave it as it is now
                if job.status in WORKING_STATUSES:
                    job.resume_status = job.status
                    job.move_to(JobStatus.INTERRUPTED)
                    notes.append(f"{job.id} was interrupted while '{job.resume_status}'; it can be resumed")
                restart_unfinished_scenes(job)
        except FileNotFoundError:
            continue  # deleted a moment ago
    return notes


def restart_unfinished_scenes(job: Job) -> None:
    """Background work stops when the program stops, so scenes it was making start again.
    A clip that was already bought keeps its task ID: it is waited for, not bought again."""
    for scene in job.scenes:
        if scene.status == SceneStatus.GENERATING:
            if scene.feedback:
                scene.status = SceneStatus.REJECTED
            else:
                scene.status = SceneStatus.PENDING


def tidy_old_jobs(jobs_dir: Path) -> list[str]:
    """Safe to call while the server runs (it calls this every hour).

    * A job nobody reviewed for REVIEW_EXPIRY_HOURS becomes EXPIRED.
    * FILE_RETENTION_DAYS after that, its pictures, clips, voice and videos are
      deleted. The job record and event log are kept, and so is every file of a
      job whose folder has a file named KEEP.

    Returns one line for each job that changed.
    """
    review_limit = utc_now() - timedelta(hours=REVIEW_EXPIRY_HOURS)
    file_limit = utc_now() - timedelta(days=FILE_RETENTION_DAYS)
    notes = []
    for found in list_jobs(jobs_dir, statuses=AWAITING_STATUSES):
        if found.updated_at >= review_limit:
            continue
        try:
            with editing_job(jobs_dir, found.id) as job:
                if job.updated_at != found.updated_at:
                    continue  # the user answered a moment ago
                if job.reopened:  # it was approved once: left as it was, it is approved again, never deleted
                    job.move_to(JobStatus.DONE)
                    job.reopened = False
                else:
                    job.move_to(JobStatus.EXPIRED)
        except FileNotFoundError:
            continue
        if job.status == JobStatus.DONE:
            notes.append(f"{job.id}: opened again but not changed for {REVIEW_EXPIRY_HOURS} h, so it is done again")
            continue
        notes.append(f"{job.id} expired: nobody reviewed it for {REVIEW_EXPIRY_HOURS} h. "
                     f"Its files will be deleted in {FILE_RETENTION_DAYS} days.")
    for job in list_jobs(jobs_dir, statuses={JobStatus.EXPIRED}):
        if job.updated_at < file_limit and _delete_files(JobPaths.for_job(jobs_dir, job.id)):
            notes.append(f"{job.id}: deleted the files of this expired job")
    return notes


def _delete_files(paths: JobPaths) -> bool:
    """Delete a job's media, audio and video folders. False if nothing was deleted."""
    if (paths.root / KEEP_FILE).exists():
        return False
    folders = [f for f in (paths.media_dir, paths.audio_dir, paths.output_dir) if f.is_dir()]
    for folder in folders:
        shutil.rmtree(folder)
    return bool(folders)
