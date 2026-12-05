"""Print the 8 quality metrics of jobs you have already made. Free: no AI is called.

    uv run python -m evals.report                 every job that has a final video
    uv run python -m evals.report 53a24fe4f44e    just these jobs
"""

import sys

from evals.metrics import job_metrics, missed_targets
from shared.config import get_settings
from shared.events import EventLog
from shared.job_store import load_job
from shared.paths import JobPaths


def main() -> None:
    jobs_dir = get_settings().jobs_dir
    wanted = sys.argv[1:]
    job_ids = wanted or sorted(folder.name for folder in jobs_dir.glob("*") if folder.is_dir())

    for job_id in job_ids:
        try:
            job = load_job(jobs_dir, job_id)
        except (ValueError, FileNotFoundError) as error:
            print(f"\n{job_id}: cannot read it ({error})")
            continue
        if not wanted and not job.final_videos:
            continue

        paths = JobPaths.for_job(jobs_dir, job_id)
        video = paths.absolute(job.final_videos[-1]) if job.final_videos else None
        metrics = job_metrics(job, EventLog(paths.events_file).read(), video)
        missed = missed_targets(metrics, job)

        print(f"\n{job.id}  {job.prompt[:60]}")
        for name, value in metrics.items():
            if value is None:
                shown = "-"
            elif isinstance(value, float):
                shown = f"{value:.2f}"
            else:
                shown = str(value)
            print(f"  {name:<20}{shown:<8}{'MISSED TARGET' if name in missed else ''}")


if __name__ == "__main__":
    main()
