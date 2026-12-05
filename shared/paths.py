"""Where each job's files live.

Every job gets its own folder, and files are versioned instead of
overwritten:

    data/jobs/{job_id}/
    ├── media/    scene_1_v1.png, scene_3_v2.mp4, ...
    ├── audio/    line_1.wav, ..., voice.wav
    ├── output/   final_v1.mp4, final_v2.mp4, ...
    └── events.jsonl

The Job record itself is in data/jobs/jobs.db (shared/job_store.py).
"""

import re
from dataclasses import dataclass
from pathlib import Path

_JOB_ID = re.compile(r"^[a-f0-9]{12}$")


@dataclass(frozen=True)
class JobPaths:
    root: Path

    @classmethod
    def for_job(cls, jobs_dir: Path, job_id: str) -> "JobPaths":
        # Job IDs come from URLs, so reject anything that could escape the
        # jobs folder (like "../../etc").
        if not _JOB_ID.match(job_id):
            raise ValueError(f"Invalid job id: {job_id!r}")
        return cls(jobs_dir / job_id)

    @property
    def media_dir(self) -> Path:
        return self.root / "media"

    @property
    def audio_dir(self) -> Path:
        return self.root / "audio"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def events_file(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def voice_file(self) -> Path:
        return self.audio_dir / "voice.wav"

    def create(self) -> None:
        for folder in (self.media_dir, self.audio_dir, self.output_dir):
            folder.mkdir(parents=True, exist_ok=True)

    def scene_file(self, scene_index: int, version: int, extension: str) -> Path:
        return self.media_dir / f"scene_{scene_index}_v{version}.{extension.lstrip('.')}"

    def voice_line_file(self, line_number: int) -> Path:
        return self.audio_dir / f"line_{line_number}.wav"

    def final_video_file(self, version: int) -> Path:
        return self.output_dir / f"final_v{version}.mp4"

    def relative(self, path: Path) -> str:
        """How a file is stored in the Job record: relative to the job folder."""
        return path.relative_to(self.root).as_posix()

    def absolute(self, relative_path: str) -> Path:
        return self.root / relative_path
