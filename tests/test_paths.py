from pathlib import Path

import pytest

from shared.paths import JobPaths


def test_layout(tmp_path):
    paths = JobPaths.for_job(tmp_path, "abc123abc123")
    assert paths.root == tmp_path / "abc123abc123"
    assert paths.scene_file(3, 2, "mp4") == paths.root / "media" / "scene_3_v2.mp4"
    assert paths.scene_file(1, 1, ".png").name == "scene_1_v1.png"
    assert paths.voice_line_file(4).name == "line_4.wav"
    assert paths.final_video_file(2).name == "final_v2.mp4"
    assert paths.events_file.name == "events.jsonl"


def test_create_makes_folders(tmp_path):
    paths = JobPaths.for_job(tmp_path, "abc123abc123")
    paths.create()
    assert paths.media_dir.is_dir() and paths.audio_dir.is_dir() and paths.output_dir.is_dir()
    paths.create()  # safe to call twice


@pytest.mark.parametrize("bad_id", ["../../etc", "ABC123ABC123", "short", "abc123abc123/x", ""])
def test_rejects_unsafe_job_ids(tmp_path, bad_id):
    with pytest.raises(ValueError, match="Invalid job id"):
        JobPaths.for_job(tmp_path, bad_id)


def test_relative_and_absolute_round_trip(tmp_path):
    paths = JobPaths.for_job(tmp_path, "abc123abc123")
    file = paths.scene_file(1, 1, "png")
    stored = paths.relative(file)
    assert stored == "media/scene_1_v1.png"  # forward slashes on every OS
    assert paths.absolute(stored) == file


def test_relative_refuses_files_outside_the_job(tmp_path):
    paths = JobPaths.for_job(tmp_path, "abc123abc123")
    with pytest.raises(ValueError):
        paths.relative(Path(tmp_path / "elsewhere.png"))
