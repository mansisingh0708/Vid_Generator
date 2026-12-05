import shutil
import wave

import pytest

from core.media.audio_sync import (
    AudioError,
    PlacedLine,
    build_voice_track,
    read_wav,
    speed_up,
    wav_duration,
    write_wav,
)
from tests.fakes import silence

RATE = 24000
needs_ffmpeg = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is not installed")


def tone(seconds: float, value: int) -> bytes:
    """``seconds`` of audio where every sample is ``value`` (easy to spot in tests)."""
    return value.to_bytes(2, "little", signed=True) * round(seconds * RATE)


def sample_at(pcm: bytes, seconds: float) -> int:
    index = round(seconds * RATE) * 2
    return int.from_bytes(pcm[index : index + 2], "little", signed=True)


def test_write_read_and_measure(tmp_path):
    file = tmp_path / "a.wav"
    write_wav(file, silence(1.5), RATE)
    pcm, rate = read_wav(file)
    assert rate == RATE
    assert len(pcm) == 1.5 * RATE * 2
    assert wav_duration(file) == 1.5


def test_read_rejects_stereo(tmp_path):
    file = tmp_path / "stereo.wav"
    with wave.open(str(file), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(400))
    with pytest.raises(AudioError, match="mono"):
        read_wav(file)


def test_lines_are_placed_at_their_start_times(tmp_path):
    first, second = tmp_path / "1.wav", tmp_path / "2.wav"
    write_wav(first, tone(1.0, 100), RATE)   # 1 s line in a 0–3 s slot
    write_wav(second, tone(2.0, 200), RATE)  # 2 s line in a 3–5 s slot

    track = tmp_path / "voice.wav"
    build_voice_track([PlacedLine(first, 0, 3), PlacedLine(second, 3, 5)], total_seconds=5, target=track)

    pcm, _ = read_wav(track)
    assert wav_duration(track) == 5
    assert sample_at(pcm, 0.5) == 100   # first line
    assert sample_at(pcm, 2.0) == 0     # silence after the first line
    assert sample_at(pcm, 3.5) == 200   # second line starts exactly at 3 s


def test_a_line_is_cut_at_the_end_of_its_slot(tmp_path):
    long_line = tmp_path / "long.wav"
    write_wav(long_line, tone(4.0, 100), RATE)
    track = tmp_path / "voice.wav"
    build_voice_track([PlacedLine(long_line, 0, 2)], total_seconds=5, target=track)
    pcm, _ = read_wav(track)
    assert sample_at(pcm, 1.9) == 100
    assert sample_at(pcm, 2.5) == 0


def test_lines_must_share_a_sample_rate(tmp_path):
    a, b = tmp_path / "a.wav", tmp_path / "b.wav"
    write_wav(a, silence(1), RATE)
    write_wav(b, silence(1, 16000), 16000)
    with pytest.raises(AudioError, match="16000 Hz"):
        build_voice_track([PlacedLine(a, 0, 1), PlacedLine(b, 1, 2)], 2, tmp_path / "out.wav")


def test_no_lines_is_an_error(tmp_path):
    with pytest.raises(AudioError):
        build_voice_track([], 5, tmp_path / "out.wav")


def test_speed_up_explains_missing_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    source = tmp_path / "a.wav"
    write_wav(source, silence(1), RATE)
    with pytest.raises(AudioError, match="FFmpeg is not installed"):
        speed_up(source, tmp_path / "b.wav", 1.1)


@needs_ffmpeg
def test_speed_up_shortens_and_keeps_the_format(tmp_path):
    source, target = tmp_path / "a.wav", tmp_path / "b.wav"
    write_wav(source, tone(2.2, 1000), RATE)
    speed_up(source, target, 1.1)
    assert wav_duration(target) == pytest.approx(2.0, abs=0.05)
    assert read_wav(target)[1] == RATE
