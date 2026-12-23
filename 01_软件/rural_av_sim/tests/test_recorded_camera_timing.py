"""Recorded capture gaps must survive playback, seeks and sampled comparisons."""
from contextlib import closing

import cv2
import numpy as np
import pytest

from ruralav.video import VideoSource
from tools.compare_camera_profiles import read_clip


def test_recorder_preserves_quick_successive_frames_and_a_later_gap(monkeypatch, tmp_path):
    from ruralav.live import LiveSource
    from test_live_source import FakeCapture

    # Supply a deterministic burst while retaining the real MP4/CSV writer thread.
    monkeypatch.setattr(LiveSource, "_open", lambda *args: FakeCapture(0))
    monkeypatch.setattr(LiveSource, "_grab_loop", lambda self: None)
    options = dict(record=True, record_dir=str(tmp_path), record_fps=10.)
    stamps = [0., .002100101, .002100502, .842000345]
    with closing(LiveSource("live:0", options)) as camera:
        for t in stamps[1:]:
            camera._record(np.zeros((48, 64, 3), np.uint8), camera._clock0 + t)
    with closing(VideoSource(camera.record_path)) as video:
        assert video.frame_count == len(stamps)
        assert [video.time_of(i) for i in range(video.frame_count)] == pytest.approx(stamps, rel=0., abs=2e-9)


@pytest.fixture
def recording(tmp_path):
    video = tmp_path / "live_camera0_fixture.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10., (64, 48))
    try:
        assert writer.isOpened()
        for i in range(5):
            writer.write(np.full((48, 64, 3), 40 * i, np.uint8))
    finally:
        writer.release()
    return video, tmp_path / "live_camera0_fixture_times.csv"


def _sidecar(path):
    path.write_bytes("record_frame,t_s,wall_time\n0,5.0,10\n1,5.1,11\n2,5.84,12\n3,5.9,13\n4,6.0,14\n".encode("utf-8-sig"))


def test_capture_clock_restarts_at_zero_and_stays_indexed_across_seeks(recording):
    video, times = recording
    _sidecar(times)
    with closing(VideoSource(video)) as source:
        assert source.fps == pytest.approx(10.)
        for index, expected in [(2, .84), (1, .1), (4, 1.), (0, 0.)]:
            source.seek(index)
            actual, image = source.read()
            assert actual == index and image.mean() == pytest.approx(40 * index, abs=6.)
            assert source.time_of(actual) == pytest.approx(expected)
        assert source.time_of(2) - source.time_of(1) == pytest.approx(.74)
        assert source.time_of(-1) < 0.
        assert source.time_of(source.frame_count) == source.duration_s == pytest.approx(1.1)


def test_profile_comparison_rebases_only_the_selected_clip_and_keeps_dropped_intervals(recording):
    video, times = recording
    _sidecar(times)
    frames, fps = read_clip(video, start=1, count=2, stride=2)
    assert fps == pytest.approx(10.)
    assert [i for i, _, _ in frames] == [1, 3]
    assert [t for _, t, _ in frames] == pytest.approx([0., .8])
    assert [image.mean() for _, _, image in frames] == pytest.approx([40., 120.], abs=6.)
    with pytest.raises(ValueError, match="Short recording"):
        read_clip(video, start=3, count=2, stride=2)


@pytest.mark.parametrize("defect", ["absent", "truncated", "extra", "missing_id", "duplicate_id", "reverse",
                                    "duplicate_time", "negative", "infinite", "nan", "bad_header", "bad_utf8",
                                    "incomplete_row", "bad_number"])
def test_unusable_clock_falls_back_to_fps_for_the_entire_video(recording, defect):
    video, times = recording
    if defect != "absent":
        _sidecar(times)
        data = times.read_bytes()
        changes = {"truncated": (b"4,6.0,14\n", b""), "extra": (b"14\n", b"14\n5,6.1,15\n"),
                   "missing_id": (b"2,5.84", b"8,5.84"), "duplicate_id": (b"2,5.84", b"1,5.84"),
                   "reverse": (b"5.84", b"5.07"), "duplicate_time": (b"5.84", b"5.1"),
                   "negative": (b"5.0", b"-1"), "infinite": (b"6.0", b"inf"), "nan": (b"5.84", b"nan"),
                   "bad_header": (b"record_frame", b"ignored"), "bad_utf8": (b"5.84", b"\xff"),
                   "incomplete_row": (b"4,6.0,14", b"4,6.0"), "bad_number": (b"6.0", b"six")}
        before, after = changes[defect]
        assert before in data
        times.write_bytes(data.replace(before, after))
    with closing(VideoSource(video)) as source:
        assert [source.time_of(i) for i in range(5)] == pytest.approx([0., .1, .2, .3, .4])
        assert source.duration_s == pytest.approx(.5)
    frames, _ = read_clip(video, start=1, count=2, stride=2)
    assert [t for _, t, _ in frames] == pytest.approx([0., .2])
