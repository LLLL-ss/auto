"""What was opened is closed again when a later step fails.

The front-end process holds its models on the GPU until it is closed; nobody else can close it once the
object that started it is lost.
"""
import time
import types

import pytest

from ruralav import export
from ruralav import pipeline as pipeline_module
from ruralav.config import load_config
from ruralav.pipeline import Pipeline


def test_a_pipeline_that_fails_to_build_stops_the_front_end_process_it_started(monkeypatch):
    closed = []

    def start(self):
        self._remote = types.SimpleNamespace(close=lambda: closed.append(True))

    def missing_weights(*_):
        raise FileNotFoundError("segmentation weights")

    monkeypatch.setattr(Pipeline, "_start_remote", start)
    monkeypatch.setattr(pipeline_module, "resolve_device", lambda cfg: "cuda")
    monkeypatch.setattr(pipeline_module, "build_segmenter", missing_weights)
    with pytest.raises(FileNotFoundError):
        Pipeline(load_config(), "video.mp4", 1280, 720, front_process=True)
    assert closed == [True]


def test_a_pipeline_without_a_front_end_process_reports_the_original_error(monkeypatch):
    def missing_weights(*_):
        raise FileNotFoundError("segmentation weights")

    monkeypatch.setattr(pipeline_module, "resolve_device", lambda cfg: "cpu")
    monkeypatch.setattr(pipeline_module, "build_segmenter", missing_weights)
    with pytest.raises(FileNotFoundError, match="segmentation weights"):
        Pipeline(load_config(), "video.mp4", 1280, 720, front_process=True)


class Source:
    width, height, fps, frame_count = 64, 36, 16., 10

    def __init__(self, path, closed):
        self.closed = closed

    def seek(self, index):
        pass

    def read(self):
        return 0, None

    def close(self):
        self.closed.append("source")


class Pipe:
    def __init__(self, cfg, closed):
        self.cfg, self.cam, self.closed = cfg, None, closed

    def close(self):
        self.closed.append("pipeline")


def stub_session(monkeypatch, tmp_path):
    closed = []
    monkeypatch.setattr(export, "VideoSource", lambda path: Source(path, closed))
    monkeypatch.setattr(export, "Pipeline", lambda cfg, *args, **kwargs: Pipe(cfg, closed))
    monkeypatch.setattr(export, "Renderer", lambda *_: None)
    cfg = {"export": {"video": True, "out_dir": str(tmp_path), "centerline_points": 8, "fourcc": "mp4v"}}
    return cfg, closed


def test_an_export_that_cannot_create_its_video_closes_everything_it_opened(monkeypatch, tmp_path):
    cfg, closed = stub_session(monkeypatch, tmp_path)

    def no_video(*_):
        raise IOError("无法创建视频文件")

    monkeypatch.setattr(export, "VideoOut", no_video)
    with pytest.raises(IOError, match="无法创建视频文件"):
        export.export_session(cfg, "clip.mp4", tmp_path, 0., .5, True)
    assert closed == ["pipeline", "source"]
    folder, = tmp_path.iterdir()
    written = sorted(path.name for path in folder.iterdir())
    assert written == ["frames.csv", "obstacles.csv", "prediction.csv", "steering.csv", "steering_reference.csv"]
    for path in folder.iterdir():
        path.unlink()                                 # Windows refuses to delete a file that is still open


def test_an_export_into_an_existing_folder_closes_the_pipeline_and_the_video(monkeypatch, tmp_path):
    cfg, closed = stub_session(monkeypatch, tmp_path)
    for later in (0, 1):                              # the name carries the second in which the export starts
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(time.time() + later))
        (tmp_path / f"clip_{stamp}_0-8").mkdir()
    with pytest.raises(FileExistsError):
        export.export_session(cfg, "clip.mp4", tmp_path, 0., .5, False)
    assert closed == ["pipeline", "source"]


def test_a_failure_while_closing_one_file_still_closes_the_rest(monkeypatch, tmp_path):
    cfg, closed = stub_session(monkeypatch, tmp_path)

    class Video:
        def __init__(self, *_):
            pass

        def close(self):
            closed.append("video")
            raise OSError("cannot move the finished video")

    monkeypatch.setattr(export, "VideoOut", Video)
    with pytest.raises(OSError, match="cannot move"):
        export.export_session(cfg, "clip.mp4", tmp_path, 0., .5, True)
    assert closed == ["video", "pipeline", "source"]
