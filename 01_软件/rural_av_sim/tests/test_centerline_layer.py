"""The optional "中线识别" layer draws the recognised road centre and nothing else."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

# Windows needs torch DLLs loaded before Qt.
from ruralav import pipeline  # noqa: F401,E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from ruralav.config import load_config  # noqa: E402
from ruralav.gui.main_window import MainWindow  # noqa: E402
from ruralav.types import FrameResult, RoadGeometry, SteeringOutput  # noqa: E402
from ruralav.viz.render import C_CENTER, DEFAULT_LAYERS, LAYERS, Renderer  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _draw(road, layers=None, **result_fields):
    renderer = Renderer(load_config())
    renderer.tp.panel = lambda *args, **kwargs: None
    selected = {key: False for key in DEFAULT_LAYERS}
    selected.update(layers if layers is not None else {"centerline": True})
    image = np.full((720, 1280, 3), 100, np.uint8)
    result = FrameResult(0, 0., road, SteeringOutput(), **result_fields)
    return image, renderer.draw(image, result, selected)


def _road(status="ok", **fields):
    centre = np.column_stack((np.linspace(500., 700., 64), np.linspace(700., 300., 64)))
    return RoadGeometry(status=status, center_px=centre, ref_px=centre+[150., 0.], **fields)


def _changed(image, painted):
    return np.any(painted != image, axis=2)


def test_layer_is_listed_between_edges_and_corridor_and_off_by_default():
    assert LAYERS["centerline"] == "中线识别"
    assert list(LAYERS) == list(DEFAULT_LAYERS)
    keys = list(LAYERS)
    assert keys.index("edges") < keys.index("centerline") < keys.index("corridor")
    assert DEFAULT_LAYERS["centerline"] is False
    assert not {"center", "reference", "raw_points"}.intersection(LAYERS)


def test_centre_line_is_drawn_only_when_selected():
    image, painted = _draw(_road())
    changed = _changed(image, painted)
    assert changed.any()
    assert np.any(np.all(painted[498:503, 598:603] == C_CENTER, axis=2))      # the centre line itself
    # Only the centre line: nothing near the reference path 150 px to its right.
    rows, columns = np.nonzero(changed)
    expected = np.interp(rows, np.linspace(300., 700., 64), np.linspace(700., 500., 64))
    assert np.max(np.abs(columns-expected)) <= 5
    image, untouched = _draw(_road(), layers={})
    assert np.array_equal(untouched, image)


@pytest.mark.parametrize("road", [_road("fail"), RoadGeometry(status="ok"),
                                  RoadGeometry(status="ok", center_px=np.full((8, 2), np.nan))])
def test_nothing_is_drawn_without_a_recognised_centre(road):
    image, painted = _draw(road)
    assert np.array_equal(painted, image)


def test_centre_carried_over_from_earlier_frames_is_dashed():
    image, solid = _draw(_road("low"))
    _, dashed = _draw(_road("hold"))
    solid_rows = np.flatnonzero(_changed(image, solid).any(axis=1))
    dashed_rows = np.flatnonzero(_changed(image, dashed).any(axis=1))
    assert len(dashed_rows) and set(dashed_rows) <= set(solid_rows)
    assert np.all(np.diff(solid_rows) == 1)               # one continuous stroke
    assert np.sum(np.diff(dashed_rows) > 1) >= 5          # several separate dashes
    assert .35 < len(dashed_rows)/len(solid_rows) < .85


def test_points_outside_the_image_are_skipped():
    road = _road()
    road.center_px = np.vstack((road.center_px, [[5000., -400.], [np.nan, np.nan], [640., 9000.]]))
    image, painted = _draw(road)
    _, reference = _draw(_road())
    assert np.array_equal(painted, reference)


def test_centre_line_is_not_painted_on_the_wiper():
    wiper = np.zeros((180, 320), np.uint8)
    wiper[100:150] = 1                                     # image rows 400..599
    image, painted = _draw(_road(), wiper_mask=wiper)
    changed = _changed(image, painted)
    assert changed[300:400].any() and changed[600:700].any()
    assert not changed[400:600].any()


def test_checkbox_toggles_the_layer_and_export_receives_it(app):
    window = MainWindow()
    sent = []
    window._send = lambda *command: sent.append(command)
    try:
        box = window.layer_boxes["centerline"]
        assert box.text() == "中线识别"
        assert not box.isChecked()
        box.setChecked(True)
        assert sent[-1] == ("layers", {"centerline": True})
        box.setChecked(False)
        assert sent[-1] == ("layers", {"centerline": False})
        assert list(window.layer_boxes) == list(LAYERS)
    finally:
        window.close()
