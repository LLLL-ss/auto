"""Offline lane preview must stay file-only and must never bridge a tracking gap."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from ruralav.perception.local_lane import LaneCamera
from tools.local_lane_preview import Preview, camera_model, evaluate


NATIVE = Path(__file__).resolve().parents[1] / 'configs/carla_town10hd_opt_calibration.yaml'
APPROX = (100., 1.35, 0., 0.)


def paint(cam, bend=0., sides=(-1, 1)):
    image = np.full((cam.height, cam.width, 3), 45, np.uint8)
    x = np.linspace(2., 16., 180)
    for side in sides:
        left = -(1.75 * side + bend * x ** 2)
        outer = np.column_stack(cam.ground_to_image(x, left + .07))
        inner = np.column_stack(cam.ground_to_image(x, left - .07))
        edge = np.rint(np.vstack([outer, inner[::-1]])).astype(np.int32)
        cv2.fillPoly(image, [edge], (235, 235, 235))
    return image


@pytest.mark.parametrize('bend', [-.015, 0., .015])
def test_original_geometry_exactly_matches_lane_camera(bend):
    cam, data = camera_model((640, 480), NATIVE)
    preview = Preview(cam)
    assert '未经验证' in data['status']
    image = paint(cam, bend)
    lane = preview.estimate(image)
    assert lane.valid and lane == LaneCamera().estimate(image)
    assert lane.center(7.) == pytest.approx(49. * bend, abs=.1)
    target = preview.draw(image, lane)
    assert target == pytest.approx(320 + 268.511 * 7. * bend, abs=4.)
    blank = paint(cam, sides=())
    before = blank.copy()
    missing = preview.estimate(blank)
    assert not missing.valid and preview.draw(blank, missing) is None
    np.testing.assert_array_equal(blank, before)


@pytest.mark.parametrize('bend', [-.015, .015])
def test_project_back_to_non_native_camera(bend):
    cam, data = camera_model((1280, 720), approx=(94., 1.5, 8., -3.))
    assert '估算' in data['status']
    preview = Preview(cam)
    image = paint(cam, bend)
    lane = preview.estimate(image)
    assert lane.valid
    u, v = cam.ground_to_image([7.], [-49 * bend])
    assert preview.draw(image, lane) == pytest.approx(u[0], abs=8.)
    assert image[round(v[0]), round(u[0]), 2] > 200
    with pytest.raises(ValueError, match='分辨率'):
        preview.estimate(image[:480, :640])


@pytest.mark.parametrize('approx', [None, (0., 1., 0., 0.), (120., -1., 0., 0.),
                                    (90., float('nan'), 0., 0.), (100., 1., 95., 0.)])
def test_reject_implicit_or_invalid_geometry(approx):
    with pytest.raises(ValueError):
        camera_model((640, 480), approx=approx)


@pytest.mark.parametrize('approx,nearest', [((31.63, 1.471, 3.99, .01), 6.5),
                                            ((30.91, 1.471, .49, -.68), 9.)])
def test_narrow_dashboard_geometry_fails_before_padding_can_invent_stripes(approx, nearest):
    cam, _ = camera_model((1280, 720), approx=approx)
    preview = Preview(cam)
    assert preview.visibility['nearest_visible_center_sample_m'] == nearest
    assert preview.visibility['near_anchor_rows'] == 0
    assert '5 m' in preview.visibility['warning']
    image = paint(cam)
    lane = preview.estimate(image)
    assert not lane.valid and lane.reason == 'near_out_of_view'
    assert preview.draw(image, lane) is None


def test_ground_homography_accounts_for_camera_to_front_and_positive_left(tmp_path):
    cam, _ = camera_model((640, 480), NATIVE)
    data = yaml.safe_load(NATIVE.read_text(encoding='utf-8'))
    front = data['vehicle']['camera_to_front_m']
    data['ground_homography'] = [[0., -front, cam.height_m * cam.fy + front * cam.cy],
                                 [-cam.height_m, 0., cam.height_m * cam.cx], [0., 1., -cam.cy]]
    del data['intrinsics']
    file = tmp_path / 'ground.yaml'
    file.write_text(yaml.safe_dump(data), encoding='utf-8')
    ground, meta = camera_model((640, 480), file)
    assert meta['model'] == 'homography'
    image = paint(cam, bend=-.015)
    assert Preview(ground).estimate(image) == LaneCamera().estimate(image)


def test_selfcal_requires_focal_foe_size_and_height_and_stays_unverified(tmp_path):
    data = dict(accepted_focal=True, accepted_foe=True, f_px=268.511, foe_u=320., foe_v=240.,
                cam_height_m=1.35, image_size=[640, 480], verified=True)
    file = tmp_path / 'selfcal.json'
    file.write_text(json.dumps(data), encoding='utf-8')
    cam, meta = camera_model((640, 480), file)
    assert '估算' in meta['status'] and not cam.calibrated
    assert Preview(cam).estimate(paint(cam)).valid
    with pytest.raises(ValueError, match='分辨率'):
        camera_model((1280, 720), file)
    for key in ('f_px', 'cam_height_m', 'foe_v', 'accepted_foe', 'accepted_focal'):
        file.write_text(json.dumps({**data, key: None}), encoding='utf-8')
        with pytest.raises(ValueError, match='自标定'):
            camera_model((640, 480), file)


def test_reject_bad_calibration(tmp_path):
    with pytest.raises(ValueError, match='分辨率'):
        camera_model((1280, 720), NATIVE)
    with pytest.raises(ValueError):
        camera_model((640, 480), NATIVE, APPROX)
    file = tmp_path / '拍摄设备.yaml'
    data = yaml.safe_load(NATIVE.read_text(encoding='utf-8'))
    data['extrinsics']['pitch_deg'] = None
    file.write_text(yaml.safe_dump(data), encoding='utf-8')
    with pytest.raises(ValueError, match='俯角'):
        camera_model((640, 480), file)
    data['ground_homography'] = [[0., 0., 0.]] * 3
    file.write_text(yaml.safe_dump(data), encoding='utf-8')
    with pytest.raises(ValueError, match='单应矩阵'):
        camera_model((640, 480), file)


@pytest.mark.parametrize('source', ['0', 'rtsp://127.0.0.1/camera', 'http://localhost/file.mp4', 'sample.m3u8'])
def test_only_video_files_are_opened(tmp_path, monkeypatch, source):
    monkeypatch.setattr(cv2, 'VideoCapture', lambda *args: pytest.fail('Unexpected capture'))
    with pytest.raises(ValueError, match='本地'):
        evaluate(Path(source), tmp_path / 'new', approx=APPROX)


def make_clip(path, frames):
    writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*'mp4v'), 5., (640, 480))
    assert writer.isOpened()
    try:
        for image in frames:
            writer.write(image)
    finally:
        writer.release()


def test_clip_reports_missing_intervals_and_no_stale_overlay(tmp_path):
    cam, _ = camera_model((640, 480), NATIVE)
    road = paint(cam)
    blank = paint(cam, sides=())
    video = tmp_path / '路线.mp4'
    make_clip(video, [road, road, blank, blank, road, blank])
    original = video.read_bytes()
    out = tmp_path / '预览'
    result = evaluate(video, out, calibration=NATIVE)
    assert video.read_bytes() == original
    assert json.loads((out / 'summary.json').read_text(encoding='utf-8')) == result
    assert result['frames'] == 6 and result['valid_frames'] == 3
    assert result['valid_fraction'] == .5
    assert result['reasons'] == {'tracking': 3, 'no_markings': 3}
    assert result['adjacent_pairs'] == 1
    assert result['longest_invalid_s'] == .4
    assert result['invalid_intervals'] == [
        dict(start_frame=2, end_frame=3, frames=2, start_s=.4, duration_s=.4),
        dict(start_frame=5, end_frame=5, frames=1, start_s=1., duration_s=.2)]
    with (out / 'frames.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert [r['target_7m_x_px'] != '' for r in rows] == [True, True, False, False, True, False]
    assert [r['adjacent_delta_px'] != '' for r in rows] == [False, True, False, False, False, False]
    cap = cv2.VideoCapture(str(out / 'preview.mp4'), cv2.CAP_FFMPEG)
    try:
        for row in rows:
            ok, image = cap.read()
            assert ok and image.shape == road.shape
            assert bool(image[285:302, 313:328, 2].max() > 150) == (row['valid'] == 'True')
        assert not cap.grab()
    finally:
        cap.release()
    with pytest.raises(FileExistsError):
        evaluate(video, out, calibration=NATIVE)


def test_blank_clip_and_limited_read_have_unambiguous_summary(tmp_path):
    video = tmp_path / 'blank.mp4'
    make_clip(video, [np.zeros((480, 640, 3), np.uint8)] * 5)
    out = tmp_path / 'partial'
    result = evaluate(video, out, approx=APPROX, limit=2)
    assert result['frames'] == 2 and result['reported_frames'] == 5
    assert result['valid_frames'] == 0 and result['adjacent_delta_px_p95'] is None
    assert result['longest_invalid_s'] == .4 and '估算' in result['camera']['status']
    with pytest.raises(ValueError, match='正数'):
        evaluate(video, out, approx=APPROX, limit=0)


def test_processing_failure_publishes_no_partial_report(tmp_path, monkeypatch):
    video = tmp_path / 'record.mp4'
    make_clip(video, [np.zeros((480, 640, 3), np.uint8)])
    def interrupted(*args):
        raise RuntimeError('prediction stopped')
    monkeypatch.setattr(Preview, 'estimate', interrupted)
    with pytest.raises(RuntimeError, match='prediction'):
        evaluate(video, tmp_path / 'out', approx=APPROX)
    assert list(tmp_path.iterdir()) == [video]
