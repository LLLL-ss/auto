"""从本地录像检查车道中线，不读地图、遥测或车辆设置，不连接相机和车辆。

  python tools/local_lane_preview.py 录像.mp4 --calibration calib/实测.yaml --out outputs/跟线检查
  python tools/local_lane_preview.py 仿真录像.mp4 --approx-camera 100 1.35 0 0 --out outputs/样例

标定格式见 configs/calibration_example.yaml。也可显式传入 calib/selfcal 下的自标定 JSON。
自标定仅作估算，须提供焦距、消失点和镜头高度。第二行数值只适用于仿真示例。
假设平地、约 3.5 m 车道、相机横向居中且无横滚。只观察标线拟合，
不判断路权、信号灯、障碍或可通行性。时间按标称帧率估算，视频不含音轨。
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ruralav.geometry.calibration import angles_from_vp, build_camera, nominal_intrinsics
from ruralav.geometry.camera import CameraModel
from ruralav.perception.local_lane import LaneCamera, LaneEstimate
from ruralav.viz.text import TextPainter


NOTICE = ('仅检查离线标线拟合。有效率不代表准确率或可通行性。假设平地、车道宽约 3.5 m、'
          '相机横向居中且无横滚。丢线时不沿用前帧中线。帧号从 0 起，时间按标称帧率估算。')
REASONS = {'tracking': '中线可见', 'no_markings': '未见标线', 'one_side': '仅单侧标线',
           'weak_anchor': '近端不连续', 'poor_fit': '拟合不一致', 'short_support': '标线证据不足',
           'near_out_of_view': '近端视野不足，请核对相机'}


def camera_model(size, calibration=None, approx=None):
    """Require explicit geometry even for a 640x480 video. Size alone says nothing about the lens."""
    if (calibration is None) == (approx is None):
        raise ValueError('请选择标定文件或显式指定估算相机参数')
    w, h = size
    if approx is not None:
        hfov, height, pitch, yaw = approx
        if not (0 < hfov < 180 and 0 < height < math.inf and abs(pitch) < 90 and abs(yaw) < 90):
            raise ValueError('请检查水平视场角、相机高度和朝向')
        cam = CameraModel(w, h, *nominal_intrinsics(w, h, hfov), math.radians(pitch), math.radians(yaw), height)
        return cam, dict(status='估算参数，未经标定', hfov_deg=hfov, camera_height_m=height,
                         pitch_deg=pitch, yaw_deg=yaw)

    data = yaml.safe_load(calibration.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict) or not data.get('image_size'):
        raise ValueError('请提供包含 image_size 的相机标定文件')
    if 'accepted_focal' in data or 'accepted_foe' in data:
        if data['image_size'] != [w, h]:
            raise ValueError('自标定分辨率与视频不一致')
        if data.get('accepted_focal') is not True or data.get('accepted_foe') is not True:
            raise ValueError('自标定未确认焦距或消失点，请使用完整标定文件')
        try:
            f, u, v, height = (float(data[key]) for key in ('f_px', 'foe_u', 'foe_v', 'cam_height_m'))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('请检查自标定文件的焦距、消失点和相机高度') from exc
        if not (0 < f < math.inf and 0 < height < math.inf and math.isfinite(u) and math.isfinite(v)):
            raise ValueError('自标定参数无效')
        pitch, yaw = angles_from_vp(u, v, f, f, w / 2, h / 2)
        cam = CameraModel(w, h, f, f, w / 2, h / 2, pitch, yaw, height)
        return cam, dict(status='自标定估算，未经实测', file=str(calibration), model='selfcal')
    if not isinstance(data.get('extrinsics') or {}, dict) or not isinstance(data.get('intrinsics') or {}, dict):
        raise ValueError('内参与外参须使用键值对格式')
    ext = data.get('extrinsics') or {}
    intr = data.get('intrinsics') or {}
    homography = data.get('ground_homography')
    if homography is None:
        if intr.get('fx') is None or ext.get('pitch_deg') is None or ext.get('yaw_deg') is None:
            raise ValueError('缺少相机内参、俯角或偏航角，请填写实测参数或使用 --approx-camera')
    else:
        if not isinstance(data.get('vehicle'), dict) or data['vehicle'].get('camera_to_front_m') is None:
            raise ValueError('地面单应矩阵需要 vehicle.camera_to_front_m')
        if np.shape(homography) != (3, 3):
            raise ValueError('地面单应矩阵须为 3×3')
        if intr.get('dist') and intr.get('fx') is None:
            raise ValueError('畸变校正需要相机内参')
    # build_camera expects defaults for fallback intrinsics. Only a complete pinhole
    # model or a metric homography may reach projection here.
    try:
        cam = build_camera({'camera': {'hfov_deg': 100., 'horizon_ratio': .5}}, w, h, data, None)
    except TypeError as exc:
        raise ValueError('请核对标定文件的参数类型与分辨率') from exc
    if not cam.calibrated or not (0 < cam.height_m < math.inf and abs(cam.pitch) < math.pi / 2
                                  and abs(cam.yaw) < math.pi / 2):
        raise ValueError('标定缺失或无效，请检查相机高度和朝向')
    if cam.H is not None and (not np.isfinite(cam.H).all() or np.linalg.matrix_rank(cam.H) != 3):
        raise ValueError('地面单应矩阵无效')
    if cam.dist is not None and not np.isfinite(cam.dist).all():
        raise ValueError('畸变参数无效')
    status = '标定文件标为已验证' if data.get('verified') is True else '标定文件未经验证'
    return cam, dict(status=status, file=str(calibration), model='homography' if cam.H is not None else 'pinhole')


class VisibleLaneCamera(LaneCamera):
    """Reject measurements where projecting to a virtual sensor would duplicate border pixels."""

    def __init__(self, cam):
        super().__init__()
        x, right = np.meshgrid(self.forward, self.right, indexing='ij')
        u, v = cam.ground_to_image(x, -right)
        inside = ((u >= 0) & (u < cam.width - 1) & (v >= 0) & (v < cam.height - 1)).reshape(x.shape)
        # LaneCamera checks contrast both 25 cm left and right of a stripe. Neither
        # flank may rely on padding from outside the original camera's field of view.
        self.observable = cv2.erode(inside.astype(np.uint8), np.ones((1, 21), np.uint8)).astype(bool)
        center = inside[:, np.argmin(np.abs(self.right))]
        self.nearest_center_m = float(self.forward[center][0]) if center.any() else None
        anchor = self.observable[:, (np.abs(self.right) >= 1.) & (np.abs(self.right) <= 3.1)]
        self.near_rows = int(np.count_nonzero((self.forward <= 5.) & anchor.any(axis=1)))

    def candidates(self, image):
        rows, lateral, strengths = super().candidates(image)
        # A double yellow divider can be centered between grid samples.
        cols = np.rint((lateral - self.right[0]) / (self.right[1] - self.right[0])).astype(int)
        keep = self.observable[rows, cols]
        return rows[keep], lateral[keep], strengths[keep]


class Preview:
    """Map road pixels into LaneCamera's virtual sensor, then draw estimates on the original video."""

    def __init__(self, cam):
        self.cam = cam
        self.detector = VisibleLaneCamera(cam)
        # Ground-plane inverse warp, using the flat, level virtual sensor from LaneCamera.
        # Only these rows are sampled by the detector. Preserve native pixels exactly.
        self.start = math.floor(float(self.detector.row.min()))
        self.end = math.ceil(float(self.detector.row.max())) + 1
        self.virtual = np.zeros((480, 640, 3), np.uint8)
        v, u = np.mgrid[self.start:self.end, :640]
        x = 268.511 * 1.35 / (v - 240)
        y = (320. - u) * 1.35 / (v - 240)
        px, py = cam.ground_to_image(x, y)
        visible = (px >= -1e-7) & (px < cam.width) & (py >= -1e-7) & (py < cam.height)
        if not visible.any():
            raise ValueError('前方地面不在画面内，请检查标定与朝向')
        # Avoid introducing sharp black edges at the boundary of a narrower field of view.
        self.maps = [np.nan_to_num(p, nan=-1.).clip(-1., upper).reshape(v.shape).astype(np.float32)
                     for p, upper in ((px, cam.width), (py, cam.height))]
        self.visibility = dict(virtual_strip_fraction=round(float(visible.mean()), 4),
                               nearest_visible_center_sample_m=self.detector.nearest_center_m,
                               near_anchor_rows=self.detector.near_rows,
                               warning='相机视野缺少 5 m 内车道边界证据，请核对标定与机位'
                               if self.detector.near_rows < 3 else None)

    def estimate(self, image):
        if image.shape != (self.cam.height, self.cam.width, 3):
            raise ValueError('视频中途分辨率或通道数变化')
        if self.visibility['warning']:
            return LaneEstimate(reason='near_out_of_view')
        cv2.remap(image, *self.maps, cv2.INTER_LINEAR, dst=self.virtual[self.start:self.end],
                  borderMode=cv2.BORDER_REPLICATE)
        return self.detector.estimate(self.virtual)

    def draw(self, image, lane):
        """Return the 7 m target's original pixel column, or None if unobserved/off-screen."""
        if not lane.valid:
            return None
        forward = np.r_[np.linspace(self.detector.forward[0], lane.extent_m, 64), 7.]
        # LaneCamera is right-positive. CameraModel expects a left-positive coordinate.
        u, v = self.cam.ground_to_image(forward, -lane.center(forward))
        valid = (u >= 0) & (u < self.cam.width) & (v >= 0) & (v < self.cam.height)
        thickness = max(2, round(self.cam.height / 160))
        indices = np.flatnonzero(valid[:-1])
        for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if len(run) < 2:
                continue
            points = np.column_stack((u[run], v[run])).round().astype(np.int32)
            cv2.polylines(image, [points], False, (30, 37, 31), thickness + 3, cv2.LINE_AA)
            cv2.polylines(image, [points], False, (175, 246, 72), thickness, cv2.LINE_AA)
        if not valid[-1]:
            return None
        target = (round(u[-1]), round(v[-1]))
        cv2.circle(image, target, 2 * thickness + 2, (15, 26, 28), -1, cv2.LINE_AA)
        cv2.circle(image, target, 2 * thickness, (32, 204, 255), -1, cv2.LINE_AA)
        return round(float(u[-1]), 3)


def label(painter, image, lane, seconds, status):
    font = max(12, min(image.shape[1] // 30, image.shape[0] // 26))
    color = (175, 246, 72) if lane.valid else (84, 177, 255)
    if painter.path:
        top = f'离线跟线预览   /   {status}'
        bottom = f'{seconds:.2f} s    {REASONS.get(lane.reason, lane.reason)}'
        if lane.valid:
            bottom += '    黄点为约 7 m 处中线'
        painter.panel(image, (0, 0, image.shape[1], font * 3 + 8), [
            (font, 2, top, font, (248, 248, 246)), (font, font * 3 // 2 + 2, bottom, font, color)],
            bg=(36, 25, 17), alpha=.85)
    else:
        cv2.rectangle(image, (0, 0), (image.shape[1], 4 * font), (36, 25, 17), -1)
        cv2.putText(image, 'OFFLINE FIT ONLY / SEE CALIBRATION REPORT', (font, font + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, font / 30, (248, 248, 246), 1, cv2.LINE_AA)
        cv2.putText(image, f'{seconds:.2f} s   {lane.reason}', (font, 3 * font),
                    cv2.FONT_HERSHEY_SIMPLEX, font / 30, color, 1, cv2.LINE_AA)


def process(cap, output, preview, geometry, fps, limit):
    size = preview.cam.width, preview.cam.height
    painter = TextPainter(['C:/Windows/Fonts/msyh.ttc', 'C:/Windows/Fonts/simhei.ttf'])
    reasons = Counter()
    gaps = []
    deltas = []
    previous = None
    count = valid = 0
    path = output / 'preview.mp4'
    writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not writer.isOpened():
        raise OSError('无法创建 MP4 预览，请检查 FFmpeg 编码器或输出路径')
    try:
        with (output / 'frames.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            rows = csv.writer(stream)
            rows.writerow(['frame', 'time_s', 'valid', 'reason', 'left_rows', 'right_rows',
                           'target_7m_x_px', 'adjacent_delta_px'])
            while limit is None or count < limit:
                ok, image = cap.read()
                if not ok:
                    break
                lane = preview.estimate(image)
                reasons[lane.reason] += 1
                if lane.valid:
                    valid += 1
                elif not gaps or gaps[-1]['end_frame'] != count - 1:
                    gaps.append(dict(start_frame=count, end_frame=count))
                else:
                    gaps[-1]['end_frame'] = count
                column = preview.draw(image, lane)
                delta = None
                if column is not None and previous is not None:
                    delta = round(abs(column - previous), 3)
                    deltas.append(delta)
                previous = column
                rows.writerow([count, round(count / fps, 6), lane.valid, lane.reason,
                               lane.left_rows, lane.right_rows, column, delta])
                label(painter, image, lane, count / fps, geometry['status'])
                writer.write(image)
                count += 1
    finally:
        writer.release()
    if not count:
        raise ValueError('未解码到任何视频帧')
    # VideoWriter.write does not report encoder failure. Check the completed container.
    check = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not check.isOpened() or check.get(cv2.CAP_PROP_FRAME_COUNT) != count or not check.grab():
            raise OSError('预览视频缺帧或无法解码，请检查剩余空间与编码器')
    finally:
        check.release()
    for gap in gaps:
        length = gap['end_frame'] - gap['start_frame'] + 1
        gap.update(frames=length, start_s=round(gap['start_frame'] / fps, 4), duration_s=round(length / fps, 4))
    return dict(frames=count, valid_frames=valid, valid_fraction=round(valid / count, 6),
                reasons=dict(reasons), invalid_intervals=gaps,
                longest_invalid_s=max((gap['duration_s'] for gap in gaps), default=0.),
                adjacent_pairs=len(deltas),
                adjacent_delta_px_p95=round(float(np.percentile(deltas, 95)), 3) if deltas else None)


def evaluate(video, output, *, calibration=None, approx=None, limit=None):
    if limit is not None and limit <= 0:
        raise ValueError('最大帧数必须为正数')
    if any(str(p).startswith(('//', chr(92) * 2)) for p in (video, output, calibration)):
        raise ValueError('仅接受本地文件路径')
    if not video.is_file() or video.suffix.lower() not in {'.mp4', '.avi', '.mov', '.mkv', '.m4v', '.webm'}:
        raise ValueError('请输入本地视频文件，例如 MP4、AVI、MOV 或 MKV')
    if output.exists():
        raise FileExistsError(f'输出路径已存在，请指定新目录以保留原文件 {output}')
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise OSError(f'无法打开视频 {video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0 < fps < math.inf:
            raise ValueError('视频未提供有效帧率')
        size = tuple(int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        if min(size) <= 0 or any(side % 2 for side in size):
            raise ValueError('MP4 预览需要有效的偶数宽高，以免编码器裁边')
        reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cam, geometry = camera_model(size, calibration, approx)
        preview = Preview(cam)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as temp:
            work = Path(temp) / 'report'
            work.mkdir()
            metrics = process(cap, work, preview, geometry, fps, limit)
            count = metrics['frames']
            if reported > 0 and count < min(reported, limit or reported):
                raise ValueError(f'视频提前结束，标称 {reported} 帧，仅读到 {count} 帧')
            summary = dict(source=str(video), image_size=list(size), fps=fps, reported_frames=reported,
                           limit=limit, camera=geometry, visibility=preview.visibility,
                           notice=NOTICE, **metrics)
            (work / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                                           allow_nan=False), encoding='utf-8')
            work.rename(output)
            return summary
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('video', type=Path, help='本地视频文件')
    parser.add_argument('--out', type=Path, required=True, help='新目录，写入 preview.mp4、frames.csv 和 summary.json')
    parser.add_argument('--limit', type=int, help='只处理开头指定帧数，默认完整解码')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--calibration', type=Path, help='与视频匹配的相机标定 YAML 或自标定 JSON')
    group.add_argument('--approx-camera', type=float, nargs=4, metavar=('HFOV', 'HEIGHT', 'PITCH', 'YAW'),
                       help='估算水平视场角、镜头高度（米）、俯角（向下为正）、偏航（向左为正），角度单位为度')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    print(NOTICE)
    try:
        result = evaluate(args.video, args.out, calibration=args.calibration, approx=args.approx_camera,
                          limit=args.limit)
    except (ValueError, OSError, yaml.YAMLError, cv2.error) as exc:
        parser.error(str(exc))
    print(result['camera']['status'])
    if result['visibility']['warning']:
        print(result['visibility']['warning'])
    print(f"有效 {result['valid_frames']}/{result['frames']} 帧（{result['valid_fraction']:.1%}），"
          f"最长连续丢线 {result['longest_invalid_s']:.2f} 秒。结果保存在 {args.out}")


if __name__ == '__main__':
    main()
