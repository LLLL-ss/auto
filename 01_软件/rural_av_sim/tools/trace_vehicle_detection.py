"""Trace how an offline clip becomes vehicle boxes, without loading any labels."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ruralav.config import apply_camera_profile, load_config, resolve_device, with_detector_size
from ruralav.perception.detection_trace import DetectionTrace
from ruralav.perception.obstacles import ObstacleDetector
from ruralav.perception.wiper import WiperOcclusion
from ruralav.video import VideoSource


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('video', type=Path)
    p.add_argument('output', type=Path, help='new JSONL file (never overwritten)')
    p.add_argument('--config', type=Path)
    p.add_argument('--imgsz', type=int, help='override detector input width for this audit only')
    p.add_argument('--background-shift', action='store_true', help='test background translation for this run only')
    p.add_argument('--observed-vehicle-width', action='store_true', help='test observed vehicle edges for this run only')
    args = p.parse_args()
    if args.imgsz is not None and (args.imgsz < 32 or args.imgsz % 32):
        p.error('--imgsz must be a positive multiple of 32')
    cfg, _ = apply_camera_profile(with_detector_size(load_config(args.config), args.imgsz), args.video)
    if args.background_shift:
        cfg['obstacles']['background_shift'] = True
    if args.observed_vehicle_width:
        cfg['obstacles']['observed_vehicle_width'] = True
    detector = ObstacleDetector(cfg, resolve_device(cfg))
    src = VideoSource(args.video)
    try:
        wiper = WiperOcclusion(cfg, src.width, src.height)
        with DetectionTrace(args.output, detector.names) as trace:
            while True:
                i, img = src.read()
                if img is None:
                    break
                t = src.time_of(i)
                obs = wiper.update(img, t)
                detector.detect(img, t, occlusion_mask=obs.mask if obs.active else None, trace=trace)
    finally:
        src.close()


if __name__ == '__main__':
    main()
