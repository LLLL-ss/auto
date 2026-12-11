"""Sample representative video frames as candidates for manual road annotation."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2


def sample(videos: list[Path], output: Path, interval_s: float, max_per_video: int | None = None) -> int:
    if interval_s <= 0:
        raise ValueError("采样间隔必须大于 0")
    manifest = output / "manifest.csv"
    images = output / "images"
    if manifest.exists() or (images.exists() and any(images.iterdir())):
        raise FileExistsError(f"输出目录已有采样结果，为避免覆盖请换一个目录：{output}")
    images.mkdir(parents=True, exist_ok=True)
    count = 0
    with manifest.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "source_video", "frame", "time_s"])
        for video in videos:
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                raise OSError(f"无法打开视频：{video}")
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if fps <= 0 or frames <= 0:
                cap.release()
                raise ValueError(f"无法读取视频帧率或帧数：{video}")
            duration = frames / fps
            sampled = 0
            last_frame = -1
            t = 0.0
            while t < duration and (max_per_video is None or sampled < max_per_video):
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx = max(0, int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1)
                if frame_idx != last_frame:
                    name = f"{video.stem}_f{frame_idx:07d}.jpg"
                    target = images / name
                    if not cv2.imwrite(str(target), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                        cap.release()
                        raise OSError(f"无法写入图像：{target}")
                    writer.writerow([f"images/{name}", str(video.resolve()), frame_idx,
                                     round(frame_idx / fps, 3)])
                    count += 1
                    sampled += 1
                    last_frame = frame_idx
                t += interval_s
            cap.release()
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path, help="待采样的乡村道路视频")
    parser.add_argument("--output", type=Path, required=True, help="新建的候选帧目录")
    parser.add_argument("--interval-s", type=float, default=5.0, help="均匀采样间隔，默认 5 秒")
    parser.add_argument("--max-per-video", type=int, help="每段视频最多采样帧数")
    args = parser.parse_args()
    total = sample(args.videos, args.output, args.interval_s, args.max_per_video)
    print(f"已采样 {total} 帧；请人工筛除重复帧，并按 docs/rural_scene_training.md 标注路面掩膜。")


if __name__ == "__main__":
    main()
