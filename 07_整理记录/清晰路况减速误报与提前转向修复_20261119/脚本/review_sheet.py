"""Contact sheet of raw video frames by frame number (no cache, no network): for looking at advice episodes.

  python review_sheet.py --video 29415_1 --frames 9180,9190,9950 --out sheets\\review_a.jpg [--columns 3] [--width 640]

Each tile is labelled with its frame number.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

VIDEOS = Path(r"D:\codex_paper\自动驾驶项目\02_原始数据\行车录像")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--video", required=True)
    a.add_argument("--frames", required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--columns", type=int, default=3)
    a.add_argument("--width", type=int, default=640)
    args = a.parse_args()
    capture = cv2.VideoCapture(str(VIDEOS / f"云E{args.video}.mp4"))
    tiles = []
    for frame in [int(v) for v in args.frames.split(",") if v]:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        if not ok:
            print("not read:", frame)
            continue
        scale = args.width / image.shape[1]
        tile = cv2.resize(image, (args.width, int(round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (128, 28), (0, 0, 0), -1)
        cv2.putText(tile, str(frame), (6, 21), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(tile)
    capture.release()
    if not tiles:
        return
    columns = min(args.columns, len(tiles))
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(args.out))
    print("wrote", args.out, sheet.shape)


if __name__ == "__main__":
    main()
