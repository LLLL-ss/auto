"""Print basic metadata for videos and dump sample frames as JPEG contact sheets."""
import sys
from pathlib import Path

import cv2
import numpy as np


def probe(path: Path, out_dir: Path, n_samples: int = 12) -> None:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(path, "cannot open")
        return
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4))
    dur = n / fps if fps else 0
    print(f"{path.name}: {w}x{h} fps={fps:.3f} frames={n} dur={dur:.1f}s ({dur/60:.1f} min) codec={codec}")

    thumbs = []
    for i in range(n_samples):
        idx = int((i + 0.5) * n / n_samples)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        t = idx / fps
        th = cv2.resize(frame, (480, int(480 * h / w)))
        cv2.putText(th, f"{t:.0f}s #{idx}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        thumbs.append(th)
    cap.release()
    if not thumbs:
        return
    cols = 3
    rows = (len(thumbs) + cols - 1) // cols
    th_h, th_w = thumbs[0].shape[:2]
    sheet = np.zeros((rows * th_h, cols * th_w, 3), np.uint8)
    for k, th in enumerate(thumbs):
        r, c = divmod(k, cols)
        sheet[r * th_h:(r + 1) * th_h, c * th_w:(c + 1) * th_w] = th
    out = out_dir / (path.stem + "_sheet.jpg")
    cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(str(out))
    print("  sheet ->", out)


if __name__ == "__main__":
    out_dir = Path(sys.argv[1])
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in sys.argv[2:]:
        probe(Path(p), out_dir)
