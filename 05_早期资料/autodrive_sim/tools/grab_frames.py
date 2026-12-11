"""Save full-resolution frames and zoomed OSD crops for inspection."""
import sys
from pathlib import Path

import cv2


def main(video: str, out_dir: str, *frame_ids: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    stem = Path(video).stem.encode("ascii", "ignore").decode() or "video"
    for fid in map(int, frame_ids):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ok, frame = cap.read()
        if not ok:
            print("fail", fid)
            continue
        p = out / f"{stem}_{fid}.jpg"
        cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(p))
        top = frame[0:70, :]
        bot = frame[650:720, 0:700]
        z1 = cv2.resize(top, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_NEAREST)
        z2 = cv2.resize(bot, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.imencode(".png", z1)[1].tofile(str(out / f"{stem}_{fid}_top.png"))
        cv2.imencode(".png", z2)[1].tofile(str(out / f"{stem}_{fid}_bot.png"))
        print(p)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *sys.argv[3:])
