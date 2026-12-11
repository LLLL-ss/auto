"""Run the full pipeline over a short window and print every obstacle's displayed range (end-to-end check)."""
import argparse, os, sys
from pathlib import Path
import numpy as np
APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--show", default="", help="comma separated frames to print (default: every 4th)")
    parser.add_argument("--render", default="")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    os.environ["RURALAV_RESOURCE_DIR"] = str(APP)
    sys.path.insert(0, str(APP))
    import torch
    from ruralav import config
    from ruralav.pipeline import Pipeline
    from ruralav.video import VideoSource
    from ruralav.viz.render import Renderer
    torch.manual_seed(0); np.random.seed(0)
    video = ROOT/"02_原始数据/行车录像"/(args.video+".mp4")
    source = VideoSource(video)
    pipe = Pipeline(config.load_config(), video, source.width, source.height)
    renderer = Renderer(pipe.cfg, pipe.cam)
    show = {int(v) for v in args.show.split(",") if v}
    render = {int(v) for v in args.render.split(",") if v}
    pipe.reset(); source.seek(args.start)
    for index in range(args.start, args.end):
        frame, pixels = source.read()
        r = pipe.process(frame, source.time_of(frame), pixels)
        if (show and frame in show) or (not show and (frame-args.start) % 4 == 0):
            items = [f"{o.cls[:3]}#{o.track_id if o.track_id is not None else '-'} "
                     + (f"{o.distance_m:.1f}m" if o.distance_valid else f"--({o.distance_status})") for o in r.obstacles]
            print(frame, " | ".join(items), flush=True)
        if frame in render and args.out:
            import cv2
            args.out.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".png", renderer.draw(pixels, r, {"bev": False}))[1].tofile(str(args.out/f"{args.video}_{frame:06d}.png"))
    source.close()


if __name__ == "__main__":
    main()
