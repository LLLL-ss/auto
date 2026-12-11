"""Create full-video, reproducible annotation candidates without inventing labels."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for data in iter(lambda: handle.read(4*1024*1024), b""):
            h.update(data)
    return h.hexdigest()


def prepare(videos, output, per_video=36):
    output.mkdir(parents=True, exist_ok=False)
    (output/"images").mkdir()
    (output/"contact_sheets").mkdir()
    rows, sources = [], []
    known_windows = {"云E29415_1": [672, 688, 704, 8277, 8293, 8310],
                     "云E29729_1": [160, 192, 224, 256, 304], "云E29729_2": [4000]}
    for video in videos:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened(): raise OSError(f"无法打开录像：{video}")
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if fps <= 0 or count < 1: raise ValueError(f"视频元数据无效：{video}")
        frames = sorted(set(np.linspace(0, count-1, per_video).round().astype(int).tolist()
                            + [f for f in known_windows.get(video.stem, []) if f < count]))
        source_hash = digest(video)
        sources.append({"video": str(video.resolve()), "sha256": source_hash, "fps": fps, "frames": count})
        for idx in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, image = cap.read()
            if not ok: raise OSError(f"无法读取 {video.name} 第{idx}帧")
            actual = int(round(cap.get(cv2.CAP_PROP_POS_FRAMES)))-1
            if actual != idx: raise ValueError(f"解码索引不一致：{actual} != {idx}")
            name = f"{video.stem}_f{idx:07d}.jpg"
            success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 94])
            if not success: raise OSError("JPEG编码失败")
            encoded.tofile(str(output/"images"/name))
            rows.append({"image": "images/"+name, "mask": "", "split": "", "group_id": video.stem,
                         "route_group": "pending_review", "source_video": video.name,
                         "frame": idx, "time_s": round(idx/fps, 6), "source_sha256": source_hash,
                         "annotation_status": "pending_review", "scene_tags": "", "reviewer": "",
                         "selection": "known_failure_window" if idx in known_windows.get(video.stem, []) else "uniform_full_video"})
        cap.release()
    with (output/"annotation_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    font = ImageFont.truetype(str(font_path), 17) if font_path.exists() else ImageFont.load_default()
    for start in range(0, len(rows), 16):
        sheet = Image.new("RGB", (1280, 816), (242, 245, 249))
        draw = ImageDraw.Draw(sheet)
        for j, row in enumerate(rows[start:start+16]):
            x, y = j%4*320, j//4*204
            with Image.open(output/row["image"]) as source:
                thumbnail = source.convert("RGB"); thumbnail.thumbnail((316, 176))
                sheet.paste(thumbnail, (x+2, y+2))
            draw.text((x+4, y+179), Path(row["image"]).stem, fill=(20, 30, 50), font=font)
        sheet.save(output/"contact_sheets"/f"sheet_{start//16+1:02d}.jpg", quality=90)
    report = {"sources": sources, "candidate_frames": len(rows), "per_video_uniform": per_video,
              "labeled_masks": 0, "training_run": False,
              "split_status": "not assigned; verify overlapping routes before splitting",
              "selection": "uniform over complete videos plus documented failure windows; not a random evaluation sample"}
    (output/"provenance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output/"标注说明.md").write_text(
        "# 乡村道路人工标注任务\n\n本目录只有候选图像，没有真值掩膜；不用于报告准确率。\n\n"
        "1. 查阅 contact_sheets，筛除重复画面，补充场景标签：直路/缓弯/急弯/岔路/阴影/遮挡/路肩/非道路硬化地面。\n"
        "2. 标注0=非道路、1=道路表面、255=遮挡或不确定；不能把模型预测直接标作人工真值。\n"
        "3. 按完整行程和同一路段设置 group_id 与 route_group。相同路线不同方向/相邻文件也要同组。\n"
        "4. 为 train/val/test 分组后，将图像和同名掩膜放入对应 split/images、split/masks，并修改清单路径。\n"
        "5. 复核叠图并填写 reviewer；只有复核后才将 annotation_status 改为 reviewed。\n"
        "6. 运行 tools/audit_rural_dataset.py。困难窗口是定向选择样本，最终测试集需另保留未调参的新行程。\n",
        encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-video", type=int, default=36)
    args = parser.parse_args()
    print(json.dumps(prepare(args.videos, args.output, args.per_video), ensure_ascii=False, indent=2))
