"""下载预训练权重到 models/ 和 third_party/。已存在的文件跳过。

  python tools/download_models.py            # 默认：SegFormer-b0、YOLO26m、YOLO11基线、TwinLiteNet
  python tools/download_models.py --b2       # 另下载 SegFormer-b2（更准、更慢）
  python tools/download_models.py --mirror   # Hugging Face 改用 hf-mirror.com

用 urllib（遵循系统 HTTP(S)_PROXY）。部分代理下 huggingface_hub/requests 会 SSL 握手失败，所以不用它们。
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF_FILES = ["config.json", "preprocessor_config.json", "README.md", "pytorch_model.bin"]
YOLO = {"yolo11s.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt",
        "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "yolo26m.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt"}
TWIN_ZIP = "https://github.com/chequanghuy/TwinLiteNet/archive/refs/heads/main.zip"


def fetch(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        print(f"已存在，跳过：{dst.relative_to(ROOT)}")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"下载 {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            done += len(b)
            if total:
                sys.stdout.write(f"\r  {done / 2**20:.1f}/{total / 2**20:.1f} MB")
                sys.stdout.flush()
    tmp.replace(dst)
    print(f"\r  完成 {dst.relative_to(ROOT)}（{dst.stat().st_size / 2**20:.1f} MB）")


def segformer(name: str, base: str) -> None:
    rid = f"nvidia/{name}"
    for fn in HF_FILES:
        fetch(f"{base}/{rid}/resolve/main/{fn}", ROOT / "models" / name / fn)


def twinlitenet() -> None:
    dst = ROOT / "third_party" / "TwinLiteNet-main"
    if (dst / "pretrained" / "best.pth").exists() and (dst / "model" / "TwinLite.py").exists():
        print("已存在，跳过：third_party/TwinLiteNet-main")
        return
    print(f"下载 {TWIN_ZIP}")
    data = urllib.request.urlopen(TWIN_ZIP, timeout=120).read()
    keep = ("LICENSE", "README.md", "model/TwinLite.py", "pretrained/best.pth")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for info in z.infolist():
            rel = info.filename.split("/", 1)[-1]
            if rel in keep:
                out = dst / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(out, "wb") as f:
                    shutil.copyfileobj(src, f)
    print("  完成 third_party/TwinLiteNet-main（仅保留模型代码、权重和许可证）")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b2", action="store_true", help="另下载 SegFormer-b2")
    ap.add_argument("--mirror", action="store_true", help="Hugging Face 使用 hf-mirror.com")
    a = ap.parse_args()
    base = "https://hf-mirror.com" if a.mirror else "https://huggingface.co"
    segformer("segformer-b0-finetuned-cityscapes-1024-1024", base)
    if a.b2:
        segformer("segformer-b2-finetuned-cityscapes-1024-1024", base)
    for fn, url in YOLO.items():
        fetch(url, ROOT / "models" / "yolo" / fn)
    twinlitenet()
    print("全部完成。许可证提醒：SegFormer 权重为 NVIDIA 非商业研究许可；YOLO11 为 AGPL-3.0；TwinLiteNet 为 MIT。")


if __name__ == "__main__":
    main()
