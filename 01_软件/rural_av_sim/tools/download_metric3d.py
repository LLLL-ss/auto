"""Fetch the pinned, unmodified Metric3D v2 Small inference sources and weights.

No package install, torch.hub execution, or download is performed during playback.
Upstream: https://github.com/YvanYin/Metric3D (BSD-2-Clause).
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "eb5b6fac0dc155e4e52f576e304fbf11655ff339"
WEIGHT_SHA256 = "b34b2a2be9148054991cef7e417930e1320602ba7bc503b0ee4e7888543728f6"
FILES = ["LICENSE", "README.md", "hubconf.py",
         "mono/model/backbones/ViT_DINO_reg.py",
         "mono/model/decode_heads/RAFTDepthNormalDPTDecoder5.py",
         "mono/configs/HourglassDecoder/vit.raft5.small.py",
         "mono/configs/_base_/models/encoder_decoder/dino_vit_small_reg.dpt_raft.py",
         "mono/configs/_base_/models/backbones/dino_vit_small_reg.py"]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def download(url, path, expected=None):
    if path.is_file() and (expected is None or digest(path) == expected):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "ruralav-research/0.5"})
    with urllib.request.urlopen(request, timeout=45) as response, temp.open("wb") as stream:
        while block := response.read(1024 * 1024):
            stream.write(block)
    if expected and digest(temp) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")
    temp.replace(path)
    print(f"Downloaded {path.name} ({path.stat().st_size:,} bytes)", flush=True)


def main():
    vendor = ROOT / "third_party/Metric3D"
    records = []
    for name in FILES:
        url = f"https://raw.githubusercontent.com/YvanYin/Metric3D/{REVISION}/{name}"
        path = vendor / name
        download(url, path)
        records.append({"path": name, "url": url, "sha256": digest(path)})
    weight = ROOT / "models/metric3d/metric_depth_vit_small_800k.pth"
    url = "https://huggingface.co/JUGGHM/Metric3D/resolve/main/metric_depth_vit_small_800k.pth"
    download(url, weight, WEIGHT_SHA256)
    records.append({"path": str(weight.relative_to(ROOT)), "url": url, "sha256": digest(weight)})
    license_url = "https://raw.githubusercontent.com/facebookresearch/dinov2/main/LICENSE"
    download(license_url, vendor / "DINOv2-LICENSE")
    records.append({"path": "DINOv2-LICENSE", "url": license_url, "sha256": digest(vendor / "DINOv2-LICENSE")})
    manifest = {"repository": "https://github.com/YvanYin/Metric3D", "revision": REVISION,
                "license": "BSD-2-Clause", "files": records,
                "paper": "Metric3D v2, IEEE TPAMI, DOI:10.1109/TPAMI.2024.3444912",
                "note": "Unmodified inference files; local adapter builds the Small configuration without mmcv/timm."}
    (vendor / "PROVENANCE.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Metric3D v2 Small ready; checkpoint SHA-256 verified.", flush=True)


if __name__ == "__main__":
    main()
