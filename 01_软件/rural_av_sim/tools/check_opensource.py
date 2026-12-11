"""核实开源候选项目：GitHub API（许可证、最近推送、最新发布、是否归档）、README 关键词（权重托管、mmcv、自定义 CUDA 算子）、
Hugging Face 模型卡（许可证、最近修改、是否需申请）。结果写入 docs/opensource_raw.json，供 docs/opensource_survey.md 引用。

  python tools/check_opensource.py
用 urllib（遵循系统代理）；未登录的 GitHub API 每小时限 60 次。
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPOS = ["chequanghuy/TwinLiteNet", "chequanghuy/TwinLiteNetPlus", "hustvl/YOLOP", "CAIC-AD/YOLOPv2",
         "datvuthanh/HybridNets", "NVlabs/SegFormer", "facebookresearch/Mask2Former", "SHI-Labs/OneFormer",
         "XuJiacong/PIDNet", "ydhongHIT/DDRNet", "cfzd/Ultra-Fast-Lane-Detection-v2", "Turoad/CLRNet",
         "ultralytics/ultralytics", "roboflow/rf-detr", "Peterande/D-FINE", "Megvii-BaseDetection/YOLOX",
         "ifzhang/ByteTrack", "NirAharon/BoT-SORT", "roboflow/supervision", "AtsushiSakai/PythonRobotics",
         "commaai/openpilot", "DepthAnything/Depth-Anything-V2", "YvanYin/Metric3D", "facebookresearch/sam3"]
HF = ["nvidia/segformer-b0-finetuned-cityscapes-1024-1024", "nvidia/segformer-b2-finetuned-cityscapes-1024-1024",
      "facebook/mask2former-swin-large-cityscapes-semantic", "shi-labs/oneformer_cityscapes_swin_large",
      "depth-anything/Depth-Anything-V2-Small-hf", "depth-anything/Depth-Anything-V2-Base-hf",
      "depth-anything/Depth-Anything-V2-Large-hf", "facebook/sam3"]
KEYS = {"google_drive": r"drive\.google", "baidu": r"pan\.baidu", "huggingface": r"huggingface\.co",
        "gh_release": r"releases/download", "mmcv": r"\bmmcv", "mmseg/mmdet": r"\bmm(seg|det)",
        "cuda_build": r"setup\.py (develop|install|build_ext)|nms_cuda|_ext\b|build.*cuda", "onnx": r"\bonnx",
        "tensorrt": r"tensorrt", "old_torch": r"torch[= ]=?\s*1\.\d|pytorch\s*1\.\d"}


def get(url: str, as_json=True):
    req = urllib.request.Request(url, headers={"User-Agent": "ruralav-check", "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            data = r.read()
        return json.loads(data) if as_json else data.decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return {"_http_error": e.code}
    except Exception as e:  # noqa: BLE001
        return {"_error": str(e)[:120]}


def readme_hits(text: str) -> dict:
    out = {}
    for k, pat in KEYS.items():
        m = [ln.strip()[:150] for ln in text.splitlines() if re.search(pat, ln, re.I)]
        if m:
            out[k] = {"n": len(m), "example": m[0]}
    return out


def main() -> None:
    res = {"checked_at": time.strftime("%Y-%m-%d %H:%M:%S"), "github": {}, "huggingface": {}}
    for repo in REPOS:
        j = get(f"https://api.github.com/repos/{repo}")
        if "_http_error" in j or "_error" in j:
            res["github"][repo] = {"status": j}
            continue
        rel = get(f"https://api.github.com/repos/{repo}/releases/latest")
        rd = get(f"https://raw.githubusercontent.com/{repo}/{j['default_branch']}/README.md", as_json=False)
        res["github"][repo] = {
            "url": j["html_url"], "license": (j.get("license") or {}).get("spdx_id"), "stars": j["stargazers_count"],
            "pushed_at": j["pushed_at"][:10], "archived": j["archived"],
            "latest_release": None if "_http_error" in rel or "_error" in rel else
            {"tag": rel.get("tag_name"), "date": (rel.get("published_at") or "")[:10],
             "assets": [a["name"] for a in rel.get("assets", [])][:8]},
            "readme": readme_hits(rd) if isinstance(rd, str) else rd}
    for mid in HF:
        j = get(f"https://huggingface.co/api/models/{mid}")
        if "_http_error" in j or "_error" in j:
            res["huggingface"][mid] = {"status": j}
            continue
        card = j.get("cardData") or {}
        res["huggingface"][mid] = {"url": f"https://huggingface.co/{mid}", "license": card.get("license"),
                                   "license_name": card.get("license_name"), "license_link": card.get("license_link"),
                                   "lastModified": (j.get("lastModified") or "")[:10], "gated": j.get("gated"),
                                   "downloads": j.get("downloads")}
    lic = get("https://raw.githubusercontent.com/NVlabs/SegFormer/master/LICENSE", as_json=False)
    res["segformer_license_head"] = lic[:600] if isinstance(lic, str) else lic
    out = ROOT / "docs" / "opensource_raw.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
