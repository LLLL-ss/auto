"""Collect the known local driving-analysis project without changing its sources."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

DEST = Path(r"D:\codex_paper\自动驾驶项目")
EXCLUDED = {"__pycache__", ".pytest_cache", ".git"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect() -> None:
    if DEST.exists():
        raise SystemExit(f"Destination already exists; no files overwritten: {DEST}")
    DEST.mkdir()
    records: dict[str, dict] = {}
    excluded: list[dict] = []
    roots: list[dict] = []

    def copy_one(source: Path, relative: Path) -> None:
        target = DEST / relative
        key = relative.as_posix()
        source_hash = sha256(source)
        origin = {"path": str(source), "mtime_ns": source.stat().st_mtime_ns}
        if key in records:
            if records[key]["sha256"] == source_hash:
                records[key]["sources"].append(origin)
                return
            relative = Path("05_早期资料/桌面副本差异") / relative.relative_to("05_早期资料")
            target = DEST / relative
            key = relative.as_posix()
            if key in records:
                raise RuntimeError(f"Duplicate destination: {key}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha256(target) != source_hash:
            raise RuntimeError(f"Copy verification failed: {source}")
        records[key] = {
            "destination": key,
            "bytes": target.stat().st_size,
            "sha256": source_hash,
            "sources": [origin],
        }

    def copy_tree(source: Path, relative: str) -> None:
        if not source.is_dir():
            raise FileNotFoundError(source)
        roots.append({"source": str(source), "destination": relative})
        before = len(records)
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            sub = path.relative_to(source)
            if any(part in EXCLUDED for part in sub.parts):
                excluded.append({"source": str(path), "reason": "regenerable cache or Git internals"})
                continue
            if path.is_symlink():
                raise RuntimeError(f"Unexpected symbolic link; inspect before copying: {path}")
            copy_one(path, Path(relative) / sub)
        print(f"Collected {source}: {len(records) - before} new files", flush=True)

    copy_tree(Path(r"D:\codex\paper\rural_av_sim"), "01_软件/rural_av_sim")
    videos = Path(r"C:\Users\l\Desktop\save\实验")
    for video in sorted(videos.glob("*.mp4")):
        copy_one(video, Path("02_原始数据/行车录像") / video.name)
        print(f"Collected video: {video.name}", flush=True)
    for document in sorted(videos.glob("*.docx")):
        copy_one(document, Path("03_技术文档/原始Word") / document.name)
    copy_tree(videos / "新建文件夹", "03_技术文档/文献与执行手册")
    copy_tree(Path(r"D:\codex_paper\autodrive_sim"), "05_早期资料/autodrive_sim")
    copy_tree(videos / "autodrive_sim", "05_早期资料/autodrive_sim")
    copy_tree(Path(r"D:\codex\paper\_scratch"), "06_开发归档/_scratch")
    copy_tree(Path(r"D:\codex_paper\output\autodrive_review"), "04_运行检查")
    for name in ("autodrive_gui_stdout.log", "autodrive_gui_stderr.log"):
        copy_one(Path(r"D:\codex_paper") / name, Path("04_运行检查/启动日志") / name)
    copy_one(Path(__file__).resolve(), Path("07_整理记录/organize_autodrive.py"))

    manifest = {
        "created_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "timezone": "Asia/Shanghai",
        "destination": str(DEST),
        "method": "copy; original files preserved; identical early references deduplicated",
        "source_roots": roots,
        "imported_unique_files": len(records),
        "imported_bytes": sum(item["bytes"] for item in records.values()),
        "deduplicated_source_files": sum(len(item["sources"]) - 1 for item in records.values()),
        "excluded": excluded,
        "files": list(records.values()),
    }
    (DEST / "07_整理记录/文件清单_SHA256.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: manifest[key] for key in ("destination", "imported_unique_files", "imported_bytes", "deduplicated_source_files")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    collect()
