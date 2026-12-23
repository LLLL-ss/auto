from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "01_软件" / "rural_av_sim"))

from runtime_cache import CACHE_ROOT, recycle_old_files, scan_old_files
from ruralav.config import load_config, resolve_path


def test_scan_reports_only_files_older_than_cutoff(tmp_path):
    old = tmp_path / "tests" / "old.bin"
    recent = tmp_path / "runtime" / "recent.bin"
    old.parent.mkdir()
    recent.parent.mkdir()
    old.write_bytes(b"old payload")
    recent.write_bytes(b"recent")
    now = datetime(2026, 12, 22, 12, 0, 0)
    old_time = (now - timedelta(days=9)).timestamp()
    recent_time = (now - timedelta(days=2)).timestamp()
    os.utime(old, (old_time, old_time))
    os.utime(recent, (recent_time, recent_time))

    plan = scan_old_files(tmp_path, 7, now=now)

    assert plan.files == (old,)
    assert plan.total_bytes == len(b"old payload")
    assert plan.cutoff == now - timedelta(days=7)


def test_scan_does_not_follow_directory_symlinks(tmp_path):
    root = tmp_path / "managed"
    outside = tmp_path / "outside"
    root.mkdir()
    outside.mkdir()
    payload = outside / "old.bin"
    payload.write_bytes(b"keep")
    old_time = (datetime.now() - timedelta(days=30)).timestamp()
    os.utime(payload, (old_time, old_time))
    link = root / "linked"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlinks are unavailable")

    assert scan_old_files(root, 1).files == ()


def test_default_cache_root_is_project_sibling():
    assert CACHE_ROOT == ROOT / "测试&运行缓存"


def test_default_runtime_outputs_use_managed_cache_root():
    cfg = load_config()

    assert resolve_path(cfg["live"]["record_dir"]).resolve() == CACHE_ROOT / "运行数据" / "live_records"
    assert resolve_path(cfg["selfcalib"]["cache_dir"]).resolve() == CACHE_ROOT / "运行数据" / "selfcal_cache"
    assert resolve_path(cfg["vehicle"]["log"]["dir"]).resolve() == CACHE_ROOT / "运行数据" / "vehicle_logs"


def test_recycle_skips_a_file_updated_after_preview(tmp_path):
    old = tmp_path / "old.log"
    old.write_text("initial", encoding="utf-8")
    old_time = (datetime.now() - timedelta(days=9)).timestamp()
    os.utime(old, (old_time, old_time))
    plan = scan_old_files(tmp_path, 7)
    old.write_text("still active", encoding="utf-8")

    result = recycle_old_files(plan, allowed_root=tmp_path)

    assert not result.recycled
    assert result.failed and "更新" in result.failed[0][1]
    assert old.exists()
