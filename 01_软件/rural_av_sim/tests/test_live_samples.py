import csv
import os
from dataclasses import FrozenInstanceError, replace

import pytest

from ruralav.vehicle.live_samples import Sample, export_csv, load_samples, save_samples


def sample():
    return Sample('2026-12-15T12:00:00+08:00', '实验车', '空载', 'steer', -30, -12.5)


def test_roundtrip_and_stale_save(tmp_path):
    path = tmp_path / 'samples.json'
    assert load_samples(path) == []
    s = sample()
    with pytest.raises(FrozenInstanceError):
        s.command = 1
    rows = [s, replace(s, command=0, value=0), replace(s, command=30, value=12),
            replace(s, kind='speed', command=120, value=0, at='2026-12-15T04:00:00Z'),
            replace(s, kind='speed', command=254, value=2)]
    save_samples(path, rows, expected=[])
    assert load_samples(path) == rows
    with pytest.raises(ValueError):
        save_samples(path, [], expected=[])
    assert load_samples(path) == rows
    save_samples(path, [], expected=rows)
    assert load_samples(path) == []


@pytest.mark.parametrize('bad', [dict(command=True), dict(command=1.0), dict(command=-31),
    dict(command=31), dict(kind='speed', command=119), dict(kind='speed', command=255),
    dict(kind='speed', command=254, value=-1), dict(value=True), dict(value=float('nan')),
    dict(value=float('inf')), dict(at='2026-12-01T01:01:02'), dict(at='bad'), dict(kind='rpm'),
    dict(vehicle=' '), dict(condition=None), dict(note=3), dict(note='\udc01'), dict(value=10**350)])
def test_reject_invalid_measurement(bad):
    with pytest.raises(ValueError):
        replace(sample(), **bad)


@pytest.mark.parametrize('raw', [b'', b'{}', b'[{}]', b'[null]', b'broken', b'\xff'])
def test_corruption_preserved(tmp_path, raw):
    path = tmp_path / 'samples.json'
    path.write_bytes(raw)
    with pytest.raises(ValueError):
        save_samples(path, [sample()], expected=[])
    assert path.read_bytes() == raw


def test_failed_replace_leaves_archive_intact_and_retryable(tmp_path, monkeypatch):
    path = tmp_path / 'samples.json'
    save_samples(path, [sample()], expected=[])
    def fail(*args):
        raise OSError('disk unavailable')
    with monkeypatch.context() as patch:
        patch.setattr(os, 'replace', fail)
        with pytest.raises(OSError):
            save_samples(path, [], expected=[sample()])
    assert load_samples(path) == [sample()]
    assert list(tmp_path.iterdir()) == [path]
    save_samples(path, [], expected=[sample()])


@pytest.mark.parametrize('text', ['=1+1', '  +2', '-7', '\t@SUM(A1)', '\r=2', '＝3', '\ttext', '\ufeff \ufeff+3'])
def test_csv_untrusted_text_and_no_overwrite(tmp_path, text):
    path = tmp_path / 'samples.csv'
    s = replace(sample(), vehicle=text, condition=text, note=text)
    export_csv(path, [s])
    with path.open(encoding='utf-8-sig', newline='') as f:
        row, = csv.DictReader(f)
    for name in ('vehicle', 'condition', 'note'):
        assert row[name] == "'" + text
    assert row['command'] == '-30' and row['value'] == '-12.5'
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        export_csv(path, [])
    assert path.read_bytes() == before
