"""Verify installed bytecode, configuration and executable against final source."""
from __future__ import annotations

import hashlib
import json
import marshal
from pathlib import Path
import types

from PyInstaller.archive.readers import CArchiveReader

PROJECT=Path(__file__).resolve().parents[1]
RECORD=PROJECT.parents[1]/'07_整理记录/道路几何与走廊优化_v0.7.0'


def normalized(code):
    return code.replace(co_filename='<verified>',co_consts=tuple(
        normalized(value) if isinstance(value,types.CodeType) else value for value in code.co_consts))


def main():
    exe=PROJECT.parent/'自动驾驶视频分析.exe'
    bundle=PROJECT.parents[1]/'07_整理记录/exe_build/dist/AutoDrive/自动驾驶视频分析.exe'
    archive=CArchiveReader(str(exe))
    pyz=archive.open_embedded_archive('PYZ.pyz')
    modules=['ruralav','ruralav.pipeline','ruralav.types','ruralav.export','ruralav.perception.centerline',
             'ruralav.perception.road_extract','ruralav.perception.road_motion','ruralav.perception.surface',
             'ruralav.perception.segmentation','ruralav.perception.obstacles','ruralav.perception.quality',
             'ruralav.gui.panel','ruralav.viz.render']
    matches={}
    for module in modules:
        path=PROJECT/(module.replace('.','/')+('.py' if module!='ruralav' else '/__init__.py'))
        source=compile(path.read_bytes(),str(path),'exec',dont_inherit=True)
        matches[module]=normalized(source)==normalized(pyz.extract(module))
    entry=marshal.loads(archive.extract('desktop_entry'))
    source=compile((PROJECT/'packaging/desktop_entry.py').read_bytes(),'desktop_entry.py','exec',dont_inherit=True)
    matches['desktop_entry']=normalized(source)==normalized(entry)
    configs={path.name:path.read_bytes()==(PROJECT.parent/'运行资源/configs'/path.name).read_bytes()
             for path in (PROJECT/'configs').glob('*.yaml')}
    digest=hashlib.sha256(exe.read_bytes()).hexdigest()
    same=digest==hashlib.sha256(bundle.read_bytes()).hexdigest()
    report={'version':'0.7.0','sha256':digest,'bytes':exe.stat().st_size,'modules':matches,
            'configurations':configs,'bundle_matches':same,'all_passed':all(matches.values()) and all(configs.values()) and same}
    (RECORD/'bytecode_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    assert report['all_passed'],report
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
