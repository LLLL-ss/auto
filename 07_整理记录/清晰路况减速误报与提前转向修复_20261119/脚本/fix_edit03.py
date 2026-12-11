"""One-off: simplify the centerline import in edits/03_road_evidence.json (no re-export list)."""
import json
from pathlib import Path

path = Path(__file__).with_name("edits") / "03_road_evidence.json"
jobs = json.loads(path.read_text(encoding="utf-8"))
job = next(j for j in jobs if j["file"].endswith("centerline.py"))
job["edits"][0]["new"] = ("from ..types import RoadGeometry, combine_confidence\nfrom .road_extract import RowScan\n\nCONF_TEXT = ")
path.write_text(json.dumps(jobs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print("ok")
