"""Write 14_withdraw_refiner_lookahead.json: the exact reverse of 08_refiner_lookahead.json.

The early start of the larger road model (08) showed no gain in the interleaved re-measurement
(fps2\\report.txt: with it 6.71, without it 6.94 frames per second, both with the optical flow in the
front-end process), so it is taken out again. 08 stays in the series so that the series still turns the
project files into the candidate.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
source = json.loads((HERE/"08_refiner_lookahead.json").read_text(encoding="utf-8"))
reverse = [{"file": job["file"], "edits": [{"old": e["new"], "new": e["old"]} for e in reversed(job["edits"])]}
           for job in source]
target = HERE/"14_withdraw_refiner_lookahead.json"
target.write_text(json.dumps(reverse, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")
print(target.name, sum(len(job["edits"]) for job in reverse), "edits")
