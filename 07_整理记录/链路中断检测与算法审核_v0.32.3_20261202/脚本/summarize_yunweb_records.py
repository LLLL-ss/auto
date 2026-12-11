"""What the software's own command records of the yunweb sessions contain."""
import csv
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "联调"

for name in ("A_录像联调", "B_录像联调_车辆消失", "C1", "C2_录像联调_yunweb关闭"):
    rows = list(csv.DictReader((R / f"{name}_软件指令记录.csv").open(encoding="utf-8-sig")))
    polls = sum(r["event"] == "TX" and r["label"] == "定时查询状态" for r in rows)
    other = [r["command"] for r in rows if r["event"] == "TX" and r["label"] != "定时查询状态"]
    answers = [r["detail"] for r in rows if r["event"] == "RX"]
    handed_back = [(r["command"], r["detail"][:40]) for r in rows if r["event"] == "TX" and r["detail"]]
    errors = sum(r["event"] == "ERR" for r in rows)
    print(f"{name}: {len(rows)} rows; periodic queries sent {polls}; other commands sent {len(other)}; "
          f"answers read {len(answers)}; errors {errors}")
    print("   other commands:", " ".join(other))
    print("   answers handed back with a command instead of read afterwards:", len(handed_back), handed_back[:3])
    print("   distinct answers, speed left out:", sorted(Counter(a.split(" V=")[0] for a in answers).items())[:6])
    print("   INFO / ERR:", [r["detail"] for r in rows if r["event"] in ("INFO", "ERR")])
print()
print("simulated vehicle, session A, first lines of its terminal:")
print("\n".join((R / "A_模拟车辆_终端输出.log").read_text("utf8").splitlines()[:16]))
