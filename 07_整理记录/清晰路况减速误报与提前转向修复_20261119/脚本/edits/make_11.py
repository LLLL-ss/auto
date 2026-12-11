"""Writes 11_hazard_block_confirm.json: "blocked on both sides" must be found over some time before it stops the vehicle."""
import json
from pathlib import Path

passing = [
    dict(old="""        self.share = float(o.get("confirm_share", .6))
        self.reset()
""",
         new="""        self.share = float(o.get("confirm_share", .6))
        self.block_confirm = float(o.get("block_confirm_s", .5))
        self.reset()
"""),
    dict(old="""            elif sum(not item[1] and not item[2] for item in history) >= self.share*n:
                ob.clear_kind = "blocked"
""",
         new="""            elif sum(not item[1] and not item[2] for item in history) >= self.share*n \\
                    and t-history[0][0] >= self.block_confirm-1e-6:
                # Advice to stop needs the finding to last: in a few consecutive frames it can come from
                # passing gaps in the road mask. Until then the object stays "pending" (slow down).
                ob.clear_kind = "blocked"
"""),
]

yaml = [
    dict(old="""    min_observations: 3           # 少于该次数：先减速接近，不下结论
    confirm_share: 0.6
""",
         new="""    min_observations: 3           # 少于该次数：先减速接近，不下结论
    confirm_share: 0.6
    block_confirm_s: 0.5          # “两侧都过不去→建议停车”还要求窗口内的观测前后至少相隔该时间；不足时仍按“减速接近，正在判断能否通过”处理（连续两三帧的路面误分不足以建议停车）
"""),
]

tests = [
    dict(old="""    ob = assess(cam, make, road)
    assert ob.clear_kind == "blocked"
""",
         new="""    ob = assess(cam, make, road, frames=9)          # seen for 0.5 s: advisory.hazard.block_confirm_s
    assert ob.clear_kind == "blocked"
"""),
]

spec = [dict(file="ruralav/perception/passing.py", edits=passing),
        dict(file="configs/default.yaml", edits=yaml),
        dict(file="tests/test_traffic_light.py", edits=tests)]
Path(__file__).with_name("11_hazard_block_confirm.json").write_text(
    json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", sum(len(job["edits"]) for job in spec), "edits")
