"""Offline regression tests, no provider or simulator required."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import quick_review as qc
from annotate_with_aws_quick_advanced import validate, map_box


def sample(**kw):
    obj=dict(id="tile-1", road_polygon=[[0,1],[.5,.6],[1,1]],
             drivable_confidence=.8,scene_quality="good",recommended_action="unknown",obstacles=[])
    obj.update(kw)
    return obj


class TestQuick(unittest.TestCase):
    def test_split(self):
        from finalize_quick_review import split_for, disposition
        for i in range(1,5):
            self.assertEqual(split_for(f"Town0{i}"),split_for(f"Town0{i}_Opt"))
        for t in ("Town05","Town06","Town07_Opt","Town10HD"):
            with self.assertRaises(ValueError):
                split_for(t)
        src=dict(map="Town02",partition="train",sample_id="s",pool_status="normal_candidate")
        record=dict(**src,gate="candidate",visual_qc="1",selected="1")
        with self.assertRaises(ValueError):
            disposition(dict(src,partition="test"),record,dict(road="ok"))
        with self.assertRaises(ValueError):
            disposition(src,record,None)
        self.assertEqual(disposition(src,record,dict(road="bad")),"road_rejected")
        diag=dict(src,pool_status="diagnostic_review")
        with self.assertRaises(ValueError):
            disposition(diag,dict(record,pool_status="diagnostic_review"),dict(road="ok"))

    def test_partial_detection(self):
        from finalize_quick_review import classify_box
        box=dict(category="vehicle",xyxy=[50,70,100,95],segmentation_support=.5)
        good=dict(category="vehicle",fit=True)
        no=dict(category="uncertain",fit=False)
        conflict=dict(category="pedestrian",fit=True)
        self.assertEqual(classify_box(box,False,[good,good]),"supported")
        self.assertNotEqual(classify_box(box,False,[good,no]),"supported")
        self.assertNotEqual(classify_box(box,True,[good,conflict]),"supported")
        self.assertNotEqual(classify_box(dict(box,xyxy=[0,1,20,60]),True,[good,good]),"supported")

    def test_fixed_exclusion(self):
        a=np.ones_like(qc.HOOD)
        a[:258]=0
        plain=dict(run_id="other",map="Town04",partition="train")
        self.assertTrue(np.array_equal(qc.exclude_median(a.copy(),plain),a))
        b=qc.exclude_median(a.copy(),dict(plain,run_id="town04-normal-s368"))
        self.assertEqual(b[275,50],255)
        self.assertEqual(b[240,50],0)
        self.assertEqual(b[340,330],1)
        self.assertTrue(np.all(b[a==0]==0))

    def test_tile_local(self):
        for i in range(16):
            self.assertEqual(map_box([.125,.5,.75,1],i),[80,240,480,480])
        for bad in [[0,0,1,1.01],[False,0,1,1],[0,.2,1,.2],[0,0,float("nan"),1]]:
            self.assertIsNone(map_box(bad))

    def test_reject_broken(self):
        ok=json.dumps(dict(items=[sample()]))
        self.assertEqual(validate(ok,1)["items"],[sample()])
        with self.assertRaises(ValueError):
            validate("I cannot view. "+ok,1)
        for items,n in [([sample()],2),([sample(),sample()],2),([sample(obstacles=None)],1),
                        ([sample(drivable_confidence=None)],1),([sample(road_polygon=[[0,1]])],1),
                        ([sample(drivable_confidence=float("nan"))],1)]:
            with self.assertRaises(ValueError):
                validate(json.dumps(dict(items=items)),n)

    def test_mask_ignore(self):
        p=np.zeros((120,160),np.uint8)
        p[60:]=255
        q=p.copy()
        q[80:90,75:85]=0
        m=qc.mask_from_prob(p,q,[dict(xyxy=[80,310,92,360])])
        self.assertTrue((m[qc.HOOD==1]==255).all())
        self.assertEqual(m[330,320],255)
        self.assertEqual(m[330,83],255)
        self.assertEqual(m[330,130],1)
        self.assertEqual(m[120,130],0)

    def test_window_nearest_in_same_run(self):
        win=dict(partition="train",run_id="a",map="Town01",capture_path="rgb",
                 center_camera_frame="31",camera_start_frame="26",camera_end_frame="39")
        rows=[dict(run_id=run,frame=f,map="Town01",capture_path="rgb")
              for run,f in [("b",31),("a",32),("a",30)]]
        with patch.object(qc,"read_csv",return_value=[dict(partition="test"),win]):
            self.assertEqual(list(qc.window_assignments(rows)),[(win,2,-1)])
            with self.assertRaises(ValueError):
                list(qc.window_assignments([dict(rows[2],frame=26)]))

    def test_qc_schema(self):
        entry={"boxes":"[{}]"}
        val=dict(id=1,road="ok",boxes=[1],layout="urban",reason="clear")
        for changes in [dict(road="maybe"),dict(boxes=[0]),dict(boxes=[1,1]),
                        dict(boxes=[True]),dict(boxes=[2]),dict(reason=None),dict(id=2)]:
            with self.assertRaises(ValueError):
                qc.parse_review(json.dumps({"items":[dict(val,**changes)]}),[entry])
        self.assertEqual(qc.parse_review(json.dumps({"items":[val]}),[entry]),[val])

    def test_priority_and_variants(self):
        data=[dict(index=i,run_id=town,map=town,selected=0,window_center=int(i==1),
                   boxes="[]",seg_iou=.97,gate=gate)
              for i,(town,gate) in enumerate([("Town01","candidate"),("Town01_Opt","candidate"),
                                               ("Town02","diagnostic"),("Town02","candidate")])]
        qc.select(data,np.zeros((4,6,8),np.uint8))
        self.assertEqual([r["selected"] for r in data],[0,1,0,1])
        self.assertEqual(data[0]["gate"],"near_duplicate")
