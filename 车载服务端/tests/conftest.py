import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(1, os.path.join(ROOT, "vendor"))
# 上位机（行车画面分析软件）的车辆接入代码：联调测试只读导入，不修改它
for RURAL in (os.path.join(ROOT, "..", "01_软件", "rural_av_sim"),
              os.path.join(ROOT, "..", "..", "..", "01_软件", "rural_av_sim")):
    RURAL = os.path.normpath(RURAL)
    if os.path.isdir(RURAL):
        sys.path.insert(2, RURAL)
        break
