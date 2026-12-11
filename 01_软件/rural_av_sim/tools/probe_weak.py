"""Replay WeakConfirmation over the real f14125 detection sequence.

Reads the probe output already captured, so no model is loaded. Prints which
frames the current rules would promote and which a relaxed near-body rule would.
"""
import sys
sys.path.insert(0, r"D:\codex_paper\自动驾驶项目\01_软件\rural_av_sim")
import numpy as np
from ruralav.perception.occlusion import WeakConfirmation

seq = """14090 0.40 1012 204 1038 280
14091 0.52 1007 206 1035 287
14092 0.52 1005 208 1032 288
14093 0.62 1004 206 1029 284
14094 0.33 1001 193 1029 283
14095 0.63 1004 190 1029 284
14096 0.51 1002 186 1029 289
14098 0.63 995 202 1027 307
14099 0.25 993 205 1028 310
14100 0.18 992 207 1031 312
14101 0.09 991 206 1029 312
14102 0.15 991 208 1028 318
14103 0.15 989 214 1028 325
14104 0.38 1000 236 1026 336
14105 0.42 994 227 1029 340
14106 0.12 1005 234 1026 317
14107 0.14 999 233 1028 337
14108 0.30 999 229 1028 338
14112 0.30 1011 230 1039 340
14114 0.18 1018 233 1046 354
14115 0.16 1019 237 1050 352
14116 0.15 1018 240 1055 363
14117 0.24 1012 212 1061 360
14118 0.61 1017 201 1069 356
14120 0.15 1026 192 1082 356
14124 0.07 1053 218 1108 402
14125 0.27 1065 213 1121 405
14126 0.45 1071 208 1128 406
14127 0.08 1077 199 1147 408
14128 0.23 1107 198 1165 380
14129 0.34 1106 204 1172 434
14130 0.06 1117 210 1194 438
14132 0.37 1155 237 1224 458
14133 0.19 1166 224 1247 460
14135 0.12 1212 164 1280 469
14136 0.10 1249 183 1280 491"""
rows = [list(map(float, l.split())) for l in seq.splitlines()]
names = {0: "person"}
w = WeakConfirmation(names, strong=.35, minimum=.18, frames=3)
shown = {}
for f, s, x1, y1, x2, y2 in rows:
    det = np.array([[x1, y1, x2, y2, s, 0]], np.float32)
    out = w.update(det)
    shown[int(f)] = (round(s, 2), round(float(out[0, 4]), 2))
print("frame score promoted")
for f, (s, p) in shown.items():
    print(f, s, "YES" if p > s else "no")
