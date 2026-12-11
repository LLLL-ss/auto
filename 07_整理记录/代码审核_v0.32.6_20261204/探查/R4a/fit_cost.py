import sys, time
sys.path.insert(0, r"D:/codex_paper/自动驾驶项目/01_软件/rural_av_sim")
import numpy as np
from ruralav.perception.centerline import weighted_polyfit
rng = np.random.default_rng(0)
x = np.linspace(1, 20, 40); y = .01*x**2 + rng.normal(0, .05, 40); w = np.ones(40)
N = 3000
t0 = time.perf_counter()
for _ in range(N): weighted_polyfit(x, y, w, 3, 5.)
t1 = time.perf_counter()
A = np.vander(x, 4, increasing=True)
for _ in range(N): np.linalg.pinv(A.T @ A)
t2 = time.perf_counter()
print("weighted_polyfit us", (t1-t0)/N*1e6, "pinv-part us", (t2-t1)/N*1e6)
