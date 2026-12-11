"""自标定的合成数据检验：已知焦距、俯仰、偏航、相机在后轴前方（转弯时有侧向速度）、颠簸和离群光流。"""
import math

import numpy as np
import pandas as pd
import pytest

from ruralav.config import load_config
from ruralav.geometry.calibration import build_camera
from ruralav.selfcalib.egomotion import egomotion
from ruralav.selfcalib.fit import calibrate

F, W, H, CX, CY = 900.0, 1280, 720, 640.0, 360.0
TH, PSI_C, HCAM, LC, V, FPS = math.radians(10.0), math.radians(3.0), 1.8, 3.0, 9.0, 16.0
DUR = 160.0


def yaw_rate(t):
    c = np.mod(t, 16.0)
    return np.where((c > 4) & (c < 12), 0.25 * np.sign(np.sin(np.pi * t / 32.0) + 1e-9)
                    * np.sin(np.pi * (c - 4) / 8), 0.0)


def basis(heading, pitch):
    a = heading + PSI_C
    fwd, left, up = np.array([np.cos(a), np.sin(a), 0]), np.array([-np.sin(a), np.cos(a), 0]), np.array([0, 0, 1.0])
    ez = np.cos(pitch) * fwd - np.sin(pitch) * up
    ey = -np.sin(pitch) * fwd - np.cos(pitch) * up
    return -left, ey, ez


def simulate(seed=0, n_pts=150):
    rng = np.random.default_rng(seed)
    n = int(DUR * FPS)
    sub = 20
    tt = np.arange(n * sub + 1) / (FPS * sub)
    psi = np.concatenate([[0], np.cumsum(yaw_rate(tt[:-1]) / (FPS * sub))])
    x = np.concatenate([[0], np.cumsum(V * np.cos(psi[:-1]) / (FPS * sub))])
    y = np.concatenate([[0], np.cumsum(V * np.sin(psi[:-1]) / (FPS * sub))])
    hd, px, py = psi[::sub][:n], x[::sub][:n], y[::sub][:n]
    pitch = TH + math.radians(0.3) * np.sin(2 * np.pi * 1.3 * np.arange(n) / FPS)
    out = {k: [] for k in ("frame", "u", "v", "du", "dv")}
    for k in range(n - 1):
        c0 = np.array([px[k] + LC * np.cos(hd[k]), py[k] + LC * np.sin(hd[k]), HCAM])
        c1 = np.array([px[k + 1] + LC * np.cos(hd[k + 1]), py[k + 1] + LC * np.sin(hd[k + 1]), HCAM])
        B0, B1 = basis(hd[k], pitch[k]), basis(hd[k + 1], pitch[k + 1])
        u0, v0 = rng.uniform(40, W - 40, n_pts), rng.uniform(80, 640, n_pts)
        Z = np.exp(rng.uniform(np.log(8), np.log(300), n_pts))
        down = np.cos(pitch[k]) * (v0 - CY) / F + np.sin(pitch[k])                # 射线向下分量（Z_c = 1）
        below = down > 0.03
        zg = HCAM / np.where(below, down, 1.0)
        Z = np.where(below, np.minimum(Z, zg), Z)                                 # 地平线以下的物体不能在地面以下
        on_ground = below & (rng.random(n_pts) < 0.6)
        Z[on_ground] = zg[on_ground]                                              # 路面点
        P = c0 + (((u0 - CX) / F * Z)[:, None] * B0[0] + ((v0 - CY) / F * Z)[:, None] * B0[1] + Z[:, None] * B0[2])
        d = P - c1
        Xc, Yc, Zc = d @ B1[0], d @ B1[1], d @ B1[2]
        u1, v1 = CX + F * Xc / Zc, CY + F * Yc / Zc
        du, dv = u1 - u0, v1 - v0
        m = rng.random(n_pts)
        du[m < 0.08], dv[m < 0.08] = 0.0, 0.0                                   # 静止叠加物
        bad = (m >= 0.08) & (m < 0.13)
        du[bad] += rng.normal(0, 8, bad.sum())
        dv[bad] += rng.normal(0, 8, bad.sum())
        du, dv = du + rng.normal(0, 0.1, n_pts), dv + rng.normal(0, 0.1, n_pts)
        out["frame"].append(np.full(n_pts, k))
        out["u"].append(u0 + du / 2)
        out["v"].append(v0 + dv / 2)
        out["du"].append(du)
        out["dv"].append(dv)
    tr = {k: np.concatenate(v) for k, v in out.items()}
    tr.update(fps=FPS, n_frames=n, width=W, height=H, start_frame=0, end_frame=n - 1)
    tg = np.arange(0, DUR, 1.0)
    h_g = np.interp(tg, tt, psi)
    course = h_g + np.arctan(LC * yaw_rate(tg) / V)                              # GPS 是行驶方向（含侧偏）
    gps = pd.DataFrame({"t": tg, "heading": course, "heading_rate": np.gradient(course),
                        "speed": np.full(len(tg), V), "gap": np.ones(len(tg))})
    return tr, gps, np.diff(hd)


def true_foe():
    return CX + F * math.tan(PSI_C) / math.cos(TH), CY - F * math.tan(TH)


@pytest.fixture(scope="module")
def sim():
    return simulate()


def test_egomotion_recovers_yaw_rate(sim):
    tr, _, dpsi = sim
    fu, fv = true_foe()
    em = egomotion(tr, F, CX, CY, fu, fv)
    turn = np.abs(dpsi) > math.radians(0.3)
    ratio = np.median(em["omega"][:-1][turn] / dpsi[turn])
    assert abs(ratio - 1) < 0.02
    assert np.corrcoef(em["omega"][:-1], dpsi)[0, 1] > 0.99
    assert em["valid"].mean() > 0.95


def test_calibrate_recovers_focal_and_foe(sim):
    tr, gps, _ = sim
    f0 = (W / 2) / math.tan(math.radians(50))                                     # 名义 100°：比真值小
    fu, fv = true_foe()
    res, _ = calibrate(tr, gps, f0, CX, CY, (CX, fv + 25.0))
    assert res["converged"]
    assert abs(res["f_px"] / F - 1) < 0.03
    assert abs(res["foe_u"] - fu) < 6 and abs(res["foe_v"] - fv) < 6
    assert res["f_ci95"][0] < res["f_px"] < res["f_ci95"][1]
    assert res["window_mode"] == "end_straight" and abs(res["lag_s"]) <= 0.5
    assert res["angle_scale_nominal"] > 1.2                                      # 名义焦距偏小 → 角度被放大
    assert abs(res["cam_height_m"] / HCAM - 1) < 0.05


def test_yaw_sign_from_vanishing_point():
    cfg = load_config(None)
    for vp_u in (560.0, 720.0):
        vp = {"vp_u": vp_u, "vp_v": 300.0, "n_width_frames": 50, "mad_v_px": 5.0, "n_straight_frames": 50,
              "mad_u_px": 5.0}
        cam = build_camera(cfg, W, H, None, vp)
        u, v = cam.ground_to_image(1e4, 0.0)
        assert abs(float(np.ravel(u)[0]) - vp_u) < 1.0 and abs(float(np.ravel(v)[0]) - 300.0) < 1.0
        assert (cam.yaw > 0) == (vp_u > W / 2)


def test_selfcal_focal_used_when_accepted():
    cfg = load_config(None)
    sc = {"accepted_focal": True, "f_px": 900.0, "f_ci95": [880, 920], "accepted_foe": True,
          "foe_u": 660.0, "foe_v": 200.0}
    cam = build_camera(cfg, W, H, None, None, sc)
    assert cam.fx == 900.0 and not cam.calibrated
    u, v = cam.ground_to_image(1e4, 0.0)
    assert abs(float(np.ravel(u)[0]) - 660.0) < 1.0 and abs(float(np.ravel(v)[0]) - 200.0) < 1.0
    sc["accepted_focal"] = False
    assert build_camera(cfg, W, H, None, None, sc).fx < 600
