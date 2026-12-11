"""Reproduce v0.12/current steering diagnostics on identical causal inputs.

Real-video rows have no steering ground truth. Reduced numerical variation is
an engineering diagnostic, not evidence of improved physical angle accuracy.
Synthetic cases test known inverse-bicycle inputs and are reported separately.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import sys

import numpy as np
import yaml

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from ruralav.config import load_config
from ruralav.types import VisualMotion
from ruralav.speed import SpeedSource

ROOT = APP.parents[1]
RECORD = ROOT / "07_整理记录/方向盘稳健优化_v0.13.0_20261109"
SOURCE = ROOT / "07_整理记录/方向盘转角识别_v0.12.0_20261108/validation"
CASES = ("reported", "sharp_bend", "straight")
VIDEO_STEMS = {"reported": "云E29415_1", "sharp_bend": "云E29729_2", "straight": "云E29729_1"}


def finite(v, default=math.nan):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.generic):
        return clean(v.item())
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def write_json(path, data):
    path.write_text(json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("ruralav.planning._v0120_baseline", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.SteeringWheelEstimator


def real_inputs(path, cfg):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    rows = []
    stem = VIDEO_STEMS[path.parent.name]
    speed = SpeedSource(cfg, ROOT/"02_原始数据/行车录像"/f"{stem}.mp4")
    for r in records:
        timestamp = float(r["t_s"])
        actual_speed, actual_source = speed.observed_at(timestamp)
        archived_speed = finite(r["speed_mps"])
        if actual_source != r["speed_source"] or not math.isclose(actual_speed, archived_speed, abs_tol=1e-9):
            raise ValueError(f"{path}:{r['frame']}: current OSD source differs from preserved speed; do not infer a row identity from value changes")
        rows.append({"frame": int(r["frame"]), "t_s": float(r["t_s"]),
                     "speed_mps": finite(r["speed_mps"]), "speed_source": r["speed_source"],
                     "speed_observation_key": speed.observation_key_at(timestamp),
                     "archived_wheel_angle_deg": finite(r["wheel_angle_deg"]),
                     "archived_wheel_valid": r["wheel_valid"].lower() in ("true", "1"),
                     "motion": VisualMotion(valid=r["motion_valid"].lower() in ("true", "1"),
                         confidence=finite(r["motion_confidence"]),
                         n_tracks=int(r["motion_tracks"]), n_inliers=int(r["motion_inliers"]),
                         observation_dt_s=finite(r["observation_dt_s"]),
                         raw_yaw_rate_deg_s=finite(r["raw_yaw_rate_deg_s"]),
                         yaw_rate_deg_s=finite(r["filtered_yaw_rate_deg_s"]),
                         sd_rate_deg_s=finite(r["sd_yaw_rate_deg_s"]))})
    return rows


def model_motion(angle, speed, dt, std=.05, confidence=.95, valid=True):
    yaw = math.degrees(speed / 2.7 * math.tan(math.radians(angle / 15.)))
    return VisualMotion(valid=valid, raw_yaw_rate_deg_s=yaw, yaw_rate_deg_s=yaw,
                        sd_rate_deg_s=std, confidence=confidence, n_tracks=150,
                        n_inliers=140, observation_dt_s=dt)


def synthetic_inputs():
    """Deterministic perturbations, independent of the real-video windows."""
    result = {}
    for fps in (10., 16., 30.):
        dt = 1. / fps
        for speed in (3., 10., 15.):
            name = f"smooth_turn_{int(fps)}fps_{int(speed)}mps"
            rows = []
            for k in range(int(8*fps)):
                t = k*dt
                # Finite-rate entry and exit, with a known constant plateau.
                truth = 0. if t < 1 else 60.*min(1., t-1.) if t < 4 else 60.*max(0., 5.-t)
                perturbation = 8.*math.sin(2*math.pi*5.7*t) + 3.*math.sin(2*math.pi*2.1*t)
                rows.append({"frame": k, "t_s": t, "speed_mps": speed,
                             "speed_source": "sensor", "truth_deg": truth,
                             "motion": model_motion(truth+perturbation, speed, dt)})
            result[name] = rows
    for name in ("isolated_yaw_spike", "two_frame_speed_error", "above_threshold_speed_error", "low_speed_amplification",
                 "dropout_recovery", "sustained_120deg_step", "step_return_120deg", "cadence_noise_120deg",
                 "start_low_speed_glitch", "start_high_speed_glitch", "single_held_wrong_speed"):
        rows = []
        fps, dt, speed = 16., 1./16., 10.
        for k in range(128):
            t, truth = k*dt, 45.
            observation, observed_speed, valid = truth, speed, True
            if name == "isolated_yaw_spike" and k == 48:
                observation = 480.
            if name == "two_frame_speed_error" and 48 <= k < 50:
                observed_speed = 2.
            if name == "above_threshold_speed_error" and 48 <= k < 50:
                observed_speed = 3.
            if name == "start_low_speed_glitch" and k == 0:
                observed_speed = 2.1
            if name == "start_high_speed_glitch" and k == 0:
                observed_speed = 30.
            if name == "single_held_wrong_speed" and 48 <= k < 64:
                observed_speed = 3.
            if name == "low_speed_amplification":
                speed, observed_speed, truth, observation = 1.1, 1.1, 0., 0.
            if name == "dropout_recovery" and 48 <= k < 51:
                valid = False
            if name == "sustained_120deg_step":
                truth = observation = 0. if t < 2. else 120.
            if name == "step_return_120deg":
                truth = observation = 120. if t < 2. else 0.
            if name == "cadence_noise_120deg":
                truth, observation = 120., 120. + (24. if k % 2 else -24.)
            motion = model_motion(observation, speed, dt, valid=valid)
            if name == "low_speed_amplification":
                motion.raw_yaw_rate_deg_s = motion.yaw_rate_deg_s = 2.5*math.sin(2*math.pi*2.1*t)
                motion.sd_rate_deg_s = 1.2
            rows.append({"frame": k, "t_s": t, "speed_mps": observed_speed,
                         "speed_source": "sensor", "truth_deg": truth, "motion": motion})
            rows[-1]["speed_observation_key"] = 3. if name == "single_held_wrong_speed" and 48 <= k < 64 else t
        result[name] = rows
    for speed in (1.9, 2., 2.1):
        result[f"speed_boundary_{speed:.1f}mps"] = [
            {"frame": k, "t_s": k/16., "speed_mps": speed,
             "speed_source": "sensor", "truth_deg": 45.,
             "motion": model_motion(45., speed, 1./16.)}
            for k in range(64)]
    return result


def replay(cls, cfg, rows):
    est, outputs = cls(cfg, "diagnostic.mp4"), []
    supports_speed_key = "speed_observation_key" in inspect.signature(est.update).parameters
    contract = {"same_timestamp_errors": 0, "invalid_finite_errors": 0}
    for row in rows:
        kwargs = {"speed_observation_key": row.get("speed_observation_key", row["t_s"])} if supports_speed_key else {}
        r = est.update(row["motion"], row["t_s"], row["speed_mps"], row["speed_source"], **kwargs)
        repeated = est.update(row["motion"], row["t_s"], row["speed_mps"], row["speed_source"], **kwargs)
        if repeated != r:
            contract["same_timestamp_errors"] += 1
        if r.valid != math.isfinite(r.angle_deg):
            contract["invalid_finite_errors"] += 1
        outputs.append({"frame": row["frame"], "t_s": row["t_s"],
                        "truth_deg": row.get("truth_deg", math.nan),
                        "input_speed_mps": row["speed_mps"],
                        "input_speed_observation_key": row.get("speed_observation_key", row["t_s"]),
                        "input_yaw_deg_s": row["motion"].raw_yaw_rate_deg_s,
                        **asdict(r)})
    return outputs, contract


def percentile(x, p=95):
    return float(np.percentile(x, p)) if len(x) else None


def metrics(rows):
    valid = [r for r in rows if r["valid"]]
    rates, accelerations, steps, variation = [], [], [], 0.
    previous_rate = None
    previous_midpoint = None
    for a, b in zip(rows, rows[1:]):
        dt = b["t_s"] - a["t_s"]
        if not a["valid"] or not b["valid"] or not 0 < dt <= .35:
            previous_rate = previous_midpoint = None
            continue
        d = b["angle_deg"] - a["angle_deg"]
        rate, midpoint = d/dt, (a["t_s"]+b["t_s"])/2.
        rates.append(abs(rate))
        steps.append(abs(d))
        variation += abs(d)
        if previous_rate is not None:
            accelerations.append(abs((rate-previous_rate)/(midpoint-previous_midpoint)))
        previous_rate, previous_midpoint = rate, midpoint
    errors = [abs(r["angle_deg"]-r["truth_deg"]) for r in valid
              if math.isfinite(r["truth_deg"])]
    angles = [r["angle_deg"] for r in valid]
    out = {"frames": len(rows), "valid_frames": len(valid),
           "valid_ratio": len(valid)/max(1, len(rows)),
           "angle_min_deg": min(angles, default=None), "angle_max_deg": max(angles, default=None),
           "abs_angle_p95_deg": percentile([abs(x) for x in angles]),
           "step_p95_deg": percentile(steps), "step_max_deg": max(steps, default=None),
           "rate_abs_p95_deg_s": percentile(rates), "rate_abs_max_deg_s": max(rates, default=None),
           "accel_abs_p95_deg_s2": percentile(accelerations),
           "accel_abs_max_deg_s2": max(accelerations, default=None),
           "total_variation_deg": variation, "statuses": dict(Counter(r["status"] for r in rows)),
           "synthetic_mae_deg": float(np.mean(errors)) if errors else None,
           "synthetic_error_p95_deg": percentile(errors),
           "synthetic_error_max_deg": max(errors, default=None)}
    tail = [r for r in rows if r["valid"] and r["t_s"] >= rows[-1]["t_s"]-1.]
    out["last_second_mean_deg"] = float(np.mean([r["angle_deg"] for r in tail])) if tail else None
    return out


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(clean(r) for r in rows)


def plot(case, before, after, path, baseline_label="v0.12 baseline", current_label="current"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                             gridspec_kw={"height_ratios": [2.4, 1.]})
    t = [r["t_s"] for r in after]
    axes[0].plot(t, [r["raw_angle_deg"] if r["valid"] else math.nan for r in before],
                 color=".75", linewidth=.8, label="Raw inverse-bicycle observation")
    for label, rows, color in ((baseline_label, before, "#bf6c2f"), (current_label, after, "#186eaa")):
        y = [r["angle_deg"] if r["valid"] else math.nan for r in rows]
        axes[0].plot(t, y, color=color, linewidth=1.4, label=label)
        rate = [(b["angle_deg"]-a["angle_deg"])/(b["t_s"]-a["t_s"])
                if a["valid"] and b["valid"] else math.nan for a, b in zip(rows, rows[1:])]
        axes[1].plot(t[1:], rate, color=color, linewidth=1.)
    if any(math.isfinite(r["truth_deg"]) for r in after):
        axes[0].plot(t, [r["truth_deg"] for r in after], color="black", linestyle="--", label="Synthetic truth")
    axes[0].set_title(case)
    axes[0].set_ylabel("Steering wheel angle (deg)")
    axes[1].set_ylabel("Rate (deg/s)")
    axes[1].set_xlabel("Video / simulation time (s)")
    axes[0].legend(loc="best", fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def compare(name, rows, old_class, new_class, old_cfg, new_cfg, output,
            baseline_label="v0.12 baseline", current_label="current"):
    before, old_contract = replay(old_class, old_cfg, rows)
    after, new_contract = replay(new_class, new_cfg, rows)
    target = output/name
    target.mkdir(parents=True, exist_ok=True)
    save_csv(target/"before.csv", before)
    save_csv(target/"after.csv", after)
    plot(name, before, after, target/"comparison.png", baseline_label, current_label)
    result = {"before": metrics(before), "after": metrics(after),
              "before_contract": old_contract, "after_contract": new_contract}
    common_before = [dict(r, valid=r["valid"] and other["valid"])
                     for r, other in zip(before, after)]
    common_after = [dict(r, valid=r["valid"] and other["valid"])
                    for r, other in zip(after, before)]
    result["common_support"] = {"before": metrics(common_before), "after": metrics(common_after)}
    if rows and "archived_wheel_valid" in rows[0] and old_class.__module__.endswith("_v0120_baseline"):
        errors = [abs(r["angle_deg"]-source["archived_wheel_angle_deg"])
                  for source, r in zip(rows, before)
                  if r["valid"] and source["archived_wheel_valid"]]
        result["baseline_reproduction"] = {
            "validity_mismatches": sum(source["archived_wheel_valid"] != r["valid"]
                                       for source, r in zip(rows, before)),
            "max_angle_difference_deg": max(errors, default=None)}
    if name == "sustained_120deg_step":
        for key, series in (("before", before), ("after", after)):
            reached = next((r["t_s"] for r in series if r["valid"] and r["t_s"] >= 2. and r["angle_deg"] >= 108.), None)
            result[key]["step_90pct_delay_s"] = reached-2. if reached is not None else None
    if name == "step_return_120deg":
        for key, series in (("before", before), ("after", after)):
            reached = next((r["t_s"] for r in series if r["valid"] and r["t_s"] >= 2. and abs(r["angle_deg"]) <= 12.), None)
            result[key]["return_90pct_delay_s"] = reached-2. if reached is not None else None
    if name.startswith("smooth_turn_"):
        for key, series in (("before", before), ("after", after)):
            plateau = [r["angle_deg"] for r in series if r["valid"] and 3. <= r["t_s"] < 4.]
            result[key]["plateau_mean_deg"] = float(np.mean(plateau)) if plateau else None
            result[key]["plateau_bias_deg"] = float(np.mean(plateau))-60. if plateau else None
            # Require 0.25 seconds inside the 3-degree band; noise crossing the
            # band once does not establish return-to-centre settling.
            settled = None
            for i, sample in enumerate(series):
                if sample["t_s"] < 5. or not sample["valid"] or abs(sample["angle_deg"]) > 3.:
                    continue
                window = [r for r in series[i:] if r["t_s"] <= sample["t_s"]+.25+1e-8]
                if (window[-1]["t_s"] >= sample["t_s"]+.25-1e-8
                        and all(r["valid"] and abs(r["angle_deg"]) <= 3. for r in window)):
                    settled = sample["t_s"]-5.
                    break
            result[key]["return_3deg_settle_delay_s"] = settled
    write_json(target/"metrics.json", result)
    return result


def write_report(report, output):
    def number(v):
        return "未输出" if v is None else f"{v:.3f}"
    lines = ["# 方向盘转角稳健优化独立复测", "",
        "本次使用原有三段视频的相同逐帧视觉运动和因果车速缓存，对比保留的 v0.12.0 与当前算法。"
        "没有重新推理感知网络，没有同步 CAN 或方向盘真值，因此下面的平滑性指标不代表实际转角更准确，也不能证明已达到熟练驾驶员水平。", "",
        "## 实录诊断", "",
        "角速度与角加速度仅对相邻有效输出计算，缺失和预热段不跨段求导。新版含启动观测窗，因此必须同时看覆盖率。", "",
        "|窗口|有效帧数 旧→新|角速度绝对值 P95 旧→新 °/s|角加速度绝对值峰值 旧→新 °/s²|绝对角 P95 旧→新 °|", "|---|---:|---:|---:|---:|"]
    for name, value in report["real"].items():
        a, b = value["before"], value["after"]
        pairs = [f"{a['valid_frames']}→{b['valid_frames']} / {b['frames']}"]
        pairs += [f"{number(a[k])}→{number(b[k])}" for k in
                  ("rate_abs_p95_deg_s", "accel_abs_max_deg_s2", "abs_angle_p95_deg")]
        lines.append(f"|{name}|"+"|".join(pairs)+"|")
    lines += ["", "对照基线与原归档重放的有效性和每帧角度完全一致，具体差值见 summary.json 的 baseline_reproduction。"
              "common_support 另给出仅双方均有效时的指标，防止把拒绝困难样本误读成精度提升。", "",
              "## 启动窗消融", "",
              "保持当前算法的其他配置，只对比启动窗关闭与默认启用。窗口名称沿用原缓存，straight 不构成独立直行真值标签。", "",
              "|窗口|有效帧 启动窗关闭→启用|绝对角 P95 关闭→启用 °|最大正角 关闭→启用 °|", "|---|---:|---:|---:|"]
    for name, value in report["startup_ablation"].items():
        a, b = value["before"], value["after"]
        lines.append(f"|{name}|{a['valid_frames']}→{b['valid_frames']}|{number(a['abs_angle_p95_deg'])}→{number(b['abs_angle_p95_deg'])}|{number(a['angle_max_deg'])}→{number(b['angle_max_deg'])}|")
    lines += ["", "启动窗不强制归零，使用短时间内的观测初始化；它会减少可用帧，也会改变首个角值。"
              "启动窗关闭时，旧初值叠加变化率约束可能使偏大角度回落更慢，应结合消融记录分析，不能只汇报抖动下降。", "",
              "## 合成扰动与响应代价", "",
              "合成真值由明确的自行车运动方程生成，只用于单元级输入扰动与响应检查，不是车辆道路实验。误差只对有效输出统计，覆盖率为零时误差为空。", "",
              "|合成场景|有效率 旧→新|MAE 旧→新 °|最大绝对误差 旧→新 °|", "|---|---:|---:|---:|"]
    for name, value in report["synthetic"].items():
        a, b = value["before"], value["after"]
        lines.append(f"|{name}|{a['valid_ratio']:.1%}→{b['valid_ratio']:.1%}|{number(a['synthetic_mae_deg'])}→{number(b['synthetic_mae_deg'])}|{number(a['synthetic_error_max_deg'])}→{number(b['synthetic_error_max_deg'])}|")
    lines += ["", "|响应指标|旧版 s|新版 s|", "|---|---:|---:|"]
    for name, key, label in (("sustained_120deg_step", "step_90pct_delay_s", "120°阶跃达到90%"),
                              ("step_return_120deg", "return_90pct_delay_s", "120°回正达到90%"),
                              ("smooth_turn_16fps_10mps", "return_3deg_settle_delay_s", "温和转弯回正至3°内并维持0.25秒")):
        value = report["synthetic"][name]
        lines.append(f"|{label}|{number(value['before'][key])}|{number(value['after'][key])}|")
    lines += ["", "平滑与限速会增加快速转向的响应时间。温和转弯的稳态偏差、峰值、全程误差也已保留，不能将稳定性改善解释成所有场景的误差都降低。", "",
              "## 复现和适用范围", "",
              "运行项目工具 tools/compare_steering_wheel_robustness.py。完整输入 SHA256、旧新核心 SHA256、配置、逐帧输出和图在同目录。"
              "输入只覆盖三段短窗口，共608帧，不能代表全体录像或车辆闭环；开启/关闭启动窗是工程消融，不是论文新颖性证明。", "",
              "没有真实方向盘标定、同步传感器和熟练驾驶员参考，本次不能报告实车转角 MAE、横向跟踪误差、乘坐舒适度、实际横向 jerk 或论文录用保证。"]
    (output/"独立复测报告.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RECORD/"comparison")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--baseline", type=Path, default=RECORD/"baseline_v0120")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from ruralav.planning.steering_wheel import SteeringWheelEstimator
    old_class = load_baseline(args.baseline/"steering_wheel.py")
    old_cfg = yaml.safe_load((args.baseline/"default.yaml").read_text(encoding="utf-8"))
    new_cfg = load_config(overrides={"steering_wheel": {"sensor_csv": None}})
    old_cfg["steering_wheel"]["sensor_csv"] = None
    report = {"limitation": "Real-video rows have no measured steering-wheel truth. Rate/acceleration and amplitude statistics are numerical diagnostics, not accuracy or comfort validation. Synthetic cases are inverse-bicycle perturbation tests, not vehicle experiments.",
              "baseline_sha256": sha(args.baseline/"steering_wheel.py"),
              "current_sha256": sha(APP/"ruralav/planning/steering_wheel.py"),
              "baseline_options": old_cfg["steering_wheel"], "current_options": new_cfg["steering_wheel"],
              "real": {}, "synthetic": {}, "startup_ablation": {}, "inputs": {}}
    for name in CASES:
        source = args.source/name/"observations.csv"
        osd = APP/"outputs/osd"/f"{VIDEO_STEMS[name]}_osd.csv"
        report["inputs"][name] = {"path": str(source), "sha256": sha(source),
            "speed_observation_identity_source": "Exact causal OSD row timestamp from SpeedSource.observation_key_at; observed speeds checked against preserved CSV row by row",
            "osd_path": str(osd), "osd_sha256": sha(osd)}
        report["real"][name] = compare(name, real_inputs(source, new_cfg), old_class, SteeringWheelEstimator,
                                         old_cfg, new_cfg, args.out/"real")
        no_startup_cfg = yaml.safe_load(yaml.safe_dump(new_cfg))
        no_startup_cfg["steering_wheel"]["model_startup_window_s"] = 0.
        report["startup_ablation"][name] = compare(name, real_inputs(source, new_cfg), SteeringWheelEstimator,
            SteeringWheelEstimator, no_startup_cfg, new_cfg, args.out/"startup_ablation")
    # Synthetic calibration is known; real-video settings remain nominal.
    old_synth, new_synth = yaml.safe_load(yaml.safe_dump(old_cfg)), yaml.safe_load(yaml.safe_dump(new_cfg))
    for cfg in (old_synth, new_synth):
        cfg["steering_wheel"].update(wheelbase_m=2.7, steering_ratio=15., parameters_estimated=False)
    for name, rows in synthetic_inputs().items():
        report["synthetic"][name] = compare(name, rows, old_class, SteeringWheelEstimator,
                                               old_synth, new_synth, args.out/"synthetic")
    write_json(args.out/"summary.json", report)
    write_report(report, args.out)
    print(json.dumps(clean({"out": str(args.out), "real": report["real"],
                            "step": report["synthetic"]["sustained_120deg_step"]}), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
