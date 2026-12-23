"""Train the stereo branch (MonoPriorStereo) of the unified mono/stereo depth model.

Stage 'synth': VKITTI2 + SceneFlow Driving (no KITTI), validated zero-shot on KITTI 2015/2012.
Stage 'kitti': fine-tune on KITTI 2012 (all 194) + KITTI 2015 train split (160; idx % 5 != 0),
               validated on the held-out KITTI 2015 val split (40; idx % 5 == 0).
The Metric3D mono branch is frozen and not trained; its output is the precomputed prior.
No model selection on validation data: the final checkpoint of each stage is the result.

python tools/stereo/train_stereo.py --stage synth --name synth_v1 --steps 40000
python tools/stereo/train_stereo.py --stage kitti --name kitti_v1 --init outputs/stereo_train/synth_v1/last.pth
Resume an interrupted run: same command + --resume
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import ConcatDataset, DataLoader  # noqa: E402

import stereo_data as sd  # noqa: E402
import stereo_eval as se  # noqa: E402
from ruralav.perception.stereo_net import MonoPriorStereo, default_args, sequence_loss  # noqa: E402

MODELS = {
    "fast": dict(n_downsample=3, n_gru_layers=2, slow_fast_gru=True),
    "std": dict(n_downsample=2, n_gru_layers=3, slow_fast_gru=False),
}


def build_train_set(a, prior_root):
    parts = []
    if a.stage == "synth":
        vk = sd.vkitti2(a.data)
        sf = sd.sceneflow_driving(a.data)
        if not vk:
            raise SystemExit("VKITTI2 not found")
        if not sf and not a.allow_missing:
            raise SystemExit("SceneFlow Driving not found (use --allow-missing to train without it)")
        aug = sd.Augment(crop=tuple(a.crop), log2_scale=(-0.2, 0.4))
        parts.append(sd.StereoDataset(vk, prior_root, aug, seed=a.seed))
        for r in range(a.sf_repeat if sf else 0):
            parts.append(sd.StereoDataset(sf, prior_root, aug, seed=a.seed + 1 + r))
        desc = {"vkitti2": len(vk), "sceneflow_driving": len(sf), "sceneflow_repeat": a.sf_repeat if sf else 0}
    else:
        k12 = sd.kitti2012(a.data)
        k15 = sd.kitti2015(a.data, "train")
        aug = sd.Augment(crop=tuple(a.crop), log2_scale=(-0.2, 0.2))
        parts += [sd.StereoDataset(k12, prior_root, aug, seed=a.seed),
                  sd.StereoDataset(k15, prior_root, aug, seed=a.seed + 1)]
        desc = {"kitti2012": len(k12), "kitti2015_train": len(k15)}
    return ConcatDataset(parts), desc


def val_sets(a):
    if a.stage == "synth":
        return {"kitti2015_all": sd.kitti2015(a.data, "all"), "kitti2012_all": sd.kitti2012(a.data)}
    return {"kitti2015_val": sd.kitti2015(a.data, "val")}


def infinite(loader):
    while True:
        for batch in loader:
            yield batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["synth", "kitti"], required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="D:/codex_paper/自动驾驶项目/datasets")
    ap.add_argument("--out-root", default=str(ROOT.parent.parent / "测试&运行缓存" / "测试结果" / "stereo_train"))
    ap.add_argument("--model", choices=list(MODELS), default="fast")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--wdecay", type=float, default=1e-5)
    ap.add_argument("--crop", type=int, nargs=2, default=[320, 736])
    ap.add_argument("--iters", type=int, default=12, help="GRU iterations in training")
    ap.add_argument("--val-iters", type=int, nargs="+", default=[8])
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--val-max", type=int, default=None, help="limit images per val set (smoke tests)")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--sf-repeat", type=int, default=2)
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--init", default=None, help="checkpoint to initialise weights from")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--stop-after", type=int, default=None, help="exit after this many steps in this process")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--prior-dirs", nargs="+", default=["priors", "priors_616x1064"],
                    help="prior variants under --data; training samples one per item, validation reports each")
    a = ap.parse_args()
    a.steps = a.steps or (40000 if a.stage == "synth" else 6000)
    a.lr = a.lr or (2e-4 if a.stage == "synth" else 1e-4)

    out = Path(a.out_root) / a.name
    out.mkdir(parents=True, exist_ok=True)
    prior_roots = [os.path.join(a.data, d) for d in a.prior_dirs]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    dev = "cuda"

    model_args = dict(MODELS[a.model])
    model = MonoPriorStereo(default_args(**model_args)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wdecay, eps=1e-8)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, a.steps + 100, pct_start=0.01,
                                                cycle_momentum=False, anneal_strategy="linear")
    scaler = torch.amp.GradScaler("cuda")
    step = 0
    last = out / "last.pth"
    if a.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        print(f"resumed from {last} at step {step}", flush=True)
    elif a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        if ck["model_args"] != model_args:
            raise SystemExit(f"--init model args {ck['model_args']} != {model_args}")
        model.load_state_dict(ck["model"])
        print(f"initialised from {a.init} (step {ck['step']}, stage {ck['args']['stage']})", flush=True)

    train_set, desc = build_train_set(a, prior_roots)
    cfg = dict(vars(a), model_args=model_args, train_set=desc, n_params=sum(p.numel() for p in model.parameters()))
    if step == 0:
        with open(out / "config.json", "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(json.dumps(cfg, ensure_ascii=False), flush=True)
    loader = DataLoader(train_set, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                        pin_memory=True, drop_last=True, persistent_workers=a.workers > 0,
                        prefetch_factor=4 if a.workers > 0 else None)
    vsets = val_sets(a)

    def save(path):
        tmp = str(path) + ".tmp"
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "scaler": scaler.state_dict(), "step": step,
                    "args": vars(a), "model_args": model_args}, tmp)
        os.replace(tmp, path)

    def validate():
        res = {"step": step}
        for name, samples in vsets.items():
            for k, (pdir, root) in enumerate(zip(a.prior_dirs, prior_roots)):
                # 'stereo' ignores the prior, so run it only with the first variant
                modes = ("mono", "stereo", "stereo+prior") if k == 0 else ("mono", "stereo+prior")
                key = f"{name}|{pdir}"
                res[key] = se.evaluate(model, samples, root, a.val_iters, modes=modes, max_images=a.val_max)
                print(f"[val step {step}] {key}\n{se.format_table(res[key])}", flush=True)
        with open(out / "val.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")

    log_f = open(out / "log.csv", "a", newline="")
    log = csv.writer(log_f)
    if step == 0:
        log.writerow(["step", "loss", "epe", "d1", "lr", "sec_per_step", "data_wait", "gpu_mem_gib", "time"])
    model.train()
    model.freeze_bn()
    it = infinite(loader)
    acc = {"loss": 0.0, "epe": 0.0, "d1": 0.0, "n": 0, "wait": 0.0}
    t_log = time.time()
    steps_this_run = 0
    while step < a.steps:
        t0 = time.time()
        left, right, disp, valid, prior = next(it)
        acc["wait"] += time.time() - t0
        left, right = left.to(dev, non_blocking=True), right.to(dev, non_blocking=True)
        disp, valid, prior = disp.to(dev, non_blocking=True), valid.to(dev, non_blocking=True), prior.to(dev, non_blocking=True)
        preds = model(left, right, prior=prior, iters=a.iters, grad_ckpt=a.grad_ckpt)
        loss, metrics = sequence_loss(preds, disp, valid)
        if not torch.isfinite(loss):
            print(f"non-finite loss at step {step}; skipping batch", flush=True)
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        step += 1
        steps_this_run += 1
        acc["loss"] += loss.item()
        acc["epe"] += metrics["epe"]
        acc["d1"] += metrics["d1"]
        acc["n"] += 1
        if step % a.log_every == 0:
            n = acc["n"]
            dt = (time.time() - t_log) / n
            row = [step, acc["loss"] / n, acc["epe"] / n, acc["d1"] / n, sched.get_last_lr()[0], dt,
                   acc["wait"] / n, torch.cuda.max_memory_allocated() / 2 ** 30, time.strftime("%Y-%m-%d %H:%M:%S")]
            log.writerow(row)
            log_f.flush()
            eta_h = (a.steps - step) * dt / 3600
            print(f"step {step}/{a.steps} loss {row[1]:.3f} epe {row[2]:.3f} d1 {row[3] * 100:.2f}% "
                  f"lr {row[4]:.2e} {dt:.2f}s/step (data wait {row[6]:.2f}s) mem {row[7]:.2f}GiB ETA {eta_h:.1f}h",
                  flush=True)
            acc = {"loss": 0.0, "epe": 0.0, "d1": 0.0, "n": 0, "wait": 0.0}
            t_log = time.time()
        if step % a.save_every == 0:
            save(last)
        if step % a.val_every == 0 or step == a.steps:
            validate()
            if step % 10000 == 0:
                save(out / f"step{step:06d}.pth")
        if a.stop_after and steps_this_run >= a.stop_after:
            save(last)
            print(f"stop-after reached at step {step}", flush=True)
            break
    save(last)
    log_f.close()
    print("TRAINING_DONE" if step >= a.steps else "TRAINING_PAUSED", step, flush=True)


if __name__ == "__main__":
    main()
