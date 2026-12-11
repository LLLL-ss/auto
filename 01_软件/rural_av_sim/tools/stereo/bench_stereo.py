"""Measure training step time / peak memory and inference latency of
MonoPriorStereo on this GPU with random inputs (no data needed).

python tools/stereo/bench_stereo.py --crop 320 736 --batch 2 --iters 16 --ckpt
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch  # noqa: E402

from ruralav.perception.stereo_net import MonoPriorStereo, default_args, sequence_loss  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crop", type=int, nargs=2, default=[320, 736])
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--iters", type=int, default=16)
    ap.add_argument("--ckpt", action="store_true")
    ap.add_argument("--corr", default="reg")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--infer", type=int, nargs=2, action="append", default=None,
                    help="inference sizes H W (repeatable)")
    ap.add_argument("--infer-iters", type=int, default=32)
    ap.add_argument("--ndown", type=int, default=2)
    ap.add_argument("--gru", type=int, default=3)
    ap.add_argument("--slowfast", action="store_true")
    a = ap.parse_args()
    dev = "cuda"
    torch.backends.cudnn.benchmark = True
    model = MonoPriorStereo(default_args(corr_implementation=a.corr, n_downsample=a.ndown,
                                         n_gru_layers=a.gru, slow_fast_gru=a.slowfast)).to(dev)
    print(f"config ndown={a.ndown} gru={a.gru} slowfast={a.slowfast}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda")
    model.train()
    model.freeze_bn()
    H, W = a.crop
    B = a.batch

    def batch():
        im1 = torch.rand(B, 3, H, W, device=dev) * 255
        im2 = torch.rand(B, 3, H, W, device=dev) * 255
        gt = torch.rand(B, 1, H, W, device=dev) * 150
        prior = gt * (0.8 + 0.4 * torch.rand_like(gt))
        return im1, im2, gt, prior

    torch.cuda.reset_peak_memory_stats()
    times = []
    for s in range(a.steps + 2):
        im1, im2, gt, prior = batch()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        preds = model(im1, im2, prior=prior, iters=a.iters, grad_ckpt=a.ckpt)
        loss, _ = sequence_loss(preds, gt, gt > 0)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        if s >= 2:
            times.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**30
    ms = 1000 * sum(times) / len(times)
    print(f"TRAIN crop {H}x{W} batch {B} iters {a.iters} ckpt {a.ckpt} corr {a.corr}: "
          f"{ms:.0f} ms/step, peak {peak:.2f} GiB, {3600 / (ms / 1000):.0f} steps/h", flush=True)

    model.eval()
    for hw in (a.infer or [[384, 1248], [736, 1280]]):
        h, w = hw
        im1 = torch.rand(1, 3, h, w, device=dev) * 255
        prior = torch.rand(1, 1, h, w, device=dev) * 100
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for k in range(4):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                model(im1, im1, prior=prior, iters=a.infer_iters, test_mode=True)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t0
        print(f"INFER {h}x{w} iters {a.infer_iters}: {dt * 1000:.0f} ms, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
