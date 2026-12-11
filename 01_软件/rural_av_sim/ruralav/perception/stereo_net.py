"""Stereo half of the unified mono/stereo depth model.

Built on the vendored, UNMODIFIED RAFT-Stereo (MIT, Princeton VL;
third_party/RAFT-Stereo): its feature/context encoders, 1D correlation
pyramid and multi-level GRU update block are used as-is. This subclass only
replaces the forward pass to add:

1. Mono prior. An optional prior disparity map (from the frozen Metric3D mono
   branch, d = fx * B / Z_mono; 0 where the mono depth is invalid) initialises
   the disparity field and is encoded into the 1/4-resolution context
   features. The encoder's last conv is zero-initialised, so before training
   the network behaves exactly like plain RAFT-Stereo with a warm start.
2. Optional gradient checkpointing of each GRU iteration (8 GB laptop GPU).
3. torch.autocast instead of the deprecated torch.cuda.amp API.

Convention: disparity is positive pixels with x_right = x_left - d (KITTI,
SceneFlow, VKITTI2). RAFT-Stereo internally predicts flow_x = -d.
Input height/width must be divisible by 32 (pad at inference).

This module is NOT imported by the runtime pipeline; the monocular path is
unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

RAFT_DIR = Path(__file__).resolve().parents[2] / "third_party" / "RAFT-Stereo"
if str(RAFT_DIR) not in sys.path:
    sys.path.insert(0, str(RAFT_DIR))
from core.raft_stereo import RAFTStereo  # noqa: E402  (vendored, MIT)
from core.corr import CorrBlock1D, PytorchAlternateCorrBlock1D  # noqa: E402


def default_args(**overrides):
    """Upstream RAFT-Stereo defaults (train_stereo.py), pure-PyTorch correlation."""
    args = SimpleNamespace(hidden_dims=[128] * 3, corr_implementation="reg",
                           shared_backbone=False, corr_levels=4, corr_radius=4,
                           n_downsample=2, context_norm="batch", slow_fast_gru=False,
                           n_gru_layers=3, mixed_precision=True)
    for key, value in overrides.items():
        if not hasattr(args, key):
            raise KeyError(f"unknown RAFT-Stereo arg {key}")
        setattr(args, key, value)
    return args


class MonoPriorStereo(RAFTStereo):
    PRIOR_SCALE = 1.0 / 64.0  # disparity (px) -> network input units

    def __init__(self, args=None):
        args = args or default_args()
        if args.corr_implementation not in ("reg", "alt"):
            raise ValueError("only the pure-PyTorch correlation ('reg'/'alt') is supported here")
        super().__init__(args)
        layers, cin = [], 2
        for i in range(args.n_downsample):
            cout = 64 if i == 0 else 96
            layers += [nn.Conv2d(cin, cout, 7 if i == 0 else 3, stride=2,
                                 padding=3 if i == 0 else 1), nn.ReLU(inplace=True)]
            cin = cout
        last = nn.Conv2d(cin, args.hidden_dims[2], 3, padding=1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.prior_enc = nn.Sequential(*layers, last)

    @property
    def factor(self):
        return 2 ** self.args.n_downsample

    def prior_lowres(self, prior):
        """Masked average of the full-res prior on the 1/factor grid, in low-res pixels."""
        valid = (prior > 0).float()
        f = self.factor
        num = F.avg_pool2d(prior.float() * valid, f, f)
        den = F.avg_pool2d(valid, f, f)
        return torch.where(den > 0, num / den.clamp_min(1e-6), torch.zeros_like(num)) / f

    def forward(self, image1, image2, prior=None, iters=12, test_mode=False, grad_ckpt=False):
        a = self.args
        image1 = (2 * (image1 / 255.0) - 1.0).contiguous()
        image2 = (2 * (image2 / 255.0) - 1.0).contiguous()
        cuda = image1.device.type == "cuda"
        amp = dict(device_type="cuda" if cuda else "cpu", dtype=torch.float16,
                   enabled=bool(a.mixed_precision and cuda))

        with torch.autocast(**amp):
            cnet_list = self.cnet(image1, num_layers=a.n_gru_layers)
            fmap1, fmap2 = self.fnet([image1, image2])
            net_list = [torch.tanh(x[0]) for x in cnet_list]
            inp_list = [torch.relu(x[1]) for x in cnet_list]
            if prior is not None:
                pin = torch.cat([prior * self.PRIOR_SCALE, (prior > 0).to(prior.dtype)], 1)
                inp_list[0] = inp_list[0] + self.prior_enc(pin)
            inp_list = [list(conv(i).split(split_size=conv.out_channels // 3, dim=1))
                        for i, conv in zip(inp_list, self.context_zqr_convs)]

        corr_cls = CorrBlock1D if a.corr_implementation == "reg" else PytorchAlternateCorrBlock1D
        corr_fn = corr_cls(fmap1.float(), fmap2.float(), radius=a.corr_radius, num_levels=a.corr_levels)

        coords0, coords1 = self.initialize_flow(net_list[0])
        if prior is not None:
            d0 = self.prior_lowres(prior)
            coords1 = coords1 + torch.cat([-d0, torch.zeros_like(d0)], 1)

        def step(corr, flow, *nets):
            nets = list(nets)  # update_block assigns into the list in place
            with torch.autocast(**amp):
                if a.n_gru_layers == 3 and a.slow_fast_gru:
                    nets = self.update_block(nets, inp_list, iter32=True, iter16=False,
                                             iter08=False, update=False)
                if a.n_gru_layers >= 2 and a.slow_fast_gru:
                    nets = self.update_block(nets, inp_list, iter32=a.n_gru_layers == 3,
                                             iter16=True, iter08=False, update=False)
                nets, up_mask, delta = self.update_block(nets, inp_list, corr, flow,
                                                         iter32=a.n_gru_layers == 3,
                                                         iter16=a.n_gru_layers >= 2)
            return (*nets, up_mask, delta)

        preds = []
        flow_up = None
        for itr in range(iters):
            coords1 = coords1.detach()
            corr = corr_fn(coords1)
            flow = coords1 - coords0
            if grad_ckpt and self.training and torch.is_grad_enabled():
                out = checkpoint(step, corr, flow, *net_list, use_reentrant=False)
            else:
                out = step(corr, flow, *net_list)
            net_list, up_mask, delta = list(out[:-2]), out[-2], out[-1]
            # stereo: project the update onto the epipolar line (out-of-place)
            delta = torch.cat([delta[:, :1], torch.zeros_like(delta[:, 1:])], 1).float()
            coords1 = coords1 + delta
            if test_mode and itr < iters - 1:
                continue
            flow_up = self.upsample_flow(coords1 - coords0, up_mask.float())[:, :1]
            preds.append(-flow_up)  # positive disparity

        if test_mode:
            return -(coords1 - coords0)[:, :1], preds[-1]
        return preds


def sequence_loss(preds, gt, valid, gamma=0.9, max_disp=700.0):
    """Upstream RAFT-Stereo sequence loss (exponentially weighted L1) + metrics.

    preds: list of (B,1,H,W) positive disparities; gt (B,1,H,W); valid (B,1,H,W) bool.
    """
    valid = valid & (gt < max_disp) & torch.isfinite(gt)
    n = len(preds)
    loss = gt.new_zeros(())
    denom = valid.sum().clamp_min(1)
    for i, pred in enumerate(preds):
        w = gamma ** (n - i - 1)
        err = (pred - gt).abs()
        loss = loss + w * (err * valid).sum() / denom
    with torch.no_grad():
        err = (preds[-1] - gt).abs()[valid]
        rel = err / gt[valid].clamp_min(1e-3)
        metrics = {
            "epe": err.mean().item() if err.numel() else float("nan"),
            "1px": (err < 1).float().mean().item() if err.numel() else float("nan"),
            "d1": ((err > 3) & (rel > 0.05)).float().mean().item() if err.numel() else float("nan"),
        }
    return loss, metrics
