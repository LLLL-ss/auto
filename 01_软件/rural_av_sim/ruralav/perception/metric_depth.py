"""Local adapter for the unmodified BSD-licensed Metric3D v2 Small network.

Follows upstream hubconf.py: resize, mean padding, ImageNet normalization,
remove padding, then multiply canonical optical depth by resized fx / 1000.
The neural confidence output is not a calibrated probability and is not used
as one. Runtime inference never downloads weights or imports mmcv/xformers.
"""
from __future__ import annotations

import importlib.util
import logging
import math
from contextlib import nullcontext
from types import MethodType, SimpleNamespace as NS

import cv2
import numpy as np

from ..config import ConfigError, resolve_path
from .inference import FixedShapeInference

log = logging.getLogger(__name__)


def _sdpa_attention(self, x, attn_bias=None):
    """Same pretrained attention, dispatched to PyTorch's fused CUDA kernels."""
    import torch.nn.functional as F

    if attn_bias is not None or self.tuning_mode is not None:
        return self._ruralav_original_forward(x, attn_bias)
    batch, tokens, channels = x.shape
    qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads,
                              channels // self.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    value = F.scaled_dot_product_attention(
        q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0)
    value = value.transpose(1, 2).reshape(batch, tokens, channels)
    return self.proj_drop(self.proj(value))


def _use_sdpa(encoder):
    # Install only on this model instance; vendor sources and checkpoint keys
    # stay unchanged. Unsupported tuning/bias calls retain upstream behavior.
    count = 0
    for block in encoder.modules():
        attention = getattr(block, "attn", None)
        if attention is not None and not hasattr(attention, "_ruralav_original_forward"):
            attention._ruralav_original_forward = attention.forward
            attention.forward = MethodType(_sdpa_attention, attention)
            count += 1
    return count


def _depth_anchors(decoder, probabilities):
    """The vendor's get_bins hardcodes CUDA. Cache identical bins on the target."""
    import torch

    batch = probabilities.shape[0]
    anchors = decoder._buffers.get("depth_expectation_anchor")
    if anchors is None or anchors.shape[0] < batch or anchors.device != probabilities.device:
        if probabilities.is_cuda:
            decoder.register_depth_expectation_anchor(decoder.num_depth_regressor_anchor, batch)
        else:
            bins = torch.linspace(math.log(decoder.min_val), math.log(decoder.max_val),
                                  decoder.num_depth_regressor_anchor).exp().to(probabilities.device)
            decoder.register_buffer("depth_expectation_anchor", bins.repeat(batch, 1), persistent=False)
    return decoder.depth_expectation_anchor[:batch, :, None, None]


def _predict_depth_only(decoder, features):
    """Evaluation path of pinned RAFTDepthNormalDPT5 (BSD-2-Clause).

    Keep all four recurrent depth/normal updates. Intermediate full-size
    depth/confidence/normal outputs never feed the recurrence, so only
    upsample the final depth. Leave the upstream training path untouched.
    """
    import torch
    import torch.nn.functional as F

    batch, height, width, _, _, registers = features[1]
    tokens = features[0]
    channels = decoder.in_channels[0]
    if decoder.use_cls_token:
        tokens = [[ft[:, 1 + registers:, :].view(batch, height, width, channels),
                   ft[:, :1 + registers, :].view(batch, 1, 1, channels * (1 + registers))]
                  for ft in tokens]
    else:
        tokens = [ft.view(batch, height, width, channels) for ft in tokens]
    encoder_features = decoder.token2feature(tokens)
    ref = decoder.decoder_mono(encoder_features)
    feature_map = ref[:, :-2]

    # Same expectation and normal normalization as upstream, without forcing
    # CPU/GPU synchronization for each diagnostic isnan/isinf branch.
    prob = decoder.depth_regressor(feature_map).softmax(dim=1)
    anchors = _depth_anchors(decoder, prob)
    initial_depth = torch.sum(prob * anchors, 1).unsqueeze(1)
    initial_depth = (decoder.clamp(initial_depth) - decoder.max_val) / decoder.regress_scale
    normals = decoder.normal_predictor(feature_map)
    nx, ny, nz = normals.split(1, dim=1)
    norm = torch.sqrt(nx ** 2.0 + ny ** 2.0 + nz ** 2.0) + 1e-10
    normal = torch.cat((nx / norm, ny / norm, nz / norm,
                        F.elu(ref[:, -1:]) + 1.0 + .01), dim=1)
    initial = torch.cat((initial_depth, ref[:, -2:-1], normal), dim=1)

    contexts = decoder.context_feature_encoder(encoder_features[::-1])
    nets = [torch.tanh(x[0]) for x in contexts]
    inputs = [torch.relu(x[1]) for x in contexts]
    inputs = [list(conv(i).split(conv.out_channels // 3, dim=1))
              for i, conv in zip(inputs, decoder.context_zqr_convs)]
    # Upstream coords0/coords1 are zero grids copied from CPU each frame.
    coords0 = torch.zeros((batch, 6, *nets[0].shape[-2:]), device=nets[0].device)
    coords1 = coords0 + initial
    for _ in range(decoder.iters):
        flow = coords1 - coords0
        if decoder.n_gru_layers == 3 and decoder.slow_fast_gru:
            nets = decoder.update_block(nets, inputs, iter32=True, iter16=False,
                                        iter08=False, update=False)
        if decoder.n_gru_layers >= 2 and decoder.slow_fast_gru:
            nets = decoder.update_block(nets, inputs, iter32=decoder.n_gru_layers == 3,
                                        iter16=True, iter08=False, update=False)
        nets, mask, delta = decoder.update_block(
            nets, inputs, None, flow, iter32=decoder.n_gru_layers == 3,
            iter16=decoder.n_gru_layers >= 2)
        coords1 = coords1 + delta
    # Channelwise convex upsampling is independent across depth/normals.
    depth = (coords1 - coords0)[:, :1]
    depth = decoder.upsample(depth, 4) if mask is None else decoder.upsample_flow(depth, mask)
    return decoder.clamp(depth * decoder.regress_scale + decoder.max_val)


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build_small(vendor):
    import torch.nn as nn

    backbone = _module(vendor / "mono/model/backbones/ViT_DINO_reg.py", "ruralav_metric3d_encoder")
    decoder = _module(vendor / "mono/model/decode_heads/RAFTDepthNormalDPTDecoder5.py", "ruralav_metric3d_decoder")
    # Exact merged values from the pinned Small configuration; no training tools.
    cfg = NS(model=NS(decode_head=NS(
        in_channels=[384] * 4, feature_channels=[96, 192, 384, 768],
        decoder_channels=[48, 96, 192, 384, 384], hidden_channels=[48] * 4,
        use_cls_token=True, up_scale=7, num_register_tokens=4, n_gru_layers=3,
        n_downsample=2, iters=4, slow_fast_gru=True)),
        data_basic=NS(depth_normalize=(0.1, 200)))
    model = nn.Module()
    model.depth_model = nn.Module()
    model.depth_model.encoder = backbone.vit_small_reg(drop_path_rate=0.0)
    # Upstream load_ckpt_dino also removes this training-only token; the
    # released depth checkpoint intentionally does not contain it.
    del model.depth_model.encoder.mask_token
    model.depth_model.decoder = decoder.RAFTDepthNormalDPT5(cfg)
    return model


class MetricDepth:
    def __init__(self, opts, device):
        import torch

        self.device = device
        self.size = tuple(opts.get("input_size", [616, 1064]))
        if len(self.size) != 2 or any(not isinstance(v, int) or v < 224 or v % 28 for v in self.size):
            raise ConfigError("metric_depth.input_size 必须为两个不小于 224 的 28 的整数倍")
        self.vendor = resolve_path(opts.get("repository", "third_party/Metric3D"))
        self.weights = resolve_path(opts.get("weights", "models/metric3d/metric_depth_vit_small_800k.pth"))
        self.model = _build_small(self.vendor)
        state = torch.load(self.weights, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state["model_state_dict"], strict=True)
        self.model.to(device).eval()
        self.attention = opts.get("attention", "sdpa")
        if self.attention not in ("sdpa", "eager"):
            raise ConfigError("metric_depth.attention 必须为 sdpa 或 eager")
        self.sdpa_blocks = _use_sdpa(self.model.depth_model.encoder) if self.attention == "sdpa" else 0
        self.depth_only = bool(opts.get("depth_only", True))
        if not self.depth_only and not device.startswith("cuda"):
            raise ConfigError("非 CUDA 设备运行 Metric3D 需要开启 depth_only")
        self.inference = FixedShapeInference(self._forward, opts.get("cuda_graph", True) and self.depth_only,
                                              "Metric3D")
        self.mean = torch.tensor([123.675, 116.28, 103.53], device=device)[:, None, None]
        self.std = torch.tensor([58.395, 57.12, 57.375], device=device)[:, None, None]
        self.amp = device.startswith("cuda") and bool(opts.get("half", True))
        self.last_error = ""
        log.info("测距深度模型：Metric3D v2 Small，%s，输入 %s", device, self.size)

    def _forward(self, tensor):
        features = self.model.depth_model.encoder(tensor)
        decoder = self.model.depth_model.decoder
        return (_predict_depth_only(decoder, features) if self.depth_only
                else decoder(features)["prediction"])

    def predict(self, bgr, fx):
        return self.submit(bgr, fx).cpu().numpy()

    def submit(self, bgr, fx):
        """Enqueue this frame's depth; CPU road/flow work can run before readback."""
        import torch
        import torch.nn.functional as F

        h, w = bgr.shape[:2]
        scale = min(self.size[0] / h, self.size[1] / w)
        rw, rh = int(w * scale), int(h * scale)
        # Resize the native camera layout first. A reversed channel stride
        # would force OpenCV to copy the entire source frame before scaling.
        resized = cv2.resize(bgr, (rw, rh), interpolation=cv2.INTER_LINEAR)
        ph, pw = self.size[0] - rh, self.size[1] - rw
        top, left = ph // 2, pw // 2
        padded = cv2.copyMakeBorder(resized, top, ph - top, left, pw - left,
                                    cv2.BORDER_CONSTANT, value=[103.53, 116.28, 123.675])
        rgb_chw = np.stack(cv2.split(padded)[::-1])
        # Do not wait for an earlier segmentation job just to upload this
        # frame. Preserve the established transfer path on CPU and Ascend.
        source = torch.from_numpy(rgb_chw)
        if self.device.startswith("cuda"):
            source = source.pin_memory()
            tensor = source.to(self.device, dtype=torch.float32, non_blocking=True)
        else:
            tensor = source.to(self.device, dtype=torch.float32)
        tensor = ((tensor - self.mean) / self.std)[None]
        autocast = torch.autocast("cuda", dtype=torch.float16, cache_enabled=False) if self.amp else nullcontext()
        with torch.inference_mode(), autocast:
            prediction = self.inference(tensor)
        depth = prediction.float()[..., top:top + rh, left:left + rw]
        depth = F.interpolate(depth, (h, w), mode="bilinear", align_corners=False)[0, 0]
        # fx is in original image pixels; scale is the SAME resize used above.
        # Saturated canonical depths commonly indicate sky/background. Do not
        # turn the decoder's 200 m clamp into a confident object observation.
        depth = depth.masked_fill((depth >= 199.5) | (depth <= .1), float("nan"))
        return depth * (float(fx) * scale / 1000.0)

    def describe(self):
        return {"available": True, "model": "Metric3D v2 Small", "input_size": list(self.size),
                "attention": self.attention, "sdpa_blocks": self.sdpa_blocks,
                "depth_only": self.depth_only,
                "cuda_graph": self.inference.describe(),
                "weights": str(self.weights), "license": "BSD-2-Clause", "device": self.device,
                "depth_definition": "optical_axis_z_m", "last_error": self.last_error}


def build_metric_depth(cfg, device):
    opts = cfg.get("obstacles", {}).get("distance", {}).get("metric_depth", {})
    distance = cfg.get("obstacles", {}).get("distance", {})
    if (not distance.get("enabled", True) or distance.get("method") == "ground" or
            not opts.get("enabled", False) or (opts.get("cuda_only", True) and not device.startswith("cuda"))):
        return None
    weights = resolve_path(opts.get("weights", "models/metric3d/metric_depth_vit_small_800k.pth"))
    if not weights.is_file():
        if device.startswith("npu:"):
            raise FileNotFoundError(f"昇腾配置已启用 Metric3D，但缺少权重：{weights}")
        log.warning("缺少 Metric3D 权重，使用几何测距；可运行 tools/download_metric3d.py")
        return None
    return MetricDepth(opts, device)
