"""道路分割后端：输出工作分辨率下的“路面概率图”（float32，0–1）。

- segformer：NVIDIA SegFormer（HF transformers），Cityscapes 预训练，取 road 类概率。
  覆盖整幅路面（含无车道线路面），作为默认后端。权重许可为 NVIDIA 非商业研究许可。
- twinlitenet：TwinLiteNet（MIT），BDD100K 可行驶区域。模型小、GPU 上很快（约 9 ms），
  但它学的是“本车可行驶车道”，在宽路和城区远处容易碎片化；其注意力模块在 CPU 上很慢，不适合作 CPU 方案。
"""
from __future__ import annotations

import importlib.util
import copy
import logging
import threading
from abc import ABC, abstractmethod

import cv2
import numpy as np
import torch

from ..config import resolve_path
from .inference import FixedShapeInference

log = logging.getLogger(__name__)
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _class_sum(probabilities, labels):
    """Slice contiguous model channels without copying a host index list to CUDA."""
    if labels and labels == list(range(labels[0], labels[0]+len(labels))):
        return probabilities[labels[0]:labels[0]+len(labels)].sum(0)
    if labels and probabilities.device.type == "cuda":
        # Pole and sign are separated by traffic light in Cityscapes.
        return torch.stack([probabilities[i] for i in labels]).sum(0)
    return probabilities[labels].sum(0)


def _read_maps(*maps):
    """Read differently sized semantic maps with one device synchronization."""
    present = [value for value in maps if value is not None]
    if len(present) < 2 or present[0].device.type != "cuda":
        return tuple(None if value is None else value.cpu().numpy() for value in maps)
    packed = torch.cat([value.flatten() for value in present]).cpu()
    parts = iter(packed.split([value.numel() for value in present]))
    return tuple(None if value is None else next(parts).view(value.shape).numpy() for value in maps)


class _PendingMaps:
    """An owned host copy and a fence immediately after this exposure's maps."""
    def __init__(self, road, sidewalk):
        self.host = []
        for tensor in (road, sidewalk):
            if tensor is None:
                self.host.append(None)
            else:
                buf = torch.empty_like(tensor, device='cpu', pin_memory=True)
                self.host.append(buf.copy_(tensor, non_blocking=True))
        self.ready = torch.cuda.current_stream(road.device).record_event()

    def read(self):
        self.ready.synchronize()
        return tuple(None if value is None else value.numpy() for value in self.host)


class RoadSegmenter(ABC):
    name = "base"

    def __init__(self, device: str, work_size: tuple[int, int]):
        self.device = device
        self.work_size = work_size          # (宽, 高)
        self._normalization = None

    @abstractmethod
    def predict(self, img_bgr: np.ndarray) -> np.ndarray:
        ...

    def _to_tensor(self, img_bgr: np.ndarray, size: tuple[int, int], normalize: bool) -> torch.Tensor:
        x = cv2.resize(img_bgr, size, interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(x).to(self.device, non_blocking=True)
        x = x.flip(-1).permute(2, 0, 1).float().div_(255.0)      # BGR→RGB, HWC→CHW
        if normalize:
            # Avoid two synchronous host-to-device copies on each camera frame.
            if self._normalization is None:
                self._normalization = tuple(torch.as_tensor(v, device=self.device)[:, None, None]
                                            for v in (_MEAN, _STD))
            m, s = self._normalization
            x = (x - m) / s
        return x[None]

    def _work_tensor(self, p: torch.Tensor) -> torch.Tensor:
        w, h = self.work_size
        p = torch.nn.functional.interpolate(p[None, None].float(), size=(h, w), mode="bilinear", align_corners=False)
        return p[0, 0].clamp_(0, 1)

    def _to_work(self, p: torch.Tensor) -> np.ndarray:
        return self._work_tensor(p).cpu().numpy()


class SegFormerRoad(RoadSegmenter):
    name = "segformer"

    def __init__(self, cfg: dict, device: str, work_size):
        super().__init__(device, work_size)
        from transformers import SegformerForSemanticSegmentation

        c = dict(cfg["segmentation"]["segformer"])
        if device == "cpu":
            c["model_dir"] = c.get("cpu_model_dir", c["model_dir"])
            c["input_size"] = c.get("cpu_input_size", c["input_size"])
        d = resolve_path(c["model_dir"])
        if not (d / "config.json").exists():
            raise FileNotFoundError(f"SegFormer 权重不存在：{d}。请先运行 python tools/download_models.py")
        self.model = SegformerForSemanticSegmentation.from_pretrained(str(d)).to(device).eval()
        self.half = bool(c.get("fp16", True)) and device == "cuda"
        if self.half:
            self.model = self.model.half()
        id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        want = set(c["road_classes"])
        self.idx = [i for i, n in id2label.items() if n in want]
        self.human_idx = [i for i, n in id2label.items() if n in ("person", "rider")]
        self.fixture_idx = [i for i, n in id2label.items() if n in ("pole", "traffic sign")]
        self.sidewalk_idx = [i for i, n in id2label.items() if n == "sidewalk"]
        self._scene_probabilities = None
        self._submit_lock = threading.Lock()
        if not self.idx:
            raise ValueError(f"road_classes {sorted(want)} 不在模型类别中：{sorted(id2label.values())}")
        self.input_size = tuple(int(v) for v in c["input_size"])
        self.label = f"SegFormer({d.name})"
        self.inference = FixedShapeInference(lambda x: self.model(pixel_values=x).logits,
                                              c.get("cuda_graph", True), self.label)

    def _probabilities(self, img_bgr):
        x = self._to_tensor(img_bgr, self.input_size, True)
        if self.half:
            x = x.half()
        return torch.softmax(self.inference(x).float(), 1)[0]

    @torch.inference_mode()
    def predict_contexts(self, img_bgr, *, person, surface):
        """Compute requested channels on one exposure before waiting for the host."""
        self._scene_probabilities = None
        probabilities = self._probabilities(img_bgr)
        self._scene_probabilities = probabilities
        road = self._work_tensor(_class_sum(probabilities, self.idx))
        human = self._person_tensor(probabilities) if person else None
        sidewalk = self._surface_tensor(probabilities) if surface else None
        return _read_maps(road, human, sidewalk)

    def predict(self, img_bgr: np.ndarray) -> np.ndarray:
        return self.predict_contexts(img_bgr, person=False, surface=False)[0]

    @torch.inference_mode()
    def submit(self, img_bgr: np.ndarray):
        """Enqueue this frame on the GPU and return without waiting for it.

        Same arithmetic as predict() + surface_context(). Queue the CUDA
        readback before later depth work, waiting only at collect(). The
        handle owns its tensors: a later frame cannot overwrite them. The lock
        covers the shared fixed-shape input/output buffers of the graph.
        """
        with self._submit_lock:
            probabilities = self._probabilities(img_bgr)
        road = self._work_tensor(_class_sum(probabilities, self.idx))
        sidewalk = self._surface_tensor(probabilities)
        if road.device.type == "cuda":
            return _PendingMaps(road, sidewalk)
        return road, sidewalk

    @staticmethod
    def collect(handle):
        if isinstance(handle, _PendingMaps):
            return handle.read()
        return _read_maps(*handle)

    def _person_tensor(self, p):
        if p is None or not self.human_idx or not self.fixture_idx:
            return None
        return torch.stack((_class_sum(p, self.human_idx), _class_sum(p, self.fixture_idx)))

    def _surface_tensor(self, p):
        if p is None or not self.sidewalk_idx:
            return None
        return self._work_tensor(_class_sum(p, self.sidewalk_idx))

    @torch.inference_mode()
    def person_context(self):
        """Read two semantic channels from this frame; do not run the model again."""
        value = self._person_tensor(self._scene_probabilities)
        return None if value is None else value.cpu().numpy()

    @torch.inference_mode()
    def surface_context(self):
        value = self._surface_tensor(self._scene_probabilities)
        return None if value is None else value.cpu().numpy()


class TwinLiteRoad(RoadSegmenter):
    name = "twinlitenet"

    def __init__(self, cfg: dict, device: str, work_size):
        super().__init__(device, work_size)
        c = cfg["segmentation"]["twinlitenet"]
        src = resolve_path(c["repo_dir"]) / "model" / "TwinLite.py"
        wts = resolve_path(c["weights"])
        if not src.exists() or not wts.exists():
            raise FileNotFoundError(f"TwinLiteNet 代码或权重不存在：{src} / {wts}。请先运行 python tools/download_models.py")
        spec = importlib.util.spec_from_file_location("twinlite_model", src)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.model = mod.TwinLiteNet()
        sd = torch.load(str(wts), map_location="cpu")
        self.model.load_state_dict({k.replace("module.", "", 1): v for k, v in sd.items()})
        self.model.to(device).eval()
        self.input_size = tuple(int(v) for v in c["input_size"])
        self.label = "TwinLiteNet(BDD100K)"
        self.inference = FixedShapeInference(self.model, c.get("cuda_graph", False), self.label)

    @torch.inference_mode()
    def predict(self, img_bgr: np.ndarray) -> np.ndarray:
        x = self._to_tensor(img_bgr, self.input_size, False)
        da, _ = self.inference(x)
        return self._to_work(torch.softmax(da.float(), 1)[0, 1])


def work_size_for(cfg: dict, img_w: int, img_h: int) -> tuple[int, int]:
    w = int(cfg["segmentation"]["work_width"])
    return w, int(round(w * img_h / img_w))


def build_segmenter(cfg: dict, device: str, img_w: int, img_h: int) -> RoadSegmenter:
    ws = work_size_for(cfg, img_w, img_h)
    backend = cfg["segmentation"]["backend"]
    seg = SegFormerRoad(cfg, device, ws) if backend == "segformer" else TwinLiteRoad(cfg, device, ws)
    log.info("道路分割后端：%s，设备 %s，工作分辨率 %dx%d", seg.label, device, *ws)
    return seg


def build_refiner(cfg: dict, device: str, img_w: int, img_h: int):
    c = cfg["segmentation"].get("refinement", {})
    if not c.get("enabled", False) or device == "cpu" or cfg["segmentation"]["backend"] != "segformer":
        return None
    model_dir = c.get("model_dir", "models/segformer-b2-finetuned-cityscapes-1024-1024")
    if not (resolve_path(model_dir) / "config.json").is_file():
        log.warning("精细复核模型缺失，继续使用基础分割：%s", model_dir)
        return None
    refined = copy.deepcopy(cfg)
    refined["segmentation"]["segformer"]["model_dir"] = model_dir
    return build_segmenter(refined, device, img_w, img_h)


def build_turn_specialist(cfg: dict, device: str, img_w: int, img_h: int):
    c=cfg['segmentation'].get('turn_specialist',{})
    if not c.get('enabled',False) or cfg['segmentation']['backend']!='segformer':return None
    model=c.get('model_dir')
    if not model or not (resolve_path(model)/'config.json').is_file():
        log.warning('弯道专项权重缺失，保留基础模型：%s',model)
        return None
    specific=copy.deepcopy(cfg)
    specific['segmentation']['segformer'].update(model_dir=model,cpu_model_dir=model)
    return build_segmenter(specific,device,img_w,img_h)
