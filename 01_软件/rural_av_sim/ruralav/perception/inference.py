"""Accelerator-specific inference with one shared detection-row contract."""
from __future__ import annotations

from functools import lru_cache
import logging

import torch

log = logging.getLogger(__name__)


class FixedShapeInference:
    def __init__(self, forward, enabled=True, label="model"):
        self.forward, self.enabled, self.label = forward, bool(enabled), label
        self.graph = self.input = self.output = None
        self.error = ""

    def describe(self):
        return {"enabled": self.enabled, "captured": self.graph is not None, "error": self.error}

    def __call__(self, tensor):
        if not self.enabled or tensor.device.type != "cuda":
            return self.forward(tensor)
        if self.input is not None and (self.input.shape != tensor.shape or
                                       self.input.dtype != tensor.dtype or
                                       self.input.device != tensor.device):
            self.graph = self.input = self.output = None
        if self.graph is None:
            try:
                self._capture(tensor)
            except RuntimeError as exc:
                # A driver/kernel may not support graph capture. Disable only
                # this optimization, then infer this same frame normally.
                self.graph = self.input = self.output = None
                self.enabled, self.error = False, str(exc)
                log.warning("%s CUDA Graph 不可用，使用普通推理：%s", self.label, exc)
                return self.forward(tensor)
        self.input.copy_(tensor)
        self.graph.replay()
        return self.output

    def _capture(self, tensor):
        self.input = torch.empty_like(tensor)
        self.input.copy_(tensor)
        stream = torch.cuda.Stream(device=tensor.device)
        stream.wait_stream(torch.cuda.current_stream(tensor.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward(self.input)
        torch.cuda.current_stream(tensor.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            self.output = self.forward(self.input)
        self.graph = graph



def _single_detection(predictor, inference, image, settings):
    """Only the warmed single-image PyTorch detector with unchanged arguments."""
    if (inference is None or getattr(predictor, "inference", None) is not inference
            or not getattr(predictor, "done_warmup", False)
            or getattr(getattr(predictor, "model", None), "format", None) != "pt"
            or not hasattr(predictor, "_lock") or getattr(predictor, "_feats", None) is not None):
        return False
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    if type(predictor) is not DetectionPredictor:
        return False
    args = predictor.args
    if (args.task != "detect" or args.mode != "predict" or args.batch != 1
            or any(getattr(args, k, False) for k in ("augment", "embed", "visualize", "save", "save_txt",
                                                    "save_crop", "show", "verbose", "stream_buffer"))
            or any(getattr(args, k, None) != v for k, v in settings.items() if k != "device")
            or predictor.device.type != "cuda" or predictor.device.index != settings["device"]):
        return False
    batch = predictor.batch
    if (not batch or len(batch[1]) != 1 or batch[1][0].shape != image.shape
            or image.ndim != 3 or image.shape[-1] != 3 or image.dtype != "uint8"):
        return False
    return all(getattr(cb, "__module__", "") in ("ultralytics.utils.callbacks.base", "ultralytics.utils.events")
               for event, callbacks in predictor.callbacks.items() if event.startswith("on_predict")
               for cb in callbacks)


def prepare_direct_detector(network, device):
    """Prepare the direct YOLO path once, as the regular predictor does.

    The model is private to this detector. Fold inference-only layers on
    the host and resolve the fixed padding stride before moving the model.
    """
    from ultralytics.cfg import DEFAULT_CFG_DICT
    from ultralytics.nn.backends.pytorch import PyTorchBackend

    # BasePredictor selects the detection head before fusion discards the other
    # branch. Use its native backend for that choice and the padding stride.
    backend = PyTorchBackend(network.float().eval(), device=torch.device("cpu"),
                             end2end=DEFAULT_CFG_DICT["nms"] is False, verbose=False)
    network._ruralav_stride = backend.stride
    network.to(device).eval()


def prepare_detector(model, device):
    """Bind NPU directly so class filtering and NMS run on the host."""
    if device.startswith("npu:"):
        prepare_direct_detector(model.model, device)
        return device
    if device not in ("cuda", "cpu"):
        raise ValueError(f"Unsupported detector device: {device}")
    return 0 if device == "cuda" else "cpu"


@lru_cache(maxsize=16)
def _detector_size(imgsz, stride):
    # Match BasePredictor.setup_source without warning on every camera frame.
    from ultralytics.utils.checks import check_imgsz
    return tuple(check_imgsz(imgsz, stride=stride, min_dim=2))


@torch.inference_mode()
def torch_detection_rows(network, image, *, device, imgsz, conf, classes, max_det):
    """One BGR image. Use model.forward on the selected device and NMS on host."""
    import numpy as np
    from ultralytics.data.augment import LetterBox
    from ultralytics.utils import nms, ops

    stride = getattr(network, "_ruralav_stride", None)
    if stride is None:
        stride = int(network.stride.max().item())
    padded = LetterBox(_detector_size(imgsz, stride), auto=True, stride=stride)(image=image)
    rgb = np.ascontiguousarray(padded[:, :, ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(rgb).unsqueeze(0).to(device=device, dtype=torch.float32).div_(255.)
    end2end = getattr(network, "end2end", False)
    if end2end and hasattr(network, "set_head_attr"):
        # Match BasePredictor's candidate budget before filtering by class.
        network.set_head_attr(max_det=max(max_det, 300), agnostic_nms=False)
    pred = network(tensor)
    if isinstance(pred, (tuple, list)):
        pred = pred[0]
    if pred.device != tensor.device or pred.ndim != 3 or pred.shape[0] != 1:
        raise RuntimeError("YOLO 推理返回的设备或输出形状异常")
    rows = nms.non_max_suppression(pred.float().cpu(), conf, .7, classes=classes,
                                   max_det=max_det, end2end=end2end)[0]
    rows[:, :4] = ops.scale_boxes(tensor.shape[2:], rows[:, :4], image.shape)
    return rows[:, :6].numpy().copy()


def _camera_predictions(outputs, predictor):
    """Download one dense YOLO prediction before the predictor's normal NMS.

    Indexing variable-length detections on a busy GPU otherwise requires
    several host waits per network. Keep the original dtype, class filters,
    coordinate transform and Ultralytics postprocessor. Other tasks and
    end-to-end heads retain the native output contract.
    """
    pred = outputs[0] if isinstance(outputs, (list, tuple)) and outputs else outputs
    if (not getattr(predictor.model, 'end2end', False) and isinstance(pred, torch.Tensor)
            and pred.ndim == 3 and pred.shape[0] == 1 and pred.shape[1] == 4 + len(predictor.model.names)
            and pred.shape[2] > 6 and pred.dtype in (torch.float16, torch.float32)):
        return pred.cpu()
    return outputs


@torch.inference_mode()
def detection_rows(model, inference, image, **settings):
    """Run normal preprocessing, inference and NMS without device-wide stage timers.

    The first frame still sets up the official predictor and its image loader.
    Copy the final rows while holding the predictor lock: CUDA graph storage is
    reused and the next frame may already be waiting.
    """
    import numpy as np

    if str(settings.get("device")).startswith("npu:"):
        return torch_detection_rows(model.model, image, **{
            k: settings[k] for k in ("device", "imgsz", "conf", "classes", "max_det")})

    def rows(result):
        if result.boxes is None:
            return np.empty((0, 6), np.float32)
        return result.boxes.data.cpu().numpy().astype(np.float32, copy=True)

    predictor = getattr(model, "predictor", None)
    if _single_detection(predictor, inference, image, settings):
        with predictor._lock:
            inputs = [image]
            predictor.batch = (predictor.batch[0], inputs, [""])
            tensor = predictor.preprocess(inputs)
            outputs = predictor.inference(tensor)
            outputs = _camera_predictions(outputs, predictor)
            return rows(predictor.postprocess(outputs, tensor, inputs)[0])
    return rows(model.predict(image, **settings)[0])
