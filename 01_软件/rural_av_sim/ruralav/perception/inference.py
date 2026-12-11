"""Reuse fixed-shape CUDA work without reusing a previous frame's result."""
from __future__ import annotations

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

