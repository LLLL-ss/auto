"""Shared SegFormer training device selection."""
import torch


def training_device(request, npu_index=0):
    """Opt in explicitly. Keep CPU/CUDA installations independent of CANN."""
    if request == "npu":
        try:
            import torch_npu
        except (ImportError, OSError) as exc:
            raise RuntimeError("昇腾训练需要匹配的 CANN、PyTorch 与 torch_npu 环境") from exc
        runtime = getattr(torch_npu, "npu", None)
        if runtime is None:
            runtime = getattr(torch, "npu", None)
        if runtime is None:
            raise RuntimeError("torch_npu did not register an NPU runtime; check CANN and PyTorch")
        if not runtime.is_available() or not 0 <= npu_index < runtime.device_count():
            raise RuntimeError(f"未找到可用的昇腾设备 npu:{npu_index}")
        runtime.set_device(npu_index)
        return torch.device(f"npu:{npu_index}")
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(request)
