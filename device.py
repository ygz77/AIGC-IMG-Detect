"""Shared accelerator selection for training, OOF and inference."""
from contextlib import nullcontext
from importlib.util import find_spec

import torch


def select_device(request="auto", npu_index=0, *, bind=True):
    if request not in ("auto", "npu", "cuda", "cpu"):
        raise ValueError("device 必须是 auto、npu、cuda 或 cpu")
    if request in ("auto", "npu"):
        if not hasattr(torch, "npu") and find_spec("torch_npu") is not None:
            import torch_npu  # Register the PyTorch backend on older installations.
        if hasattr(torch, "npu") and torch.npu.is_available():
            if bind:
                torch.npu.set_device(npu_index)
            return torch.device("npu", npu_index)
    if request in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda:0")
    if request not in ("auto", "cpu"):
        raise RuntimeError(f"指定的设备 {request} 不可用，请检查运行环境")
    return torch.device("cpu")


def make_scaler(device, enabled):
    if not enabled or device.type == "cpu":
        return None
    if device.type == "npu":
        return torch.npu.amp.GradScaler()
    return torch.amp.GradScaler("cuda")


def autocast(device, enabled):
    if not enabled or device.type == "cpu":
        return nullcontext()
    if device.type == "npu":
        return torch.npu.amp.autocast()
    return torch.autocast("cuda")


def memory_backend(device):
    return None if device.type == "cpu" else getattr(torch, device.type)
