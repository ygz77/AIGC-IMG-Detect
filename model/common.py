from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import torch


@dataclass
class Setup:
    model: torch.nn.Module
    optimizer: Callable[[Iterable[torch.nn.Parameter]], torch.optim.Optimizer]
    train_transform: Callable[[np.ndarray], torch.Tensor]
    eval_transform: Callable[[np.ndarray], torch.Tensor]
    spec: dict


class RGBTransform:
    """将 RGB 图片转换为按通道标准化的 CHW 张量。"""

    def __init__(self, mean, std, flip=0.0):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        if not (self.std > 0).all():
            raise ValueError("data.std must be positive")
        self.flip = flip

    def __call__(self, image):
        x = torch.from_numpy(image).permute(2, 0, 1).contiguous()
        if self.flip and torch.rand(()) < self.flip:
            x = x.flip(2)
        return x.float().div_(255).sub_(self.mean).div_(self.std)
