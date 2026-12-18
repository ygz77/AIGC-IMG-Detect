import hashlib
import sys
from pathlib import Path

import cv2
import torch

from .common import RGBTransform, Setup


WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints" / "pretrained"


def vision_models():
    # torchvision imports video I/O even for classifiers. Keep the optional
    # PyAV DLLs out of this image-only import on Windows.
    skip_av = sys.platform == "win32" and "av" not in sys.modules
    if skip_av:
        sys.modules["av"] = None
    try:
        from torchvision import models
        return models
    finally:
        if skip_av:
            sys.modules.pop("av", None)


def load_backbone(factory, weights, pretrained, sha256):
    model = factory(weights=None)
    if pretrained:
        path = WEIGHTS / Path(weights.url).name
        if not path.exists():
            WEIGHTS.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(weights.url, str(path), hash_prefix=sha256)
        if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(sha256):
            raise ValueError(f"ImageNet 权重校验失败：{path}")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


class ResizeRGB(RGBTransform):
    def __init__(self, data, training):
        super().__init__(data["mean"], data["std"], data["horizontal_flip"] if training else 0)
        self.size = data["image_size"]
        if self.size < 32 or not 0 <= self.flip <= 1:
            raise ValueError("需要 image_size >= 32，horizontal_flip 在 [0, 1] 内")
        interp_name = data.get("interpolation", "bicubic")
        self.interp = {"bicubic": cv2.INTER_CUBIC, "bilinear": cv2.INTER_LINEAR}[interp_name]
        self.jitter = None
        if training and data.get("color_jitter"):
            vision_models()
            from torchvision import transforms as T
            jitter = data["color_jitter"].copy()
            p = jitter.pop("p", 0.3)
            self.jitter = T.Compose([
                T.ToPILImage(),
                T.RandomApply([T.ColorJitter(**jitter)], p=p),
            ])

    def __call__(self, image):
        if self.jitter is not None:
            import numpy as np
            image = np.asarray(self.jitter(image))
        resized = cv2.resize(image, (self.size, self.size), interpolation=self.interp)
        return super().__call__(resized)


def classification_setup(model, cfg):
    spec = cfg["model"].copy()
    opt = cfg["optimizer"].copy()
    optimizer = {"AdamW": torch.optim.AdamW, "Adam": torch.optim.Adam}[opt.pop("name")]
    opt["lr"] = float(opt["lr"])
    opt["weight_decay"] = float(opt["weight_decay"])
    return Setup(model, lambda params: optimizer(params, **opt),
                 ResizeRGB(cfg["data"], True), ResizeRGB(cfg["data"], False), spec)
