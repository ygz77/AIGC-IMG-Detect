"""ConvNeXt-Tiny for course labels 0 (real) and 1 (fake).

Backbone: https://github.com/pytorch/vision/blob/v0.19.1/torchvision/models/convnext.py
Parameter grouping: https://github.com/facebookresearch/ConvNeXt/blob/main/optim_factory.py
"""
import torch
from torch import nn

from .common import Setup
from .transfer import ResizeRGB, load_backbone, vision_models

SHA256 = "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"


def make_optimizer(model, params, options):
    """Separate the new linear head and exclude bias, norm and layer scale from decay."""
    options = options.copy()
    optimizer = {"AdamW": torch.optim.AdamW, "Adam": torch.optim.Adam}[options.pop("name")]
    lr = float(options.pop("lr"))
    head_lr = float(options.pop("head_lr", lr))
    decay = float(options.pop("weight_decay"))
    if min(lr, head_lr) <= 0 or decay < 0:
        raise ValueError("ConvNeXt requires positive learning rates and nonnegative weight decay")

    head = set(model.classifier[-1].parameters())
    groups = {}
    for param in params:
        if not param.requires_grad:
            continue
        # ConvNeXt layer scale is [C, 1, 1], convolution weights are 4D.
        part = "head" if param in head else "backbone"
        wd = decay if param.ndim in (2, 4) else 0.0
        groups.setdefault((part, wd), []).append(param)
    param_groups = [
        dict(params=values, name=part, lr=head_lr if part == "head" else lr, weight_decay=wd)
        for (part, wd), values in groups.items()
    ]
    return optimizer(param_groups, lr=lr, **options)


def build(cfg):
    models = vision_models()
    factory = models.convnext_tiny
    weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    digest = SHA256
    kwargs = {}
    if "drop_path" in cfg["model"]:
        kwargs["stochastic_depth_prob"] = float(cfg["model"]["drop_path"])
    model = factory(weights=None, **kwargs)
    if cfg["model"]["pretrained"]:
        pretrained_state = load_backbone(factory, weights, True, digest).state_dict()
        model.load_state_dict(pretrained_state, strict=True)
    # Preserve the pretrained LayerNorm and flattening before the final layer.
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    return Setup(
        model=model,
        optimizer=lambda params: make_optimizer(model, params, cfg["optimizer"]),
        train_transform=ResizeRGB(cfg["data"], True),
        eval_transform=ResizeRGB(cfg["data"], False),
        spec=cfg["model"].copy(),
    )
